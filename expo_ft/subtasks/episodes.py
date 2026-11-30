"""Immutable LIBERO episodes and versioned, cumulative hindsight window indexes."""

import bisect
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from ._storage import digest, locked, read_json, write_json
from .budget import BudgetError


def _key(episode_id):
    if type(episode_id) not in (int, str) or episode_id == "":
        raise ValueError("Expected a stable integer or string episode ID")
    return digest(episode_id)


def _observation(obs, image_shape=None):
    fields = {name: np.asarray(obs[name]) for name in ("image", "wrist_image", "state")}
    image, wrist = fields["image"], fields["wrist_image"]
    if (image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 1
            or image.dtype != np.uint8 or wrist.dtype != np.uint8 or wrist.shape != image.shape
            or (image_shape is not None and image.shape != image_shape)):
        raise ValueError("Expected equal-sized synchronized uint8 RGB camera frames")
    state = fields["state"].astype(np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected a finite, eight-dimensional state")
    fields["state"] = state
    return fields


class _EpisodeWriter:
    """Append-only staging file. Only seal() makes an episode eligible for annotation."""

    def __init__(self, store, identity, initial_observation):
        observation = _observation(initial_observation)
        self.key = _key(identity)
        self.store = store
        self.identity = identity
        self.stage = Path(tempfile.mkdtemp(prefix="record-", dir=store.root / "staging"))
        self.shape = observation["image"].shape
        self.files = {k: (self.stage / (k + ".bin")).open("wb")
                      for k in ("image", "wrist_image", "state", "actions")}
        self.hashes = {k: hashlib.sha256() for k in self.files}
        self.steps = []
        self.done = False
        self.closed = False
        self._put(observation)

    def _put(self, arrays):
        for field, array in arrays.items():
            data = np.ascontiguousarray(array).tobytes()
            self.files[field].write(data)
            self.hashes[field].update(data)

    def append(self, action, next_observation, reward, done, mask, active_id, block_id):
        if self.closed or self.done:
            raise ValueError("Episode has ended")
        values = _observation(next_observation, self.shape)
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError("Expected seven finite, actually executed LIBERO controls in [-1, 1]")
        if (not np.isfinite(reward) or mask not in (0, 1) or done not in (True, False)
                or active_id not in self.store.menu or not isinstance(block_id, (int, np.integer)) or block_id < 0):
            raise ValueError("Invalid transition metadata")
        values["actions"] = action
        self._put(values)
        self.done = bool(done)
        self.steps.append({"reward": float(reward), "done": bool(done), "mask": float(mask),
                           "active_id": active_id, "block_id": int(block_id)})

    def _finish(self, partial):
        if self.closed:
            raise ValueError("Episode writer has already closed")
        if not partial and not self.done:
            raise ValueError("Only an episode with a final transition can be sealed")
        self.closed = True
        for stream in self.files.values():
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
        length = len(self.steps)
        frames = list(range(0, length + 1, self.store.frame_stride))
        if frames[-1] != length:
            frames.append(length)
        record = {"episode_id": self.identity, "main_command": self.store.main_command,
                  "menu_version": self.store.menu_version, "image_shape": self.shape, "steps": self.steps,
                  "frame_steps": frames, "partial": partial,
                  "hashes": {k: h.hexdigest() for k, h in self.hashes.items()}}
        record["hash"] = digest(record)
        write_json(self.stage / "record.json", record)
        # Several interruptions of a replay can have distinct lengths. Keep them separate.
        destination = (self.store.root / "partial" / self.key / record["hash"] if partial
                       else self.store.root / "episodes" / self.key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with locked(self.store.root / "locks" / (self.key + ".lock")):
            if destination.exists():
                shutil.rmtree(self.stage)
                if read_json(destination / "record.json")["hash"] != record["hash"]:
                    raise ValueError("This episode ID already names a different trajectory")
            else:
                os.replace(self.stage, destination)
        return self.identity

    def seal(self):
        return self._finish(False)

    def save_partial(self):
        return self._finish(True)


class _EpisodeReader:
    def __init__(self, directory):
        self.record = read_json(directory / "record.json")
        length = len(self.record["steps"])
        camera_shape = (length + 1, *self.record["image_shape"])
        self.arrays = {}
        for key, dtype, shape in (("image", np.uint8, camera_shape), ("wrist_image", np.uint8, camera_shape),
                                  ("state", np.float32, (length + 1, 8)), ("actions", np.float32, (length, 7))):
            self.arrays[key] = np.memmap(directory / (key + ".bin"), mode="r", dtype=dtype, shape=shape)

    def observation(self, step):
        return {k: self.arrays[k][step] for k in ("image", "wrist_image", "state")}

    def frames(self):
        for index, step in enumerate(self.record["frame_steps"]):
            yield index, step, self.observation(step)


class EpisodeArchive:
    """Store raw controls once. Index intervals point to stable episodes, never ring-buffer slots."""

    def __init__(self, root, main_command, menu, *, horizon, frame_stride=5, require_trainable=False):
        if menu.get("MAIN") != main_command or horizon < 1 or frame_stride < 1:
            raise ValueError("Invalid archive configuration")
        self.root = Path(root) / "hindsight"
        self.main_command = main_command
        self.menu = dict(menu)
        self.menu_version = digest(menu)
        self.horizon = int(horizon)
        self.frame_stride = int(frame_stride)
        self.require_trainable = require_trainable
        (self.root / "staging").mkdir(parents=True, exist_ok=True)
        self.version = None
        self._intervals = []
        self._ends = []
        self._reader = lru_cache(maxsize=8)(lambda k: _EpisodeReader(self.root / "episodes" / k))
        # Host checkpoints select the visible version explicitly via restore().
        # Files ahead of a restored checkpoint remain reusable without becoming active.

    @property
    def window_count(self):
        return self._ends[-1] if self._ends else 0

    def begin(self, episode_id, initial_observation):
        return _EpisodeWriter(self, episode_id, initial_observation)

    def _activate(self, version, index):
        intervals, ends = [], []
        total = 0
        for event in index["intervals"]:
            count = event["end"] - event["start"] - self.horizon + 1
            if count > 0:
                intervals.append(event)
                total += count
                ends.append(total)
        self._intervals, self._ends, self.version = intervals, ends, version

    def restore(self, version):
        if version is None:
            self._activate(None, {"intervals": []})
            return
        if not isinstance(version, str) or not re.fullmatch("[0-9a-f]{64}", version):
            raise ValueError("Invalid index version")
        index = read_json(self.root / "indexes" / (version + ".json"))
        if (digest(index) != version or index["menu_version"] != self.menu_version
                or index["horizon"] != self.horizon or index["frame_stride"] != self.frame_stride
                or index.get("require_trainable", False) != self.require_trainable):
            raise ValueError("Index does not match the checkpoint configuration")
        self._activate(version, index)

    def _episode_intervals(self, record, result):
        frame_steps = record["frame_steps"]
        distinct = set()
        intervals = []
        for event in result["events"]:
            sub = event["subtask_id"]
            first, evidence = event["start_frame"], event["evidence_frame"]
            if (sub == "MAIN" or sub not in self.menu or type(first) is not int or type(evidence) is not int
                    or not 0 <= first < evidence < len(frame_steps)):
                raise ValueError("Annotation refers to an unknown subtask or frame")
            start, end = frame_steps[first], frame_steps[evidence]
            if (not 0 <= start < end <= len(record["steps"])
                    or (self.require_trainable and end - start < self.horizon)):
                raise ValueError("Annotation does not name a usable action interval")
            if (sub, start, end) not in distinct:
                distinct.add((sub, start, end))
                intervals.append({"episode_id": record["episode_id"], "subtask_id": sub, "start": start, "end": end})
        return intervals

    def publish(self, teacher, episode_ids):
        """Process all sealed IDs visible at this boundary. Failed requests retry at the next call."""
        identities = list(dict.fromkeys(episode_ids))
        intervals, pending = [], []
        with locked(self.root / "locks" / "publish.lock"):
            for identity in identities:
                key = _key(identity)
                reader = self._reader(key)
                record = reader.record
                if record["episode_id"] != identity or record["menu_version"] != self.menu_version or record["partial"]:
                    raise ValueError("Incompatible or incomplete episode")
                label_identity = [record["hash"], self.menu_version]
                if self.require_trainable:
                    label_identity.append("complete-action-window")
                path = self.root / "labels" / (digest(label_identity) + ".json")
                if path.exists():
                    intervals.extend(self._episode_intervals(record, read_json(path)["result"]))
                else:
                    try:
                        result = teacher.annotate(reader.frames(), self.main_command, self.menu)
                        episode_intervals = self._episode_intervals(record, result)
                    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
                        write_json(path.with_suffix(".error.json"), {"episode_id": identity, "failure": type(exc).__name__})
                        if self.require_trainable and isinstance(exc, (BudgetError, OSError)):
                            raise
                        pending.append(identity)
                        continue
                    write_json(path, {"episode_id": identity, "menu_version": self.menu_version,
                                      "model": teacher.model, "result": result})
                    intervals.extend(episode_intervals)
            index = {"menu_version": self.menu_version, "horizon": self.horizon, "frame_stride": self.frame_stride,
                     "episodes": identities, "intervals": intervals, "pending": pending}
            if self.require_trainable:
                index["require_trainable"] = True
            version = digest(index)
            path = self.root / "indexes" / (version + ".json")
            if not path.exists():
                write_json(path, index)
            self._activate(version, index)
        counts = {}
        for event in intervals:
            sub = event["subtask_id"]
            item = counts.setdefault(sub, {"events": 0, "windows": 0})
            item["events"] += 1
            item["windows"] += max(0, event["end"] - event["start"] - self.horizon + 1)
        return {"version": version, "per_subtask": counts, "events": len(intervals), "windows": self.window_count, "pending": pending,
                "short_events": len(intervals) - len(self._intervals)}

    def sample(self, batch_size, rng):
        if batch_size < 0:
            raise ValueError("Negative batch size")
        result = []
        if not self.window_count:
            return result
        for position in rng.integers(self.window_count, size=batch_size):
            pos = int(position)
            idx = bisect.bisect_right(self._ends, pos)
            event = self._intervals[idx]
            step = event["start"] + pos - (self._ends[idx - 1] if idx else 0)
            reader = self._reader(_key(event["episode_id"]))
            sample = {k: v.copy() for k, v in reader.observation(step).items()}
            sample["actions"] = reader.arrays["actions"][step:step + self.horizon].copy()
            sample["prompt"] = self.menu[event["subtask_id"]]
            result.append(sample)
        return result
