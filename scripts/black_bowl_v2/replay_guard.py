"""在 CPU 上复放第一版双开组的归档动作并审计第二版准入结果。"""
import argparse
import hashlib
import importlib.util
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def load_guard(path):
    spec = importlib.util.spec_from_file_location("audit_guard", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay(root, guard_path, log, record_path, historical_places):
    from configs.task.libero_pro import get_config
    from expo_ft.env.libero_pro_adapter import LiberoProEnv
    from libero.libero.envs.predicates.base_predicates import In

    guard_module = load_guard(guard_path)
    entry = read_json(root / "manifests/selected.json")["tasks"][0]
    config = SimpleNamespace(**(get_config().to_dict() | entry))
    record = read_json(record_path)
    length = len(record["steps"])
    directory = record_path.parent
    controls = np.fromfile(directory / "actions.bin", np.float32).reshape(length, 7)
    proprio = np.fromfile(directory / "state.bin", np.float32).reshape(length + 1, 8)
    for name, arr in (("actions", controls), ("state", proprio)):
        if hashlib.sha256(arr.tobytes()).hexdigest() != record["hashes"][name]:
            raise ValueError(f"归档校验失败 {directory}/{name}")
    cameras = {camera: np.memmap(directory / (camera + ".bin"), mode="r", dtype=np.uint8,
                                 shape=(length + 1, *record["image_shape"]))
               for camera in ("image", "wrist_image")}
    seed = 42 + int(log["episode"].split("-")[-1])
    env = LiberoProEnv(config, split="train", seed=seed)
    try:
        obs = env.reset()
        guard = guard_module.LeftBowlGuard(env)
        objects = env._sim.env.object_states_dict
        target, other, tray = (objects[name] for name in
                               ("akita_black_bowl_1", "akita_black_bowl_2", "wooden_tray_1_contain_region"))
        contains = In()
        first_in = {"left": None, "right": None}
        old_evidence = {}
        selected = {0, length} | {x["end"] for x in historical_places}
        pixel_diffs = {}
        max_state_diff = 0.0
        outcome_mismatches = 0
        for t in range(length + 1):
            success = False
            if t:
                obs, reward, term, trunc = env.step(controls[t - 1])
                success = bool(term and reward > 0)
                item = record["steps"][t - 1]
                outcome_mismatches += int((reward, bool(term or trunc), bool(not term)) !=
                                          (item["reward"], item["done"], item["mask"]))
            guard.observe(obs, success=success)
            pair = {"left": bool(contains(target, tray)), "right": bool(contains(other, tray))}
            for name, inside in pair.items():
                if inside and first_in[name] is None:
                    first_in[name] = t
            if t in selected:
                pixel_diffs[str(t)] = {c: int(np.count_nonzero(obs[c] != images[t]))
                                       for c, images in cameras.items()}
                if any(x["end"] == t for x in historical_places):
                    old_evidence[str(t)] = pair
            max_state_diff = max(max_state_diff, float(np.abs(obs["state"] - proprio[t]).max()))
        verdict = guard.verdict(complete=log["complete"])
        return dict(episode=log["episode"], complete=log["complete"], success=log["success"],
                    init_id=env.last_init_id, seed=seed, steps=length, source_hash=record["hash"],
                    max_state_difference=max_state_diff, outcome_mismatches=outcome_mismatches,
                    pixel_differences=pixel_diffs, first_in=first_in,
                    historical_placement=old_evidence, verdict=verdict,
                    held_frames=sum(f["held"] for f in guard.frames),
                    target_contact_frames=sum(f["target_contact"] for f in guard.frames),
                    max_target_lift_m=max(f["height_m"] for f in guard.frames))
    finally:
        env.close()


def main():
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("guard", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("MUJOCO_GL") != "osmesa":
        raise RuntimeError("此复放只使用 OSMesa 和 CPU")
    args.output.mkdir(parents=True, exist_ok=True)
    run = args.root / "runs/both"
    archive = run / "trajectories/0/hindsight"
    logs = [json.loads(line) for line in (run / "episodes.jsonl").read_text().splitlines()]
    ids = {r["episode"] for r in logs}
    records = {}
    for prefix in ("episodes", "partial"):
        for path in (archive / prefix).rglob("record.json"):
            item = read_json(path)
            if item["episode_id"] in ids:
                if item["episode_id"] in records:
                    raise ValueError("归档中出现多个相同回合编号")
                records[item["episode_id"]] = path
    if set(records) != ids:
        raise ValueError(f"缺少归档 {ids - set(records)}")
    version = read_json(run / "host-10000.json")["versions"][0]
    index = read_json(archive / "indexes" / (version + ".json"))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = []
        for log in logs:
            places = [x for x in index["intervals"]
                      if x["episode_id"] == log["episode"] and x["subtask_id"] == "PLACE_BOWL_IN_TRAY"]
            jobs.append(pool.submit(replay, args.root, args.guard, log, records[log["episode"]], places))
        for job in as_completed(jobs):
            row = job.result()
            rows.append(row)
            isolated = args.output / (row["episode"] + ".json")
            isolated.write_text(json.dumps(row, ensure_ascii=False))
            print(row["episode"], row["verdict"]["accepted"], row["verdict"]["reasons"], flush=True)
    rows.sort(key=lambda row: row["episode"])
    if any(row["outcome_mismatches"] or row["max_state_difference"] != 0
           or any(max(pair.values()) for pair in row["pixel_differences"].values())
           for row in rows):
        raise AssertionError("逐步状态、奖励、终止标志或抽查相机与归档不一致")
    report = dict(guard_sha256=hashlib.sha256(args.guard.read_bytes()).hexdigest(),
                  replay_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  menu_index=version, horizon=10, rows=rows)
    (args.output / "回归核验.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
