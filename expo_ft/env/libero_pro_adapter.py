"""LIBERO-PRO v1 的单任务仿真与成功示范，供 OpenPI LIBERO 数据变换使用。"""
import hashlib
import inspect
import json
import math
from pathlib import Path
import re

import numpy as np

from expo_ft.env.libero_gpu import record_renderer, render_options


ORIGINAL_LIBERO_SUITES = {"libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90", "libero_100"}


def episode_step_limit(task_config, split):
    if split not in ("train", "test"):
        raise ValueError("split 必须为 train 或 test")
    key = "train_max_episode_steps" if split == "train" else "eval_max_episode_steps"
    value = getattr(task_config, key, getattr(task_config, "max_episode_steps", None))
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} 必须为正整数")
    return value


def _vector(value, length, name):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError(f"{name} 必须含有 {length} 个有限数值，实际 {array.shape}")
    return array


def _camera(raw, convention):
    image = np.asarray(raw)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError(f"相机需要 HWC uint8 RGB，实际 {image.shape}, {image.dtype}")
    # OpenPI 在线参考实现对 robosuite 默认 OpenGL 帧旋转 180°。
    # OpenCV 源图已经上下翻转，补上左右翻转即得到同一视觉坐标。
    if convention == "opengl":
        return np.ascontiguousarray(image[::-1, ::-1])
    if convention == "opencv":
        return np.ascontiguousarray(image[:, ::-1])
    raise ValueError(f"未知 robosuite 图像约定 {convention!r}")


def _observation(raw, main_command, convention):
    quat = _vector(raw["robot0_eef_quat"], 4, "末端四元数")
    w = np.clip(quat[3], -1.0, 1.0)
    den = math.sqrt(1 - w * w)
    rotation = quat[:3] * (2 * math.acos(w) / den) if den > 1e-10 else np.zeros(3)
    return {
        "image": _camera(raw["agentview_image"], convention),
        "wrist_image": _camera(raw["robot0_eye_in_hand_image"], convention),
        "state": _vector(np.concatenate((raw["robot0_eef_pos"], rotation,
                                         raw["robot0_gripper_qpos"])), 8, "本体状态"),
        "prompt": main_command,
    }


class LiberoProEnv:
    """按官方变体 BDDL 和配套初态构建，split 表示本实验划定的初态子集。"""

    def __init__(self, task_config, *, split="train", seed=0):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite import macros
        import torch

        if split not in ("train", "test"):
            raise ValueError("split 必须为 train 或 test")
        registry = benchmark.get_benchmark_dict()
        self.suite = getattr(task_config, f"{split}_suite")
        if self.suite not in registry:
            raise ValueError(f"当前 LIBERO 未注册所请求的任务套件 {self.suite!r}")
        suite = registry[self.suite]()
        self.task_id = int(task_config.task_id)
        if not 0 <= self.task_id < suite.n_tasks:
            raise ValueError(f"{self.suite} 中不存在 task_id={self.task_id}")
        task = suite.get_task(self.task_id)
        self.task_name = task.name
        self.bddl_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        init_path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        if not self.bddl_path.is_file() or not init_path.is_file():
            raise FileNotFoundError(f"缺少 {self.suite} 的 BDDL 或对应初态：{self.bddl_path}、{init_path}")
        for path, field in ((self.bddl_path, "bddl_sha256"), (init_path, "init_sha256")):
            expected = getattr(task_config, field, None)
            if expected is not None and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"{field} 校验不符：{path}")
        # 官方 .pruned_init 是 torch 保存的 numpy 数组，仅使用已信任的官方文件。
        options = {"weights_only": False} if "weights_only" in inspect.signature(torch.load).parameters else {}
        self._states = np.asarray(torch.load(init_path, map_location="cpu", **options))
        train_ids, test_ids = tuple(task_config.train_init_ids), tuple(task_config.test_init_ids)
        if set(train_ids) & set(test_ids) and task_config.train_suite == task_config.test_suite:
            raise ValueError("同一变体上的训练与测试初态索引重叠")
        self.init_ids = train_ids if split == "train" else test_ids
        if (not self.init_ids or len(self.init_ids) != len(set(self.init_ids)) or
                any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                    or i < 0 or i >= len(self._states) for i in self.init_ids)):
            raise ValueError(f"{self.suite} 的 {split} 初态索引非法或重复")
        self.max_episode_steps = episode_step_limit(task_config, split)
        self._settle_steps = int(task_config.settle_steps)
        if self.max_episode_steps < 1 or self._settle_steps < 0:
            raise ValueError("动作步数必须为正，静置步数须非负")
        self._sim = OffScreenRenderEnv(
            bddl_file_name=str(self.bddl_path), camera_heights=int(task_config.image_size),
            camera_widths=int(task_config.image_size), control_freq=int(task_config.control_hz),
            horizon=self.max_episode_steps + self._settle_steps + 1, ignore_done=True,
            **render_options(task_config),
        )
        try:
            record_renderer(task_config, self._sim)
        except BaseException:
            self._sim.close()
            raise
        # 原版评测和示范采用 registry 的 task.language。PRO 变体的主指令来自其 BDDL。
        self.main_command = (task.language if self.suite in ORIGINAL_LIBERO_SUITES
                             else self._sim.language_instruction).strip()
        self._convention = macros.IMAGE_CONVENTION
        self._split = split
        self._seed = int(seed)
        self._rng = np.random.default_rng(seed)
        self._next_eval = 0
        self._done = True
        self.last_init_id = None

    def reset(self, init_id=None):
        from robosuite.utils.errors import RandomizationError

        if init_id is None:
            if self._split == "train":
                init_id = int(self._rng.choice(self.init_ids))
            else:
                init_id = self.init_ids[self._next_eval % len(self.init_ids)]
                self._next_eval += 1
        if init_id not in self.init_ids:
            raise ValueError(f"初态 {init_id} 不属于 {self._split}")
        self._done = True
        self.last_init_id = int(init_id)
        self._sim.seed(self._seed)
        # 上游包装层的 finally: continue 会吞掉无关错误。只重试真实摆位失败。
        for attempt in range(10):
            try:
                self._sim.env.reset()
                break
            except RandomizationError:
                if attempt == 9:
                    raise
        obs = self._sim.set_init_state(self._states[self.last_init_id])
        for _ in range(self._settle_steps):
            obs, _, _, _ = self._sim.step([0.0] * 6 + [-1.0])
        if self._sim.check_success():
            raise ValueError(f"初态 {init_id} 在首次策略动作前已满足任务")
        self._steps = 0
        self._done = False
        return _observation(obs, self.main_command, self._convention)

    def step(self, action):
        if self._done:
            raise RuntimeError("请先调用 reset() 开始回合")
        action = _vector(action, 7, "控制动作")
        raw, _, success, _ = self._sim.step(action.tolist())
        self._steps += 1
        # 官方 BDDLBaseDomain.step 的 done 就是当前主任务 _check_success()。
        terminated = bool(success)
        truncated = self._steps >= self.max_episode_steps and not terminated
        self._done = terminated or truncated
        return _observation(raw, self.main_command, self._convention), float(terminated), terminated, truncated

    def close(self):
        self._sim.close()


def _demo_command(data, path):
    if "problem_info" in data.attrs:
        info = json.loads(data.attrs["problem_info"])
        command = info["language_instruction"]
        return " ".join(command) if isinstance(command, list) else command
    # OpenVLA 再生成的 HDF5 没有 problem_info，采用其公开数据的任务文件名。
    stem = Path(path).stem
    if not stem.endswith("_demo"):
        raise ValueError("示范缺少 problem_info，且不是官方 <task>_demo.hdf5 文件名")
    stem = re.sub(r"^.*?_SCENE\d+_", "", stem.removesuffix("_demo"))
    return stem.replace("_", " ")


def _label(command):
    return " ".join(command.lower().replace("_", " ").split())


def iter_demo_episodes(path, main_command, *, demo_ids=None, num_episodes=0):
    """逐局读取官方原始或 OpenVLA 再生成 HDF5，只输出主命令成功示范。"""
    import h5py

    if num_episodes < 0:
        raise ValueError("num_episodes 须非负")
    with h5py.File(path, "r") as h5:
        data = h5["data"]
        recorded_command = _demo_command(data, path)
        if _label(recorded_command) != _label(main_command):
            raise ValueError(f"示范主命令与任务不匹配：{recorded_command!r} / {main_command!r}")
        original = "macros_image_convention" in data.attrs
        convention = data.attrs.get("macros_image_convention", "opengl")
        if isinstance(convention, bytes):
            convention = convention.decode()
        ids = sorted(int(key[5:]) for key in data if re.fullmatch(r"demo_\d+", key))
        if demo_ids is not None:
            ids = list(demo_ids)
        if num_episodes:
            ids = ids[:num_episodes]
        if not ids:
            raise ValueError(f"{path} 中找不到指定示范")
        for index in ids:
            episode = data[f"demo_{index}"]
            obs = episode["obs"]
            actions = np.asarray(episode["actions"], dtype=np.float32)
            size = len(actions)
            rewards = np.asarray(episode["rewards"]).reshape(-1)
            dones = np.asarray(episode["dones"]).reshape(-1)
            if (actions.shape != (size, 7) or not np.isfinite(actions).all() or size <= int(original)
                    or rewards.shape != (size,) or dones.shape != (size,)
                    or rewards[-1] != 1 or dones[-1] != 1
                    or np.any(rewards[:-1] != 0) or np.any(dones[:-1] != 0)):
                raise ValueError(f"{path}/demo_{index} 不符合终步成功、7 维动作的主任务示范格式")
            states = np.concatenate((obs["ee_states"][:], obs["gripper_states"][:]), axis=-1).astype(np.float32)
            if (states.shape != (size, 8) or not np.isfinite(states).all() or
                    any(len(obs[k]) != size for k in ("agentview_rgb", "eye_in_hand_rgb"))):
                raise ValueError(f"{path}/demo_{index} 的图像、状态与动作不同步")
            # LIBERO create_dataset.py 先 step 再存 obs，无法恢复 a[0] 的输入；
            # OpenVLA regenerate_libero_dataset.py 在 step 之前存 obs，从 0 开始。
            rows = []
            for t in range(int(original), size):
                i = t - int(original)
                observation = {
                    "image": _camera(obs["agentview_rgb"][i], convention),
                    "wrist_image": _camera(obs["eye_in_hand_rgb"][i], convention),
                    "state": states[i],
                    "prompt": main_command,
                }
                rows.append(dict(observations=observation, actions=actions[t],
                                 rewards=float(rewards[t]), dones=bool(dones[t]),
                                 masks=float(1 - dones[t]), is_success=True, is_hil=True))
            yield rows


def load_demo_transitions(path, main_command, *, num_episodes=0, demo_ids=None):
    return [row for episode in iter_demo_episodes(path, main_command, demo_ids=demo_ids,
                                                  num_episodes=num_episodes) for row in episode]
