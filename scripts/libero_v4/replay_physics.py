"""离线比较同一初态与动作序列的原生 MuJoCo 和 MJX GPU 动力学。"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from expo_ft.env.libero_gpu import configure_egl
from expo_ft.env.libero_mjx_adapter import mjx_physics
from expo_ft.env.libero_pro_adapter import LiberoProEnv
from scripts.libero_v4.run import load_config


def read_actions(path):
    if path.is_dir():
        record = json.loads((path / "record.json").read_text())
        raw = (path / "actions.bin").read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["hashes"]["actions"]:
            raise ValueError("轨迹动作与封存摘要不符")
        actions = np.frombuffer(raw, np.float32).reshape(len(record["steps"]), 7)
    else:
        actions = np.load(path, allow_pickle=False)
    if (not isinstance(actions, np.ndarray) or actions.ndim != 2 or actions.shape[1] != 7 or not len(actions)
            or actions.dtype.kind not in "fiu" or not np.isfinite(actions).all() or np.any(actions < -1) or np.any(actions > 1)):
        raise ValueError("需要非空的 T×7 已执行动作，元素必须是 [-1,1] 内的有限数")
    return np.ascontiguousarray(actions, dtype=np.float32)


def snapshot(env, obs):
    sim = env._sim.sim
    data = sim.data._data
    contacts = {tuple(sorted((int(data.contact[i].geom1), int(data.contact[i].geom2))))
                for i in range(data.ncon)}
    bodies = tuple(sim.model.body_id2name(i) or str(i) for i in range(len(data.xpos)))
    if any(not np.isfinite(x).all() for x in (data.qpos, data.qvel, data.xpos, obs["state"])):
        raise FloatingPointError(f"动力学状态在模拟时间 {data.time} 秒出现非有限值")
    return dict(qpos=data.qpos.copy(), qvel=data.qvel.copy(), xpos=data.xpos.copy(), bodies=bodies,
                contacts=tuple(sorted(contacts)), **{k: obs[k].copy() for k in ("state", "image", "wrist_image")})


def rollout(task, split, init_id, actions, seed, physics_gpu=None):
    reset_start = time.perf_counter()
    env = LiberoProEnv(task, split=split, seed=seed)
    first_success = None
    try:
        obs = env.reset(init_id=init_id)
        reset_s = time.perf_counter() - reset_start
        if env.main_command != task.main_command:
            raise ValueError("环境的主命令与实验清单不符")
        frames = [snapshot(env, obs)]
        scope = nullcontext({}) if physics_gpu is None else mjx_physics(env, physics_gpu)
        with scope as timing:
            durations = []
            for index, action in enumerate(actions, start=1):
                start = time.perf_counter()
                obs, reward, terminated, truncated = env.step(action)
                durations.append(time.perf_counter() - start)
                frames.append(snapshot(env, obs))
                if terminated and reward > 0:
                    first_success = index
                if terminated or truncated:
                    break
            if physics_gpu is not None and not timing["substeps"]:
                raise RuntimeError("LIBERO 控制期间没有调用 MJX 动力学子步")
            last = frames[-1]
            timing["final_body_positions"] = dict(zip(last["bodies"], last["xpos"].tolist(), strict=True))
            model = env._sim.sim.model
            timing["contact_geom_names"] = {i: model.geom_id2name(i) for frame in frames for pair in frame["contacts"]
                                            for i in pair}
            control_s = sum(durations)
            timing.update(reset_s=reset_s, control_steps=len(durations), control_s=control_s,
                          control_steps_per_s=len(durations) / control_s,
                          control_p50_s=float(np.percentile(durations, 50)), control_p90_s=float(np.percentile(durations, 90)))
        return frames, first_success, timing
    finally:
        env.close()


def compare(native, gpu, *, native_success, mjx_success, state_atol, pixel_mae):
    steps, differences = [], []
    for index, (left, right) in enumerate(zip(native, gpu)):
        if left["bodies"] != right["bodies"]:
            raise ValueError(f"第 {index} 步物体布局无法对应")
        body_err = np.linalg.norm(left["xpos"] - right["xpos"], axis=1)
        body_id = int(np.argmax(body_err))
        row = dict(step=index, contacts_equal=left["contacts"] == right["contacts"],
                   success_equal=(index == native_success) == (index == mjx_success))
        for key in ("state", "qpos", "qvel"):
            row[key + "_max_abs"] = float(np.max(np.abs(left[key] - right[key])))
        for key in ("image", "wrist_image"):
            row[key + "_mae"] = float(np.mean(np.abs(left[key].astype(np.int16) - right[key].astype(np.int16))))
        row["largest_body_position_error"] = dict(body=left["bodies"][body_id], meters=float(body_err[body_id]),
                                                  native=left["xpos"][body_id].tolist(), mjx=right["xpos"][body_id].tolist())
        if not row["contacts_equal"]:
            row.update(native_contacts=left["contacts"], mjx_contacts=right["contacts"])
        if (not row["contacts_equal"] or not row["success_equal"] or body_err[body_id] > state_atol
                or any(row[k + "_max_abs"] > state_atol for k in ("state", "qpos", "qvel"))
                or any(row[k + "_mae"] > pixel_mae for k in ("image", "wrist_image"))):
            differences.append(index)
        steps.append(row)
    unpaired = abs(len(native) - len(gpu))
    if unpaired:
        differences.append(len(steps))
    return dict(first_difference_step=min(differences, default=None), within_tolerances=not differences,
                native_success_step=native_success, mjx_success_step=mjx_success, unpaired_steps=unpaired,
                steps=steps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="第四版实验清单")
    parser.add_argument("--actions", type=Path, required=True, help="既有 T×7 的 .npy 或封存轨迹目录")
    parser.add_argument("--init-id", type=int, required=True, help="与既有动作对应的初态编号")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--seed", type=int, help="原回合使用的随机种子，默认取实验清单的种子")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--physics-gpu", type=int, choices=range(5), help="MJX 使用的进程可见 GPU 序号")
    mode.add_argument("--native-only", action="store_true", help="只计时原生物理及所选 EGL 渲染卡")
    parser.add_argument("--render-gpu", type=int, choices=range(5), help="EGL 渲染卡，默认取实验清单")
    parser.add_argument("--state-atol", type=float, default=1e-4, help="本体、qpos/qvel 及物体位置差的诊断阈值")
    parser.add_argument("--pixel-mae", type=float, default=1., help="每幅 RGB 图像的平均绝对误差阈值 (0–255)")
    parser.add_argument("--output", type=Path, required=True, help="写入新的 JSON 诊断报告")
    args = parser.parse_args(argv)
    if any(not math.isfinite(x) or x < 0 for x in (args.state_atol, args.pixel_mae)):
        parser.error("阈值与设备编号需要是非负有限值")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        report = dict(init_id=args.init_id, split=args.split, physics_gpu=args.physics_gpu,
                      state_atol=args.state_atol, pixel_mae=args.pixel_mae)
        try:
            from configs.task.libero_pro import get_config

            spec = load_config(args.config)
            if args.render_gpu is not None:
                spec["gpu"]["render_gpu"] = args.render_gpu
            report.update(render_gpu=spec["gpu"]["render_gpu"], mode="native_only" if args.native_only else "native_mjx")
            task = dict(get_config())
            task.update(spec["task"], **spec["gpu"], fsdp_devices=spec["fsdp_devices"])
            for field in ("bddl_sha256", "init_sha256"):
                task[field] = spec["environment_provenance"][field]
            configure_egl(os.environ, spec["gpu"])
            os.environ["RSI_RENDER_REPORT"] = str(args.output.with_name(args.output.name + ".renderer.json"))
            actions = read_actions(args.actions)
            seed = spec["seed"] if args.seed is None else args.seed
            report.update(task=task["id"], seed=seed, bddl_sha256=task["bddl_sha256"], init_sha256=task["init_sha256"],
                          action_count=len(actions), actions_sha256=hashlib.sha256(actions.tobytes()).hexdigest())
            inputs = (SimpleNamespace(**task), args.split, args.init_id, actions, seed)
            native, native_success, report["native"] = rollout(*inputs)
            report.update(native_success_step=native_success)
            if args.native_only:
                report["frames"] = [{key: hashlib.sha256(frame[key].tobytes()).hexdigest()
                                     for key in ("qpos", "qvel", "image", "wrist_image")} for frame in native]
            else:
                gpu, gpu_success, report["mjx"] = rollout(*inputs, physics_gpu=args.physics_gpu)
                report["comparison"] = compare(native, gpu, native_success=native_success, mjx_success=gpu_success,
                                               state_atol=args.state_atol, pixel_mae=args.pixel_mae)
            report["status"] = "measured"
        except Exception as error:
            report.update(status="incomplete", error_type=type(error).__name__, reason=str(error))
            json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
            raise
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
