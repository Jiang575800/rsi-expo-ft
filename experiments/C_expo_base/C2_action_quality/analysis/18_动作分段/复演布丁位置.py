"""复演原双关成功局，取静置后及每个控制步后的物体、手、抽屉位置与姿态。只读无渲染。"""

import argparse
import hashlib
import json
import os
import pickletools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    JAX_PLATFORMS="cpu",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="2",
    NUMBA_NUM_THREADS="1",
)
import h5py
import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs.env_wrapper import ControlEnv
from robosuite.utils.errors import RandomizationError


def read_step(i):
    # 只提取记录尾部的定长数组与标量，忽略图像，不执行 pickle。
    with (run / "checkpoints" / "buffers" / f"{i:012d}.pkl").open("rb") as f:
        f.seek(-512, 2)
        tail = f.read()
    ops = list(pickletools.genops(tail[tail.index(b"\x8c\x05state") :]))
    arrays = [
        np.frombuffer(v, dtype="<f4") for op, v, k in ops if op.name == "BYTEARRAY8"
    ]
    assert [a.size for a in arrays] == [8, 7] and all(
        np.isfinite(a).all() for a in arrays
    )
    names = {v: j for j, (op, v, k) in enumerate(ops) if op.name == "SHORT_BINUNICODE"}
    reward = ops[names["rewards"] + 2][1]
    done = ops[names["dones"] + 2][0].name
    assert done in ("NEWFALSE", "NEWTRUE")
    return arrays[0], arrays[1], reward, done == "NEWTRUE"


def runs(flags):
    z = np.diff([0] + [int(x) for x in flags] + [0])
    return list(zip(np.where(z == 1)[0].tolist(), (np.where(z == -1)[0] - 1).tolist()))


def metrics(actions, states):
    d = np.linalg.norm(np.diff(actions[:, :3], axis=0), axis=1)
    delta = np.linalg.norm(np.diff(states[:, :3], axis=0), axis=1)
    g = (actions[:, 6] > 0).astype(int)
    switches = (np.flatnonzero(np.diff(g)) + 2).tolist()
    return {
        "步数": len(actions),
        "平移动作相邻差均值": float(np.mean(d)),
        "夹爪符号切换步": switches,
        "末端路径长度": float(np.sum(delta)),
        "平移动作边界步": int(np.sum((abs(actions[:, :3]) >= 0.99999).any(1))),
        "平移动作相邻差分块均值": [
            float(x.mean()) for x in [d[4::5], d[np.arange(len(d)) % 5 != 4]]
        ],
        "低位移窗口起点": (
            np.flatnonzero(np.convolve(delta, np.ones(5), "valid") < 0.005)
        ).tolist(),
    }


def replay(i, row):
    idx = row["init_id"]
    seq = list(
        pool.map(read_step, range(row["step"] - row["steps"] + 1, row["step"] + 1))
    )
    states, actions, r, d = map(np.asarray, zip(*seq))
    assert r[-1] == 1 and d[-1] and not (r[:-1].any() or d[:-1].any())
    env.seed(42 + i)
    for attempt in range(10):
        try:
            env.env.reset()
            break
        except RandomizationError:
            if attempt == 9:
                raise
    raw = env.set_init_state(initial[idx])
    for j in range(task["settle_steps"]):
        raw, _, _, _ = env.step([0.0] * 6 + [-1.0])

    def values():
        return [bool(env.env._eval_predicate(g)) for g in ordered]

    def frame():
        sim = env.env.sim
        return np.concatenate(
            [
                raw["robot0_eef_pos"],
                raw["chocolate_pudding_1_pos"],
                sim.data.get_body_xpos("wooden_cabinet_1_cabinet_top"),
                raw["robot0_gripper_qpos"],
                raw["robot0_eef_quat"],
                raw["chocolate_pudding_1_quat"],
            ]
        ).tolist()

    trace = [frame()]
    truth = [values()]
    err = []
    for j, action in enumerate(actions):
        quat = np.asarray(raw["robot0_eef_quat"], dtype=np.float32)
        import math

        w = np.clip(quat[3], -1.0, 1.0)
        den = math.sqrt(1 - w * w)
        rot = quat[:3] * (2 * math.acos(w) / den) if den > 1e-10 else np.zeros(3)
        now = np.concatenate(
            [raw["robot0_eef_pos"], rot, raw["robot0_gripper_qpos"]]
        ).astype(np.float32)
        err.append(float(np.max(abs(now - states[j]))))
        raw, _, done, _ = env.step(action.tolist())
        truth.append(values())
        trace.append(frame())
        assert bool(done) == all(truth[-1])
    x, y = np.array(truth).T
    assert max(err) == 0.0 and runs(x & y) == [(len(actions), len(actions))]
    import base64
    import zlib

    compact = np.rint(np.asarray(trace) * 10000).astype("<i2")
    assert np.max(np.abs(compact / 10000.0 - trace)) <= 0.000051
    assert compact.shape == (len(actions) + 1, 19)
    delta = np.diff(compact, axis=0, prepend=np.zeros((1, 19), dtype="<i2"))
    payload = base64.b64encode(zlib.compress(delta.tobytes(), 9)).decode()
    for off in range(0, len(payload), 1200):
        print("XYZ", i + 1, off, payload[off : off + 1200], flush=True)
    return dict(
        训练局=i + 1,
        初态=idx,
        动作散列=hashlib.sha256(actions.tobytes()).hexdigest(),
        本体最大误差=max(err),
        本体首次超差=next((k for k, v in enumerate(err) if v > 1e-6), None),
        入屉=runs(x),
        关屉=runs(y),
        完成=runs(x & y),
        **metrics(actions, states),
    )


parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, default=1)
parser.add_argument("--end", type=int, default=180)
parser.add_argument("--demos", action="store_true")
args = parser.parse_args()
base = Path("baseline-180")
run = base / "runs" / "baseline"
task = json.loads((base / "task.json").read_text())["tasks"][0]
log = list(map(json.loads, (run / "episodes.jsonl").read_text().splitlines()))
suite = benchmark.get_benchmark_dict()[task["train_suite"]]()
spec = suite.get_task(task["task_id"])
bddl = Path(get_libero_path("bddl_files")) / spec.problem_folder / spec.bddl_file
init = (
    Path(get_libero_path("init_states")) / spec.problem_folder / spec.init_states_file
)
for path, field in ((bddl, "bddl_sha256"), (init, "init_sha256")):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == task[field]
initial = np.asarray(torch.load(init, map_location="cpu", weights_only=False))


def new_env():
    return ControlEnv(
        bddl_file_name=str(bddl),
        use_camera_obs=False,
        has_offscreen_renderer=False,
        control_freq=20,
        horizon=211,
        ignore_done=True,
        hard_reset=True,
    )


env = new_env()
goals = env.env.parsed_problem["goal_state"]
ordered = [next(g for g in goals if g[0].lower() == name) for name in ("in", "close")]
print("目标", ordered, flush=True)
if args.demos:
    with h5py.File(task["demo_path"], "r") as f:
        offset = int("macros_image_convention" in f["data"].attrs)
        for j in task["demo_ids"]:
            t = f["data"][f"demo_{j}"]
            actions = np.asarray(t["actions"][offset:], np.float32)
            states = np.asarray(t["obs"]["ee_states"][: len(actions)], np.float32)
            assert t["rewards"][-1] == 1 and t["dones"][-1] == 1
            print(
                "DATA",
                json.dumps(
                    dict(示范=j, **metrics(actions, states)), ensure_ascii=False
                ),
                flush=True,
            )
with ThreadPoolExecutor(max_workers=6) as pool:
    for i, row in enumerate(log):
        if args.start <= i + 1 <= args.end and row["success"]:
            env.close()
            env = new_env()
            print("DATA", json.dumps(replay(i, row), ensure_ascii=False), flush=True)
env.close()
