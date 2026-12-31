"""在原任务目录运行。独立硬复位，原局和每个单独跳步分支均重放至结束，不写入回放。"""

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
import math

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


parser = argparse.ArgumentParser()
parser.add_argument("plan")
parser.add_argument("shard", type=int)
parser.add_argument("total", type=int)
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


def observe(raw):
    quat = np.asarray(raw["robot0_eef_quat"], dtype=np.float32)
    w = np.clip(quat[3], -1.0, 1.0)
    den = math.sqrt(1 - w * w)
    rot = quat[:3] * (2 * math.acos(w) / den) if den > 1e-10 else np.zeros(3)
    return np.concatenate(
        [raw["robot0_eef_pos"], rot, raw["robot0_gripper_qpos"]]
    ).astype(np.float32)


def trial(j, states, actions, skip):
    row = log[j - 1]
    env = new_env()
    try:
        env.seed(41 + j)
        for attempt in range(10):
            try:
                env.env.reset()
                break
            except RandomizationError:
                if attempt == 9:
                    raise
        raw = env.set_init_state(initial[row["init_id"]])
        for _ in range(task["settle_steps"]):
            raw, _, _, _ = env.step([0.0] * 6 + [-1.0])
        goals = {g[0].lower(): g for g in env.env.parsed_problem["goal_state"]}
        assert set(goals) == {"in", "close"}
        count = 0
        first = None
        last = None
        pose = []
        for k, a in enumerate(actions):
            if skip is None or k <= skip:
                assert np.array_equal(observe(raw), states[k]), (j, k, skip)
            if k == skip:
                sim = env.env.sim
                pose = hashlib.sha256(
                    np.concatenate([sim.data.qpos, sim.data.qvel]).tobytes()
                ).hexdigest()
            if skip is not None and skip <= k < skip + 5:
                continue
            raw, _, done, _ = env.step(a.tolist())
            count += 1
            inside = bool(env.env._eval_predicate(goals["in"]))
            closed = bool(env.env._eval_predicate(goals["close"]))
            assert bool(done) == (inside and closed)
            if inside and first is None:
                first = count
            if inside and closed:
                last = count
                break
        if skip is None:
            assert last == len(actions)
        return {
            "跳前步": skip,
            "首次入屉": first,
            "成功步": last,
            "执行步": count,
            "分支位置速度散列": pose or None,
        }
    finally:
        env.close()


plan = json.loads(args.plan)
with ThreadPoolExecutor(max_workers=2) as pool:
    for seq, (j, near, lift, sha) in enumerate(plan):
        if seq % args.total != args.shard:
            continue
        row = log[j - 1]
        assert row["success"]
        entries = list(
            pool.map(read_step, range(row["step"] - row["steps"] + 1, row["step"] + 1))
        )
        states, actions, r, d = map(np.asarray, zip(*entries))
        assert hashlib.sha256(actions.tobytes()).hexdigest() == sha
        assert r[-1] == 1 and d[-1] and not (r[:-1].any() or d[:-1].any())
        stops = [None, 0, 25] + list(range((near + 4) // 5 * 5, lift - 4, 5))
        variants = [trial(j, states, actions, k) for k in stops]
        result = {"局": j, "初态": row["init_id"], "动作散列": sha, "分支": variants}
        print("DATA", json.dumps(result, ensure_ascii=False), flush=True)
