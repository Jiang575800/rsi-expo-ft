"""用相同的 30 条 LIBERO 原示范，为入屉与入屉并关屉分别截到首次成功。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


SOURCE = Path("/trisol/output/rsi-next-task5-prep-1210/baseline-180/task.json")
EXPECTED = "e23efb1756fb887e375f6b5452e38d64a9e6e3059d95d7d58e3656e6f7a00754"
BDDL = "f6438ca7aa12c288cc491844c5af26e06777a85c1a9ec7a65f62fbf14f9bf838"
SHORT = "put the chocolate pudding in the top drawer of the cabinet"
MENU = {"5S": SHORT, "5L": SHORT + " and close it"}
IDS = list(range(30))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def first_hits(events):
    # states[1] 是可用轨迹的起点，尚未执行 actions[1]。首次命中的下标即有效动作数。
    short = None
    for t, (inside, closed) in enumerate(events):
        if inside:
            if short is None:
                short = t
            if closed:
                if not 10 <= short < t:
                    raise ValueError(f"首个 In 与 In∧Close 间隔异常 {short}, {t}")
                return {"5S": short, "5L": t}
    raise ValueError("未从原示范状态核验到 In∧Close")


def inspect_demo(env, goals, demo, index):
    import numpy as np

    n = len(demo["actions"])
    states = demo["states"][1:]
    q = np.concatenate([demo["obs/joint_states"][:-1], demo["obs/gripper_states"][:-1]], axis=1)
    error = float(np.max(np.abs(states[:, 1:10] - q)))
    if len(states) != n - 1 or not error <= 1e-6:
        raise ValueError(f"demo_{index} 状态和观测错位 {error}")
    for k in ("rewards", "dones"):
        arr = demo[k][:]
        if len(arr) != n or arr[-1] != 1 or np.any(arr[:-1]):
            raise ValueError(f"demo_{index} 原示范终止标记异常 {k}")

    def replay():
        for s in states:
            env.set_state(s)
            env.env.sim.forward()
            yield tuple(bool(env.env._eval_predicate(goals[k])) for k in ("in", "close"))

    lengths = first_hits(replay())
    return dict(demo_id=index, source_rows=n, max_qpos_error=error, steps=lengths,
                first_state_index={k: v + 1 for k, v in lengths.items()})


def copy_demo(src, dst, count):
    # 仍保留原始格式。adapter 仅读取 actions[1:count]，与 obs[:count-1] 一一匹配。
    dst.attrs.update(src.attrs)
    dst.attrs["num_samples"] = count
    for key, dataset in src.items():
        if key == "obs":
            obs = dst.create_group("obs")
            obs.attrs.update(dataset.attrs)
            for name, x in dataset.items():
                obs.create_dataset(name, data=x[:count])
        else:
            arr = dataset[:count]
            if key in ("rewards", "dones"):
                arr[:] = 0
                arr[-1] = 1
            dst.create_dataset(key, data=arr)


def audit(task, data):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    spec = benchmark.get_benchmark_dict()[task["train_suite"]]().get_task(task["task_id"])
    bddl = Path(get_libero_path("bddl_files")) / spec.problem_folder / spec.bddl_file
    if sha(bddl) != BDDL or task["bddl_sha256"] != BDDL:
        raise ValueError("任务 5 BDDL 校验失败")
    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_offscreen_renderer=False,
                     control_freq=20, horizon=211, ignore_done=True, hard_reset=True)
    records = []
    try:
        env.seed(42)
        env.env.reset()
        goals = {g[0].lower(): g for g in env.env.parsed_problem["goal_state"]}
        if set(goals) != {"in", "close"}:
            raise ValueError(f"任务 5 目标不匹配 {goals}")
        for i in IDS:
            record = inspect_demo(env, goals, data[f"demo_{i}"], i)
            records.append(record)
            print("状态复核", record, flush=True)
    finally:
        env.close()
    return records, goals


def prepare(source, out):
    import h5py
    from expo_ft.env.libero_pro_adapter import iter_demo_episodes

    task = json.loads(source.read_text())["tasks"][0]
    if (task["task_id"] != 5 or task["train_suite"] != "libero_90" or task["main_command"] != MENU["5L"]
            or task["demo_ids"] != IDS or task["demo_sha256"] != EXPECTED or sha(task["demo_path"]) != EXPECTED):
        raise ValueError("任务 5 来源校验失败")
    out.parent.mkdir(parents=True, exist_ok=True)
    if (out / "receipt.json").is_file():
        old = json.loads((out / "receipt.json").read_text())
        if (old["script_sha256"] != sha(__file__) or old["manifest_sha256"] != sha(source)
                or any(old["files"][k] != sha(out / k) for k in old["files"])):
            raise ValueError("现有目录与本次输入不匹配，拒绝覆盖")
        print("沿用已核验的数据", out)
        return
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    tmp = Path(tempfile.mkdtemp(dir=out.parent, prefix=".prepare5-"))
    files = {}
    with h5py.File(task["demo_path"], "r") as h:
        data = h["data"]
        info = json.loads(data.attrs["problem_info"])
        if "macros_image_convention" not in data.attrs or info["language_instruction"] != MENU["5L"]:
            raise ValueError("原始 LIBERO 示范格式不匹配")
        records, goals = audit(task, data)
        for tag, command in MENU.items():
            path = tmp / f"{tag}.hdf5"
            with h5py.File(path, "x") as product:
                group = product.create_group("data")
                group.attrs.update(data.attrs)
                group.attrs["problem_info"] = json.dumps(dict(info, language_instruction=command))
                group.attrs["num_demos"] = len(IDS)
                group.attrs["total"] = sum(r["steps"][tag] + 1 for r in records)
                for r in records:
                    name = f"demo_{r['demo_id']}"
                    copy_demo(data[name], group.create_group(name), r["steps"][tag] + 1)
            lengths = [len(e) for e in iter_demo_episodes(path, command, demo_ids=IDS)]
            if lengths != [r["steps"][tag] for r in records]:
                raise ValueError(f"{tag} 观测动作对齐失败")
            files[path.name] = sha(path)
            conf = dict(task, main_command=command, demo_path=str(out / path.name),
                        demo_sha256=files[path.name], fsdp_devices=2, render_gpu=1)
            conf.pop("demo_url", None)
            meta = tmp / f"{tag}.json"
            dump(meta, {"tasks": [conf]})
            files[meta.name] = sha(meta)
    dump(tmp / "receipt.json", dict(source=task["demo_path"], source_sha256=EXPECTED,
         manifest_sha256=sha(source), script_sha256=sha(__file__), bddl_sha256=BDDL, goals=goals,
         menu=MENU, demo_ids=IDS, records=records, files=files, horizon=10,
         alignment="obs[t-1] -> actions[t], t=1..steps, terminal=states[steps+1]"))
    tmp.rename(out)
    print("示范已核验", out, files, flush=True)


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", NUMBA_NUM_THREADS="1")
    os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output.resolve())
