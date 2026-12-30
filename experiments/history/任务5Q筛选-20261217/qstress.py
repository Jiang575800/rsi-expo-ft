"""任务 5 的受扰补充试验。先排 --prepare，训练进程内调用 run，最后由 gate 配对。
严格复演相同前缀并核对物理和相机指纹，避免任务 5 跨进程重载误差。
"""

import argparse
import hashlib
import json
import os
import pickletools
import sys
import time
import zipfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
STRESS = ROOT / "stress"
BASE = ROOT.parent / "rsi-next-task5-prep-1210"
BRANCH = ROOT.parent / "rsi-task5-branches-1216"
CODE = BASE / "baseline-code"
PLAN = "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0"
ACTIONS = "f463f721d77f368a1d9e9f1dd835b6fac3f14f758249ff5dc2737e084b3ddffe"
PRUNED = "ae3b2da8c4a7c3e0079808d929f2164a08b3f6720b8260ae450c9342fc48febc"
RAW = "d1599bfe9235dc009800e12c119c10a51be1ce6ec9b223a202e849fec5d7d49e"
NORM = "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84"
TASK = "libero90_task_5"
IDS = [20 + 5 * i // 2 for i in range(12)]
FRESH = list(range(14, 20))
EXTRA = list(range(50, 74))
HIST = [2, 3, 4, 5, 9, 10, 11, 12, 13, 15, 20, 25]
CONDITIONS = ("等时对照", "横向扰动")
ARMS = ("B", "L", "R", "S", "P", "H", "R2", "E10")
SEED_PAIRS = ((542, 642),)
REPORT = "受扰-260.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def digest(data):
    return hashlib.sha256(stable(data)).hexdigest()


def create(path, data):
    """幂等创建，拒绝覆盖不同内容。"""
    payload = stable(data)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    temp.write_bytes(payload)
    try:
        os.link(temp, path)
    except FileExistsError:
        require(path.read_bytes() == payload, "保护已有记录 " + str(path))
    finally:
        temp.unlink()


def protocol():
    return {
        "用途": "主实验开始后的补充预注册。单独报告固定场景早期偏移恢复，不能推翻原始晋级规则或补作主检验。",
        "初态": IDS,
        "静置步": 10,
        "模拟器种子": 42,
        "首十步来源": HIST,
        "扰动": "按初态顺序取训练清单前12局的前10步，再用5步开爪平移。按序奇偶交替取控制量 y=+0.35 或 -0.35；等时对照 y=0。两种条件均剩185步。记录实际末端位移。",
        "噪声": "以 20261218 折入训练种子和初态编号。每个种子内各臂、各条件相同，种子间独立，重复不增加布局数。",
        "训练种子对": SEED_PAIRS,
        "更新": 260,
        "分组": ARMS,
        "条件": CONDITIONS,
        "判据": "两个训练种子均相对同一对照少成功至少3/12，或受扰减等时对照的增量均比同一对照差至少3/12，提示可重复严重退化。任何一臂缺失、指纹异常、实际偏移不足1厘米、任一种子受扰全臂零成功均不足以下判断。仅作预警，不自动晋级。",
        "官方未筛查": FRESH,
        "原始未剪枝补充": EXTRA,
        "边界": "本任务在线采集含预热0–13，筛查20–49。14–19未发现已筛查证据，原始50–73为未剪枝扩展，两层不合并。仅锁定主终点后另行复测，同任务示范与基座共用，不主张独立任务泛化。",
        "筛查规则": "无策略检验，逐局重置和静置后须有限、未完成、抽屉开启、四种物体均在桌面范围、重复重置状态相同，无效局原编号保留不换样。有效性不保证任务可解。",
        "清单": PLAN,
        "历史动作": ACTIONS,
        "标准初态": PRUNED,
        "扩展初态": RAW,
        "归一化": NORM,
        "代码": sha(Path(__file__)),
    }


def locked_states():
    """仅从官方固定 SHA 的 ndarray 读取原始字节，不反序列化 pickle。"""
    import numpy as np

    name = Path(
        read(BASE / "baseline-180/task.json")["tasks"][0]["demo_path"]
    ).name.removesuffix("_demo.hdf5")
    stem = (
        ROOT.parent
        / "rsi-task2-sol-1209/assets/libero/libero/libero/init_files/libero_90"
        / name
    )
    arrays = []
    for suffix, target, count in [(".pruned_init", PRUNED, 50), (".init", RAW, 100)]:
        path = stem.with_suffix(suffix)
        require(sha(path) == target, "官方初态散列异常")
        with zipfile.ZipFile(path) as file:
            content = file.read("archive/data.pkl")
        (raw,) = [
            a
            for op, a, _ in pickletools.genops(content)
            if op.name == "BINUNICODE" and len(a) > 100
        ]
        arr = np.frombuffer(raw.encode("latin1"), dtype="<f8").reshape(count, 77).copy()
        require(
            np.isfinite(arr).all() and len(np.unique(arr, axis=0)) == count,
            "初态异常或重复",
        )
        arrays.append(arr)
    np.testing.assert_array_equal(arrays[0], arrays[1][:50])
    return arrays[1]


def coverage(states):
    import h5py
    import numpy as np

    task = read(BASE / "baseline-180/task.json")["tasks"][0]
    manifest = read(BASE / "mixed-sft/manifest.json")["data"]
    require(
        task["train_init_ids"] == list(range(14))
        and task["test_init_ids"] == list(range(20, 50)),
        "初态划分变化",
    )
    require(
        manifest["source_sha256"] == task["demo_sha256"] and manifest["episodes"] == 50,
        "示范版本变化",
    )
    seen = {}
    for folder in ("baseline-180", "baseline-frozen-vla-180"):
        data = [
            json.loads(s)
            for s in (BASE / folder / "runs/baseline/episodes.jsonl")
            .read_text()
            .splitlines()
        ]
        ids = sorted({r["init_id"] for r in data})
        require(len(data) == 180 and ids == list(range(14)), "旧在线采集初态变化")
        seen[folder] = ids
    with h5py.File(task["demo_path"], "r") as f:
        demos = np.array(
            [f["data"][f"demo_{i}"].attrs["init_state"] for i in range(50)]
        )
    xy = [10, 11, 17, 18, 24, 25, 31, 32]
    near = np.linalg.norm(states[:, None, xy] - demos[None, :, xy], axis=2).min(axis=1)
    require(np.min(near[FRESH + EXTRA]) > 1e-6, "与示范布局重复")
    return {
        "在线含预热": seen,
        "混合SFT示范": 50,
        "示范散列": manifest["source_sha256"],
        "四对象XY八维最近距离米": {str(i): float(near[i]) for i in FRESH + EXTRA},
        "说明": "示范起点为静置后状态，比较仅用于检出完全重合，无法排除近似布局或更早预训练暴露。",
    }


def trace(env, obs):
    """与旧分支一致，覆盖模拟器状态、控制、预热解、相机和本体。"""
    import numpy as np

    sim = env._sim.sim
    data = sim.data._data
    h = hashlib.sha256()
    for x in (
        sim.get_state().flatten(),
        data.ctrl,
        data.qacc_warmstart,
        data.mocap_pos,
        data.mocap_quat,
        obs["image"],
        obs["wrist_image"],
        obs["state"],
    ):
        v = np.ascontiguousarray(x)
        require(np.isfinite(v).all(), "无效观测或动力学状态")
        h.update(v.tobytes())
    return h.hexdigest()


def new_env(config):
    from expo_ft.env.libero_pro_adapter import LiberoProEnv

    return LiberoProEnv(config, split="test", seed=42)


def flags(env):
    domain = env._sim.env
    goals = {g[0].lower(): g for g in domain.parsed_problem["goal_state"]}
    require(set(goals) == {"in", "close"}, "任务谓词错误")
    return tuple(bool(domain._eval_predicate(goals[g])) for g in ("in", "close"))


def reset_fresh(env, i, states):
    """仅替换本个体内存中的评估状态，绝不更改原始文件、训练配置或训练池。"""
    import numpy as np

    require(i in FRESH + EXTRA, "非注册初态")
    np.testing.assert_array_equal(env._states, states[:50])
    if i in EXTRA:
        env._states = states.copy()
    env.init_ids = (i,)
    obs = env.reset(init_id=i)
    d = env._sim.sim.get_state().flatten()
    require(
        len(d) == 77 and flags(env) == (False, False) and d[38] < -0.08,
        "抽屉或目标关系异常",
    )
    xyz = d[np.array([10, 17, 24, 31])[:, None] + np.arange(3)]
    require(
        np.all((xyz[:, 2] > 0.85) & (xyz[:, 2] < 1.0))
        and np.all(np.abs(xyz[:, :2]) < 0.35),
        "桌面物体异常",
    )
    return obs, trace(env, obs)


def prefixes():
    import numpy as np

    path = BRANCH / "original.npz"
    require(
        sha(path) == ACTIONS and sha(ROOT / "plan.json") == PLAN, "动作或清单来源不同"
    )
    require(
        read(ROOT / "plan.json")["split"]["train_online"][:12] == HIST,
        "前缀未来自训练轨迹",
    )
    out = []
    with np.load(path, allow_pickle=False) as saved:
        for k, (i, j) in enumerate(zip(IDS, HIST, strict=True)):
            head = saved[f"a{j}"][:10].astype(np.float32)
            require(head.shape == (10, 7) and (np.abs(head) <= 1).all(), "历史动作无效")
            for tag in CONDITIONS:
                offset = (1 - 2 * (k % 2)) * 0.35 if tag == CONDITIONS[1] else 0.0
                block = head.tolist() + [[0.0, offset, 0.0, 0.0, 0.0, 0.0, -1.0]] * 5
                out.append({"初态": i, "训练轨迹": j, "条件": tag, "动作": block})
    return out


def replay(env, item):
    import numpy as np

    obs = env.reset(init_id=item["初态"])
    start = trace(env, obs)
    for a in item["动作"]:
        obs, _, stop, timeout = env.step(np.array(a, dtype=np.float32))
        require(not stop and not timeout, "受扰前缀已终止")
    require(env._steps == 15 and flags(env) == (False, False), "受扰时点或谓词错误")
    return obs, {
        "复位": start,
        "快照": trace(env, obs),
        "末端": obs["state"][:3].tolist(),
    }


def prepare():
    import numpy as np

    sys.path.insert(0, str(CODE))
    cfg = SimpleNamespace(**read(BASE / "baseline-180/task.json")["tasks"][0])
    cfg.image_size, cfg.control_hz = 256, 20
    require(
        cfg.id == TASK
        and cfg.init_sha256 == PRUNED
        and cfg.eval_max_episode_steps == 200,
        "任务配置错误",
    )
    started = time.monotonic()
    create(STRESS / "注册.json", protocol())
    states = locked_states()
    coverage_info = coverage(states)
    shots = []
    for item in prefixes():
        with closing(new_env(cfg)) as env:
            _, snap = replay(env, item)
        shots.append({**item, **snap})
    shifts = []
    for a, b in zip(shots[::2], shots[1::2], strict=True):
        require(
            a["复位"] == b["复位"] and a["快照"] != b["快照"],
            "受扰与对照不构成有效配对",
        )
        shifts.append(float(np.linalg.norm(np.subtract(a["末端"], b["末端"]))))
    require(min(shifts) >= 0.01, "实测偏移不足一厘米")
    print("偏移米", shifts, flush=True)
    candidates = []
    for i in FRESH + EXTRA:
        fingerprints = []
        reason = ""
        try:
            for _ in range(2):
                with closing(new_env(cfg)) as env:
                    _, fp = reset_fresh(env, i, states)
                    fingerprints.append(fp)
            require(fingerprints[0] == fingerprints[1], "复位不能复现")
        except ValueError as e:
            reason = str(e)
        candidates.append(
            {
                "初态": i,
                "层": "官方" if i in FRESH else "未剪枝",
                "有效": not reason,
                "原因": reason,
                "复位": fingerprints,
            }
        )
    require(any(c["有效"] for c in candidates), "全部初态异常，需要单独检查")
    result = {
        "注册散列": digest(protocol()),
        "覆盖": coverage_info,
        "候选": candidates,
        "快照": shots,
        "快照散列": digest(shots),
        "实测偏移米": shifts,
    }
    create(STRESS / "准备.json", result)
    print(
        "已准备",
        len(shots),
        "有效布局",
        sum(c["有效"] for c in candidates),
        "耗时",
        time.monotonic() - started,
        flush=True,
    )


def prepared():
    pack = read(STRESS / "准备.json")
    require(
        pack["注册散列"] == digest(protocol()) == sha(STRESS / "注册.json")
        and pack["快照散列"] == digest(pack["快照"]),
        "快照散列或注册版本不同",
    )
    require(
        [(t["初态"], t["条件"]) for t in pack["快照"]]
        == [(i, c) for i in IDS for c in CONDITIONS],
        "快照缺项",
    )
    require(
        len(pack["实测偏移米"]) == len(IDS) and min(pack["实测偏移米"]) >= 0.01,
        "受扰不足",
    )
    return pack


def play(model, env, obs, seed, i, total=15, only_base=True):
    import jax
    import numpy as np

    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(20261218), seed), i)
    agent = model.replace(rng=key)
    keys = []
    actions = hashlib.sha256()
    row = {
        "初态": i,
        "入屉": None,
        "关屉": None,
        "步": total,
        "首键": np.asarray(key).tolist(),
    }
    while row["步"] < 200:
        keys.append(np.asarray(jax.random.key_data(agent.rng)).tolist())
        plan, agent, _ = agent.sample_actions(
            {**obs, "rsi_task_id": 0}, only_base_actions=only_base
        )
        plan = np.asarray(plan)
        require(plan.shape == (10, 7) and np.isfinite(plan).all(), "非预期策略输出")
        if row["步"] == total:
            row["首块"] = plan[:5].tolist()
        for action in plan[:5]:
            action = np.clip(action, -1, 1).astype(np.float32)
            actions.update(action.tobytes())
            obs, _, suc, timeout = env.step(action)
            row["步"] += 1
            inside, closed = flags(env)
            require(
                suc == (inside and closed) and row["步"] == env._steps,
                "动作时钟或任务谓词错误",
            )
            if inside and row["入屉"] is None:
                row["入屉"] = row["步"]
            if closed and row["关屉"] is None:
                row["关屉"] = row["步"]
            if suc or timeout:
                require(bool(suc) or row["步"] == 200, "提前终止")
                row.update(
                    {
                        "成功": bool(suc),
                        "超时": bool(timeout),
                        "恢复步": row["步"] - total,
                        "动作摘要": actions.hexdigest(),
                        "逐块随机键": keys,
                    }
                )
                return row
    raise ValueError("缺少终止信号")


def run(agent, task, folder, update, seed, arm):
    """仅在预注册训练种子的常规评估完成后调用，保留异常，不回滚有效常规结果。"""
    import numpy as np

    folder = Path(folder)
    started = time.monotonic()
    rows = []
    report = {
        "组": folder.name,
        "训练种子": int(seed),
        "更新": int(update),
        "臂": arm,
        "逐局": rows,
        "通过": False,
    }
    state = np.random.get_state()
    try:
        require(
            seed in sum(SEED_PAIRS, ())
            and arm in ARMS
            and update == 260
            and int(agent.actor_train_state.step) == update,
            "受扰预注册范围不符",
        )
        require(
            task.id == TASK
            and task.config.eval_max_episode_steps == 200
            and agent.replan_steps == 5,
            "受扰任务参数不符",
        )
        pre = read(folder / "预检.json")
        require(
            pre["归一化散列"] == NORM
            and pre["屏蔽"]["屏蔽组"] == arm
            and pre["训练种子"] == seed,
            "归一化、臂或训练种子变化",
        )
        require(read(folder / "评估-260.json")["局数"] == 30, "应先完成常规评估")
        pack = prepared()
        report.update(
            {
                "注册散列": pack["注册散列"],
                "快照散列": pack["快照散列"],
                "归一化散列": NORM,
                "LoRA散列": read(folder / "诊断-260.json")["LoRA散列"],
            }
        )
        model = agent.cache_infer_params()
        for snap in pack["快照"]:
            with closing(new_env(task.config)) as env:
                obs, current = replay(env, snap)
                require(
                    all(snap[k] == v for k, v in current.items()),
                    "不同臂的起点未实现逐位复现",
                )
                row = play(model, env, obs, seed, snap["初态"])
                rows.append({**row, "条件": snap["条件"], "快照": current["快照"]})
        sham, disturb = (
            {r["初态"] for r in rows if r["条件"] == c and r["成功"]}
            for c in CONDITIONS
        )
        report.update(
            {
                "初态数": len(IDS),
                "扰动成功": len(disturb),
                "对照成功": len(sham),
                "扰动独胜": sorted(disturb - sham),
                "扰动独负": sorted(sham - disturb),
                "通过": True,
            }
        )
    except Exception as exc:  # noqa: BLE001  补充复测故障单独留证，不能覆盖主指标
        report["错误"] = str(exc)[:360]
        report["错误类型"] = type(exc).__name__
    finally:
        np.random.set_state(state)
    report["秒"] = time.monotonic() - started
    create(folder / REPORT, report)
    print("受扰独立报告", {k: v for k, v in report.items() if k != "逐局"}, flush=True)
    return report["秒"]


def compare(pack, groups, method, random):
    """受扰辅助诊断，表内重复均以初态配对，缺失时拒绝出结论。"""
    require(tuple(sorted(groups)) in SEED_PAIRS, "缺少预登记的两个独立种子")
    require((method, random) in (("L", "R"), ("S", "P"), ("L", "R2")), "未配对的规则")
    stats = {}
    common = {}
    seedkeys = set()
    for seed, arms in sorted(groups.items()):
        values = {}
        for a in ("B", method, random):
            rep = arms[a]
            require(
                rep["通过"]
                and rep["更新"] == 260
                and rep["训练种子"] == seed
                and rep["臂"] == a
                and rep["归一化散列"] == NORM
                and rep["注册散列"] == pack["注册散列"]
                and rep["快照散列"] == pack["快照散列"],
                "回执内容不完整或版本不一致",
            )
            wins = {tag: set() for tag in CONDITIONS}
            for row, s in zip(rep["逐局"], pack["快照"], strict=True):
                i, c = row["初态"], row["条件"]
                require(
                    (i, c, row["快照"]) == (s["初态"], s["条件"], s["快照"]), "快照偏离"
                )
                require(
                    isinstance(row["成功"], bool)
                    and 15 < row["步"] <= 200
                    and (row["成功"] or row["步"] == 200),
                    "不完整回合",
                )
                keys = row["逐块随机键"]
                require(
                    len(keys) == (row["步"] - 15 + 4) // 5 and keys[0] == row["首键"],
                    "随机数记录不全",
                )
                marker = (seed, i)
                if marker not in common:
                    key = tuple(keys[0])
                    require(key not in seedkeys, "独立种子或布局之间复用了键")
                    seedkeys.add(key)
                prior = common.get(marker, [])
                n = min(len(keys), len(prior))
                require(keys[:n] == prior[:n], "同种子、同初态未共用后续噪声")
                if len(keys) > len(prior):
                    common[marker] = keys
                if row["成功"]:
                    wins[c].add(i)
            x, y = (wins[c] for c in CONDITIONS)
            require(
                (len(x), len(y)) == (rep["对照成功"], rep["扰动成功"]), "成功统计不符"
            )
            values[a] = (x, y)
        require(any(v[1] for v in values.values()), "受扰全臂零成功，地板效应")
        x, y = values[method]
        stats[seed] = {}
        for ctrl in ("B", random):
            u, v = values[ctrl]
            stats[seed][ctrl] = {
                "受扰差": len(y) - len(v),
                "等时差": len(x) - len(u),
                "差中差": len(y) - len(v) - len(x) + len(u),
                "受扰独胜": sorted(y - v),
                "受扰独负": sorted(v - y),
            }
    danger = [
        (a, field)
        for a in ("B", random)
        for field in ("受扰差", "差中差")
        if all(r[a][field] <= -3 for r in stats.values())
    ]
    return {
        "通过": not bool(danger),
        "严重退化": bool(danger),
        "触发项": danger,
        "逐种子": stats,
        "说明": "受扰复核存在重复退化。"
        if danger
        else "未触发预警。12个重复布局统计效力有限，不能证明恢复等效或用于主实验晋级。",
    }


def gate(groups, method="L", random="R"):
    try:
        reports = {}
        for seed, arms in groups.items():
            reports[seed] = {}
            for a in ("B", method, random):
                directory = Path(arms[a])
                result = read(directory / REPORT)
                require(
                    result["组"] == directory.name
                    and result["LoRA散列"]
                    == read(directory / "诊断-260.json")["LoRA散列"]
                    and read(directory / "完成.json")["更新"] >= 260,
                    "训练结果不完整",
                )
                reports[seed][a] = result
        return compare(prepared(), reports, method, random)
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        return {
            "通过": False,
            "严重退化": None,
            "说明": "受扰证据不可比或不完整 " + str(exc)[:300],
            "逐种子": {},
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true", required=True)
    p.parse_args()
    prepare()
