"""同一个成功回放决策点五路分支。冻结初始 SFT 接管，计时从原局第零步开始。

--audit 仅核对登记、缓存与旧分支。--rep 1 --pilot 验收一个五臂试验。
同一调用内 --gpus 3 仅在先导通过后将预登记起点按整组分到三卡。
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "rsi-task5-q72-1217"
PREP = ROOT.parent / "rsi-next-task5-prep-1210"
RAW = ROOT.parent / "rsi-task5-branches-1216" / "original.npz"
OUT = ROOT / "branches"
PLAN = "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0"
SCORE = "c6e0295bec3c82e12b1ee12603289b02a1844f09571c037edd88cf42435ad4d2"
CONTRACT = "81c3c1332a474ac77485e5688b4a2133d3ac5b73197dc71914ffd712f43de875"
PAIRS = "a66a83ea64494eb40392599625abf32ee4d0df06f250e5fadf5651449bbd092a"
ACTIONS = "f463f721d77f368a1d9e9f1dd835b6fac3f14f758249ff5dc2737e084b3ddffe"
SEED = 202612180
STAGES = ("接近", "近物", "搬运", "关屉")
ARMS = ("B", "T", "U", "D")
BOOT = 5000


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(*xs):
    h = hashlib.sha256()
    for x in xs:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def stable(x):
    return json.dumps(
        x, allow_nan=False, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def save(p, x):
    data = stable(x)
    p.parent.mkdir(exist_ok=True, parents=True)
    require(
        not p.is_symlink() and p.resolve().is_relative_to(OUT.resolve()), "输出路径越界"
    )
    if p.exists():
        require(p.read_bytes() == data, f"已登记的文件不同，拒绝覆盖 {p.name}")
        return
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{time.time_ns()}")
    try:
        with tmp.open("xb") as f:
            f.write(data)
        os.link(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def probabilities(q, tau):
    q = np.asarray(q, dtype=np.float64)
    require(
        q.shape == (5,) and np.isfinite(q).all() and np.isfinite(tau) and tau > 0,
        "分数或温度错误",
    )
    base, candidates = q[0], q[1:]
    mean = candidates.mean()
    require(base < mean, "不满足门控条件")
    w = np.where(candidates >= mean, np.exp((candidates - candidates.max()) / tau), 0.0)
    return int(candidates.argmax()), w / w.sum()


def check_sources():
    for p, h in [
        (OLD / "plan.json", PLAN),
        (OLD / "qscore.json", SCORE),
        (OLD / "qscore_contract.json", CONTRACT),
        (OLD / "qscore_pairs.json", PAIRS),
        (RAW, ACTIONS),
    ]:
        require(sha(p) == h, "来源变更 " + p.name)
    m = read(ROOT / "manifest.json")
    require(
        (m["plan_sha"], m["contract_sha"], m["score_sha"]) == (PLAN, CONTRACT, SCORE),
        "清单与已锁定版本不符",
    )
    scores = read(OLD / "qscore.json")
    split = read(OLD / "plan.json")["split"]
    old = read(OLD / "qscore_pairs.json")
    picks = m["branch"]
    require(
        len(picks) == 24
        and len({x["row"] for x in picks}) == 24
        and Counter(x["phase"] for x in picks) == {k: 6 for k in range(4)},
        "预登记不是四阶段各六个不同的起点",
    )
    require(len(scores) == len(m["blocks"]) == 435, "训练边界数不符")
    old_keys = {(x["episode"], x["start"], x["rep"]) for x in old}
    require(
        len(old_keys) == len(old) == 642 and sum(r < 3 for j, t, r in old_keys) == 552,
        "历史主分支或加测不完整",
    )
    index = {x["row"]: x for x in scores}
    byrow = {x["row"]: x for x in m["blocks"]}
    ranges = dict(
        zip(split["train_online"], split["ranges"]["train_online"], strict=True)
    )
    source = {}
    inventory = []
    with np.load(RAW, allow_pickle=False) as original:
        for x in picks:
            key = x["row"]
            j = x["episode"]
            t = x["start"]
            require(
                x["gate"]
                and x["exposure"] > 0
                and t % 5 == 0
                and x["remaining"] >= 5
                and j in ranges
                and j not in split["val_online"] + split["val_seen_online"],
                "起点不在锁定训练集",
            )
            a, b = ranges[j]
            require(
                key == a + t
                and key + 5 <= b
                and x["phase"]
                == np.searchsorted(split["online_edges"][str(j)], t, side="right"),
                "时间或阶段不符",
            )
            for field in (
                "episode",
                "phase",
                "start",
                "init",
                "row",
                "action_sha",
                "q",
                "ref_q",
            ):
                require(
                    x[field] == byrow[key][field] == index[key][field],
                    "清单与原始缓存行不符",
                )
            require(
                all(
                    x[f] == byrow[key][f]
                    for f in ("gate", "weights", "top", "exposure")
                ),
                "分支覆盖与主清单不符",
            )
            cache = OLD / "qscore_cache" / f"{j:03d}-{t:03d}.json"
            require(sha(cache) == m["cache_sha"][cache.name], "预登记缓存变更")
            orig = read(cache)
            require(
                orig["row"] == index[key] and orig["contract"] == CONTRACT,
                "缓存来源不符",
            )
            q = orig["scores"]["main"]["q"][:5]
            require(q == [x["q"], *x["ref_q"]], "候选索引错位")
            top, w = probabilities(q, m["tau"])
            require(
                top == x["top"] and np.allclose(x["weights"], w, rtol=1e-6, atol=1e-8),
                "Top-1 或 D 不符",
            )
            rec = original[f"a{j}"][t : t + 5]
            require(
                digest(rec) == digest(np.array(orig["raw"], "<f4")) == x["action_sha"],
                "原始动作不一致",
            )
            c = np.clip(np.asarray(orig["sft_raw"], dtype="<f4"), -1, 1)
            require(c.shape == (4, 5, 7) and np.isfinite(c).all(), "候选形状错误")
            hist = [v for v in old if (v["episode"], v["start"]) == (j, t)]
            matches = [
                v for v in hist if v["alternative_hash"] in {digest(a) for a in c}
            ]
            require(
                all(
                    v["in_train"]
                    and v["original_hash"] == x["action_sha"]
                    and v["init"] == x["init"]
                    and v["match_original_images"]
                    for v in hist
                )
                and len({v["fingerprint"] for v in hist}) <= 1,
                "历史快照或动作不符",
            )
            source[key] = {"cache": orig, "history": hist, "clipped": c}
            inventory.append(
                {
                    "row": key,
                    "episode": j,
                    "init": x["init"],
                    "phase": x["phase"],
                    "start": t,
                    "cache_sha": sha(cache),
                    "actions": [digest(rec), *[digest(a) for a in c]],
                    "old_main": sum(v["rep"] < 3 for v in hist),
                    "old_extra": sum(v["rep"] >= 3 for v in hist),
                    "matching_action_count": len(matches),
                    "old_start": hist[0]["fingerprint"] if hist else None,
                }
            )
    audit = {
        "manifest_sha": sha(ROOT / "manifest.json"),
        "plan_sha": PLAN,
        "score_sha": SCORE,
        "contract_sha": CONTRACT,
        "original_sha": ACTIONS,
        "pairs_sha": PAIRS,
        "old_main": 552,
        "old_extra": 90,
        "old_reused_outcomes": 0,
        "episodes": len({x["episode"] for x in picks}),
        "layouts": len({x["init"] for x in picks}),
        "states_with_old_fingerprint": sum(
            x["old_start"] is not None for x in inventory
        ),
        "same_action_pairs": sum(x["matching_action_count"] for x in inventory),
        "states": inventory,
        "design": "24个预登记训练起点，每阶段6个。旧分支仅核对状态和执行块，所有五臂重新闭环。Top-1、D 和均匀 U 由四个候选的实际结果得到，禁止用 Q 作为真实回报。",
    }
    return picks, source, audit


def signature(env, obs):
    sim = env._sim.sim
    d = sim.data._data
    phys = [
        sim.get_state().flatten(),
        d.ctrl,
        d.qacc_warmstart,
        d.mocap_pos,
        d.mocap_quat,
    ]
    images = [obs[k] for k in ("image", "wrist_image", "state")]
    require(all(np.isfinite(x).all() for x in phys + images), "模拟器或观测非有限")
    return {
        "full": digest(*phys, *images),
        "physics": digest(*phys),
        "image": digest(images[0]),
        "wrist": digest(images[1]),
        "state": digest(images[2]),
        "time": float(d.time),
        "step": env._steps,
    }


def task_config():
    task = SimpleNamespace(**read(PREP / "baseline-180/task.json")["tasks"][0])
    task.fsdp_devices = 1
    task.infer_gpu = task.render_gpu = 0
    task.image_size, task.control_hz = 256, 20
    require(task.train_max_episode_steps == 200 and task.task_id == 5, "仿真任务不符")
    return task


def context(s, x, entry, provided):
    j, t = x["episode"], x["start"]
    obs, rec, features = s.context(j, t)
    item = entry["cache"]
    row = provided[x["row"]]
    require(
        all(
            x[k] == row[k]
            for k in ("row", "init", "episode", "start", "phase", "gate", "top")
        ),
        "候选记录索引不符",
    )
    require(
        row["obs_sha"] == item["obs_sha"] == digest(features["critic_obs"])
        and row["state_sha"] == item["state_sha"] == digest(features["critic_states"]),
        "打分状态不同",
    )
    np.testing.assert_array_equal(row["recorded_raw"], rec)
    np.testing.assert_array_equal(row["clipped"][:, :5], entry["clipped"])
    np.testing.assert_allclose(row["weights"], x["weights"], rtol=1e-6, atol=1e-8)
    require(digest(rec) == x["action_sha"], "执行动作指纹不符")
    np.testing.assert_allclose(
        row["q"], item["scores"]["main"]["q"][:5], rtol=1e-6, atol=1e-8
    )
    return obs, np.concatenate((rec[None], entry["clipped"]))


def noise_keys(x, rep):
    import jax

    seed = SEED + rep * 10000000 + x["row"]
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), 0), x["init"])
    result = []
    for _ in range(40):
        step, key = jax.random.split(key)
        result.append(step)
    return seed, result


def follow(s, obs, key):
    fields = s.actor.process_raw_inputs(dict(obs), 7, 224)
    plans, _ = s.actor.sample_actions(fields, s.state, key, train=False, num_samples=8)
    action = s.actor.process_transformed_outputs(plans[:1])[0].reshape(10, 7)[:5]
    require(np.isfinite(action).all(), "冻结 SFT 接管出现非有限动作")
    return np.clip(action, -1, 1).astype("<f4")


def grasp_summary(events, t):
    """双指持续接触两步后，连续两步离开且未入屉，记作可能失抓。"""
    held = lost = False
    on = off = 0
    losses = []
    regains = []
    for n, inside, closed, contact, *_ in events:
        on = on + 1 if contact else 0
        off = off + 1 if not contact and not inside else 0
        if on >= 2 and not held:
            held = True
            if lost and n > t:
                regains.append(n)
            lost = False
        if off >= 2 and held:
            held = False
            if n > t:
                losses.append(n)
                lost = True
        if inside:
            held = lost = False
            on = off = 0
    return {
        "lost": bool(losses),
        "regrasped": bool(regains),
        "loss_steps": losses,
        "regrasp_steps": regains,
    }


def simulate(s, task, x, env_block, expected, history, original, keys):
    from expo_ft.env.libero_pro_adapter import LiberoProEnv

    j, t = x["episode"], x["start"]
    states = original[f"s{j}"]
    actions = original[f"a{j}"]
    events = []
    logged = np.array_equal(actions[t : t + 5], env_block)
    with closing(LiberoProEnv(task, split="train", seed=41 + j)) as env:
        obs = env.reset(init_id=x["init"])
        initial = signature(env, obs)
        require(
            env.last_init_id == x["init"]
            and obs["prompt"] == s.prompt == expected["prompt"],
            "初态或指令错误",
        )
        domain = env._sim.env
        goals = {v[0].lower(): v for v in domain.parsed_problem["goal_state"]}
        require(set(goals) == {"in", "close"}, "任务谓词不符")
        target = domain.get_object(goals["in"][1])
        gripper = domain.robots[0].gripper
        require(
            target is not None and hasattr(target, "contact_geoms"), "缺少目标接触体"
        )

        def measure(n):
            inside, closed = [
                bool(domain._eval_predicate(goals[k])) for k in ("in", "close")
            ]
            grasp = bool(domain._check_grasp(gripper, target.contact_geoms))
            events.append([n, inside, closed, grasp, *map(float, obs["state"][6:])])
            return inside, closed

        measure(0)
        for n in range(t):
            np.testing.assert_array_equal(obs["state"], states[n])
            obs, _, done, timeout = env.step(actions[n])
            require(
                not done and not timeout and env._steps == n + 1, "前缀终止或时间错误"
            )
            measure(n + 1)
        np.testing.assert_array_equal(obs["state"], states[t])
        for k in ("state", "image", "wrist_image"):
            np.testing.assert_array_equal(obs[k], expected[k])
        start = signature(env, obs)
        require(
            start["step"] == t and abs(start["time"] - initial["time"] - t / 20) < 1e-5,
            "物理时钟不符",
        )
        require(
            all(r["fingerprint"] == start["full"] for r in history),
            "未复现历史分支指纹",
        )
        first_in = t if events[-1][1] else None
        first_closed = t if events[-1][2] else None
        used = []
        blocks = []
        n = t
        while n < 200:
            if n == t:
                block = env_block
            else:
                key = keys[n // 5]
                used.append(np.asarray(key).tolist())
                block = follow(s, obs, key)
            record = {
                "step": n,
                "actions": block.tolist(),
                "sha": digest(block),
                "executed": 0,
            }
            for a in block:
                obs, _, suc, timeout = env.step(a)
                n += 1
                record["executed"] += 1
                if logged and n <= t + 5 and n < len(states):
                    np.testing.assert_array_equal(obs["state"], states[n])
                inside, closed = measure(n)
                require(
                    env._steps == n
                    and suc == (inside and closed)
                    and timeout == (n == 200 and not suc),
                    "终局或时钟错误",
                )
                if inside and first_in is None:
                    first_in = n
                if closed and first_closed is None:
                    first_closed = n
                if suc or timeout:
                    break
            record["after"] = signature(env, obs)["full"]
            blocks.append(record)
            if suc or timeout:
                break
        require(suc or n == 200, "非法提前结束")
        g = grasp_summary(events, t)
        return dict(
            initial=initial,
            start=start,
            prefix_sha=digest(actions[:t]),
            end=n,
            success=bool(suc),
            discounted_return=float(suc) * 0.99 ** (n - t - 1),
            first_in=first_in,
            first_closed=first_closed,
            inside=inside,
            closed=closed,
            keys=used,
            blocks=blocks,
            events=events,
            max_steps=200,
            **g,
        )


def validate(z, x, contract, expected, rep):
    require(
        z["rep"] == rep
        and z["seed"] == SEED + rep * 10000000 + x["row"]
        and all(z[k] == x[k] for k in ("phase", "episode", "init", "start")),
        "回合、噪声或起点索引不符",
    )
    require(
        z["contract"] == contract
        and z["row"] == x["row"]
        and set(z["arms"]) == set("B1234"),
        "分支来源、状态或臂不完整",
    )
    base = z["arms"]["B"]
    t = x["start"]
    longest = max(z["arms"].values(), key=lambda a: len(a["keys"]))
    for i, k in enumerate("B1234"):
        a = z["arms"][k]
        n = t
        require(
            a["initial"] == base["initial"]
            and a["start"] == base["start"]
            and a["prefix_sha"] == base["prefix_sha"]
            and a["start"]["step"] == t,
            "起点不配对",
        )
        require(
            a["events"][: t + 1] == base["events"][: t + 1]
            and all(len(k) == 2 for k in a["keys"]),
            "前缀轨迹或随机键错误",
        )
        require(
            a["blocks"][0]["sha"] == expected[i]
            and a["keys"] == longest["keys"][: len(a["keys"])]
            and len(a["keys"]) + 1 == len(a["blocks"]),
            "干预动作或后续噪声不配对",
        )
        for bi, b in enumerate(a["blocks"]):
            block = np.array(b["actions"], "<f4")
            require(
                block.shape == (5, 7)
                and digest(block) == b["sha"]
                and np.isfinite(block).all()
                and np.max(np.abs(block)) <= 1,
                "动作缓存异常",
            )
            require(
                b["step"] == n
                and 1 <= b["executed"] <= 5
                and (b["executed"] == 5 or bi == len(a["blocks"]) - 1),
                "块计时错误",
            )
            n += b["executed"]
        require(
            a["end"] == n <= 200
            and (a["success"] or n == 200)
            and a["success"] == (a["inside"] and a["closed"]),
            "终局不正确",
        )
        require(
            math.isclose(
                a["discounted_return"],
                float(a["success"]) * 0.99 ** (n - t - 1),
                abs_tol=1e-10,
            ),
            "折扣回报错误",
        )
        require(
            [v[0] for v in a["events"]] == list(range(n + 1))
            and all(a[f] == v for f, v in grasp_summary(a["events"], t).items()),
            "事件轨迹异常",
        )


def contract_id():
    options = {
        "script": sha(Path(__file__)),
        "candidates": sha(ROOT / "candidates.npz"),
        "candidate_metadata": sha(ROOT / "candidates.json"),
        "loader": sha(ROOT / "fcandidate.py"),
        "registration": sha(OUT / "audit.json"),
        "seed": SEED,
        "task": sha(PREP / "baseline-180/task.json"),
        "policy_samples": 8,
        "discount": 0.99,
    }
    return hashlib.sha256(stable(options)).hexdigest(), options


def worker(rep, rows, gpu):
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        MUJOCO_EGL_DEVICE_ID=str(gpu),
        EXPO_FSDP_DEVICES="1",
        RSI_RENDER_REPORT=str(OUT / f"egl-{rep}-{gpu}-{os.getpid()}.json"),
    )
    from fcandidate import load_candidates, new_scorer

    picks, src, audit = check_sources()
    require(read(OUT / "audit.json") == audit, "审计数据已改变")
    spec = {x["row"]: x for x in picks}
    origin = {x["row"]: x for x in audit["states"]}
    contract, details = contract_id()
    require(read(OUT / "protocol.json") == details, "协议不符")
    folder = OUT / f"rep{rep}"
    records = load_candidates()
    with np.load(RAW, allow_pickle=False) as a:
        original = {k: a[k] for k in a.files}
    s = None
    for row in rows:
        print("分支开始", rep, row, flush=True)
        entry = src[row]
        x = spec[row]
        dest = folder / f"{row}.json"
        if dest.exists():
            validate(read(dest), x, contract, origin[row]["actions"], rep)
            continue
        if s is None:
            s = new_scorer()
        start = time.monotonic()
        obs, blocks = context(s, x, entry, records)
        seed, keys = noise_keys(x, rep)
        response = {
            "contract": contract,
            "row": row,
            "episode": x["episode"],
            "init": x["init"],
            "start": x["start"],
            "phase": x["phase"],
            "rep": rep,
            "seed": seed,
            "source": origin[row],
            "arms": {},
        }
        for label, block in zip("B1234", blocks, strict=True):
            response["arms"][label] = simulate(
                s, task_config(), x, block, obs, entry["history"], original, keys
            )
        validate(response, x, contract, origin[row]["actions"], rep)
        response["seconds"] = time.monotonic() - start
        save(dest, response)
        print("五臂完成", rep, row, "秒", round(response["seconds"], 2), flush=True)


METRICS = (
    "success",
    "discounted_return",
    "lost",
    "regrasped",
    "lost_then_success",
    "never_in",
    "in_then_fail",
    "wins_B",
    "losses_B",
    "both_B",
    "both_end",
    "both_B_end",
    "both_in_B",
    "both_in_delta",
)


def expected_values(x, z):
    """每个起点内，先按实际各臂闭环结果精确求两种随机策略的期望。"""
    arms = [z["arms"][k] for k in "B1234"]
    b = arms[0]
    vals = []
    for a in arms:
        win = a["success"]
        both = win and b["success"]
        shared = a["first_in"] is not None and b["first_in"] is not None
        vals.append(
            [
                win,
                a["discounted_return"],
                a["lost"],
                a["regrasped"],
                a["lost"] and win,
                a["first_in"] is None,
                a["first_in"] is not None and not win,
                win and not b["success"],
                b["success"] and not win,
                both,
                both * a["end"],
                both * b["end"],
                shared,
                (a["first_in"] - b["first_in"]) if shared else 0,
            ]
        )
    identity = np.eye(5)
    weights = np.stack(
        (
            identity[0],
            identity[1 + x["top"]],
            identity[1:].mean(axis=0),
            [0, *x["weights"]],
        )
    )
    require(
        (weights >= 0).all() and np.allclose(weights.sum(axis=1), 1), "分支权重错误"
    )
    return weights @ np.asarray(vals, dtype=float)


def stage_summary(xs, values):
    """每个预抽位置等权。先平均配对噪声，整布局有放回重采样。"""
    ids, inv = np.unique([x["init"] for x in xs], return_inverse=True)
    count = len(ids)
    rng = np.random.default_rng(SEED)
    sample = rng.multinomial(count, np.ones(count) / count, size=BOOT)[:, inv]
    sample = sample / sample.sum(axis=1, keepdims=True)
    totals = values.sum(axis=0)
    report = {}
    for idx, label in enumerate(ARMS):
        m = dict(zip(METRICS, totals[idx].tolist(), strict=True))
        report[label] = {k: m[k] for k in METRICS[:10]}
        report[label].update(
            success_rate=m["success"] / len(xs),
            mean_return=m["discounted_return"] / len(xs),
            end_when_both=m["both_end"] / m["both_B"] if m["both_B"] else None,
            end_B_when_both=m["both_B_end"] / m["both_B"] if m["both_B"] else None,
            delta_end_B_when_both=(m["both_end"] - m["both_B_end"]) / m["both_B"]
            if m["both_B"]
            else None,
            both_in_B=m["both_in_B"],
            delta_in_B_when_both=m["both_in_delta"] / m["both_in_B"]
            if m["both_in_B"]
            else None,
        )
    deltas = {}
    for l, r in ("DB", "DU", "DT", "TU", "TB", "UB"):
        d = values[:, ARMS.index(l), :2] - values[:, ARMS.index(r), :2]
        boot = sample @ d
        deltas[f"{l}-{r}"] = {
            "net": float(d[:, 0].sum()),
            "success_rate": float(d[:, 0].mean()),
            "mean_return": float(d[:, 1].mean()),
            "success_rate_ci95": np.quantile(boot[:, 0], [0.025, 0.975]).tolist()
            if count > 1
            else None,
            "mean_return_ci95": np.quantile(boot[:, 1], [0.025, 0.975]).tolist()
            if count > 1
            else None,
        }
    return {"n": len(xs), "layouts": count, "arms": report, "delta": deltas}


def summarize(picks, rounds):
    y = np.asarray(
        [[expected_values(x, z[x["row"]]) for x in picks] for z in rounds]
    ).mean(axis=0)
    phases = {}
    for i, label in enumerate(STAGES):
        idx = [k for k, x in enumerate(picks) if x["phase"] == i]
        phases[label] = stage_summary([picks[k] for k in idx], y[idx])
    return {"noises": len(rounds), "all": stage_summary(picks, y), "phases": phases}


def harm_stages(reports):
    if len(reports) < 2:
        return []
    return [
        {"phase": name, "contrast": method, "net": net}
        for name in STAGES
        for method in ("D-B", "T-B")
        if max(net := [r["phases"][name]["delta"][method]["net"] for r in reports])
        <= -2 + 1e-10
    ]


def recover(picks, rep, contract, audit):
    path = OUT / f"rep{rep}"
    meta = {x["row"]: x for x in audit["states"]}
    data = {}
    for x in picks:
        row = x["row"]
        dest = path / f"{row}.json"
        z = read(dest)
        validate(z, x, contract, meta[row]["actions"], rep)
        require(z["source"] == meta[row], "缓存来源错误")
        data[row] = z
    return data


def compare_noise(old, new):
    for row in old:
        a, b = old[row], new[row]
        require(
            a["seed"] != b["seed"] and a["source"] == b["source"],
            "噪声重复或起点不匹配",
        )
        for k in "B1234":
            x, y = a["arms"][k], b["arms"][k]
            require(
                all(x[v] == y[v] for v in ("initial", "start", "prefix_sha"))
                and x["blocks"][0] == y["blocks"][0],
                "干预之前或干预块结束状态有偏移",
            )
            require(
                not any(i == j for i, j in zip(x["keys"], y["keys"])),
                "两轮后续随机数重复",
            )


def report(picks, rep, contract, audit):
    rounds = [recover(picks, i, contract, audit) for i in range(1, rep + 1)]
    if rep == 2:
        compare_noise(*rounds)
    reports = [summarize(picks, [data]) for data in rounds]
    harm = harm_stages(reports)
    return {
        "passed": True,
        "contract": contract,
        "rep": rep,
        "n": len(picks),
        "branches": len(picks) * 5,
        "per_noise": reports,
        "pooled": reports[0] if rep == 1 else summarize(picks, rounds),
        "harm_stages": harm,
        "pause_expansion": bool(harm),
        "next_action": "暂停扩大，检查同阶段碰撞、夹爪接触和必要恢复。"
        if harm
        else (
            "预算允许时全量补第二套噪声。" if rep == 1 else "按预登记执行固定池对照。"
        ),
        "method": "只估计五步干预后的闭环执行价值。U 和 D 是按候选结果计算的期望。先对同一起点平均噪声，再按初态聚类重采样 5000 次。各起点等权，阶段等额，每阶段仅六个起点，区间只作探索。双成功步差仅相对 B，负值为快。折扣 0.99 从干预开始。失抓以双指持续两步接触后连续两步未接触且未入屉为代理，再次持续接触为重抓。两套噪声同阶段 D 或 T 对 B 各少至少两个期望成功先暂停扩大。禁止仅凭分支评价监督价值或反选训练位置。",
        "worker_seconds": sum(z["seconds"] for z in rounds[-1].values()),
        "files": [
            {str(row): sha(OUT / f"rep{i}" / f"{row}.json") for row in d}
            for i, d in enumerate(rounds, 1)
        ],
    }


def run_workers(picks, rep, gpus, lock):
    devices = [
        d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2").split(",")
    ]
    require(
        len(set(devices)) == len(devices) >= gpus
        and all(d in ("0", "1", "2") for d in devices),
        "可见卡数量或编号不符",
    )
    folder = OUT / f"rep{rep}"
    rows = [
        x["row"]
        for x in sorted(picks, key=lambda x: x["start"])
        if not (folder / f"{x['row']}.json").exists()
    ]
    procs = []
    try:
        for idx, gpu in enumerate(devices[:gpus]):
            chunk = rows[idx::gpus]
            if not chunk:
                continue
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpu,
                MUJOCO_EGL_DEVICE_ID=gpu,
                EXPO_FSDP_DEVICES="1",
            )
            script = f"import sys;sys.path.insert(0,{str(ROOT)!r});import fbranch;fbranch.worker({rep},{chunk},{gpu!r})"
            procs.append(
                subprocess.Popen(
                    [sys.executable, "-Bu", "-c", script],
                    env=env,
                    pass_fds=(lock.fileno(),),
                )
            )
    finally:
        codes = [p.wait() for p in procs]
    require(not any(codes), f"部分执行未完成 {codes}")


def execute(args, lock):
    picks, _, audit = check_sources()
    save(OUT / "audit.json", audit)
    if args.audit:
        print(stable({k: v for k, v in audit.items() if k != "states"}).decode())
        return
    contract, details = contract_id()
    save(OUT / "protocol.json", details)
    pilot = min(picks, key=lambda x: x["start"])
    first = OUT / "rep1"
    if args.pilot:
        picks = [pilot]
    else:
        ok = read(first / "pilot.json")
        require(
            ok["passed"]
            and ok["contract"] == contract
            and ok["row"] == pilot["row"]
            and ok["sha"] == sha(first / f"{pilot['row']}.json"),
            "先导缺失",
        )
        recover([pilot], 1, contract, audit)
        if args.rep == 2:
            require(
                read(first / "result.json") == report(picks, 1, contract, audit),
                "第一轮未验收",
            )
    folder = OUT / f"rep{args.rep}"
    folder.mkdir(exist_ok=True)
    try:
        run_workers(picks, args.rep, args.gpus, lock)
        if args.pilot:
            key = pilot["row"]
            z = recover(picks, 1, contract, audit)[key]
            result = {
                "passed": True,
                "contract": contract,
                "row": key,
                "seconds": z["seconds"],
                "sha": sha(first / f"{key}.json"),
                "branches": 5,
            }
            save(folder / "pilot.json", result)
            print(result)
        else:
            result = report(picks, args.rep, contract, audit)
            save(folder / "result.json", result)
            print(stable(result["pooled"]["all"]).decode(), result["next_action"])
    except Exception as e:
        missing = [
            x["row"] for x in picks if not (folder / f"{x['row']}.json").exists()
        ]
        save(
            folder / f"gap-{time.time_ns()}.json",
            {
                "contract": contract,
                "error": type(e).__name__,
                "missing": missing,
                "rep": args.rep,
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--rep", type=int, choices=[1, 2])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--gpus", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()
    require(
        not args.pilot or (args.rep == 1 and args.gpus == 1),
        "先导只能使用一张卡和第一轮噪声",
    )
    os.umask(0o077)
    require(OUT.resolve() == OUT, "输出目录不可为链接")
    OUT.mkdir(exist_ok=True)
    with (OUT / "branch.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, lock)


if __name__ == "__main__":
    main()
