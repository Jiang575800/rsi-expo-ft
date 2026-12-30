"""任务 1 冻结引导。动作块开始前只查看已经发生的控制步。"""

from contextlib import closing
from itertools import combinations
from random import Random
from statistics import quantiles

from online_sol import frame_pair

HORIZON = 250
BUDGET = 2200
MINIMUM = 50
MAXIMUM = 100
BLOCK = 5
PUT = "put the black bowl on top of the cabinet"
MAIN = "close the top drawer of the cabinet and put the black bowl on top of it"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def lifted(history, height):
    """连续三步达到 2 cm，按第三步确认，仅用于事后评分。"""
    streak = 0
    for row in history:
        streak = streak + 1 if row["bowl_height"] - height >= 0.02 - 1e-12 else 0
        if streak == 3:
            return row["step"]
    return None


ENTRY = (75, 100, 125, 150, 175)


def opportunities(arm, first):
    if arm == "A":
        return ()
    if first:
        return (first,)
    return (100,) if arm == "T" else ENTRY


def rollout(
    base, agent, factory, init, seed, arm, *, snapshot=None, cap=HORIZON, teacher=None
):
    """只用视觉教师做介入与切回决定。物理量仅供事后分析与环境核验。"""
    require(arm in ("A", "B", "C", "T"), "未知策略")
    require(arm == "A" or teacher is not None, "引导组需要视觉教师")
    require(0 < cap <= HORIZON, "时限越界")
    require((base.MAIN, base.PUT) == (MAIN, PUT), "主命令或放碗子令变化")
    first = snapshot["step"] if snapshot is not None else 0
    entry = opportunities(arm, first)
    render = getattr(base, "frame_pair", frame_pair)
    views = {}
    decisions = []
    with closing(factory()) as env:
        obs = env.reset(init_id=init)
        sensors = base.Sensors(env)
        start = base.fingerprint(env, obs)
        key = base.initial_key(seed, init)
        cut = height = cut_state = None
        step = until = 0
        if snapshot is not None:
            import jax.numpy as jnp
            import numpy as np

            require(
                (snapshot["init_id"], snapshot["policy_seed"], snapshot["env_seed"])
                == (init, seed, 42),
                "快照身份不匹配",
            )
            for action in snapshot["actions"]:
                if entry and step in (first - 20, first - 10):
                    views[step] = render(obs)
                obs, _, done, timeout = env.step(np.asarray(action, dtype=np.float32))
                step += 1
                require(not done and not timeout, "前缀提前终止")
            require(
                step == first and step % BLOCK == 0 and 20 <= step < cap, "前缀长度错误"
            )
            require(
                base.fingerprint(env, obs) == snapshot["fingerprint"],
                "前缀重演指纹不符",
            )
            key = jnp.asarray(snapshot["key"], dtype=jnp.uint32)
        origin = sensors.read(obs)
        rows, blocks = [], []
        while step < cap:
            checks = (
                entry
                if cut is None
                else (
                    (until,)
                    if arm == "C" and until - cut < MAXIMUM and step <= until
                    else ()
                )
            )
            if any(t < cap and t - step in (0, 10, 20) for t in checks):
                views[step] = render(obs)
            if step in checks:
                mode = "entry" if cut is None else "review"
                answer = teacher.ask(
                    init,
                    seed,
                    step,
                    mode,
                    [views[t] for t in (step - 20, step - 10, step)],
                )
                require(answer["choice"] in ("PUT", "MAIN"), "无效教师回复")
                decisions.append(answer)
                if answer["choice"] == "PUT":
                    if cut is None:
                        cut = step
                        cut_state = base.fingerprint(env, obs)
                        height = sensors.read(obs)["bowl_height"]
                        until = step + MINIMUM
                    else:
                        until = step + 25
            active = cut is not None and step < until
            prompt = base.PUT if active else base.MAIN
            blocks.append(
                {
                    "step": step,
                    "key": key.tolist(),
                    "prompt": prompt,
                    "tokens": base.token_digest(agent, obs, prompt),
                }
            )
            actions, key = base.sample(agent, key, obs, prompt)
            require(len(actions) == BLOCK, "重规划块长度不符")
            for action in actions:
                obs, _, done, timeout = env.step(action)
                step += 1
                state = dict(
                    step=step,
                    action=action.tolist(),
                    prompt=prompt,
                    state=base.fingerprint(env, obs),
                    **sensors.read(obs),
                )
                rows.append(state)
                require(
                    bool(done) == (state["closed"] and state["placed"]),
                    "终局谓词不一致",
                )
                require(
                    bool(timeout) == (step == HORIZON and not done), "超时信号不一致"
                )
                if done or timeout or step == cap:
                    return {
                        "init": init,
                        "seed": seed,
                        "arm": arm,
                        "start": start,
                        "origin": origin,
                        "decisions": decisions,
                        "cut": cut,
                        "cut_state": cut_state,
                        "height": height,
                        "success": bool(done),
                        "step": step,
                        "end": "成功" if done else ("超时" if timeout else "预算截尾"),
                        "blocks": blocks,
                        "rows": rows,
                    }


def check_pair(a, b, shared_until):
    require(
        (a["init"], a["seed"], a["start"]) == (b["init"], b["seed"], b["start"]),
        "开局观测或噪声身份不同",
    )
    for x, y in zip(a["blocks"], b["blocks"]):
        require((x["step"], x["key"]) == (y["step"], y["key"]), "共同块随机键错位")
        if x["step"] < shared_until:
            require(x == y, "共同前缀的文本或随机键分叉")
        elif x["prompt"] != y["prompt"]:
            require(x["tokens"] != y["tokens"], "指令变化没有进入模型")
    for x, y in zip(a["rows"], b["rows"]):
        if x["step"] > shared_until:
            break
        require(x == y, "共同控制步的物理状态、观测或动作不一致")
    if min(a["step"], b["step"]) <= shared_until and "预算截尾" not in (
        a["end"],
        b["end"],
    ):
        require((a["step"], a["end"]) == (b["step"], b["end"]), "共同前缀终止不一致")


def verify(group):
    for arm, run in group.items():
        require(run["arm"] == arm, "分组标识不符")
        require(run["blocks"] and run["rows"], "空轨迹")
        first = run["blocks"][0]["step"]
        require(arm in ("A", "B", "C", "T"), "未知分组")
        require(
            [r["step"] for r in run["rows"]] == list(range(first + 1, run["step"] + 1)),
            "逐步轨迹不完整",
        )
        require(
            [b["step"] for b in run["blocks"]]
            == list(range(first, run["step"], BLOCK)),
            "采样块不完整",
        )
        pending = iter(run["decisions"])

        def posted(at, mode, pending=pending):
            row = next(pending, None)
            require(
                row
                and (row["step"], row["mode"]) == (at, mode)
                and row["choice"] in ("PUT", "MAIN")
                and row["request_hash"],
                "教师请求错位或缺失",
            )
            return row["choice"] == "PUT"

        cut = None
        until = 0
        for t in opportunities(arm, first):
            if t < run["step"] and posted(t, "entry"):
                cut, until = t, t + MINIMUM
                break
        if cut is not None and arm == "C":
            while (
                until - cut < MAXIMUM
                and until < run["step"]
                and posted(until, "review")
            ):
                until += 25
        require(
            next(pending, None) is None and cut == run["cut"], "介入时刻或教师次数错误"
        )
        for b in run["blocks"]:
            expected = PUT if until and cut <= b["step"] < until else MAIN
            start = b["step"] - first
            require(
                b["prompt"] == expected
                and all(
                    r["prompt"] == expected for r in run["rows"][start : start + BLOCK]
                ),
                "计划与实发指令不一致",
            )
    for first, second in combinations(group, 2):
        a, b = group[first], group[second]
        common = min(a["step"], b["step"])
        require(
            a["blocks"][0]["step"] == b["blocks"][0]["step"]
            and a["origin"] == b["origin"],
            "对照起点不一致",
        )
        if {first, second} == {"B", "C"}:

            def entries(r, common=common):
                return [
                    (d["step"], d["choice"], d["request_hash"])
                    for d in r["decisions"]
                    if d["mode"] == "entry" and d["step"] < common
                ]

            require(entries(a) == entries(b), "同一现场的介入判断不一致")
            if any(r["cut"] is not None and r["cut"] < common for r in (a, b)):
                require(
                    (a["cut"], a["cut_state"], a["height"])
                    == (b["cut"], b["cut_state"], b["height"]),
                    "分支触发点不匹配",
                )
        same = next(
            (
                x["step"]
                for x, y in zip(a["blocks"], b["blocks"])
                if x["prompt"] != y["prompt"]
            ),
            common,
        )
        if {first, second} == {"B", "C"} and a["cut"] is not None:
            require(same >= min(common, a["cut"] + MINIMUM), "B/C 共同短窗提前分叉")
        check_pair(a, b, same)


def describe(run, anchor=None):
    cut = run["cut"]
    at = early = None
    anchor = cut if anchor is None else anchor
    if anchor is not None:
        first = run["blocks"][0]["step"]
        state = run["origin"] if anchor == first else run["rows"][anchor - first - 1]
        at = lifted(
            [r for r in run["rows"] if r["step"] > anchor], state["bowl_height"]
        )
        if cut is not None:
            early = not state["closed"]
    return {
        "初态": run["init"],
        "策略种子": run["seed"],
        "触发步": cut,
        "配对观察起点": anchor,
        "介入时抽屉未关": early,
        "判断次数": len(run["decisions"]),
        "复查次数": sum(d["mode"] == "review" for d in run["decisions"]),
        "终局": run["end"],
        "终止步": run["step"],
        "抬升确认步": at,
        "短令步数": sum(
            min(BLOCK, run["step"] - b["step"])
            for b in run["blocks"]
            if b["prompt"] == PUT
        ),
    }


def paired_summary(groups):
    require(bool(groups), "无样本")
    out = {
        "整局分母": len(groups),
        "触发数": sum(g["B"]["触发步"] is not None for g in groups),
    }
    for arm in "ABC":
        data = [g[arm] for g in groups]
        require(
            not any(x["终局"] == "预算截尾" for x in data), "不可用预算截尾计整局失败"
        )
        out[arm] = {
            "判断次数": sum(d["判断次数"] for d in data),
            "复查次数": sum(d["复查次数"] for d in data),
            "抽屉未关就介入": sum(d["介入时抽屉未关"] is True for d in data),
            "成功": sum(d["终局"] == "成功" for d in data),
            "累计成功": {
                str(t): sum(d["终局"] == "成功" and d["终止步"] <= t for d in data)
                for t in (200, 220, 250)
            },
            "短令步数": sum(d["短令步数"] for d in data),
        }
        for k in (50, 75, 100):
            risk = [
                d
                for d in data
                if d["配对观察起点"] is not None and HORIZON - d["配对观察起点"] >= k
            ]
            hits = sum(
                d["抬升确认步"] is not None and d["抬升确认步"] - d["配对观察起点"] <= k
                for d in risk
            )
            out[arm][f"{k}步内持续抬升"] = [hits, len(risk)]
    for x, y in (("A", "B"), ("A", "C"), ("B", "C")):

        def wins(i, j):
            return [
                g[i]["初态"]
                for g in groups
                if g[i]["终局"] == "成功" and g[j]["终局"] != "成功"
            ]

        plus, minus = wins(y, x), wins(x, y)
        n = len(groups)
        delta = [-1] * len(minus) + [0] * (n - len(minus) - len(plus)) + [1] * len(plus)
        rng = Random(42)
        q = quantiles(
            [sum(rng.choices(delta, k=n)) * 100 / n for _ in range(10000)],
            n=40,
            method="inclusive",
        )
        out[y + "相对" + x] = {
            "双成": sum(g[x]["终局"] == g[y]["终局"] == "成功" for g in groups),
            "双败": sum(g[x]["终局"] == g[y]["终局"] == "超时" for g in groups),
            "净救回": len(plus) - len(minus),
            "救回": plus,
            "损失": minus,
            "初态重采样95%区间（百分点）": [q[0], q[-1]],
            "净百分点": 100 * (len(plus) - len(minus)) / len(groups),
        }
    return out


def schedule(seed):
    """各臂按相同顺序重置。同一轮不重复初态，再次访问时换动作噪声。"""
    rng = Random(seed)
    for cycle in range(BUDGET):
        ids = list(range(14))
        rng.shuffle(ids)
        for init in ids:
            yield init, seed + 1000 * cycle


def collect(seed, run_one, save):
    elapsed = dict.fromkeys("ABCT", 0)
    successes = {arm: [] for arm in elapsed}
    prompts = elapsed.copy()
    queries = elapsed.copy()
    waiting = elapsed.copy()
    counts = elapsed.copy()
    active = elapsed.copy()
    tails = elapsed.copy()
    for n, (init, policy_seed) in enumerate(schedule(seed)):
        group = {
            arm: run_one(init, policy_seed, arm, cap=min(HORIZON, BUDGET - used))
            for arm, used in elapsed.items()
            if used < BUDGET
        }
        for arm, run in group.items():
            limit = min(HORIZON, BUDGET - elapsed[arm])
            require(0 < run["step"] <= limit, "单局超出剩余控制步预算")
            require(run["success"] or run["step"] == limit, "非成功局提前终止")
            require(
                (run["end"] == "预算截尾") == (not run["success"] and limit < HORIZON),
                "截尾标识与预算不符",
            )
        verify(group)
        save(n, group)
        for arm, run in group.items():
            elapsed[arm] += run["step"]
            used = describe(run)["短令步数"]
            queries[arm] += len(run["decisions"])
            waiting[arm] += sum(d.get("seconds", 0.0) for d in run["decisions"])
            prompts[arm] += used
            active[arm] += int(used > 0)
            if run["success"]:
                successes[arm].append(elapsed[arm])
            if run["end"] == "预算截尾":
                tails[arm] = run["step"]
            else:
                counts[arm] += 1
        if min(elapsed.values()) == BUDGET:
            break
    require(set(elapsed.values()) == {BUDGET}, "交互预算不一致")
    return {
        arm: {
            "判断次数": queries[arm],
            "按独立执行估算教师等待秒": waiting[arm],
            "控制步": BUDGET,
            "完整局": counts[arm],
            "截尾步": tails[arm],
            "干预局数": active[arm],
            "半程成功数": sum(t <= BUDGET // 2 for t in ts),
            "成功累计步": ts,
            "首条成功步": ts[0] if ts else None,
            "第二条成功步": ts[1] if len(ts) > 1 else None,
            "成功数": len(ts),
            "每千步成功数": len(ts) * 1000 / BUDGET,
            "短令步数": prompts[arm],
        }
        for arm, ts in successes.items()
    }
