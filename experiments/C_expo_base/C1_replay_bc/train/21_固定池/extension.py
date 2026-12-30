"""12 月 17 日延续实验。在完成的 30 局同种子配对上决策。"""

import os
import sys
import time
from statistics import median

from decide import R, compare, delay_cost, lookup, one, read, write

FAMILIES = {"分歧": ("E6", "E7"), "效率": ("E8", "E9"), "专家": ("E10",)}
DESIGN = {
    "分歧": "分别屏蔽高动作分歧位置和逐轨迹逐阶段配平的随机位置。",
    "效率": "分别屏蔽首次闭爪前低接近效率位置和匹配的随机位置。",
    "专家": "保留 E2 的专家位置，在线直接损失全部置零，按每批剩余专家数取均值。",
}
POINTS = (32, 64, 130, 260, 520)


def notice(name, text, **payload):
    p = R / (name + ".json")
    if not p.exists():
        write(p, dict(text=text, **payload))
    return read(p)


def ref(arm, seed, step):
    for n in (520, 260, 130):
        if n >= step:
            path = lookup(arm, seed, n)
            if path:
                return path
    return None


def score(family, seed, stop):
    arms = FAMILIES[family]
    order = (*arms, "E2", "E1")
    paths = {a: ref(a, seed, stop) for a in order}
    assert all(paths.values())
    rows = {
        a: {n: one(path, n) for n in POINTS if n <= stop} for a, path in paths.items()
    }
    points = [n for n in POINTS if 130 <= n <= stop]
    first = arms[0]
    other = arms[1] if len(arms) > 1 else "E1"
    pairs = {
        str(n): {g: compare(rows[g][n], rows[first][n]) for g in ("E2", other)}
        for n in points
    }
    margin = [min(pairs[str(n)][g]["net"] for g in ("E2", other)) for n in points]
    to_mix = [pairs[str(n)]["E2"]["net"] for n in points]
    last = pairs[str(stop)][other]
    msg = (
        f"训练种子 {seed}，按 "
        + "、".join(map(str, points))
        + " 次更新排列，每点 30 局。"
    )
    msg += (
        "，".join(
            a + " 成功 " + "、".join(str(rows[a][n]["ok"]) for n in points)
            for a in order
        )
        + "。"
    )
    msg += f"终点仅 {first} 成功 {len(last['won'])} 局，仅 {other} 成功 {len(last['lost'])} 局。"
    if len(arms) == 2:
        hit = sum(x >= 3 for x in margin) >= 2 and margin[-1] >= 0
        msg += (
            "达到定向筛选复测线，仍需跨种子核对。"
            if hit
            else "尚未达到两处同时胜过原样及随机至少 3 局且终点不反向的筛查线。"
        )
    else:
        hit = sum(x >= 3 for x in to_mix) >= 2 and to_mix[-1] >= 0
        msg += "E10 控制专家起点数和批内位置，有效批量、归一化与 E1 不同，不能单独证明数据有害。"
    return {
        "family": family,
        "seed": seed,
        "stop": stop,
        "text": msg,
        "pairs": pairs,
        "rows": rows,
        "hit": hit,
        "priority": median(margin if len(arms) == 2 else to_mix),
    }


def timing(arm, seed, step, worker, deadline):
    path = ref(arm, seed, step)
    assert path
    label = f"延时复测 · {arm} · {seed} · {step}"
    f = R / (label + ".json")
    if f.exists():
        return read(f)
    out = R / "timing" / path.name / str(step)
    result = out / "result.json"
    if time.time() >= deadline or (R / "STOP").exists():
        return None
    if not result.exists():
        name = f"time_{path.name}_{step}"
        i = 0
        while (R / (name + ".log")).exists():
            i += 1
            name = f"time_{path.name}_{step}_r{i}"
        cmd = [
            sys.executable,
            "-u",
            str(R / "timing_eval.py"),
            "--run",
            path.name,
            "--step",
            str(step),
        ]
        try:
            if not worker(
                cmd,
                dict(os.environ),
                name,
                f"复测 {arm} 种子 {seed} 第 {step} 次的 300 步表现",
                arm=arm,
                seed=seed,
                target=step,
            ):
                return None
        except RuntimeError as err:
            if not str(err).startswith(name + " 退出码"):
                raise
            reason = (
                "前 200 步关键事件不一致"
                if list(out.glob("mismatch-*.json"))
                else "独立评估进程异常"
            )
            return notice(
                label,
                f"{path.name} 第 {step} 次复测未通过，{reason}。保留原 200 步结果，延时对照不作推断。",
                valid=False,
                log=name,
            )
    d = read(result)
    assert d["组"] == path.name and d["更新"] == step and d["前200步复现"]
    assert d["局数"] == 30 and d["200步成功"] == one(path, step)["ok"]
    assert d["300步成功"] - d["200步成功"] == d["新增成功"]
    msg = (
        f"{arm} 种子 {seed}，第 {step} 次。30 局前 200 步关键事件核对通过。"
        f"延长到 300 步后从 {d['200步成功']} 局增至 {d['300步成功']} 局，"
        f"新增 {d['新增成功']} 局，其中 {d['新增中200步内曾入屉']} 局在前 200 步已入屉。"
    )
    return notice(
        label,
        msg,
        valid=True,
        short=d["200步成功"],
        long=d["300步成功"],
        extra=d["新增成功"],
        recovered=d["新增成功初态"],
    )


def timing_pair(seed, step, worker, deadline):
    both = [timing(a, seed, step, worker, deadline) for a in ("E1", "E2")]
    if not all(x and x["valid"] for x in both):
        return False
    a, b = both
    short, long = a["short"] - b["short"], a["long"] - b["long"]
    explanation = (
        "延时后差距缩小，时限可能放大混合组的劣势。"
        if abs(long) < abs(short)
        else "延时后差距未缩小，单靠时限解释不足。"
    )
    notice(
        f"延时配对 · {seed} · {step}",
        f"种子 {seed}，第 {step} 次。E1 减 E2 的成功局数差从 200 步的 {short:+d} 变为 300 步的 {long:+d}。"
        + explanation
        + "延时不能区分前期探索和后期关屉动作质量。",
    )
    return True


def proceed(launch, worker, publish, deadline):
    from controller import launch as launch_new

    def available():
        return deadline - time.time() if not (R / "STOP").exists() else -1

    if available() <= 0:
        return
    if not ref("E5", 142, 520) and not launch("E5", 142, 520):
        return
    if not (R / "round4.json").exists():
        a, b = ref("E2", 142, 520), ref("E5", 142, 520)
        diff = [compare(one(a, n), one(b, n)) for n in (130, 260, 520)]
        vals = [d["net"] for d in diff]
        msg = (
            "E5 种子 142 在 130、260、520 次相对 E2 的净成功局数依次为 "
            + "、".join(f"{v:+d}" for v in vals)
            + "。"
        )
        msg += "首轮种子 42 的对应差为 +3、+1、+1。仅检验当前初态和阶段均衡方案。"
        notice("round4", msg, paired=diff)
    durations = {n: delay_cost(n) for n in (130, 260, 520)}

    def block(k, family, seed, cap, reserve=0):
        tag = f"round{k}"
        if (R / (tag + ".json")).exists():
            return read(R / (tag + ".json"))
        arms = FAMILIES[family]
        candidates = [
            n
            for n in (520, 260, 130)
            if n <= cap and len(arms) * durations[n] * 1.025 + reserve <= available()
        ]
        # 同一对确保同一上限。已开始的组始终按原方案续接。
        stop = candidates[0] if candidates else 130
        choice = notice(
            f"choice{k}",
            f"第 {k} 轮，{'、'.join(arms)}，种子 {seed}，每组 {stop} 次。"
            + DESIGN[family],
            family=family,
            seed=seed,
            stop=stop,
        )
        assert (choice["family"], choice["seed"]) == (family, seed)
        stop = choice["stop"]
        for arm in arms:
            if available() <= 0:
                return None
            train = launch_new if arm == "E10" else launch
            if not ref(arm, seed, stop) and not train(arm, seed, stop):
                return None
        data = score(family, seed, stop)
        write(R / (tag + ".json"), data)
        publish("成对复核完成", text=data["text"])
        return data

    if not block(5, "分歧", 42, 520):
        return
    for seed in (42, 142):
        if available() <= 0:
            return
        timing_pair(seed, 520, worker, deadline)
    if not block(6, "效率", 42, 520) or not block(7, "专家", 42, 520):
        return
    # 优先复测同时优于随机及原样的干预。两个方向都保留第二个种子，避免只报优胜者。
    families = ["分歧", "效率"]
    evidence = {f: read(R / f"round{k}.json") for f, k in zip(families, (5, 6))}
    families.sort(
        key=lambda f: (evidence[f]["hit"], evidence[f]["priority"]), reverse=True
    )
    order = notice(
        "choice8a",
        "按种子 42 各检查点相对两个对照的较小优势取中位数，达到筛查线者优先。"
        + "种子 142 依次复核"
        + "、".join(families)
        + "和专家曝光对照。训练种子改变，随机遮罩固定。",
        order=families,
    )["order"]
    for k, family in enumerate([*order, "专家"], 8):
        reserve = (3 if k == 8 else 1 if k == 9 else 0) * durations[260] * 1.02
        if available() <= 0 or not block(k, family, 142, 520, reserve):
            return
    for f in families + ["专家"]:
        arr = [read(R / f"round{k}.json") for k in range(5, 11)]
        x, y = [a for a in arr if a["family"] == f]
        common = min(x["stop"], y["stop"])
        both = [score(f, z, common) for z in (42, 142)]
        label = (
            "两种子均达到筛查线，建议独立场景验证。"
            if all(a["hit"] for a in both)
            else "两种子未同时达到筛查线，保留不确定性。"
        )
        notice(
            "跨种子复核 · " + f,
            f"比较共同的 {common} 次更新。{f}对照。"
            + label
            + "两种子复用了同一批评估初态。",
        )
    for seed in (42, 142, 242):
        if available() < 1500:
            break
        timing_pair(seed, 260, worker, deadline)
    for k, f in enumerate([*order, "专家"], 11):
        if available() < durations[130] * len(FAMILIES[f]) * 1.025:
            break
        if not block(k, f, 242, 260):
            return
    # 余量有限时优先复测一项已有模型，记录已完成的单组结果。
    for n in (260, 130, 520):
        for seed in (42, 142, 242):
            for arm in ("E2", "E1", "E5", "E6", "E7", "E8", "E9", "E10"):
                if available() < 540:
                    return
                if ref(arm, seed, n):
                    timing(arm, seed, n, worker, deadline)
