"""首轮和后续成对比较。阈值用于选择复核方向，不代表显著性。"""

import json
import datetime
import os
import time
from pathlib import Path
from statistics import median, mean

R = Path(__file__).resolve().parent
RUNS = R / "runs"
TZ = datetime.timezone(datetime.timedelta(hours=8))


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    t.replace(p)


def lookup(arm, seed=42, stop=520):
    options = sorted(p.parent for p in RUNS.glob(f"{arm}_{seed}_{stop}*/完成.json"))
    if not options:
        return None
    d = options[-1]
    assert read(d / "完成.json")["更新"] == stop
    assert read(d / "完成.json")["Q与编辑器及温度更新"] == [0, 0, 0, 0]
    assert len((d / "更新.jsonl").read_text().splitlines()) == stop
    return d


def one(d, n):
    v = read(d / f"评估-{n:03d}.json")
    q = read(d / f"诊断-{n:03d}.json")
    assert (
        [x["初态"] for x in v["逐局"]] == list(range(20, 50))
        and q["step"] == n
        and v["更新"] == n
    )
    success = [x["初态"] for x in v["逐局"] if x["整任务成功"]]
    assert len(success) == v["整任务成功"]
    return dict(ok=len(success), inside=v["曾入屉"], ids=success, loss=q["loss"])


def compare(left, right):
    a = set(left["ids"])
    b = set(right["ids"])
    return dict(net=len(b) - len(a), won=sorted(b - a), lost=sorted(a - b))


def signal(arm, start, end):
    fields = ["demo"] if arm == "E1" else ["demo", "online"]
    train = [
        (end["loss"]["train_" + f] / start["loss"]["train_" + f] - 1) for f in fields
    ]
    val = [(end["loss"]["val_" + f] / start["loss"]["val_" + f] - 1) for f in fields]
    same = end["loss"]["val_seen_online"] / start["loss"]["val_seen_online"] - 1
    # 同一来源出现训练降、验证升才作为筛查信号。
    flag = end["ok"] - start["ok"] <= -3 and any(
        t <= -0.03 and v >= 0.03 for t, v in zip(train, val)
    )
    return dict(train=train, val=val, seen=same, net=end["ok"] - start["ok"], flag=flag)


def choose(rows, mask_ready):
    order = (130, 260, 520)
    dist = [compare(rows["E2"][n], rows["E5"][n])["net"] for n in order]
    deficit = [rows["E1"][n]["ok"] - rows["E2"][n]["ok"] for n in order]
    over = {a: signal(a, v[130], v[520]) for a, v in rows.items()}
    if sum(x >= 3 for x in dist) >= 2 and dist[-1] >= 0:
        mode = "分布"
        pair = ["E3", "E4"]
        seed = 42
        reason = (
            "均衡组至少两个整轮比 E2 多成功 3 局且终点没有反向，拆开初态与阶段权重。"
        )
    elif any(d["flag"] for d in over.values()):
        mode = "长训"
        pair = (
            ["E2", "E1"] if over["E2"]["flag"] or over["E1"]["flag"] else ["E2", "E5"]
        )
        seed = 142
        reason = "至少一组从 130 到 520 次，同一来源训练损失下降至少 3%、验证损失上升至少 3%，且闭环少成功至少 3 局。换种子检验能否重复。"
    elif sum(x >= 3 for x in deficit) >= 2 and mask_ready:
        mode = "分歧"
        pair = ["E6", "E7"]
        seed = 42
        reason = "E2 至少两轮落后 E1 达 3 局，均衡和长训指标都不足以决定方向。对照屏蔽高动作分歧位置和匹配随机位置。"
    else:
        mode = "重复"
        pair = ["E1", "E2"]
        seed = 142
        reason = "没有一致的优先干预信号或屏蔽检查未通过，先以新训练噪声和批次顺序复核专家组与混合组差距。"
    return dict(
        mode=mode,
        pair=pair,
        seed=seed,
        reason=reason,
        dist=dist,
        deficit=deficit,
        over=over,
    )


def masks_available():
    return (
        (R / "masks.ok").is_file()
        and (R / "masked_bc.py").is_file()
        and (R / "action/masks.json").is_file()
    )


def analyze():
    rows = {
        a: {n: one(lookup(a), n) for n in (32, 64, 130, 260, 520)}
        for a in ("E1", "E2", "E5")
    }
    result = choose(rows, masks_available())
    result["rows"] = rows
    result["paired"] = {
        str(n): {a: compare(rows["E2"][n], rows[a][n]) for a in ("E1", "E5")}
        for n in (32, 64, 130, 260, 520)
    }
    result["when"] = datetime.datetime.now(TZ).isoformat(timespec="seconds")
    result["text"] = (
        "首轮 130、260、520 次成功局数依次为 "
        + "，".join(
            a + " " + "、".join(str(d[n]["ok"]) for n in (130, 260, 520))
            for a, d in rows.items()
        )
        + "，每点 30 局。"
        + result["reason"]
        + " 下一轮 "
        + " 与 ".join(result["pair"])
        + "，训练种子 "
        + str(result["seed"])
        + "。"
    )

    def signed(v):
        return "、".join(f"{i:+d}" for i in v)

    brief = [
        "相对 E2，E1 在三轮多成功 "
        + signed(result["deficit"])
        + " 局，E5 多成功 "
        + signed(result["dist"])
        + " 局。"
    ]
    for a in ("E1", "E5"):
        pairs = result["paired"]["520"][a]
        brief.append(
            f"520 次仅 {a} 成功 {len(pairs['won'])} 局，仅 E2 成功 {len(pairs['lost'])} 局。"
        )
    result["contrasts"] = "".join(brief)
    changes = []
    for a, signal_ in result["over"].items():
        values = []
        for i, (t, v) in enumerate(zip(signal_["train"], signal_["val"])):
            values.append(
                ("专家" if i == 0 else "在线") + f"训练 {t:+.1%}、验证 {v:+.1%}"
            )
        changes.append(
            a + " " + "，".join(values) + f"，整任务 {signal_['net']:+d} 局。"
        )
    hits = [a for a, item in result["over"].items() if item["flag"]]
    result["curves"] = (
        "从 130 到 520 次的损失相对变化和成功数变化。"
        + "".join(changes)
        + (
            "达到长训筛查线的组为 " + "、".join(hits) + "。"
            if hits
            else "没有一组同时达到三项长训筛查线。"
        )
    )
    result["curves"] += "单种子筛查不能证明或排除过拟合。"
    return result


def delay_cost(n):
    samples = []
    for a in ("E1", "E2", "E5"):
        p = lookup(a)
        if p:
            steps = [
                json.loads(line)["训练秒"]
                for line in (p / "更新.jsonl").read_text().splitlines()
            ]
            samples.append(median(steps))
    # 首轮实测包括初始化、评估、诊断和保存，额外种子不再做共享第零次。
    historical = []
    for a in ("E2", "E5", "E1"):
        p = lookup(a)
        if not p:
            continue
        begin = (
            next(
                (
                    row["at"]
                    for row in map(
                        json.loads, (R / "events.jsonl").read_text().splitlines()
                    )
                    if row.get("run") == p.name and row["stage"] == "训练与评估"
                ),
                None,
            )
            if (R / "events.jsonl").exists()
            else None
        )
        if begin:
            seconds = (
                p / f"评估-{n:03d}.json"
            ).stat().st_mtime - datetime.datetime.fromisoformat(begin).timestamp()
            if a == "E1":
                seconds -= (p / "评估-000.json").stat().st_mtime - (
                    p / "预检.json"
                ).stat().st_mtime
            if seconds > 0:
                historical.append(seconds)
    if historical:
        return median(historical)
    return (
        n * (mean(samples) if samples else 8.3)
        + 310
        + 285 * sum(s <= n for s in (32, 64, 130, 260, 520))
    )


def further(pair, seed, stop):
    ds = [lookup(a, seed, stop) for a in pair]
    points = [n for n in (32, 64, 130, 260, 520) if n <= stop]
    rows = {a: {n: one(d, n) for n in points} for a, d in zip(pair, ds)}
    a, b = pair
    delta = compare(rows[a][stop], rows[b][stop])
    msg = f"{a} 与 {b}，种子 {seed}，第 {stop} 次分别成功 {rows[a][stop]['ok']}/30 和 {rows[b][stop]['ok']}/30。仅前者 {len(delta['lost'])} 局，仅后者 {len(delta['won'])} 局。"
    if pair == ["E6", "E7"]:
        reference = next(
            (
                p
                for st in (520, 260, 130)
                if st >= stop and (p := lookup("E2", seed, st)) is not None
            ),
            None,
        )
        ref = one(reference or lookup("E2", 42, 520), stop)["ok"]
        if not reference:
            msg += f"同进度 E2 仅有其他种子参照 {ref}/30，不能作同种子三组归因。"
            return dict(
                pair=pair, seed=seed, stop=stop, text=msg, rows=rows, delta=delta
            )
        strong = rows[a][stop]["ok"] >= max(rows[b][stop]["ok"], ref) + 3
        msg += f"同进度 E2 为 {ref}/30。" + (
            "高分歧屏蔽优于两组，仍需独立重复。"
            if strong
            else "高分歧屏蔽未同时超过原样和随机各 3 局，暂不按分歧清洗。"
        )
    elif pair == ["E3", "E4"]:
        ref = one(lookup("E2"), stop)["ok"]
        msg += f"同进度 E2 为 {ref}/30。初态均衡和阶段均衡相对 E2 分别 {rows[a][stop]['ok'] - ref:+d}、{rows[b][stop]['ok'] - ref:+d} 局。"
    else:
        msg += (
            "相同进度首轮两组分别为 "
            + "、".join(str(one(lookup(x), stop)["ok"]) for x in pair)
            + " 局。"
        )
    return dict(pair=pair, seed=seed, stop=stop, text=msg, rows=rows, delta=delta)


def proceed(launch, publish, deadline):
    path = R / "decision.json"
    if not path.exists():
        write(path, analyze())
    dec = read(path)
    publish("首轮决策", text=dec["text"])
    primary = dec["pair"]
    mode = dec["mode"]
    later = ["E2", "E5"] if mode == "分布" else ["E1", "E2"]
    schedule = [(primary, dec["seed"], 520)]
    if mode == "分歧":
        schedule.append((["E6", "E7"], 142, 260))
    if mode == "重复":
        schedule.append((["E2", "E5"], 242, 520))
    if mode == "长训" and primary == ["E2", "E5"]:
        later = primary
    for seed in (142, 242, 342, 442, 542, 642):
        if not any(set(p) == set(later) and s == seed for p, s, _ in schedule):
            schedule.append((later, seed, 520))
    for k, (pair, seed, maxstep) in enumerate(schedule, 2):
        record = R / f"round{k}.json"
        if record.exists():
            continue
        entry = R / f"choice{k}.json"
        if not entry.exists():
            remain = deadline - time.time()
            options = [
                n
                for n in (520, 260, 130)
                if n <= maxstep and 2 * delay_cost(n) * 1.025 <= remain
            ]
            if not options:
                # 不在已有三组或追加一轮完成后自行停止。余量用于补配对，按已完成的检查点分析。
                target = []
                for s in (142, 242, 342, 442, 542, 642, 742, 842, 942):
                    present = {
                        a
                        for a in ("E1", "E2", "E5", "E6", "E7")
                        if any(lookup(a, s, t) for t in (520, 260, 130))
                    }
                    if present:
                        for a in ("E2", "E5", "E1"):
                            if a not in present:
                                target.append((a, s))
                if k == 2:
                    target = [(a, seed) for a in pair] + target
                target += [
                    (a, s) for s in (1042, 1142, 1242) for a in ("E2", "E1", "E5")
                ]
                for a, s in target:
                    if time.time() >= deadline:
                        return
                    if any(lookup(a, s, b) for b in (130, 260, 520)):
                        continue
                    note = f"剩余时间不足以完成新一对完整轮次，继续补测 {a} 种子 {s}，只比较截止前双方均已完成的检查点。"
                    write(
                        R / f"choice{k}b{s}{a}.json",
                        dict(pair=[a], seed=s, stop=520, text=note),
                    )
                    publish("尾段复测", arm=a, seed=s, target=520, text=note)
                    result = launch(a, s, 520)
                    if not result:
                        return
                    write(
                        R / f"round{k}b{s}{a}.json",
                        dict(
                            run=result,
                            text=f"尾段 {a} 更新 520 次，成功 {one(RUNS / result, 520)['ok']}/30。",
                        ),
                    )
                break
            stop = options[0]
            write(
                entry,
                dict(
                    pair=pair,
                    seed=seed,
                    stop=stop,
                    text=f"第 {k} 轮选择 {'、'.join(pair)}，种子 {seed}，每组 {stop} 次。"
                    + (
                        dec["reason"]
                        if k == 2
                        else "补充匹配训练重复，检查单种子结论是否稳定。"
                    ),
                ),
            )
        selection = read(entry)
        stop = selection["stop"]
        assert selection["pair"] == pair and selection["seed"] == seed
        for a in pair:
            if not launch(a, seed, stop):
                return
        report = further(pair, seed, stop)
        write(record, report)
        publish("成对复核完成", text=report["text"])
    publish("预算收尾", text="预算内的完整对照已收齐，未启动无法形成评估点的训练。")
