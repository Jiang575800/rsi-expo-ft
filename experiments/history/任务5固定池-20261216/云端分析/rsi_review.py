"""任务 5 固定池只读复核。用 python3 -I -B rsi_review.py < snapshot.json 离线运行。"""

import json
import math
import re
import sys
import time
from statistics import median

END = 1797566400  # 北京时间 2026 年 12 月 18 日中午
STEPS = (130, 260, 520)
SEEDS = (42, 142, 242)
FAMILIES = {"分歧": ("E6", "E7"), "效率": ("E8", "E9"), "专家": ("E10", "E1")}
NAME = re.compile(r"(E(?:10|[1-9]))_(42|142|242)_(130|260|520)(?:_r[1-9][0-9]{0,3})?")
CHOICE = re.compile(
    r"第 ([2-9]|1[0-3]) 轮(?:选择 |，)(E(?:10|[1-9])(?:、E[1-9])?)，种子 (42|142|242)，每组 (130|260|520) 次。"
)


def check(ok):
    if not ok:
        raise ValueError("快照不符合本次实验约定")


def rows(runs):
    data, incomplete = {}, {}
    for r in runs:
        name, n = r["name"], r["updates"]
        match = NAME.fullmatch(name)
        check(match and type(n) is int and type(r["done"]) is bool)
        arm, seed, end = match.groups()
        seed, end = int(seed), int(end)
        check(0 <= n <= end)
        if not r["done"]:
            incomplete[name] = n
            continue
        group = data.setdefault(seed, {})
        check(r["checked"] is True and n == end and arm not in group)
        points = {}
        for c in r["checks"]:
            t, ok, inside = c["step"], c["success"], c["inside"]
            check(all(type(x) is int for x in (t, ok, inside)))
            check(0 <= ok <= inside <= 30 and t not in points)
            points[t] = c
        check(set(points) - {0} == {t for t in (32, 64, *STEPS) if t <= end})
        group[arm] = points
    return data, incomplete


def compare(group, family, limit=520):
    arm, ctrl = FAMILIES[family]
    if not all(a in group for a in (arm, ctrl, "E2")):
        return None
    common = [
        t for t in STEPS if t <= limit and all(t in group[a] for a in (arm, ctrl, "E2"))
    ]
    delta = {
        a: [group[arm][t]["success"] - group[a][t]["success"] for t in common]
        for a in ("E2", ctrl)
    }
    margin = delta["E2"] if family == "专家" else list(map(min, *delta.values()))
    hit = sum(d >= 3 for d in margin) >= 2 and margin[-1] >= 0
    ctrl_diff = [a - b for a, b in zip(delta["E2"], delta[ctrl])]
    return {
        "共同步数": common,
        ctrl + "减E2": ctrl_diff,
        "实验组": arm,
        "减各对照成功局数": delta,
        "达复核线": hit if len(common) >= 2 else None,
        "排序中位数": median(margin),
    }


def long_training(points):
    if 520 not in points:
        return None
    a, b = points[130], points[520]
    sources = []
    for source, label in (("demo", "专家"), ("online", "在线")):
        start, end = a.get("loss", {}), b.get("loss", {})
        tr, val = "train_" + source, "val_" + source
        vals = [d.get(k) for d in (start, end) for k in (tr, val)]
        if not all(
            type(x) in (float, int) and math.isfinite(x) and x > 0 for x in vals
        ):
            return None
        if end[tr] <= start[tr] * 0.97 and end[val] >= start[val] * 1.03:
            sources.append(label)
    diff = b["success"] - a["success"]
    return {
        "成功变化": diff,
        "训练降验证升均至少3%的来源": sources,
        "达长训筛查线": diff <= -3 and bool(sources),
    }


def decisions(notices):
    result = {"选组": [], "复核轮": []}
    for item in notices:
        label = item["label"]
        if re.fullmatch(r"round(?:[2-9]|1[0-3])", label):
            result["复核轮"].append(int(label[5:]))
        elif label == "choice8a":
            for order in ("分歧、效率", "效率、分歧"):
                if "种子 142 依次复核" + order + "和专家曝光对照。" in item["text"]:
                    result["种子142顺序"] = order.split("、") + ["专家"]
        elif label == "choice4b142E5":
            result["第4轮补测"] = "E5种子142"
        elif re.fullmatch(r"choice(?:[2-9]|1[0-3])", label):
            m = CHOICE.match(item["text"])
            check(m and m[1] == label[6:])
            result["选组"].append([int(m[1]), m[2], int(m[3]), int(m[4])])
    for key in ("选组", "复核轮"):
        result[key].sort()
    return result


def review(z, now=None):
    now = int(time.time()) if now is None else now
    stamp, state, watch = z["utc"], z["state"], z.get("watchdog", {})
    check(
        type(stamp) is int
        and 0 < stamp < 10**10
        and type(z["expired"]) is bool
        and type(z["alive"]) is bool
    )
    check(isinstance(z["runs"], list) and isinstance(z["notices"], list))
    data, pending = rows(z["runs"])
    log = decisions(z["notices"])
    outcome, scores = {}, {}
    for seed in SEEDS:
        if seed not in data:
            continue
        g = data[seed]
        counts = {a: [p[t]["success"] for t in STEPS if t in p] for a, p in g.items()}
        scores[seed] = {f: score for f in FAMILIES if (score := compare(g, f))}
        outcome[seed] = {
            "成功局数": counts,
            "对照": scores[seed],
            "E2长训130到520": long_training(g.get("E2", {})),
        }
    repeat = {}
    for family in FAMILIES:
        if all(family in scores.get(s, {}) for s in (42, 142)):
            end = min(scores[s][family]["共同步数"][-1] for s in (42, 142))
            repeat[family] = {
                "共同末步": end,
                "达复核线": {
                    s: compare(data[s], family, end)["达复核线"] for s in (42, 142)
                },
            }

    stage, action = state["stage"], watch.get("action")
    recognized = stage in ("训练与评估", "完成单组", "成对复核完成") or bool(
        re.fullmatch(
            r"复测 E(?:10|[1-9]) 种子 (?:42|142|242) 第 (?:130|260|520) 次的 300 步表现",
            stage,
        )
    )
    closed = (
        z["expired"]
        or max(now, stamp) >= END
        or stage in ("截止", "预算收尾")
        or action == "final"
    )
    stale = not -30 <= now - stamp <= 240
    monitored = (
        type(watch.get("timestamp")) is int and 0 <= stamp - watch["timestamp"] <= 240
    )
    active = state.get("run")
    if closed:
        status, advice = "已到截止或收尾", "只复核记录，不安排新实验。"
    elif stale:
        status, advice = "快照过期或时钟异常", "只作历史参考，需重新读取。"
    elif (
        not data
        or not monitored
        or action != "running"
        or not z["alive"]
        or not recognized
        or (
            stage == "训练与评估"
            and (active not in pending or watch.get("run") != active)
        )
    ):
        status, advice = "状态待核验", "等待服务器复核，不重复调度。"
    else:
        status, advice = (
            "正常",
            "按已有队列复核。优先使用独立初态和新随机遮罩验证重复出现的优势。",
        )
        first = scores.get(42, {})
        if not all(f in first for f in FAMILIES):
            missing = next(f for f in FAMILIES if f not in first)
            advice = f"等待种子42的{missing}对照完整，保留既有调度。"
        elif len(repeat) < 3:
            priority = sorted(
                ("分歧", "效率"),
                key=lambda f: (bool(first[f]["达复核线"]), first[f]["排序中位数"]),
                reverse=True,
            )
            order = log.get("种子142顺序", [*priority, "专家"])
            advice = (
                "种子142尚待配对复核的方向为"
                + "、".join(f for f in order if f not in repeat)
                + "，由原队列按预算推进。"
            )
    return {
        "快照Unix秒": stamp,
        "调度存活": z["alive"],
        "快照中的当前组": active if active in pending else None,
        "已过期或时钟异常": stale,
        "状态": status,
        "未完成组更新数": pending,
        "现有调度": log,
        "各训练种子": outcome,
        "跨种子复核": repeat,
        "下一步建议": advice,
        "口径": "成功局数按130、260、520步排列，至各组终点。每点30局，同批初态。只比较同种子共同步数，不能由汇总推断逐局得失或显著性。至少两处比E2及随机均多3局且终点不反向才达复核线。E10只对E2判线，另列与E1的差，有效批量与归一化仍有差异。空值表示证据不足。只读建议，不调度任务。",
    }


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs))
    return obj


def main():
    try:
        raw = sys.stdin.buffer.read(2_000_001)
        check(len(raw) <= 2_000_000)
        result = review(json.loads(raw, object_pairs_hook=unique))
    except (
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        RecursionError,
        OverflowError,
    ):
        print('{"状态":"输入无效","下一步建议":"暂停推断，检查完整性和重复记录。"}')
        return 2
    print(
        json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
