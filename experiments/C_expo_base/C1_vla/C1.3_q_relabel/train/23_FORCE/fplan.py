"""只提供预登记科研判据和预算复核。这个模块没有调度、提交或授权接口。"""

import math
import time


def require(ok, why):
    if not ok:
        raise ValueError(why)


def valid(x, n):
    return type(x) is int and 0 <= x <= n


def decision(why, winner=None, **data):
    return {"结论与下一步": why, "候选方法": winner, "可直接提交": False, **data}


def screen(scores, flips, *, stable, recovery_harm, expanded=False):
    """只消费通过来源审计的 742×130 成对结果。B′不得代替 B。"""
    require(
        set(scores) == {"B", "BP", "U", "D", "T", "M"}
        and all(valid(x, 30) for x in scores.values()),
        "短跑组不全或分数不合法",
    )
    gap = abs(scores["B"] - scores["BP"])
    require(
        valid(flips, 30)
        and gap
        <= flips
        <= min(sum(scores[k] for k in ("B", "BP")), 60 - scores["B"] - scores["BP"])
        and (flips - gap) % 2 == 0,
        "翻转不可能",
    )
    require(
        all(type(x) is bool for x in [stable, recovery_harm, expanded]), "缺少验收信息"
    )
    if not stable or gap >= 3 or flips >= 5:
        return decision("暂停，定位评估与训练波动，必要时全组预登记同一多噪声复核")
    if recovery_harm or all(scores[k] <= scores["B"] - 3 for k in ("D", "T")):
        return decision("停止扩大，检查恢复损害、动作坐标、夹爪与 Q 误排")
    diff = {k: {c: scores[k] - scores[c] for c in ("B", "U", "M")} for k in ("D", "T")}
    for k in ("D", "T"):
        if min(diff[k]["B"], diff[k]["U"]) >= max(2, gap + 1) and diff[k]["M"] >= 0:
            return decision("优先完整复核两种子共同260步，同期加入E10", k, 净胜=diff)
    return decision(
        "停止该方向，保留阴性结果"
        if expanded
        else "只允许另登记一次扩覆盖，固定温度与主头，先核查非边界输入",
        净胜=diff,
    )


def replicate(w, at260, stress, at520=None):
    """顺序为842、942。受扰值为每臂(等时,受扰)。只读经逐局审核的统计量。"""
    require(w in ("T", "D"), "未指定唯一胜出臂")
    arms = {"B", "M", "U", "E10", w}
    for records in (at260, stress) + (() if at520 is None else (at520,)):
        require(
            set(records) == {842, 942}
            and all(set(r) == arms for r in records.values()),
            "复核种子或对照错误",
        )
    for records in (at260, at520 or {}):
        require(
            all(valid(x, 30) for r in records.values() for x in r.values()),
            "复核计数错误",
        )
    require(
        all(
            len(v) == 2 and all(valid(x, 12) for x in v)
            for r in stress.values()
            for v in r.values()
        ),
        "受扰计数有误",
    )
    diffs = {
        c: [at260[s][w] - at260[s][c] for s in (842, 942)] for c in sorted(arms - {w})
    }
    controls = ("B", "U", "M", "E10")
    harm = []
    for c in controls:
        for tag in ("受扰", "受扰减等时"):

            def effect(v, mode=tag):
                return v[1] if mode == "受扰" else v[1] - v[0]

            if all(effect(r[w]) - effect(r[c]) <= -3 for r in stress.values()):
                harm.append([c, tag])
    floor = any(all(v[1] == 0 for v in r.values()) for r in stress.values())
    passes = (
        all(min(diffs[c]) > 0 and sum(diffs[c]) >= 6 for c in ("B", "U"))
        and min(diffs["M"]) >= 0
        and sum(diffs["M"]) > 0
    )
    late = (
        None
        if at520 is None
        else any(r[w] < r[c] for c in ("B", "U") for r in at520.values())
    )
    expert = all(r[w] < r["E10"] for r in at260.values())
    detail = {
        "260净胜": diffs,
        "260主判据": passes,
        "520反转": late,
        "受扰地板": floor,
        "受扰预警": harm,
        "两种子均输E10": expert,
    }
    if harm or floor:
        return decision("暂停扩大，复核受扰可辨性与必要恢复", **detail)
    if not passes or late:
        return decision("不扩大，复核跨种子差异或晚期反转", **detail)
    if expert:
        return decision("优先查专家曝光与训练时长，暂缓在线", **detail)
    return decision(
        "先在842种子验证新旧教师交集，520耐久单列，在线仍需独立验收", w, **detail
    )


def refresh(triples, *, prefix_verified, intersection_adequate):
    require(set(triples) in ({842}, {842, 942}), "教师复核顺序错误")
    require(
        all(len(t) == 3 and all(valid(x, 30) for x in t) for t in triples.values()),
        "教师三组不全",
    )
    if prefix_verified is not True or intersection_adequate is not True:
        return decision("前缀或交集证据不足，暂停教师归因")
    new, old, uniform = triples[842]
    if new - max(old, uniform) < 2:
        return decision("不补第二种子，保留固定教师")
    if 942 not in triples:
        return decision("第二种子复核相同交集实验")
    new, old, uniform = triples[942]
    return decision(
        "考虑每130步刷新与固定教师同期520步"
        if new > max(old, uniform)
        else "未跨种子复现，保留固定教师"
    )


def online(n, base, full, *, prereq, comparable, hits, stable):
    """前置证据需含新授权、固定池与520、恢复、受扰、接口及成熟状态干跑。"""
    steps = [32, 80, 128, 192, 384, 512]
    require(
        n in steps
        and all(
            set(a) == {"B", "U", "W"} and all(valid(v, 30) for v in a.values())
            for a in (base, full)
        ),
        "在线同档结果不全",
    )
    require(
        set(hits) == {"U", "W"}
        and all(type(v) is int and v >= 0 for v in hits.values()),
        "命中轨迹数错误",
    )
    if not all(e is True for e in (prereq, comparable, stable)):
        return decision("停止在线扩大，核查授权、同档、耐久、恢复和退化")
    enough = min(hits.values()) >= 2
    if n == 32:
        return decision(
            "只查工程与新增成功，下一档80"
            if enough
            else "查曝光和采集链，暂不作效果判断"
        )
    gap = base["W"] - max(base["B"], base["U"])
    if n == 80 and (not enough or abs(gap) in (1, 2)) and full["W"] >= full["B"] - 2:
        return decision("共同补到128一次，不挑最佳档")
    if not enough or gap < 2 or full["W"] < full["B"] - 2:
        return decision("停止扩大，曝光不足或未达预设收益")
    return decision(
        "汇总全档结果"
        if n == 512
        else "复核预算后考虑下一档"
        + str(192 if n <= 128 else steps[steps.index(n) + 1])
    )


def budget(s, now, actual=()):
    """新旧工作交接后只计原训练截止内时间。实际训练按慢侧估时，预留一次完整重跑。"""
    tab = s["固定池逐局复算"]
    require("100_R2_442_130" in tab, "前序 R2 未完成")
    costs = {int(n): math.ceil(v + 30) for n, v in s["实测慢速秒"].items()}
    require(all(math.isfinite(t) and t > 0 for t in actual), "无效计时")
    costs[130] = max(costs[130], *(math.ceil(v + 30) for v in actual), 0)
    final = s["预算"]["final"]
    return {
        "时点": s["获取时间"],
        "训练剩余秒": max(0, final - now),
        "整组含20%余量秒": {
            n: math.ceil(costs[n] * count * 1.2)
            for n, count in [(130, 6), (260, 10), (520, 10)]
        },
        "另留一次整组中单臂重跑秒": {
            n: math.ceil(costs[n] * 1.2) for n in (130, 260, 520)
        },
        "已验收短跑用时秒": list(actual),
        "备注": "旧Q72最后一组为442的R2。估时不含候选、分支、技术验收及缺少实测的新开销。机时以原作业为准。",
    }


if __name__ == "__main__":
    import json

    from faudit import Q, R, get, sha, summary

    ack = get(R / "priority_ack.json")
    require(
        ack["id"] == "FORCE-PRIORITY-1219"
        and ack["online"] is False
        and ack["executor"] == sha(Q / "q72.py"),
        "切换记录错误",
    )
    actual = []
    for name in ["B", "BP", "M", "U", "D", "T"]:
        rec = R / "receipts" / f"210_force36_{name}_742.json"
        if rec.exists():
            r = get(rec)
            require(
                r["key"] == rec.stem
                and sha(Q / "receipts" / (rec.stem + ".ok.json")) == r["source"],
                "短跑回执不匹配",
            )
            actual.append(r["elapsed"])
    print(
        json.dumps(
            decision(
                "既有云端派发独立运行。仅复核预算，在线未开放",
                预算=budget(summary(), int(time.time()), actual),
            ),
            ensure_ascii=False,
        )
    )
