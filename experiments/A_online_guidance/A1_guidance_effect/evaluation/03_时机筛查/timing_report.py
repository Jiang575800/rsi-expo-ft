"""从各完整 30 布局批次重建时机实验统计。仅使用标准库。"""

import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import quantiles

FIRST = tuple(2200042 + 100 * j for j in range(8))
SLOW = ("G100", "W115", "W130", "R115", "R130")
COMMON = ("A", *SLOW, "F100", "C100", "D0", "D15", "D30", "P15", "P30")
ARMS = {"original": COMMON + ("SOL", "SAFE", "SOL15"), "fresh": COMMON,
        "anchor": ("A", "NOW", "WAIT15", "WAIT30", "SOL")}
STRATA = {"slow": "已关且接近不足 2 厘米", "moving": "已关且接近至少 2 厘米",
          "unclosed": "未关", "ended": "到第 100 步已结束"}
REPS = 1500


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _check(batch):
    mode, seed, items = batch["mode"], batch["seed"], batch["items"]
    _need(mode in ARMS and type(seed) is int, "阶段或种子错误")
    _need(len(items) == 30 and sorted(x["init"] for x in items) == list(range(20, 50)),
          "未覆盖 20 至 49 号全部 30 个布局")
    origin = items[0]["origin_seed"]
    _need(type(origin) is int and (mode != "anchor" or origin in (142, 242))
          and (mode != "fresh" or origin == seed), "原种子错误")
    for x in items:
        _need(x["seed"] == seed and x["origin_seed"] == origin and x["stratum"] in STRATA,
              "批内身份或分层不符")
        for field in ("t0", "sol_cut", "anchor"):
            v = x[field]
            _need(v is None or (type(v) is int and 0 <= v <= 250 and v % 5 == 0), "切点未对齐")
        arms = x["arms"]
        for name in ARMS[mode]:
            d = arms[name]
            _need(type(d["success"]) is bool and type(d["step"]) is int and 0 < d["step"] <= 250
                  and (d["cut"] is None or (type(d["cut"]) is int and 0 <= d["cut"] < d["step"]))
                  and all(d[k] is None or type(d[k]) is bool for k in ("lift50", "lift75")),
                  "分支字段不全或终止步异常")
        _need(arms["A"]["cut"] is None, "主令组发生介入")
        if mode == "anchor":
            t = x["sol_cut"] if x["sol_cut"] is not None else 100
            _need(x["anchor"] == t, "共同锚点错位")
            for name, offset in (("NOW", 0), ("WAIT15", 15), ("WAIT30", 30)):
                at = t + offset
                _need(arms[name]["cut"] == (at if at < arms["A"]["step"] else None), "等待起点不符")
            expected = arms["A" if x["sol_cut"] is None else "NOW"]
            _need(all(arms["SOL"][k] == expected[k] for k in ("cut", "success", "step")),
                  "SOL 与原选令分支不符")
        else:
            for a, eligible in (("G100", ("slow",)), ("C100", ("slow", "moving")),
                                ("F100", ("slow", "moving", "unclosed"))):
                _need(arms[a]["cut"] == (100 if x["stratum"] in eligible else None),
                      "100 步分层与介入不符")
                ref = arms["F100"] if x["stratum"] in eligible else arms["A"]
                _need((arms[a]["success"], arms[a]["step"]) == (ref["success"], ref["step"]),
                      "100 步策略与对应实际分支不一致")
            for t in (115, 130):
                w, r = arms[f"W{t}"], arms[f"R{t}"]
                expected = t if x["stratum"] == "slow" and t < arms["A"]["step"] else None
                _need(w["cut"] == expected and r["cut"] in (None, expected), "迟滞组等待时机错误")
                for variant in (w, r):
                    ref = w if variant["cut"] is not None else arms["A"]
                    _need((variant["step"], variant["success"]) == (ref["step"], ref["success"]),
                          "等待或复查策略与实际分支不一致")


def _scan(out):
    files = sorted((out / "batches").glob("*/result.json"))
    status, valid = [], defaultdict(list)
    for path in files:
        row = {"目录": path.parent.name}
        status.append(row)
        try:
            batch = json.loads(path.read_bytes())
            _check(batch)
            key = batch["mode"], batch["seed"]
            row.update(阶段=key[0], 种子=key[1], 原种子=batch["items"][0]["origin_seed"])
            valid[key].append((row, batch))
        except (AttributeError, ValueError, TypeError, KeyError, IndexError, OSError) as exc:
            row["状态"] = str(exc) if type(exc) is ValueError else "字段不全或文件不可读"
    ready = defaultdict(list)
    for (mode, seed), entries in sorted(valid.items()):
        for row, batch in entries:
            if len(entries) != 1:
                row["状态"] = "同阶段种子重复，暂不纳入"
            else:
                row["状态"] = "完成"
                ready[mode].append(batch)
    for folder in sorted((out / "batches").glob("*")):
        if folder.is_dir() and not (folder / "result.json").is_file():
            status.append({"目录": folder.name, "状态": "尚无完整结果"})
    return status, ready


@lru_cache(maxsize=30)
def _draws(k):
    rng = Random(42)
    return [rng.choices(range(k), k=k) for _ in range(REPS)]


def _estimate(rows, deltas, anchor):
    """固定全部种子。锚点重复先在原现场内平均，区间再以布局为抽样单位。"""
    sites = defaultdict(list)
    for x, v in zip(rows, deltas):
        key = (x["init"], x["origin_seed"] if anchor else x["seed"])
        sites[key].append(v)
    by_layout = defaultdict(list)
    for (i, _), values in sites.items():
        by_layout[i].append(sum(values) / len(values))
    groups = [by_layout[i] for i in sorted(by_layout)]
    totals = [sum(v) for v in groups]
    counts = [len(v) for v in groups]
    ci = None
    if len(groups) > 1:
        dist = [100 * sum(totals[i] for i in draw) / sum(counts[i] for i in draw)
                for draw in _draws(len(groups))]
        q = quantiles(dist, n=40, method="inclusive")
        ci = [round(q[0], 4), round(q[-1], 4)]
    return {"配对数": len(rows), "现场数": len(sites), "布局数": len(groups),
            "净百分点": 100 * sum(totals) / len(sites) if sites else None, "区间": ci}


def _paired(rows, a, b="A", *, field="success", anchor=False):
    selected = [r for r in rows if all(r["arms"][k][field] is not None for k in (a, b))]
    v = [(r["arms"][a][field], r["arms"][b][field]) for r in selected]
    delta = [x - y for x, y in v]
    return {"策略": a, "对照": b, "策略达成": sum(x for x, y in v), "对照达成": sum(y for x, y in v),
            "实际介入": sum(r["arms"][a]["cut"] is not None for r in selected),
            "救回": delta.count(1), "损失": delta.count(-1), "净救回": sum(delta),
            "缺失": len(rows) - len(selected), **_estimate(selected, delta, anchor)}


def _matched(batches):
    """每个种子固定已关局中的介入名额，使用已执行的 C100 与 A 分支求精确期望。"""
    per_seed, rows, contrasts = [], [], []
    for batch in batches:
        items = batch["items"]
        m = sum(x["arms"]["C100"]["cut"] is not None for x in items)
        k = sum(x["arms"]["G100"]["cut"] is not None for x in items)
        p = k / m if m else 0
        a, c, g = (sum(x["arms"][arm]["success"] for x in items) for arm in ("A", "C100", "G100"))
        per_seed.append({"种子": batch["seed"], "已关": m, "介入名额": k, "A成功": a, "G100成功": g,
                         "等量随机期望成功": a + p * (c - a)})
        for x in items:
            r = x["arms"]
            rows.append(x)
            contrasts.append(r["G100"]["success"] - r["A"]["success"]
                             - p * (r["C100"]["success"] - r["A"]["success"]))
    return {"分批": per_seed, "G100成功": sum(v["G100成功"] for v in per_seed),
            "等量随机期望成功": sum(v["等量随机期望成功"] for v in per_seed),
            "相对期望净增": sum(contrasts), **_estimate(rows, contrasts, False)}


def _whole(batches):
    if not batches:
        return None
    rows = [r for b in batches for r in b["items"]]
    slow = [r for r in rows if r["stratum"] == "slow"]
    names = ARMS[batches[0]["mode"]]
    return {"种子": [b["seed"] for b in batches], "配对数": len(rows),
            "A成功": sum(x["arms"]["A"]["success"] for x in rows),
            "相对主令": {a: _paired(rows, a) for a in names if a != "A"},
            "第100步直接比较": [_paired(rows, "G100", b) for b in ("C100", "F100")],
            "等量随机对照": _matched(batches),
            "强制介入分层": {key: _paired([r for r in rows if r["stratum"] == key], "F100")
                             for key in STRATA},
            "迟滞子集相对主令": {a: _paired(slow, a) for a in SLOW},
            "等待和复查": [_paired(rows, a, b) for a, b in
                           (("W115", "G100"), ("W130", "G100"),
                            ("R115", "W115"), ("R130", "W130"),
                            ("R115", "G100"), ("R130", "G100"))],
            "时机和筛选": [_paired(rows, a, b) for a, b in
                           (("D15", "D0"), ("D30", "D0"), ("P15", "D15"), ("P30", "D30"))]}


def _anchors(batches):
    rows = [r for b in batches for r in b["items"]]
    output = {"噪声批次": dict(sorted(Counter(b["items"][0]["origin_seed"] for b in batches).items())),
              "分层": {}}
    for key, has_cut in (("原先介入", True), ("原先保持", False)):
        subset = [r for r in rows if (r["sol_cut"] is not None) == has_cut]
        if not subset:
            continue
        output["分层"][key] = {
            "相对主令": {a: _paired(subset, a, anchor=True) for a in ARMS["anchor"][1:]},
            "相对立即": [_paired(subset, a, "NOW", anchor=True) for a in ("WAIT15", "WAIT30")],
            "共同窗口抬升": {str(t): [_paired(subset, a, field=f"lift{t}", anchor=True)
                                      for a in ("NOW", "WAIT15", "WAIT30")] for t in (50, 75)},
        }
    return output


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.2f}"
    if isinstance(v, list):
        return " 至 ".join(map(_fmt, v))
    return str(v)


def _table(lines, headers, data):
    lines.extend(["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
    for row in data:
        lines.append("| " + " | ".join(map(_fmt, row)) + " |")
    lines.append("")


def _contrasts(lines, entries, label="比较"):
    _table(lines, [label, "配对", "介入", "策略成功", "对照成功", "救回", "损失", "净救回",
                   "净百分点", "95% 区间（百分点）"],
           [[name, d["配对数"], d["实际介入"], d["策略达成"], d["对照达成"],
             d["救回"], d["损失"], d["净救回"], d["净百分点"], d["区间"]] for name, d in entries])


def _comparisons(lines, entries):
    _contrasts(lines, [(d["策略"] + " 对 " + d["对照"], d) for d in entries])


def _markdown(report):
    count = len(report["批次"])
    done = sum(v["状态"] == "完成" for v in report["批次"])
    lines = ["# 放碗子命令的介入时机", "",
             f"已纳入 {done} 个完整批次，另有 {count - done} 个批次尚未完成或未通过核对。"
             "每批 30 个布局，局内最多 250 步，同一布局和噪声下做配对比较。"
             "未达到切点的局沿用主令结果，仍计入整任务分母。", "",
             "主比较为 G100 对 A。A 始终执行主令。F100 在第 100 步强制介入，C100 只在抽屉已关时介入。"
             "G100 还要求从第 80 步至第 100 步末端到碗的水平距离净缩短不足 2 厘米。"
             "仿真状态用于检验介入条件，不代表视觉教师已经能识别这些状态。", "",
             "W115 和 W130 只在第 100 步符合 G100 条件的局中，分别等到第 115 步和第 130 步再介入。"
             "R115 和 R130 在相同的等待后，额外要求当时抽屉仍关闭，最近 20 步净接近不足 2 厘米。", "",
             "D0 在首个连续 5 步关好抽屉的动作块边界介入，D15 和 D30 分别推迟 15 步和 30 步，"
             "最晚第 200 步介入。P15 和 P30 只在等待期间仍关好、未触碗、碗未升高 2 厘米、"
             "最大净接近不足 2 厘米且当前距碗超过 5 厘米时介入。", "",
             "新种子从开局改变动作噪声。原现场复测保留已记录的前缀，只从锚点开始改变后续噪声。"
             "两类结果分开统计，各策略共用同一批对照，不把不同策略的局数相加。", "",
             "区间按布局有放回重采样 1,500 次，固定随机种子 42，保留布局内全部种子和重复，"
             "取净差的 2.5% 与 97.5% 分位数。条件分层只抽取该层出现过的布局。"
             "不足两个布局不列区间。多个比较均为逐项区间。"]
    for title in ("新种子前八批", "新种子全部", "原种子复算"):
        if title == "原种子复算" and report[title] is None:
            continue
        lines += ["", "## " + title, ""]
        data = report[title]
        if title == "原种子复算":
            lines.append("使用既有动作种子的轨迹重复分析，不能作为独立确认。"
                         "SOL 沿用原判断，SAFE 额外要求抽屉已关，SOL15 把原介入延迟 15 步。")
        else:
            lines.append("沿用原 30 个布局，更换从开局开始的动作噪声。全部批次包含前八批中已完成的种子。")
        if title == "新种子前八批" and report["前八批缺失"]:
            lines.append("尚缺 " + "、".join(map(str, report["前八批缺失"])) + "。当前仅统计已完成的指定种子。")
        if data is None:
            lines += ["", "暂无完整批次。"]
            continue
        lines += ["", f"共 {len(data['种子'])} 个种子，主令成功 {data['A成功']}/{data['配对数']} 局。",
                  "", "### 各策略相对主令"]
        _comparisons(lines, data["相对主令"].values())
        if title != "原种子复算":
            lines += ["### 第 100 步介入条件的直接比较"]
            _comparisons(lines, data["第100步直接比较"])
        rand = data["等量随机对照"]
        lines += ["### G100 与等量随机介入", "",
                  "每个种子在第 100 步已关抽屉且未结束的局中，随机选取与 G100 相同数量的局。"
                  "期望成功数等于 A 成功数加上 C100 与 A 的成功数差乘以该批介入比例。"
                  "没有符合条件的局时沿用 A。重采样固定各批原有比例。该对照是计算期望，未新增仿真。"]
        _table(lines, ["分母", "G100 成功", "随机期望成功", "相对期望净增", "净百分点", "95% 区间（百分点）"],
               [[rand[k] for k in ("配对数", "G100成功", "等量随机期望成功", "相对期望净增", "净百分点", "区间")]])
        lines += ["### 第 100 步强制介入相对主令"]
        _contrasts(lines, [(STRATA[k], d) for k, d in data["强制介入分层"].items()], "第 100 步状态")
        lines += ["### 立即介入、等待和复查", "", "以下比较保留全部布局，包含第 100 步不符合介入条件的局。"]
        _comparisons(lines, data["等待和复查"])
        lines += ["### 第 100 步已关且接近不足 2 厘米的子集", "",
                  "按第 100 步的状态固定分母，复查后未介入的局仍保留。"]
        _comparisons(lines, data["迟滞子集相对主令"].values())
        lines += ["### 等待时长和迟滞筛选"]
        _comparisons(lines, data["时机和筛选"])
    lines += ["", "## 原现场更换后续噪声", "",
              "原先介入的局以 Sol 选中的时刻为共同起点，原先保持的局以第 100 步为共同起点。"
              "NOW 立即介入，WAIT15 和 WAIT30 从同一起点等待。"
              "相同原种子、布局的重复续跑属于同一现场。表中计数包括重复续跑，净百分点先在每个原现场内部平均，"
              "再对现场等权平均。两种原种子的重复数不等时，净百分点可能与总净救回除以总配对数不同。"]
    anchors = report["锚点"]
    if not anchors["分层"]:
        lines += ["", "暂无完整批次。"]
    else:
        lines += ["", "，".join(f"原种子 {s} 完成 {n} 批" for s, n in anchors["噪声批次"].items()) + "。"]
    for name, group in anchors["分层"].items():
        d = group["相对主令"]["NOW"]
        lines += ["", "### " + name, "", f"共 {d['现场数']} 个原现场，涉及 {d['布局数']} 个布局。"]
        _comparisons(lines, [*(group["相对主令"][a] for a in ("NOW", "WAIT15", "WAIT30")),
                             *group["相对立即"]])
        lines += ["抬升以共用起点计算。仅纳入两臂都有记录的同窗口配对。"]
        _table(lines, ["窗口", "策略", "配对", "缺失", "策略抬升", "A 抬升", "净百分点", "95% 区间（百分点）"],
               [[t + " 步", r["策略"], r["配对数"], r["缺失"], r["策略达成"], r["对照达成"],
                 r["净百分点"], r["区间"]] for t, values in group["共同窗口抬升"].items() for r in values])
    skipped = [d for d in report["批次"] if d["状态"] != "完成"]
    if skipped:
        lines += ["## 暂未纳入的批次"]
        _table(lines, ["目录", "原因"], [[r["目录"], r["状态"]] for r in skipped])
    return "\n".join(lines)


def write_report(out: Path):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    status, ready = _scan(out)
    fresh = ready["fresh"]
    subset = [b for b in fresh if b["seed"] in FIRST]
    initial = _whole(subset)
    report = {
        "批次": status, "前八批缺失": sorted(set(FIRST) - {b["seed"] for b in subset}),
        "新种子前八批": initial, "新种子全部": initial if len(subset) == len(fresh) else _whole(fresh),
        "原种子复算": _whole(ready["original"]), "锚点": _anchors(ready["anchor"]),
    }
    for ext, content in (("json", json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)),
                         ("md", _markdown(report))):
        path = out / ("时机实验汇总." + ext)
        tmp = path.with_suffix(f".{ext}.{os.getpid()}.part")
        tmp.write_text(content + "\n", encoding="utf-8")
        tmp.replace(path)
    return report


if __name__ == "__main__":
    import sys
    write_report(Path(sys.argv[1]))
