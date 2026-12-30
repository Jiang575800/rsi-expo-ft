"""按完整任务批次汇总首阶段主动介入。只读结果文件，无仿真和模型依赖。"""

import json
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import median, quantiles

FIRST = tuple(4200042 + 100 * j for j in range(8))
EXTENSION = (2, 5, 45, 63)
TASKS = (1,) + EXTENSION
PAIRS = ("S-A", "S-M", "M-A")
WITH_LONG = PAIRS + ("L-A", "L-S")
LABEL = {"全量": "全部配对", "触发子集": "S 实际触发的配对"}
REPS = 1500


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _check(batch):
    t, seed, rows = batch["task"], batch["seed"], batch["items"]
    _need(type(t) is int and t in TASKS and type(seed) is int, "任务或种子错误")
    _need(len(rows) == 30 and sorted(r["init"] for r in rows) == list(range(20, 50)),
          "需要 20 至 49 号各一个布局")
    for row in rows:
        _need((row["task"], row["seed"]) == (t, seed), "任务或种子混批")
        for arm in ("ASML" if "L" in row["arms"] else "ASM"):
            d = row["arms"][arm]
            _need(type(d["success"]) is bool and type(d["step"]) is int and d["step"] > 0
                  and (d["cut"] is None or (arm != "A" and type(d["cut"]) is int
                                             and 0 <= d["cut"] < d["step"])), "分支结果或切点错误")
        if "L" in row["arms"]:
            _need(row["arms"]["L"]["cut"] == row["arms"]["S"]["cut"], "长短子令切点不同")


def _scan(out):
    status, found = [], defaultdict(list)
    for folder in sorted((out / "batches").glob("*")):
        if not folder.is_dir():
            continue
        row = {"目录": folder.name, "状态": "尚未生成结果"}
        status.append(row)
        path = folder / "result.json"
        if not path.is_file():
            continue
        try:
            b = json.loads(path.read_bytes())
            _check(b)
            row.update(任务=b["task"], 种子=b["seed"])
            found[b["task"], b["seed"]].append((row, b["items"]))
        except (ValueError, KeyError, IndexError, TypeError, OSError, AttributeError) as exc:
            row["状态"] = str(exc) if type(exc) is ValueError else "字段缺失或文件不可读"
    by_task = defaultdict(dict)
    for (t, seed), files in sorted(found.items()):
        if len(files) != 1:
            for row, _ in files:
                row["状态"] = "重复任务与种子，暂不纳入"
            continue
        row, items = files[0]
        row["状态"] = "已纳入"
        by_task[t][seed] = items
    return status, by_task


@lru_cache(maxsize=12)
def _draws(task, size):
    rng = Random(42 + task)
    return [rng.choices(range(size), k=size) for _ in range(REPS)]


def _ci(draws):
    if not draws:
        return None
    q = quantiles(draws, n=40, method="inclusive")
    return [round(q[0], 4), round(q[-1], 4)]


def _cohort(rows, task=None, has_l=False):
    """同一布局内保留不同种子。各比较共用重采样序列。"""
    n = len(rows)
    results = {"配对数": n, "布局数": len({r["init"] for r in rows})}
    arms = [r["arms"] for r in rows]
    results["成功"] = {a: sum(g[a]["success"] for g in arms) for a in ("ASML" if has_l else "ASM")}
    results["成功率%"] = {a: 100 * x / n if n else None for a, x in results["成功"].items()}
    cuts = {a: [g[a]["cut"] for g in arms if g[a]["cut"] is not None] for a in "SM"}
    results["触发"] = {a: len(ts) for a, ts in cuts.items()}
    results["触发率%"] = {a: 100 * len(ts) / n if n else None for a, ts in cuts.items()}
    results["S切点中位数"] = median(cuts["S"]) if cuts["S"] else None
    results["时刻不同"] = sum(g["S"]["cut"] != g["M"]["cut"] for g in arms)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["init"]].append(r["arms"])
    groups = [grouped[i] for i in sorted(grouped)]
    samples = _draws(task, len(groups)) if task is not None and len(groups) >= 2 else []
    if samples:
        sizes = [len(g) for g in groups]
        scale = [100 / sum(sizes[i] for i in draw) for draw in samples]
    distributions = {}
    for pair in (WITH_LONG if has_l else PAIRS):
        a, b = pair.split("-")
        diffs = [[g[a]["success"] - g[b]["success"] for g in group] for group in groups]
        totals = [sum(ds) for ds in diffs]
        wins = sum(ds.count(1) for ds in diffs)
        losses = sum(ds.count(-1) for ds in diffs)
        d = {"救回": wins, "损失": losses, "净救回": wins - losses,
             "净百分点": 100 * (wins - losses) / n if n else None}
        if task is not None:
            dist = [factor * sum(totals[i] for i in draw) for factor, draw in zip(scale, samples)] if samples else []
            distributions[pair] = dist
            d["95%区间"] = _ci(dist)
        results[pair] = d
    return results, distributions


def _macro(groups, targets):
    """等权宏平均仅纳入有完整批次且该分母非空的扩展任务。"""
    included = [t for t in targets if t in groups]
    result = {"任务": included, "缺失或无样本": [t for t in targets if t not in groups]}
    if not included:
        return result
    for pair in WITH_LONG:
        if not all(pair in groups[t][0] for t in included):
            continue
        effects = [groups[t][0][pair]["净百分点"] for t in included]
        dists = [groups[t][1][pair] for t in included]
        dist = [sum(x) / len(included) for x in zip(*dists)]
        result[pair] = {"净百分点": sum(effects) / len(effects), "95%区间": _ci(dist),
                        "正向任务": [t for t, v in zip(included, effects) if v > 0],
                        "持平任务": [t for t, v in zip(included, effects) if v == 0],
                        "负向任务": [t for t, v in zip(included, effects) if v < 0]}
    return result


def _section(by_task, initial):
    tasks, pools = {}, {key: {} for key in LABEL}
    for task in TASKS:
        batches = {seed: items for seed, items in by_task[task].items() if (seed in FIRST) == initial}
        if not batches:
            continue
        seeds = sorted(batches)
        has_l = all("L" in item["arms"] for rows in batches.values() for item in rows)
        data = {"种子": seeds, "逐种子": [], "长令齐全": has_l}
        tasks[str(task)] = data
        for key in LABEL:
            selected = {s: [r for r in batches[s] if key == "全量" or r["arms"]["S"]["cut"] is not None]
                        for s in seeds}
            values = [r for s in seeds for r in selected[s]]
            result, dist = _cohort(values, task, has_l)
            data[key] = result
            if task in EXTENSION and values:
                pools[key][task] = (result, dist)
            for j, seed in enumerate(seeds):
                if j == len(data["逐种子"]):
                    data["逐种子"].append({"种子": seed})
                data["逐种子"][j][key] = _cohort(selected[seed], has_l=has_l)[0]
    return {"任务": tasks,
            "扩展宏平均": {key: _macro(groups, EXTENSION) for key, groups in pools.items()},
            "原生谓词宏平均": {key: _macro(groups, (5, 45, 63)) for key, groups in pools.items()}}


def _fmt(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.2f}"
    if isinstance(x, list):
        return "、".join(map(str, x)) or "—"
    return str(x)


def _interval(values):
    return " 至 ".join(_fmt(v) for v in values) if values else "—"


def _table(lines, titles, rows):
    lines.extend(["", "| " + " | ".join(titles) + " |", "|" + "---|" * len(titles)])
    lines.extend("| " + " | ".join(map(_fmt, row)) + " |" for row in rows)
    lines.append("")


def _markdown(report):
    lines = ["# 首阶段完成后主动切换子命令", "",
             "A 全程使用主令。S 在本局首阶段连续 5 个控制步完成时切换下一条子令，最多执行 50 步。"
             "M 沿用同批其他布局的介入时刻，每个种子重新配对。L 在 S 的切点介入并保持子令至终局。"
             "仅在同任务同组种子全部有 L 记录时做长令比较，宏平均还要求所有纳入任务都具备 L。", "",
             "全量保留未触发和提前结束的局。触发子集固定为 S 实际介入的局，对三组使用同一分母。"
             "子集结果仅描述已触发现场。S-M 同时反映选局和选时的差别。", "",
             "比较名称中前者成功而后者失败计为救回，反向计为损失。净百分点等于净救回除以配对数乘 100。"
             "区间按任务内布局成组重采样 1,500 次，保留组内全部动作种子，取 2.5% 和 97.5% 分位数。"
             "不足两个布局时不列区间。涉及 M 的区间未单独校正借用其他布局时刻产生的相关性。", "",
             "任务 1 只作参考。任务 2 用双指接触且碗升高 2 厘米代理抓起，再执行入屉。"
             "另列使用原生阶段谓词的任务 5、45 和 63。宏平均对有完整批次且分母非空的任务等权，"
             "区间只反映已纳入任务内的布局重采样。"
             "请同时看各任务的方向、样本量和缺失情况。单个任务的增益不能证明跨任务稳定有效。", "",
             "## 指定前八个种子的进度"]
    _table(lines, ["任务", "用途", "完成批次", "缺失种子"],
           [[t, "参考" if t == "1" else "扩展", 8 - len(missing), missing]
            for t, missing in report["缺失种子"].items()])
    for section in ("前八个种子", "追加种子"):
        group = report[section]
        tasks = group["任务"]
        lines += ["", "## " + section]
        if not tasks:
            lines += ["", "暂无可纳入的完整批次。"]
            continue
        show_long = any(data["长令齐全"] for data in tasks.values())
        pairs = WITH_LONG if show_long else PAIRS
        names = "ASML" if show_long else "ASM"
        for key, name in LABEL.items():
            lines += ["", "### " + name]
            if key == "全量":
                _table(lines, ["任务", "配对数", "S 触发", "S 触发率%", "S 切点中位步",
                               "M 触发", "M 触发率%", "S 和 M 时刻不同"],
                       [[t, v["配对数"], v["触发"]["S"], v["触发率%"]["S"], v["S切点中位数"],
                         v["触发"]["M"], v["触发率%"]["M"], v["时刻不同"]]
                        for t, data in tasks.items() for v in [data[key]]])
            _table(lines, ["任务", "布局", "配对数", *[a + " 成功" for a in names], *[a + " 成功率%" for a in names]],
                   [[t, v["布局数"], v["配对数"], *[v[field].get(a) for field in ("成功", "成功率%") for a in names]]
                    for t, data in tasks.items() for v in [data[key]]])
            _table(lines, ["任务", "比较", "救回", "损失", "净救回", "净百分点", "95% 区间（百分点）"],
                   [[t, p, d["救回"], d["损失"], d["净救回"], d["净百分点"], _interval(d["95%区间"])]
                    for t, data in tasks.items() if data[key]["配对数"] for p in pairs if p in data[key] for d in [data[key][p]]])
            for title in ("扩展宏平均", "原生谓词宏平均"):
                macro = group[title][key]
                if not macro["任务"]:
                    lines += [title + "尚无可纳入的样本。"]
                    continue
                lines += [title + "纳入任务 " + _fmt(macro["任务"]) + "。"]
                _table(lines, ["比较", "宏平均净百分点", "95% 区间（百分点）", "正向任务", "持平任务", "负向任务"],
                       [[p, d["净百分点"], _interval(d["95%区间"]), d["正向任务"], d["持平任务"], d["负向任务"]]
                        for p in pairs if p in macro for d in [macro[p]]])
            lines += ["", "#### " + name + "的逐种子增益", "", "各比较列依次为净救回局数与净百分点。"]
            _table(lines, ["任务", "动作种子", "配对数", *pairs],
                   [[t, s["种子"], v["配对数"],
                     *[f"{v[p]['净救回']} / {_fmt(v[p]['净百分点'])}" if v["配对数"] and p in v else None for p in pairs]]
                    for t, data in tasks.items() for s in data["逐种子"] for v in [s[key]]])
    excluded = [d for d in report["批次"] if d["状态"] != "已纳入"]
    if excluded:
        lines += ["## 尚未纳入的批次"]
        _table(lines, ["目录", "原因"], [[d["目录"], d["状态"]] for d in excluded])
    return "\n".join(lines)


def write_report(out: Path):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    status, tasks = _scan(out)
    report = {"批次": status,
              "缺失种子": {str(t): [seed for seed in FIRST if seed not in tasks[t]] for t in TASKS},
              "前八个种子": _section(tasks, True), "追加种子": _section(tasks, False)}
    for ext, text in (("json", json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)),
                      ("md", _markdown(report))):
        final = out / ("主动介入汇总." + ext)
        tmp = final.with_suffix(f".{ext}.{os.getpid()}.part")
        tmp.write_text(text + "\n", encoding="utf-8")
        tmp.replace(final)
    return report


if __name__ == "__main__":
    import sys
    write_report(Path(sys.argv[1]))
