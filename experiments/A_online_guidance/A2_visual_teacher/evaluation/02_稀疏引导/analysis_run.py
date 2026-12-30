"""从稀疏实验落盘记录重建中文报告。无联网、教师、图像或仿真依赖。"""

import json
import math
import os
import re
import statistics
from collections import defaultdict
from pathlib import Path
from random import Random

CONFIRM = {"pilot": (42,), "full": (142, 242), "early": (342, 442, 542)}
PAIRS = ((32, 46), (23, 31), (45, 25), (33, 40), (30, 20),
         (35, 44), (43, 39), (29, 38), (36, 28), (26, 49),
         (24, 42), (27, 47), (37, 34), (48, 22), (41, 21))
NAME = {"pilot": "先导", "full": "整任务", "early": "等步数"}
COMPARE = ("CA", "CB", "BA")
ENTRY = [85, 100, 115, 140, 165]
REPS = 10000


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _load(path):
    return json.loads(path.read_bytes())


def _write(path, content):
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.part")
    tmp.write_text(content + "\n", encoding="utf-8")
    tmp.replace(path)


def _bootstrap(deltas):
    """各簇大小相等。对簇总差值有放回抽样，分母保持全部布局和种子。"""
    rng = Random(42)
    size = len(deltas)
    estimates = [sum(rng.choices(deltas, k=size)) * 100 / size for _ in range(REPS)]
    q = statistics.quantiles(estimates, n=40, method="inclusive")
    return [round(q[0], 4), round(q[-1], 4)]


def _ledger(out):
    path = out / "Sol请求.jsonl"
    if not path.exists():
        return {"状态": "根目录未见全程接口账本"}
    pending, seen = set(), set()
    tries = errors = hits = 0
    try:
        with path.open("rb") as stream:
            for line in stream:
                _need(line.endswith(b"\n"), "末行未写完")
                row = json.loads(line)
                key = row["call"]
                if row["status"] == "pending":
                    _need(key not in seen, "重复调用号")
                    seen.add(key)
                    pending.add(key)
                    tries += 1
                elif row["status"] == "cached":
                    hits += 1
                else:
                    _need(key in pending and row["status"] in ("completed", "failed"), "回执无法匹配")
                    pending.remove(key)
                    errors += row["status"] == "failed"
        state = "有待核对请求" if pending else "已读取"
    except (ValueError, KeyError, TypeError, OSError):
        state = "账本不完整，仅列可读前缀"
    return {"状态": state, "请求尝试": tries, "失败尝试": errors, "待核对": len(pending), "命中缓存": hits}


def _verify(folder, stage, seed, data, nfiles):
    """独立复核分母、预排身份、互换点、成功谓词、观察窗和预算。"""
    pilot, early = stage == "pilot", stage == "early"
    proto = _load(folder / "protocol.json")
    _need(proto == dict(version="sparse-20261221-v1", stage=stage, seed=seed,
                        entry=ENTRY, length=50, horizon=250, budget=2200 if early else None)
          and all(data[k] == v for k, v in proto.items()), "协议或种子不符")
    ids = [36, 48] if pilot else list(range(20, 50))
    donor = {i: j for x, y in (((36, 48),) if pilot else PAIRS) for i, j in ((x, y), (y, x))}
    items = data["items"]
    if early:
        _need(isinstance(data["prefix_mismatches"], list), "缺少共同前缀核验")
    if not early:
        _need([r["init"] for r in items] == ids, "布局不全或重复")
        plans = {r["init"]: r["C"]["planned"] for r in items}
        _need(_load(folder / "plans.json") == [
            dict(init=i, donor=donor[i], C=plans[i], B=plans[donor[i]]) for i in ids], "互换计划不符")
    arms = "AC" if early else "ABC"
    steps = dict.fromkeys(arms, 0)
    n = calls = failures = 0
    rng = Random(seed)
    for k, r in enumerate(items):
        if early and k % 14 == 0:
            order = list(range(14))
            rng.shuffle(order)
        i = r["init"]
        policy_seed = seed + 1000 * (k // 14 if early else 0)
        if early:
            _need((i, r["index"], r["policy_seed"]) == (order[k % 14], k, policy_seed)
                  and min(steps.values()) < 2200, "训练初态、局序或种子不符")
        else:
            _need(r["donor"] == donor[i] and r["B"]["planned"] == plans[donor[i]], "互换对象错位")
            _need(all(type(r["checks"][p]["ok"]) is bool for p in COMPARE)
                  and type(r["source_failed"]) is bool, "缺少前缀或接口失败标记")
            if r["C"]["cut"] is not None and r["checks"]["CA"]["ok"]:
                _need(type(r["closed_at_cut"]) is bool and
                      all(v is None or (type(v) is int and 3 <= v <= r[a]["step"] - r["C"]["cut"])
                          for a in "AC" for v in [r["lift_after_cut"][a]]), "切点抬升记录不完整")
        for a in arms:
            cap = min(250, 2200 - steps[a]) if early else 250
            if not cap:
                _need(a not in r, "预算后仍有轨迹")
                continue
            name = f"{k:04d}-{a}.json"
            run = _load(folder / "episodes" / name)
            row = r[a]
            _need(all(run[f] == row[f] for f in ("init", "seed", "arm", "cap", "planned", "cut",
                                                   "put_steps", "success", "step", "end", "seconds"))
                  and (run["arm"], run["init"], run["seed"], run["cap"]) == (a, i, policy_seed, cap),
                  f"{name} 身份或汇总不符")
            t = row["step"]
            _need(0 < t <= cap and (row["success"] or t == cap)
                  and math.isfinite(row["seconds"]) and row["seconds"] >= 0
                  and row["end"] == ("成功" if row["success"] else "超时" if t == 250 else "预算截尾")
                  and [s["step"] for s in run["rows"]] == list(range(1, t + 1))
                  and [s["step"] for s in run["blocks"]] == list(range(0, t, 5))
                  and all((s["closed"] and s["placed"]) == (row["success"] and s["step"] == t)
                          for s in run["rows"]), f"{name} 终局或长度不符")
            planned = row["planned"]
            cut = planned if planned is not None and planned < t else None
            _need((planned is None or (a != "A" and planned in ENTRY)) and row["cut"] == cut
                  and row["put_steps"] == (min(50, t - cut) if cut is not None else 0),
                  f"{name} 短令长度或时机异常")
            points = [v for v in ENTRY if v < t and (cut is None or v <= cut)] if a == "C" else []
            ds = run["decisions"]
            _need([d["step"] for d in ds] == points and row["queries"] == len(ds)
                  and [d["step"] for d in ds if d["status"] == "failed"] == row["failures"]
                  and (a != "C" or planned == next((d["step"] for d in ds if d["choice"] == "PUT"), None)),
                  f"{name} 询问点或选择不符")
            calls += len(ds)
            failures += len(row["failures"])
            steps[a] += t
            n += 1
            if early:
                _need(steps[a] == row["cumulative"], "成功累计步错位")
    _need((not early or set(steps.values()) == {2200}) and n == data["completed"] == nfiles
          and (sum(steps.values()), calls, failures) == (data["steps"], data["queries"], data["failures"]),
          "局数、交互步数或调用数不符")


def _scan(out):
    folders = {(stage, seed) for stage, seeds in CONFIRM.items() for seed in seeds}
    for p in out.iterdir():
        m = re.fullmatch(r"(pilot|full|early)-(\d+)", p.name)
        if m and p.is_dir():
            folders.add((m[1], int(m[2])))
    rows, ready = [], defaultdict(list)
    for stage, seed in sorted(folders, key=lambda key: (list(NAME).index(key[0]), key[1])):
        folder = out / f"{stage}-{seed}"
        kind = "先导" if stage == "pilot" else "确认" if seed in CONFIRM[stage] else "扩展"
        files = list((folder / "episodes").glob("*.json"))
        row = {"批次": folder.name, "类型": kind, "状态": "未见批次", "已落盘局": len(files),
               "控制步": None, "判断点": None, "无有效回执": None}
        rows.append(row)
        if not folder.exists():
            continue
        try:
            complete = (folder / "summary.json").exists()
            source = folder / ("summary.json" if complete else "progress.json")
            if source.exists():
                data = _load(source)
                row.update(控制步=data["steps"], 判断点=data["queries"], 无有效回执=data["failures"])
            if not complete:
                row["状态"] = "未完成，不纳入统计"
                if source.exists() and data["completed"] != len(files):
                    row["状态"] += "，进度与落盘局数不同"
                continue
            _verify(folder, stage, seed, data, len(files))
            row["状态"] = "完整"
            ready[(kind, stage)].append(data)
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            reason = "缺少文件" if isinstance(exc, FileNotFoundError) else (
                str(exc) if type(exc) is ValueError else "账本或轨迹字段不完整")
            row["状态"] = f"未通过核对，不纳入统计（{reason}）"
    return rows, ready


def _full(batches, pilot=False):
    rows = [(b["seed"], r) for b in batches for r in b["items"]]
    sizes = len(rows)
    results = {}
    for p in COMPARE:
        a, b = p
        clusters = defaultdict(list)
        wins, losses = [], []
        for seed, r in rows:
            i = r["init"]
            d = int(r[a]["success"]) - int(r[b]["success"])
            cluster = min(i, r["donor"]) if "B" in p else i
            clusters[cluster].append(d)
            if d:
                (wins if d > 0 else losses).append([seed, i])
        net = len(wins) - len(losses)
        results[p] = {
            "配对数": sizes, "救回": wins, "损失": losses, "净救回": net,
            "双成": sum(r[a]["success"] and r[b]["success"] for _, r in rows),
            "双败": sum(not r[a]["success"] and not r[b]["success"] for _, r in rows),
            "净百分点": 100 * net / sizes, "聚类数": len(clusters),
            "区间": None if pilot else _bootstrap([sum(v) / len(v) for v in clusters.values()]),
            "前缀核验不符": [[seed, r["init"]] for seed, r in rows if not r["checks"][p]["ok"]],
        }
    local = []
    for seed, r in rows:
        if r["C"]["cut"] is not None and r["checks"]["CA"]["ok"]:
            d = r["lift_after_cut"]
            local.append({"种子": seed, "布局": r["init"], "切点": r["C"]["cut"],
                          "抽屉已关": r["closed_at_cut"], "A确认用步": d["A"], "C确认用步": d["C"],
                          "A成功": r["A"]["success"], "C成功": r["C"]["success"]})
    return {
        "种子": [b["seed"] for b in batches], "每组局数": sizes, "比较": results,
        "分组": {a: {"成功": sum(r[a]["success"] for _, r in rows),
                     "计划介入": sum(r[a]["planned"] is not None for _, r in rows),
                     "实际介入": sum(r[a]["cut"] is not None for _, r in rows),
                     "短令步": sum(r[a]["put_steps"] for _, r in rows)} for a in "ABC"},
        "计划不同": sum(r["B"]["planned"] != r["C"]["planned"] for _, r in rows),
        "受接口失败影响": [[seed, r["init"]] for seed, r in rows if r["source_failed"] or r["C"]["failures"]],
        "切点记录": local,
        "持续抬升": {str(t): {a: sum(d[a + "确认用步"] is not None and d[a + "确认用步"] <= t
                                      for d in local) for a in "AC"} for t in (50, 75)},
    }


def _early(batch):
    arms = {}
    for a in "AC":
        data = [r[a] for r in batch["items"] if a in r]
        hits = [r["cumulative"] for r in data if r["success"]]
        seconds = sum(r["seconds"] for r in data)
        arms[a] = {"成功": len(hits), "成功累计步": hits, "半程": sum(t <= 1100 for t in hits),
                   "首条": hits[0] if hits else None, "第二条": hits[1] if len(hits) > 1 else None,
                   "每千步": len(hits) * 1000 / 2200, "耗时秒": seconds,
                   "每小时": len(hits) * 3600 / seconds if seconds else None,
                   "判断点": sum(r["queries"] for r in data), "截尾步": sum(
                       r["step"] for r in data if r["end"] == "预算截尾")}
    return {"种子": batch["seed"], "分组": arms, "净增": arms["C"]["成功"] - arms["A"]["成功"],
            "前缀核验不符": batch["prefix_mismatches"]}


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _table(lines, titles, rows):
    lines.extend(["", "| " + " | ".join(titles) + " |", "|" + "---|" * len(titles)])
    for row in rows:
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    lines.append("")


def _markdown(report):
    lines = ["# 固定放碗子命令的介入时机与在线引导收益", "",
             "A 全程执行主令。B 互换同种子另一布局的首次介入时刻或保持决定。C 根据本局画面判断。"
             "首次 PUT 后最多执行 50 步。每局上限 250 步，抽屉关闭且碗在柜顶才计成功。", "",
             "## 落盘与核对进度", "", "表中判断点按逻辑请求统计。未完成或未通过核对的批次不进入结果表。"]
    titles = ["批次", "类型", "状态", "已落盘局", "控制步", "判断点", "无有效回执"]
    _table(lines, titles, [[r[k] for k in titles] for r in report["进度"]])
    lines += ["根目录接口账本（如存在，包含共用该账本的其他阶段、重试和未决请求）", "",
              "，".join(k + " " + str(v) for k, v in report["接口"].items()) + "。", "",
              "以下统计只使用本节列出的已完成种子。多种子合并保持同一簇内全部种子。"
              "C 相对 A 以布局为簇，涉及 B 时以固定互换对为簇。用固定种子 42 有放回抽取同样数量的簇"
              "共 10,000 次，取配对净差的 2.5% 与 97.5% 分位数。先导单列，无区间。",
              "", "抬升要求碗相对切点升高至少 2 厘米并持续 3 步，按第三步确认。"
              "只计 C 实际介入且与 A 的共同前缀通过核对的现场，尚未按盲评停滞分类。"
              "整任务统计保留前缀不符、未介入和接口失败的局。"]
    for kind in ("确认", "扩展", "先导"):
        section = report[kind]
        lines += ["", "## " + (kind + "批次" if kind != "先导" else "工程先导，不入正式统计")]
        if not section["整任务"] and not section["等步数"]:
            lines += ["", "暂无完成且核对通过的批次。"]
        for g in section["整任务"]:
            n = g["每组局数"]
            lines += ["", "### 整任务 · 种子 " + "、".join(map(str, g["种子"]))]
            _table(lines, ["组", "成功/总局", "成功率%", "计划介入", "实际介入", "短令步"],
                   [[a, f"{d['成功']}/{n}", d["成功"] * 100 / n, d["计划介入"], d["实际介入"], d["短令步"]]
                    for a, d in g["分组"].items()])
            _table(lines, ["比较", "双成", "双败", "救回", "损失", "净救回", "净百分点", "95% 区间（百分点）", "前缀不符"],
                   [[p[0] + " 相对 " + p[1], d["双成"], d["双败"], len(d["救回"]), len(d["损失"]),
                     d["净救回"], d["净百分点"], " 至 ".join(_fmt(x) for x in d["区间"]) if d["区间"] else None,
                     len(d["前缀核验不符"])] for p, d in g["比较"].items()])
            lines += [f"B 与 C 的介入计划不同 {g['计划不同']}/{n} 局。自身或互换来源出现无有效回执的有 "
                      f"{len(g['受接口失败影响'])}/{n} 局。"]
            m = len(g["切点记录"])
            if m:
                _table(lines, ["切点后窗口", "A 持续抬升", "C 持续抬升", "净增"],
                       [[t + " 步", f"{d['A']}/{m}", f"{d['C']}/{m}", d["C"] - d["A"]]
                        for t, d in g["持续抬升"].items()])
            else:
                lines += ["", "暂无可用于同状态抬升比较的切点。"]
        if section["等步数"]:
            lines += ["", "### 等步数采集", "", "各组每个种子使用 2,200 个实际控制步。"
                      "首条、第二条的空值表示预算内未达到。耗时合计各已落盘局的执行时间，"
                      "含局内等待，不含局外预采集、提前请求、废弃重跑和局间开销。"
                      "如复用预先取得的回执，每小时成功数仅反映轨迹执行阶段的速度。"]
            _table(lines, ["种子", "组", "首条步", "第二条步", "1100 步成功", "2200 步成功", "每千步",
                           "截尾步", "判断点", "耗时秒", "每小时成功"],
                   [[b["种子"], a, d["首条"], d["第二条"], d["半程"], d["成功"], d["每千步"],
                     d["截尾步"], d["判断点"], d["耗时秒"], d["每小时"]]
                    for b in section["等步数"] for a, d in b["分组"].items()])
            for b in section["等步数"]:
                lines.append(f"- 种子 {b['种子']}，C 相对 A 净增 {b['净增']} 条，"
                             f"按局序匹配后有 {len(b['前缀核验不符'])} 对共同前缀未通过核对。")
    return "\n".join(lines)


def write_report(out: Path):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    status, ready = _scan(out)
    report = {"进度": status, "接口": _ledger(out)}
    for kind in ("确认", "扩展", "先导"):
        pilot = kind == "先导"
        batches = ready[kind, "pilot" if pilot else "full"]
        full = [_full([b], pilot) for b in batches]
        if len(batches) > 1 and not pilot:
            full.append(_full(batches))
        report[kind] = {"整任务": full, "等步数": [_early(b) for b in ready[kind, "early"]]}
    text = _markdown(report)
    _write(out / "稀疏实验报告.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    _write(out / "稀疏实验报告.md", text)
    return report


if __name__ == "__main__":
    import sys
    write_report(Path(sys.argv[1]))
