"""任务 5 的只读回执汇总。由 qwatch 周期调用，所有输出限定在 reports/。"""

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import html
import io
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

ROOT = Path(__file__).resolve().parent
TZ = dt.timezone(dt.timedelta(hours=8))
ARM = {
    "B": "原样",
    "L": "屏蔽低优势",
    "R": "等曝光随机",
    "H": "屏蔽高优势",
    "R2": "独立随机",
    "S": "软权重",
    "P": "层内打乱软权重",
    "E10": "仅专家有效监督",
}
TASK = {
    "qscore.py": "冻结 Q 评分",
    "qmask.py": "同层监督配平",
    "qscore_branch.py": "同状态分支",
    "fixed_bc.py": "原生路径计时",
    "qcheck_eval.py": "模型重测",
    "qcheck_bc.py": "训练等价性",
}
CHECK = {
    "repeat": "进程内重测",
    "reload": "跨进程重载",
    "native": "原始路径",
    "ones": "全一权重",
    "resume": "8+8 续训",
}
SEED = 20261217


def stamp(utc):
    return dt.datetime.fromtimestamp(utc, TZ).strftime("%Y-%m-%d %H:%M:%S")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True)


def short(x, n=160):
    s = x if isinstance(x, str) else dump(x)
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def show(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, list):
        return " / ".join(map(show, v))
    return str(v)


def table(rows, keys):
    if not rows:
        return "暂无已记录数据。"
    return "\n".join(
        ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        + [
            "| "
            + " | ".join(
                show(row.get(k)).replace("|", "／").replace("\n", " ") for k in keys
            )
            + " |"
            for row in rows
        ]
    )


def save(path, text, once=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    if once and path.exists():
        return
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(text.rstrip() + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows, default):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or default
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fields)
    writer.writeheader()
    for r in rows:
        writer.writerow(
            {k: dump(v) if isinstance(v, (list, dict)) else v for k, v in r.items()}
        )
    save(path, "\ufeff" + stream.getvalue())


def read(p):
    if not p.is_file():
        return {}
    return json.loads(p.read_bytes())


def records(path):
    if not path.is_file():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip() and line.endswith("\n"):
                rows.append(json.loads(line))
    return rows


def samples_by_task(lines):
    byname = defaultdict(list)
    for x in lines:
        if x.get("owned") and x.get("current", {}).get("name") and x.get("stats"):
            byname[x["current"]["name"]].append(x)
    return byname


def overview(start, res, ok, pre, done, updates, samples, latest):
    spec = start["spec"]
    name = start["name"]
    arm = spec.get("arm")
    status = (
        "已完成"
        if ok
        else (
            "失败"
            if res.get("ok") is False
            else (
                "进行中"
                if latest.get("owned") and latest.get("current", {}).get("name") == name
                else "待核回执"
            )
        )
    )
    scope = done.get("耗时秒", {})
    mask = pre.get("屏蔽", {})
    stats = [row for x in samples for row in x["stats"]]
    return {
        "运行": name,
        "任务": TASK.get(start["script"], ARM.get(arm, arm or start["script"])),
        "组": arm,
        "种子": spec.get("seed"),
        "状态": status,
        "返回码": res.get("rc"),
        "启动": stamp(start["started"]),
        "终点": spec.get("end"),
        "更新": len(updates) if updates or spec.get("end") else None,
        "总秒": res.get("seconds"),
        "训练秒": scope.get(
            "训练", sum(u["训练秒"] for u in updates) if updates else None
        ),
        "评估秒": scope.get("评估"),
        "保存秒": scope.get("保存"),
        "诊断秒": scope.get("诊断"),
        "稳定步中位秒": median(v["训练秒"] for v in updates[1:])
        if len(updates) > 1
        else None,
        "末步损失": updates[-1].get("损失") if updates else None,
        "屏蔽剂量": mask.get("实际剂量"),
        "回退次数": mask.get("在线全遮回退次数"),
        "归一化范围": mask.get("归一化范围"),
        "分钟采样数": len(samples),
        "三卡平均利用率%": round(fmean(row[1] for row in stats), 1) if stats else None,
        "单卡显存峰值MiB": max((row[2] for row in stats), default=None),
        "脚本": start["script"],
        "脚本散列": start["sha"],
        "清单散列": start["plan"],
    }


def evaluation(doc, diag, run):
    rows = doc["逐局"]
    if (
        [r["初态"] for r in rows] != list(range(20, 50))
        or doc["评估种子"] != 42
        or doc["组"] != run["运行"]
        or doc["训练种子"] != run["种子"]
        or any(
            not 0 < r["步"] <= 200
            or (not r["整任务成功"] and r["步"] != 200)
            or (r["入屉"] is not None and not 0 <= r["入屉"] <= r["步"])
            or (r["整任务成功"] and r["入屉"] is None)
            for r in rows
        )
    ):
        raise ValueError("闭环逐局字段不符")
    success = sum(r["整任务成功"] for r in rows)
    entered = [r["入屉"] for r in rows if r["入屉"] is not None]
    if (
        success,
        len(entered),
        30 - len(entered),
        len(entered) - success,
        30 - success,
    ) != tuple(
        doc[k] for k in ("整任务成功", "曾入屉", "未入屉", "入屉后未完成", "超时")
    ):
        raise ValueError("阶段计数不符")
    grad = (diag.get("grad") or {}).get("all", {}).get("demo_online", {})
    result = {k: run[k] for k in ("运行", "组", "种子", "状态")}
    result.update(
        {k: doc[k] for k in ("更新", "评估秒", "未入屉", "入屉后未完成", "超时")}
    )
    result.update(
        {
            "成功数": success,
            "局数": 30,
            "成功率": success / 30,
            "入屉步中位数": median(entered) if entered else None,
            "入屉后成功步中位数": median(
                r["步"] - r["入屉"] for r in rows if r["整任务成功"]
            )
            if success
            else None,
            "专家在线批梯度余弦均值": grad.get("mean"),
            "冲突率": grad.get("negative_fraction"),
            "LoRA散列": diag.get("LoRA散列"),
        }
    )
    for k, label in zip(
        ("train_demo", "train_online", "val_demo", "val_online", "val_seen_online"),
        ("专家训练", "在线训练", "专家验证", "在线验证", "已见在线验证"),
    ):
        result[label + "损失"] = diag.get("loss", {}).get(k)
    return result


def compatible(x, y):
    for k in (
        "行号摘要",
        "训练在线动作散列",
        "清单散列",
        "初始演员散列",
        "归一化散列",
        "初始LoRA散列",
        "代码散列",
        "训练批量",
        "训练种子",
        "评估种子",
    ):
        if x.get(k) is None or x[k] != y.get(k):
            return False
    a, b = x["屏蔽"], y["屏蔽"]
    if (
        a["屏蔽组"] != "B"
        and b["屏蔽组"] != "B"
        and "E10" not in (a["屏蔽组"], b["屏蔽组"])
    ):
        if not a.get("屏蔽清单散列") or a["屏蔽清单散列"] != b.get("屏蔽清单散列"):
            return False
        if (
            not {a["屏蔽组"], b["屏蔽组"]}.intersection({"S", "P"})
            and a["训练总屏蔽曝光数"] != b["训练总屏蔽曝光数"]
        ):
            return False
    return not (a["在线全遮回退次数"] or b["在线全遮回退次数"])


def contrast(groups, issue):
    rows = []
    for (seed, step), block in sorted(groups.items()):
        for arm, values in sorted(block.items()):
            ctrls = {
                "B": (),
                "R": ("B",),
                "R2": ("B", "R"),
                "E10": ("B",),
                "P": ("B",),
                "S": ("B", "P"),
                "H": ("B", "R", "L"),
            }.get(arm, ("B", "R", "R2"))
            for ctrl in ctrls:
                if ctrl not in block:
                    continue
                tag = f"{arm}−{ctrl}"
                if len(values) != 1 or len(block[ctrl]) != 1:
                    issue(
                        tag, "重复结果", f"种子 {seed} 更新 {step}，不自动挑选重复运行"
                    )
                    continue
                (an, a, ap), (bn, b, bp) = values[0], block[ctrl][0]
                if not compatible(ap, bp):
                    issue(
                        tag,
                        "配对搁置",
                        f"{an} 和 {bn} 的采样、代码、起点或曝光有待核验",
                    )
                    continue
                delta = [
                    int(x["整任务成功"]) - int(y["整任务成功"])
                    for x, y in zip(a, b, strict=True)
                ]
                t = [
                    x["入屉"] - y["入屉"]
                    for x, y in zip(a, b, strict=True)
                    if x["入屉"] is not None and y["入屉"] is not None
                ]
                rows.append(
                    {
                        "对照": tag,
                        "种子": seed,
                        "更新": step,
                        "净胜": sum(delta),
                        "独胜": delta.count(1),
                        "独负": delta.count(-1),
                        "共同入屉": len(t),
                        "首次入屉步差中位数": median(t) if t else None,
                        "运行": an,
                        "参照": bn,
                        "按初态20至49的差": delta,
                    }
                )
                if sum(delta) <= 0:
                    issue(
                        tag,
                        "未超过对照",
                        f"种子 {seed} 更新 {step} 净胜 {sum(delta)}，{an} 对 {bn}",
                    )
    return rows


def aggregate(pairs):
    """锁定两个复核种子。按同一初态先跨种子平均，再对初态有放回抽样。"""
    by = defaultdict(dict)
    for row in pairs:
        if row["种子"] in (142, 242):
            by[row["对照"], row["更新"]][row["种子"]] = row["按初态20至49的差"]
    result = []
    for (tag, n), seeds in sorted(by.items()):
        if set(seeds) != {142, 242}:
            continue
        v = [(x + y) / 2 for x, y in zip(seeds[142], seeds[242], strict=True)]
        rng = random.Random(SEED)
        boot = sorted(sum(rng.choices(v, k=30)) for _ in range(5000))
        result.append(
            {
                "对照": tag,
                "更新": n,
                "142净胜": sum(seeds[142]),
                "242净胜": sum(seeds[242]),
                "均值每30局": sum(v),
                "按初态95%区间": [boot[125], boot[4874]],
            }
        )
    return result


def scoring(root, verified, issue):
    lines = []
    if "qscore.json" in verified:
        a = read(root / "qscore_audit.json")
        if a["blocks_sha"] != sha(root / "qscore.json"):
            raise ValueError("冻结评分快照不符")
        lines.append(
            f"训练池 {a['episodes']} 局、{a['n']} 块。{a['strata']} 层中有 {a['strata_ranging']} 层可区分，近似并列占 {a['near_tie_fraction']:.2%}。Q 与相对优势的五点分位数分别为 {show(a['q']['quantiles'])} 和 {show(a['adv']['quantiles'])}。"
        )
        lines.append(
            "相对优势与早期快照、已见快照、时间位置和剩余步数的层内平均等级相关依次为 "
            + "、".join(
                show(a[k]["within_mean_rho"])
                for k in ("adv_early", "adv_seen", "start", "remaining")
            )
            + "。主 Q 共享任务、初态与初始 SFT。"
        )
    if "qmasks.json" in verified:
        m = read(root / "qmasks.json")["summary"]
        lines.append(
            f"可评分曝光占 {m['可评分曝光率']:.2%}，配平 {m['配平层数']}/{m['总层数']} 层，实际屏蔽 {m['每轮屏蔽曝光数']} 格，占可评分曝光 {m['实际剂量']:.2%}。"
        )
        lines.append(
            table(
                [{"阶段": k, **v} for k, v in m["阶段"].items()],
                ["阶段", "配平层数", "可评分曝光", "屏蔽曝光"],
            )
        )
        lines.append("以下为种子 42 的掩码，独立随机清单与定向清单的重合另见复现记录。")
        lines.append(
            table(
                [{"组": k, **v} for k, v in m["分组"].items()],
                [
                    "组",
                    "块数",
                    "曝光",
                    "曝光加权分位",
                    "曝光加权优势",
                    "加权起始步",
                    "平均连续步",
                ],
            )
        )
    if "qscore_branch.json" in verified:
        d = read(root / "qscore_branch.json")
        if not (
            d["exact_fingerprints"] == 642
            and d["main"]["pairs"] == 552
            and d["extra"]["pairs"] == 90
            and d["train_sha"] == sha(root / "qscore.json")
            and d["pair_sha"] == sha(root / "qscore_pairs.json")
        ):
            raise ValueError("分支回放不符")
        for key, title in (("main", "主检验"), ("extra", "追加诊断")):
            r = d[key]
            h = r["direction_discordant"]
            c = r["completion_delta_if_both"]
            lines.append(
                f"{title}共 {r['blocks']} 块、{r['pairs']} 对。成败不一致 {r['discordant']} 对，Q 近并列 {r['discordant_tie_q']} 对，方向命中 {r['correct_discordant']}/{h['pairs']}。排除并列后的块等权命中率为 {show(h['estimate'])}，按初态聚类的 95% 区间为 {show(h['ci95'])}。双方均成功 {r['both_success']} 对，替代减原动作完成步差 {show(c['estimate'])}。"
            )
            discounted = r["direction_discounted"]
            lines.append(
                f"替代独胜 {r['alternative_only']}，原块独胜 {r['recorded_only']}。折扣回报方向按块等权命中率 {show(discounted['estimate'])}，按初态聚类的 95% 区间为 {show(discounted['ci95'])}。"
            )
            if key == "main" and (not h["ci95"] or h["ci95"][0] <= 0.5):
                issue(
                    "主分支",
                    "排序证据不足",
                    "方向命中率的区间下限未超过 0.5 或区间不可估",
                )
    else:
        lines.append("同状态执行排序尚无完整分支回执。")
    return lines


def chart(samples, evals, t0, now):
    y0 = 236
    h = y0 + len(evals) * 24 + 42
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{h}" viewBox="0 0 900 {h}" font-family="sans-serif" font-size="14" fill="#163b53"><rect width="100%" height="100%" fill="#f9fbfc"/>',
        '<text x="24" y="28" font-size="18">GPU 利用率与基础 VLA 闭环结果</text>',
        '<text x="24" y="54">三卡平均利用率，按服务器分钟采样，空白区间无记录</text>',
    ]
    for v in (0, 50, 100):
        y = 178 - v
        parts.append(
            f'<text x="24" y="{y + 5}">{v}%</text><path d="M72 {y} H870" stroke="#ccdbe1"/>'
        )
    for x in samples:
        if not x.get("stats"):
            continue
        px = 72 + 798 * (x["utc"] - t0) / max(now - t0, 1)
        py = 178 - fmean(r[1] for r in x["stats"])
        parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="1.7" fill="#0f786e"/>')
    parts.append(
        f'<text x="72" y="199">起点</text><text x="870" y="199" text-anchor="end">已用 {(now - t0) / 3600:.2f} 小时</text>'
    )
    parts.append(
        '<text x="24" y="229">各训练组成功数，限 200 步，以 30 个固定初态配对。仅展示完整回执。</text>'
    )
    for i, row in enumerate(evals):
        y = y0 + 24 * i
        label = html.escape(f"{row['运行']} · {row['更新']} 步")
        v = row["成功数"]
        parts.append(
            f'<text x="24" y="{y + 16}">{label}</text><rect x="405" y="{y + 2}" width="{v * 13}" height="16" fill="#356592"/><text x="864" y="{y + 16}" text-anchor="end">{v}/30</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def histories(root, out, budget, block, now):
    """仅读旧报告的时间、回执数、固定池表。缺失时不推测当时的决策。"""
    if not block:
        return
    paths = sorted((root / "monitor/q72-reports").glob("[0-9]*.json"))
    for idx in range(1, block + 1):
        brief = out / "摘要" / f"阶段-{idx:02}.txt"
        full = out / "阶段" / f"阶段-{idx:02}.md"
        if full.exists() or brief.exists():
            continue
        cutoff = budget["t0"] + 21600 * idx
        if idx == block and now - cutoff <= 1200:
            continue
        possible = [
            p
            for p in paths
            if p.stem.isdigit() and cutoff - 1500 <= int(p.stem) <= cutoff
        ]
        if not possible:
            continue
        src = possible[-1]
        try:
            doc = read(src)
            ts = doc["utc"]
            if ts != int(src.stem):
                continue
            fields = doc["table"]
            evidence = "、".join(
                f"{k} 成功 {v[1]}/30"
                for k, v in sorted(fields.items())
                if not k.startswith("64/") and "/64/" not in k
            )
            msg = f"节点为 {stamp(cutoff)}。依据 {stamp(ts)} 云端快照，于 {stamp(now)} 补录。共 {len(doc['verified'])} 项取得成功退出回执，{len(doc['failed_attempts'])} 项失败尝试。"
            msg += (
                ("固定池按种子、步数、组别依次为 " + evidence + "。")
                if evidence
                else "尚无完整固定池对照。"
            )
            save(full, msg + "\n\n" + doc["markdown"], once=True)
            save(brief, short(msg, 490), once=True)
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue


def online_eval(root, finished, issue):
    result = []
    for run in finished:
        folder = root / "runs" / run["运行"]
        if not (folder / "qonline-result.json").is_file():
            continue
        try:
            r = read(folder / "qonline-result.json")
            stage = []
            for t, label in (("base", "基础 VLA"), ("expo", "完整 EXPO")):
                d = read(folder / f"qonline-{t}.json")
                rows = d["逐局"]
                if (
                    d["基础策略"] != (t == "base")
                    or d["更新"] != r["target"]
                    or [x["初态"] for x in rows] != list(range(20, 50))
                    or sum(x["整任务成功"] for x in rows) != d["整任务成功"]
                    or any(
                        not 0 < x["步"] <= 200
                        or (x["整任务成功"] and x["入屉"] is None)
                        for x in rows
                    )
                ):
                    raise ValueError("在线回执差异")
                stage.append(
                    {
                        "运行": run["运行"],
                        "策略": label,
                        "组": r["arm"],
                        "更新": r["target"],
                        "成功数": d["整任务成功"],
                        "未入屉": sum(x["入屉"] is None for x in rows),
                        "入屉后未完成": sum(
                            x["入屉"] is not None and not x["整任务成功"] for x in rows
                        ),
                        "新增成功": r["new_success"],
                        "新增干预": r["new_masked"],
                        "新增监督": r["new_online"],
                        "用时": r["cost"],
                        "环境步": r["actual_steps"],
                    }
                )
            result.extend(stage)
        except (OSError, ValueError, KeyError, TypeError):
            issue(run["运行"], "在线评估不齐", "缺项或策略标识不符，暂缓结论。")
    return result


def report(root, now=None):
    now = int(time.time() if now is None else now)
    out = root / "reports"
    out.mkdir(exist_ok=True)
    latest = read(root / "monitor/latest.json")
    budget = read(root / "budget.json")
    duration = max(0, min(now, budget["end"]) - budget["t0"])
    left = max(0, budget["end"] - now)
    issues = []

    def issue(name, reason, detail):
        issues.append({"对象": name, "分类": reason, "说明": detail})

    def fetch(p):
        try:
            return read(p)
        except (OSError, ValueError):
            issue(
                str(p.relative_to(root)),
                "未读到完整回执",
                "本轮报告跳过，留待巡检复核。",
            )
            return {}

    def stream(p):
        try:
            return records(p)
        except (OSError, ValueError):
            issue(
                str(p.relative_to(root)), "日志未就绪", "本轮报告跳过，留待巡检复核。"
            )
            return []

    decision = fetch(root / "decisions/最新.json")
    valid = fetch(root / "decisions/验收.json")
    samples = stream(root / "monitor/samples.jsonl")
    byname = samples_by_task(samples)
    if now - latest.get("utc", 0) > 180:
        issue("巡检", "记录陈旧", "最近快照超过三分钟，无法确认当前任务。")
    for event in stream(root / "monitor/errors.jsonl"):
        issue(event.get("at"), "巡检异常", event.get("err"))
    for event in stream(root / "monitor/actions.jsonl"):
        issue(event.get("at"), "守护动作", event.get("action", event.get("signal")))
    for event in stream(root / "events.jsonl"):
        if event.get("event") == "调度异常":
            issue(event.get("at"), "调度异常", event.get("kind"))
    for k in decision.get("证据", {}).get("耗尽重试", []):
        issue(k, "耗尽重试", "转人工或云端复核")
    meta = {
        "时间": stamp(now),
        "预算": budget,
        "最新决策": decision,
        "固定池验收": valid,
        "运行": {},
        "文件散列": {},
        "区间": {
            "复核种子": [142, 242],
            "初态": list(range(20, 50)),
            "方法": "同初态先跨种子平均，再按初态有放回抽样 5000 次，取百分位区间。",
            "随机种子": SEED,
        },
    }
    for pat in (
        "*.py",
        "*.sh",
        "任务书.md",
        "plan.json",
        "base.json",
        "qscore*.json",
        "qmasks.json",
        "queue/*.json",
        "checks/*/*/result.json",
        "decisions/*.json",
    ):
        for p in sorted(root.glob(pat)):
            if p.is_file():
                meta["文件散列"][str(p.relative_to(root))] = sha(p)

    stress = []
    runs = []
    evals = []
    checks = []
    verified = set()
    groups = defaultdict(lambda: defaultdict(list))
    for path in sorted((root / "receipts").glob("*.start.json")):
        try:
            start = fetch(path)
            name = start["name"]
            spec = start["spec"]
            if (
                not re.fullmatch(r"[A-Za-z0-9_]+", name)
                or path.name != name + ".start.json"
                or not re.fullmatch(r"[A-Za-z0-9_]+", start["key"])
            ):
                raise ValueError("运行名不符")
            base = root / "runs" / name
            res = fetch(path.parent / (name + ".result.json"))
            okrec = fetch(path.parent / (start["key"] + ".ok.json"))
            ok = (
                res.get("ok") is True
                and res.get("rc") == 0
                and res == okrec
                and all(res.get(k) == v for k, v in start.items())
            )
            pre = fetch(base / "预检.json")
            done = fetch(base / "完成.json")
            updates = stream(base / "更新.jsonl")
            run = overview(start, res, ok, pre, done, updates, byname[name], latest)
            target = spec.get("expect", "").replace("{name}", name)
            if ok:
                verified.add(target)
            if run["状态"] in ("失败", "待核回执"):
                issue(name, run["状态"], f"返回码 {show(res.get('rc'))}，仅留痕。")
            runs.append(run)
            meta["运行"][name] = {
                "启动": start,
                "回执有效": ok,
                "预检": pre,
                "完成": done,
            }
            if (
                ok
                and start["script"] == "qtrain.py"
                and (
                    pre["屏蔽"]["屏蔽组"] != spec["arm"]
                    or pre["屏蔽"] != done["屏蔽"]
                    or pre["清单散列"] != start["plan"]
                    or pre["训练种子"] != spec["seed"]
                    or pre["代码散列"]["qtrain.py"] != start["sha"]
                    or done["Q与编辑器及温度更新"] != [0] * 4
                    or len(updates) != spec["end"]
                    or done["更新"] != spec["end"]
                )
            ):
                raise ValueError("训练回执不符")
            if start["script"] != "qtrain.py":
                continue
            if ok and (base / "受扰-260.json").is_file():
                p = base / "受扰-260.json"
                st = fetch(p)
                meta["文件散列"][str(p.relative_to(root))] = sha(p)
                if (
                    st.get("训练种子") == spec["seed"]
                    and st.get("更新") == 260
                    and st.get("臂") == spec["arm"]
                    and st.get("组") == name
                ):
                    stress.append({k: v for k, v in st.items() if k != "逐局"})
                    if not st.get("通过"):
                        issue(name, "受扰验收未过", "不与正常测试合并。")
                else:
                    issue(name, "受扰标识不符", "待查该组快照。")
            complete = []
            for step in (64, 130, 260, 520):
                if step > spec["end"]:
                    continue
                evfile = base / f"评估-{step:03d}.json"
                if not ok and not evfile.exists():
                    continue
                ev = fetch(evfile)
                diag = fetch(base / f"诊断-{step:03d}.json")
                if ev["更新"] != step or (
                    ok and diag["LoRA散列"] != done["LoRA散列"][str(step)]
                ):
                    raise ValueError("检查点不符")
                complete.append((evaluation(ev, diag, run), ev["逐局"]))
            for info, rows in complete:
                evals.append(info)
                if ok:
                    groups[(spec["seed"], info["更新"])][spec["arm"]].append(
                        (name, rows, pre)
                    )
        except (OSError, ValueError, TypeError, IndexError, KeyError) as ex:
            issue(path.name, "核验失败", f"{type(ex).__name__}，不纳入配对。")
    for p in sorted(root.glob("checks/*/*/result.json")):
        d = fetch(p)
        tag = p.parent.parent.name + " " + CHECK.get(p.parent.name, p.parent.name)
        status = (
            ("通过" if d.get("passed") is True else "未通过")
            if str(p.relative_to(root)) in verified
            else "待核回执"
        )
        x = d.get("复测", {})
        checks.append(
            {
                "检查": tag,
                "状态": status,
                "秒": d.get("秒"),
                "成功数": x.get("成功数"),
                "翻转": x.get("成功翻转数"),
                "与旧记录翻转": d.get("与旧训练进程对照", {}).get("成功翻转数"),
                "逐位一致": d.get("比较", {}).get("逐位一致"),
            }
        )
        if status != "通过":
            issue(tag, status, "不可将回执完成视为科学验收通过。")
    meta["检查"] = checks
    try:
        scores = scoring(root, verified, issue)
        if "qmasks.json" in verified:
            meta["配平"] = read(root / "qmasks.json")["summary"]
        if "qscore.json" in verified:
            meta["评分契约"] = read(root / "qscore_contract.json")
    except (ValueError, KeyError, OSError, TypeError):
        scores = ["评分或分支回执需复查，暂不解读。"]
        issue("评分", "回执异常", scores[0])
    pairs = contrast(groups, issue)
    pooled = aggregate(pairs)
    meta["跨种子"] = pooled
    runs.sort(key=lambda r: r["启动"])
    evals.sort(key=lambda e: (meta["运行"][e["运行"]]["启动"]["started"], e["更新"]))
    finished = [r for r in runs if r["状态"] == "已完成"]
    complete_evals = [r for r in evals if r["状态"] == "已完成"]
    current = latest.get("current", {})
    state = latest.get("state", "待核")
    if latest.get("owned") and current.get("name"):
        state += " " + current["name"]
        if current.get("steps"):
            state += f"（已更新 {current['steps']} 步）"
    action = short(decision.get("决策", "暂无新决策回执。"))
    uncertainty = short(decision.get("不确定性", "暂不据单次检查推断 Q 有效。"))
    if now - latest.get("utc", 0) > 180:
        state = "数据已过期，任务状态待核"
    if not left or (root / "STOP").exists():
        action = "已到截止时间或收到停止标记，决策仅作历史留档。"
    last = finished[-1] if finished else None
    brief = [
        f"北京时间 {stamp(now)}，Q 筛选已用 {duration / 3600:.2f} 小时，剩余 {left / 3600:.2f} 小时。",
        f"最近巡检 {state}。共 {len(finished)} 项取得成功退出回执，{sum(r['状态'] == '失败' for r in runs)} 项失败。",
    ]
    if last:
        brief.append(f"最近完成 {last['运行']}，用时 {show(last['总秒'])} 秒。")
    if complete_evals:
        r = complete_evals[-1]
        brief.append(f"固定池 {r['运行']} 在 {r['更新']} 步成功 {r['成功数']}/30。")
        compare = [p for p in pairs if p["更新"] == 260 and p["对照"] in ("L−B", "L−R")]
        if compare:
            brief.append(
                "260 步各对照净胜为 "
                + "、".join(
                    f"{p['种子']} {p['对照']} {p['净胜']:+d}" for p in compare[:6]
                )
                + "。"
            )
    elif checks:
        brief.append(
            "已记录验收结果为 "
            + "、".join(r["检查"] + " " + r["状态"] for r in checks[-5:])
            + "。"
        )
    else:
        brief.append("尚无完整固定池闭环对照。")
    recovery = decision.get("证据", {}).get("受扰检验", {})
    if isinstance(recovery, dict) and recovery.get("严重退化"):
        issue("恢复能力", "严重退化", recovery.get("说明"))
    online = online_eval(root, finished, issue)
    if online:
        brief.append(
            "最新在线组 "
            + "、".join(f"{r['策略']} {r['成功数']}/30" for r in online[-2:])
            + "。"
        )
    brief.extend([action, uncertainty])
    summary = short("".join(brief), 490)
    title = "截止汇总" if not left else "阶段进展"
    md = [
        f"# RSI 任务 5｜Q 价值筛选{title}",
        summary,
        f"预算从 {stamp(budget['t0'])} 至 {stamp(budget['end'])}，训练新档截止 {stamp(budget['final'])}。按三张卡计，迄今占用预算上限为 {duration * budget['gpus'] / 3600:.2f} 卡时。监测时间 {latest.get('at', '待核')}，共 {len(samples)} 次采样。利用率为机器三卡瞬时均值，包含空闲卡，无法据此精确归因进程用量。",
        "## 本轮判断",
        f"决策时间 {decision.get('时间', '未记录')}。{action}",
        uncertainty,
        "## 可比性和计时",
        table(
            checks, ["检查", "状态", "秒", "成功数", "翻转", "与旧记录翻转", "逐位一致"]
        ),
        valid.get("建议", "先检查同模型重测、全一权重和短续训。"),
        table(
            runs,
            [
                "运行",
                "任务",
                "状态",
                "更新",
                "总秒",
                "稳定步中位秒",
                "三卡平均利用率%",
                "单卡显存峰值MiB",
            ],
        ),
        "## 同状态执行排序",
        *scores,
        "## 固定池监督价值",
        "B 为原样，L 与 H 分别少学低、高优势块，R 和 R2 为匹配随机对照。S、P 比较软权重与层内打乱。E10 保持专家抽样次数，仅专家计算损失。训练中或中止的检查点只在评估表留档。成功数按 30 个固定初态下的基础 VLA、200 步时限计算。",
        table(
            complete_evals,
            [
                "运行",
                "更新",
                "成功数",
                "未入屉",
                "入屉后未完成",
                "超时",
                "入屉步中位数",
                "在线训练损失",
                "在线验证损失",
            ],
        ),
        "### 按初态配对",
        "净胜和步差均为左组减右组。首次入屉步差仅在共同入屉的初态上计算，负值表示左组更早。",
        table(
            pairs,
            [
                "对照",
                "种子",
                "更新",
                "净胜",
                "独胜",
                "独负",
                "共同入屉",
                "首次入屉步差中位数",
            ],
        ),
        "### 跨种子稳定性",
        "只汇总复核种子 142、242 的共同检查点。每个初态先取两种子平均，再以初态为簇自助抽样 5000 次。区间不涵盖训练种子的全部不确定性，筛查种子 42 单列。",
        table(
            pooled,
            ["对照", "更新", "142净胜", "242净胜", "均值每30局", "按初态95%区间"],
        ),
        "## 在线系统与恢复能力",
        "固定池成功率仅回答基础 VLA 的监督价值问题。在线 EXPO、受扰恢复、独立初态泛化须分别核验对应回执，不能由固定池外推。",
        table(stress, ["组", "更新", "初态数", "对照成功", "扰动成功", "秒", "通过"]),
        short(
            recovery.get("说明", "暂无受扰复核结论。")
            if isinstance(recovery, dict)
            else recovery
        ),
        table(
            online,
            [
                "运行",
                "策略",
                "更新",
                "成功数",
                "未入屉",
                "入屉后未完成",
                "新增成功",
                "新增干预",
                "环境步",
            ],
        ),
        "## 阴性结果与异常",
        table(issues, ["对象", "分类", "说明"]),
        "## 复算",
        "启动回执、时间预算、模型与代码散列、决策证据见复现.json。运行、评估、对照、受扰、在线及阴性与异常六份 CSV 记录各检查点、逐初态差值及未完成项。逐局轨迹位于 runs 下各运行目录，分支数据单独保留。",
    ]
    full = "\n\n".join(md)
    for kind, rows, fields in [
        ("受扰", stress, ["组", "更新", "初态数", "对照成功", "扰动成功"]),
        ("在线", online, ["运行", "策略", "成功数"]),
        ("运行", runs, ["运行", "状态"]),
        ("评估", evals, ["运行", "更新", "成功数"]),
        ("对照", pairs, ["对照", "种子", "更新", "净胜"]),
        ("阴性与异常", issues, ["对象", "分类", "说明"]),
    ]:
        write_csv(out / (kind + ".csv"), rows, fields)
    save(out / "算力与成功率.svg", chart(samples, complete_evals, budget["t0"], now))
    save(
        out / "复现.json",
        json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False),
    )
    save(out / "最新.md", full)
    save(out / "简报.md", summary)
    slot = duration // 1200
    save(out / "巡检" / f"巡检-{slot:03}.md", summary, once=True)
    block = duration // 21600
    histories(root, out, budget, block, now)
    if block:
        boundary = budget["t0"] + block * 21600
        notice = f"第 {block} 个六小时节点为 {stamp(boundary)}，实际生成于 {stamp(now)}，内容累计至生成时刻。"
        save(out / "摘要" / f"阶段-{block:02}.txt", summary, once=True)
        save(out / "阶段" / f"阶段-{block:02}.md", notice + "\n\n" + full, once=True)
    if not left:
        save(out / "截止汇总.md", full)
    return summary


def once(root):
    out = root / "reports"
    if out.is_symlink():
        raise ValueError("报告目录不可为链接")
    out.mkdir(exist_ok=True)
    with (out / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(report(root), flush=True)


def watch(root):
    """只更新补充报告。单独持锁，不读取 GPU，不触发训练或写入队列。"""
    out = root / "reports"
    if out.is_symlink():
        raise ValueError("报告目录不可为链接")
    out.mkdir(exist_ok=True)
    with (out / "report-watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        budget = read(root / "budget.json")
        end = budget["end"]
        last = None
        while True:
            now = int(time.time())
            ending = now >= end or (root / "STOP").exists()
            slot = (now - budget["t0"]) // 1200
            try:
                if ending or slot != last:
                    once(root)
                    last = slot
                if ending and (
                    (root / "monitor/final.json").exists()
                    or now >= end + 120
                    or (root / "STOP").exists()
                ):
                    return
            except Exception as exc:
                print(
                    stamp(now),
                    "汇总需重试",
                    type(exc).__name__,
                    exc.__traceback__.tb_lineno,
                    flush=True,
                )
                if now >= end + 120 or (root / "STOP").exists():
                    raise
            time.sleep(20 if ending else min(60, max(1, end - now)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--watch", action="store_true", help="每 20 分钟轮询，只写 reports 下的补充报告"
    )
    opts = parser.parse_args()
    os.umask(0o077)
    (watch if opts.watch else once)(ROOT)
