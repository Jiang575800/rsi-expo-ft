"""只读核验原计划十次固定池运行。追加的 242×520 和重复前缀均不参与。"""

import csv
import hashlib
import io
import json
import os
import random
from pathlib import Path

import qreport_full as rep

ENDS = [(42, 130, "BLRH"), (142, 520, "BLR"), (242, 260, "BLR")]
PLAN = "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0"
# 已发生的回执、评分、汇总工具及正式评估文件共 126 份，2026-12-18 独立读回锁定。
DIGEST = "a5bdc9e496127947c48c3ab8a3f3d6484f81ce8ba831fe75260116d58176c6e5"


def check(ok):
    if not ok:
        raise ValueError("锁定主结果的回执、版本、剂量或统计口径不符，停止生成")


def build(root):
    hashes = {}

    def file(path):
        f = root / path
        check(f.resolve() == f and f.is_file())
        hashes[path] = rep.sha(f)
        return f

    def get(path):
        return rep.read(file(path))

    def receipt(key, script):
        r = get(f"receipts/{key}.ok.json")
        check(
            r["key"] == key
            and r["ok"] is True
            and r["rc"] == 0
            and r["plan"] == PLAN
            and r["script"] == script
            and hashes[script] == r["sha"]
        )
        check(r == get(f"receipts/{r['name']}.result.json"))
        return r

    for path in [
        "qreport_full.py",
        "qtrain.py",
        "qmask.py",
        "qscore.py",
        "qscore_branch.py",
        "任务书.md",
        "qscore.json",
        "qscore_audit.json",
        "qscore_branch.json",
        "qscore_pairs.json",
    ]:
        file(path)
    check(rep.sha(root / "plan.json") == PLAN and get("decisions/验收.json")["可做固定池筛查"])
    masks = get("qmasks.json")
    m = masks["summary"]
    targets = {
        receipt(key, script)["spec"]["expect"]
        for key, script in [("007_scores", "qscore.py"), ("008_masks", "qmask.py"), ("009_branch", "qscore_branch.py")]
    }
    groups = {}
    scores = []
    runs = []
    issues = []

    def issue(tag, kind, text):
        issues.append([tag, kind, text])

    for seed, end, arms in ENDS:
        for arm in arms:
            key = f"100_{arm}_{seed}_{end}"
            folder = f"runs/{key}/"
            r = receipt(key, "qtrain.py")
            pre = get(folder + "预检.json")
            done = get(folder + "完成.json")
            logs = rep.records(file(folder + "更新.jsonl"))
            mask = pre["屏蔽"]
            check(
                r["name"] == done["组"] == key
                and r["spec"]["seed"] == done["训练种子"] == pre["训练种子"] == seed
                and r["spec"]["arm"] == mask["屏蔽组"] == arm
            )
            check(r["spec"]["end"] == done["更新"] == len(logs) == end and done["Q与编辑器及温度更新"] == [0] * 4)
            check(pre["清单散列"] == PLAN and mask == done["屏蔽"] and mask["在线全遮回退次数"] == 0)
            check(mask["训练总屏蔽曝光数"] == (0 if arm == "B" else m["每轮屏蔽曝光数"] * (end // 130)))
            if arm != "B":
                check(mask["逐局逐阶段配平"] and mask["屏蔽清单散列"] == hashes["qmasks.json"])
            run = rep.overview(r, r, True, pre, done, logs, [], {})
            for k in ("分钟采样数", "三卡平均利用率%", "单卡显存峰值MiB"):
                run.pop(k)
            runs.append(run)
            for step in (64, 130, 260, 520):
                if step > end:
                    continue
                z = get(folder + f"评估-{step:03}.json")
                d = get(folder + f"诊断-{step:03}.json")
                check(z["更新"] == step and d["LoRA散列"] == done["LoRA散列"][str(step)])
                scores.append(rep.evaluation(z, d, run))
                groups.setdefault((seed, step), {})[arm] = [(key, z["逐局"], pre)]
    check(hashlib.sha256(rep.dump(hashes).encode()).hexdigest() == DIGEST)
    pairs = rep.contrast(groups, issue)
    pooled = rep.aggregate(pairs)
    check((len(runs), len(scores), len(pairs), len(pooled)) == (10, 29, 33, 9))
    for row in pairs:
        rng = random.Random(rep.SEED)
        boot = sorted(sum(rng.choices(row["按初态20至49的差"], k=30)) for _ in range(5000))
        row["初态95%区间"] = [boot[125], boot[4874]]
    q = rep.scoring(root, targets, issue)
    check(not any(r[1] in ("配对搁置", "重复结果") for r in issues))
    table = []
    for seed, n in groups:
        counts = {z["组"]: z["成功数"] for z in scores if z["种子"] == seed and z["更新"] == n}
        table.append(
            {"种子": seed, "步": n, **counts, "L−B": counts["L"] - counts["B"], "L−R": counts["L"] - counts["R"]}
        )
    both = [z for z in table if z["步"] == 260]
    check([[z[a] for a in "LBR"] for z in both] == [[14, 15, 14], [16, 14, 15]])
    check([sum(z[k] for z in both) / 2 for k in ("L−B", "L−R")] == [0.5, 0.5])
    overlaps = [f"{s} 为 {m['随机重合'][str(s)]['R_L']['重合比例']:.1%}" for s, _, _ in ENDS]
    verdict = "原计划未达到在线晋级条件。260 步时，按 L、B、R 顺序，种子 142 成功 14、15、14 局，242 成功 16、14、15 局。L 比 B 和 R 平均各多 0.5/30，未达到分别至少多 3 局，且 142 未同时胜过两组。"
    md = [
        "# 任务 5｜锁定主结果",
        verdict,
        "主指标为基础 VLA 在 200 步内完成整任务的局数。B 原样，L 屏蔽低优势块，R 同轨迹同阶段等曝光随机屏蔽，H 屏蔽高优势块。仅纳入 42×130、142×520、242×260 原始运行共十组，使用训练进程内评估。后续 242×520 的重复前缀和探索组全部排除。",
        rep.table(table, ["种子", "步", "B", "L", "R", "H", "L−B", "L−R"]),
        "42 在 130 步时 L 比 B 多 4 局、比 R 多 5 局，达到筛查阈值。H 与 R 同为 19 局，仅凭反向组无法确认高分监督更好。142 在 520 步时 L 比 B、R 分别多 9、8 局，提示晚期效应值得独立复核。该单种子观察不改变原定 260 步判断。",
        "## 两个复核种子的共同检查点",
        rep.table(pooled, ["对照", "更新", "142净胜", "242净胜", "均值每30局", "按初态95%区间"]),
        "初态 20–49 一一配对。取左组减右组，先按初态在两种子内求平均，再将 30 个初态按簇有放回抽样 5000 次，随机种子 20261217。区间以每 30 局净胜数表示，仅反映固定场景抽样波动，不涵盖训练种子的全部不确定性。",
        "## 单种子配对",
        rep.table(
            pairs, ["种子", "更新", "对照", "独胜", "独负", "净胜", "初态95%区间", "共同入屉", "首次入屉步差中位数"]
        ),
        "入屉步差只统计双方均入屉的初态，负值表示左组更早。各运行阶段计数、损失、评估用时和代码散列见同名 JSON。",
        "## 执行价值与剂量",
        *q,
        "随机与低分清单的曝光重合率按种子分别为 "
        + "、".join(overlaps)
        + "。近物阶段只有 2/13 层能配平。剂量与覆盖限制了对未配平动作的推断。",
        "主分支由冻结 SFT 接管。成败方向命中率区间包含 0.5，折扣回报方向显示排序信号。执行排序不直接回答 BC 的训练价值。现有结果不足以判定在线 EXPO 稳定改善、受扰恢复或独立布局泛化，也不能排除进一步研究晚期退化。",
    ]
    data = {
        "结论": verdict,
        "区间方法": "按初态 20–49 配对，5000 次自助抽样，随机种子 20261217，跨种子时先对 142 与 242 的同初态差值取平均。",
        "原定在线门槛通过": False,
        "原计划": ENDS,
        "固定池清单": PLAN,
        "证据散列": DIGEST,
        "输入": hashes,
        "运行": runs,
        "评估": scores,
        "配对": pairs,
        "跨种子": pooled,
        "预定终点与检查点": table,
        "限制与阴性": issues,
        "阶段与剂量": m,
        "执行主检验": rep.read(root / "qscore_branch.json")["main"],
    }
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(pairs[0]))
    writer.writeheader()
    writer.writerows(pairs)
    return {
        "md": "\n\n".join(md) + "\n",
        "csv": "\ufeff" + buf.getvalue(),
        "json": json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    }


def publish(root):
    results = build(root)
    out = root / "reports"
    check(not out.is_symlink())
    out.mkdir(exist_ok=True)
    files = {out / ("锁定主结果." + ext): v.encode() for ext, v in results.items()}
    for p, b in files.items():
        check(not p.is_symlink() and (not p.exists() or p.read_bytes() == b))
    for p, b in files.items():
        if not p.exists():
            with p.open("xb") as f:
                f.write(b)
    check(all(p.read_bytes() == b for p, b in files.items()))
    print("十组原始回执、29 次评估、33 个配对与 9 个跨种子对照验证通过。")


if __name__ == "__main__":
    os.umask(0o077)
    publish(Path(__file__).resolve().parent)
