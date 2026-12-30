"""面向个人进度文档的只读汇总。无登录、网络或训练操作。"""

import json, time, re, datetime
from pathlib import Path

R = Path(__file__).resolve().parent


def load(f):
    return json.loads((R / f).read_text())


def stamp(t):
    return datetime.datetime.fromtimestamp(
        t, datetime.timezone(datetime.timedelta(hours=8))
    ).strftime("%m月%d日 %H:%M")


def make():
    b = load("budget.json")
    w = load("monitor/latest.json")
    closed = (R / "monitor/final.json").is_file()
    if not closed and abs(w["utc"] - time.time()) > 240:
        raise ValueError("巡检过旧")
    cur = w.get("current") or {}
    heading = "实时进度｜" + stamp(w["utc"]) + " 北京时间。Q72 三卡研究。"
    if closed:
        heading += "本轮远端调度已停止，详见结束回执。"
    elif cur.get("name") and not cur.get("ok"):
        heading += f"当前 {cur['name']}，已记录 {cur.get('steps', 0)} 步更新。"
    else:
        heading += str(w["state"]) + "。"
    d = load("decisions/最新.json")
    heading += d["决策"] + " 预算截至 12 月 20 日 21:28。"
    items = []

    def add(t, tag, line):
        items.append((int(t), "【Q72·" + tag + "】", stamp(t) + " " + line))

    add(
        b["t0"],
        "启动",
        "按要求终止 E9 并撤下原待运行队列，保留原始记录。三卡释放后开始 72 小时预算。先看动作块闭环执行排序，再用同期重训检验监督价值，跨种子过门才考虑在线 EXPO。每 130 步用 6298 个专家起点和 2152 个在线起点，锁定 25 条专家、13 条在线训练轨迹。各组 30 个固定筛查初态，限 200 步。",
    )

    def at(k):
        d = load("receipts/" + k + ".ok.json")
        if not d["ok"]:
            raise ValueError("回执无效")
        return d["started"] + d["seconds"]

    if (R / "decisions/验收.json").is_file():
        a = load("decisions/验收.json")
        add(
            at("006_resume"),
            "可比性",
            f"同一训练模型在十个初态上从原进程到首次重载成功数 {a['训练原记录与首次重载']['成功数']}，进程内连续复测 {a['进程内']['成功数']}。全一权重路径逐位比对{'通过' if a['ones']['通过'] else '未通过'}，短程续训逐位比对{'通过' if a['resume']['通过'] else '未通过'}。"
            + a["建议"],
        )
    if (R / "receipts/009_branch.ok.json").is_file():
        x = load("qscore_branch.json")
        m = x["main"]
        s = load("qmasks.json")["summary"]
        f = m["direction_discordant"]
        g = m["direction_discounted"]
        add(
            at("009_branch"),
            "分支与配平",
            f"冻结 SFT 接管，184 块主分析 552 对，另 90 对单列。成败不一致的 {m['discordant']} 对中命中 {m['correct_discordant']} 对，按块等权 {f['estimate']:.1%}，初态聚类 95% 区间 {f['ci95'][0]:.1%}–{f['ci95'][1]:.1%}，含随机水平。折扣回报方向命中 {g['estimate']:.1%}。35/52 层实现五步整块同轨同阶段等曝光，屏蔽 {s['每轮屏蔽曝光数']} 次，实际剂量 {s['实际剂量']:.2%}。近物阶段只有 2 层配平，结果不能外推至所有阶段。首次评分有数值误差，已保留失败并通过重试。",
        )
    names = {
        "B": "原样",
        "L": "屏蔽低分",
        "R": "配平随机",
        "H": "屏蔽高分",
        "R2": "第二随机",
        "E10": "等专家起点",
        "S": "软权重",
        "P": "层内置换",
    }
    for p in sorted((R / "receipts").glob("100_*.ok.json")):
        q = load(p)
        k = q["key"]
        spec = q["spec"]
        arm = spec["arm"]
        seed = spec["seed"]
        end = spec["end"]
        if not q["ok"] or q["rc"] != 0 or not re.fullmatch(r"100_[A-Z0-9_]+", k):
            continue
        folder = R / "runs" / q["name"]
        if load(folder / "完成.json")["更新"] != end:
            continue
        parts = []
        for n in (64, 130, 260, 520):
            if n > end:
                continue
            v = load(folder / f"评估-{n:03}.json")
            if [r["初态"] for r in v["逐局"]] != list(range(20, 50)) or sum(
                r["整任务成功"] for r in v["逐局"]
            ) != v["整任务成功"]:
                raise ValueError(k)
            parts.append(f"{n} 步 {v['整任务成功']}/30")
        add(
            at(k),
            k,
            f"训练种子 {seed}，{names.get(arm, arm)}。"
            + "，".join(parts)
            + f"。终点未入屉 {v['未入屉']}，入屉后未完成 {v['入屉后未完成']}，超时 {v['超时']}。耗时 {q['seconds'] / 60:.1f} 分钟。",
        )
    for p in sorted((R / "receipts").glob("071_joint_*.ok.json")):
        rec = load(p)
        k = rec["key"]
        v = load(rec["spec"]["expect"])
        if not v["齐备"]:
            continue
        score = [v["本次同进程"][a]["成功"] for a in "BLR"]
        diff = [v["本次减原训练进程"][a]["逐局差异"]["成功翻转数"] for a in "BLR"]
        usable = "可配对" if v["同进程配对可用"] else "输入或编译路径待复核，暂不比较"
        add(
            at(k),
            k,
            f"种子 {v['训练种子']}，{v['检查点']} 步，按 {v['顺序']} 重载。同进程 B、L、R 成功数 {score}，相对原训练评估分别翻转 {diff} 局。{usable}。不替代原主终点。",
        )
    if (R / "receipts/070_prepare.ok.json").exists():
        pack = load("stress/准备.json")
        add(
            at("070_prepare"),
            "受扰登记",
            f"受扰及等时对照快照 {len(pack['快照'])} 个。额外初态通过物理复位检查 {sum(x['有效'] for x in pack['候选'])} 个。官方与未剪枝布局分别报告，不能证明预训练未见。",
        )
    if (R / "receipts/074_compare.ok.json").exists():
        z = load("stress/终验/汇总.json")
        for seed, v in z["逐种子"].items():
            scores = [
                "、".join(str(v["各臂"][a][t]["成功"]) for a in "BLR")
                for t in ("官方", "未剪枝", "横向扰动", "等时对照")
            ]
            add(
                at("074_compare"),
                "额外布局" + seed,
                "锁定原始260步。按 B、L、R 顺序，官方额外布局、未剪枝额外布局、横向受扰、等时对照的各臂成功数依次为 "
                + "；".join(scores)
                + "。重载结果独立列示，不修改晋级。",
            )
    if (R / "reports/锁定主结果.json").exists():
        f = R / "reports/锁定主结果.json"
        z = load(f)
        ranges = {
            r["对照"]: r["按初态95%区间"] for r in z["跨种子"] if r["更新"] == 260
        }
        add(
            f.stat().st_mtime,
            "主结果核账",
            f"只用原计划十组的29次评估，排除追加的242连续520步前缀。260步低分组相对原样和匹配随机的净胜数，按初态聚类95%区间分别为 {ranges['L−B']}、{ranges['L−R']}，都包含零。原始回执及首轮统计已保存至服务器 reports/锁定主结果.md。",
        )
    for p in (R / "reports/摘要").glob("阶段-*.txt"):
        n = int(p.stem.split("-")[-1])
        if n * 21600 + b["t0"] <= time.time():
            add(
                b["t0"] + n * 21600,
                f"第{n * 6}小时",
                " ".join(p.read_text().split())[:640],
            )
    if (R / "receipts/100_H_42_130.ok.json").exists():
        add(
            at("100_H_42_130"),
            "初筛决策",
            "130 步低分屏蔽 24/30，原样 20/30，随机和高分各 19/30。对原样独胜 4、独负 0，对随机独胜 5、独负 0，达到固定池复核条件。仅单种子，不能据此进入在线训练。",
        )
    if (R / "receipts/100_R_142_520.ok.json").exists():
        add(
            at("100_R_142_520"),
            "复核决策",
            "种子 142 的 260 步，原样、低分屏蔽、随机为 15、14、14。已不满足两种子均胜的在线条件。520 步变为 12、21、13，晚期优势待独立复核。保持预设终点及阴性结论，追加 242 三臂连续 520 探索，重复前段不作为新种子。",
        )
    if (R / "receipts/100_R_242_260.ok.json").exists():
        add(
            at("100_R_242_260"),
            "两种子结论",
            "260 步按原样、低分屏蔽、随机列示，种子 142 为 15、14、14，种子 242 为 14、16、15。低分对两者平均各多 0.5/30，未达到各 3/30，且并非两种子均超过两对照。当前不能支持稳定改善或在线放大。另发现 142 的新旧原样组 520 步 LoRA 相同而成功数为 12、16，将跨进程评估差异作为单独混杂复核。",
        )
    if closed:
        add(w["utc"], "结束", "服务器巡检已停止。" + d["决策"])
    return dict(
        utc=w["utc"], heading=heading, items=sorted(items, reverse=True), closed=closed
    )


if __name__ == "__main__":
    print(json.dumps(make(), ensure_ascii=False))
