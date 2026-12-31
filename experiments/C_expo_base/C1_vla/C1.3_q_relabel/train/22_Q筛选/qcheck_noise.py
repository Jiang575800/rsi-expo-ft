"""汇总固定池验收。只读取本次结果并向标准输出写 JSON，缺项不放行。"""

import argparse
import json
import re
import statistics
from pathlib import Path

from qcheck_eval import IDS, ROOT, compare, read, require


def pair(rows1, rows2):
    for rows in (rows1, rows2):
        require([r["初态"] for r in rows] == IDS, "复测初态不匹配")
    first, second = ([bool(r["整任务成功"]) for r in x] for x in (rows1, rows2))
    changed = compare(rows1, rows2)
    changed.update(
        {
            "净变化": sum(second) - sum(first),
            "成功转失败": [
                i for i, x, y in zip(IDS, first, second, strict=True) if x and not y
            ],
            "失败转成功": [
                i for i, x, y in zip(IDS, first, second, strict=True) if y and not x
            ],
            "未入屉": [sum(r["入屉"] is None for r in rows) for rows in (rows1, rows2)],
            "入屉后未完成": [
                sum(r["入屉"] is not None and not r["整任务成功"] for r in rows)
                for rows in (rows1, rows2)
            ],
            "超时": [
                sum(r["步"] == 200 and not r["整任务成功"] for r in rows)
                for rows in (rows1, rows2)
            ],
            "首块最大绝对差": max(
                (d.get("首块最大绝对差", 0.0) for d in changed["差异"]), default=0.0
            ),
        }
    )
    for key in ("入屉", "关屉"):
        delta = [
            y[key] - x[key]
            for x, y in zip(rows1, rows2, strict=True)
            if x[key] is not None and y[key] is not None
        ]
        changed["共同" + key] = {
            "局数": len(delta),
            "步差中位数": statistics.median(delta) if delta else None,
            "最大绝对差": max(map(abs, delta), default=None),
        }
    return changed


def independent_baseline(root, docs):
    """原训练入口独立运行的逐步噪声参照，仅在完整同配置回执可用时计算。"""
    receipt = root / "receipts/001_native16.ok.json"
    if "native" not in docs or not receipt.is_file():
        return None
    run = read(receipt)
    require(re.fullmatch(r"001_native16(?:_r[0-9]+)?", run["name"]), "独立参照组名异常")
    folder = root / "runs" / run["name"]
    check = read(folder / "预检.json")
    require(
        run["ok"]
        and run["script"] == "fixed_bc.py"
        and run["spec"]["arm"] == "E2"
        and check["训练种子"] == 42
        and check["训练批量"] == 65
        and check["行号摘要"]
        == "9937ab386f129679e33f24384541eac1ba5e24513c04a18a17098e082d6b16bd",
        "原训练入口未使用同一批次",
    )
    baseline = [
        json.loads(line) for line in (folder / "更新.jsonl").read_text().splitlines()
    ]
    require([r["更新"] for r in baseline] == list(range(1, 17)), "独立参照更新不完整")
    info = {
        "独立参照": run["name"],
        "口径": "相对原入口同批次逐步绝对差，独立参照不含模型参数和优化器。",
    }
    for mode in ("native", "ones", "resume"):
        if mode not in docs:
            continue
        info[mode] = {}
        for key in ("损失", "梯度范数", "学习率"):
            delta = [
                abs(row[key] - baseline[row["更新"] - 1][key])
                for row in docs[mode]["更新记录"]
            ]
            info[mode][key] = {
                "不同步数": sum(d != 0 for d in delta),
                "最大绝对差": max(delta),
            }
    return info


def summarize(parent):
    parent = Path(parent)
    modes = ["repeat", "reload", "native", "ones", "resume"]
    docs = {
        mode: read(parent / mode / "result.json")
        for mode in modes
        if (parent / mode / "result.json").is_file()
    }
    result = {
        "缺失": [m for m in modes if m not in docs],
        "可做固定池筛查": False,
        "可跨进程接续固定池": False,
        "可轮转在线": False,
        "说明": "仅核查固定池 BC 和同一已训练模型的十个固定初态。零翻转不能排除其他模型、初态或批次的波动。在线恢复须另验。",
    }
    valid = {}
    for mode, doc in docs.items():
        require(doc["模式"] == mode, "验收目录与文件不一致")
        valid[mode] = doc["passed"] is True
        if mode in ("native", "ones", "resume"):
            n = 8 if mode == "resume" else 16
            require(
                [r["更新"] for r in doc["更新记录"]] == list(range(17 - n, 17)),
                "验收更新不完整",
            )
            require(
                valid[mode] == (mode == "native" or doc["比较"]["逐位一致"]),
                "验收结论与对照不符",
            )
            result[mode] = {
                "通过": valid[mode],
                "总秒": doc["秒"],
                "训练秒": sum(r["训练秒"] for r in doc["更新记录"]),
                "除去首步训练秒中位数": statistics.median(
                    r["训练秒"] for r in doc["更新记录"][1:]
                ),
                "比较": doc.get("比较"),
            }
    result["独立原入口对比"] = independent_baseline(parent.parent.parent, docs)
    if "repeat" in docs:
        ref = docs["repeat"]
        first = ref["首轮"]
        second = read(parent / "repeat/pass2.json")["逐局"]
        require(first == read(parent / "repeat/pass1.json")["逐局"], "首次评估回执不符")
        result["进程内"] = pair(first, second)
        require(
            ref["复测"] == compare(first, second)
            and valid["repeat"] == result["进程内"]["一致"],
            "进程内验收不一致",
        )
        result["训练原记录与首次重载"] = ref["与旧训练进程对照"]
        if "reload" in docs:
            again = docs["reload"]
            result["两次重载间"] = pair(first, again["首轮"])
            require(again["复测"] == compare(first, again["首轮"]), "进程间回执不一致")
            result["参数与归一化等一致"] = ref["指纹"] == again["指纹"]
            result["验收脚本一致"] = ref["脚本"] == again["脚本"]
            require(
                valid["reload"]
                == (result["参数与归一化等一致"] and result["两次重载间"]["一致"]),
                "重载验收不一致",
            )
    if result["缺失"]:
        result["建议"] = "等待缺项，暂停依赖该项的晋级。"
    elif not result["参数与归一化等一致"] or not result["验收脚本一致"]:
        result["建议"] = (
            "核查两次评估实际模型、归一化、初态、旧回执和代码指纹，暂停比较。"
        )
    elif not valid["repeat"]:
        result["建议"] = "同进程重复不一致，补充复测并定位差异，暂停晋级。"
    elif not (valid["native"] and valid["ones"]):
        result["建议"] = (
            "原样和全一未逐位等价。独立复跑原样评价训练噪声，先核对采样、张量和数值差异。"
        )
    else:
        result["可做固定池筛查"] = True
        result["可跨进程接续固定池"] = bool(
            valid["reload"]
            and valid["resume"]
            and result["训练原记录与首次重载"]["一致"]
        )
        result["建议"] = (
            "固定池短续训和复测通过。"
            if result["可跨进程接续固定池"]
            else "各臂一次运行至预定终点，仅使用训练进程内的评估，不拼接历史数据。"
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", default="v1")
    args = parser.parse_args()
    require(re.fullmatch("[a-zA-Z0-9_-]+", args.attempt), "非法编号")
    print(
        json.dumps(
            summarize(ROOT / "checks" / args.attempt),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
