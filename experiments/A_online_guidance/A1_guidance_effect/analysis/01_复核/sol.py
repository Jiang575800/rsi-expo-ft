"""任务 1 的等控制步采集复核。python3 -B sol.py，可加 --runs 指向原始记录/runs。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[3] / "raw/data/RSI在线引导2026-12-19"
SOURCE = "rsi-task1-sol-1209/evidence/四组终测-1210/训练与轨迹诊断/原始记录/runs"
GROUPS = {"baseline": "双关", "decision": "仅在线", "hindsight": "仅重标注", "both": "双开"}
FIELDS = (
    "init_id",
    "steps",
    "step",
    "end_reason",
    "complete",
    "success",
    "completed_episodes",
    "online_successes",
    "updates_this_episode",
    "updates",
)
CAP = 10000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def extract(folder):
    """只提取计数必要字段。源路径、模型路径与完整设置不进入逐局输入。"""
    packed = {"本机运行档案下相对目录": SOURCE, "源文件SHA256": {}, "分组": {}}
    common = None
    for key, name in GROUPS.items():

        def load(file, key=key):
            raw = (folder / key / file).read_bytes()
            packed["源文件SHA256"][f"{key}/{file}"] = hashlib.sha256(raw).hexdigest()
            return raw

        run = json.loads(load("training-summary.json"))
        config = run["settings"]
        online = key in ("decision", "both")
        require(
            config["tasks"] == ["libero90_task_1"]
            and config["seed"] == 42
            and config["replan"] == 5
            and config["max_steps"] == CAP
            and config["decision"] is online
            and config["hindsight"] is (key in ("hindsight", "both"))
            and config["warmup_complete_episodes"] == 10,
            f"{key} 组别或设置不符",
        )
        if online:
            require(
                config["online_teacher"] == "gpt-6.2-sol" and config["decision_interval_blocks"] == 1,
                "选令模型或频率不符",
            )
        current = (config["sft"], config["manifest"])
        require(common is None or common == current, "权重路径或任务清单不一致")
        common = current
        rows = []
        for line in load("episodes.jsonl").splitlines():
            row = json.loads(line)
            require(row["task"] == "libero90_task_1", "存在其他任务记录")
            offsets = list(range(0, row["steps"], 5)) if online else []
            require(
                [d["step"] for d in row["decisions"]] == offsets
                and [p["step"] for p in row.get("block_prompts", []) if p["queried"]] == offsets,
                "选令步数或间隔不一致",
            )
            rows.append({k: row[k] for k in FIELDS})
        require(
            len(rows) == run["episode"]
            and all(
                rows[-1][k] == run[k]
                for k in ("step", "online_successes", "completed_episodes", "updates")
            )
            and rows[-1]["steps"] == run["budget_cut_steps"],
            "日志与训练汇总不一致",
        )
        packed["分组"][name] = rows
    return packed


def check_rows(rows):
    steps = complete = wins = updates = 0
    for i, row in enumerate(rows, 1):
        n, end = row["steps"], row["end_reason"]
        require(
            0 < n <= 250
            and end in ("success", "task_timeout", "budget_cut")
            and row["success"] is (end == "success")
            and row["complete"] is (end != "budget_cut")
            and (end != "task_timeout" or n == 250)
            and (end != "budget_cut" or (i == len(rows) and n < 250)),
            f"第 {i} 局终止记录不符",
        )
        steps += n
        complete += row["complete"]
        wins += row["success"]
        updates += row["updates_this_episode"]
        require(
            (steps, complete, wins, updates)
            == (row["step"], row["completed_episodes"], row["online_successes"], row["updates"]),
            f"第 {i} 局累计计数不符",
        )
    require(steps == CAP and complete == len(rows) - 1, "预算或截尾局数不符")


def prefix(rows, k):
    """只计截至 k 已结束的完整局。恰好在 k 成功的回合也计入。"""
    done = [r for r in rows if r["complete"] and r["step"] <= k]
    last = done[-1] if done else {}
    return {
        "成功局": sum(r["success"] for r in done),
        "完整局": len(done),
        "未完局已用步": k - last.get("step", 0),
        "已完成外层更新": last.get("updates", 0),
    }


def analyze(groups):
    archive = RAW / "训练分阶段.csv"
    digest = json.loads((RAW / "归档清单.json").read_text())["文件校验"][archive.name]
    require(hashlib.sha256(archive.read_bytes()).hexdigest() == digest, "分阶段归档摘要不符")
    with archive.open(encoding="utf-8-sig", newline="") as f:
        counts = {r["组别"]: (int(r["局数"]), int(r["同时达标"])) for r in csv.DictReader(f)}
    result = {}
    for name in GROUPS.values():
        rows = groups[name]
        check_rows(rows)
        full = [r for r in rows if r["complete"]]
        for stage, sample in (
            ("全部完整局", full),
            ("预热", full[:10]),
            ("预热后", full[10:]),
            ("最后十局", full[-10:]),
        ):
            require(
                counts[f"{name} · {stage}"] == (len(sample), sum(r["success"] for r in sample)),
                f"{name} 的{stage}与阶段汇总不符",
            )
        times = [r["step"] for r in full if r["success"]]
        result[name] = {
            "成功累计步": times,
            "首条成功步": times[0] if times else None,
            "第二条成功步": times[1] if len(times) > 1 else None,
            "预算": {str(k): prefix(rows, k) for k in (1100, 2200, 5000, CAP)},
        }
    require(
        all(len({r["init_id"] for r in aligned}) == 1 for aligned in zip(*groups.values())),
        "共同局号的初态编号不一致",
    )
    a, b = (result[g]["成功累计步"] for g in ("双关", "仅在线"))
    return {
        "任务": "LIBERO-90 任务 1，混合 SFT 起点，种子 42，含预热。Sol 每 5 步选择一次关屉或放碗。",
        "口径": "累计控制步到达指定预算时，只统计已成功结束的完整局。中间预算的未完局可在后续完成，10000 步处未完局由预算截断。更新在局末执行。",
        "边界": "单次训练。各组共同局号的初态编号相同，闭环轨迹与更新历史不同。已按原归档核对四组各四个阶段的完整局数及成功数。",
        "交叉核验": {"文件": str(archive.relative_to(HERE.parents[3])), "SHA256": digest},
        "分组": result,
        "仅在线较双关第k条成功增耗控制步": [y - x for x, y in zip(a, b)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="读取本机原始运行档案并核对精简输入")
    args = parser.parse_args()
    local = HERE / "累计成功输入.json"
    packed = extract(args.runs) if args.runs else json.loads(local.read_text())
    report = analyze(packed["分组"])
    if args.runs:
        if local.exists():
            require(json.loads(local.read_text()) == packed, "当前原始运行记录与精简存档不一致")
        else:
            with local.open("x", encoding="utf-8") as out:
                out.write(json.dumps(packed, ensure_ascii=False, indent=2) + "\n")
    report["累计成功输入SHA256"] = hashlib.sha256(local.read_bytes()).hexdigest()
    (HERE / "视觉引导早期采集.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
