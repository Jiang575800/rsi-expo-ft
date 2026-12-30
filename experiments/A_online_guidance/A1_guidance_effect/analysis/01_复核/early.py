"""复核黑碗入底层抽屉训练的早期采集。运行 python3 -B early.py。"""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RSI = HERE.parents[1]
INPUT = RSI / "四卡VLA实验/EXPO-FT复现/实测结果/训练快照"
BUDGET, HORIZON = 2200, 220
PAIR_KEYS = ("case_id", "reset_seed", "noise_seed", "initial_obs_sha256")
REASONS = {"success": "成功", "timeout": "超时", "budget": "截尾"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_run(seed, mode):
    path = INPUT / f"language-s{seed}-{mode}.zip"
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    require(digest.hexdigest() == manifest["sha256"], f"{path.name} 压缩包摘要不符")
    with ZipFile(path) as archive:

        def read(name):
            raw = archive.read(name)
            require(
                hashlib.sha256(raw).hexdigest() == manifest["files"][name],
                f"{path.name} 中 {name} 摘要不符",
            )
            return json.loads(raw)

        run, log = read("run.json"), read("training.json")
    cfg = run["configuration"]
    require(
        cfg["task"] == "bowl_drawer"
        and cfg["seed"] == seed
        and cfg["language_guide"] == (mode == "guide")
        and run["task"]["verifier"] == "libero-native-stable5-220",
        f"{path.name} 任务、种子或分组不符",
    )
    require(
        cfg["train_steps"] == log["steps"] == manifest["steps"] == BUDGET and log["updates"] == 880,
        f"{path.name} 预算或更新数不符",
    )
    if mode == "guide":
        require(
            (
                cfg["guide_every_blocks"],
                cfg["guide_duration_blocks"],
                cfg["guide_max_interventions"],
                cfg["commit"],
            )
            == (15, 2, 2, 5),
            f"{path.name} 干预设置不符",
        )
    return run, log["episodes"], {path.name: manifest["sha256"]}


def summarize(episodes, budget=BUDGET):
    steps = active = interventions = tail = 0
    times, lengths = [], []
    for i, e in enumerate(episodes, 1):
        local = 0
        for chunk in e["chunks"]:
            k = chunk["executed"]
            local += k
            require(0 < k <= 5 and local == chunk["step"], f"第 {i} 局动作块不连续")
            if chunk.get("oracle_active"):
                active += k
                interventions += int(chunk["oracle_review"])
        end = e["end_reason"]
        require(
            0 < local == e["steps"] <= HORIZON and end in REASONS and e["success"] == (end == "success"),
            f"第 {i} 局步数或终止状态不符",
        )
        steps += local
        if end == "budget":
            require(i == len(episodes) and local < HORIZON, "截尾必须出现在最后一局")
            tail = local
        elif end == "timeout":
            require(local == HORIZON, "超时局未达到单局上限")
        else:
            times.append(steps)
            lengths.append(local)
    require(steps == budget, f"累计 {steps} 步与预算 {budget} 不符")
    return {
        "控制步": steps,
        "启动局": len(episodes),
        "完整局": len(episodes) - int(tail > 0),
        "截尾局": int(tail > 0),
        "截尾步数": tail,
        "干预次数": interventions,
        "干预步": active,
        "成功累计步": times,
        "首条成功步": times[0] if times else None,
        "第二条成功步": times[1] if len(times) >= 2 else None,
        "半程成功数": sum(t <= budget // 2 for t in times),
        "全程成功数": len(times),
        "每千控制步成功数": round(1000 * len(times) / steps, 4),
        "原轨迹单局前215步已成功数": sum(n <= 215 for n in lengths),
    }


def pair(seed, main, guide):
    require(len(main) == len(guide), "启动回合数不一致")
    groups, rows = defaultdict(list), []
    main_end = guide_end = 0
    labels = ("均超时", "仅引导成功", "仅主命令成功", "均成功")
    for i, (a, b) in enumerate(zip(main, guide), 1):
        require(all(a[k] == b[k] for k in PAIR_KEYS), f"种子 {seed} 第 {i} 局初态或随机数不配对")
        main_end += a["steps"]
        guide_end += b["steps"]
        label = labels[2 * int(a["success"]) + int(b["success"])]
        if "budget" in (a["end_reason"], b["end_reason"]):
            label = "截尾"
        groups[label].append(a["case_id"])
        rows.append(
            {
                "种子": seed,
                "局序": i,
                "初态": a["case_id"],
                "复位种子": a["reset_seed"],
                "动作噪声种子": a["noise_seed"],
                "共同初始观测SHA256": a["initial_obs_sha256"],
                "主命令局步数": a["steps"],
                "主命令累计步": main_end,
                "主命令结局": REASONS[a["end_reason"]],
                "引导局步数": b["steps"],
                "引导累计步": guide_end,
                "引导结局": REASONS[b["end_reason"]],
                "干预步": sum(c["executed"] for c in b["chunks"] if c["oracle_active"]),
                "配对": label,
            }
        )
    return dict(groups), rows


def analyze():
    result = {
        "任务": "黑碗放入底层抽屉并关上。按原生目标连续满足 5 步计成功。单局最多 220 步。",
        "口径": "含预热的 2200 控制步，半程为 1100 步。预算截尾计入交互步和启动局，排除在完整局与成败配对之外。",
        "边界": "同种子仅配对初始观测、布局、复位与动作噪声种子。两组独立更新，观察到的差异不能归于当局单次干预。215 步是事后重计原轨迹，未按该时限重新训练。",
        "输入目录": str(INPUT.relative_to(RSI)),
        "压缩包SHA256": {},
        "分种子": {},
    }
    rows = []
    for seed in (51, 52):
        a, main, sha_a = load_run(seed, "main")
        b, guide, sha_b = load_run(seed, "guide")
        # 无教师组的检查频率参数未启用。其余配置、任务、权重和源码摘要应一致。
        for config in (a, b):
            for key in ("output", "language_guide", "guide_every_blocks"):
                config["configuration"].pop(key)
        require(a == b, f"种子 {seed} 除引导开关外还有实验配置差异")
        result["压缩包SHA256"].update({**sha_a, **sha_b})
        scores = {"主命令": summarize(main), "真值引导": summarize(guide)}
        scores["完整局配对及截尾初态"], pairs = pair(seed, main, guide)
        result["分种子"][seed] = scores
        rows.extend(pairs)
    return result, rows


if __name__ == "__main__":
    result, rows = analyze()
    (HERE / "早期采集.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (HERE / "早期逐局.csv").open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"已核验 4 份快照，记录 {len(rows)} 对启动局。")
