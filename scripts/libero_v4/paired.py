"""比较同初态的冻结策略引导实验与在线训练终测。"""
import json
from math import comb, sqrt
from statistics import NormalDist

from scripts.libero_v3.run import json_once, sha256


def wilson(successes, n):
    z = NormalDist().inv_cdf(0.975)
    p = successes / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z / denom * sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return [max(0., center - half), min(1., center + half)]


def _paired_counts(baseline, treatment):
    paired = list(zip(baseline, treatment, strict=True))
    lost = sum(a and not b for a, b in paired)
    gained = sum(b and not a for a, b in paired)
    n = lost + gained
    tail = sum(comb(n, i) for i in range(min(lost, gained) + 1))
    return lost, gained, min(1., 2 * tail / 2 ** n)


def guidance_summary(spec, baseline, guided):
    """只统计实际交给策略的指令。候选按首次出现排序，仍须通过菜单审核。"""
    from expo_ft.subtasks.teacher import instruction_key

    task = spec["task"]
    main = task["main_command"]
    controls = baseline["tasks"][task["id"]]["trials"]
    report = guided["tasks"][task["id"]]
    trials = report["trials"]
    if (guided.get("policy") != "official_pi05_libero" or guided["split"] != "train" or guided["sft_only"] is not True
            or [t["init_id"] for t in trials] != [t["init_id"] for t in controls]):
        raise ValueError("全引导评估必须与主命令 SFT 评估逐局配对")

    main_key = instruction_key(main)
    commands = {}
    candidates = []
    total = 0
    for trial in trials:
        blocks = trial["block_prompts"]
        steps = trial["steps"]
        if (trial["command"] != main or type(trial["success"]) is not bool
                or not 1 <= steps <= task["train_max_episode_steps"]
                or [b["step"] for b in blocks] != list(range(0, steps, spec["online"]["replan_steps"]))):
            raise ValueError("全引导评估存在缺失动作块或任务不符")
        seen = set()
        for block in blocks:
            instruction = block["instruction"]
            key = instruction_key(instruction)
            if key in ((), ("main",)) or block["queried"] is not True:
                raise ValueError("全引导评估缺少有效的教师指令")
            if key not in commands:
                subtask_id = "MAIN"
                if key != main_key:
                    subtask_id = f"STEP_{len(candidates) + 1:03}"
                    candidates.append({"subtask_id": subtask_id, "instruction": instruction})
                commands[key] = {"subtask_id": subtask_id, "instruction": instruction,
                                 "count": 0, "episodes": 0, "successful_episodes": 0}
            row = commands[key]
            row["count"] += 1
            total += 1
            if key not in seen:
                seen.add(key)
                row["episodes"] += 1
                row["successful_episodes"] += int(trial["success"])

    successes = sum(t["success"] for t in trials)
    if report["episodes"] != len(trials) or report["successes"] != successes or guided["teacher_calls"] != total:
        raise ValueError("全引导逐局记录与汇总不符")
    lost, gained, p = _paired_counts([t["success"] for t in controls], [t["success"] for t in trials])
    counts = dict(episodes=len(trials), successes=successes, total=total, unique=len(commands), repeats=total - len(commands))
    summary = dict(task=task["id"], main_command=main, **counts, commands=list(commands.values()),
                   baseline_policy="expert_lora_sft", guided_policy=guided["policy"], sft_steps=spec["sft"]["steps"],
                   baseline_success_rate=sum(t["success"] for t in controls) / len(trials),
                   guided_success_rate=successes / len(trials), baseline_only=lost, guided_only=gained,
                   success_rate_delta=(gained - lost) / len(trials), mcnemar_exact_two_sided_p=p)
    if main_key in commands:
        summary["main_blocks"] = commands[main_key]["count"]
    return summary, {"subtasks": candidates}


def record_guidance_result(output, spec, result):
    baseline = json.loads((output / "runs/sft-eval/sft-evaluation.json").read_text())
    summary, candidates = guidance_summary(spec, baseline, json.loads(result.read_text()))
    json_once(result.parent / "guidance-summary.json", summary)
    json_once(result.parent / "menu-candidate.json", candidates)
    return {key: summary[key] for key in ("episodes", "successes", "total", "unique", "repeats", "main_blocks")
            if key in summary}


def record_paired_result(output, task):
    outcomes = {}
    arms = {}
    for arm in ("baseline", "both"):
        receipt = output / f"{arm}.complete.json"
        if not receipt.is_file():
            return
        path = output / "runs" / arm / "evaluation.json"
        if json.loads(receipt.read_text())["evaluation_sha256"] != sha256(path):
            raise ValueError(f"终测结果与 {arm} 回执不符")
        data = json.loads(path.read_text())
        if data["split"] != "test" or data["sft_only"] or data["teacher_calls"] != 0:
            raise ValueError(f"{arm} 的评估口径不符")
        trials = data["tasks"][task["id"]]["trials"]
        ids = task["test_init_ids"]
        if ([r["init_id"] for r in trials] != ids or
                any(type(r["success"]) is not bool or r["command"] != task["main_command"] for r in trials)):
            raise ValueError(f"{arm} 的逐局记录与锁定的留出初态或命令不符")
        values = [r["success"] for r in trials]
        outcomes[arm] = values
        arms[arm] = dict(successes=sum(values), episodes=len(values), success_rate=sum(values)/len(values),
                         wilson_95=wilson(sum(values), len(values)))
    baseline_only, both_only, p = _paired_counts(outcomes["baseline"], outcomes["both"])
    json_once(output / "paired-evaluation.json",
              dict(task=task["id"], arms=arms, baseline_only=baseline_only, both_only=both_only,
                   difference_both_minus_baseline=(both_only - baseline_only) / len(ids),
                   mcnemar_exact_two_sided_p=p))
