"""从两组冻结评估的逐局记录复算实验二，只从有成功局证据的原句中选单。"""
from itertools import combinations
import json
from pathlib import Path

from expo_ft.subtasks._storage import locked, read_json
from expo_ft.subtasks.teacher import _guide_instruction
from scripts.libero_v3.run import json_once, sha256
from scripts.libero_v4.paired import guidance_summary


_LIMITS = [
    "两组同时改变了策略权重和输入指令，结果无法单独归因于教师引导或语言理解。",
    "只比较 10 个配对训练初态。成功局数严格增加才进入选单，不能据此推断留出初态表现或统计显著性。",
    "成功局中的指令仅表示同局出现，缺少动作阶段独立成功的证据。块数按实际交给策略的指令统计，网络重试另计。",
]


def _compute(output):
    root = output / "runs/sft-guided"
    paths = [output / "runs/sft-eval/sft-evaluation.json", root / "sft-evaluation.json",
             root / "guidance-summary.json", root / "menu-candidate.json"]
    baseline, guided, summary, candidates = map(read_json, paths)
    task, main = summary["task"], summary["main_command"]
    if not isinstance(main, str) or not main.strip() or not isinstance(task, str) or not task:
        raise ValueError("任务或主命令缺失")
    if baseline.get("policy", "expert_lora_sft") != "expert_lora_sft" or baseline["teacher_calls"] != 0:
        raise ValueError("对照组必须为零教师调用的专家示范 LoRA")
    arms = []
    for data in (baseline, guided):
        if data["split"] != "train" or data["sft_only"] is not True or set(data["tasks"]) != {task}:
            raise ValueError("两组须在同一任务的训练初态做冻结评估")
        report = data["tasks"][task]
        trials = report["trials"]
        if len(trials) != 10 or report["episodes"] != 10 or len({t["init_id"] for t in trials}) != 10:
            raise ValueError("需要 10 个不同的训练初态")
        for t in trials:
            if (type(t["init_id"]) is not int or t["init_id"] < 0 or t["command"] != main
                    or type(t["success"]) is not bool or type(t["steps"]) is not int or t["steps"] < 1):
                raise ValueError("逐局结果的初态、主命令、步数或成功标志无效")
        wins = sum(t["success"] for t in trials)
        if (report["successes"] != wins or report.get("success_rate", wins / 10) != wins / 10
                or data.get("macro_success_rate", wins / 10) != wins / 10):
            raise ValueError("逐局成功数与评估汇总不符")
        arms.append(trials)
    controls, trials = arms
    if any(t.get("block_prompts") for t in controls):
        raise ValueError("主命令对照组存在逐块教师指令")
    spec = dict(task=dict(id=task, main_command=main, train_max_episode_steps=max(t["steps"] for t in trials)),
                online={"replan_steps": 5}, sft={"steps": 1000})
    expected, menu = guidance_summary(spec, baseline, guided)
    if expected != summary or candidates != menu:
        raise ValueError("逐局记录与实验二的统计、策略口径或原句候选不符")
    exact = {row["instruction"]: row["subtask_id"] for row in menu["subtasks"]}
    sequences = {}
    for t in trials:
        sequence = []
        for block in t["block_prompts"]:
            text = _guide_instruction({"instruction": block["instruction"]})
            if text in exact:
                sequence.append(exact[text])
        if t["success"]:
            sequences[str(t["init_id"])] = sequence
    base_ids, guided_ids = [{t["init_id"] for t in arm if t["success"]} for arm in arms]
    return dict(**expected, baseline_successes=len(base_ids), guided_successes=len(guided_ids),
                improved=len(guided_ids) > len(base_ids), baseline_only_init_ids=sorted(base_ids - guided_ids),
                guided_only_init_ids=sorted(guided_ids - base_ids), both_success_init_ids=sorted(base_ids & guided_ids),
                both_failure_init_ids=sorted({t["init_id"] for t in trials} - base_ids - guided_ids),
                successful_exact_sequences=sequences, limitations=_LIMITS,
                sources={str(path.relative_to(output)): sha256(path) for path in paths})


def successful_subtask_ids(report):
    """只计入成功局中逐字出现的候选子命令，不计入沿用主命令的动作块。"""
    return {k for seq in report["successful_exact_sequences"].values() for k in seq if k != "MAIN"}


def _markdown(data):
    def ids(key):
        return "、".join(map(str, data[key + "_init_ids"])) or "无"

    decision = "成功局数增加，可筛选待审菜单" if data["improved"] else "成功局数未增加，停止选单"
    if data["improved"] and len(successful_subtask_ids(data)) < 2:
        decision = "成功局数增加，但成功局中不同的非主命令少于两条，停止选单"
    lines = [
        f"# 实验二 · {data['task']}", "", f"主命令为 `{data['main_command']}`。", "",
        f"**{decision}。** 引导组与对照组相差 {100 * data['success_rate_delta']:+.1f} 个百分点，"
        f"精确双侧 McNemar 检验 p = {data['mcnemar_exact_two_sided_p']:.4g}。", "",
        "| 冻结策略与指令 | 成功局数 | 成功率 | 独有成功初态 |", "|---|---:|---:|---|",
        f"| 专家示范 LoRA 更新 1,000 步，主命令 | {data['baseline_successes']}/10 | "
        f"{data['baseline_success_rate']:.0%} | {ids('baseline_only')} |",
        f"| 官方 pi05_libero，每块调用 Responses | {data['guided_successes']}/10 | "
        f"{data['guided_success_rate']:.0%} | {ids('guided_only')} |", "",
        f"两组都成功的初态为 {ids('both_success')}，两组都失败的初态为 {ids('both_failure')}。", "",
        "## 实际指令分布", "",
        f"共 {data['total']} 个动作块，归并大小写、标点和空白后有 {data['unique']} 条指令，"
        f"重复 {data['repeats']} 次。下表保留首次出现的原句。", "",
        "| 编号 | 原句 | 块数 | 覆盖局数 | 其中成功局数 |", "|---|---|---:|---:|---:|",
    ]
    for row in sorted(data["commands"], key=lambda r: -r["count"]):
        lines.append(f"| {row['subtask_id']} | {row['instruction']} | {row['count']} | "
                     f"{row['episodes']} | {row['successful_episodes']} |")
    if data.get("main_blocks"):
        lines.extend(["", f"其中 {data['main_blocks']} 个动作块经教师查询后沿用主命令，计入查询次数，不参与选单。"])
    lines.extend(["", "## 证据边界", "", *("- " + item for item in data["limitations"]), "", "## 逐局记录与汇总", ""])
    lines.extend(f"- [{path}]({path})" for path in data["sources"])
    return "\n".join(lines) + "\n"


def analyze(output: Path) -> dict:
    output = Path(output)
    try:
        report = _compute(output)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("实验二的逐局记录或指令证据不完整") from exc
    with locked(output / ".experiment2-analysis.lock"):
        note = output / "experiment2-analysis.md"
        text = _markdown(report)
        if note.exists() and note.read_text(encoding="utf-8") != text:
            raise ValueError("已有分析说明与本次证据不一致")
        json_once(output / "experiment2-analysis.json", report)
        if not note.exists():
            with note.open("x", encoding="utf-8") as stream:
                stream.write(text)
    return report


def _checked_menu(ids, eligible, sequences):
    if (not isinstance(ids, list) or not 2 <= len(ids) <= 4
            or any(not isinstance(k, str) or k not in eligible for k in ids) or len(set(ids)) != len(ids)):
        raise ValueError("需选择 2 至 4 条不同且有成功局原句证据的指令")
    for first, second in combinations(ids, 2):
        common = [seq for seq in sequences if first in seq and second in seq]
        if common and not any(second in seq[seq.index(first) + 1:] for seq in common):
            raise ValueError("候选顺序与共同成功局中的全部出现顺序相反")
    return {"subtasks": [dict(subtask_id=k, instruction=eligible[k]["instruction"]) for k in ids]}


def select_menu(output: Path, teacher) -> dict:
    """仅生成待审候选，复用已有结果前仍重新核对证据。"""
    output = Path(output)
    report = analyze(output)
    if not report["improved"]:
        raise ValueError("引导组成功局数未增加，不能选单")
    sequences = report["successful_exact_sequences"]
    seen = successful_subtask_ids(report)
    eligible = {r["subtask_id"]: r for r in report["commands"]
                if r["count"] > 0 and r["successful_episodes"] > 0 and r["subtask_id"] in seen}
    if len(eligible) < 2:
        raise ValueError("成功局中可用的不同原句少于两条")
    path = output / "selected-menu.json"
    with locked(output / ".selected-menu.lock"):
        if path.exists():
            cached = read_json(path)
            try:
                ids = [row["subtask_id"] for row in cached["subtasks"]]
            except (KeyError, TypeError) as exc:
                raise ValueError("已有候选菜单格式错误") from exc
            if cached != _checked_menu(ids, eligible, sequences.values()):
                raise ValueError("已有候选菜单与实测指令不符")
            return cached
        schema = {"type": "object", "additionalProperties": False, "required": ["subtask_ids"],
                  "properties": {"subtask_ids": {"type": "array", "minItems": 2, "maxItems": 4,
                                                 "items": {"type": "string", "enum": list(eligible)}}}}
        prompt = ("请按物理执行顺序选出 2 至 4 个不同动作阶段的指令编号。只选符合主命令的目标、方位与动作，"
                  "合并语义重复项，至少一个阶段应能在主任务完成前独立观察到。优先采用多个成功局中的常见原句，"
                  "参考成功局中原句的出现顺序。成功局共现不保证动作成功。仅返回编号列表。\n")
        evidence = dict(main=report["main_command"], commands=list(eligible.values()), successful_sequences=sequences)
        content = [{"type": "input_text", "text": prompt + json.dumps(evidence, ensure_ascii=False)}]
        answer = teacher.request("menu", content, schema)
        if not isinstance(answer, dict) or set(answer) != {"subtask_ids"}:
            raise ValueError("选单结果须仅含候选编号列表")
        menu = _checked_menu(answer["subtask_ids"], eligible, sequences.values())
        json_once(path, menu)
        return menu
