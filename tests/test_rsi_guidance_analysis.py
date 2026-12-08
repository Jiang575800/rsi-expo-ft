"""实验二的配对统计、指令证据和选单边界。"""
import json
from types import SimpleNamespace

import pytest

from scripts.libero_v4.guidance_analysis import analyze, select_menu
from scripts.libero_v4.paired import record_guidance_result


MAIN = "close the top drawer of the cabinet"
REACH = "reach the top drawer handle"
PUSH = "push the top drawer in"
MISS = "move to the bottom drawer"


def records(output, *, successes=(1, 2, 3), second_instruction=PUSH):
    baseline, guided = output / "runs/sft-eval", output / "runs/sft-guided"
    for root in (baseline, guided):
        root.mkdir(parents=True)
        trials = []
        for i in range(10):
            success = i in (0, 1) if root == baseline else i in successes
            trial = dict(init_id=i, command=MAIN, steps=9, success=success)
            if root == guided:
                trial["block_prompts"] = [
                    {"step": 0, "instruction": REACH if success else MISS, "queried": True},
                    {"step": 5, "instruction": second_instruction, "queried": True},
                ]
            trials.append(trial)
        result = dict(tasks={"drawer": dict(trials=trials, episodes=10, successes=sum(t["success"] for t in trials))},
                      split="train", sft_only=True, teacher_calls=20 if root == guided else 0,
                      policy="official_pi05_libero" if root == guided else "expert_lora_sft")
        (root / "sft-evaluation.json").write_text(json.dumps(result))
    spec = dict(task=dict(id="drawer", main_command=MAIN, train_max_episode_steps=60),
                online={"replan_steps": 5}, sft={"steps": 1000})
    record_guidance_result(output, spec, guided / "sft-evaluation.json")
    return guided


def test_analysis_pairs_by_initial_state_and_reports_limits(tmp_path):
    records(tmp_path)
    result = analyze(tmp_path)
    assert "main_blocks" not in result
    assert result["improved"] is True
    assert (result["baseline_successes"], result["guided_successes"]) == (2, 3)
    assert (result["baseline_only_init_ids"], result["guided_only_init_ids"]) == ([0], [2, 3])
    assert result["success_rate_delta"] == 0.1 and result["mcnemar_exact_two_sided_p"] == 1
    assert result["total"] == 20 and result["unique"] == 3 and result["repeats"] == 17
    assert [(c["count"], c["successful_episodes"]) for c in result["commands"]] == [(7, 0), (10, 3), (3, 3)]
    assert json.loads((tmp_path / "experiment2-analysis.json").read_text()) == result == analyze(tmp_path)
    note = (tmp_path / "experiment2-analysis.md").read_text()
    assert all(word in note for word in ("pi05_libero", "LoRA", "1,000", "训练初态", "McNemar", REACH, PUSH, MISS))
    assert not (tmp_path / "selected-menu.json").exists()


@pytest.mark.parametrize("damage", ["init", "policy", "count", "prompt", "candidate", "successes", "calls", "steps"])
def test_analysis_rejects_disagreeing_evidence(tmp_path, damage):
    root = records(tmp_path)
    path = root / {"count": "guidance-summary.json", "candidate": "menu-candidate.json",
                   "steps": "guidance-summary.json"}.get(damage, "sft-evaluation.json")
    data = json.loads(path.read_text())
    if damage == "init":
        data["tasks"]["drawer"]["trials"][1]["init_id"] = 0
    elif damage == "policy":
        data["policy"] = "expert_lora_sft"
    elif damage == "count":
        data["commands"][0]["count"] += 1
    elif damage == "prompt":
        data["tasks"]["drawer"]["trials"][0]["block_prompts"][0]["queried"] = False
    elif damage == "candidate":
        data["subtasks"][0]["instruction"] = "invent an action"
    elif damage == "successes":
        data["tasks"]["drawer"]["successes"] = 7
    elif damage == "calls":
        data["teacher_calls"] = 21
    else:
        data["sft_steps"] = 999
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        analyze(tmp_path)
    assert not (tmp_path / "experiment2-analysis.json").exists()


@pytest.mark.parametrize("successes,one_action", [((0,), False), ((2, 3), False), ((1, 2, 3), True)])
def test_no_menu_request_without_improvement_and_two_supported_actions(tmp_path, successes, one_action):
    records(tmp_path, successes=successes, second_instruction=REACH if one_action else PUSH)
    assert analyze(tmp_path)["improved"] is (len(successes) > 2)
    if one_action:
        assert "少于" in (tmp_path / "experiment2-analysis.md").read_text()
    with pytest.raises(ValueError):
        select_menu(tmp_path, SimpleNamespace(request=lambda *_: pytest.fail("不应请求选单")))
    assert not (tmp_path / "selected-menu.json").exists()


def test_menu_uses_only_observed_originals_in_selected_order_and_never_auto_approves(tmp_path):
    records(tmp_path)
    def choose(operation, content, schema):
        assert operation == "menu"
        assert schema["properties"]["subtask_ids"]["items"]["enum"] == ["STEP_002", "STEP_003"]
        assert all(word in str(content) for word in (MAIN, PUSH, REACH, "successful_episodes"))
        return {"subtask_ids": ["STEP_003", "STEP_002"]}

    expected = {"subtasks": [{"subtask_id": "STEP_003", "instruction": REACH},
                            {"subtask_id": "STEP_002", "instruction": PUSH}]}
    assert select_menu(tmp_path, SimpleNamespace(request=choose)) == expected
    assert json.loads((tmp_path / "selected-menu.json").read_text()) == expected
    assert select_menu(tmp_path, SimpleNamespace(request=lambda *_: pytest.fail("重复请求"))) == expected
    assert not (tmp_path / "runs/both").exists()
    expected["subtasks"][0]["instruction"] = "move elsewhere"
    (tmp_path / "selected-menu.json").write_text(json.dumps(expected))
    with pytest.raises(ValueError):
        select_menu(tmp_path, SimpleNamespace(request=lambda *_: pytest.fail("不得覆盖已有菜单")))


@pytest.mark.parametrize("ids", [["STEP_001", "STEP_002"], ["STEP_002"], ["STEP_003", "STEP_003"],
                                 ["STEP_002", "STEP_003"], ["STEP_003", "NEW"], None])
def test_menu_rejects_unsupported_duplicate_or_reverse_stages(tmp_path, ids):
    records(tmp_path)
    with pytest.raises(ValueError):
        select_menu(tmp_path, SimpleNamespace(request=lambda *_: {"subtask_ids": ids}))
    assert not (tmp_path / "selected-menu.json").exists()


def test_legacy_zero_teacher_baseline_needs_no_policy_field(tmp_path):
    records(tmp_path)
    path = tmp_path / "runs/sft-eval/sft-evaluation.json"
    legacy = json.loads(path.read_text())
    del legacy["policy"]
    path.write_text(json.dumps(legacy))
    assert analyze(tmp_path)["baseline_successes"] == 2


def test_normalized_variant_alone_does_not_establish_success_for_the_original(tmp_path):
    guided = records(tmp_path)
    path = guided / "sft-evaluation.json"
    data = json.loads(path.read_text())
    for trial in data["tasks"]["drawer"]["trials"]:
        if trial["success"]:
            trial["block_prompts"][1]["instruction"] = PUSH.capitalize() + "."
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="少于两条"):
        select_menu(tmp_path, SimpleNamespace(request=lambda *_: pytest.fail("须有实测原句证据")))


def test_main_is_counted_as_a_queried_block_but_never_as_a_menu_stage(tmp_path):
    guided = records(tmp_path, second_instruction=MAIN)
    data = analyze(tmp_path)
    assert (data["total"], data["main_blocks"], data["unique"], data["repeats"]) == (20, 10, 3, 17)
    assert data["commands"][1] == {
        "subtask_id": "MAIN", "instruction": MAIN, "count": 10, "episodes": 10, "successful_episodes": 3
    }
    assert json.loads((guided / "menu-candidate.json").read_text())["subtasks"] == [
        {"subtask_id": "STEP_001", "instruction": MISS},
        {"subtask_id": "STEP_002", "instruction": REACH},
    ]
    assert data["successful_exact_sequences"] == {"1": ["STEP_002"], "2": ["STEP_002"], "3": ["STEP_002"]}
    note = (tmp_path / "experiment2-analysis.md").read_text()
    assert "少于" in note and "可筛选待审菜单" not in note
    with pytest.raises(ValueError, match="少于两条"):
        select_menu(tmp_path, SimpleNamespace(request=lambda *_: pytest.fail("不可将主命令当作子命令")))


def test_literal_main_is_not_an_instruction(tmp_path):
    with pytest.raises(ValueError, match="有效的教师指令"):
        records(tmp_path, second_instruction="MAIN")
