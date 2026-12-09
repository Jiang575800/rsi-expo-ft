"""离线检查无人值守队列的分流和菜单确认，不调用教师或 GPU。"""
import io
from types import SimpleNamespace

import pytest

from expo_ft.subtasks._storage import write_json
from scripts.libero_v4 import guidance_analysis, queue_5090 as queue


@pytest.mark.parametrize("improved,sequences,online", [
    (False, {"1": ["STEP_001", "STEP_002"]}, False),
    (True, {"1": [], "2": []}, False),
    (True, {"1": ["STEP_001"], "2": ["STEP_001"]}, False),
    (True, {"1": ["STEP_001"], "2": ["STEP_002"]}, True),
])
def test_queue_requires_improvement_and_two_supported_actions(monkeypatch, tmp_path, improved, sequences, online):
    stages, states = [], []
    monkeypatch.setattr(queue, "OUT", tmp_path)
    monkeypatch.setattr(queue, "LEDGER", tmp_path / "budget.jsonl")
    monkeypatch.setattr(queue, "configure", lambda: None)
    monkeypatch.setattr(queue, "status", lambda state, **kwargs: states.append(state))
    monkeypatch.setattr(queue, "prepare", lambda fd: {})
    monkeypatch.setattr(queue, "execute", lambda stage, *args: stages.append(stage))
    monkeypatch.setattr(queue, "experiment4", lambda *args: stages.append("online"))
    monkeypatch.setattr(queue.sys, "stdin", io.StringIO("sk-test"))
    monkeypatch.setenv("RSI_TEACHER_API_KEY", "test")
    monkeypatch.setattr(queue, "os", SimpleNamespace(umask=lambda mask: None, environ={}))

    def analyze(root):
        assert root == tmp_path
        stages.append("analysis")
        return {"improved": improved, "successful_exact_sequences": sequences}

    monkeypatch.setattr(guidance_analysis, "analyze", analyze)
    queue.main()
    assert stages == ["sft-guided", "analysis"] + (["online"] if online else [])
    if improved and not online:
        assert "非主命令" in states[-1] and "少于" in states[-1]


def test_queue_never_starts_both_on_mismatched_approval(monkeypatch, tmp_path):
    stages = []
    candidate = {"subtasks": [{"subtask_id": "A", "instruction": "reach"},
                              {"subtask_id": "B", "instruction": "push"}]}
    spec = {"task": {"main_command": "close"}, "teacher": {"responses_model": "mock"}}
    monkeypatch.setattr(queue, "OUT", tmp_path)
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "Teacher", lambda *a, **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(queue, "status", lambda *args, **kwargs: None)
    monkeypatch.setattr(queue, "execute", lambda stage, *args: stages.append(stage))
    monkeypatch.setattr(guidance_analysis, "select_menu", lambda *args: candidate)

    def preview(directory, task, teacher, *, fixed_candidate, manifest):
        assert fixed_candidate == candidate
        assert manifest["experiment"] is spec
        directory.mkdir(parents=True)
        write_json(directory / "menu-review.json", dict(candidate, main_command="close", approval=directory.name))

    monkeypatch.setattr(queue.run, "preview_both_menu", preview)
    (tmp_path / "approved-menu.txt").write_text("decision")

    def pause(seconds):
        assert stages == ["baseline", "decision", "hindsight"]
        raise TimeoutError("等待确认")

    monkeypatch.setattr(queue, "time", SimpleNamespace(sleep=pause))
    with pytest.raises(TimeoutError, match="等待确认"):
        queue.experiment4({"experiment": spec}, 1)
