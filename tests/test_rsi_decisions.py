"""Offline contracts for fixed-menu Decisions and the two generative teacher operations."""

import json

import numpy as np
import pytest

from expo_ft.subtasks._storage import digest, write_json
from expo_ft.subtasks.budget import Budget
from expo_ft.subtasks.teacher import BUDGET_MODEL, Teacher, _panel


DECISIONS = "https://api.openai.com/v1/decisions"
RESPONSES = "https://api.openai.com/v1/responses"
LUNA = "gpt-6-luna"
MENU = {"MAIN": "load the tray", "CUP": "put the cup on the tray"}
OBS = {
    "state": np.arange(8, dtype=np.float32),
    "image": np.full((2, 3, 3), 20, np.uint8),
    "wrist_image": np.full((2, 3, 3), 80, np.uint8),
}


@pytest.fixture
def teacher(tmp_path, monkeypatch):
    budget = Budget.initialize(tmp_path / "budget.jsonl")
    monkeypatch.delenv("RSI_TEACHER_QUEUE", raising=False)
    monkeypatch.setenv("RSI_TEACHER_BUDGET", str(budget.path))
    monkeypatch.setenv("RSI_TEACHER_MODEL", BUDGET_MODEL)
    obj = Teacher(tmp_path, endpoint=RESPONSES, api_key="test-only", menu_dir=tmp_path / "menus")
    monkeypatch.setattr(obj, "_post_json", lambda *_: pytest.fail("unexpected HTTP call"))
    return obj


def pick(teacher, menu=MENU):
    return teacher.decision(OBS, menu["MAIN"], "MAIN", menu, episode_id="episode-1", step=25)


def decision_body(choice="CUP"):
    return {
        "model": LUNA,
        "answers": [{
            "name": "subtask_id", "type": "choice", "choice": choice, "confidence": 0.8,
            "probabilities": [
                {"value": option, "probability": 0.8 if option == choice else 0.2} for option in MENU
            ],
        }],
        "usage": {
            "input_tokens": 101, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 101,
        },
    }


def response_body(result):
    return {
        "model": BUDGET_MODEL, "service_tier": "default", "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(result)}]}],
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }


@pytest.mark.parametrize("choice", ["CUP", "MAIN"])
def test_luna_selects_a_real_menu_option_and_new_receipt_is_reused(teacher, monkeypatch, choice):
    legacy = teacher.root / "decisions" / (digest(["episode-1", 25, digest(MENU)]) + ".json")
    previous = {"id": "MAIN", "model": BUDGET_MODEL, "input_hash": "legacy-receipt"}
    write_json(legacy, previous)
    calls = []

    def post(endpoint, key, payload):
        calls.append(endpoint)
        assert endpoint == DECISIONS
        assert payload["model"] == LUNA
        assert payload["prompt_cache_options"]["mode"] == "explicit"
        assert "prompt_cache_breakpoint" not in json.dumps(payload)
        question, = payload["questions"]
        assert question["type"] == "choice" and question["name"] == "subtask_id"
        assert {item["value"]: item["description"] for item in question["choices"]} == MENU
        content = payload["input"][0]["content"]
        assert [part for part in content if part["type"] == "input_image"] == [_panel(OBS)]
        context = json.dumps(content, ensure_ascii=False)
        assert "robot_state" in context and "previous_id" in context and "25" in context
        assert teacher.budget.status()["reserved_microusd"] > 0
        return decision_body(choice)

    monkeypatch.setattr(teacher, "_post_json", post)
    assert pick(teacher) == choice
    assert pick(teacher) == choice
    assert calls == [DECISIONS]
    assert json.loads(legacy.read_text()) == previous
    receipt_path, = set(legacy.parent.glob("*.json")) - {legacy}
    receipt = json.loads(receipt_path.read_text())
    assert (receipt["api"], receipt["model"], receipt["id"], receipt["failure"]) == (
        "/v1/decisions", LUNA, choice, None,
    )
    status = teacher.budget.status()
    assert status["reserved_microusd"] == 0
    assert status["spent_microusd"] == 11


@pytest.mark.parametrize("answer", [
    {"name": "subtask_id", "type": "refusal"},
    {"name": "subtask_id", "type": "choice", "choice": "UNLISTED"},
    {"name": "other_question", "type": "choice", "choice": "CUP"},
], ids=["refusal", "unknown-option", "wrong-question"])
def test_failed_choice_settles_reported_usage_and_records_main(teacher, monkeypatch, answer):
    body = decision_body()
    body["answers"] = [answer]
    monkeypatch.setattr(teacher, "_post_json", lambda *_: body)
    assert pick(teacher) == "MAIN"
    path, = (teacher.root / "decisions").glob("*.json")
    receipt = json.loads(path.read_text())
    assert receipt["failure"] and receipt["model"] == LUNA
    assert teacher.budget.status()["spent_microusd"] == 11


@pytest.mark.parametrize("failure", ["timeout", "missing-usage"])
def test_uncertain_charge_retains_reservation_and_reuses_fallback(teacher, monkeypatch, failure):
    calls = []

    def post(endpoint, key, payload):
        calls.append(endpoint)
        if failure == "timeout":
            raise TimeoutError
        body = decision_body()
        del body["usage"]
        return body

    monkeypatch.setattr(teacher, "_post_json", post)
    assert pick(teacher) == "MAIN"
    assert pick(teacher) == "MAIN"
    assert calls == [DECISIONS]
    status = teacher.budget.status()
    assert status["reserved_microusd"] > 0 and status["settled"] == 0


@pytest.mark.parametrize("extra", [0, 255], ids=["only-main", "above-choice-limit"])
def test_local_decisions_are_recorded_without_requests(teacher, extra, monkeypatch):
    monkeypatch.setattr(teacher, "request", lambda *_: pytest.fail("unexpected teacher request"))
    menu = {"MAIN": MENU["MAIN"], **{f"SUB_{i}": "grasp" for i in range(extra)}}
    assert pick(teacher, menu) == "MAIN"
    assert teacher.budget.status()["reservations"] == 0
    path, = (teacher.root / "decisions").glob("*.json")
    receipt = json.loads(path.read_text())
    assert receipt["local_only"] and receipt["model"] is None
    assert bool(receipt["failure"]) == bool(extra)


def test_menu_and_annotation_use_configured_responses_model(teacher, monkeypatch):
    calls = []

    def post(endpoint, key, payload):
        assert endpoint == RESPONSES and payload["model"] == BUDGET_MODEL
        operation = payload["text"]["format"]["name"]
        calls.append(operation)
        if operation == "menu":
            return response_body({"subtasks": [{"subtask_id": "CUP", "instruction": MENU["CUP"]}]})
        return response_body({"events": []})

    monkeypatch.setattr(teacher, "_post_json", post)
    menu = teacher.build_menu(MENU["MAIN"])
    assert menu == MENU
    assert teacher.annotate([(0, 0, OBS)], MENU["MAIN"], menu) == {"events": []}
    assert calls == ["menu", "annotate"]


def test_subtasks_only_keeps_main_as_context_but_never_as_choice(teacher, monkeypatch):
    menu = dict(MENU, PLATE="put the plate on the tray")
    seen = []

    def post(endpoint, key, payload):
        assert endpoint == DECISIONS
        question, = payload["questions"]
        assert {c["value"] for c in question["choices"]} == {"CUP", "PLATE"}
        assert "MAIN" not in question["instructions"]
        content = payload["input"][0]["content"]
        assert content[1] == _panel(OBS)
        seen.append(json.loads(content[0]["text"]))
        return decision_body("CUP")

    monkeypatch.setattr(teacher, "_post_json", post)
    for episode, step, previous in [("a", 0, None), ("a", 5, "CUP"), ("b", 0, None)]:
        assert teacher.decision(OBS, menu["MAIN"], previous, menu, episode_id=episode,
                                step=step, subtasks_only=True) == "CUP"
    assert [(r["episode_id"], r["step"], r["previous_id"]) for r in seen] == [
        ("a", 0, None), ("a", 5, "CUP"), ("b", 0, None)]
    assert all(r["main"] == menu["MAIN"] for r in seen)


def test_subtasks_only_cannot_fall_back_or_reuse_normal_decision(teacher, monkeypatch):
    menu = dict(MENU, PLATE="put the plate on the tray")
    monkeypatch.setattr(teacher, "_post_json", lambda *_: decision_body("MAIN"))
    assert pick(teacher, menu) == "MAIN"
    with pytest.raises(ValueError):
        teacher.decision(OBS, menu["MAIN"], "CUP", menu, episode_id="episode-1", step=25, subtasks_only=True)
    with pytest.raises(ValueError):
        teacher.decision(OBS, MENU["MAIN"], None, MENU, episode_id="a", step=0, subtasks_only=True)
    assert teacher.budget.status()["settled"] == 2
