import time

import numpy as np
import pytest

from expo_ft.subtasks import Teacher, relay
from expo_ft.subtasks.budget import BudgetError

MODEL = "gpt-6.2-astra"
MAIN = "Put the small red cup on the right behind the tall yellow box."
COMMANDS = {
    "GRASP": "Pick up the small red cup that started on the right.",
    "PLACE": "Put the small red cup that started on the right behind the tall yellow box.",
}
MENU = {"MAIN": MAIN, **COMMANDS}
OBS = {
    "image": np.zeros((2, 2, 3), np.uint8),
    "wrist_image": np.zeros((2, 2, 3), np.uint8),
    "state": np.zeros(8, np.float32),
}


def audit(accepted=True):
    return {
        "complete": accepted,
        "reason": "All requirements are covered." if accepted else "Destination relation was lost.",
        "checks": [
            {"subtask_id": "GRASP", "preserved": True, "reason": "Object and initial side retained."},
            {"subtask_id": "PLACE", "preserved": accepted, "reason": "Destination audited."},
        ],
    }


def test_menu_has_an_independent_audit_and_only_reuses_approved_cache(tmp_path):
    requests = []

    def respond(operation, content, schema):
        requests.append((operation, content, schema))
        if len(requests) == 1:
            return {"subtasks": [{"subtask_id": key, "instruction": value} for key, value in COMMANDS.items()]}
        assert MAIN in content[0]["text"]
        assert all(command in content[0]["text"] for command in COMMANDS.values())
        return audit()

    teacher = Teacher(tmp_path, model=MODEL, request=respond, v3_horizon=10)
    assert teacher.build_menu(MAIN) == MENU
    assert teacher.build_menu(MAIN) == MENU
    assert [operation for operation, _, _ in requests] == ["menu", "menu"]
    assert requests[0][2] != requests[1][2]
    assert len(list(teacher.menu_dir.glob("*.json"))) == 1


@pytest.mark.parametrize("rejection", [audit(False), {**audit(), "checks": audit()["checks"][:1]}])
def test_lossy_or_incomplete_audit_cannot_freeze_menu(tmp_path, rejection):
    commands = {**COMMANDS, "PLACE": "Put the small red cup in front of the tall yellow box."}
    responses = iter([
        {"subtasks": [{"subtask_id": key, "instruction": value} for key, value in commands.items()]},
        rejection,
    ])
    teacher = Teacher(tmp_path, model=MODEL, request=lambda *args: next(responses), v3_horizon=10)

    with pytest.raises(ValueError, match="审核"):
        teacher.build_menu(MAIN)
    assert not list(teacher.menu_dir.glob("*.json"))
    assert len(list((teacher.menu_dir / "rejected").glob("*.json"))) == 1


def event(start, end, **changes):
    return {
        "subtask_id": "GRASP",
        "start_frame": start,
        "evidence_frame": end,
        "evidence": "Continuous approach and grasp followed by a stable lift of the specified cup.",
        **changes,
    }


def test_complete_successful_segment_keeps_visual_evidence_and_control_coordinates(tmp_path):
    def respond(operation, content, schema):
        assert operation == "annotate"
        assert "连续" in content[0]["text"]
        assert "10" in content[0]["text"]
        assert [part["text"] for part in content[1::2]] == [
            "frame_id=0, control_step=0", "frame_id=1, control_step=5", "frame_id=2, control_step=10",
        ]
        return {"events": [event(0, 2)]}

    teacher = Teacher(tmp_path, model=MODEL, request=respond, v3_horizon=10)
    assert teacher.annotate([(0, 0, OBS), (1, 5, OBS), (2, 10, OBS)], MAIN, MENU) == {
        "events": [event(0, 2)],
    }


@pytest.mark.parametrize("events", [[event(0, 1)], [event(0, 2, evidence="")], [event(0, 2), event(1, 3)]])
def test_short_or_ambiguous_segments_are_rejected(tmp_path, events):
    teacher = Teacher(tmp_path, model=MODEL, request=lambda *args: {"events": events}, v3_horizon=10)
    with pytest.raises(ValueError):
        teacher.annotate([(i, 5 * i, OBS) for i in range(4)], MAIN, MENU)


@pytest.mark.parametrize("frames", [[(0, 0, OBS), (2, 10, OBS)], [(0, 0, OBS), (1, 0, OBS)]])
def test_annotation_refuses_discontinuous_frame_numbers_before_api(tmp_path, frames):
    teacher = Teacher(tmp_path, model=MODEL, request=lambda *args: pytest.fail("unexpected API call"), v3_horizon=10)
    with pytest.raises(ValueError):
        teacher.annotate(frames, MAIN, MENU)


def test_relay_routes_astra_62_responses_and_retains_luna(monkeypatch):
    monkeypatch.setenv("RSI_TEACHER_MODEL", MODEL)
    assert relay.configured_model() == MODEL
    relay.validate_payload({
        "operation": "menu", "model": MODEL, "schema": {}, "content": [{"type": "input_text", "text": "audit"}],
    })
    assert relay.DECISION_BACKEND == {"api": "/v1/decisions", "model": "gpt-6-luna"}


@pytest.mark.parametrize("error", [BudgetError("budget"), TimeoutError("lost")])
def test_v3_decision_halts_for_relay_failure_while_legacy_falls_back(tmp_path, error):
    def fail(*args):
        raise error

    new = Teacher(tmp_path / "v3", model=MODEL, request=fail, v3_horizon=10)
    legacy = Teacher(tmp_path / "legacy", model=MODEL, request=fail)
    with pytest.raises(type(error)):
        new.decision(OBS, MAIN, "MAIN", MENU, episode_id=0, step=25)
    assert legacy.decision(OBS, MAIN, "MAIN", MENU, episode_id=0, step=25) == "MAIN"


def test_v3_decision_can_still_fall_back_on_unusable_model_output(tmp_path):
    teacher = Teacher(tmp_path, model=MODEL, request=lambda *args: {"subtask_id": "UNKNOWN"}, v3_horizon=10)
    assert teacher.decision(OBS, MAIN, "MAIN", MENU, episode_id=0, step=25) == "MAIN"


@pytest.mark.parametrize("heartbeat", [
    {"transport": "poll"},
    {"model": "gpt-6-astra"},
    {"decision_backend": {"api": "/v1/responses", "model": "gpt-6-luna"}},
    {"time": 1},
])
def test_v3_queue_rejects_inactive_or_wrong_relay_before_enqueuing(tmp_path, monkeypatch, heartbeat):
    monkeypatch.setattr(relay, "QUEUE", tmp_path)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(tmp_path))
    monkeypatch.setenv("RSI_TEACHER_MODEL", MODEL)
    monkeypatch.setattr(relay, "HEARTBEAT_GRACE", 0, raising=False)
    monkeypatch.setattr(relay, "TTL", 0)
    relay.write_json(tmp_path / "heartbeat.json", {
        "transport": "stream", "model": MODEL, "decision_backend": relay.DECISION_BACKEND, "time": time.time(),
        **heartbeat,
    })
    teacher = Teacher(tmp_path, model=MODEL, v3_horizon=10)
    with pytest.raises(ConnectionError):
        teacher.decision(OBS, MAIN, "MAIN", MENU, episode_id=0, step=25)
    assert not (tmp_path / "requests").exists()


def test_v3_decision_rejects_tampered_cached_relay_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "QUEUE", tmp_path)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(tmp_path))
    monkeypatch.setenv("RSI_TEACHER_MODEL", MODEL)
    content = [{"type": "input_text", "text": "test"}]
    payload = {"operation": "decision", "content": content, "schema": MENU, **relay.DECISION_BACKEND}
    identity = relay.digest(payload)
    relay.write_json(tmp_path / "responses" / (identity + ".json"), {"id": "0" * 64, "value": {"subtask_id": "MAIN"}})
    teacher = Teacher(tmp_path, model=MODEL, v3_horizon=10)
    with pytest.raises(ConnectionError):
        teacher.request("decision", content, MENU)


@pytest.mark.parametrize("terminal", ["accepted", "paused", "stopped"])
def test_v3_decision_uses_live_queue_and_honors_terminal_relay_state(tmp_path, monkeypatch, terminal):
    monkeypatch.setattr(relay, "QUEUE", tmp_path)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(tmp_path))
    monkeypatch.setenv("RSI_TEACHER_MODEL", MODEL)
    relay.write_json(tmp_path / "heartbeat.json", {
        "transport": "stream", "model": MODEL, "decision_backend": relay.DECISION_BACKEND, "time": time.time(),
    })

    def respond(_):
        request, = (tmp_path / "requests").glob("*.json.gz")
        identity = request.name.removesuffix(".json.gz")
        envelope = relay.decode_envelope(request.read_bytes())
        assert envelope["payload"]["model"] == "gpt-6-luna"
        assert envelope["payload"]["api"] == "/v1/decisions"
        if terminal == "accepted":
            reply = {"id": identity, "value": {"subtask_id": "GRASP"}, **relay.DECISION_BACKEND}
            relay.write_json(tmp_path / "responses" / (identity + ".json"), reply)
        elif terminal == "paused":
            relay.write_json(tmp_path / "paused.json", {"error": "unreconciled"})
        else:
            (tmp_path / "stop").touch()

    monkeypatch.setattr(relay.time, "sleep", respond)
    teacher = Teacher(tmp_path, model=MODEL, v3_horizon=10)
    arguments = {"episode_id": 0, "step": 25}
    if terminal == "accepted":
        assert teacher.decision(OBS, MAIN, "MAIN", MENU, **arguments) == "GRASP"
    else:
        with pytest.raises(BudgetError if terminal == "paused" else ConnectionError):
            teacher.decision(OBS, MAIN, "MAIN", MENU, **arguments)
