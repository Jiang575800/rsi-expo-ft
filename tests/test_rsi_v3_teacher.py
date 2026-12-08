import json
import time

import numpy as np
import pytest

import expo_ft.subtasks.teacher as teacher_module
from expo_ft.subtasks import Teacher, relay
from expo_ft.subtasks.budget import BudgetError
from expo_ft.subtasks.teacher import AstraInputCountError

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


def test_menu_generation_reads_the_prompt_file(tmp_path, monkeypatch):
    prompts = tmp_path / "teacher_prompts.toml"
    prompts.write_text(
        '[menu]\nreviewed = "自定义菜单提示 {menu_contract}。"\nv4_decomposition = "自定义分解要求。"\n'
        '[menu_audit]\nbase = "自定义审核提示 {menu_contract}。"\nv4 = "自定义第四版审核要求。"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(teacher_module, "_PROMPTS_PATH", prompts, raising=False)
    sent = []

    def respond(operation, content, schema):
        sent.append(content[0]["text"])
        return candidate(COMMANDS) if len(sent) == 1 else audit()

    teacher = Teacher(tmp_path, model=MODEL, request=respond, v4_menu=True)
    assert teacher.build_menu(MAIN) == MENU
    assert sent[0] == f'自定义菜单提示 rsi-v4-menu-2。\n自定义分解要求。\n{{"main": "{MAIN}"}}'
    assert sent[1].startswith("自定义审核提示 rsi-v4-menu-2。\n自定义第四版审核要求。\n")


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


@pytest.mark.parametrize("first_commands", [
    {"ALL": "Close the top drawer of the cabinet and put the black bowl on top of it."},
    {"CLOSE": "Close the top drawer of the cabinet.",
     "ALL": "Close the top drawer of the cabinet and put the black bowl on top of it."},
])
def test_v4_revises_main_restating_menu_even_if_the_model_approves(tmp_path, first_commands):
    main = "close the top drawer of the cabinet and put the black bowl on top of it"
    expected = {
        "CLOSE": "close the top drawer of the cabinet",
        "PUT": "put the black bowl on top of the cabinet",
    }

    def approve(commands):
        return dict(complete=True, reason="Verified separate action stages.", checks=[
            dict(subtask_id=key, preserved=True, reason="Verified the stage.") for key in commands
        ])

    calls = []
    replies = iter([candidate(first_commands), approve(first_commands), candidate(expected), approve(expected)])

    def respond(operation, content, schema):
        calls.append(content[0]["text"])
        return next(replies)

    # Previously approved verbose menus must be regenerated with the new prompt.
    previous = {
        "ALIGN": "Move the gripper into a pushing position in front of the cabinet's top drawer.",
        "PUSH": "From the aligned position, push the cabinet's top drawer inward until the front is flush.",
    }
    teacher_dir = tmp_path / "teacher" / "menus"
    old_menu = {"MAIN": main, **previous}
    for contract in ("rsi-v3-menu-1", "rsi-v4-menu-1"):
        old_key = relay.digest([contract, MODEL, main])
        relay.write_json(teacher_dir / (old_key + ".json"), dict(
            contract=contract, model=MODEL, menu=old_menu, version=relay.digest(old_menu),
            subtask_order=list(previous), audit=approve(previous),
        ))
    teacher = Teacher(tmp_path, model=MODEL, v4_menu=True, request=respond)
    assert teacher.build_menu(main) == {"MAIN": main, **expected}
    assert teacher.build_menu(main) == {"MAIN": main, **expected}
    assert len(calls) == 4
    assert "至少两" in calls[0] and "可见" in calls[0]
    assert "同义" in calls[1] and "中间状态" in calls[1]
    assert "本地校验" in calls[2]
    for prompt in (calls[0], calls[2]):
        assert "原样传给 π₀.₅" in prompt and "LIBERO 风格" in prompt
        assert "起始条件和详细视觉判据" in prompt
        assert expected["CLOSE"] in prompt and expected["PUT"] in prompt
        assert "move the gripper" not in prompt
    for prompt in (calls[1], calls[3]):
        assert "短动作句" in prompt and "可见终点" in prompt
    trace = menu_trace(teacher)
    assert trace["attempts"][0]["outcome"] == "semantic_rejection"
    assert trace["attempts"][1]["phase"] == "revision"


@pytest.mark.parametrize("approved", [True, False])
def test_v4_reviews_an_operator_menu_without_generating_replacement(tmp_path, approved):
    calls = []

    def respond(operation, content, schema):
        calls.append(content[0]["text"])
        return audit(approved)

    teacher = Teacher(tmp_path, model=MODEL, v4_menu=True, request=respond)
    fixed = candidate(COMMANDS)
    if approved:
        assert list(teacher.build_menu(MAIN, fixed_candidate=fixed).items()) == list(MENU.items())
        with pytest.raises(ValueError, match="指定"):
            teacher.build_menu(MAIN, fixed_candidate=candidate(dict(reversed(list(COMMANDS.items())))))
    else:
        with pytest.raises(ValueError, match="指定"):
            teacher.build_menu(MAIN, fixed_candidate=fixed)
        assert not list(teacher.menu_dir.glob("*.json"))
    assert len(calls) == 1
    assert "独立审核" in calls[0] and all(command in calls[0] for command in COMMANDS.values())


LOSSY = {**COMMANDS, "PLACE": "Put the small red cup in front of the tall yellow box."}
INCOMPLETE = {**audit(), "checks": audit()["checks"][:1]}


def candidate(commands):
    return {"subtasks": [{"subtask_id": key, "instruction": value} for key, value in commands.items()]}


def menu_trace(teacher):
    trace, = (teacher.menu_dir / "audits").glob("*.json")
    return json.loads(trace.read_text())


@pytest.mark.parametrize("first_audit", [audit(False), INCOMPLETE])
def test_menu_audit_retries_once_with_feedback_and_freezes_the_approved_candidate(tmp_path, first_audit):
    semantic_rejection = first_audit == audit(False)
    original = candidate(LOSSY if semantic_rejection else COMMANDS)
    replies = iter([original, first_audit, *([candidate(COMMANDS)] if semantic_rejection else []), audit()])
    requests = []

    def respond(operation, content, schema):
        requests.append((operation, content[0]["text"], schema))
        return next(replies)

    teacher = Teacher(tmp_path, model=MODEL, request=respond, v3_horizon=10)
    assert teacher.build_menu(MAIN) == MENU
    assert teacher.build_menu(MAIN) == MENU
    assert [request[0] for request in requests] == ["menu"] * (4 if semantic_rejection else 3)
    assert requests[1][1] != requests[-1][1]
    assert all(command in requests[-1][1] for command in COMMANDS.values())
    if semantic_rejection:
        assert LOSSY["PLACE"] in requests[2][1]
        assert first_audit["reason"] in requests[2][1]
    else:
        assert '"missing_subtask_ids": ["PLACE"]' in requests[-1][1]
    trace = menu_trace(teacher)
    assert trace["status"] == "approved"
    assert trace["attempts"][0]["candidate"] == original
    assert trace["attempts"][0]["audit"] == first_audit
    assert trace["attempts"][1]["audit"] == audit()


@pytest.mark.parametrize("mixed", [
    {**INCOMPLETE, "complete": False, "reason": "Destination relation was lost."},
    {**INCOMPLETE, "checks": [{**INCOMPLETE["checks"][0], "preserved": False, "reason": "Wrong initial side."}]},
])
def test_omission_with_explicit_semantic_objection_triggers_revision(tmp_path, mixed):
    requests = []
    replies = iter([candidate(LOSSY), mixed, candidate(COMMANDS), audit()])

    def submit(operation, content, schema):
        requests.append(content[0]["text"])
        return next(replies)

    teacher = Teacher(tmp_path, model=MODEL, request=submit, v3_horizon=10)
    assert teacher.build_menu(MAIN) == MENU
    assert len(requests) == 4
    assert "修订" in requests[2]
    assert '"missing_subtask_ids": ["PLACE"]' in requests[2]
    assert menu_trace(teacher)["attempts"][0]["outcome"] == "semantic_rejection"


@pytest.mark.parametrize("first_audit", [audit(False), INCOMPLETE])
def test_second_failed_audit_is_terminal_even_after_reopening_teacher(tmp_path, first_audit):
    semantic_rejection = first_audit == audit(False)
    initial = candidate(LOSSY)
    responses = iter([initial, first_audit, *([initial] if semantic_rejection else []), first_audit])
    teacher = Teacher(tmp_path, model=MODEL, request=lambda *args: next(responses), v3_horizon=10)

    with pytest.raises(ValueError, match="审核"):
        teacher.build_menu(MAIN)
    assert not list(teacher.menu_dir.glob("*.json"))
    trace = menu_trace(teacher)
    assert trace["status"] == "rejected"
    assert len(trace["attempts"]) == 2
    assert all(attempt["audit"] == first_audit for attempt in trace["attempts"])

    reopened = Teacher(tmp_path, model=MODEL, request=lambda *args: pytest.fail("third attempt"), v3_horizon=10)
    with pytest.raises(ValueError, match="审核"):
        reopened.build_menu(MAIN)


@pytest.mark.parametrize("error", [BudgetError("budget"), TimeoutError("relay"), AstraInputCountError("count")])
def test_failed_api_call_does_not_trigger_menu_audit_retry(tmp_path, error):
    calls = []

    def respond(operation, content, schema):
        calls.append(operation)
        if len(calls) == 1:
            return candidate(COMMANDS)
        raise error

    teacher = Teacher(tmp_path, model=MODEL, request=respond, v3_horizon=10)
    with pytest.raises(type(error)):
        teacher.build_menu(MAIN)
    assert calls == ["menu", "menu"]
    trace = menu_trace(teacher)
    assert trace["status"] == "blocked"
    assert trace["attempts"][0]["candidate"] == candidate(COMMANDS)


def test_menu_retry_can_resume_a_previous_archived_rejection(tmp_path):
    responses = iter([candidate(COMMANDS), audit()])
    teacher = Teacher(tmp_path, model=MODEL, request=lambda *args: next(responses), v3_horizon=10)
    previous_menu = {"MAIN": MAIN, **LOSSY}
    previous = {
        "main_command": MAIN, "menu": previous_menu, "model": MODEL, "version": relay.digest(previous_menu),
        "contract": "rsi-v3-menu-1", "subtask_order": [*LOSSY], "audit": audit(False),
    }
    archived = teacher.menu_dir / "rejected" / (relay.digest(previous) + ".json")
    relay.write_json(archived, previous)
    assert teacher.build_menu(MAIN) == MENU
    assert json.loads(archived.read_text()) == previous
    assert menu_trace(teacher)["attempts"][0]["audit"] == audit(False)


def test_repeated_old_rejections_use_a_reproducible_archive_choice(tmp_path):
    responses = iter([candidate(COMMANDS), audit()])
    teacher = Teacher(tmp_path, model=MODEL, request=lambda *args: next(responses), v3_horizon=10)
    archives = {}
    for suffix in ("first", "second"):
        menu = {"MAIN": MAIN, **LOSSY, "PLACE": LOSSY["PLACE"] + f" ({suffix})"}
        previous = {
            "main_command": MAIN, "menu": menu, "model": MODEL, "version": relay.digest(menu),
            "contract": "rsi-v3-menu-1", "subtask_order": list(LOSSY), "audit": audit(False),
        }
        archive = relay.digest(previous) + ".json"
        relay.write_json(teacher.menu_dir / "rejected" / archive, previous)
        archives[archive] = menu
    assert teacher.build_menu(MAIN) == MENU
    chosen = min(archives)
    attempt = menu_trace(teacher)["attempts"][0]
    assert attempt["archive"] == chosen
    assert attempt["candidate"] == candidate({k: v for k, v in archives[chosen].items() if k != "MAIN"})


def test_old_approved_menu_cache_can_be_reused_without_new_model_calls(tmp_path):
    teacher = Teacher(tmp_path, model=MODEL, request=lambda *args: pytest.fail("unused"), v3_horizon=10)
    cache = teacher.menu_dir / (relay.digest(["rsi-v3-menu-1", MODEL, MAIN]) + ".json")
    relay.write_json(cache, {
        "main_command": MAIN, "menu": MENU, "model": MODEL, "version": relay.digest(MENU),
        "contract": "rsi-v3-menu-1", "subtask_order": list(COMMANDS), "audit": audit(),
    })
    assert teacher.build_menu(MAIN) == MENU


def test_explicit_queue_resume_reuses_the_same_pending_revision_request(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(tmp_path / "queue"))
    monkeypatch.setenv("RSI_TEACHER_MODEL", MODEL)
    requests = []
    replies = [candidate(LOSSY), audit(False), None, candidate(COMMANDS), audit()]

    def submit(operation, content, schema, *, require_live):
        assert operation == "menu" and require_live
        requests.append(relay.digest([operation, content, schema]))
        reply = replies.pop(0)
        if reply is None:
            raise TimeoutError("relay")
        return reply

    monkeypatch.setattr(relay, "queue_request", submit)
    teacher = Teacher(tmp_path, model=MODEL, v3_horizon=10)
    with pytest.raises(TimeoutError):
        teacher.build_menu(MAIN)
    assert len(requests) == 3
    assert menu_trace(teacher)["status"] == "blocked"
    reopened = Teacher(tmp_path, model=MODEL, v3_horizon=10)
    assert reopened.build_menu(MAIN) == MENU
    assert not replies
    assert requests[2] == requests[3]
    assert len(set(requests)) == 4
    assert menu_trace(reopened)["status"] == "approved"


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
