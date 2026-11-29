import gzip
import json
from pathlib import Path
import time

import pytest

from expo_ft.subtasks import relay
from expo_ft.subtasks._storage import digest
from expo_ft.subtasks.budget import Budget, BudgetError, BudgetExceeded


SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False, "required": []}
DECISIONS = {"api": "/v1/decisions", "model": "gpt-6-luna"}


def example():
    body = {"operation": "menu", "content": [{"type": "input_text", "text": "a"}], "schema": SCHEMA}
    return digest(body), {"expires": time.time() + 300, "payload": body}


def test_independent_experiment_queue_keeps_original_default(monkeypatch):
    from scripts.libero_pro import local_teacher, reconcile_teacher

    original = relay.QUEUE
    current = Path("/trisol/output/rsi-original40-1128/teacher-queue")
    monkeypatch.delenv("RSI_TEACHER_REMOTE_QUEUE", raising=False)
    assert relay.queue_directory() == original
    assert relay.queue_directory(current) == current
    with pytest.raises(ValueError):
        relay.queue_directory("/trisol/output/rsi-original40-1128/../../teacher-queue")
    monkeypatch.setenv("RSI_TEACHER_REMOTE_QUEUE", str(current))
    identity, envelope = example()
    blob = gzip.compress(json.dumps(envelope).encode())
    destinations = []

    def remote(code, *args):
        import base64

        if len(args) == 1:
            destinations.append(Path(json.loads(args[0])[0]))
            return "{}"
        destinations.append(Path(args[0]))
        if Path(args[0]).suffix == ".gz":
            return base64.b64encode(blob).decode()
        return "[]" if Path(args[0]) == current else ""

    monkeypatch.setattr(local_teacher, "remote", remote)
    assert local_teacher.pending() == []
    assert local_teacher.pull(identity, len(blob)) == envelope
    local_teacher.push(identity, {"id": identity, "error": "expired"})
    reconcile_teacher.remote_state(identity, set())
    assert destinations == [current, current / "requests" / (identity + ".json.gz"),
                            current / "responses" / (identity + ".json"), current]
    monkeypatch.delenv("RSI_TEACHER_REMOTE_QUEUE")
    assert relay.queue_directory() == original


def test_budget_heartbeat_identifies_shared_ledger_and_reports_pending_reservations(tmp_path, monkeypatch):
    from scripts.libero_pro import local_teacher

    budget = Budget.initialize(tmp_path / "budget")
    status = local_teacher.budget_heartbeat(budget)
    assert status["ledger_id"] != local_teacher.budget_heartbeat(Budget.initialize(tmp_path / "other"))["ledger_id"]
    assert status["limit_microusd"] == status["remaining_microusd"] == 10_000_000
    budget.reserve(37, operation="menu")
    current = local_teacher.budget_heartbeat(Budget(budget.path))
    assert current == dict(status, reserved_microusd=37, remaining_microusd=9_999_963)
    monkeypatch.setattr(relay, "QUEUE", tmp_path / "queue")
    monkeypatch.delenv("RSI_TEACHER_REMOTE_QUEUE", raising=False)
    import subprocess, sys
    monkeypatch.setattr(local_teacher, "remote", lambda code, *args: subprocess.check_output(
        [sys.executable, "-c", code, *map(str, args)], text=True))
    assert local_teacher.pending(current) == []
    heartbeat = json.loads((relay.QUEUE / "heartbeat.json").read_text())
    assert heartbeat["budget"] == current
    assert heartbeat.get("decision_backend") == DECISIONS


def test_cached_dispatch_and_crash(tmp_path):
    identity, envelope = example()
    budget = Budget.initialize(tmp_path / "fees")
    calls = []

    def api(*args):
        calls.append(args)
        return {"subtasks": []}

    first = relay.process_one(identity, envelope, tmp_path, api, budget)
    assert first == relay.process_one(identity, envelope, tmp_path, api, budget)
    assert len(calls) == 1
    (tmp_path / (identity + ".result.json")).unlink()
    assert relay.process_one(identity, envelope, tmp_path, api, budget)["error"] == "unreconciled"
    assert len(calls) == 1


def test_closed_ledger_and_expired_requests(tmp_path):
    identity, env = example()
    budget = Budget.initialize(tmp_path / "fees")
    budget.reserve(4, operation="decision")
    assert relay.process_one(identity, env, tmp_path, lambda *a: pytest.fail(), budget)["error"] == "budget"
    with pytest.raises(BudgetError):
        relay.unpack_response({"id": identity, "error": "budget"}, identity)
    with pytest.raises(BudgetExceeded):
        relay.unpack_response({"id": identity, "error": "exhausted"}, identity)
    env["expires"] = time.time() - 1
    assert relay.process_one(identity, env, tmp_path / "expired", lambda *a: pytest.fail(), budget)["error"] == "expired"


def test_queue_roundtrip_and_block_untrusted_urls(tmp_path, monkeypatch):
    identity, env = example()
    monkeypatch.setattr(relay, "QUEUE", tmp_path)
    monkeypatch.setenv("RSI_TEACHER_QUEUE",str(tmp_path))
    result = {"subtasks": []}
    def respond(_):
        req = tmp_path / "requests" / (identity + ".json.gz")
        assert json.loads(gzip.decompress(req.read_bytes()))["payload"] == env["payload"]
        relay.write_json(tmp_path / "responses" / (identity + ".json"), {"id": identity, "value": result})
    monkeypatch.setattr(relay.time, "sleep", respond)
    assert relay.queue_request(**env["payload"]) == result
    assert relay.queue_request(**env["payload"]) == result
    with pytest.raises(ValueError):
        relay.queue_request("decision", [{"type":"input_image","image_url":"https://example.org/"}],SCHEMA)
    with pytest.raises(ValueError):
        relay.queue_request("POST", [], SCHEMA)


def test_local_key_and_redacted_bohr_environment(monkeypatch):
    from scripts.libero_pro import local_teacher
    fake = "sk-" + "synthetic-test-value"
    monkeypatch.setenv("OPENAI_API_KEY", fake)
    monkeypatch.setenv("RSI_TEACHER_API_KEY", fake)
    assert not (local_teacher.KEYS & local_teacher.child_environment().keys())
    assert local_teacher.get_key("env") == fake
    assert not (local_teacher.KEYS & local_teacher.os.environ.keys())


def test_no_network_retry_after_uncertain_response(tmp_path):
    identity, envelope = example()
    budget = Budget.initialize(tmp_path / "fees")
    calls = []

    def lost(*_):
        calls.append(True)
        budget.reserve(250, operation="menu")
        raise TimeoutError

    a = relay.process_one(identity, envelope, tmp_path, lost, budget)
    assert a["error"] == "unreconciled"
    assert relay.process_one(identity, envelope, tmp_path, lost, budget) == a
    other, copy = example()
    copy["payload"]["content"][0]["text"] = "b"
    other = digest(copy["payload"])
    assert relay.process_one(other, copy, tmp_path, lost, budget)["error"] == "budget"
    assert len(calls) == 1


def test_remote_budget_gate_stops_new_gpu_files_and_preserves_cached_success(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "QUEUE", tmp_path)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(tmp_path))
    identity, env = example()
    waiting = tmp_path / "requests" / ("1" * 64 + ".json.gz")
    waiting.parent.mkdir()
    waiting.write_bytes(b"already queued")
    relay.write_json(tmp_path / "responses" / (identity + ".json"), {"id": identity, "error": "exhausted"})
    with pytest.raises(BudgetExceeded):
        relay.queue_request(**env["payload"])
    marker = relay.read_json(tmp_path / "paused.json")
    assert marker["cause_id"] == identity and marker["error"] == "exhausted"
    assert not waiting.exists()
    assert (tmp_path / "held" / waiting.name).read_bytes() == b"already queued"
    env["payload"]["content"][0]["text"] = "new request"
    with pytest.raises(BudgetExceeded):
        relay.queue_request(**env["payload"])
    assert not list((tmp_path / "requests").glob("*.json.gz"))
    other = digest(env["payload"])
    relay.write_json(tmp_path / "responses" / (other + ".json"), {"id": other, "value": {"subtasks": []}})
    assert relay.queue_request(**env["payload"]) == {"subtasks": []}


def test_archived_unknown_charge_is_not_retried_or_used_to_pause_other_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "QUEUE", tmp_path)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(tmp_path))
    identity, env = example()
    receipt = tmp_path / "responses" / (identity + ".json")
    original = {"id": identity, "error": "unreconciled"}
    relay.write_json(receipt, original)
    with pytest.raises(BudgetError):
        relay.queue_request(**env["payload"])
    pause = tmp_path / "paused.json"
    archive = tmp_path / "accounted-at-bound" / (identity + ".json")
    archive.parent.mkdir()
    pause.rename(archive)
    with pytest.raises(BudgetError):
        relay.queue_request(**env["payload"])
    assert not pause.exists()
    assert relay.read_json(receipt) == original
    assert not (tmp_path / "requests").exists()
    # 其他请求触发的真实暂停必须保留。
    other = {"cause_id": "a" * 64, "error": "exhausted", "time": 12}
    relay.write_json(pause, other)
    with pytest.raises(BudgetError):
        relay.queue_request(**env["payload"])
    assert relay.read_json(pause) == other


def test_astra_namespaces_receipts_and_rejects_legacy_payload(tmp_path, monkeypatch):
    legacy_id, legacy = example()
    model = "gpt-6-astra"
    monkeypatch.setenv("RSI_TEACHER_MODEL", model)
    monkeypatch.setattr(relay, "QUEUE", tmp_path)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(tmp_path))
    assert relay.configured_model() == model
    body = dict(legacy["payload"], model=model)
    identity = digest(body)
    assert identity != legacy_id
    relay.write_json(tmp_path/"responses"/(legacy_id+".json"), {"id": legacy_id, "value": {"old": True}})
    relay.write_json(tmp_path/"responses"/(identity+".json"), {"id": identity, "value": {"astra": True}})
    assert relay.queue_request(**legacy["payload"]) == {"astra": True}
    budget = Budget.initialize(tmp_path/"budget")
    with pytest.raises(ValueError):
        relay.process_one(legacy_id, legacy, tmp_path/"receipts", lambda *_: pytest.fail(), budget)
    assert not (tmp_path/"receipts"/(legacy_id+".attempt.json")).exists()
    envelope = dict(legacy, payload=body)
    answer = relay.process_one(identity, envelope, tmp_path/"receipts", lambda *_: {"ok": True}, budget)
    assert answer == {"id": identity, "value": {"ok": True}}
    monkeypatch.delenv("RSI_TEACHER_MODEL")
    with pytest.raises(ValueError):
        relay.process_one(identity, envelope, tmp_path/"receipts", lambda *_: pytest.fail(), budget)


def test_free_count_failure_and_uncertain_billed_response_are_distinct(tmp_path, monkeypatch):
    from expo_ft.subtasks.teacher import AstraInputCountError

    monkeypatch.setenv("RSI_TEACHER_MODEL", "gpt-6-astra")
    _, env = example()
    env["payload"]["model"] = "gpt-6-astra"
    identifier = digest(env["payload"])
    budget = Budget.initialize(tmp_path/"budget")

    def no_count(*args):
        raise AstraInputCountError("计数不可用")

    assert relay.process_one(identifier, env, tmp_path/"free", no_count, budget)["error"] == "input_count"
    assert budget.status()["reservations"] == 0

    def paid_unknown(*args):
        budget.reserve(200, operation="menu")
        raise BudgetError("无法确认生成层级")

    assert relay.process_one(identifier, env, tmp_path/"paid", paid_unknown, budget)["error"] == "unreconciled"
    assert budget.status()["reserved_microusd"] == 200


@pytest.mark.parametrize("generative_model", ["gpt-5.4-mini-2026-03-17", "gpt-6-astra"])
def test_decisions_roundtrip_separates_api_receipts(tmp_path, monkeypatch, generative_model):
    monkeypatch.setenv("RSI_TEACHER_MODEL", generative_model)
    monkeypatch.setattr(relay, "QUEUE", tmp_path)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(tmp_path))
    _, sample = example()
    inputs = dict(sample["payload"], operation="decision", schema={"MAIN": "move both cups", "CUP": "place cup"})
    old = dict(inputs, model=generative_model) if generative_model == "gpt-6-astra" else inputs
    old_id = digest(old)
    expected = {**inputs, **DECISIONS}
    identity = digest(expected)
    reply = tmp_path / "responses" / (identity + ".json")
    journal = tmp_path / "journal"
    budget = Budget.initialize(tmp_path / "budget")
    relay.write_json(tmp_path / "responses" / (old_id + ".json"),
                     {"id": old_id, "value": {"subtask_id": "OLD"}})
    calls = []

    def dispatch(operation, content, schema):
        calls.append(operation)
        assert schema == inputs["schema"] and content == inputs["content"]
        return {"subtask_id": "MAIN"}

    def deliver(_):
        envelope = relay.decode_envelope((tmp_path / "requests" / (identity + ".json.gz")).read_bytes())
        assert envelope["payload"] == expected
        receipt = relay.process_one(identity, envelope, journal, dispatch, budget)
        assert receipt == {"id": identity, "value": {"subtask_id": "MAIN"}, **DECISIONS}
        relay.write_json(reply, receipt)

    monkeypatch.setattr(relay.time, "sleep", deliver)
    assert relay.queue_request(**inputs) == {"subtask_id": "MAIN"}
    assert relay.queue_request(**inputs) == {"subtask_id": "MAIN"}
    assert calls == ["decision"]
    for marker in ({}, {"api": "/v1/responses", "model": generative_model}):
        relay.write_json(reply, {"id": identity, "value": {"subtask_id": "OLD"}, **marker})
        with pytest.raises(ValueError):
            relay.queue_request(**inputs)


@pytest.mark.parametrize("old_model", [{}, {"model": "gpt-6-astra"}])
def test_legacy_decision_envelopes_never_dispatch(tmp_path, monkeypatch, old_model):
    monkeypatch.setenv("RSI_TEACHER_MODEL", old_model.get("model", "gpt-5.4-mini-2026-03-17"))
    _, envelope = example()
    payload = dict(envelope["payload"], operation="decision", **old_model)
    journal = tmp_path / "journal"
    with pytest.raises(ValueError):
        relay.process_one(digest(payload), dict(envelope, payload=payload), journal,
                          lambda *_: pytest.fail("旧 decision 被派发"), Budget.initialize(tmp_path / "budget"))
    assert not list(journal.glob("*.attempt.json"))


def test_local_server_routes_decision_with_direct_dispatch(tmp_path, monkeypatch):
    from scripts.libero_pro import local_teacher

    budget = Budget.initialize(tmp_path / "budget")
    monkeypatch.setenv("RSI_TEACHER_BUDGET", str(budget.path))
    monkeypatch.delenv("RSI_TEACHER_QUEUE", raising=False)
    _, envelope = example()
    payload = dict(envelope["payload"], operation="decision", **DECISIONS)
    identity = digest(payload)
    jobs = iter([[(time.time(), identity, 100)], None])
    monkeypatch.setattr(local_teacher, "pending", lambda _: next(jobs))
    monkeypatch.setattr(local_teacher, "pull", lambda *_: dict(envelope, payload=payload))
    replies = []
    monkeypatch.setattr(local_teacher, "push", lambda _, reply: replies.append(reply))

    class LocalTeacher:
        def __init__(self, *args, **kwargs):
            self.budget = budget

        def request_api(self, operation, content, schema):
            assert operation == "decision"
            return {"subtask_id": "MAIN"}

    monkeypatch.setattr(local_teacher, "Teacher", LocalTeacher)
    journal = tmp_path / "process"
    local_teacher.serve(journal, "unused")
    assert replies == [{"id": identity, "value": {"subtask_id": "MAIN"}, **DECISIONS}]
    assert relay.read_json(journal / "ready.json").get("decision_backend") == DECISIONS


def test_accounted_decision_retry_pins_one_new_digest_for_concurrent_callers(tmp_path, monkeypatch):
    import concurrent.futures

    monkeypatch.setattr(relay, "QUEUE", tmp_path)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(tmp_path))
    image = {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgoAAA=="}
    inputs = {"operation": "decision", "content": [{"type": "input_text", "text": "pick up the left bowl"}, image, image],
              "schema": {"MAIN": "place the bowl", "LEFT": "pick up the left bowl"}}
    original = {**inputs, **DECISIONS}
    original_id = digest(original)
    authorized = f"Request reference: {original_id}/retry-1"
    expected = {**original, "content": [*original["content"], {"type":"input_text", "text":authorized}]}
    retry_id = digest(expected)
    first = tmp_path / "responses" / (original_id + ".json")
    old_error = {"id": original_id, "error": "unreconciled"}
    relay.write_json(first, old_error)
    archived = tmp_path / "accounted-at-bound" / (original_id + ".json")
    relay.write_json(archived, {"cause_id":original_id, "error":"unreconciled", "time":time.time()-2})
    marker = tmp_path / "accounted-retries" / (original_id + ".json")
    monkeypatch.setenv("RSI_RETRY_ACCOUNTED_DECISION", "f" * 64)
    with pytest.raises(BudgetError):
        relay.queue_request(**inputs)
    assert not marker.exists()
    monkeypatch.setenv("RSI_RETRY_ACCOUNTED_DECISION", original_id)
    relay.write_json(tmp_path/"heartbeat.json", {"time":time.time()-200,"decision_backend":DECISIONS,
                                               "budget":{"reserved_microusd":0,"blocked":False,"remaining_microusd":1000000}})
    with pytest.raises(BudgetError, match="尚未恢复"):
        relay.queue_request(**inputs)
    assert not marker.exists()
    relay.write_json(tmp_path/"heartbeat.json", {"time":time.time(),"decision_backend":DECISIONS,
                                               "budget":{"reserved_microusd":0,"blocked":False,"remaining_microusd":1000000}})
    calls = []
    def send(operation, content, schema):
        calls.append((operation, content, schema))
        return {"subtask_id":"LEFT"}
    def worker():
        request = tmp_path/"requests"/(retry_id+".json.gz")
        for _ in range(300):
            if request.exists():
                break
            time.sleep(.01)
        env = relay.decode_envelope(request.read_bytes())
        assert env["payload"] == expected and env["payload"]["content"][:-1] == original["content"]
        receipt = relay.process_one(retry_id, env, tmp_path/"broker", send, Budget.initialize(tmp_path/"ledger"))
        relay.write_json(tmp_path/"responses"/(retry_id+".json"),receipt)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        work = pool.submit(worker)
        replies = [pool.submit(relay.queue_request, **inputs) for _ in range(4)]
        work.result(timeout=6)
        assert [future.result(timeout=6) for future in replies] == [{"subtask_id":"LEFT"}]*4
    assert calls == [("decision", expected["content"], inputs["schema"])]
    assert relay.read_json(marker) == {"operation":"decision","original":original_id,"retry":retry_id,"request_reference":authorized}
    assert relay.read_json(first) == old_error and archived.is_file()
    monkeypatch.setenv("RSI_RETRY_ACCOUNTED_DECISION", "f" * 64)
    assert relay.queue_request(**inputs) == {"subtask_id":"LEFT"} and len(calls) == 1
    monkeypatch.setenv("RSI_RETRY_ACCOUNTED_DECISION", original_id)
    # 恢复出的试次自身再次出现未知回执并结账，原输入也不能产生第三个摘要。
    new_error = {"id":retry_id,"error":"unreconciled"}
    relay.write_json(tmp_path/"responses"/(retry_id+".json"),new_error)
    relay.write_json(tmp_path/"accounted-at-bound"/(retry_id+".json"),{"cause_id":retry_id,"error":"unreconciled","time":time.time()})
    with pytest.raises(BudgetError):
        relay.queue_request(**inputs)
    assert sorted(p.name for p in (tmp_path/"requests").glob("*.gz")) == [retry_id+".json.gz"]


def test_opted_in_decision_keeps_historical_success_and_requires_matching_accounted_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "QUEUE", tmp_path)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(tmp_path))
    data = {"operation":"decision","content":[{"type":"input_text","text":"existing"}],
            "schema":{"MAIN":"task","PICK":"pick"}}
    key = digest({**data, **DECISIONS})
    monkeypatch.setenv("RSI_RETRY_ACCOUNTED_DECISION", key)
    orig = tmp_path/"responses"/(key+".json")
    relay.write_json(orig, {"id":key,"value":{"subtask_id":"MAIN"},**DECISIONS})
    assert relay.queue_request(**data) == {"subtask_id":"MAIN"}
    relay.write_json(orig, {"id":key,"error":"unreconciled"})
    relay.write_json(tmp_path/"accounted-at-bound"/(key+".json"),
                     {"cause_id":"0"*64,"error":"unreconciled","time":time.time()})
    with pytest.raises(BudgetError):
        relay.queue_request(**data)
    assert (tmp_path/"paused.json").is_file() and not (tmp_path/"requests").exists()
