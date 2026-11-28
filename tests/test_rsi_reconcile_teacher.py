import gzip
import json
import os
import time
from types import SimpleNamespace

import pytest

from expo_ft.subtasks._storage import digest, read_json, write_json
from expo_ft.subtasks.budget import Budget, BudgetError
from scripts.libero_pro import reconcile_teacher as fix


@pytest.fixture
def case(tmp_path, monkeypatch, request):
    budget = Budget.initialize(tmp_path / "budget")
    journal = tmp_path / "budget.requests"
    queue = tmp_path / "queue"
    payload = {"operation": "decision", "content": [{"type": "input_text", "text": "示例"}], "schema": {},
               **getattr(request, "param", {})}
    identity = digest(payload)
    reply = {"id": identity, "error": "unreconciled"}
    write_json(journal / (identity + ".attempt.json"), {"id": identity, "time": time.time() - 2})
    reservation = budget.reserve(1000, operation="decision")
    write_json(journal / (identity + ".result.json"), reply)
    local_result = journal / (identity + ".result.json")
    # 文件时间允许低于系统时钟的写入精度。
    os.utime(local_result, (time.time() + 1, time.time() + 1))
    write_json(queue / "responses" / (identity + ".json"), reply)
    marker = {"cause_id": identity, "error": "unreconciled", "time": time.time()}
    write_json(queue / "paused.json", marker)
    request = queue / "requests" / (identity + ".json.gz")
    request.parent.mkdir()
    request.write_bytes(gzip.compress(json.dumps({"payload": payload, "expires": 0}).encode()))
    # remote() 的实际 Python 代码也经运行，无任何付费模型或远端写入。
    monkeypatch.setattr(fix.relay, "QUEUE", queue)

    def remote(code, *args):
        import subprocess
        import sys
        run = subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError("远端核对失败")
        return run.stdout.strip()

    monkeypatch.setattr(fix.local_teacher, "remote", remote)
    return SimpleNamespace(queue=queue, journal=journal, budget=budget, identity=identity, reply=reply,
                           reservation=reservation, request=request, payload=payload, marker=marker, remote=remote)


def run(c):
    return fix.reconcile(c.budget.path, c.reservation, c.identity)


@pytest.mark.parametrize("case", [{}, {"model": "gpt-6-astra"},
                                  {"model": "gpt-6-luna", "api": "/v1/decisions"}], indirect=True)
def test_archive_and_repeat_without_new_charge(case):
    c = case
    original = (c.queue / "paused.json").read_bytes()
    result = run(c)
    assert result["bound_microusd"] == 1000
    assert c.budget.status()["spent_microusd"] == 1000
    assert not (c.queue / "paused.json").exists()
    assert (c.queue / "accounted-at-bound" / (c.identity + ".json")).read_bytes() == original
    assert read_json(c.journal / (c.identity + ".result.json")) == c.reply
    assert read_json(c.queue / "responses" / (c.identity + ".json")) == c.reply
    before = c.budget.path.read_bytes()
    other = {"cause_id": "a" * 64, "error": "exhausted", "time": time.time()}
    write_json(c.queue / "paused.json", other)
    run(c)
    assert c.budget.path.read_bytes() == before
    assert read_json(c.queue / "paused.json") == other


@pytest.mark.parametrize("fault", ["reserve", "time", "other-local-uncertain", "local-result", "operation",
                                  "remote-payload", "held", "remote-result", "other-remote-uncertain",
                                  "remote-marker", "other-pending", "orphan-archive"])
def test_refuses_ambiguous_or_changed_evidence(case, fault):
    c = case
    other = "a" * 64
    if fault == "reserve":
        c.budget.reserve(100, operation="menu")
    elif fault == "time":
        write_json(c.journal / (c.identity + ".attempt.json"), {"id": c.identity, "time": time.time()+10})
    elif fault == "other-local-uncertain":
        write_json(c.journal / (other + ".result.json"), {"id": other, "error": "unreconciled"})
    elif fault == "local-result":
        write_json(c.journal / (c.identity + ".result.json"), {"id": c.identity, "error": "invalid"})
    elif fault in ("operation", "remote-payload"):
        c.payload["operation"] = "annotate"
        c.request.write_bytes(gzip.compress(json.dumps({"expires": 0, "payload": c.payload}).encode()))
        if fault == "operation":
            identity = digest(c.payload)
            for file in [c.journal / (c.identity + ".attempt.json"), c.journal / (c.identity + ".result.json"),
                         c.queue / "responses" / (c.identity + ".json")]:
                v = read_json(file)
                v["id"] = identity
                file.rename(file.with_name(file.name.replace(c.identity, identity)))
                write_json(file.with_name(file.name.replace(c.identity, identity)), v)
            c.request.rename(c.request.with_name(identity + ".json.gz"))
            write_json(c.queue / "paused.json", {**c.marker, "cause_id": identity})
            c.identity = identity
    elif fault == "held":
        (c.queue / "held").mkdir()
        (c.queue / "held" / (other + ".json.gz")).touch()
    elif fault == "remote-result":
        write_json(c.queue / "responses" / (c.identity + ".json"), {"id": c.identity, "value": {}})
    elif fault == "other-remote-uncertain":
        write_json(c.queue / "responses" / (other + ".json"), {"id": other, "error": "unreconciled"})
    elif fault == "remote-marker":
        write_json(c.queue / "paused.json", {**c.marker, "error": "budget"})
    elif fault == "other-pending":
        (c.queue / "requests" / (other + ".json.gz")).touch()
    elif fault == "orphan-archive":
        (c.queue / "accounted-at-bound").mkdir()
        (c.queue / "paused.json").rename(c.queue / "accounted-at-bound" / (c.identity + ".json"))
    before = c.budget.path.read_bytes()
    with pytest.raises((RuntimeError, ValueError)):
        run(c)
    assert c.budget.path.read_bytes() == before


def test_retry_after_append_preserves_racing_pause(case, monkeypatch):
    c = case
    original = c.queue / "paused.json"
    other = {**c.marker, "time": c.marker["time"] + 1}
    # 在本机追加后、第二次远端 CAS 之前同一 cause 的 marker 被另一轮替换。
    def race(code, *args):
        if c.budget.status()["settled"]:
            write_json(original, other)
        return c.remote(code, *args)
    monkeypatch.setattr(fix.local_teacher, "remote", race)
    with pytest.raises(RuntimeError):
        run(c)
    assert c.budget.status()["spent_microusd"] == 1000 and read_json(original) == other
    journal = c.budget.path.read_bytes()
    monkeypatch.setattr(fix.local_teacher, "remote", c.remote)
    run(c)
    assert not original.exists() and c.budget.path.read_bytes() == journal


def test_old_consumer_can_repause_the_same_request(case):
    c = case
    run(c)
    archive = c.queue / "accounted-at-bound" / (c.identity + ".json")
    original = archive.read_bytes()
    repeated = {**c.marker, "time": c.marker["time"] + 10}
    write_json(c.queue / "paused.json", repeated)
    run(c)
    assert archive.read_bytes() == original and not (c.queue / "paused.json").exists()
    assert [read_json(p) for p in archive.parent.glob("*.repause-*.json")] == [repeated]
    assert c.budget.status()["settled"] == 1


def test_rejects_overlapping_local_attempts(case):
    c = case
    other = "a" * 64
    write_json(c.journal / (other + ".attempt.json"), {"id": other, "time": time.time()-5})
    write_json(c.journal / (other + ".result.json"), {"id": other, "value": {"subtask_id":"MAIN"}})
    with pytest.raises(ValueError, match="重叠"):
        run(c)
    assert c.budget.status()["settled"] == 0
