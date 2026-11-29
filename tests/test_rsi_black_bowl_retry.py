"""校验正式云端限定于提交前断线的恢复，以及原始失败证据的留存。"""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import pytest

from expo_ft.subtasks import teacher
from expo_ft.subtasks.budget import BudgetError
from scripts.black_bowl_v2 import resilient_train as recovery


def healthy(root):
    queue = root / "teacher-queue"
    (root / "ledger.sha256").write_text("abc")
    h = {"time": teacher.time.time(), "model": "gpt-6.2-astra",
         "decision_backend": {"api": "/v1/decisions", "model": "gpt-6-luna"},
         "budget": {"remaining_microusd": 1000000, "limit_microusd": 10000000,
                    "reserved_microusd": 0, "blocked": False, "ledger_id": "abc"}}
    recovery.write(queue / "heartbeat.json", h)
    return queue, h


def test_disconnect_recovery_waits_before_queue_and_preserves_parent(tmp_path, monkeypatch):
    q, h = healthy(tmp_path)
    token = uuid.uuid4().hex
    monkeypatch.setenv("RSI_PRE_SUBMIT_ATTEMPT", token)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(q))
    monkeypatch.setenv("RSI_TEACHER_REMOTE_QUEUE", str(q))
    t = teacher.Teacher(tmp_path/"runs"/"both", model="gpt-6.2-astra")
    h["time"] -= 180
    recovery.write(q / "heartbeat.json", h)
    with monkeypatch.context() as fast:
        ticks = iter([0.,121.])
        fast.setattr(teacher.time, "monotonic", lambda: next(ticks))
        with pytest.raises(ConnectionError):
            t._require_live_relay()
    run = tmp_path / "runs" / "both"
    assert recovery.marker(run, token) and not (q / "requests").exists()
    (run / "episodes.jsonl").write_text("evidence\n")
    history = tmp_path / "recovery" / "both"
    assert not recovery.preserve(run, history, token)
    assert not run.exists()
    assert (history / token / "original-run" / "episodes.jsonl").read_text() == "evidence\n"
    assert (q / "heartbeat.json").is_file()


def test_reconnection_waits_for_same_request_without_new_attempt(tmp_path, monkeypatch):
    q, h = healthy(tmp_path)
    token = uuid.uuid4().hex
    monkeypatch.setenv("RSI_PRE_SUBMIT_ATTEMPT", token)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(q))
    t = teacher.Teacher(tmp_path / "both", model="gpt-6.2-astra")
    (q / "heartbeat.json").unlink()
    monkeypatch.setattr(teacher.time, "sleep", lambda _: recovery.write(q / "heartbeat.json", h))
    t._require_live_relay()
    assert not recovery.marker(tmp_path / "both", token)


@pytest.mark.parametrize("cause", ["unknown_fee", "different_ledger", "budget", "paused", "backend"])
def test_risky_or_invalid_heartbeat_never_allows_retry(tmp_path, monkeypatch, cause):
    q, h = healthy(tmp_path)
    token = uuid.uuid4().hex
    monkeypatch.setenv("RSI_PRE_SUBMIT_ATTEMPT", token)
    monkeypatch.setenv("RSI_TEACHER_QUEUE", str(q))
    t = teacher.Teacher(tmp_path / "both", model="gpt-6.2-astra")
    if cause == "unknown_fee":
        h["budget"]["reserved_microusd"] = 1
    elif cause == "different_ledger":
        h["budget"]["ledger_id"] = "other"
    elif cause == "budget":
        h["budget"]["remaining_microusd"] = 0
    elif cause == "paused":
        (q / "paused.json").write_text("{}")
    else:
        h["model"] = "different"
    recovery.write(q / "heartbeat.json", h)
    with pytest.raises((ValueError, BudgetError)):
        t._require_live_relay()
    assert not recovery.marker(tmp_path / "both", token)
    with pytest.raises(RuntimeError):
        recovery.wait_for_healthy_relay(tmp_path)


def test_checkpoint_fork_does_not_mutate_original_run(tmp_path):
    run = tmp_path / "runs" / "both"
    history = tmp_path / "recovery" / "both"
    token = uuid.uuid4().hex
    recovery.write(run/"teacher"/"pre-submit"/(token+".json"),
                   dict(attempt=token, reason="heartbeat_unavailable_before_queue", submitted=False))
    saved = run / "checkpoints" / "1234"
    for group in ("agent", "params"):
        (saved / group).mkdir(parents=True)
    (saved / "_CHECKPOINT_METADATA").write_text("{}")
    (saved / "params" / "tensor").write_bytes(b"x"*128)
    recovery.write(run / "host-1234.json", dict(step=1234))
    (run / "episodes.jsonl").write_text("prior\n")
    assert recovery.preserve(run, history, token)
    archive = history / token / "original-run"
    assert (archive / "checkpoints/1234/params/tensor").samefile(saved / "params/tensor")
    with (run / "episodes.jsonl").open("a") as f:
        f.write("new\n")
    assert (archive / "episodes.jsonl").read_text() == "prior\n"
    assert recovery.preserve(run, history, token)


def test_subprocess_fails_after_enqueue_without_retry(tmp_path):
    import sys
    script = "import sys; sys.exit(29)"
    assert recovery.supervise(tmp_path, "both", [sys.executable, "-c", script]) == 29
    status = recovery.read(tmp_path / "recovery/both/current.json")
    assert status["state"] == "failed"
    assert not list((tmp_path / "recovery").rglob("original-run"))
    with pytest.raises(RuntimeError, match="前次失败"):
        recovery.supervise(tmp_path, "both", [sys.executable, "-c", script])


def test_pre_submit_evidence_triggers_exactly_one_fresh_restart(tmp_path):
    import sys
    healthy(tmp_path)
    script = """
import json,os,sys
from pathlib import Path
root=Path(sys.argv[1]); run=root/'runs/both'; run.mkdir(parents=True,exist_ok=True)
if not (root/'once').exists():
 (root/'once').touch(); token=os.environ['RSI_PRE_SUBMIT_ATTEMPT']; p=run/'teacher/pre-submit';p.mkdir(parents=True)
 (p/(token+'.json')).write_text(json.dumps(dict(attempt=token,reason='heartbeat_unavailable_before_queue',submitted=False)))
 (run/'episodes.jsonl').write_text('original')
 sys.exit(1)
assert not (run/'episodes.jsonl').exists()
"""
    assert recovery.supervise(tmp_path, "both", [sys.executable, "-c", script, str(tmp_path)]) == 0
    archives = list((tmp_path / "recovery/both").glob("*/original-run/episodes.jsonl"))
    assert len(archives) == 1 and archives[0].read_text() == "original"
    assert recovery.read(tmp_path / "recovery/both/current.json")["state"] == "complete"


def interrupted_decision(root):
    q, _ = healthy(root)
    run = root / "runs/both"
    history = root / "recovery/both"
    attempt = uuid.uuid4().hex
    context = dict(main="target", previous_id="MAIN", step=100, robot_state=[0.0]*8)
    menu = {"MAIN": "target", "PICK": "pick"}
    images = ["data:image/jpeg;base64,aW5pdA==", "data:image/jpeg;base64,Y3VycmVudA=="]
    content = [{"type": "input_text", "text": json.dumps(context)}]
    content.extend({"type": "input_image", "image_url": data} for data in images)
    payload = dict(operation="decision", api="/v1/decisions", model="gpt-6-luna", content=content, schema=menu)
    request_id = recovery.digest(payload)
    req = q / "requests" / (request_id + ".json.gz")
    req.parent.mkdir()
    req.write_bytes(gzip.compress(json.dumps(dict(expires=time.time(), payload=payload)).encode()))
    recovery.write(q/"responses"/(request_id+".json"), dict(id=request_id, error="unreconciled"))
    recovery.write(q/"paused.json", dict(cause_id=request_id, error="unreconciled", time=time.time()))
    record = dict(episode="ep-000000030", step=100, menu_version=recovery.digest(menu),
                  input_hash=recovery.digest([context, *(hashlib.sha256(s.encode()).hexdigest() for s in images)]),
                  id="MAIN", failure="BudgetError", api=payload["api"], model=payload["model"], local_only=False,
                  reference_protocol="initial_fixed_camera_target_v1")
    name = recovery.digest([record[k] for k in ("api","model","episode","step","menu_version","reference_protocol")])
    row = run/"teacher/decisions"/(name+".json")
    recovery.write(row, record)
    log = root/"logs/both.log"
    log.parent.mkdir()
    log.write_text("Traceback (most recent call last):\nRuntimeError: V2 在线教师未返回有效选令：BudgetError\n")
    old = dict(state="failed", attempt=attempt, exit_code=1)
    recovery.write(history/attempt/"result.json", old)
    recovery.write(history/"current.json", old)
    return q, run, history, attempt, request_id, row


def committed_fixture(run):
    ck = run/"checkpoints/5180"
    for group in ("agent", "params"):
        (ck/group).mkdir(parents=True)
        for name in ("_METADATA", "manifest.ocdbt"):
            (ck/group/name).write_bytes(b"fixture")
    recovery.write(ck/"_CHECKPOINT_METADATA", dict(commit_timestamp_nsecs=1, item_handlers=dict(agent="a",params="p")))
    recovery.write(run/"host-5180.json", dict(step=5180, replay_steps=1))
    data = ck.parent/"buffers/000000000001.pkl"
    data.parent.mkdir()
    data.write_bytes(b"fixture")
    return data


def test_billed_unknown_yields_then_forks_exactly_the_settled_request(tmp_path):
    q, run, history, attempt, rid, row = interrupted_decision(tmp_path)
    committed_fixture(run)
    script = ("import json,os,sys;from pathlib import Path;"
              "Path(sys.argv[1]).write_text(json.dumps([sys.argv[2:],os.environ['RSI_RETRY_ACCOUNTED_DECISION']]))")
    called = tmp_path/"child.json"
    cmd = [sys.executable, "-c", script, str(called)]
    for _ in range(2):
        assert recovery.supervise(tmp_path, "both", cmd) == 75
        assert recovery.read(history/"current.json")["state"] == "awaiting_settlement"
        assert not called.exists() and not (history/attempt/"original-run").exists()
    archive = q/"accounted-at-bound"/(rid+".json")
    archive.parent.mkdir()
    (q/"paused.json").rename(archive)
    assert recovery.supervise(tmp_path, "both", cmd) == 0
    assert recovery.read(called) == [["--resume"], rid]
    assert recovery.read(history/attempt/"result.json") == {"state":"failed","attempt":attempt,"exit_code":1}
    assert (history/attempt/"original-run"/row.relative_to(run)).read_bytes() == row.read_bytes()
    assert recovery.read(q/"responses"/(rid+".json"))["error"] == "unreconciled"


@pytest.mark.parametrize("damage", ["other_request","other_images","other_error","old_receipt","another_log","retry"])
def test_recovery_rejects_unrelated_or_repeated_failures(tmp_path, damage):
    q, run, history, attempt, rid, receipt = interrupted_decision(tmp_path)
    if damage == "other_request":
        recovery.write(q/"paused.json", dict(cause_id="1"*64,error="budget",time=time.time()))
    elif damage == "other_images":
        record = recovery.read(receipt)
        record["input_hash"] = "0"*64
        recovery.write(receipt, record)
    elif damage == "other_error":
        recovery.write(q/"responses"/(rid+".json"), dict(id=rid, error="budget"))
    elif damage == "old_receipt":
        import os
        os.utime(receipt, (1, 1))
    elif damage == "another_log":
        with (tmp_path/"logs/both.log").open("a") as f:
            f.write("Traceback (most recent call last):\nRuntimeError: physics gate\n")
    else:
        req = q/"requests"/(rid+".json.gz")
        original=json.loads(gzip.decompress(req.read_bytes()))
        original["payload"]["content"].append({"type":"input_text", "text":"Request reference: "+rid+"/retry-1"})
        replace = recovery.digest(original["payload"])
        (req.parent/(replace+".json.gz")).write_bytes(gzip.compress(json.dumps(original).encode()))
        recovery.write(q/"responses"/(replace+".json"), dict(id=replace,error="unreconciled"))
        recovery.write(q/"paused.json", dict(cause_id=replace,error="unreconciled",time=time.time()))
    assert recovery.identify_failure(tmp_path, run, history, recovery.read(history/"current.json")) is None
    assert (history/attempt/"result.json").is_file() and not (history/attempt/"original-run").exists()


def test_incomplete_replay_stays_in_place(tmp_path):
    q, run, history, attempt, rid, _ = interrupted_decision(tmp_path)
    data = committed_fixture(run)
    data.write_bytes(b"")
    archive = q/"accounted-at-bound"/(rid+".json")
    archive.parent.mkdir()
    (q/"paused.json").rename(archive)
    with pytest.raises(ValueError, match="回放前缀"):
        recovery.supervise(tmp_path, "both", [sys.executable, "-c", "raise AssertionError"])
    assert run.is_dir() and not (history/attempt/"original-run").exists()


def test_new_process_unknown_fee_immediately_releases_lease(tmp_path):
    _, _, history, old_attempt, rid, row = interrupted_decision(tmp_path)
    # 现有队列夹具对应的输出将在新训练进程内重新生成。
    template = tmp_path/"fixture.json"
    row.rename(template)
    (history/"current.json").unlink()
    (tmp_path/"logs/both.log").write_text("")
    script = """import sys
from pathlib import Path
old, dest, log = map(Path, sys.argv[1:])
dest.write_bytes(old.read_bytes())
with log.open("a") as out:
    out.write("Traceback (most recent call last):\\nRuntimeError: V2 在线教师未返回有效选令：BudgetError\\n")
raise SystemExit(1)
"""
    assert recovery.supervise(tmp_path, "both", [
        sys.executable, "-c", script, str(template), str(row), str(tmp_path/"logs/both.log"),
    ]) == 75
    now = recovery.read(history/"current.json")
    assert now["state"] == "awaiting_settlement" and now["attempt"] != old_attempt and now["request_digest"] == rid
