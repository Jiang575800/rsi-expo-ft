"""用小规模回执和真实文件模拟两个配对扩采阶段及从中断检查点恢复。"""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "black_bowl_v2"))
import extend


def test_awaiting_billing_runs_independent_baseline(tmp_path, monkeypatch):
    campaign = extend.campaign
    calls = []

    def run(arm):
        calls.append(arm)
        if calls == ["both"]:
            raise campaign.subprocess.CalledProcessError(75, arm)

    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    monkeypatch.setattr(campaign, "relay_ready", lambda: True)
    monkeypatch.setattr(campaign, "run_arm", run)
    campaign.run_paired_arms()
    assert calls == ["both", "baseline", "both"]


def test_unrelated_training_error_remains_visible(monkeypatch):
    campaign = extend.campaign
    calls = []

    def fail(arm):
        calls.append(arm)
        raise campaign.subprocess.CalledProcessError(1, arm)

    monkeypatch.setattr(campaign, "relay_ready", lambda: True)
    monkeypatch.setattr(campaign, "run_arm", fail)
    with pytest.raises(campaign.subprocess.CalledProcessError):
        campaign.run_paired_arms()
    assert calls == ["both"]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(extend, "ROOT", tmp_path)
    monkeypatch.setattr(extend.campaign, "ROOT", tmp_path)
    monkeypatch.setattr(extend, "STAGES", (8, 16, 24))
    monkeypatch.setattr(extend, "MIN_STEPS", 4)
    monkeypatch.setattr(extend, "MIN_EPISODES", 2)
    monkeypatch.setattr(extend, "wait_relay", lambda: None)
    (tmp_path / "logs").mkdir()
    write(tmp_path / "code.sha256.json", {})

    def put(arm, step, admitted, *, wrong=False):
        run = tmp_path / "runs" / arm
        log = run / "episodes.jsonl"
        rows = [json.loads(x) for x in log.read_bytes().splitlines()] if log.exists() else []
        previous = rows[-1]["step"] if rows else 0
        offset = rows[-1]["replay_steps"] if rows else 0
        updates = rows[-1]["updates"] if rows else 0
        for ok, length in ((True, admitted), (False, step - previous - admitted)):
            if length:
                episode = f"ep-{len(rows):09d}"
                rng = [offset + 1, offset + length] if ok else None
                offset += length if ok else 0
                previous += length
                updates += int(ok)
                rows.append(dict(episode=episode, steps=length, step=previous, complete=True, updates=updates,
                                 replay_steps=offset, replay_range_inclusive=rng, semantic=dict(
                                     guard="libero90_left_bowl_v2", accepted=ok, reasons={} if ok else {"right_contact":1})))
        cp = run / "checkpoints" / str(step)
        for name in ("params","agent"):
            (cp / name).mkdir(parents=True)
        (cp / "_CHECKPOINT_METADATA").write_text("{}")
        rb = run / "checkpoints" / "buffers"
        rb.mkdir(exist_ok=True)
        for n in range(1, offset + 1):
            (rb / f"{n:012d}.pkl").write_bytes(b"row")
        log.write_text("".join(json.dumps(x) + "\n" for x in rows))
        common = dict(step=step, replay_steps=offset, episode=len(rows), updates=updates)
        host = dict(**common, completed=[[row["episode"] for row in rows if row["semantic"]["accepted"]]])
        write(run / f"host-{step}.json", host)
        trials = [dict(eval_seed=s, init_id=i, success=bool(i%2), steps=50) for s,i in sorted(extend.campaign.PAIRS)]
        if wrong:
            trials[0]["eval_seed"] = -1
        scores = dict(trials=trials, successes=sum(x["success"] for x in trials), episodes=90)
        write(run / "evaluation.json", dict(sft_only=False, split="test", teacher_calls=0, tasks={extend.campaign.TASK:scores}))
        write(run / "training-summary.json", {**common, "settings": {}, "used_aux_windows":3, "decisions":{"total":2}})
        return run
    return put


def test_paired_expansion_counts_accepted_steps_and_retains_both_evaluations(fixture, tmp_path, monkeypatch):
    run = fixture("baseline", 8, 3)
    fixture("both", 8, 2)
    first_eval = (run / "evaluation.json").read_bytes()
    calls = []
    def resume(args, **kwargs):
        arm = args[6]
        target = int(args[-2].split("=")[1])
        calls.append((arm, target))
        assert "--resume" in args and args[-1] == "--keep_period=80000"
        assert kwargs["pass_fds"] == (17,18)
        fixture(arm, target, 2 if arm == "baseline" or target == 24 else 1)
    monkeypatch.setattr(extend.subprocess, "run", resume)
    counts = extend.expand((17,18))
    assert calls == [("baseline",16),("both",16),("baseline",24),("both",24)]
    assert all(row["enough"] for row in counts.values())
    assert (extend.milestone(8, "baseline") / "evaluation.json").read_bytes() == first_eval
    assert (tmp_path / "teacher-queue" / "stop").exists()
    assert all((run / "checkpoints" / str(step) / "_CHECKPOINT_METADATA").exists() for step in (8,16,24))
    assert not list((tmp_path / "milestones").rglob("*.pkl"))
    assert extend.expand(()) == counts and len(calls) == 4


def test_invalid_paired_evaluation_and_missing_replay_prevent_resume(fixture, tmp_path):
    run = fixture("baseline", 8, 2, wrong=True)
    fixture("both", 8, 1)
    with pytest.raises(ValueError, match="90 局"):
        extend.expand(())
    assert not extend.milestone(8, "baseline").exists()
    (run / "checkpoints/buffers/000000000002.pkl").unlink()
    with pytest.raises(ValueError, match="回放前缀"):
        extend.snapshot(8, "baseline")
    assert not (tmp_path / "teacher-queue/stop").exists()


def test_stop_at_cap_reports_unmet_and_resume_uses_intermediate_checkpoint(fixture, tmp_path, monkeypatch):
    run = fixture("baseline", 8, 2)
    fixture("both", 8, 1)
    for arm in extend.ARMS:
        extend.snapshot(8, arm)
    # 模拟前次扩采中断：12 步模型已保存，但正式摘要和终测仍在 8 步。
    old = (run / "training-summary.json").read_bytes()
    fixture("baseline", 12, 1)
    (run / "training-summary.json").write_bytes(old)
    checked = []
    cp = extend.checkpoint
    def observe(run, step):
        checked.append((run.name,step))
        return cp(run,step)
    monkeypatch.setattr(extend, "checkpoint", observe)
    def resume(args, **kwargs):
        fixture(args[6], int(args[-2].split("=")[1]), 0)
    monkeypatch.setattr(extend.subprocess, "run", resume)
    counts = extend.expand(())
    assert ("baseline",12) in checked
    assert not counts["both"]["enough"]
    assert extend.read(tmp_path / "extension-status.json")["phase"] == "已到扩采上限，仍有未达标项"
    assert extend.read(tmp_path / "teacher-queue/stop")["paired_step"] == 24


def test_snapshot_rejects_mutated_checkpoint_evidence(fixture):
    fixture("baseline", 8, 2)
    extend.snapshot(8, "baseline")
    snapshot = extend.milestone(8, "baseline")
    (snapshot / "evaluation.json").write_text("{}")
    with pytest.raises(ValueError, match="校验失败"):
        extend.verify_snapshot(snapshot)


def test_already_at_both_targets_stops_without_teacher_or_training(fixture, tmp_path, monkeypatch):
    for arm in extend.ARMS:
        fixture(arm, 8, 4)
    monkeypatch.setattr(extend, "MIN_EPISODES", 1)
    monkeypatch.setattr(extend, "wait_relay", lambda: pytest.fail("无需唤醒中继"))
    monkeypatch.setattr(extend.subprocess, "run", lambda *a, **kw: pytest.fail("无需扩采"))
    results = extend.expand(())
    assert all(r["enough"] and r["step"] == 8 for r in results.values())
    assert extend.read(tmp_path / "teacher-queue/stop")["paired_step"] == 8
