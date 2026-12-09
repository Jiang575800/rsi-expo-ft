"""每组检查训练、选令和终测证据，用相同初态汇总。"""

import json
import os
import time
from pathlib import Path

from expo_ft.subtasks._storage import digest
from expo_ft.subtasks.joint_budget import JointBudget

root = Path(__file__).resolve().parent
os.environ["SOL_SUPPLEMENT"] = str(root / "additional-15.jsonl")


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x] if p.exists() else []


plan = read(root / "plan.json")
spec = plan["experiment"]
task = spec["task"]
arms = ["baseline", "both", "decision", "hindsight"]
names = dict(baseline="双关", both="双开", decision="仅在线引导", hindsight="仅重标注")


def budget():
    return JointBudget(os.environ["RSI_TEACHER_BUDGET"]).status()


def audit(arm):
    d = root / "runs" / arm
    s = read(d / "training-summary.json")
    e = read(d / "evaluation.json")
    settings = s["settings"]
    a = spec["arms"][arm]
    rows = lines(d / "episodes.jsonl")
    assert s["step"] == sum(r["steps"] for r in rows) == 10000 and s["updates"] > 0
    assert settings["sft"] == spec["sft"]["receipt"]["params"] and settings["seed"] == 42
    assert settings["decision"] == a["decision"] and settings["hindsight"] == a["hindsight"]
    assert e["teacher_calls"] == 0 and e["split"] == "test" and not e["sft_only"]
    trials = e["tasks"][task["id"]]["trials"]
    assert [v["init_id"] for v in trials] == task["test_init_ids"] and all(
        t["command"] == task["main_command"] for t in trials
    )
    assert len(trials) == 30
    switches = 0
    if a["decision"]:
        review = read(d / "menu-review.json")
        menu = {m["subtask_id"]: m["instruction"] for m in review["subtasks"]}
        assert (
            settings["decision_interval_blocks"] == 1
            and settings["decide_on_reset"]
            and settings["online_teacher"] == "gpt-6.2-sol"
            and settings["online_effort"] == "low"
        )
        expected = digest(review["guidance"]["completion_conditions"])
        checks = {(x["episode"], x["step"]): x for x in lines(d / "teacher/sol-input-check.jsonl")}
        for r in rows:
            assert [x["step"] for x in r["decisions"]] == list(range(0, r["steps"], 5))
            assert len(r["decisions"]) == len(r["block_prompts"])
            latest = None
            for x, p in zip(r["decisions"], r["block_prompts"]):
                z = checks[r["episode"], x["step"]]
                assert (
                    z["conditions"] == expected
                    and z["choice"] == x["id"]
                    and z["previous"] == latest
                    and z["effort"] == "low"
                )
                assert p["queried"] and p["instruction"] == menu[x["id"]] and p["step"] == x["step"]
                if x["id"] == "PUT" and latest == "CLOSE":
                    switches += 1
                latest = x["id"]
        assert (
            s["decisions"]["total"] == sum(len(x["decisions"]) for x in rows)
            and not s["decisions"]["fallback"]
        )
    else:
        assert not any(r["decisions"] for r in rows)
    if a["hindsight"]:
        labels = [
            read(p)
            for p in d.glob("trajectories/*/hindsight/labels/*.json")
            if not p.name.endswith(".error.json")
        ]
        assert labels and all(x["model"] == "gpt-6.2-astra" for x in labels)
    return dict(
        successes=sum(t["success"] for t in trials),
        episodes=len(trials),
        updates=s["updates"],
        decisions=s["decisions"]["total"],
        switches=switches,
        aux_windows=s["used_aux_windows"],
        unlabeled=sum(len(v.get("pending", [])) for v in s["labels"].values() if isinstance(v, dict))
        if isinstance(s["labels"], dict)
        else None,
    )


def make():
    b = budget()
    results = {}
    for arm in arms:
        d = root / "runs" / arm
        rows = lines(d / "episodes.jsonl")
        record = dict(
            step=rows[-1]["step"] if rows else 0,
            episodes=len(rows),
            successes=sum(r["success"] for r in rows),
            updates=rows[-1]["updates"] if rows else 0,
        )
        if (d / "training-summary.json").exists() and (d / "evaluation.json").exists():
            try:
                record["test"] = audit(arm)
            except Exception as exc:
                record["audit_error"] = type(exc).__name__
        results[arm] = record
    return dict(time=time.strftime("%F %T %Z"), budget=b, arms=results)


if __name__ == "__main__":
    print(json.dumps(make(), ensure_ascii=False))
