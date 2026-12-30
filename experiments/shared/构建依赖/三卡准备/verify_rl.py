"""无需云端、模型或 GPU。逐次重建教师输入，比对真实轨迹、回放与更新后评测。"""

import sys, io, json, math, zipfile
from collections import Counter
import numpy as np
from link import OUT, HERE, OLD, ag, label
import serve
from rules import sha, audit, choose


def load(path):
    return json.loads(path.read_bytes())


def check_calls():
    ledger = [
        json.loads(l) for l in (OUT / "codex_requests.jsonl").read_text().splitlines()
    ]
    calls = {}
    counts = Counter()

    def cached(stage, key, items, schema):
        p = OUT / "calls" / stage / (key + ".json")
        obj = load(p)
        inputs = obj["input"]
        assert (
            obj["stage"] == stage
            and obj["key"] == key
            and inputs["backend"] == "codex-exec"
        )
        assert sha(ag.pack(inputs)) == obj["request"]
        assert any(
            (r["key"], r["stage"], r["request"]) == (key, stage, obj["request"])
            for r in ledger
        )
        tid = obj["thread_id"]
        assert tid not in calls and obj["usage"]["output_tokens"] > 0
        calls[tid] = [stage, key, obj["request"]]
        counts[stage] += 1
        return original(stage, key, items, schema)

    original = ag.call
    ag.call = label.call = cached
    try:
        assert ag.plan() == load(OUT / "plan.json")
        for p in sorted(OUT.glob("answer-g*.json")):
            assert serve.guide(OUT / (p.stem[7:] + ".zip")) == load(p)
        for p in sorted(OUT.glob("answer-r*.json")):
            s = load(p)
            assert (OUT / f"rl{s['review']['id']}-evidence.json").exists()
            assert serve.review(OUT / (p.stem[7:] + ".zip")) == s
    finally:
        ag.call = label.call = original
    return dict(
        counts=dict(counts), distinct=len(calls), attempts=len(ledger), threads=calls
    )


def episode(d):
    rows = d["rows"]
    assert (
        len(rows) == d["n"] and d["main"] == ag.MAIN and (d["success"] or d["n"] == 250)
    )
    assert [b["t"] for b in d["blocks"]] == list(range(0, len(rows), 5))
    cut = d["cut"]
    for b in d["blocks"]:
        if d["mode"] == "vla":
            assert b["idx"] == 0 and b["scores"] == []
        else:
            assert len(b["scores"]) == 16 and np.isfinite(b["scores"]).all()
            assert int(np.argmax(b["scores"])) == b["idx"]
    for t, x in enumerate(rows, 1):
        assert (
            x["step"] == t and len(x["action"]) == 7 and max(map(abs, x["action"])) <= 1
        )
        assert x["terminal"] == (t == len(rows))
        assert (
            x["reward"]
            == float(x["closed"] and x["placed"])
            == float(d["success"] and t == len(rows))
        )
        assert (
            x["cmd"]
            == d["blocks"][(t - 1) // 5]["cmd"]
            == ("PUT" if cut and cut < t <= cut + 50 else "MAIN")
        )
    if d["mode"] != "train":
        assert not d["decisions"] and cut is None and d["seed"] == 812701
    else:
        turn = [t for t in [100, 150] if t < d["n"] and (cut is None or t <= cut)]
        assert turn == [x["t"] for x in d["decisions"]]
        for v in d["decisions"]:
            assert (v["choice"] == "PUT") == (v["t"] == cut)
            assert v == load(OUT / f"answer-g{d['e']:02d}-{v['t']}.json")
    return dict(
        **{
            k: d[k]
            for k in (
                "e",
                "i",
                "mode",
                "n",
                "success",
                "start",
                "seed",
                "cut",
                "version",
            )
        },
        closed=rows[-1]["closed"],
        placed=rows[-1]["placed"],
        ever_closed=any(x["closed"] for x in rows),
        ever_placed=any(x["placed"] for x in rows),
        edited=sum(b["idx"] >= 8 for b in d["blocks"]),
        blocks=len(d["blocks"]),
        calls=len(d["decisions"]),
        put_steps=sum(x["cmd"] == "PUT" for x in rows),
    )


def verify():
    done = load(OUT / "done.json")
    p = OUT / "verified.zip"
    assert sha(p.read_bytes()) == done["archive"]
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None and len(set(z.namelist())) == len(z.namelist())
        for f in z.namelist():
            if f.startswith("answer-") or f == "plan.json":
                assert z.read(f) == (OUT / f).read_bytes()
        report = json.loads(z.read("result.json"))
        config = report["protocol"]
        proof = config["reconstruction"]
        assert (
            proof == load(OUT / "reconstruction.json")
            and proof["previous"] == config["checkpoint"]
            and proof["tensors"] == 71
        )
        assert (
            proof["receipt"]
            == "7a48496f0702427d834a5be080c6e0a02ea185575cee23ff94df888b4ddc57ed"
        )
        assert (
            "--fsdp_devices=3" in config["args"]
            and len(json.loads(z.read("egl.json"))["jax_devices"]) == 3
        )
        assert config["weights"] == done["weights"] and config["plan"] == sha(
            z.read("plan.json")
        )
        assert (
            config["checkpoint"] == load(OLD / "回执/最终复核.json")["initial_weight"]
        )
        assert all(
            sha((HERE / f).read_bytes()) == h for f, h in config["files"].items()
        )
        train = report["train"]
        assert 12 <= len(train) == len(report["episodes"]) <= 18
        windows = {}
        trajectories = {}
        cursor = config["expert_end"]
        n = remaining = 0
        batches = []
        for e, (record, fields) in enumerate(zip(train, report["episodes"]), 1):
            raw = z.read(f"train-{e:02d}.json")
            d = json.loads(raw)
            trajectories[e] = d
            with zipfile.ZipFile(OUT / f"r{e:02d}.zip") as sealed:
                for dec in d["decisions"]:
                    t = dec["t"]
                    with zipfile.ZipFile(OUT / f"g{e:02d}-{t}.zip") as online:
                        for tick in (0, t):
                            frame = f"{e}-{tick}.jpg"
                            assert online.read(frame) == sealed.read(frame)
            assert (
                record == episode(d)
                and d["mode"] == "train"
                and d["e"] == e
                and d["i"] in range(14)
                and d["version"] == n
            )
            assert d["seed"] == 621 + e
            labels = load(OUT / f"answer-r{e:02d}.json")["review"]
            result = audit(d, labels, sha(raw))
            result.update(begin=cursor, end=cursor + d["n"])
            cursor += d["n"]
            assert fields == result
            for w in fields["windows"]:
                assert w["id"] not in windows
                windows[w["id"]] = w
            if e > 10:
                count, remaining = divmod(remaining + d["n"], 40)
                n += count
                batches.extend([e] * count)
        assert (
            n == report["state"]["updates"] == len(report["updates"])
            and remaining == report["state"]["update_remainder"]
        )
        assert report["state"] == done["state"] and train[11]["version"] > 0
        assert report["state"]["warmup_steps"] == sum(r["n"] for r in train[:10])
        samples = z.read("samples.npz")
        assert sha(samples) == config["samples"]
        with np.load(io.BytesIO(samples), allow_pickle=False) as pack:
            assert list(pack["ids"]) == list(windows)
            assert (
                pack["image"].shape
                == pack["wrist_image"].shape
                == (len(windows), 256, 256, 3)
            )
            assert pack["state"].shape == (len(windows), 8)
            for idx, w in enumerate(windows.values()):
                block = trajectories[w["e"]]["rows"][w["start"] : w["last"]]
                assert np.array_equal(
                    pack["actions"][idx],
                    np.asarray([x["action"] for x in block], np.float32),
                )
        used = []
        q_draws = Counter()
        editor_draws = Counter()
        for step, (u, e) in enumerate(zip(report["updates"], batches), 1):
            assert u["u"] == step and u["ep"] == e
            assert (
                all(0 <= k < config["expert_end"] for k in u["main"])
                and len(u["main"]) == 6
            )
            assert u["draw"]["online_bc_draws"] == 0 and u["draw"]["demo_bc_draws"] == 6
            assert len(u["qids"]) == len(u["valid"]) == 120
            for j, (k, valid) in enumerate(zip(u["qids"], u["valid"])):
                assert 0 <= k < report["episodes"][e - 1]["end"]
                src = "expert"
                if k >= config["expert_end"]:
                    source = next(
                        ep
                        for ep in report["episodes"][:e]
                        if ep["begin"] <= k < ep["end"]
                    )
                    src = "success" if source["success"] else "failed"
                q_draws[src if valid else "masked"] += 1
                if j >= 114:
                    editor_draws[src] += 1
            m = u["metrics"]
            assert (
                all(math.isfinite(x) for x in m.values())
                and "edit_actor_loss" in m
                and "mean_critic_loss" in m
            )
            assert u["ids"] == choose(
                {k: w for k, w in windows.items() if w["e"] <= e}, used
            )
            if u["ids"]:
                assert m["actor_sub_loss"] > 0 and math.isclose(
                    m["actor_loss"],
                    m["actor_main_loss"] + 0.25 * m["actor_sub_loss"],
                    rel_tol=1e-4,
                    abs_tol=1e-6,
                )
            used += u["ids"]
            a = u["counts"]
            assert (
                a["editor"] == a["actor"] == a["temp"] == step
                and a["critic"] == 20 * step
            )
        assert used == report["used"] and q_draws["failed"] > 0
        fail = [idx for idx in used if not windows[idx]["success"]]
        assert fail and set(windows[k]["label"] for k in used) == {"CLOSE", "PUT"}
        marks = report["marks"]
        assert [m["ep"] for m in marks] == list(range(10, len(train) + 1))

        def changed(x, y):
            return {
                g: sum(h != y["params"][g][k] for k, h in t.items())
                for g, t in x["params"].items()
            }

        for x, y in zip(marks, marks[1:]):
            assert changed(x, y) == y["changed"]
            assert all(
                y["changed"][g] > 0 for g in ("vla", "editor", "critic", "target")
            )
            assert (
                y["counters"]
                == [u for u in report["updates"] if u["ep"] == y["ep"]][-1]["counts"]
            )
        evalset = {}
        seeds = {}
        score = {}
        for stage in ["before", "after"]:
            result = []
            score[stage] = {}
            for k in ["vla", "expo"]:
                total = 0
                for i in range(20, 25):
                    d = json.loads(z.read(f"{stage}-{k}-{i}.json"))
                    assert (
                        d["i"] == i
                        and d["mode"] == k
                        and d["version"] == (n if stage == "after" else 0)
                    )
                    val = episode(d)
                    assert val["calls"] == val["put_steps"] == 0
                    result.append(val)
                    total += int(d["success"])
                    assert evalset.setdefault(i, d["start"]) == d["start"]
                    for b in d["blocks"]:
                        assert seeds.setdefault((i, b["t"]), b["key"]) == b["key"]
                score[stage][k] = total
            assert result == report[stage]
    calls = check_calls()
    assert calls["counts"]["planner"] == 4 and calls["counts"]["relabel"] == 2 * len(
        train
    )
    assert calls["counts"]["guide"] == sum(
        len(v["threads"]) for d in trajectories.values() for v in d["decisions"]
    )
    switches = []
    for e, d in trajectories.items():
        t = d["cut"]
        if t is None:
            continue
        switches.append(
            dict(
                ep=e,
                step=t,
                stable=all(v["closed"] for v in d["rows"][t - 5 : t]),
                success=d["success"],
            )
        )
    summary = dict(
        switches=switches,
        edited_blocks=sum(x["edited"] for x in train),
        training_blocks=sum(x["blocks"] for x in train),
        auxiliary_labels=dict(Counter(windows[k]["label"] for k in used)),
        windows_by_episode=[
            dict(
                **w, updates=[u["u"] for u in report["updates"] if w["id"] in u["ids"]]
            )
            for w in windows.values()
        ],
        scores=score,
        teacher_off_episodes=20,
        teacher_off_steps=sum(x["n"] for k in ("before", "after") for x in report[k]),
        teachers=calls["counts"],
        training=report["state"],
        samples=len(windows),
        events=sum(len(x["events"]) for x in report["episodes"]),
        used=dict(Counter(used)),
        failure_windows=dict(Counter(fail)),
        q_draws=dict(q_draws),
        editor_last_batch=dict(editor_draws),
        expert_bc=6 * n,
        optimizers=marks[-1]["counters"],
        changed=changed(marks[0], marks[-1]),
        totals={k: len(v) for k, v in marks[0]["params"].items()},
        weights=config["weights"],
        archive=done["archive"],
    )
    ag.save(OUT / "正式调用核验.json", calls)
    ag.save(OUT / "独立复核.json", summary)
    return summary, report, trajectories


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "calls":
        print(check_calls()["counts"])
    else:
        print(verify()[0])
