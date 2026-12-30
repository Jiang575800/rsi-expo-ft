"""单卡介入时机试验。所有触发规则只使用当时或更早的物理量。"""
import itertools
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("GUIDE_ROOT", "/trisol/output/rsi-guide-single-1221"))
OUT = ROOT / "timing2"
SESSION = f"{time.time_ns()}-{os.getpid()}"
DEADLINE = 1798030740
sys.path.insert(0, str(ROOT / "v1"))
import sparse as s
import timing_branch
import timing_prefix
import timing_sol


def gate():
    if time.time() >= DEADLINE - 45 or any((p / "STOP").exists() for p in (ROOT, OUT)):
        raise SystemExit(0)


def stamp(stage, **kw):
    value = dict(stage=stage, time=time.time(), utc=time.strftime("%F %T", time.gmtime()), **kw)
    s._atomic(OUT / "heartbeat.json", value, update=True)
    print(value, flush=True)


def original(seed, init, arm="A"):
    return s._read(ROOT / "trials" / f"full-{seed}/episodes/{init-20:04d}-{arm}.json")


def classify(a, t=100):
    if a["step"] <= t:
        return "ended"
    rows = a["rows"]
    now = rows[t - 1]
    if not now["closed"]:
        return "unclosed"
    return "slow" if rows[t - 21]["distance"] - now["distance"] < .02 - 1e-12 else "moving"


def first_closed(a):
    return next((t for t in range(5, a["step"], 5)
                 if all(row["closed"] for row in a["rows"][t-5:t])), None)


def stalled(a, start, end):
    window = a["rows"][start-1:end]
    return (all(row["closed"] and not row["contact"] and not row["placed"] and
                row["bowl_height"] - window[0]["bowl_height"] < .02 - 1e-12 for row in window)
            and window[-1]["distance"] > .05
            and window[0]["distance"] - min(row["distance"] for row in window) < .02 - 1e-12)


def plan(a, mode, sol_cut):
    def at(t):
        return t if t is not None and t < a["step"] and t <= 200 else None
    if mode == "anchor":
        t = sol_cut or 100
        return dict(A=None, SOL=sol_cut, NOW=t, WAIT15=at(t+15), WAIT30=at(t+30))
    kind = classify(a)
    p = dict(A=None)
    if mode == "original":
        p["SOL"] = sol_cut
        p["SAFE"] = sol_cut if sol_cut and a["rows"][sol_cut-1]["closed"] else None
        p["SOL15"] = at(sol_cut+15) if sol_cut else None
    p.update(F100=at(100), C100=100 if kind in ("slow", "moving") else None,
             G100=100 if kind == "slow" else None)
    for t in (115, 130):
        w = at(t) if kind == "slow" else None
        p[f"W{t}"] = w
        p[f"R{t}"] = w if w and classify(a, t) == "slow" else None
    start = first_closed(a)
    for delay in (0, 15, 30):
        u = at(start + delay) if start else None
        p[f"D{delay}"] = u
        if delay:
            p[f"P{delay}"] = u if u and stalled(a, start, u) else None
    return p


def preflight():
    choices = timing_sol.load_choices(ROOT)
    counts = Counter()
    for (seed, init), v in choices.items():
        a = original(seed, init)
        p = plan(a, "original", v["cut"])
        counts.update({name: int(t is not None) for name, t in p.items()})
        counts["A_success"] += int(a["success"])
        counts["calls"] += len(v["checks"])
        if v["cut"] is None:
            s.require(100 in v["checks"], "没有对应的真实决策点")
            counts[classify(a)] += 1
    s.require((len(choices), counts["calls"], counts["A_success"], counts["SOL"], counts["D0"],
               counts["slow"], counts["moving"], counts["unclosed"]) ==
              (60, 283, 35, 7, 48, 18, 23, 12), "历史复核不一致")
    print("已核对历史", counts, flush=True)
    return choices


def summary(run, anchor):
    def lift(length):
        if anchor is None:
            return None
        base_h = run["rows"][anchor-1]["bowl_height"]
        streak = 0
        for row in run["rows"][anchor:anchor+length]:
            streak = streak + 1 if row["bowl_height"] - base_h >= .02 - 1e-12 else 0
            if streak == 3:
                return True
        return False
    return dict(cut=run["cut"], success=run["success"], step=run["step"],
                lift50=lift(50), lift75=lift(75))


def folder(mode, seed):
    return OUT / "batches" / f"{mode}-{seed}"


def run_case(model, choices, mode, seed, origin, init):
    gate()
    base, agent, factory = model
    case = folder(mode, seed) / f"{init:02d}"
    result = case / "item.json"
    fields = dict(mode=mode, seed=seed, origin_seed=origin, init=init)
    if result.exists():
        item = s._read(result)
        s.require(all(item[k] == v for k, v in fields.items()), "复用记录不匹配")
        return item
    cut = None if mode == "fresh" else choices[origin, init]["cut"]
    anchor = (cut or 100) if mode == "anchor" else None
    # 只复用已完成的现场。异常重启后同一现场所有分支随模型重新成对运行。
    s.require(mode in ("fresh", "anchor"), "原始跨进程记录仅供回顾")
    fields["session"] = SESSION
    case = case / SESSION
    baseline = case / "A.json"
    if baseline.exists():
        a = s._read(baseline)
    else:
        stamp("主令", **fields)
        if mode == "fresh":
            from timing_frames import collect
            a = s.rollout(base, agent, collect(factory, case / "frames"), init, seed, "A")
        else:
            a = timing_prefix.continue_main(base, agent, factory, original(origin, init), anchor, seed)
        s._atomic(baseline, a)
    event = dict(init=init, policy_seed=seed, arm="A", cap=250)
    s._validate(a, event, None)
    if anchor:
        s.require((a["original_seed"], a["reset_at"]) == (origin, anchor), "重采位置不符")
    p = plan(a, mode, cut)
    runs = {None: summary(a, anchor)}
    for t in dict.fromkeys(p.values()):
        if t is None:
            continue
        gate()
        path = case / f"B{t:03d}.json"
        if path.exists():
            b = s._read(path)
        else:
            stamp("分支", **fields, cut=t)
            b = timing_branch.branch(base, agent, factory, a, t, check_control=True)
            s._atomic(path, b)
        s._validate(b, dict(event, arm="B"), t)
        pair = s.check_pair(a, b)
        s.require(pair["ok"] and pair["first_prompt_diff"] == t, "动作或观测错位")
        runs[t] = summary(b, anchor)
    item = dict(**fields, anchor=anchor, sol_cut=cut, t0=first_closed(a), stratum=classify(a),
                arms={k: runs[t] for k, t in p.items()})
    s._atomic(result, item)
    stamp("现场完成", **fields, branches=len(runs)-1)
    return item


def agenda():
    j = 0
    for k in itertools.count():
        seed = 2200042 + k*100
        yield "fresh", seed, seed
        # 先完成事先划定的八批，每两批穿插两组旧决策的后续噪声复演。
        if k % 2 == 1 or k >= 8:
            for old in (142, 242):
                yield "anchor", 3200042 + j*100, old
                j += 1


def main():
    import timing_report
    import rsi_single
    gate()
    stamp("核对真实回执")
    choices = preflight()
    stamp("载入策略")
    model = rsi_single.build()
    # 新进程首先检查同一模型内 A/A，再将三个现场并回其对应的完整批次。
    from timing_check import same_session
    same_session(model, OUT, SESSION, stamp)
    for args in (("anchor", 3200042, 142, 32), ("anchor", 3200142, 242, 34),
                 ("fresh", 2200042, 2200042, 21)):
        run_case(model, choices, *args)
    stamp("两类现场验收完成")
    timing_report.write_report(OUT)
    for mode, seed, origin in agenda():
        gate()
        result = folder(mode, seed) / "result.json"
        if result.exists():
            continue
        order = list(range(20, 50))
        random.Random(seed).shuffle(order)
        items = [run_case(model, choices, mode, seed, origin, i) for i in order]
        batch = dict(mode=mode, seed=seed, origin_seed=origin, items=sorted(items, key=lambda v:v["init"]))
        timing_report._check(batch)
        s._atomic(result, batch)
        stamp("整批完成", mode=mode, seed=seed)
        timing_report.write_report(OUT)


if __name__ == "__main__":
    if "--audit" in sys.argv:
        preflight()
    else:
        main()
