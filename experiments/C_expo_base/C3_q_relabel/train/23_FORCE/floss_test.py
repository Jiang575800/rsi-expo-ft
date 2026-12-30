"""CPU 核查重标清单与损失预算。只读 Q72 评分，无伪造闭环数据。"""

import json
import os
import sys
from pathlib import Path

import numpy as np

import floss as f


def test(plan, rows):
    from qmask import fixed_draws, supervision_map

    draws = fixed_draws(plan, 742, 130)
    hit = [r for r in rows if r["row"] in draws and r["adv"] < 0]
    tau = np.median([np.std(r["ref_q"]) for r in hit])
    bank = {}
    for m in rows:
        q = np.array([m["q"], *m["ref_q"]])
        gate = q[0] < q[1:].mean()
        p = np.exp((q[1:] - q[1:].max()) / tau) * (q[1:] >= q[1:].mean())
        m.update(gate=gate, weights=p / p.sum(), top=int(q[1:].argmax()))
        bank[m["row"]] = {
            "q": q,
            "gate": gate,
            "weights": m["weights"],
            "top": m["top"],
            "normalized": np.broadcast_to(np.arange(4)[:, None, None], (4, 10, 7)),
        }
    f.verify_bank(bank, {"tau": tau, "blocks": rows}, draws, plan["split"])
    for seed in f.SEEDS:
        d = fixed_draws(plan, seed, 130)
        pos = supervision_map(d, plan["split"])
        sets = {}
        for arm in f.ARMS:
            sched, report = f.schedule(d, pos, bank, seed, arm)
            sets[arm] = report["候选选择摘要"]
            for i, (w, slots, y, valid, counters) in enumerate(sched):
                assert np.isclose(w.sum() + 5 * valid.sum(), 650)
                if arm != "E10":
                    np.testing.assert_array_equal(w[pos[i] < 0], 1)
                if arm in ("D", "T", "U"):
                    for k in np.flatnonzero(valid):
                        choice = counters["选择"][k]
                        assert (
                            slots[k] == choice["slot"]
                            and d[i, slots[k]] == choice["row"]
                        )
                        np.testing.assert_array_equal(y[k], choice[arm])
            if arm == "D":
                assert 0 < report["候选重合次数"]["DT"] < 205
                print(seed, report["静态候选行数"], report["候选重合次数"])
        assert len(set(sets.values())) == 1
    print("三种子八路径通过")


if __name__ == "__main__":
    old = Path(os.environ.get("Q72_ROOT", f.OLD))
    sys.path.insert(0, str(old))
    if "--stdin" in sys.argv:
        plan = json.loads(Path("../任务5固定池-20261216/plan.json").read_text())
        rows = json.loads(sys.stdin.read().splitlines()[0])
    else:
        plan = json.loads((old / "plan.json").read_text())
        rows = json.loads((old / "qscore.json").read_text())
    test(plan, rows)
