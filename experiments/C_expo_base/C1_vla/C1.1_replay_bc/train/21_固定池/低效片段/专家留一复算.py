"""固定遮罩，仅检查删除某条校准示范后，低效率分档是否变化。"""
import csv
import io
from collections import defaultdict

from 生成遮罩 import BINS, ROOT, dv, np

plan, m, x, a = dv.load()
masks = dv.read(ROOT / "masks.json")["E2"]
meta = {r["row"]: r for r in dv.read(ROOT / "scores.json")}
ref = defaultdict(list)
for j in dv.DEMO:
    rows = np.flatnonzero((m[:, 0] == 1) & (m[:, 1] == j))
    hand = x[rows, :3] * 1000
    obj = x[rows, 3:6] * 1000
    d = np.linalg.norm(hand - obj, axis=1)
    cut = min(int(np.flatnonzero(a[rows, 6] > 0)[0]), plan["split"]["demo_edges"][str(j)][1])
    for start in range(cut - 4):
        b = 6 if start < 5 else int(np.searchsorted(BINS, d[start], side="right"))
        length = np.linalg.norm(np.diff(hand[start:start+6], axis=0), axis=1).sum()
        ref[b].append((j, (d[start] - d[start+5]) / max(20.0, length)))

out = io.StringIO(newline="")
w = csv.writer(out, lineterminator="\n")
w.writerow(["删除训练示范", "组", "仍属低效位置", "仍属低效曝光", "屏蔽总曝光", "曝光加权分位"])
for omit in [None, *dv.DEMO]:
    for arm, selected in masks.items():
        below = count = total = weight = 0
        for r in selected:
            v = meta[r]
            ref_rows = [e for j, e in ref[v["bin"]] if j != omit]
            pct = sum(e <= v["efficiency"] for e in ref_rows) / len(ref_rows)
            if omit is None:
                assert abs(pct - v["pct"]) < 1e-8
            if pct <= .25:
                below += v["E2"]
                count += 1
            total += v["E2"]
            weight += v["E2"] * pct
        w.writerow(["未删除" if omit is None else omit, arm, count, below, total, round(weight / total, 6)])
f = ROOT / "专家留一复算.csv"
if f.exists():
    assert f.read_text() == out.getvalue()
else:
    f.write_text(out.getvalue())
for arm in masks:
    vals = [v for v in csv.reader(io.StringIO(out.getvalue())) if v[1] == arm and v[0] != "未删除"]
    print(arm, "逐次删除1条训练示范后仍属低效的位置、曝光及平均分位范围",
          [(min(float(v[k]) for v in vals), max(float(v[k]) for v in vals)) for k in (2, 3, 5)])
