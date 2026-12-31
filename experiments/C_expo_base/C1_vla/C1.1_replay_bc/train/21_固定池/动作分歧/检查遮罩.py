"""独立检查 E6、E7 行号、原局截尾、十步覆盖与每轮每轨每阶段监督数量。"""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


plan = read(HERE.parent / "plan.json")
mask = read(HERE / "masks.json")
summary = read(HERE / "summary.json")
assert summary["清单SHA256"] == sha(HERE.parent / "plan.json")
assert summary["遮罩SHA256"] == sha(HERE / "masks.json")
assert summary["逐位置SHA256"] == sha(HERE / "scores.json")
rows = {x["row"]: x for x in read(HERE / "scores.json")}
assert len(rows) == 2200
split = plan["split"]
stops = {}
tags = {}
for j, (lo, hi) in zip(
    split["train_online"], split["ranges"]["train_online"], strict=True
):
    limits = split["online_edges"][str(j)]
    for start in range(lo, hi):
        phase = ["接近", "近物", "搬运", "关屉"][sum(start - lo >= k for k in limits)]
        stops[start] = hi
        tags[start] = (j, phase)
        r = rows[start]
        assert (r["j"], r["phase"], r["t"], r["end"]) == (j, phase, start - lo, hi - 1)
        assert (
            len(
                {
                    next(a for a, b in split["ranges"]["train_demo"] if a <= n < b)
                    for n in r["expert_rows"]
                }
            )
            == 3
        )
assert stops.keys() == rows.keys()
output = []
for arm in ("E2", "E5"):
    a, b = (set(mask[arm][x]) for x in ("E6", "E7"))
    assert all(rows[k]["matched"] and k < stops[k] - 1 for k in a | b)
    assert Counter(tags[k] for k in a) == Counter(tags[k] for k in b)
    for cycle in range(4):
        starts = Counter(
            i
            for batch in plan["draws"][arm][130 * cycle : 130 * (cycle + 1)]
            for i in batch
            if i >= 5399
        )
        assert sum(starts.values()) == 2152 and starts.keys() <= stops.keys()
        # 每个真实动作从哪些窗口被覆盖，不按遮罩生成器的逐窗前推法计算。
        real = {
            k: sum(
                starts.get(s, 0)
                for s in range(k - 9, k + 1)
                if stops.get(s) == stops[k]
            )
            for k in rows
        }
        for k in rows:
            if k + 1 == stops[k]:
                continue
            assert real[k] == rows[k][arm]
        assert all(real[k] > 0 for k in a | b)

        def grouped(keep, real=real):
            c = Counter()
            for k in keep:
                c[tags[k]] += real[k]
            return c

        assert grouped(a) == grouped(b)
        events = grouped(a).total()
        assert events == summary["遮罩"][arm]["每组屏蔽曝光数"]
        assert sum(real.values()) <= 21520
        slots_a, slots_b = 0, 0
        for start, count in starts.items():
            for k in range(start, start + 10):
                # 用实际数字上界验证跨轨风险。
                if k >= stops[start]:
                    slots_a += count * (k in a)
                    slots_b += count * (k in b)
        output.append(
            [
                arm,
                cycle + 1,
                len(a),
                events,
                grouped(a & b).total(),
                sum(real.values()),
                slots_a,
                slots_b,
            ]
        )
head = [
    "基线",
    "轮",
    "每组屏蔽位置",
    "每组屏蔽曝光",
    "共同屏蔽曝光",
    "真实动作曝光",
    "不截尾误屏蔽E6",
    "不截尾误屏蔽E7",
]
with (HERE / "逐轮遮罩核验.csv").open("w", encoding="utf8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(head)
    writer.writerows(output)
print(head)
for item in output:
    print(item)
