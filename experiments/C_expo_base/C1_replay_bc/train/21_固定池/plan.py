"""任务5固定池。按原回放绝对起点构建配对批次，训练与增量验证按整条轨迹隔离。"""

from pathlib import Path
from collections import Counter
from itertools import combinations
import random
import json
import hashlib
import math

HERE = Path(__file__).resolve().parent
VAULT = next(p for p in HERE.parents if (p / "00_HOME.md").is_file())
OLD = HERE.parent / "任务5双关审计-20261214"
SEG = HERE.parent / "任务5成功局动作质量-20261214"
PHASES = ["接近", "近物", "搬运", "关屉"]
SEED = 20261216
WARM = 13
DEMOS = 5399
N_ON = 2152
BATCHES = 130
TRAIN_LENGTH = BATCHES * 65


def read(p):
    return json.loads(p.read_text())


def round_counts(values, count):
    """最大余数法，保持总数。"""
    z = sum(values)
    values = [count * x / z for x in values]
    out = [math.floor(x) for x in values]
    order = sorted(range(len(values)), key=lambda i: out[i] - values[i])
    for i in order[: count - sum(out)]:
        out[i] += 1
    assert sum(out) == count
    return out


def fit(source, rows, cols):
    """7种初态×4个阶段。双边比例拟合后，将每个格子取上或下整，满足全部边际。"""
    p = [[float(x) for x in row] for row in source]
    assert min(map(min, p)) > 0
    for _ in range(100):
        for i, row in enumerate(p):
            z = sum(row)
            p[i] = [x * rows[i] / z for x in row]
        for j, col in enumerate(zip(*p)):
            scale = cols[j] / sum(col)
            for row in p:
                row[j] *= scale
    assert max(abs(sum(row) - target) for row, target in zip(p, rows)) < 1e-5
    floor = [[math.floor(x) for x in row] for row in p]
    need = tuple(t - sum(c) for t, c in zip(cols, zip(*floor)))
    states = {need: (0, [])}
    for i, row in enumerate(floor):
        new = {}
        for extra in combinations(range(4), rows[i] - sum(row)):
            rounded = [n + int(j in extra) for j, n in enumerate(row)]
            err = sum((x - y) ** 2 for x, y in zip(p[i], rounded))
            for residual, (cost, done) in states.items():
                k = tuple(n - int(j in extra) for j, n in enumerate(residual))
                if min(k) < 0:
                    continue
                if k not in new or cost + err < new[k][0]:
                    new[k] = (cost + err, done + [rounded])
        states = new
    out = states[(0, 0, 0, 0)][1]
    assert list(map(sum, out)) == rows and list(map(sum, zip(*out))) == cols
    return out


def main(demo_edges):
    records = read(OLD / "示范与成功局.json")
    ref = (
        VAULT
        / read(OLD / "证据清单.json")["收录位置"]
        / "rsi-next-task5-prep-1210/baseline-180/runs/baseline/episodes.jsonl"
    )
    log = list(map(json.loads, ref.read_text().splitlines()))
    assert log[66]["step"] == 12353
    segments = read(SEG / "分段复核.json")["记录"]
    orig = [
        i for batch in read(OLD / "固定回放对照.json")["原样B"][:BATCHES] for i in batch
    ]
    online = [i for i in orig if i >= DEMOS]
    assert len(orig) == TRAIN_LENGTH and len(online) == N_ON
    train = [x for x in segments if x["分次累计抽样"]["130"]]
    assert len(train) == WARM
    inits = sorted({x["初态"] for x in train})
    assert inits == [4, 5, 7, 9, 10, 12, 13]
    rng = random.Random(SEED)
    ranges = {
        group: []
        for group in (
            "train_demo",
            "train_online",
            "val_demo",
            "val_online",
            "val_seen_online",
        )
    }
    groups = {}
    phases = {}
    full = set()
    interior = set()
    cell = {}
    on_edges = {}

    def register(group, ep, start, end, edges, init=None):
        assert 0 <= start < end <= DEMOS + 12353
        assert (
            group == "val_demo"
            and edges == []
            or len(edges) == 3
            and 0 < edges[0] < edges[1] < edges[2] < end - start
        )
        ranges[group].append([start, end])
        for k, (a, b) in enumerate(zip([0, *edges], [*edges, end - start])):
            for t in range(a, b):
                i = start + t
                assert i not in groups
                groups[i] = group
                phases[i] = k if edges else None
                if init is not None:
                    cell[i] = (init, k)
                if i + 10 <= end:
                    full.add(i)
                if t + 10 <= b:
                    interior.add(i)

    start = train_end = 0
    for row in records[:30]:
        j = row["示范"]
        end = start + row["步数"]
        register(
            "train_demo" if j < 25 else "val_demo", j, start, end, demo_edges.get(j, [])
        )
        start = end
        if j == 24:
            train_end = end
    assert start == DEMOS and train_end == 4482
    ids = {g: [] for g in ranges}
    ids["train_demo"] = list(range(25))
    ids["val_demo"] = list(range(25, 30))
    for s in segments:
        j = s["局"]
        row = log[j - 1]
        init = row["init_id"]
        assert row["success"] and row["steps"] == s["完成"] and init == s["初态"]
        g = (
            "train_online"
            if s in train
            else ("val_seen_online" if init in inits else "val_online")
        )
        ids[g].append(j)
        end = DEMOS + row["step"]
        edges = [s[k] for k in ("接近", "提起", "入屉")]
        on_edges[j] = edges
        register(g, j, end - row["steps"], end, edges, init)
    assert ids["val_online"] == [40, 54, 56, 61, 64, 66]
    assert all(groups[i] == "train_online" for i in online)
    val_ranges = sorted(
        r for k, arr in ranges.items() for r in arr if k.startswith("val")
    )
    split = dict(
        **ids,
        train_inits=inits,
        val_inits=[0, 1, 3, 6],
        val_ranges=val_ranges,
        ranges=ranges,
        demo_edges=demo_edges,
        online_edges=on_edges,
    )
    demos = [
        i if i < train_end else rng.randrange(train_end) for i in orig if i < DEMOS
    ]
    extra = [rng.randrange(train_end) for _ in online]
    demo_f = Counter(phases[i] for i in demos)
    target = round_counts([demo_f[k] for k in range(4)], N_ON)
    group_counts = Counter(cell[i] for i in online)
    raw = [[group_counts[z, k] for k in range(4)] for z in inits]
    rows = list(map(sum, raw))
    cols = list(map(sum, zip(*raw)))
    balanced = round_counts([1] * len(inits), N_ON)
    counts = {
        "E2": raw,
        "E3": fit(raw, balanced, cols),
        "E4": fit(raw, rows, target),
        "E5": fit(raw, balanced, target),
    }
    data = {"E1": extra, "E2": online}
    # 每格按原抽样频率成比例缩放。对同频窗口打散并固定取整并列顺序。
    for name in ("E3", "E4", "E5"):
        retained, add, empty = [None] * N_ON, [], []
        for z, init in enumerate(inits):
            for k in range(4):
                slots = [u for u, i in enumerate(online) if cell[i] == (init, k)]
                c = Counter(online[u] for u in slots)
                order = list(c)
                random.Random(SEED + init * 10 + k).shuffle(order)
                q = round_counts([c[i] for i in order], counts[name][z][k])
                need = Counter(dict(zip(order, q)))
                rng.shuffle(slots)
                for u in slots:
                    if need[online[u]]:
                        retained[u] = online[u]
                        need[online[u]] -= 1
                    else:
                        empty.append(u)
                add.extend(need.elements())
        assert len(empty) == len(add)
        rng.shuffle(add)
        for u, i in zip(empty, add):
            retained[u] = i
        assert set(retained) <= set(online)
        actual = Counter(cell[i] for i in retained)
        assert [[actual[z, k] for k in range(4)] for z in inits] == counts[name]
        data[name] = retained
    draws = {k: [] for k in data}
    for cycle in range(4):
        d = demos.copy()
        idx = list(range(N_ON))
        rng.shuffle(d)
        rng.shuffle(idx)
        for step in range(BATCHES):
            m = (step + 1) * N_ON // BATCHES - step * N_ON // BATCHES
            assert m in (16, 17)
            where = set(rng.sample(range(65), m))
            layout = [
                (idx.pop(), None) if k in where else (None, d.pop()) for k in range(65)
            ]
            for name in draws:
                draws[name].append(
                    [data[name][u] if u is not None else x for u, x in layout]
                )
        assert not d and not idx
    for name, rows_draw in draws.items():
        assert len(rows_draw) == 520
        for i in range(0, 520, BATCHES):
            slab = [n for batch in rows_draw[i : i + BATCHES] for n in batch]
            assert Counter(slab) == Counter(demos + data[name])
            assert all(groups[n].startswith("train") for n in slab)
    train_roots = {
        "train_demo": set(demos),
        "train_online": set.intersection(*(set(data[z]) for z in counts)),
    }
    probe = {}
    eligible = {}
    prng = random.Random(SEED + 1)
    for group in ranges:
        choices = {i for i in full if groups[i] == group}
        if group in train_roots:
            choices &= train_roots[group]
        eligible[group] = choices
        probe[group] = prng.sample(sorted(choices), 120)
    probe["phase"] = {}
    for k, label in enumerate(PHASES):
        phase = {}
        for src in ("demo", "online"):
            candidates = sorted(
                i for i in eligible["train_" + src] if i in interior and phases[i] == k
            )
            assert len(candidates) >= 24, (k, src, len(candidates))
            phase[src] = prng.sample(candidates, min(96, len(candidates)))
        probe["phase"][label] = phase
    plan = dict(draws=draws, probe=probe, split=split)
    stats = {
        "固定种子": SEED,
        "划分": split,
        "每轮在线原频次": dict(zip(inits, rows)),
        "每轮在线均衡": dict(zip(inits, balanced)),
        "每轮专家量": len(demos),
        "替换原验证示范位数": sum(train_end <= i < DEMOS for i in orig),
        "专家阶段起点": dict(zip(PHASES, [demo_f[k] for k in range(4)])),
        "原在线阶段起点": dict(zip(PHASES, cols)),
        "目标在线阶段起点": dict(zip(PHASES, target)),
        "初态按行阶段按列": counts,
        "每轮在线不同起点": {k: len(set(data[k])) for k in counts},
        "每轮共同在线起点": len(train_roots["train_online"]),
        "阶段诊断窗数": {
            k: {src: len(arr) for src, arr in v.items()}
            for k, v in probe["phase"].items()
        },
        "原始抽样摘要": hashlib.sha256(
            (OLD / "固定回放对照.json").read_bytes()
        ).hexdigest(),
    }
    return plan, stats


if __name__ == "__main__":
    demo = read(HERE / "动作分歧/demo.json")
    records = read(OLD / "示范与成功局.json")[:25]
    assert all(demo[str(j)][3:] == [x["步数"], 0] for j, x in enumerate(records))
    plan, stats = main({j: demo[str(j)][:3] for j in range(25)})
    payload = (
        json.dumps(plan, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode()
    stats["plan_sha256"] = hashlib.sha256(payload).hexdigest()
    audit = (json.dumps(stats, ensure_ascii=False, indent=2) + "\n").encode()
    for file, blob in (("plan.json", payload), ("计划核验.json", audit)):
        p = HERE / file
        if p.exists():
            assert p.read_bytes() == blob, f"{file} 与固定计划不符"
        else:
            p.write_bytes(blob)
    print({k: v for k, v in stats.items() if k not in ("划分", "初态按行阶段按列")})
