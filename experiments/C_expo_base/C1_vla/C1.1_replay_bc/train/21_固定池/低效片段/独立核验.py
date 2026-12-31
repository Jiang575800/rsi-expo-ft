"""用保留轨迹逐行反推曝光，重算几何量和专家分位，再调用真实训练权重代码。无 GPU。"""
import csv
import json
import math
import sys
import io
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from 生成遮罩 import matched_random, dv, np
from maskloss import weights_for_run


def verify_sampler():
    # 在可枚举的小池上检验随机对子集的概率与回溯。
    class Pick(Random):
        def __init__(self, rank, choices):
            self.rank, self.choices = rank, choices

        def randrange(self, n):
            assert n == self.choices
            return self.rank

    def pieces(selection):
        a = sorted(selection)
        return 1 + sum(t - s != 1 for s, t in zip(a, a[1:]))

    checked = 0
    for pool in (list(range(9)), [2, 3, 4, 6, 8, 9, 10, 11, 13, 14]):
        mass = {i: 1 + (i % 3) for i in pool}
        for target in combinations(pool, 3):
            controls = [s for s in combinations(sorted(set(pool) - set(target)), len(target))
                        if sum(mass[x] for x in s) == sum(mass[x] for x in target)]
            if len(controls) < 2:
                assert matched_random(pool, target, mass, Random(0)) is None
            else:
                k = sorted(abs(pieces(t) - pieces(target)) for t in controls)[1]
                valid = {s for s in controls if abs(pieces(s) - pieces(target)) <= k}
                ans = [matched_random(pool, target, mass, Pick(i, len(valid))) for i in range(len(valid))]
                assert {tuple(v[0]) for v in ans} == valid
                assert all(v[1:] == (len(valid), k) for v in ans)
            checked += 1
    return checked


def audit():
    summary = dv.read(ROOT / "summary.json")
    assert summary["屏蔽清单散列"] == dv.sha(ROOT / "masks.json")
    assert summary["逐位置分数散列"] == dv.sha(ROOT / "scores.json")
    assert summary["生成程序散列"] == dv.sha(ROOT / "生成遮罩.py")
    plan, m, x, a = dv.load()
    split = plan["split"]
    expert = set(split["train_demo"])
    actors = set(split["train_online"])
    assert not expert.intersection(split["val_demo"])
    assert not actors.intersection(split["val_online"] + split["val_seen_online"])
    masks = {k: set(v) for k, v in dv.read(ROOT / "masks.json")["E2"].items()}
    excluded = set(dv.read(ROOT.parent / "动作分歧" / "masks.json")["E2"]["E6"])
    assert masks["E8"].isdisjoint(masks["E9"])
    assert excluded.isdisjoint(masks["E8"] | masks["E9"])
    scores = {i["row"]: i for i in dv.read(ROOT / "scores.json")}
    assert set(scores) == set(m[m[:, 0] == 0, 4]) and len(scores) == 2200

    # 独立计算训练专家的所有开爪五步窗。不同来源的 episode 数字编号可能相同，必须联合索引。
    refs = defaultdict(list)
    checked = set()
    for i in range(len(m)-5):
        src, j, init, t, row, last, stage, *_ = map(int, m[i])
        if row + 5 > last:
            continue
        assert int(m[i+5, 4]) == row + 5
        assert int(m[i+5, 1]) == j
        if any(a[i-t:i+5, 6] > 0) or m[i+4, 6] > 1:
            continue
        dist = math.dist(x[i, :3], x[i, 3:6]) * 1000
        progress = dist - math.dist(x[i+5, :3], x[i+5, 3:6]) * 1000
        length = sum(1000*math.dist(x[z, :3], x[z+1, :3]) for z in range(i, i+5))
        ratio = progress / max(length, 20)
        b = 6 if t < 5 else bisect_right([40,80,150,250,320], dist)
        if src:
            assert j in expert
            refs[b].append(ratio)
        else:
            assert j in actors
            s = scores[row+2]
            checked.add(row+2)
            assert (s["j"], s["t"], s["phase"]) == (j, t+2, dv.PHASES[m[i+2, 6]])
            assert s["bin"] == b
            rank = sum(v <= ratio for v in refs[b])/len(refs[b])
            assert abs(rank - s["pct"]) < 1e-10
            assert abs(ratio - s["efficiency"]) < 1e-10
            assert s["matched"] == (s["E2"] > 0 and s["row"] not in excluded)
            if s["row"] in masks["E8"]:
                assert rank <= .25
    assert len(checked) == summary["截断前在线五步窗数"]
    assert checked == {i for i in scores if scores[i]["score"] is not None}
    assert all(scores[r]["matched"] for r in masks["E8"] | masks["E9"])
    assert all(len(refs[b]) == summary["参照"][str(b)]["五步窗数"] for b in range(7))

    # 按轨迹切边逐位置反推十步窗来自哪些起点，末步重复计入所有填充。
    end = {}
    begin = {}
    for kind in ("train_demo", "train_online"):
        for lo, hi in split["ranges"][kind]:
            for r in range(lo, hi):
                end[r], begin[r] = hi - 1, lo

    def layer(idx):
        s = scores[idx]
        return (s["j"], s["phase"], s["start_mm"] >= 200, s["knn_matched"])

    assert Counter(layer(i) for i in masks["E8"]) == Counter(layer(i) for i in masks["E9"])
    for cycle in range(4):
        starts = Counter(r for batch in plan["draws"]["E2"][cycle*130:cycle*130+130] for r in batch)
        assert set(starts) <= set(end)
        def count(r):
            return sum(starts[t] * (10-(r-t) if end[r] == r else 1) for t in range(max(r-9,begin[r]),r+1))
        real = {r: count(r) for r in end}
        assert sum(real.values()) == 84500
        assert sum(real[r] for r in scores) == 21520
        assert all(real[r] == s["E2"] for r, s in scores.items())
        for lo, hi in split["val_ranges"]:
            assert not any(r in end for r in range(lo, hi))

        def mass(tag):
            c = Counter()
            for r in masks[tag]:
                c[layer(r)] += real[r]
            return c
        assert mass("E8") == mass("E9")
        assert mass("E8").total() == summary["E8"]["曝光数"] == summary["E9"]["曝光数"]

    res = []
    for seed in (42, 142, 242):
        for stop in (130, 260, 520):
            if seed == 242 and stop == 520:
                continue  # 原对照只完成到 260
            draws = np.asarray(plan["draws"]["E2"][:stop], dtype=np.int32)
            if seed != 42:
                rng = np.random.default_rng(seed)
                for i in range(0, stop, 130):
                    rng.shuffle(draws[i:i+130], axis=0)
            for arm in ("E8", "E9"):
                w, log = weights_for_run(draws, split, ROOT, "E2", arm)
                zeros = np.array([[[min(int(r)+k, end[r]) in masks[arm] for k in range(10)]
                                   for r in batch] for batch in draws])
                assert np.array_equal(zeros, w == 0)
                assert int(zeros.sum()) == stop // 130 * summary[arm]["曝光数"]
                assert np.all(w[draws < 5399] == 1)
                per = zeros.sum((1, 2))
                res.append([arm, seed, stop, len(masks[arm]), int(per.sum()), log["每轮屏蔽曝光数"],
                            int(per.max()), round(float(w.max()), 6), log["训练权重散列"]])
    rows = io.StringIO(newline="")
    out = csv.writer(rows, lineterminator="\n")
    out.writerow(["组", "训练种子", "更新次数", "屏蔽真实动作", "训练总屏蔽次数", "每轮屏蔽次数", "单批最大屏蔽次数", "最大剩余权重", "训练权重SHA256"])
    out.writerows(res)
    p = ROOT / "实际权重核验.csv"
    if p.exists():
        assert p.read_text() == rows.getvalue()
    else:
        p.write_text(rows.getvalue())
    print("训练窗口和留出隔离核验通过，实际训练权重组合", len(res))


if __name__ == "__main__":
    print("随机对照动态规划与穷举一致，核对样例", verify_sampler())
    audit()
