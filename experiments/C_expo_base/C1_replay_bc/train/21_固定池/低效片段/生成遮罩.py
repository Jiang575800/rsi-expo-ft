"""E8/E9。用五步手物几何变化筛查接近效率，仅选择在线训练局，按原动作行配平。"""

import json
import random
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "动作分歧"
sys.path.insert(0, str(SOURCE))
import divergence as dv
import numpy as np

SEED = 20261217
BINS = [40, 80, 150, 250, 320]
INPUT = {
    "plan.json": "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0",
    "动作分歧/divergence.py": "ad4ae4c59c6714ec3dc721aa9bfa0aa92e7adc2d3856c8e39d0f4c26362e1056",
    "动作分歧/masks.json": "6eef9506f1592c4af65f01a92143e7a45a69bb96fde6985fb30e63b4ba2372b9",
    "动作分歧/scores.json": "7d4d0e702643e82bb88874c960cc32e25004b04edea47c801741f739758c8ca6",
}


def write(name, obj):
    p = ROOT / name
    raw = (json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
    # 已交付的样本不可在复算时被静默替换。
    if p.exists():
        assert p.read_bytes() == raw, f"{p.name} 与本次复算不一致，请另行复查"
    else:
        p.write_bytes(raw)


def score_windows(plan, m, x, a):
    # x[t] 是动作 t 执行之前的状态。五步 t-2..t+2，终态 t+3。
    refs = defaultdict(list)
    online, cutoffs = {}, {}
    for expert, ids in [(1, dv.DEMO), (0, dv.ONLINE)]:
        for j in ids:
            k = np.flatnonzero((m[:, 0] == expert) & (m[:, 1] == j))
            assert np.array_equal(m[k, 3], np.arange(len(k)))
            edges = plan["split"]["demo_edges" if expert else "online_edges"][str(j)]
            close = int(np.flatnonzero(a[k, 6] > 0)[0])
            cut = min(close, edges[1])
            assert cut < len(k) and (a[k[:cut], 6] <= 0).all()
            h = x[k, :3] * 1000.0
            d = np.linalg.norm(h - x[k, 3:6] * 1000.0, axis=1)
            if not expert:
                cutoffs[j] = cut
            for t in range(2, cut - 2):
                row = int(m[k[t], 4])
                start = t - 2
                length = float(np.linalg.norm(np.diff(h[start:start+6], axis=0), axis=1).sum())
                progress = float(d[start] - d[start+5])
                eff = progress / max(length, 20.0)
                # 单列启动的五个起点，随后分档。档位只由训练姿态决定。
                bucket = 6 if start < 5 else int(np.searchsorted(BINS, d[start], side="right"))
                if expert:
                    refs[bucket].append((j, eff))
                else:
                    online[row] = {
                        "bin": bucket, "start_mm": float(d[start]), "progress_mm": progress,
                        "path_mm": length, "efficiency": eff, "first_close_or_lift": cut,
                    }
    cal = {}
    for b in range(7):
        obs = refs[b]
        values = [v for _, v in obs]
        ids = sorted(set(j for j, _ in obs))
        assert len(ids) >= 5 and len(values) >= 25
        cal[b] = dict(训练专家局=ids, 五步窗数=len(obs), 下四分位=float(np.quantile(values, .25)))
    for v in online.values():
        ref = refs[v["bin"]]
        v["pct"] = sum(e <= v["efficiency"] for _, e in ref) / len(ref)
    return online, cal, cutoffs


def runs(rows):
    group = set(rows)
    return sum(r - 1 not in group for r in rows)


def matched_random(pool, targets, expo, rng):
    """从不含 E8 的候选中，严格配平行数与曝光数，再尽量配平连续段数。"""
    rows = sorted(set(pool) - set(targets))
    k = len(targets)
    goal = sum(expo[i] for i in targets)

    @lru_cache(maxsize=None)
    def count(i, left, mass, blocks, prev):
        if left == 0:
            return int(mass == 0 and blocks == 0)
        if len(rows) - i < left or mass < left or blocks < 0 or blocks > left:
            return 0
        extra = int(not prev or rows[i-1] + 1 != rows[i])
        return count(i+1, left, mass, blocks, False) + count(i+1, left-1, mass-expo[rows[i]], blocks-extra, True)

    ways = [count(0, k, goal, b, False) for b in range(1, k+1)]
    if sum(ways) < 2:
        count.cache_clear()
        return None
    # 至少保留两种可能。若无法精确匹配连续段数，逐级放宽段数距离。
    want = runs(targets)
    for radius in range(k):
        opts = [b for b in range(1, k+1) if abs(b-want) <= radius]
        n = sum(ways[b-1] for b in opts)
        if n >= 2:
            break
    rank = rng.randrange(n)
    for b in opts:
        if rank < ways[b-1]:
            break
        rank -= ways[b-1]
    chosen = []
    prev = False
    for i, r in enumerate(rows):
        omit = count(i+1, k, goal, b, False)
        if rank < omit:
            prev = False
            continue
        rank -= omit
        chosen.append(r)
        b -= int(not prev or rows[i-1] + 1 != r)
        k -= 1
        goal -= expo[r]
        prev = True
    assert k == goal == b == rank == 0
    count.cache_clear()
    return chosen, n, radius


def stratum(v):
    return v["j"], v["phase"], v["knn_matched"], v["start_mm"] >= 200


def choose(pool, data, expo, rng):
    # 排序只读几何效率，分歧评分不参与排序。对照可偶然含其余低效位置。
    poor = sorted([r for r in pool if data[r]["pct"] <= .25], key=lambda r: (data[r]["pct"], r))
    cap = min(len(poor), (len(pool) + 1) // 3)
    for k in range(cap, 0, -1):
        for offset in range(len(poor)-k+1):
            target = poor[offset:offset+k]
            match = matched_random(pool, target, expo, rng)
            if match is not None:
                control, ways, radius = match
                return target, control, ways, radius, offset
    return [], [], 0, 0, 0


def main():
    assert all(dv.sha(ROOT.parent / name) == sha for name, sha in INPUT.items())
    plan, m, x, a = dv.load()
    masks = dv.read(SOURCE / "masks.json")["E2"]
    old = {s["row"]: s for s in dv.read(SOURCE / "scores.json")}
    assert set(old) == set(m[m[:, 0] == 0, 4]) and len(old) == 2200
    expo = dv.exposure(plan["draws"]["E2"], old)
    windows, cal, cutoffs = score_windows(plan, m, x, a)
    data, pools = {}, defaultdict(list)
    for r, s in old.items():
        assert expo[r] == s["E2"]
        v = {k: s[k] for k in ("row", "j", "init", "t", "phase", "end", "E2")}
        v.update(knn_matched=s["matched"], knn_score=s["score"], matched=False, score=None)
        if r in windows:
            v.update(windows[r])
            v["score"] = 1.0 - v["pct"]
            assert v["phase"] in ("接近", "近物") and v["t"] + 2 < cutoffs[v["j"]]
            v["matched"] = r not in masks["E6"] and expo[r] > 0
            if v["matched"]:
                pools[stratum(v)].append(r)
        data[r] = v
    rng = random.Random(SEED)
    results = {"E8": [], "E9": []}
    checks = []
    for group, pool in sorted(pools.items()):
        target, control, ways, radius, offset = choose(pool, data, expo, rng)
        assert len(target) == len(control)
        assert sum(expo[i] for i in target) == sum(expo[i] for i in control)
        results["E8"].extend(target)
        results["E9"].extend(control)
        checks.append(dict(
            分层=group, 候选数=len(pool), 下四分位数=sum(data[i]["pct"] <= .25 for i in pool),
            屏蔽行数=len(target), 每轮屏蔽曝光=sum(expo[i] for i in target),
            排序偏移=offset, 随机对照候选子集数=ways, 连续段数容差=radius,
            E8段数=runs(target), E9段数=runs(control), E8=sorted(target), E9=sorted(control),
        ))
    for rows in results.values():
        rows.sort()
        assert len(set(rows)) == len(rows) and rows
        assert all(data[i]["matched"] and data[i]["t"] + 2 < cutoffs[data[i]["j"]] for i in rows)
        assert set(rows).isdisjoint(masks["E6"])
    assert set(results["E8"]).isdisjoint(results["E9"])
    assert all(data[i]["pct"] <= .25 for i in results["E8"])
    write("scores.json", list(data.values()))
    write("masks.json", {"E2": results})
    write("mask_checks.json", checks)

    def describe(rows):
        count = sum(expo[i] for i in rows)
        def avg(k):
            return round(sum(data[i][k] * expo[i] for i in rows) / count, 5)
        return dict(
            原动作位置数=len(rows), 曝光数=count, 轨迹数=len({data[i]["j"] for i in rows}),
            初态数=len({data[i]["init"] for i in rows}),
            阶段位置数=Counter(data[i]["phase"] for i in rows),
            阶段曝光数={p: sum(expo[i] for i in rows if data[i]["phase"] == p) for p in ("接近", "近物")},
            下四分位位置数=sum(data[i]["pct"] <= .25 for i in rows),
            单步近邻通过数=sum(data[i]["knn_matched"] for i in rows),
            与E6重合位置数=len(set(rows) & set(masks["E6"])),
            与E7重合位置数=len(set(rows) & set(masks["E7"])),
            连续段数=runs(rows),
            曝光加权均值={k: avg(k) for k in ("start_mm", "progress_mm", "path_mm", "efficiency", "pct", "knn_score")},
        )
    summary = dict(
        输入散列=INPUT, 生成程序散列=dv.sha(Path(__file__)),
        屏蔽清单散列=dv.sha(ROOT / "masks.json"), 逐位置分数散列=dv.sha(ROOT / "scores.json"),
        随机种子=SEED, 基线="E2", 训练专家=dv.DEMO, 训练在线=dv.ONLINE, 参照=cal, 首次闭爪或提起=cutoffs,
        截断前在线五步窗数=len(windows), 在线候选位置数=sum(len(v) for v in pools.values()),
        参与对照分层数=sum(bool(v["屏蔽行数"]) for v in checks),
        每轮在线曝光总数=sum(expo.values()), 每轮全部曝光总数=130*65*10,
        E8=describe(results["E8"]), E9=describe(results["E9"]),
    )
    write("summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("截断前在线五步窗数", "在线候选位置数", "参与对照分层数", "E8", "E9")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
