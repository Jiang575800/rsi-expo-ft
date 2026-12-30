"""仅用固定池训练轨迹，计算同阶段动作差异、位置分数和原曝光配平遮罩。"""

import os

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
)
from pathlib import Path
from collections import Counter, defaultdict
import base64, hashlib, io, json, math, random, zipfile, zlib
import numpy as np

ROOT = Path(__file__).resolve().parent
VAULT = next(p for p in ROOT.parents if (p / "00_HOME.md").is_file())
SEG = ROOT.parents[1] / "任务5成功局动作质量-20261214"
BRANCH = ROOT.parents[1] / "任务5同状态闭环分支-20261216"
PLAN = ROOT.parent / "plan.json"
PHASES = ("接近", "近物", "搬运", "关屉")
DEMO = list(range(25))
ONLINE = [2, 3, 4, 5, 9, 10, 11, 12, 13, 15, 20, 25, 29]
SEED = 20261216
HORIZONS = [1, 5, 10]
NAMES = ("平移", "旋转", "夹爪异号")
SOURCE = ("专家配专家", "在线配专家", "在线配在线", "在线配不同初态在线")


def read(f):
    return json.loads(f.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, x, pretty=False):
    dest = ROOT / name
    dest.write_text(
        json.dumps(
            x,
            ensure_ascii=False,
            allow_nan=False,
            indent=2 if pretty else None,
            separators=None if pretty else (",", ":"),
        )
        + "\n"
    )


def online_data():
    # 只取锁定训练局。归档元数据校验与分数计算分开。
    m = read(SEG / "证据清单.json")
    trace = VAULT / m["收录位置"] / "复演原始输出.log"
    assert sha(trace) == m["散列"][trace.name]
    buf = defaultdict(str)
    rec = {}
    for line in trace.read_text().splitlines():
        if line.startswith("XYZ "):
            _, j, offset, s = line.split()
            j = int(j)
            if j not in ONLINE:
                continue
            assert len(buf[j]) == int(offset)
            buf[j] += s
        elif line.startswith("DATA "):
            x = json.loads(line[5:])
            if x["训练局"] in ONLINE:
                rec[x["训练局"]] = x
    manifest = read(BRANCH / "证据清单.json")
    archive = VAULT / manifest["归档"]
    assert sha(archive) == manifest["SHA256"]
    data = {}
    with (
        zipfile.ZipFile(archive) as z,
        np.load(io.BytesIO(z.read("original.npz"))) as a,
    ):
        for j in ONLINE:
            actions, states = a[f"a{j}"], a[f"s{j}"]
            assert hashlib.sha256(actions.tobytes()).hexdigest() == rec[j]["动作散列"]
            raw = np.frombuffer(
                zlib.decompress(base64.b64decode(buf[j])), dtype="<i2"
            ).reshape(-1, 19)
            trace = raw.cumsum(axis=0) / 10000.0
            assert len(trace) == len(actions) + 1
            x = trace[:-1].copy()
            assert (
                np.max(np.abs(x[:, [0, 1, 2, 9, 10]] - states[:, [0, 1, 2, 6, 7]]))
                < 0.000051
            )
            assert rec[j]["本体最大误差"] == 0
            data[j] = (actions, x, rec[j]["初态"])
    return data


def load():
    plan = read(PLAN)
    ss = plan["split"]
    assert ss["train_demo"] == DEMO and ss["train_online"] == ONLINE
    assert (
        sha(ROOT / "demo.npz")
        == "f6c7c74598e21aa23ea8f73100afb08b4f912eb4e4a714510653067e2273e0a5"
    )
    assert (
        sha(ROOT / "demo.json")
        == "8d72bbb8bb26cf3439d32095e09f67a22ccbf5f6cf666f928e5b0137d995ba00"
    )
    demo = read(ROOT / "demo.json")
    online = online_data()
    meta = []
    xx = []
    aa = []
    with np.load(ROOT / "demo.npz") as raw:
        for kind in ("train_demo", "train_online"):
            expert = kind == "train_demo"
            for j, (start, stop) in zip(ss[kind], ss["ranges"][kind], strict=True):
                edges = ss["demo_edges" if expert else "online_edges"][str(j)]
                if expert:
                    a, x, init = raw[f"a{j}"], raw[f"x{j}"], -1
                    assert demo[str(j)] == [*edges, len(a), 0.0]
                else:
                    a, x, init = online[j]
                    assert init in ss["train_inits"]
                n = len(a)
                assert n == stop - start and x.shape == (n, 19) and a.shape == (n, 7)
                assert 0 < edges[0] < edges[1] < edges[2] < n
                xx.append(x)
                aa.append(a)
                for t in range(n):
                    k = sum(t >= p for p in edges)
                    meta.append(
                        (
                            expert,
                            j,
                            init,
                            t,
                            start + t,
                            stop - 1,
                            k,
                            n - t,
                            (edges + [n])[k] - t,
                        )
                    )
    m = np.array(meta, dtype=np.int32)
    assert np.all(np.diff(m[:, 4]) > 0)
    for lo, hi in ss["val_ranges"]:
        assert not np.any((m[:, 4] >= lo) & (m[:, 4] < hi))
    for name in ("E2", "E5"):
        assert set(np.ravel(plan["draws"][name])) <= set(m[:, 4])
    x = np.vstack(xx)
    a = np.vstack(aa).astype(np.float64)
    assert np.isfinite(x).all() and np.isfinite(a).all()
    # 手与物体四元数均为 xyzw，相反符号代表同一转动。
    for lo in (11, 15):
        q = x[:, lo : lo + 4]
        lengths = np.linalg.norm(q, axis=1)
        assert max(abs(lengths - 1)) < 0.0002
        q /= lengths[:, None]
    return plan, m, x, a


def distance(x, y):
    # 带单位尺度的物理距离。各角度用四元数最短转角。
    def enc(v):
        return np.concatenate(
            [
                v[:, :3] / 0.05,
                v[:, 3:6] / 0.05,
                (v[:, :3] - v[:, 3:6]) / 0.025,
                v[:, 6:9] / 0.025,
                v[:, 9:11] / 0.01,
            ],
            axis=1,
        )

    p, q = enc(x), enc(y)
    dd = (p * p).sum(1)[:, None] + (q * q).sum(1)[None, :] - 2 * p @ q.T
    for lo, scale in ((11, 0.35), (15, 0.52)):
        dot = np.clip(abs(x[:, lo : lo + 4] @ y[:, lo : lo + 4].T), 0, 1)
        dd += (2 * np.arccos(dot) / scale) ** 2
    return np.sqrt(np.maximum(dd, 0))


def nn(rows, refs, m, x, kind):
    # 每条候选轨迹仅保留距离最近的一帧。先排除同轨，再取三个不同轨迹的近邻。
    idx = []
    scores = []
    for j in np.unique(m[refs, 1]):
        ref = refs[m[refs, 1] == j]
        d = distance(x[rows], x[ref])
        if kind in (0, 2):
            d[m[rows, 1] == j] = np.inf
        if kind == 3:
            d[m[rows, 2] == m[ref[0], 2]] = np.inf
        winner = np.argmin(d, axis=1)
        idx.append(ref[winner])
        scores.append(d[np.arange(len(rows)), winner])
    idx, scores = np.stack(idx, axis=1), np.stack(scores, axis=1)
    best = np.argsort(scores, axis=1, kind="stable")[:, :3]
    ref = np.take_along_axis(idx, best, axis=1)
    d = np.take_along_axis(scores, best, axis=1)
    assert np.isfinite(d).all()
    if kind != 1:
        assert not np.any(m[rows, 1, None] == m[ref, 1])
    return ref, d


def differences(a, rows, ref, h):
    # 平移旋转逐步三维 L2 差，夹爪异号率；每个近邻先对 h 步取均值。
    aa = a[rows[:, None] + np.arange(h)[None, :]][:, None, :, :]
    b = a[ref[:, :, None] + np.arange(h)[None, None, :]]
    q = aa - b
    return np.stack(
        [
            np.linalg.norm(q[:, :, :, :3], axis=-1).mean(-1),
            np.linalg.norm(q[:, :, :, 3:6], axis=-1).mean(-1),
            ((aa[:, :, :, 6] > 0) != (b[:, :, :, 6] > 0)).mean(-1),
        ],
        axis=2,
    )


def stat(x):
    v = np.asarray(x)
    return [round(float(i), 5) for i in v]


def metric(x):
    return {k: round(float(v), 5) for k, v in zip(NAMES, x)}


def run_matches(m, x, a):
    got = {}
    masks = {}
    for h in HORIZONS:
        for phase in range(4):
            e = np.flatnonzero((m[:, 0] == 1) & (m[:, 6] == phase) & (m[:, 7] >= h))
            o = np.flatnonzero((m[:, 0] == 0) & (m[:, 6] == phase) & (m[:, 7] >= h))
            for kind, (rows, refs) in enumerate(((e, e), (o, e), (o, o), (o, o))):
                ref, d = nn(rows, refs, m, x, kind)
                v = differences(a, rows, ref, h)
                assert (m[ref, 7] >= h).all()
                if kind == 0:
                    # 同阶段、同长度的专家自配给出匹配界限。
                    dlim = float(np.quantile(d[:, 2], 0.9))
                    bins = np.unique(np.quantile(d[:, 2], np.arange(1, 10) / 10))
                ok = d[:, 2] <= dlim
                got[h, phase, kind] = {
                    "rows": rows,
                    "ref": ref,
                    "d": d,
                    "v": v,
                    "ok": ok,
                    "bins": np.searchsorted(bins, d[:, 2], side="left"),
                    "limit": dlim,
                }
                if h == 1 and kind == 1:
                    for k, r in enumerate(rows):
                        masks[int(r)] = dict(
                            matched=bool(ok[k]),
                            distance=float(d[k, 2]),
                            neighbors=m[ref[k], 4].tolist(),
                        )
    return got, masks


def position_scores(m, got, meta):
    scores = {}
    for p in range(4):
        ee, oe = got[1, p, 0], got[1, p, 1]
        for b in np.unique(oe["bins"]):
            baseline = ee["v"][ee["bins"] == b]
            assert len(baseline) > 0
            # 每个候选分别取三维欧氏差，均分三条参考轨迹。
            s = np.quantile(baseline.mean(1)[:, :2], 0.75, axis=0)
            assert np.all(s > 0)
            for i in np.flatnonzero(oe["bins"] == b):
                r = int(oe["rows"][i])
                v = oe["v"][i].mean(0)
                score = float(np.sqrt(((v[:2] / s) ** 2).sum() + (2 * v[2]) ** 2))
                _, j, init, t, row, end, k, _, _ = map(int, m[r])
                scores[row] = dict(
                    row=row,
                    j=j,
                    t=t,
                    init=init,
                    end=end,
                    phase=PHASES[k],
                    score=round(score, 8),
                    matched=meta[r]["matched"],
                    distance=round(meta[r]["distance"], 6),
                    expert_rows=meta[r]["neighbors"],
                    expert_bin=int(b) + 1,
                    d_xyz=round(v[0], 7),
                    d_rot=round(v[1], 7),
                    d_grip=round(v[2], 7),
                )
    assert len(scores) == 2200
    return dict(sorted(scores.items()))


def exposure(draws, scores):
    # 终步填充与上一段回放的下一局绝不能串号。
    periods = []
    for beg in range(0, len(draws), 130):
        c = Counter()
        for batch in draws[beg : beg + 130]:
            for s in batch:
                if s < 5399:
                    continue
                for k in range(10):
                    c[min(s + k, scores[s]["end"])] += 1
        periods.append(c)
    assert len(periods) == 4 and all(c == periods[0] for c in periods)
    assert sum(periods[0].values()) == 21520
    return periods[0]


def random_subset(pool, k, tgt, exposures, rng):
    # 对满足指定位置数和总曝光数的子集均匀抽样。
    paths = [{(0, 0): 1}]
    for i in pool:
        dd = paths[-1].copy()
        for (n, s), ways in paths[-1].items():
            t = s + exposures[i]
            if n < k and t <= tgt:
                dd[n + 1, t] = dd.get((n + 1, t), 0) + ways
        paths.append(dd)
    ans = []
    ways = paths[-1][k, tgt]
    for i in reversed(range(len(pool))):
        ways_omit = paths[i].get((k, tgt), 0)
        if rng.randrange(paths[i + 1][k, tgt]) >= ways_omit:
            ans.append(pool[i])
            k -= 1
            tgt -= exposures[pool[i]]
    assert k == tgt == 0
    return ans, ways


def mask_rows(scores, expo, seed):
    eligible = defaultdict(list)
    for row, x in scores.items():
        if x["matched"] and row != x["end"] and expo[row] > 0:
            eligible[x["j"], x["phase"]].append(row)
    rng = random.Random(seed)
    masks = {"E6": [], "E7": []}
    groups = []
    for (j, p), pool in sorted(eligible.items()):
        k = math.floor(0.10 * len(pool) + 0.5)
        high = sorted(pool, key=lambda row: (-scores[row]["score"], row))[:k]
        tgt = sum(expo[i] for i in high)
        control, ways = random_subset(pool, k, tgt, expo, rng)
        assert len(set(high)) == len(set(control)) == k
        assert sum(expo[i] for i in control) == tgt
        masks["E6"].extend(high)
        masks["E7"].extend(control)
        groups.append(
            dict(
                j=j,
                phase=p,
                eligible=len(pool),
                k=k,
                exposure=tgt,
                choices=ways,
                shared=len(set(high) & set(control)),
            )
        )
    for arm in masks:
        masks[arm].sort()
    h, l = masks.values()
    shared = sorted(set(h) & set(l))
    assert all(
        scores[i]["matched"] and i < scores[i]["end"] and expo[i] > 0
        for i in set(h + l)
    )
    assert Counter((scores[i]["j"], scores[i]["phase"]) for i in h) == Counter(
        (scores[i]["j"], scores[i]["phase"]) for i in l
    )

    def sumexp(rows):
        return sum(expo[i] for i in rows)

    assert sumexp(h) == sumexp(l)
    eligible_rows = [i for rows in eligible.values() for i in rows]
    info = dict(
        随机种子=seed,
        有效候选位置数=len(eligible_rows),
        每组屏蔽位置数=len(h),
        每组屏蔽曝光数=sumexp(h),
        每轮在线曝光总数=sumexp(expo),
        两组共同位置数=len(shared),
        共同曝光数=sumexp(shared),
        有效候选曝光数=sumexp(eligible_rows),
        轨迹阶段组数=len(groups),
        有屏蔽组数=sum(1 for r in groups if r["k"] > 0),
        E6和E7按曝光加权均分=stat(
            [sum(scores[i]["score"] * expo[i] for i in v) / sumexp(v) for v in (h, l)]
        ),
        E6和E7平均第三近邻距离=stat(
            [np.mean([scores[i]["distance"] for i in v]) for v in (h, l)]
        ),
    )
    return masks, info, groups


def describe_one(got, m, h, phase):
    # 只在四类匹配都有样本的专家距离分箱上作同权比较，目标权重固定为在线配专家的保留窗口分布。
    q = [got[h, phase, k] for k in range(4)]
    valid = [z["ok"] for z in q]
    common = sorted(set.intersection(*[set(z["bins"][z["ok"]]) for z in q]))
    w = np.asarray([sum(q[1]["bins"] == i) for i in common], float)
    out = {}
    for name, z in zip(SOURCE, q):
        ok = z["ok"]
        avg = z["v"].mean(1)
        idx = z["bins"]
        use = ok & np.isin(idx, common)
        within = (m[z["rows"], 8] >= h) & (m[z["ref"], 8] >= h).all(1)
        vals = np.vstack([avg[idx == b].mean(0) for b in common])
        row = dict(
            候选起点数=len(ok),
            匹配通过=int(ok.sum()),
            共同距离箱保留=int(use.sum()),
            调整后=metric(np.average(vals, axis=0, weights=w)),
            未调整=metric(avg[ok].mean(0)),
            第三近邻中位距离=round(float(np.median(z["d"][ok, 2])), 5),
            三条参考及查询都未跨阶段=int((ok & within).sum()),
        )
        if (ok & within).any():
            row["阶段内完整窗未调整"] = metric(avg[ok & within].mean(0))
        out[name] = row
    return dict(
        界限=round(q[0]["limit"], 5), 共同分箱=[int(i + 1) for i in common], 样本=out
    )


def describe(got, m, h):
    phases = {PHASES[p]: describe_one(got, m, h, p) for p in range(4)}
    totals = {}
    for name in SOURCE:
        group = [r["样本"][name] for r in phases.values()]
        n = [r["样本"][SOURCE[1]]["共同距离箱保留"] for r in phases.values()]
        vals = [list(r["调整后"].values()) for r in group]
        totals[name] = dict(
            候选起点数=sum(r["候选起点数"] for r in group),
            匹配通过=sum(r["匹配通过"] for r in group),
            共同距离箱保留=sum(r["共同距离箱保留"] for r in group),
            调整后=metric(np.average(vals, axis=0, weights=n)),
        )
    return dict(汇总=totals, 按阶段=phases)


def main():
    plan, m, x, a = load()
    got, meta = run_matches(m, x, a)
    scores = position_scores(m, got, meta)
    masks = {}
    settings = {}
    groups = {}
    for arm in ("E2", "E5"):
        expo = exposure(plan["draws"][arm], scores)
        for i, r in scores.items():
            r[arm] = expo[i]
        masks[arm], settings[arm], groups[arm] = mask_rows(scores, expo, SEED)
    write("masks.json", masks)
    write("scores.json", list(scores.values()))
    write("mask_checks.json", groups, True)
    summary = {
        "清单SHA256": sha(PLAN),
        "训练专家轨迹数": len(DEMO),
        "训练在线轨迹数": len(ONLINE),
        "训练在线初态数": len(set(m[m[:, 0] == 0, 2])),
        "说明": "只使用训练池，原始动作指令的平移、旋转三维欧氏距离与夹爪符号不同比例。三个不同轨迹近邻平均，匹配从同阶段起步，5、10 步窗排除终点填充。调整后按共同状态距离箱与阶段匹配到在线配专家的样本组成。",
        "按步长": {h: describe(got, m, h) for h in HORIZONS},
        "遮罩": settings,
        "遮罩SHA256": sha(ROOT / "masks.json"),
        "逐位置SHA256": sha(ROOT / "scores.json"),
    }
    write("summary.json", summary, True)
    for h in HORIZONS:
        print(h, summary["按步长"][h]["汇总"])
    print(settings)


if __name__ == "__main__":
    main()
