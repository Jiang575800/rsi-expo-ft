"""只用 Python 标准库复核归档和配对。差值均为替代五步减原五步。"""

import csv
import hashlib
import io
import json
import math
import random
import statistics
import struct
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
VAULT = next(p for p in HERE.parents if (p / "00_HOME.md").is_file())
PLAN = {(x["j"], x["t"]): x for x in json.loads((HERE / "plan.json").read_text())}
PHASES = ["接近", "近物", "搬运", "关屉"]
HEAD = [
    "j",
    "t",
    "rep",
    "gpu",
    "log_ok",
    "sft_ok",
    "log_end",
    "sft_end",
    "log_in",
    "sft_in",
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check_archive():
    manifest = json.loads((HERE / "证据清单.json").read_text())
    archive = VAULT / manifest["归档"]
    assert sha(archive.read_bytes()) == manifest["SHA256"]
    with zipfile.ZipFile(archive) as z:
        h = json.loads(z.read("sha.json"))
        assert set(z.namelist()) == set(h["files"]) | {"sha.json"}
        assert all(sha(z.read(f)) == value for f, value in h["files"].items())
        assert all(
            sha((HERE / f).read_bytes()) == value for f, value in h["code"].items()
        )
        assert z.read("plan.json") == (HERE / "plan.json").read_bytes()
        val = json.loads(z.read("validation.json"))
        assert (
            val["refs"] == [val["weight_sha"]] * 2
            and val["weight_sha"]
            == "4f6bb2073c25cd2ee58bd0bb74692bf9bd1bb4749203b361ec20e28fd5d8a47d"
        )
        gpu = [line.split(",") for line in z.read("gpu.csv").decode().splitlines()]
        use = {}
        for g in range(3):
            samples = [int(r[3]) for r in gpu if int(r[2]) == g]
            use[g] = {
                "次数": len(samples),
                "平均": round(statistics.mean(samples), 2),
                "中位": statistics.median(samples),
            }
            pilot = z.read(f"pilot{g}.log").decode()
            assert (
                pilot.count("PILOT ") == 2
                and pilot.count(" True\n") == 2
                and "OK " in pilot
            )
            assert "DONE " in z.read(f"p{g}.log").decode()
        egl = [json.loads(z.read(f)) for f in z.namelist() if f.startswith("egl-")]
        assert len(egl) == 18 and all(
            "A100" in e["renderer"]
            and str(e["egl_device_id"]) == e["cuda_visible_devices"]
            for e in egl
        )
        assert all(b"OK " in z.read(f"w{i}.log") for i in range(15))
        with zipfile.ZipFile(io.BytesIO(z.read("original.npz"))) as original:
            actions = {}
            for (j, _), p in PLAN.items():
                if j in actions:
                    continue
                arr = original.read(f"a{j}.npy")
                assert arr[:8] == b"\x93NUMPY\x01\x00"
                payload = arr[10 + int.from_bytes(arr[8:10], "little") :]
                assert sha(payload) == p["sha"]
                actions[j] = payload
        pairs = [json.loads(line) for line in z.read("pairs.jsonl").splitlines()]
    return (
        pairs,
        actions,
        {
            "利用率": use,
            "权重散列": val["weight_sha"],
            "测试输入卡间最大差": val["max_abs"],
        },
    )


def verify(pairs, actions, complete=True):
    expected = {
        (j, t, k) for (j, t), p in PLAN.items() for k in range(18 if p["anchor"] else 3)
    }
    assert len(PLAN) == 184 and len(expected) == 642
    starts = defaultdict(set)
    after = defaultdict(set)
    seeds = set()
    out = []
    keys = 0
    for pair in pairs:
        j, t, rep, gpu = [pair[h] for h in ("j", "t", "rep", "gpu")]
        assert gpu in (0, 1, 2)
        expected.remove((j, t, rep))
        p = PLAN[j, t]
        a, b = pair["logged"], pair["sft"]
        seed = 202612160 + j * 100000 + t * 100 + rep
        assert a["seed"] == b["seed"] == seed and seed not in seeds
        seeds.add(seed)
        assert a["start"] == b["start"] and a["pose"] == b["pose"]
        if p["pose"]:
            assert a["pose"] == p["pose"]
        starts[j, t].add(a["start"])
        after[j, t].add(a["path"][0])
        assert a["keys"][0] is None and b["keys"][0] is not None
        n = min(len(a["keys"]), len(b["keys"]))
        assert a["keys"][1:n] == b["keys"][1:n]
        keys += n - 1
        assert sha(actions[j][t * 28 : (t + 5) * 28]) == a["hashes"][0]
        for x in (a, b):
            assert x["end"] > t and x["end"] <= 200
            assert x["success"] or x["end"] == 200
            assert x["success"] == (x["inside"] and x["closed"])
            assert (not x["success"]) or x["first_in"] is not None
            assert x["first_in"] is None or t <= x["first_in"] <= x["end"]
            assert (
                len(x["path"])
                == len(x["keys"])
                == len(x["hashes"])
                == math.ceil((x["end"] - t) / 5)
            )
            assert (
                sha(b"".join(struct.pack("<7f", *r) for r in x["initial"]))
                == x["hashes"][0]
            )
        out.append(
            dict(
                **p,
                rep=rep,
                gpu=gpu,
                log_ok=int(a["success"]),
                sft_ok=int(b["success"]),
                log_end=a["end"],
                sft_end=b["end"],
                log_in=a["first_in"],
                sft_in=b["first_in"],
            )
        )
    if complete:
        assert not expected
        for k in PLAN:
            group = [x for x in out if (x["j"], x["t"]) == k]
            assert Counter(q["gpu"] for q in group) == {
                g: len(group) // 3 for g in range(3)
            }
            assert {q["gpu"] for q in group if q["rep"] < 3} == {0, 1, 2}
    summary = {
        "共用后续随机键": keys,
        "配对数": len(out),
        "不同起点指纹数": len(set.union(*starts.values())),
        "不同种子数": len(seeds),
        "同切点跨重复起点指纹不唯一": sum(len(v) > 1 for v in starts.values()),
        "原动作五步后跨重复指纹不唯一": sum(len(v) > 1 for v in after.values()),
        "可额外核对旧位置速度的切点": sum(bool(p["pose"]) for p in PLAN.values()),
    }
    return sorted(out, key=lambda x: (x["j"], x["t"], x["rep"])), summary


def mean(v):
    return statistics.fmean(v)


def exact(a, b):
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / (2**n))


def lower(k, n):
    # 单侧尾部 1.25%，使两个翻转比例的精确双侧区间同时覆盖率至少 95%。
    if k == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = (lo + hi) / 2
        tail = sum(
            math.comb(n, i) * mid**i * (1 - mid) ** (n - i) for i in range(k, n + 1)
        )
        if tail > 0.0125:
            hi = mid
        else:
            lo = mid
    return lo


def paired_ci(a, b, n):
    return [
        round(100 * (lower(b, n) + lower(n - a, n) - 1), 2),
        round(100 * (1 - lower(n - b, n) - lower(a, n)), 2),
    ]


def delta(x):
    return x["sft_ok"] - x["log_ok"]


def aggregate(rows, cluster=False, block=False):
    assert rows
    n = len(rows)
    a, b = sum(delta(x) == -1 for x in rows), sum(delta(x) == 1 for x in rows)
    joint = [x["log_end"] - x["sft_end"] for x in rows if x["log_ok"] and x["sft_ok"]]
    ans = {
        "对数": n,
        "块数": len({(x["j"], x["t"]) for x in rows}),
        "局数": len({x["j"] for x in rows}),
        "初态数": len({x["init"] for x in rows}),
        "原成": a + len(joint),
        "替成": b + len(joint),
        "仅原成": a,
        "仅替成": b,
        "双成": len(joint),
        "双败": n - a - b - len(joint),
        "替减原百分点": round(100 * (b - a) / n, 2),
        "双成替代节省步中位": statistics.median(joint) if joint else None,
        "双成替代节省步均值": round(mean(joint), 2) if joint else None,
        "双成替代更快": sum(i > 0 for i in joint),
        "双成原更快": sum(i < 0 for i in joint),
    }
    for limit in (150, 175):
        eligible = [x for x in rows if x["t"] < limit]
        ans[str(limit) + "步可达分母"] = len(eligible)
        ans[str(limit) + "步原替完成"] = [
            sum(x[arm + "_ok"] and x[arm + "_end"] <= limit for x in eligible)
            for arm in ("log", "sft")
        ]
    pre = [x for x in rows if x["phase"] != "关屉"]
    ans["入屉前配对"] = len(pre)
    ans["原替曾入屉"] = [
        sum(x[arm + "_in"] is not None for x in pre) for arm in ("log", "sft")
    ]
    both = [
        x["log_in"] - x["sft_in"]
        for x in pre
        if x["log_in"] is not None and x["sft_in"] is not None
    ]
    ans["双入屉对数"] = len(both)
    ans["双入屉替代节省步中位"] = statistics.median(both) if both else None
    if block:
        ans["翻转精确双侧p"] = round(exact(a, b), 8)
        ans["百分点保守区间"] = paired_ci(a, b, n)
        # 仅用于六块的限时敏感性。200 步的成功标记仍优先于结束步数。
        for lim in (150, 170, 175, 180, 185, 190):
            d = [
                int(x["sft_ok"] and x["sft_end"] <= lim)
                - int(x["log_ok"] and x["log_end"] <= lim)
                for x in rows
            ]
            early = [
                sum(x[arm + "_ok"] and x[arm + "_end"] <= lim for x in rows)
                for arm in ("log", "sft")
            ]
            ans[f"{lim}步限时"] = {
                "原替完成": early,
                "仅原成": d.count(-1),
                "仅替成": d.count(1),
                "双侧p": exact(d.count(-1), d.count(1)),
            }

    if cluster:
        by_j = defaultdict(list)
        for x in rows:
            by_j[(x["init"], x["j"])].append(delta(x))
        by_init = defaultdict(list)
        for (init, j), v in sorted(by_j.items()):
            by_init[init].append(mean(v))
        ans["等局百分点"] = round(100 * mean(map(mean, by_j.values())), 2)
        ans["等初态再等局百分点"] = round(100 * mean(map(mean, by_init.values())), 2)
        if len(by_init) >= 3:
            leave_out = [
                mean(mean(v) for (u, _), v in by_j.items() if u != excluded)
                for excluded in by_init
            ]
            ans["逐一排除初态后等局百分点范围"] = [
                round(100 * fn(leave_out), 2) for fn in (min, max)
            ]
            rng = random.Random(20261216)
            clusters = [(sum(v), len(v)) for v in by_init.values()]
            dist = []
            for _ in range(10000):
                sample = rng.choices(clusters, k=len(clusters))
                dist.append(100 * sum(v for v, _ in sample) / sum(k for _, k in sample))
            dist.sort()
            ans["等局按初态整簇重抽95区间"] = [round(dist[i], 2) for i in (249, 9749)]
    for name in ("b130", "b264"):
        w = sum(x[name] for x in rows)
        ans[name + "加权百分点"] = (
            round(100 * sum(delta(x) * x[name] for x in rows) / w, 2) if w else None
        )
    return ans


def reweight(main):
    """按各段被抽中的概率倒数，估算符合选段条件的全部五步块。"""
    segments = json.loads(
        (HERE.parent / "任务5成功局动作质量-20261214/分段复核.json").read_text()
    )["记录"]
    weights = {}
    totals = Counter()
    for entry in segments:
        j = entry["局"]
        edges = [0, entry["接近"], entry["提起"], entry["入屉"], entry["完成"] - 1]
        for p, start, end in zip(PHASES, edges, edges[1:]):
            options = range((start + 4) // 5 * 5, end - 4, 5)
            chosen = [
                t
                for (episode, t), r in PLAN.items()
                if episode == j and r["phase"] == p
            ]
            assert all(t in options for t in chosen)
            assert len(chosen) == (len(options) if p == "近物" else 1)
            totals[p] += len(options)
            for t in chosen:
                weights[j, t] = len(options) / len(chosen)
    assert len(weights) == 184 and sum(totals.values()) == 786
    groups = {}
    for phase in ["所有合格块", *PHASES]:
        v = [x for x in main if phase == "所有合格块" or x["phase"] == phase]

        def w(x):
            return weights[x["j"], x["t"]]

        den = sum(map(w, v))

        def score(field, rows=v, total=den):
            return round(100 * sum(w(x) * field(x) for x in rows) / total, 2)

        groups[phase] = {
            "合格块数": int(den / 3),
            "原成功率": score(lambda x: x["log_ok"]),
            "替成功率": score(lambda x: x["sft_ok"]),
            "替减原百分点": score(delta),
        }
    return groups


def analyze(rows):
    # 184 个状态每个只有三次进入分组，原六块加测单列。
    main = [x for x in rows if x["rep"] < 3]
    near = [x for x in main if x["phase"] == "近物"]
    assert len(main) == 552 and len(near) == 309
    groups = {"全部": main, "去掉六块": [x for x in main if not x["anchor"]]}
    groups.update({p: [x for x in main if x["phase"] == p] for p in PHASES})
    for name, fn in {
        "低位移": lambda x: x["low"],
        "其他位移": lambda x: not x["low"],
        "跳过仍成": lambda x: x["skip"],
        "跳过未成": lambda x: not x["skip"],
        "低位移且跳过仍成": lambda x: x["low"] and x["skip"],
        "低位移且跳过未成": lambda x: x["low"] and not x["skip"],
        "原六块以外": lambda x: not x["anchor"],
        "原六块以外低位移": lambda x: not x["anchor"] and x["low"],
    }.items():
        groups["近物_" + name] = [x for x in near if fn(x)]
    for name, fn in {
        "预热": lambda x: x["j"] <= 10,
        "预热后至29局": lambda x: 10 < x["j"] <= 29,
        "前130次更新抽到的局": lambda x: x["j"] <= 29,
        "前130次更新未抽到的局": lambda x: x["j"] > 29,
    }.items():
        for p in ["全部", "近物", "接近", "搬运", "关屉"]:
            groups[p + "_" + name] = [x for x in groups[p] if fn(x)]
    groups["前30步内抽到的接近块"] = [x for x in groups["接近"] if x["t"] + 5 <= 30]
    for exposed in (True, False):
        label = "前130次有暴露" if exposed else "前130次无暴露"
        groups["低位移_" + label] = [
            x for x in groups["近物_低位移"] if bool(x["b130"]) == exposed
        ]
    for g in range(3):
        groups[f"卡{g}"] = [x for x in main if x["gpu"] == g]
        groups[f"第{g + 1}轮"] = [x for x in main if x["rep"] == g]
    for init in sorted({x["init"] for x in main}):
        groups[f"初态{init}"] = [x for x in main if x["init"] == init]
    group_metrics = {name: aggregate(v, cluster=True) for name, v in groups.items()}
    anchors = []
    states = []
    for (j, t), p in PLAN.items():
        slab = [x for x in rows if x["j"] == j and x["t"] == t]
        rec = {
            k: p[k]
            for k in (
                "j",
                "init",
                "t",
                "phase",
                "skip",
                "low",
                "b130",
                "b264",
                "anchor",
            )
        }
        states.append({**rec, **aggregate(slab[:3])})
        if p["anchor"]:
            anchors.append(
                {
                    **rec,
                    "主测": aggregate(slab[:3], block=True),
                    "独立复测": aggregate(slab[3:], block=True),
                    "合计": aggregate(slab, block=True),
                }
            )
    for stage in ("合计", "独立复测"):
        high = 0
        for i, r in enumerate(sorted(anchors, key=lambda v: v[stage]["翻转精确双侧p"])):
            high = min(1, max(high, r[stage]["翻转精确双侧p"] * (len(anchors) - i)))
            r[stage]["六块Holm校正p"] = round(high, 8)
    high = 0
    for i, r in enumerate(
        sorted(anchors, key=lambda v: v["独立复测"]["175步限时"]["双侧p"])
    ):
        test = r["独立复测"]["175步限时"]
        high = min(1, max(high, test["双侧p"] * (len(anchors) - i)))
        test["六块Holm校正p"] = high
    return {
        "原六块": anchors,
        "主测分组": group_metrics,
        "逐块主测": states,
        "按各段抽中概率校正": reweight(main),
    }


def main():
    pairs, actions, receipt = check_archive()
    rows, audit = verify(pairs, actions)
    metrics = analyze(rows)
    with (HERE / "逐对.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=HEAD, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    report = dict(核验={**receipt, **audit}, **metrics)
    (HERE / "闭环统计.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report["核验"], ensure_ascii=False))


if __name__ == "__main__":
    main()
