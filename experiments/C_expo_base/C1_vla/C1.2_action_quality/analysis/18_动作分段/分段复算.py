"""复核任务 5 前 264 次回放采样及 D 的额外终测。仅读取已收录的证据，结果输出到标准输出。"""

import base64
import struct
import zlib
from collections import defaultdict
from pathlib import Path


def frames(path):
    blobs = defaultdict(str)
    for line in Path(path).read_text().splitlines():
        if line.startswith("XYZ "):
            _, j, idx, s = line.split()
            assert len(blobs[int(j)]) == int(idx)
            blobs[int(j)] += s
        if line.startswith("DATA "):
            entry = json.loads(line.removeprefix("DATA "))
            j = entry["训练局"]
            data = zlib.decompress(base64.b64decode(blobs[j], validate=True))
            prev = [0] * 19
            out = []
            for deltas in struct.iter_unpack("<19h", data):
                prev = [a + b for a, b in zip(prev, deltas)]
                # 坐标、指间距均毫米，四元数无量纲
                out.append(
                    [v / 10 if i < 11 else v / 10000 for i, v in enumerate(prev)]
                )
            assert len(out) == entry["步数"] + 1
            yield entry, out


import hashlib
import json
import math
import statistics
from collections import Counter


# 基于归档原记录复核前 264 次离线 BC 的回放位置和成功轨迹
def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def calculate(archive, old, log):
    fn = archive / "复演原始输出.log"
    records = {
        r["训练局"]: r
        for r in read(old / "示范与成功局.json")
        if "训练局" in r and r["训练局"] <= 67
    }
    plan = read(old / "固定回放对照.json")
    b = plan["原样B"]
    counts = {
        n: Counter(i for batch in b[:n] for i in batch if i >= 5399)
        for n in (32, 64, 130, 264)
    }
    changed = Counter(r[2] for r in plan["变更明细"])
    result = []
    for entry, x in frames(fn):
        j = entry["训练局"]
        assert entry == records[j] and entry["本体最大误差"] == 0
        row = log[j - 1]
        assert (
            entry["步数"] == row["steps"]
            and entry["初态"] == row["init_id"]
            and row["success"]
        )
        offset = 5399 + row["step"] - row["steps"]

        def distance(v):
            return math.dist(v[:3], v[3:6])

        def near(a, x=x):
            return next(t for t, v in enumerate(x) if distance(v) <= a)

        def lift(a, x=x):
            return next(
                t
                for t in range(len(x) - 4)
                if min(v[5] - x[0][5] for v in x[t : t + 5]) >= a
            )

        l, m = near(40), lift(20)
        put, end = entry["入屉"][0][0], row["steps"]
        assert 0 < l < m < put <= end

        def hits(c, s=0, e=end, offset=offset):
            return sum(c[offset + t] for t in range(s, e))

        hist = [counts[264][offset + t] for t in range(end)]
        flagged = [changed[offset + t] for t in range(end)]
        assert all(0 <= n <= h for n, h in zip(flagged, hist))
        vals = {
            "局": j,
            "初态": row["init_id"],
            "接近": l,
            "提起": m,
            "入屉": put,
            "完成": end,
            "近物耗步": m - l,
            "接近步敏感性": {a: near(a) for a in (35, 40, 45)},
            "提起步敏感性": {a: lift(a) for a in (10, 20, 30)},
            "前30步净靠近毫米": round(distance(x[0]) - distance(x[30]), 1),
            "分次累计抽样": {n: hits(c) for n, c in counts.items()},
            "近物起点次数": hits(counts[264], l, m),
            "近物完整十步窗次数": hits(counts[264], l, m - 9),
            "近物完整十步窗被C替换次数": hits(changed, l, m - 9),
            "指令换向步": entry["夹爪符号切换步"],
            "BC起点频数": hist,
            "C替换频数": flagged,
            "逐步读数毫米": [
                [
                    round(distance(v), 1),
                    round(v[5] - x[0][5], 1),
                    round(v[9] - v[10], 1),
                ]
                for v in x
            ],
        }
        result.append(vals)
    assert len(result) == len(records) == 27 and {r["局"] for r in result} == set(
        records
    )
    sampling = {}
    for n, c in counts.items():
        num = sum(r["分次累计抽样"][n] for r in result)
        assert num == sum(c.values())
        sampling[n] = {
            "在线": num,
            "预热成功": sum(r["分次累计抽样"][n] for r in result if r["局"] <= 10),
            "全部抽样": n * 65,
        }
    assert sum(sum(r["C替换频数"]) for r in result) == 199
    summary = {
        k: [min(v), statistics.median(v), max(v)]
        for k in ("接近", "提起", "近物耗步", "入屉", "完成", "前30步净靠近毫米")
        for v in [[r[k] for r in result]]
    }
    sweep = {}
    for near_mm in (35, 40, 45):
        for lift_mm in (10, 20, 30):
            diffs = {
                r["局"]: r["提起步敏感性"][lift_mm] - r["接近步敏感性"][near_mm]
                for r in result
            }
            sweep[f"{near_mm}/{lift_mm}"] = {
                "中位数": statistics.median(diffs.values()),
                "最长四局": sorted(diffs, key=diffs.get, reverse=True)[:4],
            }
    return {
        "口径": "时间为累计环境步。接近指末端至布丁中心≤40毫米，提起指物体比静置后高≥20毫米且连续5个观测满足，取首步。逐步列依次为距离、物体相对升高、指间距。起点t对应动作t+1至t+10，近物完整窗口不跨提起时刻。同一窗可多次抽中。",
        "抽样": sampling,
        "最小中位最大": summary,
        "接近与提起阈值敏感性": sweep,
        "记录": result,
    }


def paired(lhs, rhs):
    assert [r["初态"] for r in lhs] == [r["初态"] for r in rhs] == list(range(20, 50))
    flips = [
        (r["初态"], s["整任务成功"])
        for r, s in zip(lhs, rhs)
        if r["整任务成功"] != s["整任务成功"]
    ]
    wins = [j for j, w in flips if w]
    losses = [j for j, w in flips if not w]
    n = len(flips)
    p = min(
        1.0,
        2
        * sum(math.comb(n, i) for i in range(1 + min(len(wins), len(losses))))
        / (2**n),
    )
    return {"增加": wins, "减少": losses, "双侧精确检验未校正": p}


def main():
    here = Path(__file__).resolve().parent
    vault = next(p for p in here.parents if (p / "00_HOME.md").exists())
    manifest = read(here / "证据清单.json")
    archive = vault / manifest["收录位置"]
    for file, hexdigest in manifest["散列"].items():
        assert hashlib.sha256((archive / file).read_bytes()).hexdigest() == hexdigest
    old = here.parent / "任务5双关审计-20261214"
    log = (
        vault
        / read(old / "证据清单.json")["收录位置"]
        / "rsi-next-task5-prep-1210/baseline-180/runs/baseline/episodes.jsonl"
    )
    result = calculate(
        archive, old, list(map(json.loads, log.read_text().splitlines()))
    )
    first = (
        vault
        / read(here.parent / "任务5离线BC四组复核-20261214/证据清单.json")["收录位置"]
    )
    last = archive / first.name
    checks = read(last / "对照结果.json")
    assert (
        (last / "runs/D/更新.jsonl")
        .read_bytes()
        .startswith((first / "runs/D/更新.jsonl").read_bytes())
    )
    updates = list(
        map(json.loads, (last / "runs/D/更新.jsonl").read_text().splitlines())
    )
    assert len(updates) == 264 and all(
        r["更新"] == i and math.isclose(r["学习率"], 5e-6, rel_tol=1e-5)
        for i, r in enumerate(updates, 1)
    )
    assert read(last / "runs/D/完成.json")["Q与编辑器及温度更新"] == [0, 0, 0, 0]
    rows = {}
    for group, u in [
        ("A", 0),
        ("A", 264),
        ("B", 264),
        ("C", 264),
        ("D", 130),
        ("D", 264),
    ]:
        key = group + str(u)
        q = read(
            (last if key == "D264" else first) / "runs" / group / f"评估-{u:03d}.json"
        )
        rows[key] = q["逐局"]
        assert q["评估"]["sft_only"] and q["评估"]["teacher_calls"] == 0
        stats = checks[group][str(u)] if u else checks["0"]
        assert sum(r["整任务成功"] for r in rows[key]) == stats["整任务成功"]
        assert sum(r["入屉"] is not None for r in rows[key]) == stats["曾入屉"]
    result["D终测"] = {
        "组间统计": checks,
        "对照至D264": {
            k: paired(v, rows["D264"]) for k, v in rows.items() if k != "D264"
        },
        "入屉未完成": {
            r["初态"]: r["入屉"]
            for r in rows["D264"]
            if r["入屉"] is not None and not r["整任务成功"]
        },
    }
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
