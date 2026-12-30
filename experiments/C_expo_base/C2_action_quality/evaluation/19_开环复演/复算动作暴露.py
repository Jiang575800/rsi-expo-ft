"""复算每次只跳过五步的结果，按真实动作位置追踪重叠 BC 标签。使用 Python 标准库。"""

import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
VAULT = next(d for d in HERE.parents if (d / "00_HOME.md").exists())
OLD = HERE.parent / "任务5双关审计-20261214"
SEG = HERE.parent / "任务5成功局动作质量-20261214"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_runs(folder):
    results = {}
    for path in sorted(folder.glob("cpu*.log")):
        lines = path.read_text().splitlines()
        assert not any("Traceback" in x for x in lines)
        for line in lines:
            if line.startswith("DATA "):
                row = json.loads(line[5:])
                assert row["局"] not in results
                results[row["局"]] = row
    return results


def summarize(items):
    win = [a for a in items if a["成功步"] is not None]
    return {
        "跳步数实验": len(items),
        "仍入屉": sum(r["首次入屉"] is not None for r in items),
        "仍成功": len(win),
        "涉及局数": len({r["局"] for r in items}),
        "仍成功涉及局数": len({r["局"] for r in win}),
        "成功分支B130动作位置": sum(r["B130"]["位置"] for r in win),
        "成功分支B264动作位置": sum(r["B264"]["位置"] for r in win),
        "成功分支C264动作位置": sum(r["C264"]["位置"] for r in win),
    }


def analyze(folder):
    results = get_runs(folder)
    records = read(SEG / "分段复核.json")["记录"]
    orig = {v["训练局"]: v for v in read(OLD / "示范与成功局.json") if "训练局" in v}
    assert set(results) == {r["局"] for r in records} and len(results) == 27
    logdir = VAULT / read(OLD / "证据清单.json")["收录位置"]
    episodes = list(
        map(
            json.loads,
            (
                logdir
                / "rsi-next-task5-prep-1210/baseline-180/runs/baseline/episodes.jsonl"
            )
            .read_text()
            .splitlines(),
        )
    )
    indices = read(OLD / "固定回放对照.json")
    data = {
        f"{g}{n}": Counter(x for batch in indices[name][:n] for x in batch)
        for g, name in (("B", "原样B"), ("C", "局部替换C"))
        for n in (130, 264)
    }

    def covered(offset, t, size=5):
        # 这些片段远离终点，无末动作填充。位置为所有相交窗口与该动作区间的重叠长度之和。
        return {
            g: {
                "同起点": c[offset + t],
                "相交窗": sum(c[offset + i] for i in range(max(0, t - 9), t + size)),
                "位置": sum(
                    c[offset + i] * (min(i + 10, t + size) - max(i, t))
                    for i in range(max(0, t - 9), t + size)
                ),
            }
            for g, c in data.items()
        }

    rows = []
    for r in records:
        j = r["局"]
        current = results[j]
        row = episodes[j - 1]
        assert (
            current["动作散列"] == orig[j]["动作散列"]
            and current["初态"] == r["初态"] == row["init_id"]
        )
        baseline, *variants = current["分支"]
        assert (
            baseline["跳前步"] is None
            and baseline["成功步"] == r["完成"] == row["steps"]
            and baseline["首次入屉"] == r["入屉"]
        )
        starts = [0, 25] + list(range((r["接近"] + 4) // 5 * 5, r["提起"] - 4, 5))
        assert [a["跳前步"] for a in variants] == starts
        off = 5399 + row["step"] - row["steps"]
        assert [data["B264"][off + t] for t in range(row["steps"])] == r["BC起点频数"]
        for v in variants:
            t = v["跳前步"]
            assert len(v["分支位置速度散列"]) == 64
            assert v["执行步"] <= row["steps"] - 5 and t + 5 + 9 < row["steps"]
            if v["成功步"] is None:
                assert v["执行步"] == row["steps"] - 5
            else:
                assert v["成功步"] == v["执行步"] and v["首次入屉"] <= v["成功步"]
            rows.append(
                {
                    "局": j,
                    "初态": r["初态"],
                    "动作": [t + 1, t + 5],
                    "阶段": {0: "起始", 25: "接近途中"}.get(t, "近物"),
                    "原完成步": row["steps"],
                    "首次入屉": v["首次入屉"],
                    "成功步": v["成功步"],
                    "夹爪指令换向": sum(t + 1 < k <= t + 5 for k in r["指令换向步"]),
                    **covered(off, t),
                }
            )
    assert len(rows) == 157
    groups = {
        k: summarize([r for r in rows if r["阶段"] == k])
        for k in ("起始", "接近途中", "近物")
    }
    near = [r for r in rows if r["阶段"] == "近物"]
    paired = Counter(
        tuple(bool(r["成功步"]) for r in rows if r["局"] == j and r["阶段"] != "近物")
        for j in results
    )
    j15 = episodes[14]
    o15 = 5399 + j15["step"] - j15["steps"]
    return {
        "对照": len(results),
        "分组": groups,
        "前两段配对": {str(k): v for k, v in paired.items()},
        "第15局十步窗": {f"{i + 1}至{i + 10}": covered(o15, i, 10) for i in (50, 70)},
        "近物中至少一块可省的局": sorted({r["局"] for r in near if r["成功步"]}),
        "逐分支": rows,
    }


if __name__ == "__main__":
    receipt = read(HERE / "证据清单.json")
    root = VAULT / receipt["收录位置"]
    for f, s in receipt["散列"].items():
        assert hashlib.sha256((root / f).read_bytes()).hexdigest() == s
    print(json.dumps(analyze(root), ensure_ascii=False, indent=2))
