"""复算新的人工决策在既有 A/B 轨迹上的结果。只用完全相同的候选编号。"""

import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

here = Path(__file__).resolve().parent
raw = here.parents[3] / "raw/data/RSI在线引导2026-12-19/零API"
source = here / "人工复判24条.json"
review = json.loads(source.read_text())
prior = json.loads((raw / "人工核验.json").read_text())["judgments"]
lock = json.loads((raw / "锁定快照.json").read_text())
assert len(review) == len(prior) == 24 and set(prior) == {x["id"] for x in review}
rows = []
for item in review:
    name = item["id"]
    put = item["choice"] == "切到放碗"
    assert put or item["choice"] == "保持主命令"
    label = prior[name]
    change = (
        "补标" if name == "38-42-125" else "改判" if put != label["通过"] else "一致"
    )
    row = {
        "编号": name,
        "原批注": label["原因"],
        "新状态": item["state"],
        "新批注": item.get("stateNote", "").strip(),
        "新指令": item["choice"],
        "与上轮选择对照": change,
        "原切点双路": name in lock["selected"],
    }
    if row["原切点双路"]:
        pair = json.loads((raw / "分支结果" / (name + ".json")).read_bytes())
        snap = pair["snapshot"]
        assert (
            snap["candidate"] == name
            and snap["key"] == pair["A"]["keys"][0] == pair["B"]["keys"][0]
        )
        for key, which in [("A", "A"), ("B", "B"), ("复判", "B" if put else "A")]:
            trace = pair[which]
            row[key + "成功"] = int(trace["success"])
            row[key + "终止步"] = trace["step"]
            h = trace["initial_physics"]["bowl_height"]
            streak = 0
            lifted = 999
            for s in trace["trajectory"]:
                streak = streak + 1 if s["bowl_height"] - h >= 0.02 - 1e-12 else 0
                if streak == 3:
                    lifted = s["step"] - snap["step"]
                    break
            for w in (50, 75):
                row[key + str(w) + "步内抬升"] = int(lifted <= w)
    rows.append(row)
paired = [r for r in rows if r["原切点双路"]]
assert len(paired) == 14
out = {
    "复判原件摘要": sha256(source.read_bytes()).hexdigest(),
    "状态": Counter(r["新状态"] for r in rows),
    "选择": Counter(r["新指令"] for r in rows),
    "对照": Counter(r["与上轮选择对照"] for r in rows),
}
for key in ("A", "B", "复判"):
    out[key] = {
        m: sum(r[key + m] for r in paired) for m in ("50步内抬升", "75步内抬升", "成功")
    }
for diff, name in [(1, "救回"), (-1, "损失")]:
    out[name] = [r["编号"] for r in paired if r["复判成功"] - r["A成功"] == diff]
out["全部给短令与按复判选路的短令步数"] = [
    50 * len(paired),
    50 * sum(r["新指令"] == "切到放碗" for r in paired),
]
out["与预定在线检查步重合的切换时点"] = [
    r["编号"]
    for r in rows
    if int(r["编号"][-3:]) in (75, 100, 125, 150, 175) and r["新指令"] == "切到放碗"
]
out["说明"] = "仅对14个历史同切点有A与B双路的现场离线选择，未运行新仿真或真实教师。"
with (here / "复判与分支逐例对照.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(paired[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(out, ensure_ascii=False))
(here / "复算汇总.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
