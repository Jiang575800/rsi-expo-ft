"""按原有低位移口径及实际监督次数构建同局对照，仅作人工与闭环复查用。"""

import json
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent
data = json.loads((here / "分组与动作暴露.json").read_text())
old = json.loads((here.parent / "任务5双关审计-20261214/示范与成功局.json").read_text())
low = {r["训练局"]: set(r["低位移窗口起点"]) for r in old if "训练局" in r}
pairs = defaultdict(list)
for r in data["逐分支"]:
    if r["阶段"] != "近物":
        continue
    if r["动作"][0] - 1 in low[r["局"]]:
        pairs[r["局"]].append(r)
rows = [r for group in pairs.values() for r in group]
summary = {}
for name, group in (
    ("五步路程低于5毫米", rows),
    (
        "其他近物块",
        [r for r in data["逐分支"] if r["阶段"] == "近物" and r not in rows],
    ),
):
    summary[name] = {
        "块数": len(group),
        "涉及局数": len({r["局"] for r in group}),
        "跳过后仍成功": sum(r["成功步"] is not None for r in group),
        "跳过后仍成功的B130位置": sum(
            r["B130"]["位置"] for r in group if r["成功步"] is not None
        ),
        "跳过后仍成功的B264位置": sum(
            r["B264"]["位置"] for r in group if r["成功步"] is not None
        ),
    }
out = []
for j, group in pairs.items():
    yes = [r for r in group if r["成功步"] is not None]
    no = [r for r in group if r["成功步"] is None]
    if yes and no:
        a, b = min(
            ((a, b) for a in yes for b in no),
            key=lambda p: (
                -min(x["B130"]["位置"] for x in p),
                abs(p[0]["B130"]["位置"] - p[1]["B130"]["位置"]),
            ),
        )
        out.append(
            {
                "局": j,
                "初态": a["初态"],
                "仍完成": a["动作"],
                "未完成": b["动作"],
                "B130动作位置": [x["B130"]["位置"] for x in (a, b)],
            }
        )
print(
    json.dumps(
        {
            "口径": "两个对照块都满足原五步路径低于5毫米，以前130次更新中两块曝光较少者尽量高为先，再按暴露差异小选。开环成败不作为训练标签。",
            "分组": summary,
            "同局异结果": sorted(out, key=lambda p: -min(p["B130动作位置"])),
        },
        ensure_ascii=False,
        indent=2,
    )
)
