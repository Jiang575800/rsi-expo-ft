"""只复核 Q72 的历史对照与固定主检验，不给 FORCE 出具任何验收。"""

import os
from pathlib import Path

from faudit import Q, R, freeze, get, need, sha
from fpaired import paired


def read_source(arm, seed, end, step, source):
    key = f"100_{arm}_{seed}_{end}"
    rec = get(Q / "receipts" / (key + ".ok.json"))
    need(
        rec["ok"]
        and rec["rc"] == 0
        and rec["key"] == key
        and rec["script"] == "qtrain.py"
        and rec["sha"] == sha(Q / "qtrain.py"),
        "历史回执异常",
    )
    need(
        rec == get(Q / "receipts" / (rec["name"] + ".result.json")), "历史完成回执不同"
    )
    f = Q / "runs" / rec["name"] / f"评估-{step:03d}.json"
    need(sha(f) == source["源证据"][str(f.relative_to(Q))], "历史评估发生变化")
    d = get(f)
    need(
        d["组"] == rec["name"] and d["训练种子"] == seed and d["更新"] == step,
        "历史组或终点错误",
    )
    return d


def main():
    filename = R / "decisions/Q72切换.json"
    source = get(filename)
    pairs = {}
    for label, cohort, step, abbr in [
        ("主检验", [(142, 520), (242, 260)], 260, ["L/B", "L/R"]),
        ("晚期探索", [(142, 520), (242, 520)], 520, ["L/B", "L/R"]),
        (
            "短跑补充",
            [(42, 130), (342, 130), (442, 130)],
            130,
            ["L/B", "L/R", "L/R2", "H/B"],
        ),
        ("专家参照", [(42, 130), (342, 130)], 130, ["E10/B", "E10/L"]),
    ]:
        pairs[label] = {}
        for name in abbr:
            w, c = name.split("/")
            docs = [
                [read_source(arm, seed, end, step, source) for seed, end in cohort]
                for arm in (w, c)
            ]
            z = paired(*docs)
            print(
                label,
                name,
                [x["净胜"] for x in z["逐种子"]],
                z["净胜"],
                z["净胜95%区间"],
                z["W"]["未入屉"],
                z["对照"]["未入屉"],
                z["W"]["入屉后未完成"],
                z["对照"]["入屉后未完成"],
            )
            pairs[label][name] = z
    freeze(
        R / "decisions/Q72同期配对.json",
        {
            "范围": "Q72历史对照。配对区间只反映给定种子下的布局不确定性。",
            "源快照": sha(filename),
            "脚本": sha(Path(__file__)),
            "统计": sha(R / "fpaired.py"),
            "对照": pairs,
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    main()
