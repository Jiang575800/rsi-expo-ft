"""每次去掉一种训练初态或一条训练示范，重做十步近邻统计；对遮罩没有影响。"""

import csv
from collections import defaultdict

import divergence as base


def calculate(m, x, a, kind, which):
    # 只移除整条轨迹，剩余轨迹内的连续窗口仍与各自的原始序列对齐。
    g, _ = base.run_matches(m, x, a)
    q = base.describe(g, m, 10)
    ans = []
    for phase, groups in [("全部", q["汇总"]), ("近物", q["按阶段"]["近物"]["样本"])]:
        fields = [groups[k]["调整后"] for k in base.SOURCE]
        for col in base.NAMES:
            values = [v[col] for v in fields]
            ans.append(
                [
                    kind,
                    which,
                    phase,
                    col,
                    *values,
                    round(values[1] - values[0], 5),
                    round(values[2] - values[0], 5),
                ]
            )
    return ans


def main():
    _, m, x, a = base.load()
    base.HORIZONS = [10]
    allrows = calculate(m, x, a, "全部保留", "全部")
    for kind, ids in (
        ("去除训练初态", sorted(set(m[m[:, 0] == 0, 2]))),
        ("去除专家示范", base.DEMO),
    ):
        for j in ids:
            keep = (
                m[:, 2] != j
                if kind == "去除训练初态"
                else ((m[:, 0] != 1) | (m[:, 1] != j))
            )
            allrows.extend(calculate(m[keep], x[keep], a[keep], kind, int(j)))
    headers = [
        "变动",
        "去除编号",
        "阶段",
        "指标",
        *base.SOURCE,
        "在线配专家减专家内部",
        "在线内部减专家内部",
    ]
    with (base.ROOT / "十步留一复算.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(allrows)
    groups = defaultdict(list)
    for kind, _, phase, col, *values in allrows:
        groups[kind, phase, col].append(values[-2])
    for tag, v in groups.items():
        print(*tag, len(v), min(v), max(v))


if __name__ == "__main__":
    main()
