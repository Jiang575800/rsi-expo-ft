"""从逐局结果复核 C1.4，按初态配对，同一初态的所有种子始终一起重抽。"""

import csv
from collections import Counter
from itertools import product
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
TRAIN = (842, 942)
LAYOUTS = range(20, 50)
ARMS = {42: ("B", "U", "V", "D", "E10"), 43: ("U", "V", "D", "E10"), 44: ("V", "D", "E10")}


def read(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


def key(row):
    return int(row["动作种子"]), int(row["更新数"]), int(row["训练种子"]), row["组"]


def verify():
    groups = {(a, n, t, g): {} for a, arms in ARMS.items()
              for n in ((64, 130, 260) if a == 42 else (260,)) for t in TRAIN for g in arms}
    for row in read("trials.csv"):
        outcomes = groups[key(row)]
        i, success = int(row["初态"]), int(row["成功"])
        if i in outcomes or i not in LAYOUTS or success not in (0, 1) or row["环境种子"] != "42":
            raise ValueError(f"重复或无效的逐局结果 {key(row)}，初态 {i}")
        outcomes[i] = success
    seen = set()
    for row in read("summary.csv"):
        k = key(row)
        outcomes = groups[k]
        if k in seen or len(outcomes) != 30 or row["局数"] != "30" or sum(outcomes.values()) != int(row["成功局数"]):
            raise ValueError(f"汇总不符 {k}")
        seen.add(k)
    if seen != set(groups):
        raise ValueError("缺少整组结果")
    return groups


def compare(groups, actions):
    # 每个布局先保留种子间的净胜之和，等到计算端点才除以配对的种子组合数。
    pairs = list(product(actions, TRAIN))
    net = [sum(groups[a, 260, t, "D"][i] - groups[a, 260, t, "V"][i] for a, t in pairs)
           for i in LAYOUTS]
    # 对 30 个布局等权、有放回抽 30 次，整数卷积精确计算 2.5% 与 97.5% 分位数。
    counts = Counter(net)
    dist = {0: 1}
    for _ in LAYOUTS:
        next_dist = Counter()
        for total, ways in dist.items():
            for delta, freq in counts.items():
                next_dist[total + delta] += ways * freq
        dist = next_dist

    def quantile(k):
        target = k * sum(dist.values())
        cumulative = 0
        for score, ways in sorted(dist.items()):
            cumulative += ways
            if 40 * cumulative >= target:
                return score / len(pairs)

    return sum(net) / len(pairs), quantile(1), quantile(39)


if __name__ == "__main__":
    groups = verify()
    print(f"{len(groups)} 组各 30 局与汇总表一致。第 260 步 D−V，每 30 局净增及 95% 布局重采样区间")
    for label, actions, expected in (
        ("主评 42", (42,), (1.5, -2, 5)),
        ("主评与复评合计 42、43、44", (42, 43, 44), (7 / 6, -0.5, 3)),
    ):
        mean, low, high = compare(groups, actions)
        if (mean, low, high) != expected:
            raise ValueError(f"{label} 与报告不一致")
        print(f"{label}  {mean:+.2f} [{low:g}, {high:g}]")
