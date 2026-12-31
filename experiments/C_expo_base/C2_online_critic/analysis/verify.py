"""复核任务 5 同状态排序和后采集轨迹的 AUC。只读 CSV，无需训练环境。"""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "results"
EPS = 1e-6
# 控制步、外层更新、101 至 180 局中尚未采集的局数。冻结参照另训，无时间切分。
STAGES = [(1780, 0, 80), (7000, 130, 80), (12353, 264, 80), (17738, 398, 80),
          (23017, 530, 50), (28272, 662, 19), (31515, 743, 0), (30551, None, 0)]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(name, keys):
    records = {}
    with (DATA / name).open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        check(len(set(reader.fieldnames)) == len(reader.fieldnames), f"{name} 列名重复")
        for line, row in enumerate(reader, 2):
            check(None not in row and None not in row.values(), f"{name} 第 {line} 行列数异常")
            item = {k: float(v) if v else None for k, v in row.items()}
            check(all(math.isfinite(v) if v is not None else name == "checkpoints.csv"
                      for v in item.values()), f"{name} 第 {line} 行数值异常")
            key = tuple(item[k] for k in keys)
            check(key not in records, f"{name} 重复记录 {key}")
            records[key] = item
    return records


def rank(pairs, column):
    # 仅在两条分支一成一败时评判排序。近并列保留原动作，严格命中不计分。
    hit = tie = saved = lost = 0
    blocks = defaultdict(list)
    for (episode, start, _), row in pairs.items():
        outcome, diff = row["成败差"], row[column]
        if not outcome:
            continue
        hit += outcome * diff > EPS
        tie += abs(diff) <= EPS
        saved += diff > EPS and outcome == 1
        lost += diff > EPS and outcome == -1
        blocks[episode, start].append(0.5 if abs(diff) <= EPS else float(outcome * diff > 0))
    check(len(blocks) == 67 and sum(map(len, blocks.values())) == 80, "可判分支分母异常")
    rate = round(mean(map(mean, blocks.values())), 4)
    return dict(严格命中=hit, 近并列=tie, 救回=saved, 丢失=lost, 块等权命中率=rate)


def auc(rows, column):
    pos = [r[column] for r in rows if r["完成"]]
    neg = [r[column] for r in rows if not r["完成"]]
    check(pos and neg, "AUC 缺少成功或失败样本")
    score = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return round(score / (len(pos) * len(neg)), 4)


def main():
    pairs = read("pairs.csv", ("回合", "起点", "重复"))
    future = read("future.csv", ("回合", "起点"))
    expected = read("checkpoints.csv", ("控制步",))
    blocks = {(e, s) for e, s, _ in pairs}
    check(len(blocks) == 184 and set(pairs) == {(e, s, i) for e, s in blocks for i in range(3)},
          "应有 184 个状态，每个状态 3 对分支")
    counts = Counter((r["原动作成功"], r["替代成功"]) for r in pairs.values())
    check(counts == {(1, 1): 437, (0, 0): 35, (0, 1): 41, (1, 0): 39}, "分支成败数异常")
    check(all(r["替代成功"] - r["原动作成功"] == r["成败差"] for r in pairs.values()), "成败差异常")
    check(set(future) == {(e, t) for e in range(101, 181) for t in (0, 100)}, "后 80 局记录异常")
    for e in range(101, 181):
        a, b = future[e, 0], future[e, 100]
        check(a["完成"] in (0, 1) and a["完成"] == b["完成"] and a["布局"] == b["布局"],
              f"第 {e} 局成败或布局不符")
    check(set(expected) == {(s,) for s, _, _ in STAGES}, "检查点集合异常")
    for step, update, n in STAGES:
        # 各检查点只统计保存后才采集的回合，后两组分母较小。无可用回合时 AUC 留空。
        rows = [[future[e, t] for e in range(181 - n, 181)] for t in (0, 100)]
        result = dict(控制步=step, 外层更新=update, 冻结参照=int(update is None), 成败不同对数=80,
                      后采集局数=n, 后采集成功=sum(r["完成"] for r in rows[0]) if n else None)
        for kind in ("即时", "目标"):
            column = f"{step}_{kind}Q"
            stats = rank(pairs, column + "差")
            for label, sample in zip(("首块AUC", "百步后AUC"), rows):
                stats[label] = auc(sample, column) if n else None
            result.update({kind + k: v for k, v in stats.items()})
        ref = expected[step,]
        check(set(result) == set(ref), "检查点列名不符")
        for k, v in result.items():
            check(v == ref[k], f"{step} 步 {k} 实算 {v}，表中 {ref[k]}")
        print(f"{step:5} 步  即时/目标命中 {result['即时严格命中']}/{result['目标严格命中']} "
              f"（各 80 对）  目标救回 {result['目标救回']}  丢失 {result['目标丢失']}  后采集 {n} 局")
    print("七个在线检查点及一个冻结参照全部通过。")


if __name__ == "__main__":
    main()
