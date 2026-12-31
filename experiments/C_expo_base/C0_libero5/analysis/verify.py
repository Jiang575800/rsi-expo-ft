"""仅用 Python 标准库复算 C0 成功率和论文同编号测点差值。"""
import argparse
import csv
import json
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
COLUMNS = "task step episode controls wins trials rate paper_rate_approx delta_pp".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(folder, name, tasks):
    grouped = {task: [] for task in tasks}
    with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            grouped[int(r["task"])].append(r)
    return grouped


def verify(root, write=None):
    plan = json.loads((root / "train/experiment.json").read_bytes())
    tasks = [t for group in plan["devices"].values() for t in group]
    require(tasks == [29, 28, 60, 79, 2], "任务集合或次序有变化")
    data = root / "results"
    train, evaluation, summary, trials, paper = [
        load(data, name, tasks) for name in ["train", "eval", "summary", "trials", "paper"]
    ]
    comparison = []
    for task in tasks:
        label = f"任务 {task}"
        end = plan["stops"][str(task)]
        s, = summary[task]
        require(int(s["budget"]) == end, label + " 计划步数不一致")
        history = []
        controls = calls = 0
        for i, row in enumerate(train[task], 1):
            length, ok = int(row["length"]), int(row["success"])
            require(1 <= length <= 400 and ok in (0, 1), label + " 局长或成败错误")
            history.append(ok)
            controls += length
            calls += (length + 9) // 10
            actual = tuple(int(row[k]) for k in ("episode", "controls", "step", "updates", "wins"))
            require(actual == (i, controls, calls-1, i*3, sum(history)), label + " 训练计数错误")
            wins = sum(history[-30:])
            require(row["rolling30_wins"] == (str(wins) if i >= 30 else "")
                    and row["rolling30_rate"] == (f"{wins/30:.8f}" if i >= 30 else ""),
                    label + " 30 局滚动窗口错误")
        last = train[task][-1]
        require(all(s[k] == last[k] for k in ("episode", "step", "controls", "updates",
                                               "rolling30_wins", "rolling30_rate"))
                and int(s["train_wins"]) == sum(history)
                and s["train_rate"] == f"{sum(history)/len(history):.8f}",
                label + " 训练汇总不一致")
        ref = {int(r["step"]): float(r["rate"]) for r in paper[task]}
        require(list(ref) == list(range(0, end + 1, 2000)) and len(ref) == len(paper[task])
                and all(0 <= rate <= 1 for rate in ref.values()), label + " 论文测点范围错误")
        ev = evaluation[task]
        require([int(r["step"]) for r in ev] == list(range(0, calls, 2000))
                and len(ev) == int(s["evaluations"]) and len(trials[task]) == 20*len(ev),
                label + " 评估测点数不符")
        for row in ev:
            step = int(row["step"])
            batch = [x for x in trials[task] if int(x["step"]) == step]
            require([int(x["initial"]) for x in batch] == list(range(20, 40))
                    and all(x["success"] in ("0", "1") and 1 <= int(x["length"]) <= 400
                            for x in batch), label + " 评估初态或成败异常")
            success = sum(int(x["success"]) for x in batch)
            count = sum(int(r["step"]) <= step for r in train[task])
            require(int(row["trials"]) == 20 and success == int(row["wins"])
                    and row["rate"] == f"{success/20:.8f}"
                    and int(row["episode"]) == count and int(row["updates"]) == count*3,
                    label + " 评估结果或时点不一致")
            comparison.append([str(task), str(step), str(count), row["controls"], str(success),
                               "20", f"{success/20:.3f}", f"{ref[step]:.3f}",
                               f"{(success/20-ref[step])*100:.1f}"])
        require(all(s["eval_"+k] == ev[-1][k] for k in ("step", "episode", "wins", "trials", "rate")),
                label + " 最近评估与汇总不一致")
        print(f"{label}  训练 {sum(history)}/{len(history)}  评估 " +
              "、".join(f"第{r['step']}步 {r['wins']}/20" for r in ev))
    if write:
        with write.open("x", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows([COLUMNS] + comparison)
    else:
        with (data / "comparison.csv").open(encoding="utf-8", newline="") as f:
            require(list(csv.reader(f)) == [COLUMNS] + comparison, "论文测点对照表不符")
    print("五项任务复算通过。")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", type=Path, help="另存对照表，路径必须不存在")
    verify(HOME, cli.parse_args().write)
