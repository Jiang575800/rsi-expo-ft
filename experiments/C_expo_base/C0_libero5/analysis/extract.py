"""从 C0 五任务停止回执生成公开 CSV，只读取本地文件，使用 Python 标准库。

python3 -B extract.py 停止回执.json --out 新目录 [--runs 早期逐局日志目录]

输入为当时归档的完整 JSON，须保留各事件的字段顺序。只导出计数和汇总值。
step 是脚本的零基动作块编号，controls 为实际控制步数。episode 是当时已完成
的训练局数，评估可在训练局中发生。所有 rate 字段在 0 到 1 之间。
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

BUDGET = {29: 60000, 28: 18000, 60: 34000, 79: 20000, 2: 16000}
TRAIN = "task episode step controls updates length success wins rolling30_wins rolling30_rate"
EVAL = "task episode step controls updates wins trials rate"
SUMMARY = ("task episode step controls updates budget train_wins train_rate "
           "rolling30_wins rolling30_rate evaluations eval_episode eval_step "
           "eval_wins eval_trials eval_rate")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def rate(wins, n):
    return f"{wins / n:.8f}"


def check_log(task, record, runs):
    events = record["逐局记录"]
    raw = "".join(json.dumps(row, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False) + "\n" for row in events)
    require(hashlib.sha256(raw.encode("utf-8")).hexdigest() == record["日志摘要"],
            f"任务 {task} 的逐局记录与日志摘要不符")
    if runs is not None:
        path = runs / f"t{task}" / "events.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        require(0 < len(lines) <= len(events), f"任务 {task} 的早期记录长度异常")
        # 早期导出曾精简首行 testing，因而只比较副本保留的字段。
        for i, line in enumerate(lines):
            old = json.loads(line)
            require(old and all(k in events[i] and v == events[i][k] for k, v in old.items()),
                    f"任务 {task} 的早期记录与停止回执不同，行号 {i + 1}")
    return events


def summarize(task, events, record, queue):
    train, tests, outcomes = [], [], []
    calls = controls = wins = 0
    testing = None
    for row in events:
        flag = row["kind"]
        label = f"任务 {task}，事件 {flag}"
        require(flag in {"episode", "testing", "eval"} and row["task"] == task, label)
        numbers = ("task", "episode", "step", "controls", "updates", "calls", "within")
        require(all(type(row[k]) is int and row[k] >= 0 for k in numbers), label)
        episode, step, updates = row["episode"], row["step"], row["updates"]
        common = [task, episode, step, row["controls"], updates]
        opt = dict(outer=updates, lora=updates, critic=updates * 10,
                   encoder=updates * 10, editor=updates, temperature=updates)
        require(updates == episode * 3 and opt == row["optimizer"], label + " 更新次数错误")
        require(step <= BUDGET[task] and step == max(row["calls"] - 1, 0),
                label + " 脚本步错误")
        if flag == "episode":
            success, length = row["success"], row["length"]
            require(testing is None and episode == len(train) + 1 and row["within"] == 0,
                    label + " 训练局不连续")
            require(type(success) is int and success in (0, 1)
                    and type(length) is int and 1 <= length <= 400, label + " 成败或局长异常")
            require(row["initial"] == (episode - 1) % 50, label + " 训练初态序号异常")
            calls += (length + 9) // 10
            controls += length
            require((calls, controls) == (row["calls"], row["controls"]), label + " 累计步数错误")
            wins += success
            outcomes.append(success)
            window = sum(outcomes[-30:]) if episode >= 30 else ""
            train.append(common + [length, success, wins, window,
                                   rate(window, 30) if episode >= 30 else ""])
            continue

        require(episode == len(train) and step == len(tests) * 2000,
                label + " 评估时点异常")
        require(row["controls"] == controls + row["within"] and row["within"] < 400
                and row["calls"] == calls + (row["within"] + 9) // 10,
                label + " 评估时的局内进度错误")
        if flag == "testing":
            require(testing is None, label + " 重复开始评估")
            testing = common
            continue
        require(testing == common, label + " 缺少配对的评估开始事件")
        testing = None
        samples = row["rows"]
        require(row["total"] == len(samples) == 20
                and [s["initial"] for s in samples] == list(range(20, 40))
                and all(s["success"] in (0, 1) and 1 <= s["length"] <= 400 for s in samples),
                label + " 评估样本异常")
        score = sum(s["success"] for s in samples)
        require(score == row["wins"], label + " 评估成功数与逐局记录不符")
        tests.append(common + [score, 20, rate(score, 20)])

    require(train and tests and testing is None and events[-1]["kind"] == "episode",
            f"任务 {task} 停止记录不完整")
    require(len(tests) == train[-1][2] // 2000 + 1 and not queue["complete"]
            and record["训练局数"] == len(train) == queue["episodes"]
            and queue["tests"] == len(tests) and queue["updates"] == train[-1][4]
            and queue["wins"] == tests[-1][5], f"任务 {task} 的停止统计不一致")
    summary = (train[-1][:5] + [BUDGET[task], wins, rate(wins, len(train))]
               + train[-1][-2:] + [len(tests)] + tests[-1][1:3] + tests[-1][5:])
    return train, tests, summary


def extract(receipt, out, runs=None):
    raw = json.loads(receipt.read_bytes())
    tasks = raw["任务"]
    queue = raw["队列"]["tasks"]
    require(set(tasks) == set(queue) == {str(t) for t in BUDGET}, "须提供原五任务停止回执")
    training, evaluation, summaries, samples = [], [], [], []
    for task in BUDGET:
        record = tasks[str(task)]
        events = check_log(task, record, runs)
        train, tests, row = summarize(task, events, record, queue[str(task)])
        training.extend(train)
        evaluation.extend(tests)
        summaries.append(row)
        for event in events:
            if "rows" in event:
                for trial in event["rows"]:
                    samples.append([task, event["step"], trial["initial"],
                                    trial["length"], trial["success"]])
    out.mkdir(parents=True, exist_ok=False)
    for name, fields, rows in (("train", TRAIN, training), ("eval", EVAL, evaluation),
                               ("summary", SUMMARY, summaries),
                               ("trials", "task step initial length success", samples)):
        with (out / (name + ".csv")).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(fields.split())
            writer.writerows(rows)
    print(f"已核对 {len(tasks)} 项任务、{len(training)} 局训练、{len(evaluation)} 轮评估。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, help="原始五任务停止回执 JSON")
    parser.add_argument("--runs", type=Path, help="可选，早期 runs 目录，用作交叉核对")
    parser.add_argument("--out", type=Path, required=True, help="尚不存在的 CSV 输出目录")
    args = parser.parse_args()
    extract(args.receipt, args.out, args.runs)
