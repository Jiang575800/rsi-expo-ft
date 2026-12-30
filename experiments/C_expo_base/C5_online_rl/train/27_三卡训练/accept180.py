"""只读核对单组 180 局训练及五个评估时点，异常时阻止队列验收。"""

import json


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _count(record, key, where):
    value = record.get(key)
    _require(type(value) is int and value >= 0, f"{where} 的 {key} 不是非负整数")
    return value


def _training(run):
    lines = (run / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    _require(len(lines) == 180, f"{run.name} 训练记录应为 180 条，实际 {len(lines)} 条")
    episodes = []
    steps = successes = warmup = updates = skipped = actor = 0
    for number, line in enumerate(lines, 1):
        row = json.loads(line)
        where = f"{run.name} 第 {number} 局"
        _require(_count(row, "completed_episodes", where) == number, f"{where} 局序错误")
        length = _count(row, "step", where) - steps
        won = _count(row, "online_successes", where) - successes
        _require(1 <= length <= 200 and row.get("steps", length) == length, f"{where} 步数错误")
        _require(won in (0, 1) and row.get("success", bool(won)) is bool(won), f"{where} 成功计数错误")
        _require(row.get("complete", True) is True and not row.get("budget_cut_steps"), f"{where} 未完成")
        _require(not row.get("decisions") and not row.get("used_aux_windows"), f"{where} 有教师或辅助监督")
        steps, successes = row["step"], row["online_successes"]
        if number <= 10:
            warmup = steps
        eligible = steps - warmup
        _require(_count(row, "warmup_steps", where) == warmup, f"{where} 预热步数错误")
        _require(_count(row, "eligible_steps", where) == eligible, f"{where} 有效步数错误")
        current = _count(row, "updates", where)
        remainder = _count(row, "update_remainder", where)
        _require((3*max(0,number-10), 0) == (current, remainder) and row["used_main_windows"]==32*current and row["used_critic_samples"]==320*current, f"{where} 更新或余数错误")
        skipped_now = _count(row, "filter_skipped_updates", where)
        _require(0 <= skipped_now - skipped <= 10 * (current - updates), f"{where} 筛选器跳过数错误")
        actor_now = _count(row["optimizer_updates"], "actor", where)
        if run.name == "expert":
            # 专家组整批无专家时可跳过该次 LoRA 更新。
            _require(0 <= actor_now - actor <= current - updates, f"{where} 专家组 VLA 更新增量错误")
        else:
            _require(actor_now == (0 if run.name in ("C",) else current), f"{where} VLA 更新数错误")
        updates, skipped, actor = current, skipped_now, actor_now
        expected = dict(actor=actor,
                        critic=10 * updates, editor=updates, temperature=updates,
                        filter=10 * updates - skipped)
        for key, value in expected.items():
            _require(_count(row["optimizer_updates"], key, where) == value,
                     f"{where} 的 {key} 更新数应为 {value}")
        episodes.append(row)

    summary = json.loads((run / "training-summary.json").read_text(encoding="utf-8"))
    where = f"{run.name} 训练汇总"
    for key in ("completed_episodes", "online_successes", "step", "updates",
                "eligible_steps", "update_remainder", "warmup_steps", "filter_skipped_updates"):
        if key in ("warmup_steps", "filter_skipped_updates") and key not in summary:
            continue
        _require(_count(summary, key, where) == episodes[-1][key], f"{where} 的 {key} 与末局不符")
    for key, value in expected.items():
        _require(_count(summary["optimizer_updates"], key, where) == value,
                 f"{where} 的 {key} 更新计数与末局不符")
    _require(updates > 32, f"{where} 尚未超过 U032")
    _require(run.name != "expert" or actor > 0, f"{where} 专家组未更新 VLA")
    _require(_count(summary["decisions"], "total", where) == 0, f"{where} 存在教师调用")
    _require(not summary.get("used_aux_windows"), f"{where} 存在辅助监督")
    return episodes


def _evaluate(run, tag, policy, updates):
    path = run / f"eval-{tag}" / f"qonline-{policy}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    where = f"{run.name} {tag} {policy}"
    _require(data["基础策略"] is (policy == "base"), f"{where} 策略标识错误")
    _require(_count(data, "更新", where) == updates, f"{where} 评估权重更新数错误")
    for obj in (data, data.get("评估", {})):
        if "teacher_calls" in obj:
            _require(_count(obj, "teacher_calls", where) == 0, f"{where} 有教师调用")
    rows = data["逐局"]
    _require(isinstance(rows, list) and len(rows) == 30, f"{where} 评估局数错误")
    wins = set()
    for initial, row in enumerate(rows, 20):
        label = f"{where} 初态 {initial}"
        _require(_count(row, "初态", label) == initial, f"{label} 缺失、重复或乱序")
        success = row["整任务成功"]
        _require(type(success) is bool, f"{label} 成败标记错误")
        length = _count(row, "步", label)
        _require(1 <= length <= 200, f"{label} 步数越界")
        for event in ("入屉", "关屉"):
            if row[event] is None:
                _require(not success, f"{label} 成功却未记录{event}")
            else:
                _require(_count(row, event, label) <= length, f"{label} 的{event}晚于终点")
        if success:
            wins.add(initial)
    _require(_count(data, "整任务成功", where) == len(wins), f"{where} 成功汇总与逐局不符")
    return wins, {
        "成功": len(wins),
        "曾入屉": sum(row["入屉"] is not None for row in rows),
        "曾关屉": sum(row["关屉"] is not None for row in rows),
    }


def _paired(before, after):
    return {"转成功": sorted(after - before), "转失败": sorted(before - after),
            "净增": len(after) - len(before)}


def check(run):
    """返回按相同 30 个初态配对的验收结果，不以成功率作为通过条件。"""
    _require(run.name in ("C",), f"未知组别 {run.name}")
    episodes = _training(run)
    end = episodes[-1]
    # U032 可能落在一局的多次更新中间，不能用该局末的更新数替代。
    targets = {"U000": 0, "U032": 32}
    targets.update({f"E{n:03d}": episodes[n - 1]["updates"] for n in (60, 120, 180)})
    for label in ("U000","U032"):
        folder=run/("eval-"+label)
        _require((folder/"weights"/str(targets[label])/"_CHECKPOINT_METADATA").is_file(), "缺少评估权重 "+label)
    for episode in (60,120,180):
        step=episodes[episode-1]["step"]
        _require((run/"checkpoints"/str(step)/"_CHECKPOINT_METADATA").is_file(),"缺模型 "+str(episode))
    report, wins = {}, {}
    for tag, updates in targets.items():
        report[tag] = {"更新": updates}
        wins[tag] = {}
        for policy in ("base", "expo"):
            wins[tag][policy], report[tag][policy] = _evaluate(run, tag, policy, updates)
        report[tag]["完整相对基础"] = _paired(wins[tag]["base"], wins[tag]["expo"])
    return {
        "组": run.name, "训练局数": len(episodes), "环境步": end["step"],
        "预热成功": episodes[9]["online_successes"], "训练成功含预热": end["online_successes"],
        "更新": end["updates"], "优化器更新": end["optimizer_updates"],
        "筛选器跳过": end["filter_skipped_updates"], "评估": report,
        "配对": {
            f"{start}→{stop}": {p: _paired(wins[start][p], wins[stop][p]) for p in ("base", "expo")}
            for start, stop in (("U000", "U032"), ("U032", "E180"), ("U000", "E180"))
        },
    }
