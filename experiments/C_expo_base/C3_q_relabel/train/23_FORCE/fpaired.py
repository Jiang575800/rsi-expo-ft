"""FORCE 任务五的同期主评。只接收 feval 或 qtrain 的完整评估字典。
先在同一初态内按训练种子平均，再以初态为单位配对重采样。
"""

import hashlib
import math
import re
from statistics import mean, median

import numpy as np

IDS = tuple(range(20, 50))
N = len(IDS)
BOOT = 5000
BOOT_SEED = 20261218
TASK = "libero90_task_5"
COMMAND = "put the chocolate pudding in the top drawer of the cabinet and close it"
NORM = "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84"
COUNTS = ("整任务成功", "未入屉", "入屉后未完成", "超时", "曾入屉", "曾关屉")
META = {"臂", "LoRA散列", "归一化散列", "训练随机键"}
TRACE = {
    "初始物理与观测",
    "初始观测",
    "随机键",
    "逐块随机键",
    "下一键",
    "首块",
    "动作",
    "动作摘要",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(x):
    return type(x) is int


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def fingerprint(s):
    return isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s) is not None


def check_trace(row):
    init = row["初始观测"]
    require(
        set(init) == {"image", "wrist_image", "state"}
        and all(fingerprint(v) for v in init.values())
        and fingerprint(row["初始物理与观测"]),
        "初始观测或物理指纹无效",
    )
    n = row["步"]
    keys = row["逐块随机键"]
    require(
        len(keys) == (n + 4) // 5
        and all(
            type(k) is list
            and len(k) == 2
            and all(integer(v) and 0 <= v < 2**32 for v in k)
            for k in [*keys, row["随机键"], row["下一键"]]
        ),
        "随机键形状或块数无效",
    )
    require(
        keys[0] == row["随机键"]
        and (len(keys) == 1 or keys[1] == row["下一键"])
        and len({tuple(k) for k in keys}) == len(keys),
        "采样键错位或重复",
    )
    actions = np.asarray(row["动作"])
    plan = np.asarray(row["首块"])
    for a, steps in ((actions, n), (plan, 10)):
        require(
            a.shape == (steps, 7) and a.dtype.kind in "iuf" and np.isfinite(a).all(),
            "动作形状或数值无效",
        )
    actual = actions.astype("<f4")
    k = min(5, n)
    require(
        np.array_equal(actions, actual)
        and np.max(np.abs(actual)) <= 1
        and np.array_equal(np.clip(plan[:k], -1, 1).astype("<f4"), actual[:k]),
        "首块与实际执行不符",
    )
    require(
        hashlib.sha256(actual.tobytes()).hexdigest() == row["动作摘要"], "动作摘要不符"
    )


def validate(doc):
    name = doc["组"]
    seed = doc["训练种子"]
    step = doc["更新"]
    require(
        isinstance(name, str)
        and name.strip()
        and integer(seed)
        and seed >= 0
        and integer(step)
        and step > 0,
        "组名、训练种子或更新异常",
    )
    require(
        integer(doc["评估种子"])
        and doc["评估种子"] == 42
        and integer(doc["局数"])
        and doc["局数"] == N
        and number(doc["评估秒"])
        and doc["评估秒"] > 0,
        "评估种子、局数或耗时异常",
    )
    traced = bool(META.intersection(doc))
    if traced:
        require(
            META.issubset(doc)
            and doc["归一化散列"] == NORM
            and all(fingerprint(doc[k]) for k in ("LoRA散列", "训练随机键")),
            "模型、随机流或归一化缺少有效指纹",
        )
        arm = doc["臂"]
        require(
            isinstance(arm, str) and arm.strip() and arm != "CHECK",
            "技术试验不可混入主评",
        )
    else:
        # 历史 qtrain 依赖运行目录名区分处理组。
        m = re.fullmatch(r"(.+)_([0-9]+)_([0-9]+)", name)
        require(
            m and int(m[2]) == seed and int(m[3]) >= step,
            "历史 qtrain 组名、种子或终点不符",
        )
        arm = m[1]
    metric = doc["评估"]
    require(
        metric["sft_only"] is True
        and metric["split"] == "test"
        and integer(metric["teacher_calls"])
        and metric["teacher_calls"] == 0
        and set(metric["tasks"]) == {TASK},
        "不是任务五基础 VLA 主评",
    )
    task = metric["tasks"][TASK]
    rows = doc["逐局"]
    trials = task["trials"]
    require(
        type(rows) is list and type(trials) is list and len(rows) == len(trials) == N,
        "逐局或驱动记录数量错误",
    )
    for init, row, trial in zip(IDS, rows, trials, strict=True):
        n = row["步"]
        ok = row["整任务成功"]
        entered = row["入屉"]
        closed = row["关屉"]
        require(
            integer(row["初态"]) and row["初态"] == init,
            "布局缺失、重复或顺序与标准主评不符",
        )
        require(
            integer(n)
            and 0 < n <= 200
            and type(ok) is bool
            and (ok or n == 200)
            and row["超时"] is (not ok),
            "成功标记、超时或步数不成立",
        )
        require(
            all(x is None or (integer(x) and 0 <= x <= n) for x in (entered, closed))
            and (not ok or (entered is not None and closed is not None)),
            "阶段步数或成功事件有误",
        )
        after = row["入屉后至结束"]
        require(
            (after is None and entered is None)
            or (entered is not None and integer(after) and after == n - entered),
            "入屉后时长矛盾",
        )
        require(
            entered is None or entered != closed or (ok and n == entered),
            "两项谓词已同时成立却未立即结束",
        )
        require(
            integer(trial["init_id"])
            and trial["init_id"] == init
            and integer(trial["steps"])
            and trial["steps"] == n
            and trial["success"] is ok
            and trial["command"] == COMMAND
            and "block_prompts" not in trial,
            "与任务驱动逐局结果不一致",
        )
        require(bool(TRACE.intersection(row)) == traced, "记录混用 feval 与 qtrain")
        if traced:
            check_trace(row)
    success = sum(r["整任务成功"] for r in rows)
    entered = sum(r["入屉"] is not None for r in rows)
    closed = sum(r["关屉"] is not None for r in rows)
    for k, v in zip(
        COUNTS,
        (success, N - entered, entered - success, N - success, entered, closed),
        strict=True,
    ):
        require(integer(doc[k]) and doc[k] == v, f"逐局记录与汇总不符 {k}")
    require(
        integer(task["successes"])
        and task["successes"] == success
        and integer(task["episodes"])
        and task["episodes"] == N
        and all(
            number(v) and math.isclose(v, success / N, rel_tol=0, abs_tol=1e-12)
            for v in (metric["macro_success_rate"], task["success_rate"])
        ),
        "驱动成功率或局数不符",
    )
    if traced:
        require(
            len({r["初始物理与观测"] for r in rows}) == N
            and len({tuple(r["随机键"]) for r in rows}) == N,
            "不同初态复用了物理起点或随机键",
        )
    return traced, arm


def collect(docs):
    require(type(docs) is list and docs, "需要非空主评列表")
    runs = {}
    labels = set()
    for doc in docs:
        traced, arm = validate(doc)
        labels.add((traced, arm))
        seed = doc["训练种子"]
        require(seed not in runs, "同一臂同一种子出现多份记录，不能自动挑选")
        runs[seed] = doc
    require(len(labels) == 1, "跨种子混用了不同处理或评估来源")
    return runs, labels.pop()


def check_pairing(docs):
    require(len({x["组"] for x in docs}) == len(docs), "重复使用同一组评估")
    require(len({x["更新"] for x in docs}) == 1, "更新点不同")
    if "臂" in docs[0]:
        for rows in zip(*(d["逐局"] for d in docs), strict=True):
            longest = max(rows, key=lambda r: len(r["逐块随机键"]))
            for r in rows:
                require(
                    all(
                        r[k] == longest[k]
                        for k in ("初始物理与观测", "初始观测", "随机键", "下一键")
                    )
                    and r["逐块随机键"]
                    == longest["逐块随机键"][: len(r["逐块随机键"])],
                    "同布局的物理、相机或评估噪声不匹配",
                )


def compare(seed, w, c):
    details = []
    for a, b in zip(w["逐局"], c["逐局"], strict=True):
        together = a["入屉"] is not None and b["入屉"] is not None
        details.append(
            {
                "初态": a["初态"],
                "W成功": a["整任务成功"],
                "对照成功": b["整任务成功"],
                "净胜": int(a["整任务成功"]) - int(b["整任务成功"]),
                "首次入屉步差": a["入屉"] - b["入屉"] if together else None,
            }
        )
    win = [d["初态"] for d in details if d["净胜"] == 1]
    loss = [d["初态"] for d in details if d["净胜"] == -1]
    delta = [d["首次入屉步差"] for d in details if d["首次入屉步差"] is not None]
    return {
        "训练种子": seed,
        "W": {k: w[k] for k in ("组", *COUNTS)},
        "对照": {k: c[k] for k in ("组", *COUNTS)},
        "独胜": len(win),
        "独负": len(loss),
        "净胜": len(win) - len(loss),
        "独胜布局": win,
        "独负布局": loss,
        "共同入屉": len(delta),
        "首次入屉步差均值": mean(delta) if delta else None,
        "首次入屉步差中位数": median(delta) if delta else None,
        "逐布局": details,
    }


def summarize_layout(rows):
    steps = [r["首次入屉步差"] for r in rows if r["首次入屉步差"] is not None]
    return {
        "初态": rows[0]["初态"],
        "W成功率": mean(int(r["W成功"]) for r in rows),
        "对照成功率": mean(int(r["对照成功"]) for r in rows),
        "净胜": mean(r["净胜"] for r in rows),
        "共同入屉种子数": len(steps),
        "首次入屉步差": mean(steps) if steps else None,
    }


def paired(list_of_eval_dicts_W, list_of_eval_dicts_control):
    """只统计同期主评。结果方向为 W 减对照。输入不合规时抛出 ValueError。"""
    try:
        w, (tw, aw) = collect(list_of_eval_dicts_W)
        c, (tc, ac) = collect(list_of_eval_dicts_control)
        require(tw == tc and aw != ac, "不同评估来源或同一处理不可合并")
        require(w.keys() == c.keys(), "对照缺种子或训练种子不匹配")
        check_pairing([*w.values(), *c.values()])
    except (KeyError, IndexError, TypeError, OverflowError) as e:
        raise ValueError(f"主评结构错误 {e}") from e
    seeds = sorted(w)
    per = [compare(s, w[s], c[s]) for s in seeds]
    layouts = [
        summarize_layout(rows) for rows in zip(*(p["逐布局"] for p in per), strict=True)
    ]
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(N, size=(BOOT, N))
    diffs = np.asarray([r["净胜"] for r in layouts], dtype=float)
    ci = np.quantile(diffs[draws].sum(axis=1), [0.025, 0.975])
    delta = [r["首次入屉步差"] for r in layouts if r["首次入屉步差"] is not None]
    out = {k: mean(p[k] for p in per) for k in ("独胜", "独负", "净胜", "共同入屉")}
    for label, arm in (("W", aw), ("对照", ac)):
        out[label] = {"臂": arm, **{k: mean(p[label][k] for p in per) for k in COUNTS}}
    return {
        **out,
        "训练种子": seeds,
        "更新": w[seeds[0]]["更新"],
        "布局数": N,
        "逐种子": per,
        "逐布局": layouts,
        "净胜95%区间": ci.tolist(),
        "成功率差": out["净胜"] / N,
        "成功率差95%区间": (ci / N).tolist(),
        "可比较入屉布局数": len(delta),
        "首次入屉步差均值": mean(delta) if delta else None,
        "首次入屉步差中位数": median(delta) if delta else None,
        "重采样次数": BOOT,
        "重采样种子": BOOT_SEED,
        "主评来源": "feval" if tw else "qtrain",
        "口径": "W 减对照。局数与净胜按每种子 30 局平均。首次入屉步差仅纳入同种子双方均入屉的布局，先在布局内平均，负值表示 W 更早。区间先平均同一布局所有种子的成功差，再对 30 个布局成对有放回重采样。仅反映布局变异。输入做内部一致性核验，文件来源需由运行回执确认。",
    }
