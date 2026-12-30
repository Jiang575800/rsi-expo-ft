"""任务 1 稀疏同步实验。每局从头执行，按种子、分组、局序保存可复核轨迹。

调用方提供 test 或 train 的 factory()，负责权重、任务和教师账本校验。
before_episode(event) 可在新局之前抛出异常或返回 False 暂停。已完成的局不会重复执行。
"""

import hashlib
import json
import os
import time
from contextlib import closing
from io import BytesIO
from pathlib import Path
from random import Random

VERSION = "sparse-20261221-v1"
MAIN = "close the top drawer of the cabinet and put the black bowl on top of it"
PUT = "put the black bowl on top of the cabinet"
ENTRY = (85, 100, 115, 140, 165)
BLOCK, LENGTH, HORIZON, BUDGET = 5, 50, 250, 2200
PAIRS = (
    (32, 46), (23, 31), (45, 25), (33, 40), (30, 20),
    (35, 44), (43, 39), (29, 38), (36, 28), (26, 49),
    (24, 42), (27, 47), (37, 34), (48, 22), (41, 21),
)
PILOT = ((36, 48),)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_bytes())


def _atomic(path, value, *, update=False):
    data = value if isinstance(value, bytes) else (
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    if not update and path.exists():
        require(path.read_bytes() == data, f"已封存内容不一致，停止复用 {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    with part.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    part.replace(path)


def _frame(obs):
    from PIL import Image

    images = [Image.fromarray(obs[k]) for k in ("image", "wrist_image")]
    w, h = images[0].size
    require(
        w == h and all(im.size == (w, h) and im.mode == "RGB" for im in images),
        "双视角图像格式异常",
    )
    canvas = Image.new("RGB", (2 * w, h))
    for i, im in enumerate(images):
        canvas.paste(im, (i * w, 0))
    buf = BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def _ask(teacher, init, seed, t, frames, folder):
    """只记教师回执和当时可见的画面。中断续跑必须匹配三帧、初态、种子与决策点。"""
    identity = dict(init_id=init, seed=seed, step=t, mode="entry",
                    frames_sha256=[hashlib.sha256(x).hexdigest() for x in frames])
    if folder is not None:
        for i, frame in enumerate(frames):
            _atomic(folder / f"{t:03d}-{i}.png", frame)
        receipt = folder / f"{t:03d}.json"
        if receipt.exists():
            stored = _read(receipt)
            require(all(stored[k] == v for k, v in identity.items()), "续跑判断点身份不符")
            return {**stored, "replayed": True}
    start = time.monotonic()
    try:
        row = teacher.ask(init, seed, t, "entry", frames)
    except getattr(teacher, "recoverable_errors", (TimeoutError, ConnectionError)) as exc:
        row = dict(status="failed", choice=None, error_type=type(exc).__name__)
    for k, value in identity.items():
        require(row.get(k, value) == value, "教师回执与当前判断点不符")
    answer = {**identity, **row, "wait_seconds": time.monotonic() - start}
    answer.setdefault("status", "completed")
    require(
        (answer["status"] == "completed" and answer.get("choice") in ("MAIN", "PUT")
         and answer.get("request_hash"))
        or (answer["status"] == "failed" and answer.get("choice") is None),
        "无效教师回执",
    )
    answer.setdefault("choice", None)
    if folder is not None:
        _atomic(receipt, answer)
    return answer


def rollout(base, agent, factory, init, seed, arm, *, planned=None, cap=HORIZON,
            teacher=None, frames_dir=None, entry=ENTRY):
    """A 主令、B 按 planned 固定介入、C 仅首次 PUT 介入。cut 指已完成的控制步数。"""
    require(arm in ("A", "B", "C"), "未知分组")
    require(0 < cap <= HORIZON, "单局预算越界")
    require((base.MAIN, base.PUT) == (MAIN, PUT), "指令发生变化")
    require(planned is None or (arm == "B" and 0 <= planned < HORIZON and planned % BLOCK == 0),
            "固定介入点越界")
    require(arm != "C" or teacher is not None, "C 组必须有教师")
    require(all(20 <= t < HORIZON and t % BLOCK == 0 for t in entry)
            and tuple(entry) == tuple(sorted(set(entry))), "询问点无效")
    checks = [t for t in entry if t < cap] if arm == "C" else []
    frame_steps = {t - lag for t in checks for lag in (20, 10, 0)}
    render = getattr(base, "frame_pair", None) or getattr(teacher, "frame_pair", None) or _frame
    frames = {}
    decisions, rows, blocks = [], [], []
    cut = height = cut_state = None
    started = time.monotonic()
    with closing(factory()) as env:
        obs = env.reset(init_id=init)
        sensors = base.Sensors(env)
        start = base.fingerprint(env, obs)
        origin = sensors.read(obs)
        key = base.initial_key(seed, init)
        for t in range(0, cap, BLOCK):
            if cut is None and t in frame_steps:
                frames[t] = render(obs)
                if t in checks:
                    answer = _ask(teacher, init, seed, t, [frames[t - lag] for lag in (20, 10, 0)],
                                  frames_dir)
                    decisions.append(answer)
                    if answer["choice"] == "PUT":
                        planned = t
            if t == planned:
                cut = t
                cut_state = rows[-1]["state"] if t else start
                height = (rows[-1] if t else origin)["bowl_height"]
            prompt = PUT if cut is not None and t < cut + LENGTH else MAIN
            blocks.append(dict(step=t, key=key.tolist(), prompt=prompt,
                               tokens=base.token_digest(agent, obs, prompt)))
            actions, key = base.sample(agent, key, obs, prompt)
            require(len(actions) == BLOCK, "策略动作块长度变化")
            for action in actions:
                obs, _, done, timeout = env.step(action)
                n = len(rows) + 1
                row = dict(step=n, action=action.tolist(), prompt=prompt,
                           state=base.fingerprint(env, obs), **sensors.read(obs))
                rows.append(row)
                require(bool(done) == (row["closed"] and row["placed"]), "原生成功判据不符")
                require(bool(timeout) == (n == HORIZON and not done), "环境时限不符")
                if done or timeout or n == cap:
                    break
            if done or timeout or n == cap:
                break
    return dict(init=init, seed=seed, arm=arm, cap=cap, start=start, origin=origin,
                decisions=decisions, planned=planned, cut=cut, height=height, cut_state=cut_state,
                put_steps=sum(r["prompt"] == PUT for r in rows), success=bool(done), step=n,
                end="成功" if done else ("超时" if timeout else "预算截尾"),
                blocks=blocks, rows=rows, seconds=time.monotonic() - started)


def check_pair(a, b):
    """不因同状态复现失败删除整局。标明首次指令分歧及不符的证据。"""
    require((a["init"], a["seed"]) == (b["init"], b["seed"]), "初态或动作种子错配")
    issues = {}
    if a["start"] != b["start"] or a["origin"] != b["origin"]:
        issues["start"] = 0
    common = min(a["step"], b["step"])
    diff = None
    for x, y in zip(a["blocks"], b["blocks"]):
        t = x["step"]
        if (t, x["key"]) != (y["step"], y["key"]):
            issues.setdefault("key", t)
        if diff is None and x["prompt"] != y["prompt"]:
            diff = t
        if (x["prompt"] == y["prompt"]) != (x["tokens"] == y["tokens"]):
            issues.setdefault("tokens", t)
    until = common if diff is None else diff
    for x, y in zip(a["rows"][:until], b["rows"][:until]):
        if x != y:
            issues.setdefault("prefix", x["step"])
            break
    if diff is None and a["step"] != b["step"]:
        shorter = min((a, b), key=lambda s: s["step"])
        if shorter["end"] != "预算截尾":
            issues["termination"] = common
    return dict(ok=not issues, shared_until=until, first_prompt_diff=diff, issues=issues)


def _validate(run, event, planned):
    n, arm = run["step"], event["arm"]
    require((run["init"], run["seed"], run["arm"], run["cap"]) ==
            (event["init"], event["policy_seed"], arm, event["cap"]), "续跑身份不符")
    require(0 < n <= run["cap"] and (run["success"] or n == run["cap"]), "局长错误")
    require([r["step"] for r in run["rows"]] == list(range(1, n + 1))
            and [b["step"] for b in run["blocks"]] == list(range(0, n, BLOCK)),
            "轨迹缺步")
    require(run["end"] == ("成功" if run["success"] else "超时" if n == HORIZON else "预算截尾"),
            "终局标记错误")
    answers = iter(run["decisions"])
    if arm == "C":
        for t in ENTRY:
            if t >= n:
                break
            d = next(answers, None)
            require(d and (d["init_id"], d["seed"], d["step"], d["mode"]) ==
                    (run["init"], run["seed"], t, "entry"), "教师回执缺失或错位")
            require((d["status"] == "failed" and d["choice"] is None)
                    or (d["status"] == "completed" and d["choice"] in ("PUT", "MAIN")
                        and d["request_hash"]), "教师回执状态异常")
            if d["choice"] == "PUT":
                planned = t
                break
    require(next(answers, None) is None and run["planned"] == planned, "计划与教师回执不符")
    cut = planned if planned is not None and planned < n else None
    require(run["cut"] == cut, "实际介入与计划不符")
    if cut is not None:
        anchor = run["rows"][cut - 1]
        require((run["cut_state"], run["height"]) == (anchor["state"], anchor["bowl_height"]),
                "切点指纹不符")
    for b in run["blocks"]:
        t = b["step"]
        prompt = PUT if cut is not None and cut <= t < cut + LENGTH else MAIN
        require(b["prompt"] == prompt and b["tokens"] and b["key"], "动作块与指令不符")
        for r in run["rows"][t:t + BLOCK]:
            require(r["prompt"] == prompt and (r["closed"] and r["placed"]) ==
                    (run["success"] and r["step"] == n), "控制步指令或终局谓词错误")
    require(run["put_steps"] == (min(LENGTH, n - cut) if cut is not None else 0), "短令长度错误")


def _describe(run):
    return {
        **{k: run[k] for k in ("init", "seed", "arm", "cap", "planned", "cut", "put_steps",
                                "success", "step", "end", "seconds")},
        "queries": len(run["decisions"]),
        "failures": [d["step"] for d in run["decisions"] if d["status"] == "failed"],
        "teacher_seconds": sum(d["wait_seconds"] for d in run["decisions"]),
        "replays": sum(bool(d.get("replayed")) for d in run["decisions"]),
        "cached": sum(bool(d.get("cached")) for d in run["decisions"]),
    }


class _Batch:
    def __init__(self, base, agent, factory, teacher, out, stage, seed, before_episode):
        self.base, self.agent, self.factory, self.teacher = base, agent, factory, teacher
        self.folder = Path(out) / f"{stage}-{seed}"
        self.before_episode = before_episode
        self.info = dict(version=VERSION, stage=stage, seed=seed, entry=list(ENTRY),
                         length=LENGTH, horizon=HORIZON, budget=BUDGET if stage == "early" else None)
        self.progress = dict(completed=0, steps=0, queries=0, failures=0)
        _atomic(self.folder / "protocol.json", self.info)

    def play(self, index, init, policy_seed, arm, *, cap=HORIZON, planned=None, donor=None):
        event = dict(**self.info, index=index, init=init, policy_seed=policy_seed, arm=arm, cap=cap,
                     max_queries=sum(t < cap for t in ENTRY) if arm == "C" else 0,
                     donor=donor, donor_plan=planned)
        name = f"{index:04d}-{arm}"
        path = self.folder / "episodes" / f"{name}.json"
        fresh = not path.exists()
        if fresh:
            if self.before_episode and self.before_episode({**event, **self.progress}) is False:
                raise InterruptedError("按预算暂停，下次从本局继续")
            run = rollout(self.base, self.agent, self.factory, init, policy_seed, arm, cap=cap,
                          teacher=self.teacher, planned=planned, frames_dir=self.folder / "frames" / name)
            run["event"] = event
            _validate(run, event, planned)
            _atomic(path, run)
        # 首跑与续跑都以同一份序列化结果做前缀比较。
        run = _read(path)
        require(run["event"] == event, "不允许跨协议或互换计划复用轨迹")
        _validate(run, event, planned)
        info = _describe(run)
        self.progress["completed"] += 1
        self.progress["steps"] += run["step"]
        self.progress["queries"] += info["queries"]
        self.progress["failures"] += len(info["failures"])
        if fresh:
            progress = {**self.info, **self.progress, "last": info}
            _atomic(self.folder / "progress.json", progress, update=True)
            print("稀疏实验", self.folder.name, name, self.progress, flush=True)
        return run

    def finish(self, **results):
        summary = {**self.info, **self.progress, **results}
        _atomic(self.folder / "summary.json", summary)
        return summary


def _lift(run, t):
    anchor = run["rows"][t - 1]["bowl_height"]
    streak = 0
    for row in run["rows"][t:]:
        streak = streak + 1 if row["bowl_height"] - anchor >= 0.02 - 1e-12 else 0
        if streak == 3:
            return row["step"] - t
    return None


def _arm_stats(items):
    seconds = sum(x["seconds"] for x in items)
    hits = sum(x["success"] for x in items)
    return dict(episodes=len(items), successes=hits,
                planned=sum(x["planned"] is not None for x in items),
                actual=sum(x["cut"] is not None for x in items),
                failed_episodes=sum(bool(x["failures"]) for x in items),
                successes_per_hour=3600 * hits / seconds if seconds else None,
                **{k: sum(x[k] for x in items) for k in
                   ("step", "put_steps", "queries", "teacher_seconds", "seconds", "replays", "cached")})


def _compare(items, x, y):
    rescued = [r["init"] for r in items if r[x]["success"] and not r[y]["success"]]
    harmed = [r["init"] for r in items if r[y]["success"] and not r[x]["success"]]
    return dict(n=len(items), rescued=rescued, harmed=harmed,
                both_success=sum(r[x]["success"] and r[y]["success"] for r in items),
                both_failed=sum(not r[x]["success"] and not r[y]["success"] for r in items),
                net=len(rescued) - len(harmed), delta_pp=100 * (len(rescued) - len(harmed)) / len(items))


def run_full(base, agent, factory, teacher, out, seed, *, pilot=False, before_episode=None):
    """每个种子先跑 A、C，封存全部 C 的有无介入及时间，再按固定配对执行 B。"""
    pairs = PILOT if pilot else PAIRS
    donor = {i: j for a, b in pairs for i, j in ((a, b), (b, a))}
    ids = sorted(donor)
    require(ids == ([36, 48] if pilot else list(range(20, 50))), "配对布局不完整")
    batch = _Batch(base, agent, factory, teacher, out, "pilot" if pilot else "full",
                   seed, before_episode)
    groups = {}
    for k, i in enumerate(ids):
        groups[i] = {arm: batch.play(k, i, seed, arm) for arm in "AC"}
    plans = {i: groups[i]["C"]["planned"] for i in ids}
    _atomic(batch.folder / "plans.json", [
        dict(init=i, donor=donor[i], C=plans[i], B=plans[donor[i]]) for i in ids])
    items = []
    for k, i in enumerate(ids):
        j = donor[i]
        g = groups[i]
        g["B"] = batch.play(k, i, seed, "B", planned=plans[j], donor=j)
        checks = {x + y: check_pair(g[x], g[y]) for x, y in ("CA", "CB", "BA")}
        t = g["C"]["cut"]
        eligible = t is not None and checks["CA"]["ok"]
        items.append(dict(
            init=i, donor=j, checks=checks, plan_diff=plans[i] != plans[j],
            source_failed=any(d["status"] == "failed" for d in groups[j]["C"]["decisions"]),
            lift_after_cut={arm: _lift(g[arm], t) for arm in "AC"} if eligible else None,
            closed_at_cut=g["C"]["rows"][t-1]["closed"] if t is not None else None,
            **{arm: _describe(g[arm]) for arm in "ABC"}))
    local = [r["lift_after_cut"] for r in items if r["lift_after_cut"] is not None]
    return batch.finish(
        items=items, plan_differences=sum(r["plan_diff"] for r in items),
        affected_by_failure=[r["init"] for r in items if r["C"]["failures"] or r["source_failed"]],
        arms={a: _arm_stats([r[a] for r in items]) for a in "ABC"},
        comparisons={p: _compare(items, *p) for p in ("CA", "CB", "BA")},
        prefix_mismatches={p: [r["init"] for r in items if not r["checks"][p]["ok"]]
                           for p in ("CA", "CB", "BA")},
        lift={"n": len(local), **{str(t): {
            a: sum(d[a] is not None and d[a] <= t for d in local) for a in "AC"}
            for t in (50, 75)}},
    )


def schedule(seed):
    rng = Random(seed)
    for cycle in range(BUDGET):
        ids = list(range(14))
        rng.shuffle(ids)
        for init in ids:
            yield init, seed + 1000 * cycle


def run_early(base, agent, factory, teacher, out, seed, *, before_episode=None):
    """训练初态。每臂各计 2,200 个实际控制步，按局序而非成功序号配对。"""
    batch = _Batch(base, agent, factory, teacher, out, "early", seed, before_episode)
    used = dict.fromkeys("AC", 0)
    items = []
    for k, (i, policy_seed) in enumerate(schedule(seed)):
        group = {}
        item = dict(index=k, init=i, policy_seed=policy_seed)
        for arm in "AC":
            if used[arm] == BUDGET:
                continue
            cap = min(HORIZON, BUDGET - used[arm])
            run = group[arm] = batch.play(k, i, policy_seed, arm, cap=cap)
            used[arm] += run["step"]
            item[arm] = {**_describe(run), "cumulative": used[arm]}
        if len(group) == 2:
            item["check"] = check_pair(group["A"], group["C"])
        items.append(item)
        if min(used.values()) == BUDGET:
            break
    require(set(used.values()) == {BUDGET}, "采集预算不一致")
    arms = {}
    for a in "AC":
        records = [r[a] for r in items if a in r]
        hits = [r["cumulative"] for r in records if r["success"]]
        tail = records[-1]
        arms[a] = dict(**_arm_stats(records), success_steps=hits,
                       first=hits[0] if hits else None, second=hits[1] if len(hits) > 1 else None,
                       halfway=sum(t <= BUDGET // 2 for t in hits), per_1000=1000 * len(hits) / BUDGET,
                       censored_steps=tail["step"] if tail["end"] == "预算截尾" else 0)
    require(arms["C"]["queries"] <= 65, "询问次数超出每种子上限")
    return batch.finish(items=items, arms=arms, net=arms["C"]["successes"] - arms["A"]["successes"],
                        prefix_mismatches=[r["index"] for r in items if "check" in r and not r["check"]["ok"]])
