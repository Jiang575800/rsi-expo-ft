"""冻结介入现场后只更换后续动作种子。每组从原初态复演，不再调用教师。"""

from contextlib import closing
from hashlib import sha256
from math import isfinite
from struct import pack

BLOCK, HORIZON = 5, 250


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prefix(source):
    """接受完整 C 局、截至介入点的记录、原始历史分支或带 snapshot 的包装。"""
    snap = source.get("snapshot")
    request = None
    if snap is not None:
        init = snap.get("init_id", source.get("init"))
        original = snap.get("policy_seed", source.get("seed"))
        cut = snap["step"]
        require(snap.get("env_seed", 42) == 42 and
                (source.get("init", init), source.get("seed", original), source.get("cut", cut))
                == (init, original, cut), "历史快照身份或切点不符")
        actions = snap["actions"]
        state = snap["fingerprint"]
    else:
        init, original, cut = source["init"], source["seed"], source["cut"]
        require(type(cut) is int and 0 < cut <= len(source["rows"]), "缺少有效介入前缀")
        rows = source["rows"][:cut]
        require(all(row.get("step", i) == i for i, row in enumerate(rows, 1)), "控制步错位")
        actions = [row["action"] for row in rows]
        state = rows[-1]["state"]
        if "decisions" in source:
            puts = [d for d in source["decisions"] if d["choice"] == "PUT"]
            require(source.get("arm", "C") == "C" and len(puts) == 1, "缺少唯一的教师介入")
            answer = puts[0]
            request = answer.get("request_hash")
            require(answer.get("status", "completed") == "completed" and request
                    and (answer.get("init_id", init), answer.get("seed", original),
                         answer["step"], answer.get("mode", "entry")) == (init, original, cut, "entry"),
                    "教师回执与切点不符")
    require(type(init) is int and init >= 0 and type(original) is int and original >= 0,
            "原始初态或种子异常")
    require(type(cut) is int and 0 < cut < HORIZON and cut % BLOCK == 0
            and len(actions) == cut and state and source.get("cut_state", state) == state,
            "前缀长度或切点指纹不符")
    digest = sha256()
    for action in actions:
        require(len(action) == 7 and all(isfinite(x) and -1 <= x <= 1 for x in action),
                "历史动作越界")
        digest.update(pack("<7f", *action))
    checksum = digest.hexdigest()
    if snap is not None:
        require(snap.get("prefix_sha256", checksum) == checksum, "历史动作摘要不符")
    return init, original, cut, actions, state, checksum, request


def repeat(base, agent, factory, source, seed, arm, duration=50):
    """动作种子在 cut 完成后重置。lift_step 是相对切点的第 3 个连续达标步。"""
    require(arm in ("MAIN", "PUT"), "分支须为 MAIN 或 PUT")
    require(type(seed) is int and 0 <= seed < 2**32, "后续种子须为无符号 32 位整数")
    require(type(duration) is int and 0 < duration <= HORIZON and duration % BLOCK == 0,
            "干预长度须为 5 步的正倍数")
    init, original, cut, actions, target, checksum, request = prefix(source)
    with closing(factory()) as env:
        obs = env.reset(init_id=init)
        if "start" in source:
            require(base.fingerprint(env, obs) == source["start"], "开局指纹不符")
        # LiberoProEnv.step 将 JSON 动作统一转成 float32，与首次执行相同。
        for action in actions:
            obs, _, done, timeout = env.step(action)
            require(not done and not timeout, "复演在切点前已终止")
        require(base.fingerprint(env, obs) == target, "介入点指纹不符")
        sensors = base.Sensors(env)
        start = sensors.read(obs)
        height = start["bowl_height"]
        key = base.initial_key(seed, init)
        first = key.tolist() if hasattr(key, "tolist") else key
        first_prompt = base.PUT if arm == "PUT" else base.MAIN
        tokens = base.token_digest(agent, obs, first_prompt)
        lift_step = None
        streak = put_steps = 0
        peak = 0.0
        for t in range(cut, HORIZON, BLOCK):
            active = arm == "PUT" and t - cut < duration
            block, key = base.sample(agent, key, obs, base.PUT if active else base.MAIN)
            require(len(block) == BLOCK, "重规划块长度不符")
            for n, action in enumerate(block, t + 1):
                obs, _, done, timeout = env.step(action)
                put_steps += int(active)
                row = sensors.read(obs)
                require(bool(done) == (row["closed"] and row["placed"])
                        and bool(timeout) == (n == HORIZON and not done), "原生终止条件不符")
                rise = row["bowl_height"] - height
                require(isfinite(rise), "碗高异常")
                peak = max(peak, rise)
                streak = streak + 1 if rise >= 0.02 - 1e-12 else 0
                if streak == 3 and lift_step is None:
                    lift_step = n - cut
                if done or timeout:
                    return dict(
                        init=init, source_seed=original, seed=seed, cut=cut, arm=arm,
                        duration=duration, put_steps=put_steps, success=bool(done), end_step=n,
                        closed_at_cut=bool(start["closed"]), placed_at_cut=bool(start["placed"]),
                        closed=bool(row["closed"]), placed=bool(row["placed"]),
                        lift_step=lift_step, lift50=lift_step is not None and lift_step <= 50,
                        lift75=lift_step is not None and lift_step <= 75, max_rise=float(peak),
                        prefix_sha256=checksum, cut_state=target, key=first, tokens=tokens,
                        request_hash=request, teacher_calls=0, updates=0,
                    )
    raise ValueError("环境未按时终止")
