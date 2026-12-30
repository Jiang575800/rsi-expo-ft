"""同一完整主令局的定时分支。前缀只重放动作，切点沿用原局的动作随机键。"""

from contextlib import closing
from copy import deepcopy
from time import monotonic

import sparse as s


def _key(words):
    # 真实策略在 sample 中把 uint32 向量放到推理卡；纯 Python 测试也可重放。
    s.require(words and all(type(x) is int and 0 <= x < 2**32 for x in words), "随机键格式不符")
    try:
        import numpy as np
    except ImportError:
        from array import array
        return array("I", words)
    return np.asarray(words, dtype=np.uint32)


def _checked(a, b):
    pair = s.check_pair(a, b)
    s.require(pair["ok"] and pair["first_prompt_diff"] == b["cut"], f"定时分支配对失败 {pair}")
    return b


def branch(base, agent, factory, a, t, *, check_control=False):
    """t 表示已执行步数。若基线已结束，无需重跑，仍以未实际介入的 B 局计入。"""
    started = monotonic()
    s.require(type(t) is int and t >= 0, "切点必须是非负整数")
    s.require((base.MAIN, base.PUT) == (s.MAIN, s.PUT), "主令或子令变化")
    init, seed = a["init"], a["seed"]
    s._validate(a, dict(init=init, policy_seed=seed, arm="A", cap=s.HORIZON), None)
    if t >= a["step"]:
        b = deepcopy(a)
        b.pop("event", None)
        b.update(arm="B", planned=t, seconds=0.0)
        return _checked(a, b)

    s.require(t % s.BLOCK == 0, "切点必须与动作块对齐")
    k = t // s.BLOCK
    rows = deepcopy(a["rows"][:t])
    blocks = deepcopy(a["blocks"][:k])
    with closing(factory()) as env:
        obs = env.reset(init_id=init)
        sensors = base.Sensors(env)
        start = base.fingerprint(env, obs)
        origin = sensors.read(obs)
        s.require(start == a["start"] and origin == a["origin"], "初态观测或物理量不符")
        # 原适配器在 step 内转 float32。完整执行仿真和渲染，跳过前缀的重复推理。
        for row in rows:
            obs, _, done, timeout = env.step(row["action"])
            s.require(not done and not timeout, "前缀提前结束")
            s.require(base.fingerprint(env, obs) == row["state"],
                      f"主令前缀第 {row['step']} 步指纹不符")
        cut_state = rows[-1]["state"] if t else start
        height = (rows[-1] if t else origin)["bowl_height"]
        key = _key(a["blocks"][k]["key"])
        if check_control:
            # 同进程先用恢复的键和观测校验 A 下一块动作，环境不前进。
            baseline, _ = base.sample(agent, key, obs, s.MAIN)
            recorded = a["rows"][t:t+s.BLOCK]
            s.require(len(baseline) == s.BLOCK and all(x.tolist() == y["action"]
                      for x, y in zip(baseline, recorded)), f"第 {t} 步主令动作块未精确复现")
        for step in range(t, s.HORIZON, s.BLOCK):
            words = key.tolist()
            if step < a["step"]:
                s.require(words == a["blocks"][step // s.BLOCK]["key"],
                          f"第 {step} 步动作随机键错位")
            prompt = s.PUT if step < t + s.LENGTH else s.MAIN
            blocks.append(dict(step=step, key=words, prompt=prompt,
                               tokens=base.token_digest(agent, obs, prompt)))
            actions, key = base.sample(agent, key, obs, prompt)
            s.require(len(actions) == s.BLOCK, "策略动作块长度变化")
            for n, action in enumerate(actions, step + 1):
                obs, _, done, timeout = env.step(action)
                row = dict(step=n, action=action.tolist(), prompt=prompt,
                           state=base.fingerprint(env, obs), **sensors.read(obs))
                rows.append(row)
                s.require(bool(done) == (row["closed"] and row["placed"]), "原生成功判据不符")
                s.require(bool(timeout) == (n == s.HORIZON and not done), "环境时限不符")
                if done or timeout:
                    break
            if done or timeout:
                break
    b = dict(init=init, seed=seed, arm="B", cap=s.HORIZON, start=start, origin=origin,
             decisions=[], planned=t, cut=t, height=height, cut_state=cut_state,
             put_steps=min(s.LENGTH, n - t), success=bool(done), step=n,
             end="成功" if done else "超时", blocks=blocks, rows=rows, seconds=monotonic() - started)
    if check_control:
        b["control_verified"] = True
    return _checked(a, b)
