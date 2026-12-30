"""沿用封存的 A 主令前缀，在指定动作块重置一次噪声，续跑主令对照。"""

from contextlib import closing
from copy import deepcopy
from time import monotonic

import sparse as s


def _action(values):
    """真实仿真统一传入 float32 向量；无 NumPy 的 CPU 测试用等宽数组。"""
    s.require(len(values) == 7, "动作维数不符")
    try:
        import numpy as np
    except ImportError:
        from array import array
        return array("f", values)
    return np.asarray(values, dtype=np.float32)


def continue_main(base, agent, factory, orig, cut, newseed):
    """保留原局前 cut 步，为 cut 及以后的定时分支构建同一份新噪声 A。"""
    started = monotonic()
    s.require((base.MAIN, base.PUT) == (s.MAIN, s.PUT), "主令或子令变化")
    s.require(type(newseed) is int and 0 <= newseed < 2**32, "新种子须为无符号 32 位整数")
    s.require(type(cut) is int and 0 <= cut < orig["step"] and cut % s.BLOCK == 0,
              "必须在尚未终止的动作块起点重置")
    init = orig["init"]
    event = dict(init=init, arm="A", cap=s.HORIZON)
    s._validate(orig, dict(event, policy_seed=orig["seed"]), None)
    rows = deepcopy(orig["rows"][:cut])
    blocks = deepcopy(orig["blocks"][:cut // s.BLOCK])
    with closing(factory()) as env:
        obs = env.reset(init_id=init)
        sensors = base.Sensors(env)
        start = base.fingerprint(env, obs)
        origin = sensors.read(obs)
        s.require(start == orig["start"] and origin == orig["origin"], "初态指纹或物理量不符")
        for row in rows:
            obs, _, done, timeout = env.step(_action(row["action"]))
            s.require(not done and not timeout, "主令前缀提前结束")
            s.require(base.fingerprint(env, obs) == row["state"],
                      f"前缀第 {row['step']} 步指纹不符")
        key = base.initial_key(newseed, init)
        for step in range(cut, s.HORIZON, s.BLOCK):
            blocks.append(dict(step=step, key=key.tolist(), prompt=s.MAIN,
                               tokens=base.token_digest(agent, obs, s.MAIN)))
            actions, key = base.sample(agent, key, obs, s.MAIN)
            s.require(len(actions) == s.BLOCK, "动作块长度不符")
            for n, action in enumerate(actions, step + 1):
                action = _action(action)
                obs, _, done, timeout = env.step(action)
                row = dict(step=n, action=action.tolist(), prompt=s.MAIN,
                           state=base.fingerprint(env, obs), **sensors.read(obs))
                rows.append(row)
                s.require(bool(done) == (row["closed"] and row["placed"]), "原生成功判据不符")
                s.require(bool(timeout) == (n == s.HORIZON and not done), "环境时限不符")
                if done or timeout:
                    break
            if done or timeout:
                break
    result = dict(init=init, arm="A", seed=newseed, original_seed=orig["seed"], reset_at=cut,
                  cap=s.HORIZON, start=start, origin=origin, decisions=[], planned=None,
                  cut=None, height=None, cut_state=None, put_steps=0, success=bool(done),
                  step=n, end="成功" if done else "超时", blocks=blocks, rows=rows,
                  seconds=monotonic() - started)
    s._validate(result, dict(event, policy_seed=newseed), None)
    return result
