"""任务 1。单卡完整 EXPO 和本地视觉教师按观测交互，轮末再学习。"""
from run1 import SEED, DEADLINE, spec, ON, BUDGET, D, write, waitfile, sha, u
from contextlib import closing
from dispatch import next_command, check_episode, MENU_IDS
from pathlib import Path
import os, sys, io, json, zipfile, time, traceback
import numpy as np
from PIL import Image
import jax
import task1_zero_api as base
from expo_ft.libero_driver import settle_v4_episode

def read(p):
    return json.loads(p.read_bytes())
MENU = read(D / 'plan.json')['menu']
CASES = [12, 8, 5, 6, 9, 1, 2, 3, 4, 7, 10, 11, 0, 13, 8, 9, 5, 6]
CASES = CASES[:14] * 3
TEST = list(range(20, 50))
assert len(CASES) == 42 and set(CASES) == set(range(14))
assert MENU['MAIN'] == base.MAIN and MENU['PUT'] == base.PUT and (MENU['CLOSE'] == 'close the top drawer of the cabinet')
assert [read(D / 'plan.json')['plan'][k] for k in ('action', 'first', 'second')] == ['accept', 'CLOSE', 'PUT']

def metrics(d):
    return {**{k: d[k] for k in ('e', 'i', 'mode', 'n', 'success', 'start', 'seed', 'version')}, 'closed': d['rows'][-1]['closed'], 'placed': d['rows'][-1]['placed'], 'ever_closed': any((x['closed'] for x in d['rows'])), 'ever_placed': any((x['placed'] for x in d['rows'])), 'edited': sum((x['idx'] >= 8 for x in d['blocks'])), 'blocks': len(d['blocks']), 'calls': len(d['decisions']), 'close_steps': sum((x['cmd'] == 'CLOSE' for x in d['rows'])), 'switches': sum((a['active'] != a['choice'] for a in d['decisions'])), 'put_steps': sum((x['cmd'] == 'PUT' for x in d['rows']))}

def episode(a, task, i, e, mode, seed, proc):
    assert mode in ('expo', 'vla') and proc is None and (e == 0)
    train = False
    assert train == (proc is not None) and i in (task.train_init_ids if train else TEST)
    policy = a
    rows = []
    blocks = []
    decisions = []
    frames = {}
    raw = []
    cmd = 'MAIN'
    with closing(u.Factory(task, 'train' if train else 'test')()) as env:
        obs = env.reset(init_id=i)
        sense = base.Sensors(env)
        start = base.fingerprint(env, obs)
        origin = sense.read(obs)
        for t in range(0, 250, 5):
            if (D / 'STOP').exists() or (D.parent / 'STOP').exists() or (D.parent.parent / 'night1229demov2' / 'STOP').exists() or time.time() >= DEADLINE:
                raise RuntimeError('已暂停')
            cmd = next_command(train, t, cmd, None, decisions)
            key = jax.random.fold_in(base.initial_key(seed, i), t)
            plan, policy, info = policy.replace(rng=key).sample_actions({**obs, 'prompt': MENU[cmd], 'rsi_task_id': 0}, only_base_actions=mode == 'vla')
            idx = info.get('selected', 0)
            scores = info.get('scores', [])
            if mode != 'vla':
                assert len(scores) == 16 and int(np.argmax(scores)) == idx and np.isfinite(scores).all()
            blocks.append(dict(t=t, idx=idx, scores=scores, key=key.tolist(), cmd=cmd))
            for action in np.asarray(plan)[:5]:
                act = np.clip(action, -1, 1).astype(np.float32)
                assert act.shape == (7,) and np.isfinite(act).all()
                prev = obs
                obs, r, done, timeout = env.step(act)
                n = len(rows) + 1
                sensors = sense.read(obs)
                assert bool(done) == bool(sensors['closed'] and sensors['placed']) and bool(timeout) == (n == 250 and (not done))
                assert float(r) == float(done), (n, r, done)
                rows.append(dict(step=n, action=act.tolist(), reward=float(r), cmd=cmd, terminal=bool(done or timeout), state=base.fingerprint(env, obs), **sensors))
                if done or timeout:
                    break
            if done or timeout:
                break
    assert done or timeout
    d = dict(e=e, i=i, seed=seed, mode=mode, start=start, origin=origin, version=int(a.actor_train_state.step), n=n, success=bool(done), decisions=decisions, rows=rows, blocks=blocks, main=MENU['MAIN'])
    check_episode(d)
    assert not decisions and all((v['cmd'] == 'MAIN' for v in rows))
    return (d, raw)
