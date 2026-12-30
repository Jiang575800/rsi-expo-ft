"""任务 1 离线三臂试验。复演、训练、评测使用原云端单卡环境。导入模块不启动作业。"""
import argparse
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from audit import MAIN, PUT, DIGEST, audit, load, require, stable, windows

TRAIN = (621, 622, 623)
EVAL = (812701, 812702, 812703, 812704, 812705)
ARMS = {'main': (MAIN, 0.), 'replay': (MAIN, .25), 'relabel': (PUT, .25)}
STEPS = 65
LR = 5e-6
V1 = Path('/trisol/output/rsi-guide-single-1221/v1')


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def replay_one(d, factory, base):
    """按原动作复演整局，最后一步也核对通过之后才返回任何样本。"""
    chosen = {w['已执行步']: w for w in windows(d) if w['类别'] == '切换放碗'}
    require(len(chosen) == 5, '非首轮样本')
    result = []
    with closing(factory()) as env:
        obs = env.reset(init_id=d['init'])
        sensors = base.Sensors(env)
        require(base.fingerprint(env, obs) == d['start'], '初始指纹不符')
        for t, v in enumerate(d['rows']):
            if t in chosen:
                x = {k: np.array(obs[k], copy=True) for k in ('image', 'wrist_image', 'state')}
                x['actions'] = np.asarray([a['action'] for a in d['rows'][t:t+10]], np.float32)
                require(x['actions'].shape == (10, 7) and x['state'].shape == (8,)
                        and np.isfinite(x['state']).all(), '窗口形状或数值不符')
                require(all(x[k].dtype == np.uint8 and x[k].shape == (256, 256, 3)
                            for k in ('image', 'wrist_image')), '双视角格式不符')
                result.append(x)
            obs, _, done, timeout = env.step(np.asarray(v['action'], np.float32))
            require(base.fingerprint(env, obs) == v['state'], f"复演漂移 {d['path']} 第 {t+1} 步")
            sensed = sensors.read(obs)
            require(all(sensed[k] == v[k] for k in ('closed', 'placed', 'contact', 'double_contact'))
                    and done == (t+1 == d['step']) and not timeout, '阶段或终局不符')
    return result


def primary():
    runs = load()
    summary, _, items = audit(runs)
    chosen = [w for w in items if w['类别'] == '切换放碗']
    require(len(chosen) == 65 and summary['首轮独立回合数'] == 13, '首轮数据量变化')
    return runs, chosen


def make_cache(out, factory, base):
    runs, chosen = primary()
    out.mkdir(parents=True, exist_ok=False)
    samples = []
    for seed, init in dict.fromkeys((w['种子'], w['初态']) for w in chosen):
        samples.extend(replay_one(runs[seed, init, 'A'], factory, base))
    require(len(samples) == len(chosen), '复演不完整')
    path = out / 'data.npz'
    np.savez(path, **{k: np.stack([v[k] for v in samples]) for k in samples[0]})
    write_json(out / 'verified.json', dict(sha256=digest(path), windows=chosen))


def read_cache(folder):
    _, chosen = primary()
    meta = json.loads((folder / 'verified.json').read_bytes())
    path = folder / 'data.npz'
    require(meta['windows'] == chosen and digest(path) == meta['sha256'], '复演缓存不一致')
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in ('image', 'wrist_image', 'state', 'actions')}
    require(all(len(x) == 65 for x in data.values()), '缺少复演样本')
    return data, meta['sha256']


def schedule(seed):
    """每个窗口恰好抽两次。同一训练种子下，三臂共享全部索引。"""
    rng = np.random.default_rng(seed)
    pairs = np.concatenate([rng.permutation(STEPS), rng.permutation(STEPS)]).reshape(STEPS, 2)
    demo_ids = np.stack([rng.choice(30, 6, replace=False) for _ in range(STEPS)])
    return pairs, demo_ids


def aux_batch(data, ids, arm):
    prompt, weight = ARMS[arm]
    rows = [{**{k: v[i].copy() for k, v in data.items()}, 'prompt': prompt} for i in ids]
    return rows, weight


def demos(task, ids, seed):
    from expo_ft.env.libero_pro_adapter import iter_demo_episodes
    require(task.demo_ids == list(range(30)) and digest(Path(task.demo_path)) == task.demo_sha256,
            '主示范源或编号不符')
    rng = np.random.default_rng(seed + 10000)
    result, log = {}, {}
    it = iter_demo_episodes(task.demo_path, MAIN, demo_ids=task.demo_ids)
    for j, rows in enumerate(it):
        for step, slot in np.argwhere(ids == j):
            t = int(rng.integers(len(rows)-9))
            obs = rows[t]['observations']
            require(obs['prompt'] == MAIN, '主示范指令变化')
            key = int(step), int(slot)
            result[key] = {**obs, 'actions': np.stack([x['actions'] for x in rows[t:t+10]])}
            log[key] = [j, t]
    require(len(result) == ids.size, '主示范缺失')
    return result, [log[k] for k in sorted(log)]


def init_model(u, task):
    import jax
    import openpi.training.sharding as sh
    from configs.model.expo_ft_libero_v4_config import get_config
    from expo_ft.agents.vla.pi05 import Pi05Agent
    from expo_ft.utils.train_utils import build_pi05_config
    from scripts.libero_v4.run import checkpoint_sha256

    require(checkpoint_sha256(u.PARAMS) == u.WEIGHTS, '混合 SFT 检查点摘要变化')
    cfg = get_config()
    require(cfg.pi05_lora and cfg.freeze_pi05_encoder and cfg.N == 8
            and cfg.pi05_config_name == 'pi05_libero', '底座不符')
    cfg.pi05_weight_loader_path = str(u.PARAMS)
    cfg.pi05_assets_dir = str(u.ASSETS)
    cfg.pi05_asset_id = u.ASSET_ID
    cfg.pi05_actor_warmup_steps = 0
    _, tc, size, _ = build_pi05_config(cfg)
    tc = replace(tc, lr_schedule=replace(tc.lr_schedule, peak_lr=LR, decay_lr=LR))
    require(size == 224 and tc.model.action_horizon == 10 and tc.weight_loader.require_complete
            and tc.ema_decay is None, '训练配置不符')
    mesh = sh.make_mesh(1)

    def shard(*axes):
        return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*axes))

    key, _ = jax.random.split(jax.random.PRNGKey(42))
    actor, state, _ = Pi05Agent.initialize(
        tc, mesh, key, resume=False, data_sharding=shard(sh.DATA_AXIS),
        replicated_sharding=shard(), default_prompt=task.main_command,
        freeze_pi05_encoder=True, infer_device=jax.devices()[0])
    actor.action_dim, actor.state_dim = 7, 8
    require(actor.data_config.norm_stats is not None and int(state.step) == 0, '初始状态不符')
    u.check_lora(state.params)
    trainable(state, actor)
    return actor, state


def trainable(state, actor):
    from flax.traverse_util import flatten_dict
    tree = state.params.filter(actor.train_config.trainable_filter).to_pure_dict()
    leaves = flatten_dict(tree, sep='/')
    require(len(leaves) == 20 and all('lora' in k for k in leaves)
            and sum(x.size for x in leaves.values()) == 49987584, '可训练范围超出 LoRA')
    return leaves


def fit(actor, state, main, data, ids, arm, seed, out):
    import jax
    import openpi.training.sharding as sh
    from expo_ft.libero_driver import encode_aux_batch

    def encode(rows):
        return encode_aux_batch(rows, actor.input_transforms, actor.input_model_transforms, 7)

    def prepare(batch):
        inputs = actor.prepare_batch_for_actor(batch)
        return jax.tree.map(lambda x: jax.device_put(x, actor.data_sharding), inputs)

    # 实际编码后核对标签不同、图像和回归目标相同。
    x, y = (encode(aux_batch(data, ids[0], a)[0]) for a in ('replay', 'relabel'))
    require(not np.array_equal(x['tokenized_prompt'], y['tokenized_prompt']), '子命令未生效')
    for k in ('image', 'state', 'full_actions'):
        require(all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(x[k]),
                                                         jax.tree.leaves(y[k]))), '辅助目标不配对')
    key = jax.random.PRNGKey(seed)
    with sh.set_mesh(actor.mesh), (out / 'loss.jsonl').open('x') as log:
        for i, selected in enumerate(ids):
            main_batch = prepare(encode([main[i, j] for j in range(6)]))
            aux, weight = aux_batch(data, selected, arm)
            state, info = actor.train_step_with_subtasks(
                key, state, main_batch, prepare(encode(aux)), np.float32(weight))
            stats = {k: float(v) for k, v in jax.device_get(info).items()}
            require(np.isfinite(list(stats.values())).all() and int(state.step) == i+1
                    and np.isclose(stats['actor_loss'], stats['actor_main_loss'] +
                                   weight * stats['actor_sub_loss'], rtol=1e-4, atol=1e-6),
                    '训练数值或目标不符')
            print(json.dumps(stats, allow_nan=False), file=log, flush=True)
    np.savez(out / 'lora.npz', **jax.device_get(trainable(state, actor)))
    return state


def evaluate(u, base, actor, state, task, out):
    import jax
    from sparse import rollout
    policy = u.FrozenAgent(actor, actor.inference_state(state), jax.random.PRNGKey(42))
    factory = u.Factory(task, split='test')
    for seed in EVAL:
        for init in task.test_init_ids:
            d = rollout(base, policy, factory, init, seed, 'A')
            require(not d['put_steps'] and all(v['prompt'] == MAIN for v in d['rows']), '评测泄露子令')
            t = stable(d['rows'])
            contact = next((v['step'] for v in d['rows'] if t is not None
                            and v['step'] > t and v['contact']), None)
            write_json(out / f'{seed}-{init}.json', dict(
                init=init, seed=seed, success=d['success'], step=d['step'], start=d['start'],
                stable=t, contact=contact, placed_open=any(v['placed'] and not v['closed']
                                                            for v in d['rows']),
                first_keys=[b['key'] for b in d['blocks']], rows=d['rows']))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['cache', 'base', *ARMS])
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--seed', type=int, choices=TRAIN)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if args.mode != 'cache' and (not args.out or (args.mode in ARMS and args.seed is None)):
        p.error('评测需指定全新 --out 目录，训练还需指定 --seed')
    require(os.environ.get('CUDA_VISIBLE_DEVICES', '').isdecimal(), '须由单卡作业指定设备')
    for name, h in [('rsi_single.py', '1d61d6830f3f808b7ac4fd8d842a34d5428aef07223762a1df98725df135f096'),
                    ('sparse.py', 'c723982113e316279e4494c745137ba94e19766a1b2dd6621236e55b189b037d')]:
        require(digest(V1 / name) == h, '原实验依赖变化')
    sys.path.insert(0, str(V1))
    import rsi_single as u
    task = u.task_config(u.HOLDOUT / 'task1.json')
    for folder, hashes in ((u.CODE, u.SOURCES), (u.ENGINE, u.MODULES)):
        for name, h in hashes.items():
            u.checked(folder / name, h)
    u.checked(u.CODE / 'expo_ft/libero_driver.py',
              'aaa87a8f3a45a8ce1a8247fc569f47bccbce37426f4397502f4a07a43334a904')
    u.checked(u.ASSETS / u.ASSET_ID / 'norm_stats.json', u.NORM)
    u.configure()
    import jax
    import task1_zero_api as base
    require(len(jax.devices()) == 1 and jax.devices()[0].platform == 'gpu', '需要单卡环境')
    require(task.main_command == base.MAIN == MAIN and base.PUT == PUT, '任务文本不符')
    if args.mode == 'cache':
        make_cache(args.cache, u.Factory(task, split='train'), base)
        return
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    config = dict(arm=args.mode, train_seed=args.seed, eval_seeds=EVAL, checkpoint=u.WEIGHTS,
                  pilot=digest(Path(__file__)), sources=DIGEST)
    if args.mode in ARMS:
        data, cache_id = read_cache(args.cache)
        ids, main_ids = schedule(args.seed)
        demo, indices = demos(task, main_ids, args.seed)
        config.update(cache=cache_id, aux=ids.tolist(), demos=indices, demo_sha=task.demo_sha256,
                      lr=LR, steps=STEPS, weight=ARMS[args.mode][1], label=ARMS[args.mode][0])
    write_json(out / 'config.json', config)
    actor, state = init_model(u, task)
    if args.mode in ARMS:
        state = fit(actor, state, demo, data, ids, args.mode, args.seed, out)
    evaluate(u, base, actor, state, task, out)
    write_json(out / 'complete.json', {'episodes': len(EVAL) * 30, 'updates': int(state.step)})


if __name__ == '__main__':
    main()
