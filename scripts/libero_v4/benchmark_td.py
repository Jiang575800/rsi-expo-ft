"""第四版 TD 配对诊断。以只读权重和独立示范测量，所有临时梯度结果直接丢弃。

python -m scripts.libero_v4.benchmark_td --manifest /path/to/run-manifest.json \
    --stage initial --demo-id 30 --demo-id 31 --pairs 30 --output /path/to/initial-td.json
"""
import argparse
from functools import partial
import json
from pathlib import Path
import sys
import time


MODES = ('full', 'random_seed', 'filtered_seed')


def run_benchmark(agent, next_batch, *, seed, pairs, utd_ratio, scopes=('candidates', 'critic', 'outer')):
    """Compare immutable snapshots. next_batch returns an outer RL batch and its main BC batch."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from expo_ft.agents.alg.batch_utils import prepare_critic_batch

    if pairs < 1 or utd_ratio < 1 or not scopes or not set(scopes) <= {'candidates', 'critic', 'outer'}:
        raise ValueError('诊断配对数、UTD 或计时范围无效')
    if agent.filter_N != agent.N:
        raise ValueError('全候选和筛选须共享同一候选池')
    bank_size = agent.filter_N
    snapshots = {mode: agent.replace(_infer_cache=None, td_diagnostic_mode=mode) for mode in MODES}

    @jax.jit
    def candidates(state, batch):
        # Return all three paths' selected actions; unused diagnostic arrays stay outside the timed graph.
        action, info, _ = state.sample_batch_actions(batch)
        return action, info["td_denoised_trajectories"]

    @jax.jit
    def quality(state, batch):
        _, info, _ = state.sample_batch_actions(batch, return_base_scores=True)
        return info['base_scores'], info.get('seed_index')

    critic = jax.jit(type(agent).update_critic)
    cold = {}
    observations = []
    ranking = {mode: dict(rows=0, top1=0, regret_sum=0.) for mode in MODES[1:]}
    prepared = partial(prepare_critic_batch, padded_dim=agent.actor.model_config.action_dim,
                       action_dim=agent.action_dim, state_dim=agent.state_dim, action_horizon=agent.action_horizon,
                       replan_steps=agent.replan_steps, critic_camera_keys=agent.critic_camera_keys)
    for pair in range(-1, pairs):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), pair + 1)
        sample_key, bank_key = jax.random.split(key)
        raw, main = next_batch()
        size = raw['state'].shape[0]
        if size % utd_ratio:
            raise ValueError('诊断回放需提供完整 UTD 批量')
        b = size // utd_ratio
        bank = jax.random.normal(bank_key, (size, bank_size, agent.action_horizon, agent.actor.model_config.action_dim))
        raw = dict(raw, td_noise_pool=jax.device_put(bank, agent.data_sharding))
        batch = prepared(jax.tree.map(lambda x: x[:b], raw))
        jax.block_until_ready((raw, batch, main))
        order = np.roll(MODES, pair % len(MODES)).tolist()
        times = {scope: {} for scope in scopes}
        for mode in order:
            state = snapshots[mode].replace(rng=jax.device_put(sample_key, agent.actor.replicated_sharding))
            for scope in scopes:
                start = time.perf_counter()
                if scope == 'candidates':
                    result = candidates(state, batch)
                elif scope == 'critic':
                    result = critic(state, batch)
                else:
                    result = state.update(state, raw, utd_ratio, main, refresh_infer_cache=False)
                jax.block_until_ready(result)
                times[scope][mode] = time.perf_counter() - start
                count = result[1] if scope == 'candidates' else result[1]['td_denoised_trajectories']
                expected = (size if scope == 'outer' else b) * (bank_size if mode == 'full' else 1)
                if int(count) != expected:
                    raise RuntimeError(f'{scope}/{mode} 去噪样本数为 {int(count)}，预期 {expected}')
                del result
        if pair < 0:
            cold = times
            del raw, main, batch, bank
            continue
        observations.append(times)
        # Oracle ranking is computed separately, after the clocks have stopped.
        valid = np.asarray((batch['valids'] > 0) & (batch['masks'] > 0)).reshape(-1)
        scores = {}
        for mode in MODES:
            state = snapshots[mode].replace(rng=jax.device_put(sample_key, agent.actor.replicated_sharding))
            scores[mode] = jax.device_get(quality(state, batch))
        oracle = scores['full'][0][valid]
        if not np.isfinite(oracle).all():
            raise FloatingPointError('有效诊断样本上存在非有限目标 Q')
        for mode in MODES[1:]:
            single, index = scores[mode]
            chosen = np.take_along_axis(oracle, index[valid, None], axis=1)[:, 0]
            # With the same noise and REDQ heads the single denoise must recover this oracle column.
            # Report numerical drift, which can vary with the GPU kernel's batch dimension.
            delta = np.abs(chosen - single[valid, 0])
            stat = ranking[mode]
            if not np.isfinite(delta).all():
                raise FloatingPointError('有效诊断样本的单种子目标 Q 非有限')
            stat['max_single_vs_oracle_abs'] = max(stat.get('max_single_vs_oracle_abs', 0.), float(delta.max(initial=0)))
            gap = oracle.max(axis=1) - chosen
            stat['rows'] += len(gap)
            stat['top1'] += int((gap == 0).sum())
            stat['regret_sum'] += float(gap.sum())
        del raw, main, batch, bank
    timing = {}
    for scope in scopes:
        timing[scope] = {}
        full = np.array([record[scope]['full'] for record in observations])
        for mode in MODES:
            seconds = np.array([record[scope][mode] for record in observations])
            timing[scope][mode] = dict(p50_s=float(np.median(seconds)), p90_s=float(np.percentile(seconds, 90)),
                                       paired_savings_p50_s=float(np.median(full - seconds)))
    for stat in ranking.values():
        n = stat['rows']
        stat['top1_rate'] = stat['top1'] / n if n else None
        stat['mean_regret'] = stat['regret_sum'] / n if n else None
    peak_bytes = {str(device): (device.memory_stats() or {}).get('peak_bytes_in_use') for device in jax.local_devices()}
    return dict(seed=seed, pairs=pairs, utd_ratio=utd_ratio, batch_size=b, pool_size=bank_size,
                device_kinds=[d.device_kind for d in jax.devices()], cold_seconds=cold, timing=timing,
                allocator_peak_bytes_since_process_start=peak_bytes,
                samples_seconds=observations, base_action_ranking=ranking, auxiliary_bc=False)


def benchmark_manifest(path, stage, demo_ids, pairs, seed, scopes):
    """Use the normal model and replay constructors, without a teacher, simulator or writable checkpoint manager."""
    manifest = json.loads(path.read_text())
    openpi = Path(manifest['openpi_root'])
    sys.path[:0] = [str(openpi / 'src'), str(openpi / 'packages/openpi-client/src')]
    import jax
    import numpy as np
    import orbax.checkpoint as ocp
    from openpi.training import sharding
    from expo_ft.env.libero_gpu import require_gpus
    from configs.model.expo_ft_libero_v4_config import get_config
    from configs.task.libero_pro import get_config as get_task_config
    from expo_ft.agents.alg.expo_ft import load_agent, restore_checkpoint
    from expo_ft.agents.vla.pi05 import build_pi05
    from expo_ft.data.replay_buffer import _critic_key_to_storage, create_replay_buffer
    from expo_ft.env.libero_pro_adapter import load_demo_transitions
    from expo_ft.libero_driver import read_tasks
    from scripts.libero_v3.run import checkpoint_sha256, sha256

    spec = manifest['experiment']
    if spec['fsdp_devices'] != 5:
        raise ValueError("第四版 TD 诊断使用五卡运行清单")
    require_gpus(spec['fsdp_devices'])
    online = spec['online']
    cfg = get_config()
    cfg.update(spec['td'])
    args = dict(arg[2:].split('=', 1) for arg in manifest['commands']['baseline'] if arg.startswith('--') and '=' in arg)
    cfg.pi05_assets_dir = args['config.pi05_assets_dir']
    cfg.pi05_asset_id = spec['sft']['asset_id']
    cfg.pi05_weight_loader_path = manifest['sft_final_params']
    cfg.pi05_actor_warmup_steps = online['actor_warmup_steps']
    if cfg.td_candidate_mode != 'filtered_seed':
        raise ValueError('诊断需要包含 filter 权重的第四版配置')
    tasks = read_tasks(path.parent / 'task.json', get_task_config().to_dict())
    if len(tasks) != 1 or len(set(demo_ids)) != len(demo_ids) or set(spec['task']['demo_ids']) & set(demo_ids):
        raise ValueError('诊断使用同任务另留的互异示范编号，与训练示范互斥')
    task = tasks[0]
    if sha256(Path(task.demo_path)) != spec['task']['demo_sha256']:
        raise ValueError('诊断示范文件与运行清单摘要不符')
    rows = load_demo_transitions(task.demo_path, task.main_command, demo_ids=demo_ids)
    mesh = sharding.make_mesh(spec['fsdp_devices'])
    data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    restore = stage != 'initial'
    if not restore:
        # 最初的第四版在配置内锁定摘要，按任务微调后由运行清单记录实际产物。
        expected = manifest.get('sft_params_sha256', spec['sft'].get('params_sha256'))
        if checkpoint_sha256(Path(cfg.pi05_weight_loader_path)) != expected:
            raise ValueError('SFT 权重目录与正式运行回执不符')
    actor, state, target, kwargs, meta = build_pi05(cfg, spec['seed'], mesh, data, replicated, restore, task.main_command)
    cameras = tuple(task.config.critic_camera_keys)
    action = np.asarray(rows[0]['actions'])[None]
    replay = create_replay_buffer(cfg, action, len(rows) + 1, task.main_command,
                                  online['replan_steps'], seed, critic_camera_keys=cameras)
    replay.insert_dataset(rows)
    del rows
    b = online['batch_size']
    utd = online['utd_ratio'] if 'outer' in scopes else 1
    def draws(count, success=False):
        iterator = replay.get_iterator(queue_size=1, sample_args=dict(batch_size=count, success_only=success),
                                       data_sharding=data)
        for batch in iterator:
            yield replay.apply_data_sharding(batch, data)

    batches, main_batches = draws(b * utd), draws(b, True)
    H = meta['action_horizon']
    actor.action_dim = action.shape[-1]
    actor.state_dim = replay.dataset_dict['state'].shape[-1]
    camera_arrays = [replay.dataset_dict[_critic_key_to_storage(cam)] for cam in cameras]
    obs_example = np.zeros((*camera_arrays[0].shape[1:-1], sum(x.shape[-1] for x in camera_arrays)), np.float32)
    kwargs['defer_initial_infer_cache'] = True
    kwargs['critic_camera_keys'] = cameras
    agent = load_agent(spec['seed'], obs_example, np.zeros((H, actor.action_dim), np.float32),
                       np.zeros(actor.state_dim, np.float32), actor, state, target, kwargs, meta, mesh, data, replicated,
                       restore, online['replan_steps'], task.main_command, task.config.edit_action_xyzg)
    step = 0
    if restore:
        location = path.parent / 'runs' / stage / 'checkpoints'
        handlers = {k: ocp.PyTreeCheckpointHandler() for k in ('agent', 'params')}
        with ocp.CheckpointManager(location, item_handlers=handlers,
                                   options=ocp.CheckpointManagerOptions(read_only=True, create=False)) as manager:
            step = manager.latest_step()
            if step is None:
                raise ValueError(f'找不到已完成的第四版检查点：{location}')
            agent = restore_checkpoint(manager, agent, step)
    del state, target
    report = run_benchmark(agent, lambda: (next(batches), next(main_batches)), seed=seed, pairs=pairs,
                           utd_ratio=utd, scopes=scopes)
    return dict(report, stage=stage, checkpoint_step=step, demonstration_ids=demo_ids,
                task=spec['task']['id'], checkout=manifest['code_revision'], sft_params=manifest['sft_final_params'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--stage', choices=('initial', 'baseline', 'both'), default='initial')
    parser.add_argument('--demo-id', type=int, action='append', required=True, dest='ids', help='训练集外同任务示范，可重复传入')
    parser.add_argument('--pairs', type=int, default=30)
    parser.add_argument('--seed', type=int, default=4201)
    parser.add_argument('--scope', choices=('candidates', 'critic', 'outer'), action='append', dest='scopes')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.pairs < 1:
        parser.error('输出须为新文件且配对数大于零')
    result = benchmark_manifest(args.manifest.resolve(), args.stage, args.ids, args.pairs, args.seed,
                                args.scopes or ('candidates', 'critic', 'outer'))
    with args.output.open('x') as out:
        json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
