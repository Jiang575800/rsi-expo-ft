"""冻结混合 SFT 的任务 1 零 API 同状态配对。"""

from collections import deque
from contextlib import closing
from copy import copy
import hashlib
import json
import os
from pathlib import Path

if __package__:
    from .task1_zero_api_core import StallGate
    from .task1_zero_api_metrics import summarize_pairs, summarize_trajectory
else:
    from task1_zero_api_core import StallGate
    from task1_zero_api_metrics import summarize_pairs, summarize_trajectory

MAIN = 'close the top drawer of the cabinet and put the black bowl on top of it'
PUT = 'put the black bowl on top of the cabinet'
WEIGHTS = '654daa75ecf87cefef88bac3cc14864d66e8771a9357c8dc736cd5cbdfef8775'
CLOSE = ('close', 'wooden_cabinet_1_top_region')
ON = ('on', 'akita_black_bowl_1', 'wooden_cabinet_1_top_side')
WINDOW = 50
LIMIT = 250


def block_prompt(arm, cut, step):
    return PUT if arm == 'B' and step < cut + WINDOW else MAIN


def outcome(a, b):
    return {(True, True): '双成', (False, False): '双败',
            (False, True): '仅B成功', (True, False): '仅A成功'}[a, b]


def review_selection(candidates, judgments):
    selected = {}
    for candidate in candidates:
        init = int(candidate.partition('-')[0])
        if init in selected:
            continue
        verdict = judgments.get(candidate)
        if type(verdict) is not bool:
            raise ValueError(f'缺少候选 {candidate} 的人工核验')
        if verdict:
            selected[init] = candidate
    return list(selected.values())


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def fingerprint(env, obs):
    import numpy as np

    sim = env._sim.sim
    raw = sim.data._data
    digest = hashlib.sha256()
    for part in (sim.get_state().flatten(), raw.ctrl, raw.qacc_warmstart,
                 raw.mocap_pos, raw.mocap_quat, obs['image'], obs['wrist_image'], obs['state']):
        digest.update(np.ascontiguousarray(part).tobytes())
    return digest.hexdigest()


class Sensors:
    def __init__(self, env):
        self.domain = env._sim.env
        self.close, self.on = self.domain.parsed_problem['goal_state']
        if tuple(self.close) != CLOSE or tuple(self.on) != ON:
            raise ValueError(f'任务谓词不符 {self.close!r} {self.on!r}')
        self.robot = self.domain.robots[0]
        self.bowl = self.domain.objects_dict[ON[1]]
        self.cabinet = self.domain.fixtures_dict['wooden_cabinet_1']

    def read(self, obs):
        from math import hypot

        domain = self.domain
        gripper = self.robot.gripper
        bowl_xyz = domain.object_states_dict[ON[1]].get_geom_state()['pos']
        hand = obs['state'][:3]
        left = domain.check_contact(gripper.important_geoms['left_finger'], self.bowl)
        right = domain.check_contact(gripper.important_geoms['right_finger'], self.bowl)
        holding = any(domain.check_contact(gripper, obj) for obj in domain.objects_dict.values())
        return dict(closed=bool(domain._eval_predicate(self.close)), placed=bool(domain._eval_predicate(self.on)),
                    distance=hypot(float(hand[0] - bowl_xyz[0]), float(hand[1] - bowl_xyz[1])),
                    contact=bool(left or right), double_contact=bool(left and right),
                    bowl_height=float(bowl_xyz[2]), bowl_position=list(map(float, bowl_xyz)),
                    cabinet_contact=bool(domain.check_contact(gripper, self.cabinet)),
                    bowl_cabinet_contact=bool(domain.check_contact(self.bowl, self.cabinet)), hand_has_contact=bool(holding))


def initial_key(seed, init_id):
    import jax

    return jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), 0), init_id)


def sample(agent, key, obs, command):
    import numpy as np

    actions, sampled, _ = agent.replace(rng=key).sample_actions(
        {**obs, 'rsi_task_id': 0, 'prompt': command}, only_base_actions=True,
    )
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape != (10, 7) or not np.isfinite(actions).all():
        raise ValueError(f'策略输出形状或数值异常 {actions.shape}')
    return np.clip(actions[:5], -1.0, 1.0), sampled.rng


def candidate_record(env, obs, key, actions, states, init_id, seed):
    step = len(actions)
    return dict(candidate=f'{init_id:02d}-{seed}-{step:03d}', init_id=init_id, policy_seed=seed,
                env_seed=42, step=step, fingerprint=fingerprint(env, obs), key=key.tolist(),
                actions=actions.copy(), observations=states[-21:])


def save_candidate(folder, env, obs, key, actions, states, init_id, seed, frames, closed_since):
    import numpy as np
    from PIL import Image

    row = candidate_record(env, obs, key, actions, states, init_id, seed)
    row['closed_since'] = closed_since
    row['prefix_sha256'] = hashlib.sha256(np.asarray(actions, dtype='<f4').tobytes()).hexdigest()
    path = folder / row['candidate']
    write(path.with_suffix('.json'), row)
    Image.fromarray(np.concatenate(tuple(frames), axis=0)).save(path.with_suffix('.png'))
    return row['candidate']


def scan_one(agent, make_env, init_id, seed, folder, development=False):
    import numpy as np

    key = initial_key(seed, init_id)
    gate = StallGate()
    frames = deque(maxlen=5)
    closed_since = None
    actions, states, candidates = [], [], []
    with closing(make_env()) as env:
        obs = env.reset(init_id=init_id)
        sensors = Sensors(env)
        initial_height = sensors.read(obs)['bowl_height']
        while len(actions) < 190:
            block, key = sample(agent, key, obs, MAIN)
            for action in block:
                obs, _, terminated, truncated = env.step(action)
                actions.append(action.tolist())
                if terminated or truncated:
                    return candidates, '原生成功' if terminated else '时限', len(actions)
                step = len(actions)
                if step < 50:
                    continue
                state = sensors.read(obs)
                states.append(dict(step=step, **state))
                if not state['closed']:
                    closed_since = None
                elif closed_since is None:
                    closed_since = step
                if step % 5 == 0:
                    frames.append(np.concatenate((obs['image'], obs['wrist_image']), axis=1))
                eligible = gate.observe(step, **{field: state[field] for field in
                                        ('closed', 'placed', 'distance', 'double_contact', 'bowl_height')})
                if development and step == 90:
                    candidate = save_candidate(folder, env, obs, key, actions, states, init_id, seed, frames, closed_since)
                    return [candidate], '开发重放样本', step
                if eligible and not (state['hand_has_contact'] or state['cabinet_contact']):
                    if abs(state['bowl_height'] - initial_height) <= 0.02:
                        candidates.append(save_candidate(folder, env, obs, key, actions, states, init_id, seed, frames, closed_since))
                if step >= 170 and not state['closed']:
                    return candidates, '已无连续20步关屉窗口', step
            if len(actions) % 50 == 0:
                print(f'前缀初态={init_id} 策略种子={seed} 控制步={len(actions)} 候选={len(candidates)}', flush=True)
    return candidates, '筛查到190步', len(actions)


def token_digest(agent, obs, command):
    import numpy as np

    actual = agent.actor.process_raw_inputs({**obs, 'prompt': command, 'rsi_task_id': 0},
                                            agent.action_dim, agent.resize_size)
    digest = hashlib.sha256()
    for field in ('tokenized_prompt', 'tokenized_prompt_mask'):
        digest.update(np.ascontiguousarray(actual[field]).tobytes())
    return digest.hexdigest()


def continuation(agent, make_env, row, arm):
    import jax
    import numpy as np

    with closing(make_env()) as env:
        obs = env.reset(init_id=row['init_id'])
        for recorded in row['actions']:
            obs, _, terminal, truncated = env.step(np.asarray(recorded, dtype=np.float32))
            if terminal or truncated:
                raise ValueError('动作前缀重演提前终止')
        if fingerprint(env, obs) != row['fingerprint']:
            raise ValueError('动作前缀重演未到达同一仿真与观测状态')
        sensors = Sensors(env)
        key = jax.numpy.asarray(row['key'], dtype=jax.numpy.uint32)
        step = cut = row['step']
        rows, keys = [], []
        initial_physics = sensors.read(obs)
        tokens = token_digest(agent, obs, block_prompt(arm, cut, cut))
        while step < LIMIT:
            keys.append(key.tolist())
            prompt = block_prompt(arm, cut, step)
            block, key = sample(agent, key, obs, prompt)
            for action in block:
                obs, _, terminal, truncated = env.step(action)
                step += 1
                rows.append(dict(step=step, prompt=prompt, action=action.tolist(),
                                 state=fingerprint(env, obs), **sensors.read(obs)))
                if terminal or truncated:
                    return dict(success=bool(terminal), step=step, keys=keys, tokens=tokens,
                                initial_physics=initial_physics, trajectory=rows)
    raise ValueError('仿真达到预期上限时未产生终止或超时')


def run_scan(agent, make_env, make_dev, output):
    dev_folder = output / '开发候选'
    pilots = []
    for init in range(14, 20):
        candidates, reason, step = scan_one(agent, make_dev, init, 42, dev_folder, development=True)
        print(f'开发初态={init} step={step} {reason}', flush=True)
        if not candidates:
            continue
        row = json.loads((dev_folder / f'{candidates[0]}.json').read_text())
        first = continuation(agent, make_dev, row, 'A')
        second = continuation(agent, make_dev, row, 'A')
        if first != second:
            raise ValueError(f'开发初态 {init} 的两次主命令续跑不一致')
        pilots.append(dict(init_id=init, cut=row['step'], terminal_step=first['step'], success=first['success']))
        write(output / '开发验收.json', pilots)
        print(f'开发 A/A 通过 init={init} cut={row["step"]} terminal={first["step"]}', flush=True)
        if len(pilots) == 3:
            break
    if len(pilots) < 3:
        raise ValueError('开发验收不足 3 个独立快照')
    folder = output / '待核验候选'
    scans = []
    for init in range(20, 50):
        found, reason, step = scan_one(agent, make_env, init, 42, folder)
        scans.append(dict(init_id=init, policy_seed=42, candidates=found, step=step, reason=reason))
        write(output / '主令筛查.json', scans)
        print(f'正式前缀完成 init={init} step={step} {reason} candidates={len(found)}', flush=True)
    return publish_scan(output, scans)


def publish_scan(output, scans):
    all_candidates = [candidate for row in scans for candidate in row['candidates']]
    write(output / '待人工核验.json', {'candidates': all_candidates, 'teacher_calls': 0, 'updates': 0})
    return {'phase': '待人工核验', 'teacher_calls': 0, 'updates': 0, 'candidates': len(all_candidates)}


def read_review(output):
    source = json.loads((output / '待人工核验.json').read_text())['candidates']
    review = json.loads((output / '人工核验.json').read_text())
    reviewer = review.get('reviewer')
    judgments = review.get('judgments')
    if (not isinstance(reviewer, str) or not reviewer.strip() or not isinstance(judgments, dict)
            or set(judgments) - set(source)):
        raise ValueError('人工核验记录或候选标识不符')
    passed = {}
    for candidate, judgment in judgments.items():
        if (not isinstance(judgment, dict) or type(judgment.get('通过')) is not bool
                or not isinstance(judgment.get('原因'), str) or not judgment['原因'].strip()):
            raise ValueError(f'人工核验须提供 {candidate} 的通过或排除理由')
        passed[candidate] = judgment['通过']
    return review, review_selection(source, passed)


def run_supplement(agent, make_env, output):
    _, selected = read_review(output)
    scans = json.loads((output / '主令筛查.json').read_text())
    approved = {int(candidate.partition('-')[0]) for candidate in selected}
    already_scanned = {row['init_id'] for row in scans if row['policy_seed'] == 142}
    if len(approved) < 12:
        for init in sorted(set(range(20, 50)) - approved - already_scanned):
            folder = output / '待核验候选'
            found, reason, step = scan_one(agent, make_env, init, 142, folder)
            scans.append(dict(init_id=init, policy_seed=142, candidates=found, step=step, reason=reason))
            write(output / '主令筛查.json', scans)
            print(f'补扫前缀完成 init={init} step={step} candidates={len(found)}', flush=True)
    return publish_scan(output, scans)


def run_pair_with_retry(agent, make_env, row):
    for attempt in range(2):
        try:
            return tuple(continuation(agent, make_env, row, arm) for arm in ('A', 'B'))
        except ValueError as error:
            if '动作前缀重演' not in str(error) or attempt:
                raise


def run_pairs(agent, make_env, output):
    review, selected = read_review(output)
    scans = json.loads((output / '主令筛查.json').read_text())
    approved = {int(candidate.partition('-')[0]) for candidate in selected}
    supplemented = {row['init_id'] for row in scans if row['policy_seed'] == 142}
    if len(approved) < 12 and set(range(20, 50)) - approved - supplemented:
        raise ValueError('人工核验不足 12 对，须先完成预登记补扫')
    folder = output / '待核验候选'
    sealed = {'review': review, 'selected': selected, 'snapshot_sha256': {
        candidate: {suffix: hashlib.sha256((folder / f'{candidate}.{suffix}').read_bytes()).hexdigest()
                    for suffix in ('json', 'png')}
        for candidate in selected
    }}
    lock = output / '锁定快照.json'
    if lock.exists() and json.loads(lock.read_text()) != sealed:
        raise ValueError('候选已封存，复跑须沿用原名单')
    write(lock, sealed)
    receipt = json.loads((output / '运行核验.json').read_text())
    pairs, failures = [], []
    for candidate in selected:
        row = json.loads((output / '待核验候选' / f'{candidate}.json').read_text())
        try:
            a, b = run_pair_with_retry(agent, make_env, row)
        except ValueError as error:
            failures.append(dict(candidate=candidate, reason=str(error)))
            write(output / '配对复现异常.json', failures)
            print(f'配对复现异常 {candidate} {error}', flush=True)
            continue
        common = min(len(a['keys']), len(b['keys']))
        if a['keys'][:common] != b['keys'][:common] or a['tokens'] == b['tokens']:
            raise ValueError(f'{candidate} 的配对随机数或指令编码不符')
        a['运行核验'] = receipt
        b['运行核验'] = receipt
        a['指标'] = summarize_trajectory(a, row['step'])
        b['指标'] = summarize_trajectory(b, row['step'])
        kind = outcome(a['success'], b['success'])
        write(output / '分支结果' / f'{candidate}.json', {'snapshot': row, 'A': a, 'B': b, '结果': kind,
                                                         'teacher_calls': 0, 'updates': 0, 'weights': WEIGHTS})
        pairs.append(dict(candidate=candidate, init_id=row['init_id'], result=kind, a=a['step'], b=b['step'],
                          a_metrics=a['指标'], b_metrics=b['指标']))
        print(f'配对完成 {candidate} {kind}', flush=True)
    result = dict(summary=summarize_pairs(pairs), pairs=pairs, locked_count=len(selected), failures=failures,
                  teacher_calls=0, updates=0, weights=WEIGHTS)
    write(output / '配对汇总.json', result)
    return result


def evaluate(agent, tasks, episodes, seed, replan_steps, split, *, sft_only=False, env_factory=None, guide=None):
    from expo_ft.env.libero_pro_adapter import LiberoProEnv, episode_step_limit

    task, = tasks
    if (not sft_only or guide is not None or seed != 42 or replan_steps != 5 or task.id != 'libero90_task_1'
            or task.main_command != MAIN or agent.N != 8 or split != 'test'
            or episode_step_limit(task.config, split) != LIMIT or int(task.config.settle_steps) != 10):
        raise ValueError('任务、冻结评估或动作口径与实验计划不符')
    config = agent.actor.model_config
    if (config.paligemma_variant, config.action_expert_variant) != ('gemma_2b_lora', 'gemma_300m_lora'):
        raise ValueError('混合 SFT LoRA 未启用')
    dev = copy(task.config)
    dev.test_init_ids = tuple(range(14, 20))
    output = Path(os.environ['RSI_ZERO_API_OUTPUT'])
    loader = agent.actor.train_config.weight_loader
    if not loader.require_complete or agent.actor.data_config.norm_stats is None:
        raise ValueError('混合 SFT 权重或归一化资产未完整载入')
    receipt = {'weights': WEIGHTS, 'lora': True, 'teacher_calls': 0, 'updates': 0,
               'checkpoint_path': str(loader.params_path), 'loaded_normalization': True,
               'task': task.id, 'main': MAIN, 'subgoal': PUT}
    write(output / '运行核验.json', receipt)
    make_env = lambda: LiberoProEnv(task.config, split='test', seed=42)
    make_dev = lambda: LiberoProEnv(dev, split='test', seed=42)
    phase = os.environ.get('RSI_ZERO_API_PHASE', 'scan')
    print(f'冻结混合 SFT 已加载，开始任务 1 零 API 阶段 {phase}', flush=True)
    if phase == 'pairs':
        return run_pairs(agent, make_env, output)
    if phase == 'supplement':
        return run_supplement(agent, make_env, output)
    if phase == 'scan':
        return run_scan(agent, make_env, make_dev, output)
    raise ValueError(f'未知运行阶段 {phase!r}')


def main():
    from scripts.libero_v4.run import checkpoint_sha256
    import train_pi_robo as entry
    from expo_ft import libero_driver

    def start(argv):
        flags = entry.FLAGS
        if (flags.libero_sft_guided or flags.decision_enabled or flags.hindsight_enabled or flags.resume
                or not flags.libero_sft_only or flags.libero_eval_only):
            raise ValueError('只允许冻结混合 SFT 的零教师评估')
        checkpoint = Path(flags.config.pi05_weight_loader_path)
        print(f'开始校验冻结混合 SFT 权重 {checkpoint}', flush=True)
        if checkpoint_sha256(checkpoint) != WEIGHTS:
            raise ValueError('混合 SFT 检查点摘要不符')
        print('混合 SFT 检查点摘要匹配，初始化 VLA', flush=True)
        libero_driver.evaluate = evaluate
        entry.main(argv)

    entry.app.run(start)


if __name__ == '__main__':
    main()
