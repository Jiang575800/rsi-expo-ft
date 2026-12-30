"""汇总任务 1 的逐步读数、整局成败和按初态配对的区间。"""

import math
from random import Random
from statistics import quantiles


SHORT_WINDOW = 50
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPS = 10_000
OUTCOME_DIFF = {'双成': 0, '双败': 0, '仅A成功': -1, '仅B成功': 1}
PROGRESS_EVENTS = (
    '水平距离缩短至少2厘米',
    '首次接触目标碗',
    '双指接触持续3步',
    '抬升至少2厘米且持续3步',
    '目标碗满足On',
)


def _at_least_two_cm(change):
    return change >= 0.02 or math.isclose(change, 0.02, rel_tol=0.0, abs_tol=1e-12)


def _first_streak(rows, condition, controls=1):
    run = 0
    for row in rows:
        run = run + 1 if condition(row) else 0
        if run == controls:
            return row['step'] - controls + 1, row['step']
    return None


def _event(streak, complete_window):
    if streak is not None:
        first, confirmed = streak
        return {'状态': '已观察', '首次步': first, '确认步': confirmed}
    return {'状态': '未发生' if complete_window else '未观察', '首次步': None, '确认步': None}


def _contact(row):
    return row['contact'] or row['double_contact']


def _closure_losses(initially_closed, trajectory):
    events = []
    closed = initially_closed
    start = None
    for row in trajectory:
        if closed and not row['closed']:
            start = row['step']
        if row['closed'] and start is not None:
            events.append({'失效步': start, '恢复步': row['step'], '连续失效步数': row['step'] - start})
            start = None
        closed = row['closed']
    if start is not None:
        events.append({'失效步': start, '恢复步': None, '连续失效步数': trajectory[-1]['step'] - start + 1})
    return {'事件': events, '持续至少3步的次数': sum(row['连续失效步数'] >= 3 for row in events)}


def summarize_trajectory(branch, cut):
    """短窗事件均使用绝对控制步，关屉失效追踪至分支实际末步。"""
    trajectory = branch['trajectory']
    if len(trajectory) != branch['step'] - cut or any(
        row['step'] != step for step, row in enumerate(trajectory, cut + 1)
    ):
        raise ValueError('逐步读数与切点或分支末步不连续')

    initial = branch['initial_physics']
    short = trajectory[:SHORT_WINDOW]
    complete = len(short) == SHORT_WINDOW
    approach = _first_streak(short, lambda row: _at_least_two_cm(initial['distance'] - row['distance']))
    contact = _first_streak(short, _contact)
    grip = _first_streak(short, lambda row: row['double_contact'], controls=3)
    lift = _first_streak(short, lambda row: _at_least_two_cm(row['bowl_height'] - initial['bowl_height']), controls=3)
    placed = _first_streak(short, lambda row: row['placed'])
    native_success = None
    if branch['success'] and cut < branch['step'] <= cut + SHORT_WINDOW:
        native_success = (branch['step'], branch['step'])

    support_data = all('bowl_cabinet_contact' in row for row in short)
    support = _first_streak(short, lambda row: row['placed'] and row.get('bowl_cabinet_contact'), controls=3)
    after_grip = (row for row in short if grip is not None and row['step'] > grip[1])
    disengaged = _first_streak(after_grip, lambda row: not _contact(row), controls=3)

    return {
        '切点': cut,
        '末步': branch['step'],
        '整局原生成功': branch['success'],
        '短窗': {
            '计划观察步数': SHORT_WINDOW,
            '实际观察步数': len(short),
            '水平距离缩短至少2厘米': _event(approach, complete),
            '首次接触目标碗': _event(contact, complete),
            '双指接触持续3步': _event(grip, complete),
            '抬升至少2厘米且持续3步': _event(lift, complete),
            '目标碗满足On': _event(placed, complete),
            '原生成功': _event(native_success, complete),
            '柜顶支撑': {
                '状态': '未判定',
                '依据': '可记录碗满足 On 且连续接触柜体，缺少承托力和精确接触面读数。',
                '持续接触柜体证据': _event(support, complete and support_data),
            },
            '夹爪释放': {
                '状态': '未判定',
                '依据': '可记录三步双指接触后连续三步脱离目标碗，缺少对持物或松爪动作的直接确认。',
                '持续脱离目标碗证据': _event(disengaged, complete),
            },
        },
        '关屉失效': _closure_losses(initial['closed'], trajectory),
    }


def _paired_interval(deltas):
    interval = None
    if deltas:
        rng = Random(BOOTSTRAP_SEED)
        n = len(deltas)
        resampled_sums = [sum(rng.choices(deltas, k=n)) for _ in range(BOOTSTRAP_REPS)]
        # 40 等分的首末切点分别对应第 2.5 和 97.5 百分位。
        cutpoints = quantiles(resampled_sums, n=40, method='inclusive')
        interval = [cutpoints[0] / n, cutpoints[-1] / n]
    return {'区间': interval, '方法': '按初态配对重采样的百分位法',
            '随机种子': BOOTSTRAP_SEED, '重采样次数': BOOTSTRAP_REPS if deltas else 0}


def _initial_condition(pair):
    if 'init_id' in pair:
        return pair['init_id']
    first = (pair.get('candidate') or '').partition('-')[0]
    return int(first) if first.isdecimal() else None


def _progress_steps(metrics):
    if metrics is None:
        return None
    return {name: metrics['短窗'][name]['首次步'] for name in PROGRESS_EVENTS}


def summarize_pairs(pairs):
    """每行提供一个有效初态的整局结局，可附候选、终止步与两臂短窗汇总。"""
    counts = dict.fromkeys(OUTCOME_DIFF, 0)
    initial_conditions = set()
    rescued, faster, deltas = [], [], []
    for pair in pairs:
        initial = _initial_condition(pair)
        if initial is not None:
            if initial in initial_conditions:
                raise ValueError(f'重复初态 {initial}')
            initial_conditions.add(initial)

        label = pair['result']
        if label not in OUTCOME_DIFF:
            raise ValueError(f'未知配对结果 {label}')
        counts[label] += 1
        deltas.append(OUTCOME_DIFF[label])
        if label == '仅B成功':
            b_steps = _progress_steps(pair.get('b_metrics'))
            rescued.append({
                '初态': initial,
                '候选': pair.get('candidate'),
                'A臂进展事件': _progress_steps(pair.get('a_metrics')),
                'B臂进展事件': b_steps,
                'B臂观察到向碗行动或放置': None if b_steps is None else any(
                    step is not None for step in b_steps.values()
                ),
            })
        if label == '双成' and pair.get('a') is not None and pair.get('b') is not None and pair['b'] < pair['a']:
            faster.append({'初态': initial, '候选': pair.get('candidate'), 'A成功步': pair['a'],
                           'B成功步': pair['b'], '提速步数': pair['a'] - pair['b']})

    n = len(deltas)
    net = sum(deltas)
    thresholds = {
        '有效初态至少12个': n >= 12,
        '仅B成功至少3个': counts['仅B成功'] >= 3,
        '净增至少15个百分点': n > 0 and net * 20 >= n * 3,
    }
    return {
        '四格计数': counts,
        '有效初态数': n,
        '净成功率差': net / n if n else None,
        '配对95%区间': _paired_interval(sorted(deltas)),
        '仅B成功的短窗证据': rescued,
        '双成中的B提速': faster,
        '推进数值门槛': {**thresholds, '全部达到': all(thresholds.values())},
    }
