"""读取完整成组试验，按同训练种子、布局和动作种子配对。"""
import argparse
import json
from pathlib import Path
import numpy as np
from audit import MAIN, require
from pilot import ARMS, EVAL, STEPS, TRAIN


def read(path):
    return json.loads(path.read_bytes())


def collect(folder, arm, seed):
    cfg = read(folder / 'config.json')
    require(cfg['arm'] == arm and tuple(cfg['eval_seeds']) == EVAL, '臂或种子不符')
    require(read(folder / 'complete.json') == dict(episodes=len(EVAL)*30, updates=0 if arm == 'base' else STEPS),
            '试验未完成')
    if arm != 'base':
        require(cfg['train_seed'] == seed and (cfg['label'], cfg['weight']) == ARMS[arm],
                '训练种子或标签不符')
    trials = {}
    for i in range(20, 50):
        for s in EVAL:
            d = read(folder / f'{s}-{i}.json')
            require((d['init'], d['seed']) == (i, s) and d['step'] == len(d['rows'])
                    and all(v['prompt'] == MAIN for v in d['rows']) and d['first_keys']
                    and d['success'] == (d['rows'][-1]['closed'] and d['rows'][-1]['placed']),
                    '主令评测条件变化')
            trials[i, s] = d
    return cfg, trials


def paired(x, y):
    require(x.keys() == y.keys(), '配对不全')
    effects = []
    for k in sorted(x):
        a, b = x[k], y[k]
        n = min(len(a['first_keys']), len(b['first_keys']))
        require(a['start'] == b['start'] and n and a['first_keys'][:n] == b['first_keys'][:n],
                '起点或动作随机键不符')
        effects.append(int(a['success'])-int(b['success']))
    return np.array(effects).reshape(30, len(EVAL))


def stats(effects):
    # 同一布局不同动作键和训练种子不当作独立布局。区间固定当前训练种子。
    rows = np.asarray(effects).reshape(-1, 30, len(EVAL))
    by_layout = rows.mean(axis=(0, 2))
    rng = np.random.default_rng(20261224)
    boot = by_layout[rng.integers(30, size=(10000, 30))].mean(axis=1)
    return dict(救回=int((rows == 1).sum()), 损失=int((rows == -1).sum()),
                净增百分点=round(float(by_layout.mean()*100), 2),
                分训练种子百分点=(rows.mean(axis=(1, 2))*100).round(2).tolist(),
                布局区间=(np.quantile(boot,[.025,.975])*100).round(2).tolist())


def compare(root, seeds):
    ref, baseline = collect(root / 'base', 'base', None)
    contrasts = [('relabel','replay'), ('relabel','main'), ('relabel','base'), ('replay','main')]
    effects = {f'{a} - {b}': [] for a, b in contrasts}
    results = {}
    for seed in seeds:
        groups = {'base': baseline}
        control = None
        for arm in ARMS:
            cfg, groups[arm] = collect(root / f'{arm}-{seed}', arm, seed)
            require(all(ref[k] == cfg[k] for k in ('checkpoint','pilot','sources')), '底座或代码不符')
            shared = {k:v for k,v in cfg.items() if k not in ('arm','label','weight')}
            if control is None:
                control = shared
            require(control == shared, '三臂主示范或辅助采样不匹配')
        results[seed] = {}
        for arm, data in groups.items():
            results[seed][arm] = dict(成功=sum(d['success'] for d in data.values()), 总数=len(data),
                曾关稳=sum(d['stable'] is not None for d in data.values()),
                关稳后80步内触碗=sum(d['contact'] is not None and d['contact']-d['stable'] <= 80
                                     for d in data.values()),
                曾开屉放碗=sum(d['placed_open'] for d in data.values()))
        for a, b in contrasts:
            effects[f'{a} - {b}'].append(paired(groups[a], groups[b]))
    return dict(逐训练种子=results, 逐对比={k:stats(v) for k,v in effects.items()},
                注='冻结组在各训练种子间共用。区间只表示当前训练种子下的布局不确定性。')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--pilot', action='store_true')
    args = p.parse_args()
    print(json.dumps(compare(args.root, TRAIN[:1] if args.pilot else TRAIN), ensure_ascii=False, indent=2))
