"""只读验收 pilot.py 的缓存、训练和评测回执。任一臂不完整时不计算组间收益。"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from audit import DIGEST, MAIN, require, stable
import compare
import pilot

CHECKPOINT = '654daa75ecf87cefef88bac3cc14864d66e8771a9357c8dc736cd5cbdfef8775'
DEMO = 'a2c70d561c0a4e88528a97e8fe2d402add7e5d17a225cc7c877f883431c764ce'
CONTRASTS = [('relabel','replay'), ('relabel','main'), ('relabel','base'), ('replay','main')]
LORA_COUNT = 20
LORA_SIZE = 49987584


def valid_digest(x):
    return isinstance(x, str) and bool(re.fullmatch('[0-9a-f]{64}', x))


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def verify_episode(d, init, seed):
    rows, n, keys = d['rows'], d['step'], d['first_keys']
    who = f'评测布局 {init} 种子 {seed}'
    require((d['init'], d['seed']) == (init, seed) and valid_digest(d['start']), who+' 身份错误')
    require(type(n) is int and 1 <= n <= 250 and len(rows) == n
            and type(d['success']) is bool and (d['success'] or n == 250), who+' 终局长度异常')
    require(len(keys) == (n+4)//5 and all(
        isinstance(k, list) and len(k) == 2 and all(type(x) is int and 0 <= x < 2**32 for x in k)
        for k in keys) and len({tuple(k) for k in keys}) == len(keys), who+' 动作随机键异常')
    for t, row in enumerate(rows, 1):
        require(row['step'] == t and row['prompt'] == MAIN and valid_digest(row['state'])
                and len(row['action']) == 7 and all(finite(x) and abs(x) <= 1 for x in row['action']),
                who+f' 第 {t} 步动作、指纹或指令异常')
        require(all(type(row[x]) is bool for x in ('closed', 'placed', 'contact'))
                and (row['closed'] and row['placed']) == (d['success'] and t == n),
                who+f' 第 {t} 步原生成功判定异常')
    cut = stable(rows)
    contact = next((v['step'] for v in rows[cut:] if v['contact']), None) if cut is not None else None
    opened = any(v['placed'] and not v['closed'] for v in rows)
    require((d['stable'], d['contact']) == (cut, contact) and d['placed_open'] is opened,
            who+' 逐步重算与诊断指标不符')


def verify_cache(root):
    data, digest = pilot.read_cache(root / 'cache')
    runs, selected = pilot.primary()
    for k in ('image','wrist_image'):
        require(data[k].shape == (65,256,256,3) and data[k].dtype == np.uint8, '缓存双相机格式异常')
    require(data['state'].shape == (65,8) and np.isfinite(data['state']).all(), '本体状态异常')
    for i, w in enumerate(selected):
        src = runs[w['种子'], w['初态'], 'A']
        t = w['已执行步']
        target = np.asarray([v['action'] for v in src['rows'][t:t+10]], np.float32)
        require(np.array_equal(data['actions'][i], target), f'第 {i+1} 个缓存动作窗与源轨迹不符')
    return digest


def verify_config(cfg, arm, seed, cache_digest):
    require(cfg['checkpoint'] == CHECKPOINT and cfg['pilot'] == pilot.digest(Path(pilot.__file__))
            and cfg['sources'] == {str(k):v for k,v in DIGEST.items()}, '底座、训练程序或源回执摘要不符')
    require(cfg['arm'] == arm and cfg['train_seed'] == seed and tuple(cfg['eval_seeds']) == pilot.EVAL,
            '训练或评测分组不符')
    if arm == 'base':
        return
    aux, ids = pilot.schedule(seed)
    require((cfg['label'], cfg['weight']) == pilot.ARMS[arm] and cfg['lr'] == pilot.LR
            and cfg['steps'] == pilot.STEPS and cfg['demo_sha'] == DEMO and cfg['cache'] == cache_digest,
            '训练配置或输入摘要不符')
    require(cfg['aux'] == aux.tolist() and len(cfg['demos']) == ids.size
            and all(j == expected and type(t) is int and t >= 0
                    for (j, t), expected in zip(cfg['demos'], ids.flat)), '采样清单与种子不符')


def verify_losses(path, weight):
    lines = path.read_text().splitlines()
    require(len(lines) == pilot.STEPS, '更新回执不完整')
    metrics = []
    for i, line in enumerate(lines):
        r = json.loads(line)
        require(all(finite(x) for x in r.values()) and r['actor_state_step'] == i
                and math.isclose(r['actor_lr'], pilot.LR, rel_tol=1e-5)
                and min(r['actor_grad_norm'],r['actor_main_loss'],r['actor_sub_loss']) >= 0
                and r['actor_param_norm'] > 0, f'第 {i+1} 次更新回执异常')
        require(math.isclose(r['actor_loss'],r['actor_main_loss'] + weight*r['actor_sub_loss'],
                             rel_tol=1e-4, abs_tol=1e-6), f'第 {i+1} 次损失与分组不符')
        metrics.append(r)
    return dict(更新次数=len(metrics), 首次主损失=metrics[0]['actor_main_loss'],
                末次主损失=metrics[-1]['actor_main_loss'])


def verify_lora(path):
    out = sha256()
    with np.load(path, allow_pickle=False) as weights:
        require(len(weights.files) == len(set(weights.files)) == LORA_COUNT, 'LoRA 张量数量不符')
        count = 0
        for k in sorted(weights.files):
            x = weights[k]
            require('lora' in k and x.dtype == np.float32 and np.isfinite(x).all(), 'LoRA 名称、精度或数值异常')
            count += x.size
            out.update(json.dumps([k, x.shape]).encode())
            out.update(np.ascontiguousarray(x))
        require(count == LORA_SIZE, 'LoRA 参数量不符')
    return out.hexdigest()


def verified_arm(folder, arm, seed, cache_digest):
    cfg, data = compare.collect(folder, arm, seed)
    verify_config(cfg, arm, seed, cache_digest)
    receipts = {}
    if arm != 'base':
        receipts = verify_losses(folder/'loss.jsonl',cfg['weight'])
        receipts['LoRA张量摘要'] = verify_lora(folder/'lora.npz')
    for (i,s), d in data.items():
        verify_episode(d,i,s)
        del d['rows']  # 仅保留比较需要的字段，限制内存用量
    require(len({tuple(d['first_keys'][0]) for d in data.values()}) == len(data),
            '不同评测现场复用了首个动作键')
    return cfg, data, receipts


def summarize(data):
    return dict(成功=sum(d['success'] for d in data.values()), 总数=len(data),
                曾关稳=sum(d['stable'] is not None for d in data.values()),
                关稳后80步内触碗=sum(d['contact'] is not None and d['contact']-d['stable'] <= 80
                                     for d in data.values()),
                曾开屉放碗=sum(d['placed_open'] for d in data.values()))


def verify(root, pilot_only):
    seeds = pilot.TRAIN[:1] if pilot_only else pilot.TRAIN
    cache_digest = verify_cache(root)
    _, base, _ = verified_arm(root/'base','base',None,cache_digest)
    # 一局提前成功时仍核对其他长轨迹之间的完整公共前缀，避免只比到最短局。
    longest = dict(base)
    effects = {f'{x} - {y}':[] for x,y in CONTRASTS}
    results, receipts = {}, {}
    for seed in seeds:
        groups = {'base':base}
        control = None
        for arm in pilot.ARMS:
            name = f'{arm}-{seed}'
            cfg, data, receipts[name] = verified_arm(root/name, arm, seed, cache_digest)
            shared = {k:v for k,v in cfg.items() if k not in ('arm','weight','label')}
            if control is None:
                control = shared
            require(shared == control, f'{name} 主示范或辅助采样不匹配')
            compare.paired(data, longest)
            for key, d in data.items():
                if len(d['first_keys']) > len(longest[key]['first_keys']):
                    longest[key] = d
            groups[arm] = data
        results[seed] = {arm:summarize(d) for arm,d in groups.items()}
        for x,y in CONTRASTS:
            effects[f'{x} - {y}'].append(compare.paired(groups[x],groups[y]))
    return dict(范围='单种子流程试验' if pilot_only else '三个训练种子',
                评测局数=(1+len(receipts))*30*len(pilot.EVAL), 缓存摘要=cache_digest,
                训练核验=receipts, 逐训练种子=results,
                逐对比={k:compare.stats(rows) for k,rows in effects.items()},
                注='冻结组共用同一批 150 局。区间按布局重采样，条件为本次训练种子。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    try:
        result = verify(args.root, args.pilot)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(json.dumps({'核验失败':str(exc)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
