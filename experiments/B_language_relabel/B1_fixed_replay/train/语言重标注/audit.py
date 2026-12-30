"""只对训练初态回溯分段。时间 t 表示已执行 t 步，窗口左闭右开，动作编号从 1 开始。"""
from collections import Counter
import csv
import gzip
from hashlib import sha256
import io
import json
from math import isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
MAIN = 'close the top drawer of the cabinet and put the black bowl on top of it'
PUT = 'put the black bowl on top of the cabinet'
CLOSE = 'close the top drawer of the cabinet'
DIGEST = {
    342: '1e043e41b7924a7c314a687086bcadc2bf85a2f583942155365f1a9ec16101a0',
    442: '41a97e5ed15a0e601b7bef8ec6401d32c613e1225c6bc3b9c8a711f5b8904bd4',
    542: 'a55c8bb822854a9562fc8a89d58f8070b4512e5582c161c4892ae2867a3389a5',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(d):
    arm, seed, n, cut = d['arm'], d['seed'], d['step'], d['cut']
    require(d['stage'] == 'early' and d['init'] in range(14) and seed in DIGEST
            and d['policy_seed'] == seed and arm in ('A', 'C'), '禁止混用训练以外的数据')
    require(d['path'] == f"trials/early-{seed}/episodes/{d['index']:04d}-{arm}.json"
            and d['initial'] == [False, False], '初始条件不符')
    require(n == len(d['rows']) and 0 < n <= d['cap'] <= 250, '时长错误')
    require(cut is None or (arm == 'C' and cut in (85, 100, 115, 140, 165) and cut < n), '非法切令')
    require(d['put_steps'] == (0 if cut is None else min(50, n-cut)), '切令步数不符')
    for t, v in enumerate(d['rows']):
        expected = PUT if cut is not None and cut <= t < cut+50 else MAIN
        require(v['step'] == t+1 and v['prompt'] == expected, '步序或指令不一致')
        require(len(v['action']) == 7 and all(map(isfinite, v['action']))
                and len(bytes.fromhex(v['state'])) == 32, '无效动作或状态指纹')
        require((v['closed'] and v['placed']) == (d['success'] and t+1 == n), '原生终止不符')
    require((d['success'] or n == d['cap']) and
            d['end'] == ('成功' if d['success'] else '超时' if n == 250 else '预算截尾'), '终局不符')


def load():
    runs = {}
    for seed, digest in DIGEST.items():
        raw = gzip.decompress((HERE / f'early-{seed}.json.gz').read_bytes())
        require(sha256(raw).hexdigest() == digest, '采集快照摘要不符')
        data = json.loads(raw)
        for d in data:
            check(d)
            key = seed, d['init'], d['arm']
            require(d['seed'] == seed and key not in runs, '重复或种子不符')
            runs[key] = d
        for arm in 'AC':
            require(sum(d['step'] for d in data if d['arm'] == arm) == 2200, '缺少回合')
    require(len(runs) == 62, '缺少配对')
    for (seed, init, arm), a in runs.items():
        if arm != 'A':
            continue
        c = runs[seed, init, 'C']
        t = c['cut'] if c['cut'] is not None else min(a['step'], c['step'])
        require(a['index'] == c['index'] and a['start'] == c['start']
                and a['rows'][:t] == c['rows'][:t], '配对前缀不符')
    return runs


def stable(rows):
    return next((t for t in range(5, len(rows), 5)
                 if all(x['closed'] for x in rows[t-5:t])), None)


def classify(d):
    check(d)
    require(d['arm'] == 'A', '真实教师臂不重复计入主令重标注')
    r = d['rows']
    t = stable(r)
    if d['end'] == '预算截尾':
        return '截尾隔离'
    if t is None:
        if any(x['placed'] for x in r) and not any(x['closed'] for x in r):
            return '未关屉就放碗'
        return '其他隔离'
    if any(x['placed'] for x in r[:t]) or any(not x['closed'] for x in r[t:]):
        return '顺序冲突或重开'
    if not d['success']:
        return '失败局仅关屉'
    if len(r) < t+80 or any(x['contact'] for x in r[:t]):
        return '其他隔离'
    return '按序成功'


def windows(d):
    kind = classify(d)
    if kind not in ('按序成功', '失败局仅关屉'):
        return []
    rows = d['rows']
    t = stable(rows)
    first = next(x['step'] for x in rows if x['closed'])
    regions = []
    if first >= 30 and all(x['closed'] for x in rows[first-1:t]):
        regions.append(('成功关屉' if d['success'] else '失败关屉', CLOSE, first-30, first))
    if kind == '按序成功':
        regions.extend([('切换放碗', PUT, t, t+50), ('末段放碗', PUT, len(rows)-30, len(rows))])
    out = []
    for name, label, start, stop in regions:
        for i in range(start, stop, 10):
            pre = rows[i-1]['state'] if i else d['start']
            out.append(dict(种子=d['seed'], 初态=d['init'], 类别=name, 已执行步=i, 首动作=i+1,
                            末动作=i+10, 原指令=MAIN, 事后指令=label, 起点指纹=pre,
                            文件=d['path'], 文件摘要=d['sha256']))
    return out


def audit(runs):
    episodes, items, lags = [], [], []
    for (seed, init, arm), a in runs.items():
        if arm != 'A':
            continue
        c = runs[seed, init, 'C']
        label = classify(a)
        ts = stable(a['rows'])
        first = next((v['step'] for v in a['rows'] if v['contact']), None)
        if label == '按序成功' and first is not None:
            lags.append(first-ts)
        episodes.append(dict(种子=seed, 初态=init, 主令结局=a['end'], 主令步数=a['step'],
                             主令分类=label, 首次关稳边界=ts, 首次指爪触碗=first,
                             教师切令=c['cut'], 教师结局=c['end'], 教师步数=c['step'],
                             主令原件=a['path'], 主令摘要=a['sha256'], 教师原件=c['path'], 教师摘要=c['sha256']))
        items.extend(windows(a))
    primary = [w for w in items if w['类别'] == '切换放碗']
    require(len(set(w['起点指纹'] for w in items)) == len(items), '窗口重复')
    summary = dict(主令分类=Counter(e['主令分类'] for e in episodes),
                   教师结局=Counter(e['教师结局'] for e in episodes),
                   教师实际切令=sum(e['教师切令'] is not None for e in episodes),
                   窗口计数=Counter(w['类别'] for w in items),
                   首轮独立回合数=len(set(w['文件'] for w in primary)),
                   首轮初态=sorted(set(w['初态'] for w in primary)),
                   成功局有接触数=len(lags), 关稳后首次接触中位步数=median(lags),
                   关稳后50步内触碗局数=sum(0 < x <= 50 for x in lags),
                   状态='仅完成离线筛选，尚未复演观测或更新权重')
    return summary, episodes, items


def save(name, text):
    path = HERE / name
    if path.exists():
        require(path.read_text() == text, f'拒绝覆盖不同记录 {name}')
    else:
        with path.open('x') as f:
            f.write(text)


if __name__ == '__main__':
    summary, episodes, items = audit(load())
    for name, rows in [('逐局复核.csv', episodes), ('候选动作窗.csv', items)]:
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        save(name, out.getvalue())
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    save('审计统计.json', text+'\n')
    print(text)
