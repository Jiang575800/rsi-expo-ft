"""用训练初态的已到达现场交叉检查固定判据，单列，不计入正式成功率。"""
from collections import Counter
import json
import timing_run as tr


def check_train():
    sites, grouped, skips = [], {}, Counter()
    answers = {}
    for path in (tr.ROOT / 'decisions').glob('pack*.json'):
        for key, value in tr.s._read(path).items():
            if key.startswith('early-'):
                assert answers.setdefault(key, value) == value
    assert len(answers) == 42
    for seed in (342, 442, 542):
        for p in sorted((tr.ROOT/f'trials/early-{seed}/episodes').glob('*-A.json')):
            a = tr.s._read(p)
            assert a['seed'] == seed
            i = a['init']
            name = f'early-{seed}-{i:02d}'
            if a['step'] <= 100:
                skips['未执行过第100步'] += 1
                continue
            votes = answers[name]
            if any(v['choice']=='PUT' for v in votes):
                skips['原教师曾切换'] += 1
                continue
            confirm = next(v for v in votes if v['step']==100)
            assert confirm['choice']=='MAIN' and confirm['status']=='completed'
            kind = tr.classify(a)
            totals = Counter()
            for j in range(15):
                noise = 1000042+100*j
                pair = tr.s._read(tr.ROOT / f'robust/{noise}/pairs/{name}-50.json')
                x, y = pair['control'], pair['guided']
                assert pair['split']=='train' and pair['decision']==dict(strict='MAIN',request=confirm['request_hash'])
                assert x['key']==y['key'] and x['prefix_sha256']==y['prefix_sha256']
                assert all(w['cut_state']==a['rows'][99]['state'] and w['cut']==100
                           and w['duration']==50 and w['seed']==noise and w['init']==i
                           and w['source_seed']==seed for w in (x,y))
                assert x['arm']=='MAIN' and y['arm']=='PUT' and x['tokens']!=y['tokens']
                totals.update(dict(n=1,a=x['success'],b=y['success'],saved=not x['success'] and y['success'],
                                   harmed=x['success'] and not y['success']))
            agg = grouped.setdefault(kind,Counter())
            agg.update(totals)
            agg.update(dict(sites=1,pos=totals['b']>totals['a'],neg=totals['b']<totals['a'],tie=totals['b']==totals['a']))
            sites.append(dict(seed=seed,init=i,group=kind,totals=totals))
    return dict(groups=grouped,skips=skips,sites=sites)


if __name__=='__main__':
    report = check_train()
    tr.s._atomic(tr.OUT/'训练初态分层复核.json',report)
    print(json.dumps(report['groups']),report['skips'])
