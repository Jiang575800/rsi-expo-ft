"""复核原 60 局及其每局 15 次、每次固定 50 步短令的反事实复演。"""
from collections import Counter
import json
from pathlib import Path
import timing_run as tr


def audit():
    choices = tr.timing_sol.load_choices(tr.ROOT)
    counts = Counter()
    records = []
    groups = {}
    for (seed, init), choice in choices.items():
        a, c = [tr.original(seed, init, name) for name in 'AC']
        policy = tr.plan(a, 'original', choice['cut'])
        for k in ('D0', 'P15', 'P30', 'G100', 'R115', 'R130', 'C100'):
            if policy[k] is not None:
                counts[k] += 1
                counts[k + '_success'] += a['success']
        t = choice['cut'] or 100
        row = a['rows'][t-1]
        kind = tr.classify(a, t)
        group = 'SOL' if choice['cut'] else kind
        res = Counter()
        for j in range(15):
            noise = 1000042 + 100*j
            pair = tr.s._read(tr.ROOT / f'robust/{noise}/pairs/full-{seed}-{init:02d}-50.json')
            x, y = pair['control'], pair['guided']
            assert all((w['cut'], w['cut_state'], w['seed'], w['source_seed'], w['init'],
                        w['closed_at_cut'], w['duration']) ==
                       (t, row['state'], noise, seed, init, row['closed'], 50) for w in (x,y))
            assert x['key'] == y['key'] and x['prefix_sha256'] == y['prefix_sha256']
            assert x['arm'] == 'MAIN' and y['arm'] == 'PUT' and x['tokens'] != y['tokens']
            assert pair['decision']['strict'] == ('PUT' if choice['cut'] else 'MAIN')
            assert pair['decision']['request'] == choice['hashes'][choice['checks'].index(t)]
            res.update(dict(n=1, a=x['success'], b=y['success'],
                            saved=not x['success'] and y['success'], harmed=x['success'] and not y['success'],
                            a_lift50=x['lift50'], b_lift50=y['lift50']))
        for g in ([group, 'SOL_'+kind] if choice['cut'] else [group]):
            agg = groups.setdefault(g, Counter())
            agg.update(res)
            agg.update(dict(sites=1, pos=res['b']>res['a'], neg=res['b']<res['a'], tie=res['b']==res['a']))
        records.append(dict(seed=seed, init=init, t=t, t0=tr.first_closed(a), sol=choice['cut'], group=group,
                            original_a=a['success'], original_c=c['success'], closed=row['closed'],
                            near_cm=100*(a['rows'][t-21]['distance']-row['distance']), repeats=res))
    return dict(primary_seeds=[142,242], duration=50, subsequent_seeds=[1000042+100*j for j in range(15)],
                counts=counts, groups=groups, cases=records)


if __name__ == '__main__':
    checked = audit()
    tr.s._atomic(tr.OUT/'旧现场分层复核.json', checked)
    print(json.dumps({k:v for k,v in checked.items() if k!='cases'},ensure_ascii=False))
