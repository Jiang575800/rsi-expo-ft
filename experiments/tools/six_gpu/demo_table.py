"""从完整 120 局撤教师终测中核算开关、在线更新、子目标与成功动作三项贡献。"""
import collections,json,zipfile,hashlib,statistics,sys
from pathlib import Path
from analysis import compare,root,rows,read,paired,fixed,base
runs=root/'demo/runs'
def summary(t):
    good=[x for x in t if x['success']]
    count=lambda k:sum(bool(x[k]) for x in t)
    return {'局数':len(t),'成功':len(good),'至少一次关闭':count('ever_closed'),'至少一次放好碗':count('ever_placed'),
            '终局仅关屉':sum(x['closed'] and not x['placed'] for x in t),'终局仅放碗':sum(x['placed'] and not x['closed'] for x in t),
            '均未达成':sum(not x['closed'] and not x['placed'] for x in t),'编辑动作选中率':round(sum(x['edited'] for x in t)/sum(x['blocks'] for x in t),4),
            '教师选令数':sum(x['calls'] for x in t),'合计步数':sum(x['n'] for x in t)}
def split(t):
    return {m:summary([x for x in t if x['mode']==m]) for m in ('expo','vla')}
def teach(r):
    eligible={w['id']:w for u in r['episodes'] for w in u['windows']}
    used=[eligible[s] for s in r['used']]
    all_train=r['train']
    assert all(u['draw']['online_bc_draws']==0 and len(u['main'])==6 for u in r['updates'])
    assert all(e['calls']>0 for e in all_train)
    return {'在线':summary(all_train),'预热':summary(all_train[:10]),'开始学习后':summary([x for x in all_train if x['version']>0]),'专家窗口总采样':len(r['updates'])*6,
            '有效子目标':len(eligible),'不同子目标实际抽样':len(set(r['used'])),'子目标总采样':len(used),
            '其中来自失败局':sum(not x['success'] for x in used),'按子目标统计':dict(collections.Counter(x['label'] for x in used)),
            '训练布局':len({x['i'] for x in all_train}),'成功局对应布局':len({x['i'] for x in all_train if x['success']}),
            '撤教师终测':split(r['after'])}
def combine(left,right):
    assert set(left)==set(right) and left
    result={}
    for mode in ['expo','vla']:
        def index(table):
            rows={(x['i'],k,x['seed']):x for k,vv in table.items() for x in vv if x['mode']==mode}
            assert len(rows)==60*len(table) and all(d['calls']==0 for d in rows.values())
            return rows
        a,b=index(left),index(right)
        assert set(a)==set(b)
        assert all(a[k]['start']==b[k]['start'] for k in a)
        result[mode]=compare({k:v['success'] for k,v in a.items()},{k:v['success'] for k,v in b.items()})
    return result
def brief(results):
    for name,v in results.items():
        print(name,[(k,x['原'],x['新'],x['总'],x['净百分点'],x['按布局95%区间']) for k,x in v.items()])
def go():
    data={};comparisons={};l={};r={};start={};qresults={}
    for seed in [621,622]:
        for side in ('off','on'):
            p=runs/f'dyn{seed}{side}'
            if not (p/'checked.json').is_file():continue
            a=rows(p)
            data[p.name]=teach(a)
            print(p.name,{k:v['成功'] for k,v in data[p.name]['撤教师终测'].items()},'采集成功',data[p.name]['在线']['成功'],'可用子目标',data[p.name]['有效子目标'],'失败曝光',data[p.name]['其中来自失败局'])
            (l if side=='off' else r)[seed]=a['after']
            if side=='on':
                if seed==621:
                    pre=read(root/'demo/prior621/before.json')
                    # 跨工作区即使布局编号相同，也单列而不做配对推断。
                    for name,old in [('621原工作区初评',pre),('621旧固定开启',rows(fixed/'hr1229on')['after'])]:
                        def marks(tab):return {(x['i'],x['seed'],x['mode']):x['start'] for x in tab}
                        past,current=marks(old),marks(r[seed])
                        assert set(past)==set(current) and len(past)==120
                        data[name]=dict(指标=split(old),相对动态开启起始指纹不同数=sum(past[k]!=current[k] for k in past))
                    same=root/'same621/runs/before621'
                    if (same/'checked.json').exists():
                        start[621]=read(same/'before.json')
                else:start[seed]=a['before']
        if seed in l and seed in r:
            a,b=(rows(runs/f'dyn{seed}{x}') for x in ('off','on'))
            assert a['marks'][0]['params']==b['marks'][0]['params']
            details={'主令专家样本相同次数':sum(x['main']==y['main'] for x,y in zip(a['updates'],b['updates'],strict=True)),
                '预热和首个更新前采集全部相同':a['train'][:11]==b['train'][:11]}
            data[f'{seed}对齐']=details
            print(seed,details)
            comparisons[f'{seed}开关']=paired(l[seed],r[seed])
        if seed in start and seed in r:
            data[f'{seed}同机初评']=split(start[seed])
            comparisons[f'{seed}同机初评至开启']=paired(start[seed],r[seed])
        if seed in r:
            qs={}
            for arm in 'ABDU':
                p=root/f'qstudy/runs/q{seed}{arm.lower()}'
                if not (p/'checked.json').is_file():continue
                x=read(p/'result.json')
                assert x['source_weights']==read(runs/f'dyn{seed}on/done.json')['weights']
                qs[arm]=x
                data[p.name]=split(x['test'])
                comparisons[f'{seed}开启至{arm}']=paired(r[seed],x['test'])
            if set('ABD')<=qs.keys():
                sys.path.insert(0,str(root/'qstudy'))
                from study import paired as qp
                qresults[seed]=qp(qs)
    if len(l)==len(r)==2:
        comparisons['两个训练种子开关']=combine(l,r)
        if len(start)==2:comparisons['两个训练种子同机训练前后']=combine(start,r)
    brief(comparisons)
    out=dict(记录=data,对照=comparisons,Q动作对照=qresults)
    if data:
        dest=base/f'全链路结果-{len(data)}-{len(comparisons)}.json'
        dest.write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False))
        print(dest)
if __name__=='__main__':go()
