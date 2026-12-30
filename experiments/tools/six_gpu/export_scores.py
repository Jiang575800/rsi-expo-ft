"""从实测归档导出逐局数据，每项对照仅比较已配对的同模型协议样本。"""
from demo_table import *
import csv,io
def dump(out,name,items):
    data=io.StringIO()
    w=csv.DictWriter(data,fieldnames=list(items[0]))
    w.writeheader()
    w.writerows(items)
    (out/name).write_bytes(data.getvalue().encode('utf-8-sig'))
def export(dest):
    dest.mkdir(exist_ok=True)
    stages={}; comparison={}; online=[]; tests=[]; features=[]
    def stats(name,x):
        comparison[name]=x
        for m,r in x.items():
            features.append(dict(对照=name,执行方式=m,对照成功=r['原'],处理成功=r['新'],局数=r['总'],救回=len(r['救回']),丢失=len(r['丢失']),变化百分点=r['净百分点'],布局区间下界=r['按布局95%区间'][0],布局区间上界=r['按布局95%区间'][1]))
    def include(label,seed,t,source):
        assert len(t)==120
        assert split(t)['expo']['教师选令数']==split(t)['vla']['教师选令数']==0
        assert {(x['i'],x['seed'],x['mode']) for x in t}=={(i,a,m) for i in range(20,50) for a in (812701,812702) for m in ('vla','expo')}
        stages.setdefault(label,{})[seed]=t
        for x in t:
            tests.append(dict(实验=label,训练种子=seed,执行方式=x['mode'],布局=x['i'],动作种子=x['seed'],成功=int(x['success']),控制步=x['n'],终局关屉=int(x['closed']),终局放碗=int(x['placed']),曾关屉=int(x['ever_closed']),曾放碗=int(x['ever_placed']),编辑动作选中=x['edited'],动作块=x['blocks'],教师选令=x['calls'],初态指纹=x['start'],来源摘要=source))
    for seed in (621,622):
        for side in ('on','off'):
            name=f'dyn{seed}{side}';d=runs/name
            if not (d/'checked.json').exists():continue
            r=rows(d)
            digest=read(d/'done.json')['archive']
            include(side,seed,r['after'],digest)
            if r['before']:include('训练前',seed,r['before'],digest)
            for x in r['train']:
                ws=r['episodes'][x['e']-1]['windows']
                online.append(dict(实验=side,训练种子=seed,局=x['e'],采集前更新数=x['version'],布局=x['i'],动作种子=x['seed'],成功=int(x['success']),控制步=x['n'],真实选令=x['calls'],关屉步=x['close_steps'],放碗步=x['put_steps'],切换=x['switches'],核准关屉窗=sum(w['label']=='CLOSE' for w in ws),核准放碗窗=sum(w['label']=='PUT' for w in ws),来源摘要=digest))
        if seed==621:
            p=root/'same621/runs/before621'
            if (p/'checked.json').exists():include('训练前',seed,read(p/'before.json'),read(p/'done.json')['archive'])
        qs={}
        for arm in 'ABDU':
            p=root/f'qstudy/runs/q{seed}{arm.lower()}'
            if not (p/'checked.json').exists():continue
            r=read(p/'result.json')
            assert r['source_weights']==read(runs/f'dyn{seed}on/done.json')['weights']
            include(arm,seed,r['test'],read(p/'done.json')['archive'])
            qs[arm]=r
        if set('ABD')<=qs.keys():
            sys.path.insert(0,str(root/'qstudy'))
            from study import paired as check_q
            check_q(qs)
    for a,b in [('off','on'),('训练前','on'),('训练前','off'),('on','A'),('on','B'),('on','D'),('A','B'),('B','D'),('A','D'),('B','U'),('U','D')]:
        if not a in stages or not b in stages:continue
        for seed in sorted(stages[a].keys()&stages[b].keys()):
            stats(f'{seed} {a}→{b}',paired(stages[a][seed],stages[b][seed]))
        if len(stages[a])==len(stages[b])==2:stats('合计 '+a+'→'+b,combine(stages[a],stages[b]))
    dump(dest,'任务1撤教师逐局.csv',tests)
    dump(dest,'任务1训练局与核准窗口.csv',online)
    dump(dest,'任务1配对汇总.csv',features)
    (dest/'任务1配对明细.json').write_text(json.dumps(comparison,indent=1,ensure_ascii=False,allow_nan=False))
    expo=[]
    for arm in ('A','C'):
        z=zipfile.ZipFile(max(base.glob(arm+'-*.zip'),key=lambda p:p.stat().st_mtime))
        for f in z.namelist():
            if not f.endswith('/complete.json'):continue
            label=f.split('/')[0];k=json.loads(z.read(f))
            for sub in ('expo','base'):
                rr=json.loads(z.read(label+'/qonline-'+sub+'.json'))['逐局']
                assert len(rr)==30 and sum(r['整任务成功'] for r in rr)==k['scores'][sub]
                for r in rr:
                    expo.append(dict(组='旧冻结' if arm=='A' else '三卡新组',阶段=label,累计训练局=k['episodes'],累计外层更新=k['updates'],执行方式=sub,布局=r['初态'],动作种子=42,成功=int(r['整任务成功']),控制步=r['步'],入屉步=r['入屉'],关屉步=r['关屉'],超时=int(r['超时']),来源摘要=k['proof']['full']))
    dump(dest,'任务5主评逐局.csv',expo)
    print('任务1在线',len(online),'撤教师',len(tests),'任务5主评',len(expo))
    for row in features:
        if '合计' in row['对照']:print(*row.values())
if __name__=='__main__':export(root/'scores')
