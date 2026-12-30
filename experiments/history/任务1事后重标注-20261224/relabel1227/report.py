"""完整成对验收。固定布局重采样，模型、训练种子及采集池为条件。"""
from protocol import *
from collections import defaultdict

def load_group(folder,keys):
    cfg=read(folder/'config.json')
    require(tuple(cfg['eval_seeds'])==keys and cfg['checkpoint']==vr.CHECKPOINT
            and cfg['pilot']==FROZEN['pilot.py'],'评测配置变化')
    require(read(folder/'complete.json')==dict(episodes=150,updates=cfg.get('steps',0)),'缺完成凭据')
    data={}
    for i in range(20,50):
        for s in keys:
            d=read(folder/f'{s}-{i}.json')
            vr.verify_episode(d,i,s)
            r=d.pop('rows')
            t=d['stable']
            d['lift']=t is not None and any(v['bowl_height']-r[0]['bowl_height']>=.05 for v in r[t:])
            d['placed']=any(v['placed'] for v in r)
            d['quick']=d['contact'] is not None and d['contact']-t<=80
            d['wait']=d['contact']-t if d['contact'] is not None else None
            data[i,s]=d
    if folder.parent==HOME:
        receipt=read(folder/'checked.json')
        require(receipt['指标']==vr.summarize(data) and receipt['配置摘要']==digest(folder/'config.json'),'验收记录与轨迹不符')
    return cfg,data

def phases(pairs):
    valid=[(a,b) for x,y in pairs for k in x for a,b in [(x[k],y[k])]
           if a['stable'] is not None and b['stable'] is not None]
    def capped(d):
        return min(80,d['wait']) if d['wait'] is not None else 80
    both=[a['wait']-b['wait'] for a,b in valid if None not in (a['wait'],b['wait'])]
    row=dict(均关稳=len(valid),均关稳且均触碗=len(both),
        均关稳时80步内触碗净增=sum(int(a['quick'])-int(b['quick']) for a,b in valid),
        均关稳时等待差均值封顶80步=round(float(np.mean([capped(a)-capped(b) for a,b in valid])),3) if valid else None,
        均触碗时等待差中位数=float(np.median(both)) if both else None)
    for label,fn in [('关稳',lambda d:d['stable'] is not None),('及时触碗',lambda d:d['quick']),
              ('开屉放碗',lambda d:d['placed_open']),('关稳后升高5厘米',lambda d:d['lift']),('曾上柜',lambda d:d['placed'])]:
        effects=[np.array([int(fn(x[k]))-int(fn(y[k])) for k in sorted(x)]).reshape(30,5) for x,y in pairs]
        sg=compare.stats(effects)
        row[label]=dict(净增百分点=sg['净增百分点'],布局区间=sg['布局区间'])
    return row

def contrast(rows,n_pool,interaction=False):
    steps=len(rows)//n_pool
    arr=np.asarray(rows).reshape(n_pool,steps,30,5)
    res=compare.stats(arr)
    del res['分训练种子百分点']
    if interaction:
        del res['救回'],res['损失']
    m=arr.mean(axis=(2,3))*100
    res.update(池乘种子百分点=m.round(2).tolist(),分训练种子百分点=m.mean(axis=0).round(2).tolist(),
        分池百分点=m.mean(axis=1).round(2).tolist())
    if n_pool>1:
        res['依次剔除一池百分点']=[round(float(np.delete(m,k,axis=0).mean()),2) for k in range(n_pool)]
    res['各池各训练种子边际均正且布局下界为正']=bool(np.all(m.mean(axis=0)>0) and np.all(m.mean(axis=1)>0)
            and res['布局区间'][0]>0)
    return res

def repeated():
    x,y=HOME/'repeat-replay-621',OLD/'replay-621'
    cfg,a=load_group(x,pilot.EVAL)
    ref,b=load_group(y,pilot.EVAL)
    require(cfg==ref,'重复组配置不同')
    arr=compare.paired(a,b)
    match=vr.verify_lora(x/'lora.npz')==vr.verify_lora(y/'lora.npz')
    return dict(LoRA完全相同=match,逐局成功翻转数=int(np.count_nonzero(arr)),
        重复减原组百分点=round(float(arr.mean()*100),2),触发同版复验=bool(np.count_nonzero(arr)>=6))

def paired_report(scaling,pools=(1,2,3),seeds=TRAIN,rerun=False):
    if scaling:
        keys=EVAL
        baseline=HOME/'scale-base'
        comparisons=[('C大','B大'),('C小','B小'),('B大','B小'),('C大','C小'),('C大','A'),('C大','冻结'),
                       ('B大','A'),('C小','A'),('C小','冻结')]
    else:
        keys=pilot.EVAL
        pools=(0,)
        seeds=pilot.TRAIN
        baseline=OLD/'base'
        comparisons=[('C1','B1'),('C0','B0'),('B1','B0'),('C1','C0'),('C1','A'),('C1','冻结'),('B1','A')]
    _,base=load_group(baseline,keys)
    longest=dict(base)
    results={'冻结':vr.summarize(base)}
    effects=defaultdict(list)
    stages=defaultdict(list)
    demos={}
    for pool in pools:
        for s in seeds:
            files={}
            if scaling:
                files['A']=HOME/f'scale-main-{s}'
                for tag,size in [('小','small'),('大','large')]:
                    for arm,short in (('replay','B'),('relabel','C')):
                        files[short+tag]=HOME/f'p{pool}-{size}-{arm}-{s}'
            else:
                for arm,short in (('main','A'),('replay','B0'),('relabel','C0')):
                    files[short]=HOME/f'repeat-{arm}-{s}' if rerun else OLD/f'{arm}-{s}'
                files.update(B1=HOME/f'coverage-replay-{s}',C1=HOME/f'coverage-relabel-{s}')
            groups={'冻结':base}
            slots={}
            for tag,folder in files.items():
                cfg,d=load_group(folder,keys)
                require(cfg['train_seed']==s and cfg['arm']=={'A':'main','B':'replay','C':'relabel'}[tag[0]]
                   and (cfg['label'],cfg['weight'])==pilot.ARMS[cfg['arm']],'标签或种子不符')
                require(demos.setdefault(s,cfg['demos'])==cfg['demos'],'跨池或规模主示范不一致')
                if tag!='A':
                    shared={k:v for k,v in cfg.items() if k not in ('label','arm')}
                    require(slots.setdefault(tag[1:],shared)==shared,'组间训练不成对')
                compare.paired(d,longest)
                for k,v in d.items():
                    if len(v['first_keys'])>len(longest[k]['first_keys']):longest[k]=v
                groups[tag]=d
                results[folder.name]=dict(**vr.summarize(d),关稳后升高5厘米=sum(r['lift'] for r in d.values()),
                    曾上柜=sum(r['placed'] for r in d.values()))
            for a,b in comparisons:
                effects[a+'−'+b].append(compare.paired(groups[a],groups[b]))
                if (a,b) in comparisons[:2]:stages[a+'−'+b].append((groups[a],groups[b]))
    totals={k:contrast(v,len(pools)) for k,v in effects.items()}
    x,y=list(effects)[:2]
    totals['交互效应']=contrast(np.array(effects[x])-np.array(effects[y]),len(pools),True)
    diag={k:dict(合并=phases(v),分池分种子=[phases([p]) for p in v]) for k,v in stages.items()}
    return dict(池=list(pools),训练种子=list(seeds),评测动作种子=list(keys),逐组=results,整局=totals,阶段=diag,
        注='交互效应为前两项之差。布局重采样一万次，固定当前采集池和训练种子。阶段子集仅作诊断。冻结组共用，扩样时同训练种子的专家组跨池共用。')

def publish(name,value):
    path=HOME/name
    if not path.exists():atomic(path,value)
    require(read(path)==value,'同名报告不一致')
