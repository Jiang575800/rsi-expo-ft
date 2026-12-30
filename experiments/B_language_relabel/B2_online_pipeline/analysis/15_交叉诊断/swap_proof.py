"""仅重组 622 ON 同一基底的推理参数。保留初始/终态和两个交叉组合的同布局对比。"""
from pathlib import Path
import os,sys,json,time,hashlib,math,zipfile
END=1798588800
JOB='__RSI_JOB_TEACHER__'
TEAM='__RSI_TEAM_TEACHER__'
HERE=Path('/trisol/output/rsi-guide-single-1221/swap622_1229')
ONLINE=HERE.parent/'night1229demov2'
SRC=ONLINE/'dyn622on'
QROOT=HERE.parent/'qstudy1229v2'
SAME=HERE.parent/'same621_1229v2'
ORIGINAL='3b7d3750d35eb8306bf08c01584a59238a22e83fa7d4531b4e38d62a3f18c907'
PLAN='6e28c4b0847f681a9debaa7a70fc814e8cbbe9b8e37441828823ddf14137a799'
BASE='654daa75ecf87cefef88bac3cc14864d66e8771a9357c8dc736cd5cbdfef8775'
REBUILT='d67e2104d7a9b118f7a0d3bcd89a296f691ec10ccb73719c9aa94c3eaf6ffc3a'
Q_HASH='e116eb1e8f1eb2c0f403dd780b50d753c428b85e59fb784ff7b6ba7fc6045e92'
SAME_HASH='aad0626a18fd10b343b5ef8b0c2f1a5bcb01bda47db3e0e74caa5dae7d9d7f5b'
ARCHIVE='847130d70ba5c1a32b3ac7bed671d62ff3ac16f41ad31f7f4a458e1fd1c8d96f'
WEIGHTS='048ca3278be66eef052a66ac4daba4a06888104e08c2031ac97de551ddf0ab25'
PREV={0:'q622d',1:'q622u',2:'q622b'}
# 仅按固定随机数 6221229 排列布局，分片由预计空档长度决定。
SHARDS={0:[42,29,33,30,43,28,31,46,26,39,27,38,36],2:[49,24,23,41,34,45,21,40,37,47],1:[48,25,22,44,35,32,20]}
SEEDS=(812701,812702)
MIXES=('V0N64','V64N0')
LABELS=('V0N0','V0N64','V64N0','V64N64')
BASELINES={'before-vla':32,'before-expo':36,'after-vla':15,'after-expo':2}
KEYS=[(s,i) for s in SEEDS for i in range(20,50)]
assert sorted(sum(SHARDS.values(),[]))==list(range(20,50))
def name(idx):assert idx in PREV;return 'swap'+str(idx)
def schedule(idx):
    return [(s,i,m) for j,s in enumerate(SEEDS) for p,i in enumerate(SHARDS[idx])
            for m in (MIXES if (j+p)%2==0 else MIXES[::-1])]
def pack(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def sha(data):return hashlib.sha256(data).hexdigest()
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as fp:
        for b in iter(lambda:fp.read(2**20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def clean(args):return [x for x in args if not x.startswith(('--output_dir=','--libero_manifest='))]
def same_model(p,initial,meta):
    source=meta['protocol']
    assert source['spec']['name']=='dyn622on' and source['spec']['manifest']==ORIGINAL
    assert source['spec']['job']==JOB and source['spec']['team']==TEAM
    assert source['decision_interval']==10 and source['hindsight'] is True and source['update_budget']==64
    for k in ('seed','checkpoint','raw_manifest','demo','code','driver','plan','expert_end','reconstruction'):
        assert p[k]==source[k],k
    assert p['seed']==622 and p['checkpoint']==BASE and p['plan']==PLAN and p['expert_end']==6475
    assert p['reconstruction']['previous']==BASE and p['reconstruction']['actual']==REBUILT and p['reconstruction']['tensors']==71
    assert '--seed=622' in p['args'] and clean(p['args'])==clean(source['args'])
    assert not p['external_agents'] and p['evaluation_only'] and p['update_budget']==0 and not p['hindsight']
    assert not any(meta['marks'][0]['counters'].values())
    assert meta['marks'][-1]['counters']['actor']==64 and meta['marks'][-1]['counters']['critic']==1280
    assert len(initial['vla'])==20 and initial==meta['marks'][0]['params'],'训练前张量指纹不一致'
    return sha(pack(initial))
def expected(meta):
    a,b=meta['marks'][0]['params'],meta['marks'][-1]['params']
    assert set(a)==set(b)=={'vla','critic','target','editor','encoder','temperature','noise_q'}
    assert sum(map(len,a.values()))==195 and len(a['vla'])==20
    assert all(a[k].keys()==b[k].keys() and a[k]!=b[k] for k in a)
    return dict(V0N0=a,V64N64=b,V0N64={**b,'vla':a['vla']},V64N0={**a,'vla':b['vla']})
def verify_episode(row,mode,s,i,version,keys,ref=None):
    assert row['mode']==mode and row['i']==i and row['seed']==s and (s,i) in KEYS
    assert row['version']==version and row['e']==0 and not row['decisions']
    if ref is not None:assert all(row[k]==ref[k] for k in ('i','seed','start','origin','main'))
    n=row['n']
    assert len(row['rows'])==n and 0<n<=250 and (row['success'] or n==250)
    assert [b['t'] for b in row['blocks']]==list(range(0,n,5))
    checked=keys[f'{s}-{i}']
    assert len(checked)==50
    for j,b in enumerate(row['blocks']):
        assert b['cmd']=='MAIN' and b['key']==checked[j]
        if mode=='vla':assert not b['scores'] and b['idx']==0
        else:
            assert len(b['scores'])==16 and all(math.isfinite(v) for v in b['scores'])
            assert max(range(16),key=b['scores'].__getitem__)==b['idx']
    for j,x in enumerate(row['rows'],1):
        assert x['step']==j and x['cmd']=='MAIN' and bool(x['terminal'])==(j==n)
        assert x['reward']==float(x['closed'] and x['placed'])==float(row['success'] and j==n)
        assert len(x['action'])==7 and all(math.isfinite(y) and abs(y)<=1 for y in x['action'])
    return dict(seed=s,i=i,start=row['start'],success=bool(row['success']),n=n,
                edited=sum(b['idx']>=8 for b in row['blocks']),blocks=len(row['blocks']),
                closed=bool(row['rows'][-1]['closed']),placed=bool(row['rows'][-1]['placed']))
def reference(src,keys,verify_weights=True):
    done=read(src/'done.json')
    assert digest(src/'verified.zip')==done['archive']==ARCHIVE
    assert done['state']['updates']==64 and done['weights']==WEIGHTS
    if verify_weights:assert digest(src/'weights.npz')==WEIGHTS
    table={};starts={};totals={}
    with zipfile.ZipFile(src/'verified.zip') as z:
        assert len(set(z.namelist()))==len(z.namelist())
        r=json.loads(z.read('result.json'))
        meta=read(src/'weights.json')
        assert meta=={k:r[k] for k in ('protocol','marks')} and r['state']==done['state']
        assert r['protocol']['weights']==WEIGHTS and r['protocol']['spec']==read(src/'spec.json')
        assert r['protocol']['spec']['manifest']==ORIGINAL and r['protocol']['seed']==622
        assert sha(z.read('plan.json'))==PLAN
        for phase,version in [('before',0),('after',64)]:
            summary={(m['mode'],m['seed'],m['i']):m for m in r[phase]}
            assert len(summary)==len(r[phase])==120
            for mode in ('expo','vla'):
                col=phase+'-'+mode;totals[col]=0
                for s,i in KEYS:
                    d=json.loads(z.read(f'{col}-{s}-{i}.json'))
                    entry=table.setdefault((s,i),{})
                    m=verify_episode(d,mode,s,i,version,keys,entry or None)
                    assert starts.setdefault(i,m['start'])==m['start']
                    if not entry:entry.update({k:d[k] for k in ('i','seed','start','origin','main')})
                    row=summary[mode,s,i]
                    assert row['calls']==row['put_steps']==row['close_steps']==0
                    assert all(row[k]==v for k,v in m.items()) and row['version']==version
                    entry[col]=m['success'];totals[col]+=int(m['success'])
    assert totals==BASELINES and len(table)==60 and len(starts)==30
    return meta,table
def short_signature(groups):
    return {name:sha(pack(v)) for name,v in groups.items()}
def combine(a,b):
    return dict(V0N64=b.replace(actor_train_state=a.actor_train_state,_infer_cache=None).cache_infer_params(),
                V64N0=a.replace(actor_train_state=b.actor_train_state,_infer_cache=None).cache_infer_params())
def stopped(idx,margin):
    if any((p/'STOP').exists() for p in (HERE,HERE/name(idx),SRC,ONLINE,QROOT,SAME)):return '停止标记'
    if time.time()>=END-margin:return '距截止时间不足'
    return ''
def summarize(rows,idx,table):
    plan=schedule(idx)
    assert [(d['seed'],d['i'],d['mix']) for d in rows]==plan[:len(rows)]
    matched=[];half=[]
    for n in range(0,len(rows),2):
        first=rows[n]; k=(first['seed'],first['i'])
        if n+1==len(rows):
            half.append(first);continue
        second=rows[n+1]
        assert first['start']==second['start']==table[k]['start']
        pair={x['mix']:int(x['success']) for x in (first,second)}
        pair.update(V0N0=int(table[k]['before-expo']),V64N64=int(table[k]['after-expo']))
        matched.append(dict(seed=k[0],i=k[1],start=first['start'],score=pair))
    return dict(complete=len(rows)==len(plan),expected=len(plan),tests=len(rows),pairs=len(matched),
                by_seed={str(s):sum(r['seed']==s for r in matched) for s in SEEDS},unpaired=half,matched=matched,
                wins={k:sum(v['score'][k] for v in matched) for k in LABELS})
def run(a,proc,task,p):
    from run1 import D,spec,write
    from cycle import episode
    from optimize import fingerprints
    from swap_restore import restore
    idx=spec['gpu']
    assert D==HERE/name(idx) and spec['name']==name(idx) and spec['seed']==622 and p['spec']==spec
    assert spec['source_archive']==ARCHIVE and spec['source_weights']==WEIGHTS
    assert digest(D/'manifest.json')==spec['manifest']
    keys=read(D/'keys.json')
    meta,table=reference(SRC,keys)
    assert len(proc.replay_buffer)==6475 and int(a.actor_train_state.step)==0
    a=a.cache_infer_params()
    print('同机四项源指标已核验',BASELINES,flush=True)
    hashes=expected(meta)
    same_model(p,fingerprints(a),meta)
    b=restore(a,meta)
    models=combine(a,b)
    def verify_models():
        assert len(proc.replay_buffer)==6475
        for m,v in {'V0N0':a,'V64N64':b,**models}.items():
            assert int(v.actor_train_state.step)==0 and fingerprints(v)==hashes[m],m
    verify_models()
    sig=short_signature(hashes)
    write(D/'models.json',dict(params=hashes,sha256=sig,reference=BASELINES))
    print('四种推理模型及缓存已逐项核对',sig,flush=True)
    rows=[];reason=''
    for n,(s,i,mix) in enumerate(schedule(idx)):
        reason=stopped(idx,70 if n%2==0 else 35)
        if reason:break
        t0=time.time()
        d,_=episode(models[mix],task,i,0,'expo',s,None)
        result=verify_episode(d,'expo',s,i,0,keys,table[s,i])
        seconds=time.time()-t0
        d.update(mix=mix,actor_source_step=64 if mix=='V64N0' else 0,non_vla_source_step=64 if mix=='V0N64' else 0,
                 teacher_calls=0,offline_updates=0,param_hash=sig[mix],elapsed=seconds)
        write(D/f'eval-{s}-{i}-{mix}.json',d)
        rows.append(dict(result,mix=mix,elapsed=seconds))
        print('交叉终测',len(rows),mix,s,i,result['n'],result['success'],seconds,flush=True)
    verify_models()
    summary=summarize(rows,idx,table)
    assert summary['complete']==(not reason)
    data=dict(protocol=p,seed=622,source=ARCHIVE,weights=WEIGHTS,updates=0,teacher_calls=0,reference=BASELINES,
              initial=sig,final=sig,summary=summary,reason=reason,test=rows)
    write(D/'result.json',data)
    files=['spec.json','manifest.json','models.json','plan.json','run1-init.json','result.json']
    if (D/'egl.json').is_file():files.append('egl.json')
    assert not rows or 'egl.json' in files
    files+=[f'eval-{s}-{i}-{m}.json' for s,i,m in schedule(idx)[:len(rows)]]
    tmp=D/'verified.part'
    with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED) as z:
        for n in files:z.write(D/n,n)
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None and len(set(z.namelist()))==len(files)
    assert not (D/'verified.zip').exists()
    tmp.rename(D/'verified.zip')
    write(D/'done.json',dict(manifest=spec['manifest'],archive=digest(D/'verified.zip'),source=ARCHIVE,seed=622,
                updates=0,teacher_calls=0,finished=time.time(),reason=reason,**{k:summary[k] for k in ('complete','expected','tests','pairs','by_seed','wins')}))
    print('已归档',len(rows),'局，成对',summary['pairs'],'完整',summary['complete'],reason,flush=True)
