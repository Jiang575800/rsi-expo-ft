"""同一 BSA 容器上，训练种子 621 的独立初评。只用训练前参数和固定留出集。"""
from pathlib import Path
import os,sys,json,time,hashlib,math,zipfile
END=1798588800
JOB='__RSI_JOB_TEACHER__'
TEAM='__RSI_TEAM_TEACHER__'
HERE=Path('/trisol/output/rsi-guide-single-1221/same621_1229v2')
ONLINE=HERE.parent/'night1229demov2'
SRC=ONLINE/'dyn621on'
QROOT=HERE.parent/'qstudy1229v2'
ORIGINAL='3b7d3750d35eb8306bf08c01584a59238a22e83fa7d4531b4e38d62a3f18c907'
PLAN='6e28c4b0847f681a9debaa7a70fc814e8cbbe9b8e37441828823ddf14137a799'
BASE='654daa75ecf87cefef88bac3cc14864d66e8771a9357c8dc736cd5cbdfef8775'
REBUILT='d67e2104d7a9b118f7a0d3bcd89a296f691ec10ccb73719c9aa94c3eaf6ffc3a'
KEYS=[(mode,key,i) for mode in ('vla','expo') for key in (812701,812702) for i in range(20,50)]
NAME='before621'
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
    assert source['spec']['name']=='dyn621on' and source['spec']['manifest']==ORIGINAL
    assert source['spec']['job']==JOB and source['spec']['team']==TEAM
    assert source['decision_interval']==10 and source['hindsight'] is True and source['update_budget']==64
    for k in ('seed','checkpoint','raw_manifest','demo','code','driver','plan','expert_end','reconstruction'):
        assert p[k]==source[k],k
    assert p['seed']==621 and p['checkpoint']==BASE and p['plan']==PLAN and p['expert_end']==6475
    assert p['reconstruction']['previous']==BASE and p['reconstruction']['actual']==REBUILT and p['reconstruction']['tensors']==71
    assert '--seed=621' in p['args'] and clean(p['args'])==clean(source['args'])
    assert not p['external_agents'] and p['evaluation_only'] and p['update_budget']==0
    assert not any(meta['marks'][0]['counters'].values())
    assert meta['marks'][-1]['counters']['actor']==64 and meta['marks'][-1]['counters']['critic']==1280
    assert set(initial)=={'vla','critic','target','editor','encoder','temperature','noise_q'} and all(initial.values())
    assert len(initial['vla'])==20 and initial==meta['marks'][0]['params'],'训练前张量指纹不一致'
    return sha(pack(initial))
def score(row,ref):
    mode,s,i=row['mode'],row['seed'],row['i']
    assert (mode,s,i) in KEYS and row['e']==0 and row['version']==0
    assert all(row[k]==ref[k] for k in ('mode','seed','i','start','main')) and ref['version']==64
    assert not row['decisions'] and not ref['decisions']
    assert len(row['rows'])==row['n'] and 0<row['n']<=250 and (row['success'] or row['n']==250)
    assert [b['t'] for b in row['blocks']]==list(range(0,row['n'],5))
    for j,b in enumerate(row['blocks']):
        assert b['cmd']=='MAIN'
        if j<len(ref['blocks']):
            c=ref['blocks'][j]; assert (b['t'],b['key'],b['cmd'])==(c['t'],c['key'],c['cmd'])
        if mode=='vla':assert not b['scores'] and b['idx']==0
        else:
            assert len(b['scores'])==16 and all(math.isfinite(v) for v in b['scores'])
            assert max(range(16),key=b['scores'].__getitem__)==b['idx']
    for j,x in enumerate(row['rows'],1):
        assert x['step']==j and x['cmd']=='MAIN' and bool(x['terminal'])==(j==row['n'])
        assert x['reward']==float(x['closed'] and x['placed'])==float(row['success'] and j==row['n'])
        assert len(x['action'])==7 and all(math.isfinite(y) and abs(y)<=1 for y in x['action'])
    return int(row['success'])
def verify_archive(src,online=True):
    assert src.resolve()==src and not (src/'STOP').exists()
    done=read(src/'done.json')
    assert digest(src/'verified.zip')==done['archive']
    if online:
        assert done['state']['updates']==64 and digest(src/'weights.npz')==done['weights']
        with zipfile.ZipFile(src/'verified.zip') as z:
            result=json.loads(z.read('result.json'))
            assert result['state']==done['state'] and result['protocol']['weights']==done['weights']
            assert result['protocol']['spec']==read(src/'spec.json')
            assert len(result['after'])==120 and sorted((m['mode'],m['seed'],m['i']) for m in result['after'])==sorted(KEYS)
            meta=read(src/'weights.json')
            assert meta=={'protocol':result['protocol'],'marks':result['marks']}
            return done,meta
    assert done['updates']==64 and done['tests']==120 and digest(src/'lora.npz')==done['lora']
    return done,None
def guard():
    if time.time()>=END-50 or any((p/'STOP').exists() for p in (HERE,HERE/NAME,ONLINE,SRC)):
        raise InterruptedError("已到停止时间或存在停止标记，保留已完成轨迹")
def run(a,proc,task,p):
    from run1 import D,spec,write
    from cycle import episode,metrics
    from optimize import fingerprints
    assert D==HERE/NAME and spec['name']==NAME and spec['seed']==621
    guard()
    done,meta=verify_archive(SRC)
    assert done['archive']==spec['source_archive']
    a=a.cache_infer_params()
    assert int(a.actor_train_state.step)==0 and len(proc.replay_buffer)==6475
    beginning=fingerprints(a)
    identity=same_model(p,beginning,meta)
    write(D/'initial.json',dict(params=beginning,sha256=identity,source=done['archive'],counters=meta['marks'][0]['counters']))
    print("已核对完整初始模型指纹",identity,flush=True)
    before=[]; wins={'vla':0,'expo':0}; keys={}; starts={}
    with zipfile.ZipFile(SRC/'verified.zip') as z:
        for mode,key,i in KEYS:
            guard()
            d,_=episode(a,task,i,0,mode,key,None)
            suffix=f'{mode}-{key}-{i}.json'
            write(D/('before-'+suffix),d)
            ref=json.loads(z.read('after-'+suffix))
            wins[mode]+=score(d,ref)
            assert starts.setdefault(i,d['start'])==d['start']
            for b in d['blocks']:assert keys.setdefault((key,i,b['t']),b['key'])==b['key']
            m=metrics(d)
            assert m['calls']==m['put_steps']==m['close_steps']==0
            before.append(m)
            print('同机初评',len(before),mode,key,i,m['n'],int(m['success']),flush=True)
    assert len(before)==120 and fingerprints(a)==beginning and int(a.actor_train_state.step)==0
    assert len(proc.replay_buffer)==6475
    write(D/'before.json',before)
    result=dict(protocol=p,seed=621,before=before,updates=0,teacher_calls=0,score=wins,initial=identity,final=identity,
                initial_counters=meta['marks'][0]['counters'],source=done['archive'],reference=spec['source'],tests=len(before))
    write(D/'result.json',result)
    files=['spec.json','manifest.json','initial.json','plan.json','run1-init.json','before.json','result.json','egl.json']
    files+=[f'before-{m}-{s}-{i}.json' for m,s,i in KEYS]
    tmp=D/'verified.part'
    with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED) as z:
        for n in files:z.write(D/n,n)
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None and len(set(z.namelist()))==128
    assert not (D/'verified.zip').exists()
    tmp.rename(D/'verified.zip')
    write(D/'done.json',dict(manifest=spec['manifest'],archive=digest(D/'verified.zip'),source=done['archive'],initial=identity,
                                 tests=120,score=wins,updates=0,teacher_calls=0,finished=time.time()))
    print('初评已归档',wins,flush=True)
