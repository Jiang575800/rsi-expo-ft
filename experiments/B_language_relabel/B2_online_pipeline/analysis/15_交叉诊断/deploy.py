"""本地组装与后续显式提交。没有参数时只显示用法。"""
from swap_proof import *
import base64,io,re
LOCAL=Path(__file__).resolve().parent
BUNDLE=LOCAL/'bundle'
OUT=LOCAL/'runs'
DEMO=LOCAL.parent/'demo/runs/dyn622on'
sys.path.append(str(LOCAL.parent/'demo'))
import transfer as wire
assert wire.CMD[4:7]==[JOB,'--team',TEAM]
def artifact():
    b=io.BytesIO()
    m=read(BUNDLE/'manifest.json')
    assert set(m)=={'run1.py','cycle.py','optimize.py','dispatch.py','rules.py','lease.py','swap_proof.py','swap_restore.py','plan.json','keys.json'}
    with zipfile.ZipFile(b,'w') as z:
        for n,h in m.items():
            v=(BUNDLE/n).read_bytes()
            assert sha(v)==h and Path(n).name==n
            if n.endswith('.py'):compile(v,n,'exec')
            z.writestr(zipfile.ZipInfo(n),v,compress_type=8)
        z.writestr(zipfile.ZipInfo('manifest.json'),(BUNDLE/'manifest.json').read_bytes(),compress_type=8)
    return b.getvalue()
def request(op,*params):
    assert op in ('status','start')
    if op=='start':assert len(params)==1 and str(params[0]) in ('0','1','2')
    else:assert not params
    token=digest(BUNDLE/'manifest.json')
    out=wire.query(str(HERE/'lease.py'),token,op,*map(str,params))
    reply=json.loads(next(l.split('RSISWAP ',1)[1] for l in out.splitlines() if l.startswith('RSISWAP ')))
    if op=='start':
        s=reply['spec']
        assert (s['job'],s['team'],s['seed'],s['name'],s['gpu'],s['manifest'])==(JOB,TEAM,622,name(int(params[0])),int(params[0]),token)
    return reply
def stage():
    b=artifact()
    code=f"""import os,sys,tty,io,hashlib,base64,zipfile
from pathlib import Path
os.umask(0o077)
r=Path({str(HERE)!r})
assert r.resolve()==r
r.mkdir(exist_ok=True)
tty.setraw(0)
print('RSIREADY',flush=True)
raw=bytearray()
n={(len(b)+2)//3*4}
while len(raw)<n:
    x=os.read(0,min(65536,n-len(raw)))
    if not x:raise EOFError()
    raw.extend(x)
v=base64.b64decode(raw,validate=True)
assert hashlib.sha256(v).hexdigest()=={sha(b)!r}
with zipfile.ZipFile(io.BytesIO(v)) as z:
    for k in z.namelist():
        p=r/k
        assert Path(k).name==k and not p.is_symlink()
        if p.exists():assert p.read_bytes()==z.read(k)
    for k in z.namelist():
        p=r/k
        if not p.exists():
            with p.open('xb') as f:f.write(z.read(k))
        assert p.read_bytes()==z.read(k)
print('RSIDONE',{sha(b)!r},flush=True)"""
    assert sha(b).encode() in wire.invoke(code,b)
    return request('status')
def fetch(idx,filename,offset=0,length=-1):
    assert idx in PREV
    assert filename in ('done.json','verified.zip','run1.log')
    code=f"""import base64,hashlib
with open({str(HERE/name(idx)/filename)!r},'rb') as f:
    f.seek({offset})
    b=f.read({length})
print('RSIDATA',hashlib.sha256(b).hexdigest(),base64.b64encode(b).decode(),'RSIDONE')"""
    r=wire.invoke(code)
    h,b=r.split(b'RSIDATA ',1)[1].split(b' ',1)
    raw=base64.b64decode(b.split(b' RSIDONE')[0],validate=True)
    assert sha(raw).encode()==h
    return raw
def collect(idx):
    status=request('status')['runs'][name(idx)]
    assert status.get('done'),'该卡尚未归档'
    folder=OUT/name(idx)
    folder.mkdir(parents=True,exist_ok=True)
    wire.save(folder/'done.json',fetch(idx,'done.json'))
    done=read(folder/'done.json')
    assert done['archive']==status['archive'] and done['source']==ARCHIVE
    target=folder/'verified.zip'
    if not target.exists():
        parts=[];block=4*1024**2
        for i in range(32):
            p=folder/f'part-{i:02d}.bin'
            if not p.exists():wire.save(p,fetch(idx,'verified.zip',i*block,block))
            parts.append(p.read_bytes())
            if len(parts[-1])<block:break
        data=b''.join(parts)
        assert sha(data)==done['archive']
        wire.save(target,data)
    return verify(idx)
def verify(idx,refs=None):
    folder=OUT/name(idx)
    done=read(folder/'done.json')
    assert digest(folder/'verified.zip')==done['archive'] and done['manifest']==digest(BUNDLE/'manifest.json')
    assert done['updates']==done['teacher_calls']==0 and done['source']==ARCHIVE and done['seed']==622
    keys=read(BUNDLE/'keys.json')
    meta,table=refs or reference(DEMO,keys,verify_weights=False)
    with zipfile.ZipFile(folder/'verified.zip') as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
        get=lambda k:json.loads(z.read(k+'.json'))
        assert sha(z.read('plan.json'))==PLAN and sha(z.read('manifest.json'))==done['manifest']
        spec=get('spec');p=get('run1-init');result=get('result')
        assert spec['gpu']==idx and spec['name']==name(idx) and spec['seed']==622
        assert spec['job']==JOB and spec['team']==TEAM and spec['manifest']==done['manifest'] and spec['deadline']==END
        assert spec['source_archive']==ARCHIVE and spec['source_weights']==WEIGHTS and spec['source']==SRC.name
        assert spec['layouts']==SHARDS[idx] and spec['action_seeds']==list(SEEDS)
        assert spec['previous']['name']==PREV[idx] and spec['previous']['exited'][-1]==PREV[idx]
        prior=LOCAL.parent/'qstudy/runs'/PREV[idx]/'checked.json'
        if prior.exists():assert read(prior)['archive']==spec['previous']['archive']
        assert result['protocol']==p and p['spec']==spec and p['gpu']==idx
        assert result['updates']==result['teacher_calls']==0 and result['reference']==BASELINES
        assert result['source']==ARCHIVE and result['weights']==WEIGHTS and result['seed']==622
        models=get('models')
        assert models['params']==expected(meta) and models['reference']==BASELINES
        assert models['sha256']==result['initial']==result['final']==short_signature(models['params'])
        assert same_model(p,models['params']['V0N0'],meta)==models['sha256']['V0N0']
        plan=schedule(idx);rows=result['test']
        assert len(rows)<=len(plan) and len(rows)==done['tests']
        assert not rows or 'egl.json' in z.namelist()
        assert set(n for n in z.namelist() if n.startswith('eval-'))=={f'eval-{s}-{i}-{m}.json' for s,i,m in plan[:len(rows)]}
        for j,row in enumerate(rows):
            s,i,m=plan[j]
            d=get(f'eval-{s}-{i}-{m}')
            assert d['mix']==m and d['param_hash']==models['sha256'][m]
            assert d['actor_source_step']==(64 if m=='V64N0' else 0)
            assert d['non_vla_source_step']==(64 if m=='V0N64' else 0)
            assert d['offline_updates']==d['teacher_calls']==0
            assert row==dict(verify_episode(d,'expo',s,i,0,keys,table[s,i]),mix=m,elapsed=d['elapsed'])
        summary=summarize(rows,idx,table)
        assert summary==result['summary'] and all(summary[k]==done[k] for k in ('complete','expected','tests','pairs','by_seed','wins'))
        assert result['reason']==done['reason'] and summary['complete']==(not result['reason'])
        wire.save(folder/'result.json',z.read('result.json'))
        receipt=dict(archive=done['archive'],source=ARCHIVE,manifest=done['manifest'],previous=spec['previous'],gpu=idx,
                     reason=done['reason'],tests=len(rows),complete=summary['complete'],pairs=summary['pairs'],wins=summary['wins'])
        wire.save(folder/'checked.json',receipt)
        return receipt
def analyze(pairs):
    # 四种参数组合仅在全部观测到的键上比较。分别报告选路组件与策略变化，相同布局的两次动作复测成簇。
    assert len({(r['seed'],r['i']) for r in pairs})==len(pairs)
    cells=[r['score'] for r in pairs]
    diffs={}
    for a,b in [('V64N64','V0N0'),('V0N64','V0N0'),('V64N0','V0N0'),('V64N64','V0N64'),('V64N64','V64N0')]:
        delta=[v[a]-v[b] for v in cells]
        diffs[f'{a}-{b}']=dict(gain=delta.count(1),loss=delta.count(-1),pp=100*sum(delta)/len(delta) if delta else None)
    joint=[v['V64N64']-v['V0N64']-v['V64N0']+v['V0N0'] for v in cells]
    return dict(layouts=len(set(r['i'] for r in pairs)),pairs=len(pairs),wins={m:sum(d[m] for d in cells) for m in LABELS},
                effects=diffs,interaction_pp=100*sum(joint)/len(joint) if joint else None)
def compare():
    refs=reference(DEMO,read(BUNDLE/'keys.json'),verify_weights=False)
    shards={};pairs=[];unpaired=[]
    for idx in (0,2,1):
        folder=OUT/name(idx)
        if not (folder/'verified.zip').is_file():continue
        shards[name(idx)]=verify(idx,refs)
        summary=read(folder/'result.json')['summary']
        pairs.extend(summary['matched']);unpaired.extend(summary['unpaired'])
    pairs.sort(key=lambda d:(d['seed'],d['i']))
    keys={(p['seed'],p['i']) for p in pairs}
    complete=len(keys)==60 and all(v['complete'] for v in shards.values())
    assert not complete or (not unpaired and keys==set(KEYS) and len(shards)==3)
    result=dict(seed=622,source=ARCHIVE,manifest=digest(BUNDLE/'manifest.json'),reference_all_60=BASELINES,
            complete=complete,expected_pairs=60,missing=[k for k in KEYS if k not in keys],paired_only=analyze(pairs),
            by_seed={str(s):analyze([r for r in pairs if r['seed']==s]) for s in SEEDS},
            unpaired=unpaired,shards=shards,matched=pairs)
    if shards:wire.save(OUT/('comparison-'+''.join(sorted(k[-1] for k in shards))+'.json'),result)
    return {k:v for k,v in result.items() if k not in ('matched','shards')}
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['stage']:r=stage()
    elif a==['status']:r=request('status')
    elif a==['compare']:r=compare()
    elif len(a)==2 and a[1] in ('0','1','2') and a[0] in ('start','log','collect','verify'):
        idx=int(a[1])
        if a[0]=='start':r=request('start',idx)
        elif a[0]=='log':r=fetch(idx,'run1.log')[-2400:].decode(errors='replace')
        elif a[0]=='collect':r=collect(idx)
        else:r=verify(idx)
    else:raise SystemExit('用法 deploy.py stage | status | start GPU | log GPU | collect GPU | verify GPU | compare')
    print(json.dumps(r,ensure_ascii=False,indent=2))
