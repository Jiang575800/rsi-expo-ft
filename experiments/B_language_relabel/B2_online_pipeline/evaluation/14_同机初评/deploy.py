"""本地组装与后续显式提交。没有参数时只显示用法。"""
from proof import *
import base64,io,re
LOCAL=Path(__file__).resolve().parent
BUNDLE=LOCAL/'bundle'
OUT=LOCAL/'runs'/NAME
sys.path.append(str(LOCAL.parent/'demo'))
import transfer as wire
assert wire.CMD[4:7]==[JOB,'--team',TEAM]
def artifact():
    b=io.BytesIO()
    m=read(BUNDLE/'manifest.json')
    assert set(m)=={'run1.py','cycle.py','optimize.py','dispatch.py','rules.py','lease.py','proof.py','plan.json'}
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
    reply=json.loads(next(l.split('RSI621 ',1)[1] for l in out.splitlines() if l.startswith('RSI621 ')))
    if op=='start':
        s=reply['spec']
        assert (s['job'],s['team'],s['seed'],s['name'],s['gpu'],s['manifest'])==(JOB,TEAM,621,NAME,int(params[0]),token)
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
def fetch(name,offset=0,length=-1):
    assert name in ('done.json','verified.zip','run1.log')
    code=f"""import base64,hashlib
with open({str(HERE/NAME/name)!r},'rb') as f:
    f.seek({offset})
    b=f.read({length})
print('RSIDATA',hashlib.sha256(b).hexdigest(),base64.b64encode(b).decode(),'RSIDONE')"""
    r=wire.invoke(code)
    h,b=r.split(b'RSIDATA ',1)[1].split(b' ',1)
    raw=base64.b64decode(b.split(b' RSIDONE')[0],validate=True)
    assert sha(raw).encode()==h
    return raw
def collect():
    status=request('status')
    assert status['done'] and status['tests']==120
    OUT.mkdir(parents=True,exist_ok=True)
    wire.save(OUT/'done.json',fetch('done.json'))
    done=read(OUT/'done.json')
    assert done['archive']==status['archive']
    archive=OUT/'verified.zip'
    if not archive.exists():
        block=4*1024**2; parts=[]
        for i in range(32):
            path=OUT/f'received-{i:03d}.part'
            if not path.exists():wire.save(path,fetch('verified.zip',i*block,block))
            parts.append(path.read_bytes())
            if len(parts[-1])<block:break
        data=b''.join(parts)
        assert sha(data)==done['archive']
        wire.save(archive,data)
    return verify()
def verify():
    done=read(OUT/'done.json')
    source=LOCAL.parent/'demo/runs/dyn621on'
    ref=read(source/'done.json')
    assert ref['archive']==done['source']==digest(source/'verified.zip')
    assert digest(OUT/'verified.zip')==done['archive'] and done['tests']==120
    with zipfile.ZipFile(OUT/'verified.zip') as z,zipfile.ZipFile(source/'verified.zip') as prior:
        get=lambda n:json.loads(z.read(n+'.json'))
        assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())==128
        assert sha(z.read('manifest.json'))==done['manifest']==digest(BUNDLE/'manifest.json')
        assert sha(z.read('plan.json'))==PLAN
        r=get('result')
        s=get('spec')
        assert s['job']==JOB and s['team']==TEAM and s['name']==NAME and s['manifest']==done['manifest'] and s['source_archive']==ref['archive']
        assert r['seed']==621 and r['tests']==120 and r['source']==ref['archive']
        assert r['updates']==done['updates']==r['teacher_calls']==done['teacher_calls']==0
        original=json.loads(prior.read('result.json'))
        meta={k:original[k] for k in ('marks','protocol')}
        assert meta['protocol']['weights']==ref['weights']
        assert r['protocol']==get('run1-init') and r['protocol']['spec']==s
        assert same_model(r['protocol'],get('initial')['params'],meta)==get('initial')['sha256']==r['initial']==r['final']==done['initial']
        assert get('initial')['source']==ref['archive']
        assert get('before')==r['before'] and [(m['mode'],m['seed'],m['i']) for m in r['before']]==KEYS
        paired={m:dict(before=0,after=0,gain=0,loss=0) for m in ('vla','expo')}
        for m,(mode,key,i) in zip(r['before'],KEYS):
            d=get(f'before-{mode}-{key}-{i}')
            refrow=json.loads(prior.read(f'after-{mode}-{key}-{i}.json'))
            a=score(d,refrow); b=int(refrow['success'])
            assert all(m[k]==d[k] for k in ('mode','i','seed','success','n','start','version')) and m['calls']==0
            v=paired[mode]
            v['before']+=a;v['after']+=b;v['gain']+=int(b>a);v['loss']+=int(a>b)
        assert {m:v['before'] for m,v in paired.items()}==r['score']==done['score']
        wire.save(OUT/'result.json',z.read('result.json'))
        wire.save(OUT/'before.json',z.read('before.json'))
        result=dict(paired=paired,archive=done['archive'],initial=done['initial'],source=done['source'])
        wire.save(OUT/'checked.json',result)
        return result
def compare():
    root=LOCAL.parent/'demo/runs'
    paths=[root/f'dyn{s}on'/'weights.json' for s in (621,622)]
    if any(not p.exists() for p in paths):return dict(已核验=False,尚缺=[str(p) for p in paths if not p.exists()])
    a,b=(read(p) for p in paths)
    for p,s in ((a,621),(b,622)):
        assert p['protocol']['seed']==s and p['protocol']['spec']['manifest']==ORIGINAL and p['protocol']['spec']['job']==JOB
        assert p['protocol']['checkpoint']==BASE and not any(p['marks'][0]['counters'].values())
    diffs={}
    for g,c in a['marks'][0]['params'].items():
        other=b['marks'][0]['params'][g]
        assert set(c)==set(other)
        diffs[g]=sum(c[k]!=other[k] for k in c)
    return dict(已核验=True,不同张量数=diffs,初始参数全相同=not any(diffs.values()))
if __name__=='__main__':
    argv=sys.argv[1:]
    if argv==['stage']:res=stage()
    elif argv==['status'] or (len(argv)==2 and argv[0]=='start'):res=request(*argv)
    elif argv==['log']:res=fetch('run1.log')[-2400:].decode(errors='replace')
    elif argv==['collect']:res=collect()
    elif argv==['verify']:res=verify()
    elif argv==['compare']:res=compare()
    else:raise SystemExit('用法 deploy.py stage | status | start GPU | log | collect | verify | compare')
    print(json.dumps(res,ensure_ascii=False,indent=2))
