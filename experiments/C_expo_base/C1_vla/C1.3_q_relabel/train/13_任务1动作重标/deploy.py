"""任务 1 独立离线分支，显式指定 seed、单分支、空闲 GPU。仅 stage 和 start 会写入远端。"""
from pathlib import Path
import base64,sys,os,time,io,json,re,zipfile,hashlib,concurrent.futures as ft
BASE=Path(__file__).resolve().parent
sys.path.append(str(BASE.parent/'demo'))
import transfer as wire
from transfer import invoke,query,sha,save,read,emit,PLAN
assert wire.CMD[4:7]==['__RSI_JOB_TEACHER__','--team','__RSI_TEAM_TEACHER__']
ROOT='/trisol/output/rsi-guide-single-1221/qstudy1229v2'
BASEDIR=BASE/'bundle'
def args(name):
    m=re.fullmatch(r'q(62[1-9]|63[0-5])([abdu])',name)
    assert m,name
    return int(m[1]),m[2].upper()
def artifact():
    f=BASEDIR/'manifest.json'
    entries=read(f)
    assert set(entries)=={'lease.py','study.py','engine.py','plan.json','run1.py','cycle.py','optimize.py','rules.py','dispatch.py'}
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for n,h in entries.items():
            raw=(BASEDIR/n).read_bytes()
            assert sha(raw)==h
            if n.endswith('.py'):compile(raw,n,'exec')
            z.writestr(n,raw)
        z.writestr('manifest.json',f.read_bytes())
    return b.getvalue()
def stat(verb='status',*a):
    assert verb in ('status','start')
    if verb=='start':
        seed,arm,gpu=a
        assert args(f'q{seed}{arm.lower()}')==(int(seed),arm) and int(gpu) in (0,1,2)
    else:assert not a
    manifest=sha((BASEDIR/'manifest.json').read_bytes())
    reply=query(ROOT+'/lease.py',manifest,verb,*map(str,a))
    row=json.loads(next(line[5:] for line in reply.splitlines() if line.startswith('RSIQ ')))
    if verb=='start':
        s=row['spec']
        assert (s['seed'],s['arm'],s['gpu'],s['manifest'])==(int(seed),arm,int(gpu),manifest)
    return row
def stage():
    b=artifact()
    code=f"""import os,sys,tty,hashlib,io,zipfile,base64
from pathlib import Path
os.umask(0o077)
root=Path({ROOT!r})
root.mkdir(parents=True,exist_ok=True)
assert not root.is_symlink()
tty.setraw(0)
print('RSIREADY',flush=True)
data=bytearray()
n={(len(b)+2)//3*4}
while len(data)<n:
    part=os.read(0,min(n-len(data),65536))
    if not part:raise EOFError()
    data.extend(part)
raw=base64.b64decode(data,validate=True)
assert hashlib.sha256(raw).hexdigest()=={sha(b)!r}
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    for k in z.namelist():
        assert Path(k).name==k
        p=root/k
        assert not p.is_symlink()
        if p.exists():assert p.read_bytes()==z.read(k)
    for k in z.namelist():
        p=root/k
        if not p.exists():
            with p.open('xb') as fp:fp.write(z.read(k))
        assert p.read_bytes()==z.read(k)
print('RSIDONE',{sha(b)!r},flush=True)"""
    assert sha(b).encode() in invoke(code,b)
    return stat()
def fetch(name,filename,offset=0,length=-1):
    args(name)
    assert re.fullmatch(r'(done|spec|trained|inputs|calibration)\.json|lora\.npz|verified\.zip|run1\.log',filename)
    code=f"""import base64,hashlib
with open({(ROOT+'/'+name+'/'+filename)!r},'rb') as f:
    f.seek({offset})
    b=f.read({length})
print('RSIDATA',hashlib.sha256(b).hexdigest(),base64.b64encode(b).decode(),'RSIDONE')"""
    r=invoke(code)
    h,b=r.split(b'RSIDATA ',1)[1].split(b' ',1)
    raw=base64.b64decode(b.split(b' RSIDONE')[0],validate=True)
    assert sha(raw).encode()==h
    return raw
def receive(name,filename,expected):
    args(name)
    assert filename in ('lora.npz','verified.zip') and re.fullmatch('[a-f0-9]{64}',expected)
    dest=BASE/'runs'/name/filename
    if dest.exists():
        with dest.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==expected
        return
    info=query('-c',f"import os;print('BYTES',os.stat({(ROOT+'/'+name+'/'+filename)!r}).st_size)")
    size=int(info.split('BYTES ')[1].split()[0])
    assert 0<size<750*1024*1024
    block=4*1024*1024
    path=dest.with_suffix(dest.suffix+'.download')
    if path.exists():assert path.stat().st_size%block==0 or path.stat().st_size==size
    offset=path.stat().st_size if path.exists() else 0
    def part(start):
        for i in range(5):
            try:
                chunk=fetch(name,filename,start,block)
                assert len(chunk)==min(size-start,block)
                return chunk
            except Exception:
                if i>=4:raise
                time.sleep(2+i)
    with path.open('ab') as fp,ft.ThreadPoolExecutor(2) as pool:
        for i,b in enumerate(pool.map(part,range(offset,size,block))):
            fp.write(b)
            fp.flush()
    with path.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==expected
    if filename=='verified.zip':
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None and sha(z.read('plan.json'))==PLAN
            result=json.loads(z.read('result.json'))
            assert (result['seed'],result['arm'])==args(name) and result['updates']==64 and len(result['test'])==120
    path.rename(dest)
def verify(name):
    seed,arm=args(name)
    out=BASE/'runs'/name
    done=read(out/'done.json')
    for n,t in (('archive','verified.zip'),('lora','lora.npz')):
        with (out/t).open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==done[n]
    with zipfile.ZipFile(out/'verified.zip') as z:
        assert z.testzip() is None and sha(z.read('plan.json'))==PLAN
        assert len(set(z.namelist()))==len(z.namelist())
        get=lambda k:json.loads(z.read(k+'.json'))
        spec=get('spec')
        assert spec['name']==name and spec['seed']==seed and spec['arm']==arm
        assert spec['manifest']==sha((BASEDIR/'manifest.json').read_bytes())
        result=get('result')
        assert result['lora']==done['lora'] and result['recipe_hash']==spec['manifest']
        assert result['seed']==seed and result['arm']==arm and result['initial_step']==64
        assert result['plan_hash']==sha(z.read('schedule.json')) and result['bank_hash']==sha(z.read('bank.json'))
        assert result['updates']==done['updates']==64 and len(result['test'])==done['tests']==120
        assert all(get(f'offline-{i:02d}')['step']==i for i in range(1,65))
        assert result['online_weight']==(0. if arm=='A' else .25) and result['aux_weight']==.25
        assert result['replacement_steps']==(result['gate_exposures']*5 if arm in ('D','U') else 0)
        assert {(v['mode'],v['seed'],v['i']) for v in result['test']}=={(m,s,i) for m in ('expo','vla') for s in (812701,812702) for i in range(20,50)}
        for x in result['test']:
            d=get(f"eval-{x['mode']}-{x['seed']}-{x['i']}")
            assert all(x[k]==d[k] for k in ('mode','e','version','seed','i','n','start','success'))
            assert d['version']==64 and d['e']==0 and not x['calls'] and not d['decisions']
            assert d['n']==len(d['rows']) and d['rows'][-1]['reward']==int(d['success'])
            assert all(r['cmd']=='MAIN' for r in d['rows'])
            assert x['keys']==[r['key'] for r in d['blocks']]
            assert all(len(r['scores'])==(16 if d['mode']=='expo' else 0) for r in d['blocks'])
        assert {m:sum(x['success'] for x in result['test'] if x['mode']==m) for m in ('expo','vla')}==done['score']
        save(out/'result.json',z.read('result.json'))
        save(out/'checked.json',done)
    return result
def collect(name):
    args(name)
    out=BASE/'runs'/name
    out.mkdir(parents=True,exist_ok=True)
    if not (out/'done.json').exists():save(out/'done.json',fetch(name,'done.json'))
    done=read(out/'done.json')
    receive(name,'verified.zip',done['archive'])
    receive(name,'lora.npz',done['lora'])
    verify(name)
    emit(event='离线更新与撤教师两路终测已核验',name=name,**done)
def compare(seed):
    import importlib.util
    if importlib.util.find_spec('numpy') is None:
        py=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3'
        assert py.is_file() and str(py)!=sys.executable
        os.execv(str(py),[str(py),'-B',str(BASE/'deploy.py'),'compare',str(seed)])
    from study import paired
    s=int(seed); data={}
    for arm in ('A','B','D','U'):
        name=f'q{s}{arm.lower()}'
        if arm=='U' and not (BASE/'runs'/name/'checked.json').exists():continue
        data[arm]=verify(name)
    report=paired(data)
    save(BASE/'runs'/f"paired-{seed}-{''.join(data)}.json",report)
    return report
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['stage']:result=stage()
    elif a==['status'] or len(a)==4 and a[0]=='start':result=stat(*a)
    elif len(a)==2 and a[0]=='collect':collect(a[1]);sys.exit(0)
    elif len(a)==2 and a[0]=='compare':result=compare(a[1])
    elif len(a)==2 and a[0]=='log':
        args(a[1]);result=fetch(a[1],'run1.log')[-2000:].decode(errors='replace')
    else:raise SystemExit("用法 deploy.py stage | status | start SEED ARM GPU | collect q621a | log q621a | compare SEED")
    print(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2))
