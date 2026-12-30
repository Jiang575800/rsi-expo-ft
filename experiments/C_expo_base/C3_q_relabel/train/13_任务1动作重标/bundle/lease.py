"""专用于本夜 BSA 作业的离线对照。每次仅允许启动一个指定分支，原在线组优先。"""
import os,sys,time,json,hashlib,re,fcntl,subprocess as sp,shutil
from pathlib import Path
os.umask(0o077)
D=Path(__file__).resolve().parent
assert D==Path('/trisol/output/rsi-guide-single-1221/qstudy1229v2')
OLD=D.parent/'night1229demov2'
B=Path('/trisol/output/rsi-task2-sol-1209/runtime')
JOB='__RSI_JOB_TEACHER__'
TEAM='__RSI_TEAM_TEACHER__'
END=1798588800
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def put(p,b):
    assert not p.is_symlink()
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as f:f.write(b)
def gpu():
    rows=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu,pci.bus_id','--format=csv,noheader,nounits'],text=True).splitlines()
    g=[line.split(', ') for line in rows]
    assert len(g)==3 and len({x[1] for x in g})==3
    return sorted(g,key=lambda a:a[4])
def progress(d):
    spec=read(d/'spec.json')
    pid=int((d/'run1.pid').read_text()) if (d/'run1.pid').exists() else 0
    try:live=bool(pid and b'run1.py' in Path(f'/proc/{pid}/cmdline').read_bytes())
    except FileNotFoundError:live=False
    ret=dict(pid=pid,live=live,spec=spec,calibrated=(d/'calibration.json').exists(),
             scored=(d/'bank.json').exists(),updates=len(list(d.glob('offline-*.json'))),test=len(list(d.glob('eval-*.json'))),
             trained=(d/'trained.json').exists(),done=(d/'done.json').exists())
    if (d/'inputs.json').exists():ret['inputs']=read(d/'inputs.json')
    if ret['done']:
        final=read(d/'done.json')
        assert final['updates']==64 and ret['test']==final['tests']==120
        ret.update(final)
    elif not live:
        ret['failed']=True
        if (d/'run1.log').exists():ret['last']=(d/'run1.log').read_text(errors='replace')[-650:]
    return ret
def check():
    assert sha(D/'manifest.json')==sys.argv[1]
    manifest=read(D/'manifest.json')
    assert set(manifest)=={'lease.py','study.py','engine.py','plan.json','run1.py','cycle.py','optimize.py','rules.py','dispatch.py'}
    for k,h in manifest.items():assert sha(D/k)==h
    return manifest
def windows(src):
    rows=[]
    for z in sorted(src.glob('qsuccess-*.npz')):
        e=int(z.stem.split('-')[1])
        d=read(src/f'train-{e:02d}.json')
        assert d['e']==e and d['success'] and d['mode']=='train' and d['i']<14 and d['n']>=10
        rows.append((d['i'],1+(d['n']-10)//5))
    return dict(episodes=len(rows),layouts=len(set(k for k,n in rows)),windows=sum(n for k,n in rows))
def status():
    return dict(now=time.time(),devices=gpu(),disk_GiB=shutil.disk_usage(D).free//2**30,
                support={p.parent.name:len(list(p.parent.glob('qsuccess-*.npz'))) for p in OLD.glob('dyn*on/done.json')},
                samples={p.parent.name:windows(p.parent) for p in OLD.glob('dyn*on/done.json')},
                stop=(D/'STOP').exists() or (OLD/'STOP').exists(),
                arms={p.parent.name:progress(p.parent) for p in D.glob('q*/spec.json')})
def start(seed,arm,idx):
    assert 621<=seed<=635 and arm in ('A','B','D','U') and idx in (0,1,2)
    name='q'+str(seed)+arm.lower()
    d=D/name
    if (d/'run1.pid').is_file():return progress(d)
    assert d.resolve()==d and time.time()<END-3000
    src=OLD/f'dyn{seed}on'
    assert not any((p/'STOP').exists() for p in (D,OLD,src,d))
    assert (OLD/'dyn622off/run1.pid').exists()
    assert (src/'done.json').exists() and windows(src)['windows']>=2
    done=read(src/'done.json')
    assert done['state']['updates']==64 and sha(src/'verified.zip')==done['archive']
    assert sha(src/'weights.npz')==done['weights']
    assert shutil.disk_usage(D).free>5*2**30
    assert (OLD/f'gpu{idx}.lock').is_file()
    with (OLD/f'gpu{idx}.lock').open('r+b') as slot,(D/f'{name}.lock').open('a') as run:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(run,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (d/'run1.pid').is_file():return progress(d)
        lanes=[(read(f),f.parent) for f in OLD.glob('dyn*/spec.json') if read(f)['gpu']==idx]
        prev=max(lanes,key=lambda p:p[0]["started"])[1]
        assert (prev/'done.json').is_file() and (prev/'NEXT').is_file()
        assert not Path('/proc/'+(prev/'run1.pid').read_text().strip()).exists()
        device=gpu()[idx]
        assert int(device[2])<1024,device
        assert not sp.check_output(['nvidia-smi','-i',device[1],'--query-compute-apps=pid','--format=csv,noheader']).strip()
        d.mkdir(exist_ok=True)
        assert not (d/'run1.log').exists()
        for k,h in check().items():
            put(d/k,(D/k).read_bytes());assert sha(d/k)==h
        put(d/'manifest.json',(D/'manifest.json').read_bytes())
        spec=dict(job=JOB,team=TEAM,name=name,seed=seed,arm=arm,on=True,gpu=idx,uuid=device[1],started=time.time(),
                  manifest=sys.argv[1],source=src.name,deadline=END)
        if (d/'spec.json').exists():
            prev=read(d/'spec.json')
            spec['started']=prev['started']
            assert spec==prev
        put(d/'spec.json',json.dumps(spec,sort_keys=True).encode())
        env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(idx),MUJOCO_EGL_DEVICE_ID=str(idx),EXPO_FSDP_DEVICES='1',
            PATH=str(B/'env/bin')+':'+os.environ['PATH'],LD_LIBRARY_PATH=str(B/'egl/lib')+':'+os.getenv('LD_LIBRARY_PATH',''),
            __EGL_VENDOR_LIBRARY_FILENAMES=str(B/'nvidia-user/10_nvidia.json'),PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',JAX_PLATFORMS='cuda',
            XLA_PYTHON_CLIENT_PREALLOCATE='false',JAX_ENABLE_COMPILATION_CACHE='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
            PYTHONDONTWRITEBYTECODE='1',GUIDE_ROOT=str(D.parent),GUIDE_OUTPUT=str(d),RSI_RENDER_REPORT=str(d/'egl.json'),WANDB_MODE='disabled',WANDB_DISABLED='true',
            XLA_FLAGS='--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true')
        with (d/'run1.log').open('xb') as log:
            p=sp.Popen([str(B/'env/bin/python'),'-B','-u','run1.py'],stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,
                       cwd=d,env=env,start_new_session=True,pass_fds=(slot.fileno(),run.fileno()))
            put(d/'run1.pid',str(p.pid).encode())
        return progress(d)
if __name__=='__main__':
    check()
    if sys.argv[2:] == ['status']:r=status()
    elif len(sys.argv)==6 and sys.argv[2]=='start':r=start(int(sys.argv[3]),sys.argv[4],int(sys.argv[5]))
    else:raise ValueError("仅 status 或 start SEED ARM GPU")
    print('RSIQ',json.dumps(r),flush=True)
