"""BSA 的每卡独立锁、设备检查、进度和追加配对。仅修改本次运行目录。"""
import os,sys,time,json,hashlib,re,fcntl,subprocess as sp,shutil
from pathlib import Path
os.umask(0o077)
D=Path(__file__).resolve().parent
assert D==Path('/trisol/output/rsi-guide-single-1221/night1229demov2')
B=Path('/trisol/output/rsi-task2-sol-1209/runtime')
PROOF=D.parent/'rl1229three/reconstruction.json'
JOB='__RSI_JOB_TEACHER__'
TEAM='__RSI_TEAM_TEACHER__'
END=1798588800
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,b):
    if p.exists():assert p.read_bytes()==b,p
    else:
        with p.open('xb') as f:f.write(b)
def gpu():
    rows=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu,pci.bus_id','--format=csv,noheader,nounits'],text=True).splitlines()
    g=[line.split(', ') for line in rows]
    assert len(g)==3 and len({x[1] for x in g})==3
    # CUDA_DEVICE_ORDER=PCI_BUS_ID，使用容器内排序，不把宿主机编号当作 CUDA 可见序号。
    return sorted(g,key=lambda a:a[4])
def progress(d):
    spec=read(d/'spec.json')
    pid=int((d/'run1.pid').read_text()) if (d/'run1.pid').exists() else 0
    try:live=bool(pid and b'run1.py' in Path(f'/proc/{pid}/cmdline').read_bytes())
    except FileNotFoundError:live=False
    def count(pat):return len(list(d.glob(pat)))
    ret=dict(pid=pid,live=live,spec=spec,init=(d/'run1-init.json').exists(),before=count('before-*.json'),train=count('train-*.json'),
             updates=count('update-*.json'),guide=count('answer-g*.json'),hindsight=count('answer-r*.json'),after=count('after-*.json'),
             trained=(d/'weights.json').exists(),done=(d/'done.json').exists(),next=(d/'NEXT').exists(),extra=count('extra-*.json')-int((d/'extra-end.json').exists()))
    if ret['init']:
        r=read(d/'run1-init.json')
        assert r['spec']==spec and r['expert_end']==6475 and r['decision_interval']==10 and r['hindsight']==spec['on'] and r['update_budget']==64
        assert r['checkpoint']=='654daa75ecf87cefef88bac3cc14864d66e8771a9357c8dc736cd5cbdfef8775'
    if ret['done']:
        r=read(d/'done.json')
        assert r['state']['updates']==64 and ret['after']==120
        ret.update(finished=r['finished'],archive=r['archive'],weights=r['weights'])
    if not live and not ret['done']:ret['failed']=True
    return ret
def check():
    manifest=read(D/'manifest.json')
    assert set(manifest)=={'lease.py','plan.json','run1.py','cycle.py','optimize.py','wire.py','rules.py','dispatch.py'}
    for k,h in manifest.items():assert sha(D/k)==h,k
    assert sha(D/'manifest.json')==sys.argv[1]
    return manifest
def status():
    devices=gpu()
    return dict(now=time.time(),devices=devices,disk_GiB=shutil.disk_usage(D).free//2**30,ready=PROOF.is_file() and (B/'env/bin/python').is_file() and (D.parent/'v1/rsi_single.py').is_file(),
                stop=(D/'STOP').exists(),arms={p.parent.name:progress(p.parent) for p in D.glob('dyn*/spec.json')})
def start(name,idx):
    assert time.time()<END and not (D/'STOP').exists()
    m=re.fullmatch(r'dyn(62[1-9]|63[0-5])(on|off)',name)
    assert m and idx in (0,1,2)
    d=D/name
    assert not d.is_symlink()
    if (d/'run1.pid').exists():return progress(d)
    assert PROOF.is_file() and read(PROOF)['tensors']==71
    assert (B/'env/bin/python').is_file() and (D.parent/'v1/rsi_single.py').is_file()
    assert shutil.disk_usage(D).free>3*2**30
    lock=(D/f'gpu{idx}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    device=gpu()[idx]
    assert int(device[2])<1024,device
    d.mkdir(exist_ok=True)
    assert not (d/'STOP').exists() and not (d/'run1.log').exists()
    for k,h in check().items():
        put(d/k,(D/k).read_bytes());assert sha(d/k)==h
    put(d/'manifest.json',(D/'manifest.json').read_bytes())
    spec=dict(job=JOB,team=TEAM,name=name,seed=int(m[1]),on=m[2]=='on',gpu=idx,uuid=device[1],started=time.time(),manifest=sys.argv[1],
              initial='w1/dyn10task11229' if m[1]=='621' else ('本组独立初评' if m[2]=='on' else 'dyn'+m[1]+'on'),deadline=END)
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
                   cwd=d,env=env,start_new_session=True,pass_fds=(lock.fileno(),))
        put(d/'run1.pid',str(p.pid).encode())
    return progress(d)
def finish_extra(name):
    assert re.fullmatch(r'dyn\d{3}(on|off)',name)
    d=D/name
    assert read(d/'done.json')['state']['updates']==64
    assert sha(d/'verified.zip')==read(d/'done.json')['archive']
    put(d/'NEXT',b'')
    return progress(d)
if __name__=='__main__':
    check()
    action=sys.argv[2]
    if action=='status':r=status()
    elif action=='start':r=start(sys.argv[3],int(sys.argv[4]))
    elif action=='next':r=finish_extra(sys.argv[3])
    else:raise ValueError(action)
    print('RSINIGHT',json.dumps(r),flush=True)
