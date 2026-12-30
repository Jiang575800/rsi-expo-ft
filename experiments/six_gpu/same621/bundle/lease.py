"""只在已明确交卡的单一 GPU 上运行独立初评。没有修改任何在线或 Q 分支的入口。"""
from proof import *
import fcntl,shutil,subprocess as sp
os.umask(0o077)
R=HERE/NAME
B=Path('/trisol/output/rsi-task2-sol-1209/runtime')
def gpu():
    l=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu,pci.bus_id','--format=csv,noheader,nounits'],text=True)
    devices=sorted([a.split(', ') for a in l.splitlines()],key=lambda a:a[4])
    assert len(devices)==3 and len({a[1] for a in devices})==3
    return devices
def dead(d):
    pid=int((d/'run1.pid').read_text())
    assert pid>0 and not Path('/proc',str(pid)).exists(),'前序进程仍未退出'
def validate_slot(idx,device):
    assert idx in (0,1,2)
    assert (ONLINE/'dyn622off/run1.pid').is_file()
    assert not any((d/'STOP').exists() for d in (HERE,R,ONLINE,SRC))
    lanes=[(read(p),p.parent) for p in ONLINE.glob('dyn*/spec.json') if read(p)['gpu']==idx]
    assert lanes
    previous,prev=max(lanes,key=lambda x:x[0]['started'])
    assert previous['job']==JOB and previous['team']==TEAM and previous['uuid']==device[1] and previous['manifest']==ORIGINAL
    assert (prev/'NEXT').is_file() and (prev/'done.json').is_file(),'在线组未正式交卡'
    dead(prev)
    prevdone,_=verify_archive(prev)
    # Q 分支本身没有补测阶段。若它接过同卡，须额外核对其最终归档并确认进程退出。
    qprev=[]
    for f in QROOT.glob('q*/spec.json'):
        s=read(f)
        if s['gpu']!=idx:continue
        assert s['job']==JOB and s['team']==TEAM and s['uuid']==device[1]
        dead(f.parent)
        result,_=verify_archive(f.parent,online=False)
        qprev.append((s['name'],result['archive']))
    assert int(device[2])<1024,device
    assert not sp.check_output(['nvidia-smi','-i',device[1],'--query-compute-apps=pid','--format=csv,noheader']).strip()
    return dict(online=prev.name,archive=prevdone['archive'],q=qprev)
def budget():
    assert time.time()<END-3000,'距早八点不足 50 分钟，不再开局'
    assert shutil.disk_usage(HERE).free>5*2**30
    guard()
def check(manifest):
    assert HERE==Path(__file__).resolve().parent and HERE.resolve()==HERE
    assert digest(HERE/'manifest.json')==manifest
    files=read(HERE/'manifest.json')
    assert set(files)=={'run1.py','cycle.py','optimize.py','dispatch.py','rules.py','proof.py','plan.json','lease.py'}
    for n,h in files.items():assert (HERE/n).resolve()==HERE/n and digest(HERE/n)==h
    assert files['plan.json']==PLAN
    return files
def progress():
    if not (R/'spec.json').is_file():return dict(started=False,devices=gpu(),now=time.time())
    s=read(R/'spec.json')
    pid=int((R/'run1.pid').read_text()) if (R/'run1.pid').exists() else 0
    try:live=bool(pid and b'run1.py' in Path('/proc',str(pid),'cmdline').read_bytes())
    except FileNotFoundError:live=False
    r=dict(started=True,spec=s,pid=pid,live=live,matched=(R/'initial.json').exists(),before=len(list(R.glob('before-*.json'))),done=(R/'done.json').exists())
    if r['done']:
        final=read(R/'done.json')
        assert final['tests']==r['before']==120 and final['updates']==final['teacher_calls']==0
        r.update(final)
    elif not live:r['error']='进程已退出但未完成归档'
    return r
def start(idx,manifest):
    assert idx in (0,1,2) and R.resolve()==R
    if (R/'run1.pid').exists():
        assert read(R/'spec.json')['gpu']==idx
        return progress()
    budget()
    files=check(manifest)
    assert digest(SRC/'manifest.json')==ORIGINAL and digest(ONLINE/'manifest.json')==ORIGINAL
    assert (B/'assets.ready').is_file() and 'ASSETS_OK' in (HERE.parent/'rl1229three/data-check.log').read_text(errors='replace')
    done,meta=verify_archive(SRC)
    assert meta['protocol']['spec']['name']=='dyn621on' and meta['protocol']['seed']==621 and meta['protocol']['spec']['manifest']==ORIGINAL
    assert (ONLINE/f'gpu{idx}.lock').is_file()
    with (ONLINE/f'gpu{idx}.lock').open('r+b') as slot,(HERE/'before621.lock').open('a') as launch:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(launch,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (R/'run1.pid').exists():
            assert read(R/'spec.json')['gpu']==idx
            return progress()
        device=gpu()[idx]
        origin=validate_slot(idx,device)
        budget()
        R.mkdir(exist_ok=False)
        for k in [*files,'manifest.json']:
            with (R/k).open('xb') as dst:dst.write((HERE/k).read_bytes())
            assert digest(R/k)==digest(HERE/k)
        spec=dict(job=JOB,team=TEAM,name=NAME,seed=621,on=True,gpu=idx,uuid=device[1],started=time.time(),manifest=manifest,deadline=END,
                  source=SRC.name,source_archive=done['archive'],previous=origin,evaluation_only=True)
        with (R/'spec.json').open('xb') as f:f.write(pack(spec))
        env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(idx),MUJOCO_EGL_DEVICE_ID=str(idx),EXPO_FSDP_DEVICES='1',
            PATH=str(B/'env/bin')+':'+os.environ['PATH'],LD_LIBRARY_PATH=str(B/'egl/lib')+':'+os.getenv('LD_LIBRARY_PATH',''),
            __EGL_VENDOR_LIBRARY_FILENAMES=str(B/'nvidia-user/10_nvidia.json'),PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',JAX_PLATFORMS='cuda',
            XLA_PYTHON_CLIENT_PREALLOCATE='false',JAX_ENABLE_COMPILATION_CACHE='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
            PYTHONDONTWRITEBYTECODE='1',GUIDE_ROOT=str(HERE.parent),GUIDE_OUTPUT=str(R),RSI_RENDER_REPORT=str(R/'egl.json'),WANDB_MODE='disabled',WANDB_DISABLED='true',
            XLA_FLAGS='--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true')
        with (R/'run1.log').open('xb') as log:
            p=sp.Popen([str(B/'env/bin/python'),'-B','-u','run1.py'],stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,cwd=R,env=env,start_new_session=True,pass_fds=(slot.fileno(),launch.fileno()))
            with (R/'run1.pid').open('xb') as f:f.write(str(p.pid).encode())
        return progress()
if __name__=='__main__':
    check(sys.argv[1])
    if sys.argv[2:]==['status']:r=progress()
    elif len(sys.argv)==4 and sys.argv[2]=='start':r=start(int(sys.argv[3]),sys.argv[1])
    else:raise ValueError('只允许 status 或 start GPU')
    print('RSI621',json.dumps(r),flush=True)
