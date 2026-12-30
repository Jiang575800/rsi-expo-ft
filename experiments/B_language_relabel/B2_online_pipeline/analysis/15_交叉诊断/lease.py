"""只接受显式的单卡请求，卡锁和交接条件全部满足后才可启动。"""
from swap_proof import *
import fcntl,shutil,subprocess as sp
os.umask(0o077)
B=Path('/trisol/output/rsi-task2-sol-1209/runtime')
def gpu():
    rows=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu,pci.bus_id','--format=csv,noheader,nounits'],text=True).splitlines()
    g=sorted([l.split(', ') for l in rows],key=lambda x:x[4])
    assert len(g)==3 and len({x[1] for x in g})==3
    return g
def check(h):
    assert HERE==Path(__file__).resolve().parent and HERE.resolve()==HERE
    assert digest(HERE/'manifest.json')==h
    files=read(HERE/'manifest.json')
    assert set(files)=={'run1.py','cycle.py','optimize.py','swap_restore.py','swap_proof.py','dispatch.py','rules.py','plan.json','lease.py','keys.json'}
    assert files['plan.json']==PLAN
    for k,v in files.items():assert (HERE/k).resolve()==HERE/k and digest(HERE/k)==v
    return files
def live(p):
    pid=int((p/'run1.pid').read_text())
    assert pid>0
    return Path('/proc',str(pid)).exists()
def validate_q(p,s):
    done=read(p/'done.json')
    assert done['tests']==120 and done['updates']==64
    assert digest(p/'verified.zip')==done['archive'] and digest(p/'lora.npz')==done['lora']
    with zipfile.ZipFile(p/'verified.zip') as z:
        assert z.testzip() is None
        assert json.loads(z.read('spec.json'))==s and sha(z.read('manifest.json'))==Q_HASH
        r=json.loads(z.read('result.json'))
        assert r['source_archive']==ARCHIVE and r['source_weights']==WEIGHTS and r['recipe_hash']==Q_HASH
        assert r['arm']==s['arm'] and r['seed']==622 and r['lora']==done['lora'] and r['updates']==64
        assert len(r['test'])==120 and {(x['mode'],x['seed'],x['i']) for x in r['test']}=={(m,s,i) for m in ('vla','expo') for s,i in KEYS}
        assert all(x['calls']==0 and x['version']==64 for x in r['test'])
        assert done['score']=={m:sum(x['success'] for x in r['test'] if x['mode']==m) for m in ('expo','vla')}
    return done['archive']
def validate_slot(idx,device):
    prev=PREV[idx]
    required=QROOT/prev
    assert (required/'done.json').is_file(),'同卡 Q 分支尚未封存'
    pending=[]
    for root,pattern,m in [(ONLINE,'dyn*/spec.json',ORIGINAL),(QROOT,'q*/spec.json',Q_HASH),(SAME,'before621/spec.json',SAME_HASH)]:
        for path in root.glob(pattern):
            d=path.parent;s=read(path)
            if s['gpu']!=idx:continue
            assert s['name']==d.name and s['manifest']==m and s['uuid']==device[1]
            assert s['job']==JOB and s['team']==TEAM and d.resolve()==d
            assert not (d/'STOP').exists() and not live(d),'同卡已有进程或停止标记'
            assert (d/'done.json').exists(),'前序任务缺少封存'
            if root==ONLINE:assert (d/'NEXT').exists(),'在线组未交卡'
            pending.append((s['started'],d.name))
    assert pending and max(pending)[1]==prev,'最后交卡的任务与计划不符'
    s=read(required/'spec.json')
    assert s['seed']==622 and s['gpu']==idx and s['arm']==prev[-1].upper() and s['source']=='dyn622on'
    receipt=validate_q(required,s)
    device=gpu()[idx]
    assert device[1]==s['uuid'] and int(device[2])<1024,device
    assert not sp.check_output(['nvidia-smi','-i',device[1],'--query-compute-apps=pid','--format=csv,noheader']).strip(),'同卡有计算进程'
    return dict(name=prev,archive=receipt,exited=[x[1] for x in sorted(pending)])
def progress(idx):
    d=HERE/name(idx)
    out=dict(started=(d/'spec.json').is_file(),previous=PREV[idx],sealed=(QROOT/PREV[idx]/'done.json').is_file(),expected=len(schedule(idx)))
    if not out['started']:return out
    count=len(list(d.glob('eval-*.json')))
    out.update(spec=read(d/'spec.json'),live=(d/'run1.pid').exists() and live(d),models=(d/'models.json').exists(),tests=count,pairs=count//2,done=(d/'done.json').exists())
    if out['done']:
        final=read(d/'done.json')
        assert count==final['tests'] and final['complete']==(count==out['expected'])
        assert final['teacher_calls']==final['updates']==0
        out.update(final)
    elif not out['live']:out['failed']=True
    return out
def status():
    return dict(now=time.time(),deadline=END,devices=gpu(),runs={name(i):progress(i) for i in PREV})
def start(idx,h):
    files=check(h)
    d=HERE/name(idx)
    assert d.resolve()==d and idx in PREV
    if (d/'run1.pid').is_file():return progress(idx)
    assert not stopped(idx,240),'停止标记或可用时间少于四分钟'
    assert (B/'assets.ready').exists() and (B/'env/bin/python').is_file() and shutil.disk_usage(HERE).free>2**30
    assert digest(ONLINE/'manifest.json')==digest(SRC/'manifest.json')==ORIGINAL
    assert digest(QROOT/'manifest.json')==Q_HASH and digest(SAME/'manifest.json')==SAME_HASH
    assert (ONLINE/f'gpu{idx}.lock').is_file()
    with (ONLINE/f'gpu{idx}.lock').open('r+b') as slot,(HERE/f'{name(idx)}.lock').open('a+b') as launch:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(launch,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (d/'run1.pid').is_file():return progress(idx)
        device=gpu()[idx]
        prev=validate_slot(idx,device)
        assert not stopped(idx,240)
        assert read(SRC/'done.json')['archive']==ARCHIVE and read(SRC/'done.json')['weights']==WEIGHTS
        d.mkdir(exist_ok=False)
        for k in [*files,'manifest.json']:
            with (d/k).open('xb') as dst:dst.write((HERE/k).read_bytes())
            assert digest(d/k)==digest(HERE/k)
        spec=dict(job=JOB,team=TEAM,name=name(idx),seed=622,on=True,gpu=idx,uuid=device[1],started=time.time(),manifest=h,
                  deadline=END,source=SRC.name,source_archive=ARCHIVE,source_weights=WEIGHTS,previous=prev,
                  evaluation_only=True,layouts=SHARDS[idx],action_seeds=list(SEEDS))
        with (d/'spec.json').open('xb') as f:f.write(pack(spec))
        env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(idx),MUJOCO_EGL_DEVICE_ID=str(idx),EXPO_FSDP_DEVICES='1',
            PATH=str(B/'env/bin')+':'+os.environ['PATH'],LD_LIBRARY_PATH=str(B/'egl/lib')+':'+os.getenv('LD_LIBRARY_PATH',''),
            __EGL_VENDOR_LIBRARY_FILENAMES=str(B/'nvidia-user/10_nvidia.json'),PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',JAX_PLATFORMS='cuda',
            XLA_PYTHON_CLIENT_PREALLOCATE='false',JAX_ENABLE_COMPILATION_CACHE='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
            PYTHONDONTWRITEBYTECODE='1',GUIDE_ROOT=str(HERE.parent),GUIDE_OUTPUT=str(d),RSI_RENDER_REPORT=str(d/'egl.json'),WANDB_MODE='disabled',WANDB_DISABLED='true',
            XLA_FLAGS='--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true')
        with (d/'run1.log').open('xb') as log:
            p=sp.Popen([str(B/'env/bin/python'),'-B','-u','run1.py'],stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,cwd=d,env=env,start_new_session=True,pass_fds=(slot.fileno(),launch.fileno()))
            with (d/'run1.pid').open('xb') as f:f.write(str(p.pid).encode())
        return progress(idx)
if __name__=='__main__':
    check(sys.argv[1])
    if sys.argv[2:]==['status']:r=status()
    elif len(sys.argv)==4 and sys.argv[2]=='start':r=start(int(sys.argv[3]),sys.argv[1])
    else:raise ValueError('只允许 status 或 start GPU')
    print('RSISWAP',json.dumps(r),flush=True)
