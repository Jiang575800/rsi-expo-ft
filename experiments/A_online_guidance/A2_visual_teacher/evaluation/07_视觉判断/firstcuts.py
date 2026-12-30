"""仅在补图完成、教师仍在请求期间续跑已封存的首切点。后续全表复核通过才计入结果。"""
from worker import D,R,BASE,available
import replay
from schedule import task5
from sparse import _read,_atomic,require
import time,fcntl,os,sys,subprocess
from branches import checked_rollout,verify,validate,sha,load

def checked_jobs():
    inputs=_read(D/'early.json')
    require(0<len(inputs)<=15,'首轮只处理最先封存的部分回执')
    ctl={x['init']:x for x in _read(D/'controls.json')}
    jobs=[]
    for row in inputs:
        i,t=row['init'],row['cut']
        require(row['model']=='gpt-6.2-sol' and row['effort']=='low' and
                row['observations']==_read(D/'obs'/f'{i}.json')['sha'],'教师身份或输入不匹配')
        if not t or t in [ctl[i]['arms'][k]['cut'] for k in 'SM']:continue
        require(len(row['labels'])==t//5==row['calls'] and row['labels'][-1]=='CLOSED' and
                row['labels'].count('CLOSED')==1 and row['errors']==row['labels'].count(None),'首切点不符')
        jobs.append(dict(init=i,seed=row['seed'],cut=t))
    return jobs

def worker():
    sm,sr,cfg,archive=load()
    jobs=validate(checked_jobs(),archive)
    model=None
    for i,t in jobs.items():
        if (D/'verdicts.json').exists() or (D/'PAUSE').exists():return
        a,_=archive[i]
        path=D/'detail'/f'{i}.json'
        final=D/'result'/f'{i}.json'
        if not path.exists():
            require(not final.exists(),'分支档案缺失')
            if model is None:model=sm.build(1)
            print('提前处理已判布局',i,t,flush=True)
            detail=checked_rollout(sr,cfg,model,a,t)
            verify(sr,cfg,a,t,detail)
            _atomic(path,detail)
        result=verify(sr,cfg,a,t,_read(path))
        _atomic(final,dict(result,detail_sha256=sha(path)))
        print('分支通过核验',i,t,result['success'],flush=True)

def submit():
    require(_read(D/'status.json')['phase']=='waiting_teacher' and (D/'rendered.json').is_file(),'等待主队列释放渲染卡')
    if not checked_jobs():return
    for k in range(4):
        if task5() or not available(1) or (D/'verdicts.json').exists():return
        if k<3:time.sleep(12)
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='1',MUJOCO_EGL_DEVICE_ID='1',
       EXPO_FSDP_DEVICES='1',PATH=str(BASE/'env/bin')+':'+os.environ['PATH'],
       LD_LIBRARY_PATH=str(BASE/'egl/lib')+':'+os.getenv('LD_LIBRARY_PATH',''),
       __EGL_VENDOR_LIBRARY_FILENAMES=str(BASE/'nvidia-user/10_nvidia.json'),
       PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false',
       JAX_ENABLE_COMPILATION_CACHE='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
       PYTHONDONTWRITEBYTECODE='1',GUIDE_ROOT=str(R),GUIDE_OUTPUT=str(D))
    subprocess.run(['nice','-n','14',str(BASE/'env/bin/python'),'-B','-u','firstcuts.py','compute'],cwd=D,env=env,check=True)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['compute']:
        with open(D/'.branches.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            worker()
    else:submit()
