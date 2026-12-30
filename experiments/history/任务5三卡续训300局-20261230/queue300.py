"""只在原三卡空闲且原队列已完成时，启动一份 C 组 300 局接续。"""
import os,sys,time,fcntl,subprocess,traceback,datetime
from prepare300 import ROOT,RUN,SRC,verify,read,need,store,sha
import train300 as train

def available():
    from queue180 import GPUS
    rows=subprocess.check_output(['nvidia-smi','-i','0,1,2','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    cards={int(i):(u.strip(),int(m)) for i,u,m in (line.split(',') for line in rows.splitlines())}
    need([cards[i][0] for i in range(3)]==list(GPUS) and max(c[1] for c in cards.values())<512,'原三卡繁忙或设备发生变化')
    jobs=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
    need(not any(u in jobs for u in GPUS),'已有计算进程')
    need(not (ROOT/'STOP').exists() and not (ROOT/'PAUSE').exists(),'收到暂停请求')

def status(phase,child=None,rc=None):
    store(ROOT/'queue-status.json',dict(phase=phase,pid=os.getpid(),child=child,gpus=[0,1,2],arm='C',code=rc,time=time.time()))

def worker(lock):
    status('预检')
    try:
        t,_=verify()
        step=train.check_origin()
        train.preflight(t)
        available()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1,2',EXPO_FSDP_DEVICES='3',CUDA_DEVICE_ORDER='PCI_BUS_ID',
                 MUJOCO_EGL_DEVICE_ID='2',TRAIN_KEY='842',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 NUMBA_NUM_THREADS='1',WANDB_MODE='disabled',WANDB_DISABLED='true',ARM='C',PYTHONDONTWRITEBYTECODE='1')
        with (ROOT/f'C-{os.getpid()}.log').open('xb') as log:
            p=subprocess.Popen(['bash',str(t.B/'task5-env.sh'),str(ROOT/'train300.py'),'resume'],cwd=ROOT,env=env,
                 stdout=log,stderr=log,stdin=subprocess.DEVNULL,pass_fds=(lock.fileno(),))
            store(ROOT/f'entry-{p.pid}.json',dict(step=step,worker=p.pid,queue=os.getpid(),
                  files={f.name:sha(f) for f in (ROOT/'train300.py',ROOT/'queue300.py',ROOT/'prepare300.py')}))
            while True:
                status('训练与评估',p.pid)
                try:
                    rc=p.wait(timeout=45)
                    break
                except subprocess.TimeoutExpired:
                    pass
        if rc:
            status('训练进程退出',rc=rc)
            return
        if (RUN/'paused.json').exists():
            status('完整断点已保存并暂停',rc=0)
            return
        status('逐局验收')
        train.fullcheck()
        status('全部完成',rc=0)
    except BaseException:
        status('预检或验收未通过')
        traceback.print_exc()
        raise

if __name__=='__main__':
    os.umask(0o077)
    os.chdir(ROOT)
    if sys.argv[1:2]==['worker']:
        with os.fdopen(int(sys.argv[2]),'a+') as lock:
            need(os.path.samestat(os.fstat(lock.fileno()),(ROOT/'queue.lock').stat()),'队列锁')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            worker(lock)
    else:
        need(sys.argv[1:] in (['start'],['continue'],['check']),'参数')
        with (ROOT/'queue.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            t,_=verify()
            train.check_origin()
            train.preflight(t)
            available()
            if sys.argv[1]=='check':sys.exit(0)
            old=ROOT/'queue-status.json'
            if sys.argv[1]=='start':
                need(not old.exists(),'已有启动记录')
            else:
                import status180
                previous=read(old)
                need(previous['phase'] in ('训练进程退出','完整断点已保存并暂停','预检或验收未通过') and
                     status180.process_exists(previous['pid']) is False,'旧队列仍在')
                for f in ROOT.glob('entry-*.json'):
                    need(not status180.process_exists(read(f)['worker']),'已有子进程')
                store(ROOT/f'queue-previous-{time.time_ns()}.json',previous)
                if (RUN/'paused.json').exists():
                    (RUN/'paused.json').rename(RUN/f'paused-{time.time_ns()}.json')
            with (ROOT/'queue.log').open('ab') as log:
                p=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'queue300.py'),'worker',str(lock.fileno())],
                    cwd=ROOT,start_new_session=True,pass_fds=(lock.fileno(),),stdout=log,stderr=log,stdin=subprocess.DEVNULL)
                time.sleep(3)
                need(p.poll() is None and read(old)['pid']==p.pid,'启动后请核查现场')
                print('队列',p.pid,read(old)['phase'])
