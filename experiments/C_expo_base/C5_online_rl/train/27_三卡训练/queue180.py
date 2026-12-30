"""限定三张物理卡，只运行 C 组。断点仅在核实并显式请求接续时使用。"""
from pathlib import Path
import datetime as dt
import fcntl
import json
import os
import subprocess as sp
import sys
import time
import traceback
from train180 import DEADLINE, approaching_end, R, B, ARMS, preflight, check, store, digest
from accept180 import check as accept

GPUS = ['__RSI_GPU_0__','__RSI_GPU_1__','__RSI_GPU_2__']

def status(phase,arm=None,child=None,event=True):
    row = dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
               pid=os.getpid(),gpus=[0,1,2],phase=phase,arm=arm,child=child)
    store(R/'queue-status.json',row)
    if event:
        print(json.dumps(row,ensure_ascii=False),flush=True)

def available(arm):
    for i in range(1150):
        if approaching_end(): return
        check(not (R/'STOP').exists(),'手动暂停')
        raw = sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
        cards = {int(k):(u.strip(),int(m)) for k,u,m in (r.split(',') for r in raw.splitlines())}
        check([cards[k][0] for k in (0,1,2)]==GPUS,'物理显卡不匹配')
        disk = os.statvfs(R)
        check(disk.f_bavail*disk.f_frsize > (220<<30),'剩余空间不足 220 GiB')
        if not (R/'PAUSE').exists() and max(cards[k][1] for k in (0,1,2))<512:
            return
        status('等待三卡或解除暂停',arm,event=i%20==0)
        time.sleep(30)
    raise TimeoutError('资源等待超时')

def ready(run):
    ckpts = [int(p.name) for p in (run/'checkpoints').iterdir() if p.name.isdigit() and p.is_dir()]
    check(ckpts,'没有完整断点，请先检查首次启动记录')
    step = max(ckpts)
    stamp = json.loads((run/f'proof-{step}.json').read_bytes())
    check(stamp['step']==step and digest(run/f'host-{step}.json')==stamp['host'],'最近断点的凭据不完整')

def launch(resume,lock):
    (R/'queue.pid').write_text(str(os.getpid()))
    status('训练前核验')
    arm = None
    try:
        preflight()
        (R/'runs').mkdir(exist_ok=True)
        for arm in ARMS:
            if approaching_end():
                status('达到晨间截止时间',arm)
                return
            run = R/'runs'/arm
            if not (run/'training-summary.json').exists():
                mode = 'new'
                if run.exists():
                    check(resume,'已有组目录，请核对后续跑')
                    ready(run)
                    mode = 'resume'
                available(arm)
                if approaching_end():
                    status('达到晨间截止时间',arm)
                    return
                if (run/'paused.json').exists():
                    (run/'paused.json').rename(run/f'paused-{time.time_ns()}.json')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2',EXPO_FSDP_DEVICES='3',
                           CUDA_DEVICE_ORDER='PCI_BUS_ID',MUJOCO_EGL_DEVICE_ID='2',TRAIN_KEY='842',
                           MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1',
                           WANDB_MODE='disabled',WANDB_DISABLED='true',ARM=arm,PYTHONDONTWRITEBYTECODE='1')
                command = ['bash',str(B/'task5-env.sh'),str(R/'train180.py'),arm,mode]
                log = R/(arm+'.log')
                if log.exists():
                    log.rename(R/f'{arm}.previous-{time.time_ns()}.log')
                with log.open('xb') as out:
                    proc = sp.Popen(command,env=env,cwd=R,stdin=sp.DEVNULL,stdout=out,
                                    stderr=sp.STDOUT,pass_fds=(lock.fileno(),))
                    status('训练与评估',arm,proc.pid)
                    while True:
                        try:
                            rc = proc.wait(timeout=60)
                            break
                        except sp.TimeoutExpired:
                            status('训练与评估',arm,proc.pid,event=False)
                    check(rc==0,f'{arm} 退出码 {rc}')
            if (run/'paused.json').exists():
                ready(run)
                status('已在完整局结束保存并暂停',arm)
                return
            status('逐局验收',arm)
            result = accept(run)
            check(all((run/('eval-'+k)/'complete.json').exists() for k in result['评估']),'缺评估指纹')
            store(run/'accepted.json',result)
            print('验收完成',arm,result['更新'],flush=True)
        status('全部完成')
    except BaseException:
        status('异常退出',arm)
        traceback.print_exc()
        raise

def main():
    check(R==Path('/trisol/output/rsi-task5-libero3-1229'),'目录异常')
    os.chdir(R)
    os.umask(0o077)
    check(sys.argv[1:] in (['start'],['continue']),'可用参数 start 或 continue')
    with open(R/'queue.lock','a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='start':
            check(not (R/'queue.pid').exists(),'已启动过')
        with open(R/'queue.log','ab') as out:
            proc = sp.Popen([sys.executable,'-B','-u',str(R/'queue180.py'),'worker',sys.argv[1],str(lock.fileno())],
                            stdin=sp.DEVNULL,stdout=out,stderr=sp.STDOUT,pass_fds=(lock.fileno(),),start_new_session=True)
            time.sleep(3)
            check(proc.poll() is None and int((R/'queue.pid').read_text())==proc.pid,'请检查 queue.log')
            print('队列进程',proc.pid,'独立会话',os.getsid(proc.pid),flush=True)
            print((R/'queue-status.json').read_text(),flush=True)

if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        with os.fdopen(int(sys.argv[3]),'a+') as lock:
            check(os.path.samestat(os.fstat(lock.fileno()),(R/'queue.lock').stat()),'锁文件')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            launch(sys.argv[2]=='continue',lock)
    else:
        main()

