"""续接已退出的 005–007。仅持原卡锁，存储暂满时保留进程。"""
import sys,os,json,time,subprocess,hashlib,fcntl,shutil,traceback
from pathlib import Path
from datetime import datetime,timezone,timedelta
HOME=Path(__file__).resolve().parent
OLD=HOME.parent
HERE=HOME/'recovery'
lock=int(sys.argv[1])
assert Path(f'/proc/self/fd/{lock}').resolve()==OLD.parent/'gpu2.lock'
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['MUJOCO_EGL_DEVICE_ID']=='2'

def note(*args):
    print(datetime.now(timezone(timedelta(hours=8))).isoformat(),*args,flush=True)

def write(path,data):
    for _ in range(1000000):
        try:
            tmp=path.with_name(path.name+'.'+str(time.time_ns())+'.part')
            with tmp.open('x') as handle:json.dump(data,handle,ensure_ascii=False)
            assert not path.exists()
            os.link(tmp,path)
            tmp.unlink()
            return
        except OSError as e:
            note('等待存储',e)
            time.sleep(60)

note('续接调度器持锁',os.getpid())
write(HERE/'supervisor.pid',os.getpid())
done=False
while not (OLD/'RELEASE').exists():
    try:
        if done or not (HERE/'resume.json').exists():
            time.sleep(8)
            continue
        if shutil.disk_usage(HOME).free<6*2**30:
            note('等待共享存储空间')
            time.sleep(60)
            continue
        for k,v in json.loads((HERE/'resume.json').read_bytes()).items():
            assert hashlib.sha256((HOME/k).read_bytes()).hexdigest()==v,k
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-compute-apps=pid','--format=csv,noheader'],text=True)
        if gpu.strip():
            note('等候卡上原进程完成')
            time.sleep(60)
            continue
        attempt=len(list(HERE.glob('attempt-*.pid')))+1
        if attempt>5:
            note('多轮接续仍异常，保留锁和现场')
            done=True
            continue
        note('接续批次',attempt)
        p=subprocess.Popen([sys.executable,'-B','-u','recover_flow.py'],cwd=HOME,pass_fds=(lock,))
        write(HERE/f'attempt-{attempt}.pid',p.pid)
        rc=p.wait()
        note('接续批次结束',attempt,rc)
        write(HERE/f'attempt-{attempt}.exit',rc)
        done=rc==0 and (HOME/'complete.json').exists()
        if not done:time.sleep(60)
    except Exception:
        traceback.print_exc()
        time.sleep(60)
