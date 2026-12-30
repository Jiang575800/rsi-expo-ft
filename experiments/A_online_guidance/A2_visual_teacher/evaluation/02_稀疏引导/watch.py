"""单一 GPU2 进程的存活检查和截止线，独立于交互会话。"""
from pathlib import Path
import os, sys, signal, fcntl, time, subprocess, json
root=Path('/trisol/output/rsi-guide-single-1221')
os.chdir(root)
os.umask(0o077)
lock=open('watch.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
end=1798030740
assert time.strftime('%F %T',time.gmtime(end))=='2026-12-23 12:59:00'
def getpid():
    pid=int(Path('acquire.pid').read_text().strip())
    try:
        cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        if b'acquire.py' in cmd and Path(f'/proc/{pid}/cwd').resolve()==root/'v1' and os.getpgid(pid)==pid:return pid
    except (ProcessLookupError,FileNotFoundError):pass
def record(kind,**kwargs):
    item=dict(utc=time.strftime('%F %T',time.gmtime()),deadline=end,kind=kind,**kwargs)
    print(json.dumps(item,ensure_ascii=False),flush=True)
    p=Path('watch.json.part')
    p.write_text(json.dumps(item,ensure_ascii=False));p.replace('watch.json')
def stop(pid):
    if getpid()!=pid:return
    os.killpg(pid,signal.SIGTERM)
    for _ in range(8):
        if not getpid():return
        time.sleep(1)
    if getpid()==pid:os.killpg(pid,signal.SIGKILL)
def activity():
    return max([p.stat().st_mtime for p in (Path('acquire.log'),Path('heartbeat.json'),*Path('obs').glob('*/complete.json'),*root.glob('retry*.log')) if p.exists()] or [0])
serial=0;fails=0;child=None;last=0
while True:
    current=time.time()
    if child:child.poll()
    pid=getpid()
    if current>=end-20 or Path('STOP').exists():
        if pid:stop(pid)
        record('到期或收到停止请求',pid=pid)
        break
    if pid is not None:
        idle=current-activity()
        if idle>1100:
            record('无进展，重启本实验',pid=pid,seconds=idle)
            stop(pid);time.sleep(6);continue
        if idle<120 and current-last>900:fails=0
        record('运行中',pid=pid,silent_s=round(idle),received=len(list(root.glob('decisions/pack*.json'))),
               obs=len(list(root.glob('obs/*/complete.json'))),pairs=len(list(root.glob('robust/*/pairs/*.json'))))
    elif current<end-200:
        busy=subprocess.run(['nvidia-smi','--id=2','--query-compute-apps=pid','--format=csv,noheader'],text=True,capture_output=True)
        if busy.returncode or busy.stdout.strip():
            record('仅等待指定卡释放',pid=None)
        elif fails<6 or current-last>900:
            serial+=1;fails+=1;last=current
            log=f'retry-{int(current)}-{serial}.log'
            with open(log,'xb') as f:
                child=subprocess.Popen(['/bin/bash','v1/gpu2.sh',f'retry{int(current)}','acquire.py'],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
            Path('acquire.pid').write_text(str(child.pid))
            record('续跑',pid=child.pid,log=log)
        else:record('退避',failures=fails)
    time.sleep(min(30,max(1,end-time.time()-20)))
