"""仅在当前 Mac 上运行至 12 月 18 日中午，按锁防重。"""
import os, sys, time, subprocess, fcntl
from pathlib import Path
from sync_progress import CACHE,STOP

if __name__=="__main__":
    os.umask(0o077)
    if time.time()>=STOP: raise SystemExit("已到同步结束时间")
    with (CACHE/'watch.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit("已有同步进程")
    with (CACHE/'sync.log').open('ab') as stream:
        p=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve().with_name('sync_progress.py')),'--watch'],start_new_session=True,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        (CACHE/'watch.pid').write_text(str(p.pid))
        # 临时仅接电时阻止空闲系统睡眠，显示器仍按原设置休眠。
        subprocess.Popen(['/usr/bin/caffeinate','-s','-t',str(int(STOP-time.time())),'-w',str(p.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        print("飞书同步",p.pid)
