"""在同一 Trisol 作业内创建脱离终端的会话。已启动的任务不会重复提交。"""
from pathlib import Path
import fcntl, os, subprocess as sp, sys, time

R=Path('/trisol/output/rsi-expo5-1226')
assert Path(__file__).resolve()==R/'detach.py'
os.chdir(R)
os.umask(0o077)
with open('queue.lock','a+') as f:
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit('队列已有持锁进程')
with open('queue.log','ab') as log:
    p=sp.Popen([sys.executable,'-B','-u','queue5.py'],stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,start_new_session=True)
    time.sleep(2)
    if p.poll() is not None:
        raise RuntimeError('请检查 queue.log')
    assert (R/'queue.pid').read_text()==str(p.pid)
    print('队列已启动',p.pid,'独立会话',os.getsid(p.pid))
