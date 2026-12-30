"""在已分配的同一张物理卡上交接。仅管理自己的新进程组。"""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
import timing_run as tr

root, out, end = tr.ROOT, tr.OUT, tr.DEADLINE
code = Path(__file__).resolve().parent
gpu_id = '__RSI_GPU_2__'


def record(event, **kwargs):
    val = dict(utc=time.strftime('%F %T', time.gmtime()), deadline=end, event=event, **kwargs)
    print(json.dumps(val, ensure_ascii=False), flush=True)
    tr.s._atomic(out / 'watch.json', val, update=True)


def halt(child):
    if child and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=6)
        except subprocess.TimeoutExpired:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def monitor():
    child = None
    last = 0
    failures = 0
    while True:
        now = time.time()
        if now >= end-20 or (root/'STOP').exists() or (out/'STOP').exists():
            halt(child)
            record('到期或收到停止请求')
            return
        if child and child.poll() is not None:
            record('进程退出', rc=child.returncode, pid=child.pid)
            if now - last < 600:
                failures += 1
            else:
                failures = 0
            child = None
        if child:
            beat = out/'heartbeat.json'
            silence = now - max(last, beat.stat().st_mtime if beat.exists() else 0)
            if silence > 900:
                record('长时间未更新，重启本实验', pid=child.pid)
                halt(child)
            else:
                record('运行中', pid=child.pid, log=log.name, silent_s=round(silence))
        elif now < end-75 and now-last >= (300 if failures >= 3 else 15):
            last = now
            log = out/f'worker-{time.time_ns()}.log'
            with log.open('xb') as f:
                child = subprocess.Popen(['/bin/bash','v1/gpu2.sh',f'timing2/env-{int(now)}',
                                          str(code/'timing_run.py')], cwd=root, stdin=subprocess.DEVNULL,
                                         stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                                         close_fds=True)
            (out/'worker.pid').write_text(str(child.pid))
            record('启动单卡任务', pid=child.pid, log=log.name)
        time.sleep(min(12, max(.2, end-time.time()-20)))


if __name__ == '__main__':
    os.umask(0o077)
    os.chdir(root)
    out.mkdir(exist_ok=True)
    lock = (out/'watch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    (out/'watch.pid').write_text(str(os.getpid()))
    if not (root/'timing/previous.stop').exists():
        raise RuntimeError('原实验尚未交接')
    monitor()
