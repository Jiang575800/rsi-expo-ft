"""跨任务轮转单卡，保护任务5的其他两卡。只管理自身创建的进程组。"""
import fcntl,os,time,signal,subprocess
from pathlib import Path
from stage_model import ROOT, OUT, END, s
CODE=Path(__file__).resolve().parent
ORDER=(5,45,63,2,1)


def record(event,**info):
    v=dict(time=time.time(),event=event,deadline=END,**info)
    print(v,flush=True)
    s._atomic(OUT/'watch.json',v,update=True)


def stopped():
    return time.time()>=END-20 or any((p/'STOP').exists() for p in (ROOT,OUT))


def halt(child):
    if child.poll() is None:
        try:
            os.killpg(child.pid,signal.SIGTERM)
            child.wait(timeout=7)
        except subprocess.TimeoutExpired:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass


def complete(n,j):
    return (OUT/'batches'/f't{n}-{4200042+100*j}'/'result.json').is_file()


def next_job(cooling):
    choices=[]
    for i,n in enumerate(ORDER):
        j=0
        while complete(n,j):
            j+=1
        if cooling.get(n,0)<=time.time():
            choices.append((j,i,n))
    if not choices:
        return
    j,_,n=min(choices)
    last=1 if j==0 else 4 if j<4 else 8 if j<8 else j+3
    return n,j,last


def work(n,j,last):
    path=OUT/f"worker-{n}-{time.time_ns()}.log"
    with path.open('xb') as f:
        child=subprocess.Popen(['/bin/bash','v1/gpu2.sh',f'stage/env-{n}-{time.time_ns()}',
            str(CODE/'stage_worker.py'),str(n),str(j),str(last)],cwd=ROOT,stdin=subprocess.DEVNULL,
            stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    metadata=dict(task=n,first=j,last=last,pid=child.pid,log=path.name)
    (OUT/'worker.pid').write_text(str(child.pid))
    start=time.time()
    record('启动',**metadata)
    while child.poll() is None:
        if stopped():
            halt(child); break
        beat=OUT/'heartbeat.json'
        idle=time.time()-max(start,beat.stat().st_mtime if beat.exists() else 0)
        if idle>900:
            record('无进展重启',**metadata)
            halt(child);break
        record('运行中',silent=round(idle),**metadata)
        time.sleep(min(12,max(.2,END-time.time()-20)))
    record('结束',code=child.poll(),**metadata)
    return child.poll()


def main():
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    lock=(OUT/'watch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
    assert (ROOT/'timing2/STOP').exists() and (ROOT/'timing/STOP').exists()
    assert time.strftime('%F %T',time.gmtime(END))=='2026-12-23 12:59:00'
    (OUT/'watch.pid').write_text(str(os.getpid()))
    cooling={}
    while not stopped() and time.time()<END-160:
        job=next_job(cooling)
        if job is None:
            time.sleep(10);continue
        n,j,last=job
        code=work(*job)
        if stopped(): break
        if code in (70,71,72):
            time.sleep(20)
        elif code or not complete(n,j):
            cooling[n]=time.time()+600
            record("异常批次保留，先跑其余任务",task=n,code=code)
            time.sleep(4)
    record('到期或停止')


if __name__=='__main__':
    main()
