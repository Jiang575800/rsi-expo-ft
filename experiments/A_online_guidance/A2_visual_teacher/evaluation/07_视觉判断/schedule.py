"""仅等任务 5 交还 GPU 0/1。按次序补图、等待客户端回执、推理和汇总。"""
from worker import D,R,available,execute
from pathlib import Path
from replay import check,sha
from sparse import _atomic as write, _read as read, require
import sys,os,json,time,fcntl,subprocess
Q=R.parent/'rsi-task5-q72-1217/q72.lock'
def task5():
    st=Q.stat()
    name=f'{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}'
    return any(name in l.split() for l in Path('/proc/locks').read_text().splitlines())

def status(phase,**extra):
    write(D/'status.json',dict(phase=phase,pid=os.getpid(),time=time.time(),**extra),update=True)
def wait():
    if (D/'PAUSE').exists():raise SystemExit('收到本轮暂停信号')
    time.sleep(12)
def gpu(work):
    valid={1:0,0:0}
    while True:
        busy=task5()
        for i in valid:
            valid[i]=valid[i]+1 if not busy and available(i) else 0
            if valid[i]>=4 and not task5() and available(i):
                status(work,card=i)
                execute(i,work)
                return
        status('waiting_'+work,task5=busy,free_checks=valid)
        wait()
def main():
    os.umask(0o077)
    guard=open(D/'exclusive.lock','a+')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    controls=check()
    if not (D/'rendered.json').exists():
        gpu('render')
    require(read(D/'rendered.json')['controls']==sha(D/'controls.json'),'补图未完成或对照更改')
    while not (D/'verdicts.json').is_file():
        status('waiting_teacher')
        wait()
    data=read(D/'verdicts.json')
    require(len(data)==len(controls)==30,'先导未齐')
    jobs=[]
    for row,x in zip(data,controls):
        i,t=row['init'],row['cut']
        a=x['arms']
        require(i==x['init'] and row['seed']==x['seed'] and row['model']=='gpt-6.2-sol' and
                row['effort']=='low' and row['observations']==read(D/'obs'/f'{i}.json')['sha'],'请求与观测不匹配')
        require(row['calls']==(t if t else a['A']['step']-1)//5 and len(row['labels'])==row['calls']
                and all(v in ('CLOSED','OPEN','UNCERTAIN',None) for v in row['labels'])
                and row['labels'].count(None)==row['errors'] and row['labels'].count('CLOSED')==int(t!=None)
                and (t is None or (row['labels'][-1]=='CLOSED' and 0<t<a['A']['step'] and t%5==0)),'判断顺序不符')
        row.update(closed_at_cut=(x['states'][t-1]=='1' if t else None),
                   stable_at_cut=(x['states'][t-5:t]=='11111' if t else None))
        source=next((k for k in 'ASM' if a[k]['cut']==t),None)
        if source:
            row.update(source=source,success=a[source]['success'],step=a[source]['step'],archive=a[source]['sha'])
        else:
            jobs.append(dict(init=i,cut=t,seed=x['seed']))
    write(D/'decisions.json',jobs)
    if jobs:
        gpu('branches')
    for row in data:
        if 'source' in row:continue
        i=row['init']
        b=read(D/'result'/f'{i}.json')
        require(all(row[k]==v for k,v in b.items() if k in row) and
                b['detail_sha256']==sha(D/'detail'/f'{i}.json'),'新轨迹与回执冲突')
        row.update(b)
    write(D/'summary.json',data)
    subprocess.run([sys.executable,'-B','score.py','summary.json','--controls','baseline.csv','--out','report'],check=True,cwd=D)
    status('complete',count=len(data),success=sum(x['success'] for x in data),branches=len(jobs),
           calls=sum(x['calls'] for x in data),sha=sha(D/'summary.json'))
if __name__=='__main__':
    try:main()
    except Exception as exc:
        if not isinstance(exc,BlockingIOError):status('error',kind=type(exc).__name__)
        raise
