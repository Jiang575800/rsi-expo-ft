"""三张 GPU 的独立调度。先完成 621、622，再按实测耗时开启完整配对。"""
from settings import *
import fcntl,subprocess as sp,traceback,statistics
import transfer
INITIAL={'dyn621on':0,'dyn621off':1,'dyn622on':2}
def requests():
    release={p.name[len("RELEASE_EXTRA-"):] for p in BASE.glob("RELEASE_EXTRA-dyn*") if p.is_file()}
    for n in release:args(n)
    return (BASE/"HOLD_NEW_PAIRS").exists(),release
def release_now(arms,release):
    if not 'dyn622off' in arms:return []
    return sorted(n for n in release if n in arms and arms[n]['done'] and not arms[n]['next'])
def next_pair(arms,now,hold=False,release=frozenset()):
    if not set(INITIAL)<=set(arms):return []
    # 仅已封存完整主试验的卡可切换。训练与归档均留在各自独立目录。
    last={}
    for name,a in sorted(arms.items(),key=lambda kv:kv[1]['spec']['started']):
        last[a['spec']['gpu']]=(name,a)
    free=[(g,n) for g,(n,a) in last.items() if a['done']]
    free.sort(key=lambda gn:(gn[1] in release,gn[1].endswith('on'),gn[1]))
    if not free or now>=END:return []
    if 'dyn622off' not in arms:
        # 已启动种子 622，优先补足配对，其次才可增加其他种子。
        return [('dyn622off',*free[0])]
    free=[slot for slot in free if slot[1] not in release]
    for s in range(623,636):
        on,off=f'dyn{s}on',f'dyn{s}off'
        missing=[n for n in (on,off) if n not in arms]
        if missing:
            if hold and len(missing)==2:return []
            durations=[a['finished']-a['spec']['started'] for a in arms.values() if a['done'] and a['spec']['on']]
            # 以实际最长的开启组为准，621 沿用了 W1 初评，留出首轮初评和下载时间。
            estimate=max([7800]+durations)
            if not arms['dyn622on']['done']:estimate+=1900
            if len(missing)==1:estimate=4200
            elif any(arms[n].get('failed') for n in arms):return []
            if END-now<estimate*1.08+360 or len(free)<len(missing):return []
            return [(name,*slot) for name,slot in zip(missing,free)]
    return []
def command(kind,name):
    folder=BASE/'runs'/name
    folder.mkdir(parents=True,exist_ok=True)
    script={'relay':['worker.py',name],'collect':['transfer.py','collect',name],'extra':['transfer.py','extra',name],'verify':['verify.py',name]}[kind]
    with (folder/(kind+'.log')).open('ab') as log:
        p=sp.Popen([sys.executable,'-B','-u',*script],cwd=BASE,stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT)
    emit(event='本地进程',kind=kind,name=name,pid=p.pid)
    return p
def assets_ready():
    info=transfer.query('-c',"""from pathlib import Path
import json
b=Path('/trisol/output/rsi-task2-sol-1209/runtime')
d=Path('/trisol/output/rsi-guide-single-1221/rl1229three')
ready=(b/'assets.ready').is_file()
checked=(d/'data-check.log').is_file() and 'ASSETS_OK' in (d/'data-check.log').read_text(errors='replace')
proof=json.loads((d/'reconstruction.json').read_bytes()) if (d/'reconstruction.json').is_file() else {}
print('RSIASSETS',json.dumps(dict(ready=ready,checked=checked,proof=proof)))""")
    gate=json.loads(next(l.split('RSIASSETS ',1)[1] for l in info.splitlines() if l.startswith('RSIASSETS ')))
    save(BASE/'assets-status.json',gate,mutable=True)
    if not gate['ready'] or not gate['checked']:return False
    p=gate['proof']
    assert p['previous']==SFT and p['actual']=='d67e2104d7a9b118f7a0d3bcd89a296f691ec10ccb73719c9aa94c3eaf6ffc3a' and p['tensors']==71
    return True
def supervise():
    procs={}
    approved_assets=False
    last_extra={}
    deadline=END+180
    def need(kind,name):
        k=(kind,name)
        if k in procs and procs[k].poll() is None:return
        procs[k]=command(kind,name)
    def ensure(name,g):
        info=transfer.stat('start',name,g)
        assert info['spec']['gpu']==g and info['spec']['name']==name
        emit(event='启动核对',name=name,info=info)
    while time.time()<deadline and not (BASE/'STOP').exists():
        try:
            r=transfer.stat()
            assert abs(time.time()-r['now'])<120,'时间偏差过大'
            save(BASE/'latest.json',r,mutable=True)
            with (BASE/'history.jsonl').open('a') as fp:print(pack(r).decode(),file=fp)
            if r['stop']:return
            if r['ready'] and not approved_assets:approved_assets=assets_ready()
            if not r['ready'] or not approved_assets:
                emit(event='等待权重复核与环境')
                time.sleep(20);continue
            arms=r['arms']
            now=r['now']
            if now<END:
                for name,g in INITIAL.items():
                    if name not in arms:ensure(name,g)
            for n,a in arms.items():
                args(n)
                folder=BASE/'runs'/n
                folder.mkdir(parents=True,exist_ok=True)
                save(folder/'spec.json',a['spec'])
                if a.get('failed'):
                    emit(event='需检查失败现场',name=n)
                    continue
                if now<END and a['live'] and not a['trained'] and not (folder/'LIMIT').exists():need('relay',n)
                if a['done'] and not (folder/'collected.json').exists():need('collect',n)
                if (folder/'collected.json').exists() and not (folder/'checked.json').exists() and not (folder/'check-failed').exists():need('verify',n)
                if a['extra'] and (last_extra.get(n,0)+80<=now or (not a['live'] and last_extra.get(n,0)<END)):
                    need('extra',n)
                    last_extra[n]=now if a['live'] else END+500
            if now<END:
                hold,release=requests()
                for n in release_now(arms,release):
                    emit(event='主终测已封存，按指定组结束补测',name=n,gpu=arms[n]['spec']['gpu'])
                    transfer.stat('next',n)
                for n,g,previous in next_pair(arms,now,hold,release):
                    if (BASE/'HOLD_NEW_PAIRS').exists() and int(n[3:6])>=623:
                        peer=n[:6]+('on' if n.endswith('off') else 'off')
                        if peer not in arms:continue
                    if not arms[previous]['next']:
                        emit(event='保留主归档并结束独立补测',previous=previous,next=n,gpu=g)
                        transfer.stat('next',previous)
                    if not arms[previous]['live']:ensure(n,g)
            if now>=END+35 and all(not a['live'] for a in arms.values()) and all(p.poll() is not None for p in procs.values()):
                if all(not a['done'] or (BASE/'runs'/n/'collected.json').exists() for n,a in arms.items()):return
            time.sleep(20)
        except Exception as exc:
            emit(event='轮询重试',error=type(exc).__name__,detail=str(exc)[:200])
            time.sleep(15)
def run():
    with (BASE/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(BASE/'controller.pid',str(os.getpid()).encode(),mutable=True)
        emit(event='三卡复测调度开始',job=JOB,deadline=END)
        supervise()
        emit(event='本轮调度结束',job=JOB)
if __name__=='__main__':
    if sys.argv[1:]==['go']:run()
    elif sys.argv[1:]==['status']:print(json.dumps(transfer.stat(),ensure_ascii=False,indent=2))
    else:raise SystemExit('用法 night.py go 或 status')
