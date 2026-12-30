"""先执行主令前缀并保留可能询问时刻。每局到第一次 PUT 后的画面不得送给教师。"""
import os, time, sys, hashlib, json, signal, struct, importlib
from contextlib import closing
from pathlib import Path
import sparse as s
import rsi_single
from online_sol import frame_pair

ROOT=Path(os.environ['GUIDE_ROOT'])
STOP=1798030740
def gate():
    if time.time()>=STOP-45 or (ROOT/'STOP').exists():raise SystemExit(0)

def order():
    yield 'pilot',42,36
    yield 'pilot',42,48
    for seed,early in [(142,342),(242,442),(None,542)]:
        q=s.schedule(early)
        for i in range(30):
            if seed is not None:
                yield 'full',seed,s.PAIRS[i//2][i%2]
            if i%2==0 and i<28:
                yield 'early',early,next(q)[0]
def get(main,actor,fac,stage,seed,i):
    name=f'{stage}-{seed}-{i:02}'
    d=ROOT/'obs'/name
    if (d/'complete.json').exists():return
    st=time.time()
    seen=set(t-lag for t in s.ENTRY for lag in (0,10,20))
    imgs={}; rows=[]; keys=[]
    with closing(fac()) as env:
        obs=env.reset(init_id=i)
        key=main.initial_key(seed,i)
        done=False
        for t in range(0,max(s.ENTRY)+1,5):
            if t in seen:
                img=frame_pair(obs)
                imgs[t]=img
                s._atomic(d/f'{t}.png',img)
            if t in s.ENTRY:
                hashes=[hashlib.sha256(imgs[t-k]).hexdigest() for k in (20,10,0)]
                s._atomic(d/f'{t}.json',dict(step=t,seed=seed,init_id=i,sha=hashes))
            if t==max(s.ENTRY):break
            keys.append(key.tolist())
            acts,key=main.sample(actor,key,obs,main.MAIN)
            for a in acts:
                obs,_,done,timeout=env.step(a)
                rows.append([a.tolist(),main.fingerprint(env,obs)])
                if done or timeout:break
            if done or timeout:break
    s._atomic(d/'path.json',dict(rows=rows,keys=keys))
    s._atomic(d/'complete.json',dict(stage=stage,seed=seed,init=i,steps=len(rows),frames=list(imgs),checks=[t for t in s.ENTRY if t in imgs]))
    print('主令画面已封存',name,len(rows),round(time.time()-st,2),flush=True)
if __name__=='__main__':
    gate()
    if not (ROOT/'smoke1/单卡验收.json').is_file():raise RuntimeError('先核查A/A')
    base,agent,factory=rsi_single.build()
    for stage,seed,i in order():
        gate()
        get(base,agent,factory.for_split('train' if stage=='early' else 'test'),stage,seed,i)
        # 观察采集完成后按既定方案交接。调度器就绪时可提前交接。
        if (ROOT/'start_main').exists():break
    print('观察批次交接',time.ctime())
    while not (ROOT/'start_main').exists():
        gate();time.sleep(10)
    sys.path.insert(0,str(ROOT/'control'))
    from drive_run import run
    run(base,agent,factory)
