"""训练初态上的实时采集。并列仿真在每个决策点等待本机教师，不预取未来观测。"""
import hashlib, io, json, os, sys, time, zipfile
from contextlib import closing, ExitStack
from pathlib import Path
from PIL import Image
import numpy as np
D=Path(__file__).resolve().parent
R=D.parent
sys.path[:0]=[str(R/'v1'),str(R/'relabel1226')]
import rsi_single as u, sparse as s, audit
from sparse import _atomic as save, _read as read, require
CASES=[(12,342),(8,342),(5,342),(6,342),(9,542)]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def frame(obs):
    im=Image.new('RGB',(512,256))
    for j,k in enumerate(('image','wrist_image')):im.paste(Image.fromarray(obs[k]),(256*j,0))
    buf=io.BytesIO()
    im.save(buf,format='JPEG',quality=95,subsampling=0)
    return buf.getvalue()
def package(name,meta,payload):
    p=D/(name+'.zip')
    temp=p.with_suffix('.part')
    with zipfile.ZipFile(temp,'w') as z:
        z.writestr('meta.json',json.dumps(meta,ensure_ascii=False,allow_nan=False))
        for k,b in payload.items():z.writestr(k,b)
    temp.replace(p)
    print('已封存',name,p.stat().st_size,flush=True)
    return digest(p)
def verify():
    u.checked(R/'v1/rsi_single.py','1d61d6830f3f808b7ac4fd8d842a34d5428aef07223762a1df98725df135f096')
    u.checked(R/'v1/sparse.py','c723982113e316279e4494c745137ba94e19766a1b2dd6621236e55b189b037d')
    u.checked(R/'relabel1226/pilot.py','254296c03c433d5cfb7750078bff50b31bedc2f72fb8afb7ddb4b0cc7dfdf3ce')
    for folder,hashes in ((u.CODE,u.SOURCES),(u.ENGINE,u.MODULES)):
        for name,h in hashes.items():u.checked(folder/name,h)
    u.checked(u.CODE/'expo_ft/libero_driver.py','aaa87a8f3a45a8ce1a8247fc569f47bccbce37426f4397502f4a07a43334a904')
    u.checked(u.ASSETS/u.ASSET_ID/'norm_stats.json',u.NORM)
    plan=read(D/'plan.json')
    require(plan['menu']==dict(MAIN=s.MAIN,PUT=s.PUT,CLOSE=audit.CLOSE)
       and [plan['plan'][k] for k in ('action','first','second')]==['accept','CLOSE','PUT'],'规划与训练命令不兼容')
    task=u.task_config(u.HOLDOUT/'task1.json')
    u.configure()
    return task,plan['menu']
def history(factory,base):
    frames={}; meta={}
    for seed,idx in [(342,2),(542,1)]:
        path=R/f'trials/early-{seed}/episodes/{idx:04}-C.json'
        d=read(path); i=d['init']; n=d['step']
        require((i,seed,n) in [(12,342,214),(9,542,250)],'历史轨迹不符')
        with closing(factory()) as env:
            obs=env.reset(init_id=i)
            assert base.fingerprint(env,obs)==d['start']
            frames[f'{i}-0.jpg']=frame(obs)
            for t,v in enumerate(d['rows'],1):
                obs,_,done,timeout=env.step(np.asarray(v['action'],np.float32))
                require(base.fingerprint(env,obs)==v['state'] and bool(done)==(d['success'] and t==n),'复演漂移')
                if t%5==0 or t==n:frames[f'{i}-{t}.jpg']=frame(obs)
            meta[i]=dict(n=n,source=digest(path))
    package('history',meta,frames)
def await_answer(t,h,ids):
    path=D/f'answer-g{t}.json'
    stop=time.monotonic()+1200
    while not path.exists():
        if (D/'STOP').exists() or time.monotonic()>stop:raise TimeoutError('等待视觉选令超时')
        time.sleep(.15)
    a=read(path)
    require(a['input_sha']==h and a['step']==t and sorted(map(int,a['choices']))==sorted(ids)
        and all(k in ('MAIN','PUT') for k in a['choices'].values()) and a['threads'],'教师回执不符')
    return a
def run():
    task,menu=verify()
    import task1_zero_api as base
    train=u.Factory(task,'train')
    if not (D/'history.zip').exists():history(train,base)
    base,agent,_=u.build('train')
    print('冻结策略已加载',u.WEIGHTS)
    pairs={}
    for i,seed in CASES:
        a=s.rollout(base,agent,train,i,seed,'A')
        save(D/f'base-{i}.json',a)
        pairs[i]=a
        print('主令',i,a['success'],a['step'])
    data={}; frames={}; outputs={}; active={}
    with ExitStack() as stack:
        for i,seed in CASES:
            env=stack.enter_context(closing(train()))
            obs=env.reset(init_id=i)
            sense=base.Sensors(env)
            data[i]=dict(init=i,seed=seed,arm='C',start=base.fingerprint(env,obs),
                origin=sense.read(obs),cut=None,rows=[],blocks=[],decisions=[],cap=250)
            active[i]=[env,obs,sense,base.initial_key(seed,i)]
            frames[i]={0:frame(obs)}
        for t in range(0,250,5):
            ids=[i for i in active if data[i]['cut'] is None]
            if t and ids:
                payload={f'{i}-{k}.jpg':frames[i][k] for i in ids for k in range(t-4,t+1)}
                meta=dict(step=t,ids=ids,states={i:np.asarray(active[i][1]['state']).tolist() for i in ids},
                    plan_sha=digest(D/'plan.json'),history='MAIN')
                h=package('g'+str(t),meta,payload)
                a=await_answer(t,h,ids)
                for i in ids:
                    d=data[i]; choice=a['choices'][str(i)]
                    d['decisions'].append(dict(t=t,choice=choice,input_sha=h,threads=a['threads']))
                    if choice=='PUT':d['cut']=t
                print('在线决策',t,a['choices'])
            for i in list(active):
                env,obs,sense,key=active[i]
                d=data[i]; cut=d['cut']
                prompt=menu['PUT'] if cut is not None and t<cut+50 else menu['MAIN']
                d['blocks'].append(dict(step=t,key=key.tolist(),prompt=prompt,tokens=base.token_digest(agent,obs,prompt)))
                actions,key=base.sample(agent,key,obs,prompt)
                assert len(actions)==5
                for act in actions:
                    obs,_,done,timeout=env.step(act)
                    n=len(d['rows'])+1
                    row=dict(step=n,action=act.tolist(),prompt=prompt,state=base.fingerprint(env,obs),**sense.read(obs))
                    assert bool(done)==(row['closed'] and row['placed']) and bool(timeout)==(n==250 and not done)
                    d['rows'].append(row)
                    frames[i][n]=frame(obs)
                    if done or timeout:break
                if done or timeout:
                    d.update(step=n,success=bool(done),end='成功' if done else '超时',
                        put_steps=sum(v['prompt']==menu['PUT'] for v in d['rows']))
                    pair=s.check_pair(pairs[i],d)
                    save(D/f'guided-{i}.json',d)
                    print('引导完成',i,cut,n,done,pair)
                    outputs[i]=dict(n=n,source=digest(D/f'guided-{i}.json'))
                    del active[i]
                else:active[i]=[env,obs,sense,key]
            if not active:break
    assert len(outputs)==len(CASES)
    package('episodes',outputs,{f'{i}-{j}.jpg':im for i,fs in frames.items() for j,im in fs.items()
                              if j%5==0 or j==outputs[i]['n']})
    package('records',dict(weight=u.WEIGHTS,plan=digest(D/'plan.json'),cases=CASES),
            {p.name:p.read_bytes() for p in list(D.glob('guided-*.json'))+list(D.glob('base-*.json'))})
    (D/'worker.done').write_text(str(time.time()))
if __name__=='__main__':run()
