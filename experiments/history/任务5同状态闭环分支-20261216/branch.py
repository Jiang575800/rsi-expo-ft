"""双关任务五步反事实。严格硬复位重演，随后用同一冻结策略和相同配对随机数闭环。"""
import functools, hashlib, struct, json, os, sys, time, random
from contextlib import closing
from multiprocessing.connection import Client
from pathlib import Path
from types import SimpleNamespace
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'baseline-code'))
from expo_ft.env.libero_pro_adapter import LiberoProEnv
gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
sock=f'/tmp/rsi-branches-1216/{gpu}.sock'
task=SimpleNamespace(**json.loads((ROOT/'baseline-180/task.json').read_text())['tasks'][0])
task.fsdp_devices=1
task.infer_gpu=task.render_gpu=0
task.image_size,task.control_hz=256,20
assert task.train_max_episode_steps==200 and task.task_id==5
plan=json.loads((OUT/'plan.json').read_text())
assert hashlib.sha256((OUT/'plan.json').read_bytes()).hexdigest()=='91cc3397ad38b53da72578d0e6a75898c514c519be9d208643bbc5847ecf169a'
data=dict(np.load(OUT/'original.npz'))
def digest(*fields):
    h=hashlib.sha256()
    for v in fields: h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()
def fingerprint(env,obs):
    sim=env._sim.sim
    d=sim.data._data
    return digest(sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,d.mocap_pos,d.mocap_quat,
                  obs['image'],obs['wrist_image'],obs['state'])
def infer(obs,seed,init,n):
    msg=struct.pack('<III',seed,init,n//5)+b''.join(obs[k].tobytes() for k in ('state','image','wrist_image'))
    with Client(sock,family='AF_UNIX') as c:
        c.send_bytes(msg)
        res=c.recv_bytes()
    return res[:8].hex(),np.frombuffer(res[8:],'<f4').reshape(5,7)
def simulate(row,rep,logged,full=False,pilot=False):
    j,t,init=row['j'],row['t'],row['init']
    seed=202612160+j*100000+t*100+rep
    actions,states=data[f'a{j}'],data[f's{j}']
    assert digest(actions)==row['sha']
    with closing(LiberoProEnv(task,split='train',seed=41+j)) as env:
        obs=env.reset(init_id=init)
        assert obs['prompt']==task.main_command
        domain=env._sim.env
        goals={p[0].lower():p for p in domain.parsed_problem['goal_state']}
        assert set(goals)=={'in','close'}
        if not full:
            for name in ('agentview_image','robot0_eye_in_hand_image'):
                ob=domain._observables[name]
                orig=ob._sensor
                @functools.wraps(orig)
                def take(cache,orig=orig,ob=ob):
                    return orig(cache) if render else ob._current_observed_value
                ob._sensor=take
        n=0
        while n<t:
            assert np.array_equal(obs['state'],states[n]),(j,n)
            render=(n==t-1)
            obs,_,done,timeout=env.step(actions[n])
            assert not done and not timeout
            n+=1
        assert np.array_equal(obs['state'],states[t]),(j,t)
        d=domain.sim.data
        pose=digest(d.qpos,d.qvel)
        assert not row['pose'] or pose==row['pose'],(j,t,pose,row['pose'])
        start=fingerprint(env,obs)
        first=t if domain._eval_predicate(goals['in']) else None
        keys=[]
        hashes=[]
        path=[]
        while n<200:
            if n==t and logged:
                block=actions[t:t+5]
                key=None
            else:
                key,block=infer(obs,seed,init,n)
            keys.append(key)
            hashes.append(digest(block))
            if n==t: initial=block.tolist()
            for action in block:
                render=(n%5==4)
                obs,_,done,timeout=env.step(action)
                n+=1
                inside=bool(domain._eval_predicate(goals['in']))
                closed=bool(domain._eval_predicate(goals['close']))
                assert done==(inside and closed)
                if inside and first is None: first=n
                if logged and n<=t+5: assert np.array_equal(obs['state'],states[n]),(j,n)
                if done or timeout: break
            path.append(fingerprint(env,obs) if render else digest(obs['state']))
            if done or timeout or (pilot and n>=t+10): break
        assert pilot or done or n==200
        return dict(seed=seed,start=start,pose=pose,keys=keys,initial=initial,hashes=hashes,path=path,
                    end=n,success=bool(done),first_in=first,inside=inside,closed=closed)
def pair(row,rep):
    tic=time.time()
    a=simulate(row,rep,True)
    b=simulate(row,rep,False)
    assert a['start']==b['start'] and a['pose']==b['pose']
    k=min(len(a['keys']),len(b['keys']))
    assert a['keys'][1:k]==b['keys'][1:k]
    return dict(j=row['j'],t=row['t'],rep=rep,gpu=gpu,logged=a,sft=b,seconds=round(time.time()-tic,3))
def pilot():
    row=[r for r in plan if r['anchor']][gpu*2]
    for logged in (True,False):
        a=simulate(row,0,logged,full=True,pilot=True)
        b=simulate(row,0,logged,pilot=True)
        print('PILOT',row['j'],row['t'],logged,a['start'],a['path'],a==b,flush=True)
        assert a==b,(a,b)
    print('OK',time.ctime())
def run(worker,total):
    import fcntl
    assert gpu==worker%3
    tasks=[]
    rng=random.Random(1216)
    ranks=list(range(len(plan)))
    rng.shuffle(ranks)
    for rep in range(18):
        rows=[r for k,r in enumerate(plan) if (rep<3 or r['anchor']) and (ranks[k]+rep)%3==gpu]
        rng.shuffle(rows)
        rows.sort(key=lambda r:not r['anchor'])
        tasks.extend((r,rep) for r in rows)
    assert len(tasks)==214
    results=OUT/'pairs'
    results.mkdir(exist_ok=True)
    for i,(row,rep) in enumerate(tasks):
        f=results/f"{row['j']:02d}-{row['t']:03d}-{rep:02d}.json"
        if f.exists(): continue
        with open(Path(sock).parent/(f.name+'.lock'),'a') as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: continue
            if f.exists(): continue
            val=pair(row,rep)
            tmp=f.with_suffix('.part')
            tmp.write_text(json.dumps(val,allow_nan=False)+'\n')
            tmp.replace(f)
            print(time.ctime(),i,f.name,val['logged']['success'],val['sft']['success'],val['seconds'],flush=True)
    print('OK',time.ctime(),worker)
if __name__=='__main__':
    if sys.argv[1]=='pilot': pilot()
    else: run(int(sys.argv[1]),int(sys.argv[2]))
