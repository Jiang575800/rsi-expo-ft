"""按原 stage_worker 的顺序连续两次重放 20 号布局主令，核对新进程与原进程。"""
from contextlib import closing
def check(model,cfg,archive,s,root):
    base,agent,factory=model
    a=archive[20][0]
    runs=[]
    for k in range(2):
        steps=[]
        with closing(factory()) as env:
            obs=env.reset(init_id=20)
            key=base.initial_key(4200042,20)
            s.require(base.fingerprint(env,obs)==a['start'],'预热起点变化')
            for t in range(0,250,5):
                acts,key=base.sample(agent,key,obs,cfg.main_command)
                for act in acts:
                    obs,_,done,timeout=env.step(act)
                    steps.append([act.tolist(),base.fingerprint(env,obs)])
                    if done or timeout:break
                if done or timeout:break
        runs.append(steps)
        print('预热主令',k,len(steps),done,flush=True)
    s.require(runs[0]==runs[1],'两次主令有差异')
    ref=[[v['action'],v['state']] for v in a['rows']]
    identical=ref==steps
    s._atomic(root/'warm.json',dict(same=identical,steps=steps,repeat=True),update=True)
    print('同进程重复通过，主令全局与旧档相同',identical,flush=True)
    return identical
