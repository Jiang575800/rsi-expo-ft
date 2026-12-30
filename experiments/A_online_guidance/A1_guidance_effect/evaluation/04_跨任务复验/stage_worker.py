"""一进程只用一套冻结权重，用两个相同种子的主令局先做数值验收。"""
import sys, signal, time, os
from contextlib import closing
from stage_model import OUT, END, build, settings, stamp, gate, require, s


def validate(model, number, session):
    base, agent, env_factory = model
    task, _, digest = settings(number)
    data=[]
    for idx in range(2):
        gate()
        stamp("主令复现核验",task=number,iteration=idx)
        with closing(env_factory()) as env:
            obs=env.reset(init_id=20)
            goals=env._sim.env.parsed_problem['goal_state']
            key=base.initial_key(4200042,20)
            trial=dict(task=number,weight=digest,goals=goals,init=20,seed=4200042,
                       start=base.fingerprint(env,obs),steps=[])
            for t in range(0,task.eval_max_episode_steps,5):
                actions,key=base.sample(agent,key,obs,task.main_command)
                for a in actions:
                    obs,_,done,timeout=env.step(a)
                    trial['steps'].append([a.tolist(),base.fingerprint(env,obs)])
                    if done or timeout: break
                if done or timeout: break
            trial['success']=bool(done)
            s._atomic(OUT/'checks'/session/f'A{idx}.json',trial)
            data.append(trial)
    require(data[0]==data[1],"同进程主令重复未对齐")
    stamp("同进程主令核验通过",task=number,steps=len(trial['steps']),goals=goals)
    s._atomic(OUT/'checks'/session/'verified.json',dict(task=number,steps=len(trial['steps']),goals=goals,ok=True))


if __name__=='__main__':
    gate()
    signal.alarm(max(1,int(END-time.time()-12)))
    number,first,last=map(int,sys.argv[1:])
    stamp("构建冻结策略",task=number,first=first,last=last)
    session=f"{number}-{time.time_ns()}-{os.getpid()}"
    model=build(number)
    validate(model,number,session)
    while not (OUT/'ready').exists():
        gate()
        time.sleep(2)
    from stage_run import run_batch
    for j in range(first,last):
        gate()
        run_batch(model,number,4200042+100*j,session)
