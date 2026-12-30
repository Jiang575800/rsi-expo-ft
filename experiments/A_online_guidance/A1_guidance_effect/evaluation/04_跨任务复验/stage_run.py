"""阶段切换配对试验。原生任务成功判定不变，介入只换语言提示。"""
import os, random, sys, time
from contextlib import closing
from pathlib import Path
from stage_model import OUT, NEXT, REC, gate, require, s, settings, stamp

T="wooden_cabinet_1_top_region"
B="akita_black_bowl_1"
GOALS={
    1:(("close",T),("on",B,"wooden_cabinet_1_top_side")),
    5:(("in","chocolate_pudding_1",T),("close",T)),
    45:(("turnon","flat_stove_1"),("on","chefmate_8_frypan_1","flat_stove_1_cook_region")),
    63:(("on",B,"akita_black_bowl_2"),("in","akita_black_bowl_2","wooden_tray_1_contain_region")),
    2:(("in",B,T),)
}


class Goals:
    def __init__(self,env,task):
        self.task=task
        self.domain=env._sim.env
        raw=self.domain.parsed_problem['goal_state']
        lookup={tuple(str(w).lower() for w in item):item for item in raw}
        require(len(raw)==len(GOALS[task]) and set(lookup)==set(GOALS[task]),f"官方目标不符 {task} {raw}")
        self.predicates=[lookup[p] for p in GOALS[task]]
        if task==2:
            self.bowl=self.domain.objects_dict[B]
            self.fingers=self.domain.robots[0].gripper.important_geoms
            self.z0=self.z()

    def z(self):
        return float(self.domain.object_states_dict[B].get_geom_state()['pos'][2])

    def observe(self):
        values=[bool(self.domain._eval_predicate(p)) for p in self.predicates]
        if self.task==2:
            double=all(bool(self.domain.check_contact(self.fingers[f],self.bowl))
                       for f in ('left_finger','right_finger'))
            height=self.z()-self.z0
            return dict(stage=double and height>=.02-1e-12,target=values[0],both=double,delta_z=height)
        return dict(stage=values[0],target=values[1])

    def native(self,row):
        return row['target'] and (self.task==2 or row['stage'])


def first(a):
    # 每五步重规划，在最早一个最近五个物理步都完成首阶段的可操作边界介入。
    return next((t for t in range(5,a['step'],5)
                 if all(v['stage'] for v in a['rows'][t-5:t])),None)


def assert_pair(a,b,t):
    require(all(a[k]==b[k] for k in ('task','seed','init','start','origin','cap')), "配对身份不同")
    require(a['rows'][:t]==b['rows'][:t] and b['verified'] and b['cut']==t, "前缀校验失败")
    for x,y in zip(a['blocks'],b['blocks']):
        require(x['key']==y['key'] and x['step']==y['step'], "动作随机键偏移")
        if x['step']<t:
            require(x==y, "共同输入不一致")
        if x['step']==t:
            require(x['tokens']!=y['tokens'] and x['prompt']!=y['prompt'], "切换提示无效")


def rollout(model, cfg, seed, init, a=None, cut=None, length=0, frame_dir=None):
    import numpy as np
    base, agent, factory=model
    task=cfg.task_id
    main=cfg.main_command
    cap=cfg.eval_max_episode_steps
    start_time=time.monotonic()
    t=cut or 0
    require((a is None)==(cut is None) and (cut is None or
            (0<t<a['step'] and t%5==0 and length>0)), "分支计划不符")
    blocks,rows=[],[]
    with closing(factory()) as env:
        obs=env.reset(init_id=init)
        g=Goals(env,task)
        start=base.fingerprint(env,obs)
        origin=g.observe()
        recent={}
        if a is None:
            key=base.initial_key(seed,init)
        else:
            require(a['start']==start and a['origin']==origin,"同初态重复不一致")
            rows=a['rows'][:t]
            blocks=a['blocks'][:t//5]
            for v in rows:
                obs,_,done,timeout=env.step(v['action'])
                require(not done and not timeout and base.fingerprint(env,obs)==v['state'],
                        f"复演至第{v['step']}步指纹不符")
            require(all(rows[-1][k]==v for k,v in g.observe().items()), "阶段物理量不一致")
            key=np.asarray(a['blocks'][t//5]['key'],dtype=np.uint32)
            same,_=base.sample(agent,key,obs,main)
            require(len(same)==5 and all(u.tolist()==v['action'] for u,v in zip(same,a['rows'][t:t+5])),
                    "同切点主令下一动作块未逐项复现")
        trigger=None
        for k in range(t,cap,5):
            if a is None and frame_dir is not None and trigger is None:
                recent[k]=obs
                recent.pop(k-25,None)
                if k and all(v['stage'] for v in rows[-5:]):
                    trigger=k
                    for offset in (20,10,0):
                        if k-offset in recent:
                            s._atomic(frame_dir/f"{k-offset}.png",s._frame(recent[k-offset]))
            prompt=NEXT[task] if t<=k<t+length else main
            blocks.append(dict(step=k,key=key.tolist(),prompt=prompt,tokens=base.token_digest(agent,obs,prompt)))
            actions,key=base.sample(agent,key,obs,prompt)
            require(len(actions)==5, "动作块长度错")
            for n,act in enumerate(actions,k+1):
                obs,_,done,timeout=env.step(act)
                row=dict(step=n,action=act.tolist(),state=base.fingerprint(env,obs),**g.observe())
                rows.append(row)
                require(bool(done)==g.native(row) and bool(timeout)==(n==cap and not done),
                        "环境成功或截断判定不符")
                if done or timeout: break
            if done or timeout: break
    result=dict(task=task,seed=seed,init=init,cap=cap,start=start,origin=origin,step=n,success=bool(done),
                cut=cut,steps_sub=min(n-t,length),length=length,rows=rows,blocks=blocks,
                verified=a is not None,seconds=time.monotonic()-start_time)
    if a is None:
        if frame_dir is not None:
            require(first(result)==trigger,"在线阶段识别与回算不符")
    else:
        assert_pair(a,result,t)
    return result


def brief(run,anchor):
    sub=run['rows'][anchor:anchor+50] if anchor else []
    return dict(cut=run['cut'],success=run['success'],step=run['step'],steps_sub=run['steps_sub'],
                target50=any(v['target'] for v in sub) if anchor else None,
                stage_at_end=run['rows'][-1]['stage'],target_at_end=run['rows'][-1]['target'])


def pairing(task,seed):
    order=list(range(20,50))
    random.Random(777777*task+seed).shuffle(order)
    return list(zip(order[::2],order[1::2]))


def pair_run(model,cfg,seed,ij,folder,session):
    task=cfg.task_id
    saved=folder/'pairs'/f"{ij[0]}-{ij[1]}.json"
    if saved.exists():
        v=s._read(saved)
        require([x['init'] for x in v]==list(ij) and all(x['task']==task and x['seed']==seed for x in v),
                "续跑标识错误")
        return v
    fs={i:folder/session/f"{i:02d}" for i in ij}
    bases={}
    for i in ij:
        gate()
        stamp("主令",task=task,seed=seed,init=i)
        a=rollout(model,cfg,seed,i,frame_dir=fs[i]/'frames')
        s._atomic(fs[i]/'A.json',a)
        bases[i]=a
    result=[]
    for i,j in (ij,ij[::-1]):
        a=bases[i]
        t=first(a)
        other=first(bases[j])
        pool={None:a}
        arms={}
        for name,at,limit in [('A',None,0),('S',t,50),('M',other,50),('L',t,a['cap'])]:
            at=at if at is not None and at<a['step'] else None
            key=(at,min(limit,a['cap']-at)) if at is not None else None
            if key not in pool:
                gate()
                stamp("阶段分支",task=task,seed=seed,init=i,arm=name,cut=at)
                b=rollout(model,cfg,seed,i,a,at,limit)
                s._atomic(fs[i]/f"{name}.json",b)
                pool[key]=b
            arms[name]=brief(pool[key],t)
        result.append(dict(task=task,init=i,seed=seed,anchor=t,donor=j,donor_cut=other,
                           session=session,arms=arms))
    s._atomic(saved,result)
    stamp("配对完成",task=task,seed=seed,inits=ij)
    return result


def run_batch(model,task,seed,session):
    cfg,_,weight=settings(task)
    folder=OUT/'batches'/f't{task}-{seed}'
    result=folder/'result.json'
    if result.exists(): return
    protocol=dict(task=task,seed=seed,main=cfg.main_command,next=NEXT[task],weight=weight,
                  cap=cfg.eval_max_episode_steps,pairs=pairing(task,seed),stability=5,
                  goal=GOALS[task],length=50)
    s._atomic(folder/'protocol.json',protocol)
    items=[]
    for pair in pairing(task,seed):
        items.extend(pair_run(model,cfg,seed,pair,folder,session))
    items.sort(key=lambda x:x['init'])
    require([v['init'] for v in items]==list(range(20,50)),"布局缺失")
    require(all(v['arms']['S']['cut']==v['anchor'] and v['arms']['L']['cut']==v['anchor'] and
                v['arms']['M']['cut']==(v['donor_cut'] if v['donor_cut'] is not None and
                                        v['donor_cut']<v['arms']['A']['step'] else None) for v in items),
            "介入日志错误")
    s._atomic(result,dict(task=task,seed=seed,items=items))
    stamp("批次完成",task=task,seed=seed,success={k:sum(v['arms'][k]['success'] for v in items)
                                              for k in ('A','S','M','L')})
    try:
        import stage_report
        stage_report.write_report(OUT)
    except Exception:
        import traceback
        traceback.print_exc()
