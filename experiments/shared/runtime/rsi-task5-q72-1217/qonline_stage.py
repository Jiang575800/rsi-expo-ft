"""Q72 native callbacks. Import only. No scheduler / training entry point."""
import time,os,json,copy
from pathlib import Path
import numpy as np
from qonline import Book,need,fixed,pilot,afford,regressed,validate,FINAL,valid
from qonline_native import (BASE,STEP,DEMOS,ROOT,load,pack,digest,write,counts,one_update,
                            FrozenReference,restore,seal,fingerprint,replay_digest)
def accrue(h,steps):
    need(not h.get('pending') and 0<steps<=200,'must drain prior complete episode')
    h['eligible_steps']+=steps
    h['pending'],h['update_remainder']=divmod(h['update_remainder']+steps,40)
    return h['pending']
def charge(h):
    need(h['pending']>0,'unearned update')
    h['pending']-=1;h['updates']+=1

def allow(ev,now):
    try:
        data={int(s):{int(k):v for k,v in row.items()} for s,row in ev['fixed'].items()}
        if not fixed(data,ev['repeat'],ev['disturbance_ok']) or ev['restore_ok'] is not True:return False
        n=ev['previous'];t=ev['target']
        if ev['arm'] not in ('B','L','R') or len(ev['receipt'])!=64 or not (1797514091<=now<FINAL):return False
        if ev['common_step_cap']!=40*t+200 or not afford(t,ev['costs'],now) or any(x[0]!=n for x in ev['costs']):return False
        if n==0:return t==32
        if n==32:return t==80 and ev['engineering'] is True
        if n in (80,128):
            return t==pilot(n,ev['base'],ev['expo'],ev['engineering'],ev['exposure'],ev['enough'])
        return ({192:384,384:512,512:640}.get(n)==t and len(ev['history'])>=2 and
                all(valid(r) for r in ev['history']) and not regressed(ev['history']) and ev['primary'] in (192,384,512,640)
                and (t<=ev['primary'] or ev.get('extra') is True))
    except (TypeError,KeyError,ValueError,IndexError):return False

def edges(rows,phase_fn):
    need(len(rows)>0 and callable(phase_fn),'missing frozen phase rule')
    e=list(map(int,phase_fn(np.stack([x['observations']['state'] for x in rows]),
                             np.stack([x['actions'] for x in rows]))))
    need(len(e)==3 and sorted(e)==e and e[0]>=0 and e[-1]<=len(rows),'stage edges')
    return e

def audit_phase(phase_fn,plan):
    from qscore import logs,episode
    records=logs(BASE)
    for j in plan['split']['train_online']:
        st,act=episode(BASE,records[j])
        need(list(map(int,phase_fn(st,act)))==plan['split']['online_edges'][str(j)],'phase implementation changed')

def score(book,ref,agent,j,lo,rows,bounds,version,folder):
    need(agent is not None and counts(agent)['actor']==version,'Q advanced since episode')
    rec=ref.episode(agent,j,rows,bounds,version)
    book.add(j,lo,len(rows),version,version,[(x['start'],x['phase'],x['adv']) for x in rec])
    write(folder/f'qonline-score-{j:05}.json',dict(edges=bounds,rows=rec,ledger=book.data['episodes'][-1]))

def stock(ref,agent,phase_fn,folder,seed):
    from qscore import read_step,logs
    plan=load(ROOT/'plan.json')
    audit_phase(phase_fn,plan)
    b=Book(DEMOS,seed);entries=logs(BASE)
    need(len(entries)==180 and entries[180]['step']==STEP,'stock history mismatch')
    excluded=set(plan['split']['val_online']+plan['split']['val_seen_online'])
    for j,e in entries.items():
        if not e['success']:continue
        lo=e['step']-e['steps']
        if j in excluded:
            # Historical holdouts cannot determine a threshold or a mask.
            b.exclude(j,DEMOS+lo,e['steps'],743)
            continue
        rows=[]
        for i in range(lo+1,e['step']+1):
            obs,act,_,done=read_step(BASE,i)
            need(done==(i==e['step']),'stock boundary')
            rows.append(dict(observations=obs,actions=act))
        score(b,ref,agent,j,DEMOS+lo,rows,edges(rows,phase_fn),743,folder)
    return b

def evaluate(agent,task,folder,n):
    from expo_ft import libero_driver as drv
    from expo_ft.env.libero_pro_adapter import LiberoProEnv,episode_step_limit
    need(list(task.config.test_init_ids)==list(range(20,50)) and episode_step_limit(task.config,'test')==200,'evaluation contract')
    for base in [True,False]:
        rows=[]
        class Env(LiberoProEnv):
            def record(self):
                for k,v in [('in','入屉'),('close','关屉')]:
                    if self.r[v] is None and self._sim.env._eval_predicate(self.goals[k]):self.r[v]=self.r['步']
            def reset(self,init_id=None):
                obs=super().reset(init_id)
                self.goals={g[0].lower():g for g in self._sim.env.parsed_problem['goal_state']}
                self.r={'初态':int(init_id),'入屉':None,'关屉':None,'步':0}
                rows.append(self.r);self.record()
                return obs
            def step(self,a):
                out=super().step(a);self.r['步']+=1;self.record();return out
        result=drv.evaluate(agent.cache_infer_params(),[task],30,42,5,'test',sft_only=base,env_factory=Env)
        need(not result['teacher_calls'] and [r['初态'] for r in rows]==list(range(20,50)),'eval identity')
        for r,t in zip(rows,result['tasks'][task.id]['trials'],strict=True):
            need((r['初态'],r['步'])==(t['init_id'],t['steps']) and 0<r['步']<=200,'trial mismatch')
            r['整任务成功']=bool(t['success']);r['超时']=not t['success'] and r['步']==200
        write(folder/('qonline-base.json' if base else 'qonline-expo.json'),
              {'逐局':rows,'更新':n,'整任务成功':sum(r['整任务成功'] for r in rows),'基础策略':base})

def stage(template,processor,task,manager,save,folder,phase_fn,ev,source=BASE,step=STEP):
    """Called only inside the approved native single-task worker, fresh folder for each tier."""
    need(allow(ev,time.time()),'offline or pilot gate blocked')
    need(folder.resolve().is_relative_to(ROOT) and not folder.is_symlink() and not (ROOT/'STOP').exists(),'run path')
    need(task.id=='libero90_task_5' and template.replan_steps==5 and template.discount==.99
         and template.N==8 and template.num_qs==10 and template.num_min_qs==2,'task or scorer mismatch')
    import jax
    from expo_ft import libero_driver as drv
    from expo_ft.env.libero_pro_adapter import LiberoProEnv,episode_step_limit
    from expo_ft.data.replay_buffer import save_replay_buffer_transition
    arm=ev['arm'];target=ev['target'];rb=processor.replay_buffer
    need(rb._capacity>DEMOS+STEP+ev['common_step_cap'] and episode_step_limit(task.config,'train')==200,'capacity')
    need((source==BASE)==(ev['previous']==0),'parent mismatch')
    started=time.monotonic()
    ref=FrozenReference(template,rb)
    a,h,aux,combine=restore(template,processor,source,step)
    need(h['updates']==743+ev['previous'] and h.get('q72_arm',arm)==arm,'cross-arm resume')
    need(h['settings']['timeout_target'] in ('terminal_zero','legacy_skip'),'timeout recipe')
    identity=dict(learner=fingerprint(a),replay=replay_digest(rb),host=digest(pack(h)))
    need(identity==ev['parent_identity'],'unverified starting state')
    write(folder/'qonline-origin.json',dict(identity=identity,decision=ev,historical_exposure=True))
    a=a.cache_infer_params()
    cost=dict(restore=time.monotonic()-started,score=0.,collection=0.,update=0.,evaluation=0.,save=0.)
    t=time.monotonic()
    if source==BASE:
        book=stock(ref,a,phase_fn,folder,42)
    else:
        book=Book.restore(h['q72_book'])
        # Each continuation gets its own immutable copy of the Q72-only replay suffix.
        import shutil
        buf=folder/'checkpoints/buffers';buf.mkdir(exist_ok=False,parents=True)
        for i in range(STEP+1,step+1):
            name=f'{i:012d}.pkl'
            shutil.copyfile(source/'checkpoints/buffers'/name,buf/name)
    cost['score']+=time.monotonic()-t
    check_rows(rb,book)
    h.setdefault('pending',0)
    h.setdefault('q72_draws',[])
    verify_draws(h)
    while h['updates']<743+target:
        need(time.time()<FINAL and not any((ROOT/x).exists() for x in ('STOP','PAUSE')),'budget or stop')
        if h['pending']:
            t=time.monotonic()
            a,combine,m,stats=one_update(a,processor,combine,book,arm)
            charge(h)
            h['optimizer_updates']=counts(a)
            for k in ['filter_skipped_updates','filter_valid_rows','td_denoised_trajectories']:h[k]+=int(m[k])
            h['used_main_windows']+=65;h['used_critic_samples']+=1300
            h['last_losses']={k:float(v) for k,v in m.items() if k.endswith('loss') and np.ndim(v)==0}
            for k,v in rb.v4_draw_counts.items():h['draw_counts'][k]=h['draw_counts'].get(k,0)+int(v)
            stats.update(update=h['updates']-743,seconds=time.monotonic()-t)
            h['q72_draws'].append(stats);cost['update']+=stats['seconds']
            validate(h)
            write(folder/f"qonline-draw-{stats['update']:04}.json",stats)
            continue
        t=time.monotonic()
        ep=h['episode'];lo=len(rb);version=h['updates'];rows=[]
        need(h['step']-STEP+200<=ev['common_step_cap'],'would exceed common cap')
        if a._infer_cache is None:a=a.cache_infer_params()
        env=LiberoProEnv(task.config,split='train',seed=42+ep)
        processor.on_episode_start()
        def sample(obs):
            nonlocal a
            plan,a,_=a.sample_actions(dict(obs,rsi_task_id=0))
            return plan
        def record(row):
            row['observations']['rsi_task_id']=0
            rows.append(copy.deepcopy(row));processor.insert_transition(row)
            h['step']+=1
            save_replay_buffer_transition(folder/'checkpoints',row,step=h['step'])
        episode_id=f'ep-{ep:09d}'
        try:
            info=drv.collect_episode(env,sample,5,200,episode_id,record,timeout_target=h['settings']['timeout_target'])
            info['init_id']=int(env.last_init_id)
        finally:env.close()
        need(info['complete'] and info['steps']==len(rows),'partial episode')
        processor.on_episode_done(info['success']);h['episode']+=1;h['completed_episodes']+=1
        h['completed'][0].append(episode_id);h['online_successes']+=int(info['success'])
        cost['collection']+=time.monotonic()-t
        if info['success']:
            t=time.monotonic()
            score(book,ref,a,ep+1,lo,rows,edges(rows,phase_fn),version,folder)
            cost['score']+=time.monotonic()-t
        accrue(h,len(rows))
        write(folder/f'qonline-episode-{ep+1:05}.json',dict(info=info,step=h['step'],pre_q=version,pending=h['pending']))
    check_rows(rb,book);verify_draws(h)
    t=time.monotonic();seal(folder,manager,save,a,h,processor,aux,combine,book,arm)
    cost['save']=time.monotonic()-t
    t=time.monotonic();evaluate(a,task,folder,target);cost['evaluation']=time.monotonic()-t
    write(folder/'qonline-result.json',dict(arm=arm,target=target,step=h['step'],actual_steps=h['step']-STEP,
          pending=h['pending'],remainder=h['update_remainder'],cost=cost,new_success=h['online_successes']-94,
          new_masked=sum(x['new_masked'] for x in h['q72_draws']),new_online=sum(x['new_online'] for x in h['q72_draws'])))

def check_rows(rb,book):
    demos=book.data['demos']
    mask=np.zeros(len(rb),bool);mask[:demos]=True
    for r in book.data['episodes']:
        lo,hi=r['lo'],r['hi']
        need(demos<=lo<hi<=len(rb) and rb.dataset_dict['dones'][lo-1] and
             rb.dataset_dict['dones'][hi-1] and not rb.dataset_dict['dones'][lo:hi-1].any(),'cross episode')
        mask[lo:hi]=True
    need(np.array_equal(mask,rb.dataset_dict['is_success'][:len(rb)]),'unaccounted replay rows')

def verify_draws(h):
    rows=h['q72_draws']
    need(len(rows)==h['updates']-743,'exposure history')
    for i,r in enumerate(rows,1):
        need(r['update']==i and r['total']==650 and
             0<=r['new_masked']<=r['new_online']<=r['online']<=650 and
             r['new_masked']<=r['masked']<=r['online'],'invalid dose or ordering')
