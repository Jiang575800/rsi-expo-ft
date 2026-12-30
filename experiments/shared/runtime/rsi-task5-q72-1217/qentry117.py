def native112(source):
    assert hashlib.sha256(source.encode()).hexdigest()=='70230e1129768799efe9c90aff8961c782c3a04085a5064c694c8e213ef2105f'
    fn=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='train_step')
    t=ast.get_source_segment(source,fn)
    assert t.count('main_loss = jnp.mean(chunked_loss)')==1 and t.count('observation, actions = batch')==1
    return t.replace('observation, actions = batch','observation, actions, factors = batch').replace('main_loss = jnp.mean(chunked_loss)','assert factors.shape == chunked_loss.shape\n        main_loss = jnp.mean(chunked_loss * factors.astype(chunked_loss.dtype))')
def weighted112(agent,batch,weights):
    import copy,jax,functools
    from expo_ft.agents.vla import pi05
    a=agent.actor
    ns=vars(pi05).copy()
    exec(compile(native112(P(pi05.__file__).read_text()),'<weighted112>','exec'),ns)
    step=jax.jit(functools.partial(ns['train_step'],a.train_config),
        in_shardings=(a.replicated_sharding,a.train_state_sharding,a.data_sharding),
        out_shardings=(a.train_state_sharding,a.replicated_sharding),donate_argnums=(1,))
    obj=copy.copy(a)
    obj.train_step=lambda key,state,data:step(key,state,(*data,weights))
    out,info=agent.replace(actor=obj).update_actor(batch)
    return out.replace(actor=a),info
def diagnostic112(agent,metrics,fp):
    import jax,numpy as np
    return dict(parts={k:fp(getattr(agent,k)) for k in ('actor_train_state','target_actor_params','critic','edit_actor','temp','filter_critic','rng')},
                metrics={k:float(v) for k,v in jax.device_get(metrics).items() if np.size(v)==1 and np.isfinite(v).all()})

"""CPU-verifiable adapter for native EXPO. No launch or replay writes."""
import ast,hashlib,textwrap
SOURCE='016d771c8e969ad2cb4f47371b63bbcb72027ed1e7e4b4b760140b9edbf2b2e5'
def expert_weights(positions,demo_end,real_end):
    import numpy as np
    p=np.asarray(positions)
    if p.shape!=(65,10) or p.dtype.kind not in 'iu' or not 0<demo_end<=real_end or (p<0).any() or (p>=real_end).any():
        raise ValueError('unverified replay positions')
    mask=p<demo_end
    if not mask.any() or (mask!=mask[:,:1]).any():raise ValueError('empty expert batch or mixed origin')
    return (mask*(650/int(mask.sum()))).astype('float32')
def frozen(agent,split):
    # Native update_actor uses key, rng = split(rng, 2).
    _,rng=split(agent.rng,2)
    return agent.replace(rng=rng),{}
def adapter(source,arm):
    if hashlib.sha256(source.encode()).hexdigest()!=SOURCE:raise ValueError('source mismatch')
    cls=next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef) and x.name=='EXPOLearner')
    f=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='_update_jit')
    raw=textwrap.dedent('\n'.join(source.splitlines()[f.decorator_list[0].lineno-1:f.end_lineno]))
    hook='new_agent.update_actor(actor_batch, sub_actor_batch, lambda_sub)'
    if raw.count(hook)!=1:raise ValueError('actor hook')
    if arm=='original':return raw
    if arm=='freeze':return raw.replace(hook,'frozen(new_agent, jax.random.split)')
    if arm not in ('expert','identity'):raise ValueError('arm')
    copy='actor_batch = actor_batch.copy()'
    if raw.count(copy)!=1:raise ValueError('success batch')
    end='return new_agent, {**actor_info, **critic_info}'
    assert raw.count(end)==1
    raw=raw.replace(end,"return new_agent.actor_train_state, new_agent.target_actor_params, {k:v for k,v in actor_info.items() if k.startswith('actor_')}")
    return raw.replace(copy,copy+'\n        weights107 = actor_batch.pop("weights107")').replace(hook,'masked_update(new_agent, actor_batch, weights107)')
"""Native replay audit for a single task before wraparound. No mutation."""
def actor_draw(rb, starts, arm):
    import numpy as np
    i=np.asarray(starts)
    n=rb._size
    d=rb._v4_demo_count
    if not (rb._action_horizon==10 and rb._replan_steps==5 and
            d is not None and 0<d<=n<rb._capacity and rb._insert_index==n):
        raise ValueError('buffer recipe or wraparound')
    if i.dtype.kind not in 'iu' or i.shape!=(65,) or (i<0).any() or (i>=n-5).any():
        raise ValueError('invalid actor draw')
    i=i.astype(np.int64)
    done=np.asarray(rb.dataset_dict['dones'][:n])
    ok=np.asarray(rb.dataset_dict['is_success'][:n])
    if done.shape!=(n,) or ok.shape!=(n,) or not done[d-1] or not done[-1] or not ok[i].all():
        raise ValueError('unsealed boundary or non-success')
    ends=np.flatnonzero(done)
    end=ends[np.searchsorted(ends,i)]
    raw=i[:,None]+np.arange(10)
    pos=np.minimum(raw,end[:,None])
    demo=i<d
    if not np.all((pos<d)==demo[:,None]):raise ValueError('cross-origin')
    stats=dict(experts=int(demo.sum()),padded=int((raw>pos).sum()),expert_padded=int((raw[demo]>pos[demo]).sum()))
    if arm=='expert' and not demo.any():arm='freeze'
    if arm=='expert':w=expert_weights(pos,d,n)
    elif arm=='identity':w=np.ones((65,10),np.float32)
    elif arm in ('original','freeze'):w=None
    else:raise ValueError('arm')
    return arm,w,stats,pos
def draw109(p,key,arm):
    import numpy as np
    if not (p.actor_success_only and p.offline_ratio==0 and p.batch_size==65 and p.utd_ratio==20 and not p.use_dagger_hil_sampling):
        raise ValueError('recipe')
    rb=p.replay_buffer
    orig=rb._audit_v4_draw
    if '_audit_v4_draw' in vars(rb):raise ValueError('nested audit')
    rows=[]
    def trace(indices,batch,success_only):
        if success_only:rows.append(np.array(indices,copy=True))
        return orig(indices,batch,success_only)
    rb._audit_v4_draw=trace
    try:td,actor,key=p.next_batch(key)
    finally:del rb._audit_v4_draw
    if len(rows)!=1 or actor is None or len(td['actions'])!=1300 or len(actor['actions'])!=65:
        raise ValueError('invalid draw')
    actual,w,info,pos=actor_draw(rb,rows[0],arm)
    info.update(request=arm,actual=actual,positions=hashlib.sha256(pos.tobytes()).hexdigest())
    return td,actor,key,w,info

def check109(before,after,info,metrics):
    import numpy as np
    skip=metrics['filter_skipped_updates']
    if not 0<=skip<=20 or int(skip)!=skip:raise ValueError('filter')
    expected=dict(actor=int(info['actual']!='freeze'),editor=1,temperature=1,critic=20,filter=20-int(skip))
    if {k:after[k]-v for k,v in before.items()}!=expected:raise ValueError('counter')
    if not all(np.isfinite(v).all() for k,v in metrics.items() if k.endswith('loss')):raise ValueError('loss')

def compose113(native,metrics,actor_state,target,actor_metrics):
    keys={k for k in metrics if k.startswith('actor_')}
    need(not actor_metrics or set(actor_metrics)==keys,'actor metric contract')
    return native.replace(actor_train_state=actor_state,target_actor_params=target),dict({k:v for k,v in metrics.items() if k not in keys},**actor_metrics)

def update109(a,p,key,arm,variants,counts):
    import jax,numpy as np
    from qcheck_eval import fingerprint
    need(a.actor_success_only and len(jax.devices())==2,'pair')
    td,actor,key,w,info=draw109(p,key,arm)
    a=a.replace(_infer_cache=None,rng=jax.device_put(a.rng,a.actor.replicated_sharding))
    before=counts(a)
    first=info['actual']=='original' and before['critic']==0
    if first:
        frozen_inputs=fingerprint((td,actor,a.rng))
        w=np.ones((65,10),np.float32)
    if w is not None:
        need(first or info['actual']=='expert','arm')
        need(w.shape==(65,10) and np.isfinite(w).all() and np.min(w)>=0 and np.isclose(w.sum(),650),'weights')
        test=dict(actor,weights107=jax.device_put(w,a.actor.data_sharding))
        state,target,am=variants['expert'](a,a,td,20,test,None,0.)
        need('actor_loss' in am and int(state.step)==before['actor']+1,'weighted update')
        info['effective_windows']=int((w[:,0]>0).sum())
        if not first:need(info['effective_windows']==info['experts'],'exposure')
    native,m=a.update(a,td,20,actor,refresh_infer_cache=False)
    if info['actual']=='freeze':
        out,m=compose113(native,m,a.actor_train_state,a.target_actor_params,{})
    elif info['actual']=='expert':
        out,m=compose113(native,m,state,target,am)
    else:
        need(info['actual']=='original','arm')
        out=native
    if first:
        check,metrics=compose113(native,m,state,target,am)
        check109(before,counts(check),dict(actual='identity'),jax.device_get(metrics))
        ident=fingerprint(check.replace(_infer_cache=None))
        detail=diagnostic112(check,metrics,fingerprint)
        observed=fingerprint(native.replace(_infer_cache=None))
        ref=diagnostic112(native,m,fingerprint)
        actor_exact=fingerprint(am)==fingerprint({k:v for k,v in m.items() if k.startswith('actor_')})
        del check,metrics,state,target,test,am
        need(frozen_inputs==fingerprint((td,actor,a.rng)),'input mutation')
        proof=P(__file__).resolve().parent.parent/'rsi-task5-force-1218/cross67/online117'
        write(proof/'identity.json',dict(scope='shared_native_td',inputs=frozen_inputs,masked=ident,native=observed,masked_detail=detail,native_detail=ref,actor_metrics_exact=actor_exact))
        need(observed==ident and detail==ref and actor_exact,'constant weights diverged')
        control=np.ones((65,10),np.float32)
        control[::2]=0.
        control*=650/control.sum()
        test=dict(actor,weights107=jax.device_put(control,a.actor.data_sharding))
        changed,ctarget,cm=variants['expert'](a,a,td,20,test,None,0.)
        changed_sha=fingerprint(changed)
        need(changed_sha!=ref['parts']['actor_train_state'] and np.isfinite(float(cm['actor_loss'])),'weight sensitivity')
        del changed,ctarget,cm,test
        again,mm=a.update(a,td,20,actor,refresh_infer_cache=False)
        check109(before,counts(again),dict(actual='original'),jax.device_get(mm))
        other=diagnostic112(again,mm,fingerprint)
        diff=sorted(k for k,v in ref['parts'].items() if other['parts'][k]!=v)
        repeat=fingerprint(again.replace(_infer_cache=None))
        write(proof/'repeat.json',dict(scope='independent_native',native=observed,repeat=repeat,negative_actor=changed_sha,different=diff,other=other))
        need(set(diff)<=set(('critic','edit_actor','temp','filter_critic')) and frozen_inputs==fingerprint((td,actor,a.rng)),'unexpected native drift')
        need(observed==fingerprint(out.replace(_infer_cache=None)),'native mutated')
        info.update(same_transition=frozen_inputs,identity_sha=ident,native_repeat_exact=observed==repeat,negative_sha=changed_sha)
    m=jax.device_get(m)
    check109(before,counts(out),info,m)
    return out,key,m,info

import hashlib,os
PIN='0cc847e05f84c1310694b5a7df14bdfedd4bf598ebd35e3ba8bf7ca6f1004a51'
def schedule110(state,earned,limit):
    n=state['updates']
    pending=state.get('pending110',0)+earned
    if min(n,pending,earned)<0 or n>limit or state['eligible_steps']!=40*(n+pending)+state['update_remainder'] or not 0<=state['update_remainder']<40:
        raise ValueError('unbalanced update ledger')
    take=min(limit-n,pending)
    state['pending110']=pending-take
    return take

def verify110(state,arm,counts):
    if state['settings']['arm110']!=arm or counts!=state['optimizer_updates']:
        raise ValueError('restore identity')
    n=state['updates']
    if counts['critic']!=20*n or counts['editor']!=n or counts['temperature']!=n or counts['filter']!=20*n-state['filter_skipped_updates']:
        raise ValueError('RL counters')
    if counts['actor']!=n-state['frozen110'] or not 0<=counts['actor']<=n or (arm=='freeze' and counts['actor']) or (arm in ('original','identity') and counts['actor']!=n):
        raise ValueError('VLA counters')
    if state['used_main_windows']!=65*n or state['used_critic_samples']!=1300*n:
        raise ValueError('draw counts')
    schedule110(dict(state),0,n)

def driver110(src):
    if hashlib.sha256(src.encode()).hexdigest()!=PIN:raise ValueError('pair driver')
    def patch(a,b):
        nonlocal src
        if src.count(a)!=1:raise ValueError(a)
        src=src.replace(a,b)
    patch('    state = dict(\n        step=0,','''    guard110()
    if not (filtered and not enabled and flags.fsdp_devices==2 and flags.step_interval==40 and flags.batch_size==65 and flags.utd_ratio==20 and flags.checkpoint_model and flags.checkpoint_buffer and not update_budget and not flags.libero_eval_only):
        raise ValueError('unsupported recipe')
    settings['arm110']=arm110
    state = dict(
        frozen110=0,pending110=0,step=0,''')
    a=src.index('            batch, main, combine_rng = processor.next_batch')
    b=src.index('            # Surface numerical failures',a)
    src=src[:a]+'''            guard110()
            steps_before = optimizer_steps(agent)
            agent,combine_rng,metrics,meta110=update109(agent,processor,combine_rng,arm110,variants110,counts110)
            state['frozen110']+=int(meta110['actual']=='freeze')
'''+src[b:]
    patch('expected = dict(critic=flags.utd_ratio, actor=1,','expected = dict(critic=flags.utd_ratio, actor=int(meta110["actual"]!="freeze"),')
    patch('state["used_critic_samples"] += len(batch["actions"])','state["used_critic_samples"] += 1300')
    patch('state["used_main_windows"] += len(main["actions"])','state["used_main_windows"] += 65')
    patch('outer_seconds=elapsed, **draws','outer_seconds=elapsed, audit110=meta110, **draws')
    patch('    while not training_budget_reached(state, flags.max_steps, episode_budget):','''    guard110()
    verify110(state,arm110,counts110(agent))
    boundary110("initial",agent,processor,state)
    if state['pending110']:
        state['resumed110']=update(schedule110(state,0,limit110))
    while state['updates']<limit110 and not training_budget_reached(state, flags.max_steps, episode_budget):
        guard110()''')
    patch('            info["outer_updates"] = update(count)','''            count=schedule110(state,count,limit110)
            info["outer_updates"] = update(count)''')
    patch('        if flags.checkpoint_model and (\n            training_budget_reached','''        if flags.checkpoint_model and (
            state['updates']==limit110 or training_budget_reached''')
    patch('        manager.wait_until_finished()\n\n    guard110()', '''        manager.wait_until_finished()
        verify110(state,arm110,counts110(agent))
        boundary110("saved",agent,processor,state)

    guard110()''')
    patch('    if not single_task and not state["updates"]:', '''    if state["updates"]!=limit110 or state["last_save"]!=state["step"]:raise RuntimeError("incomplete pilot")
    verify110(state,arm110,counts110(agent))
    boundary110("final",agent,processor,state)
    if not single_task and not state["updates"]:''')
    return src
def bind110(driver,model,masked_update,arm,guard,boundary,limit=32):
    import jax
    if arm not in ('original','identity','expert','freeze') or limit!=32:raise ValueError('pilot only')
    def guard110():
        guard()
        if [os.getenv(k) for k in ('CUDA_VISIBLE_DEVICES','EXPO_FSDP_DEVICES','MUJOCO_EGL_DEVICE_ID','CUDA_DEVICE_ORDER')]!=['0,1','2','1','PCI_BUS_ID'] or len(jax.devices())!=2:
            raise RuntimeError('pair config')
    guard110()
    from pathlib import Path
    def counts110(a):
        return dict(actor=int(a.actor_train_state.step),editor=int(a.edit_actor.step),
                    critic=int(a.critic.step),temperature=int(a.temp.step),filter=int(a.filter_critic.step))
    variants={}
    source=Path(model.__file__).read_text()
    for name in ('expert',):
        ns=dict(vars(model),masked_update=masked_update,frozen=frozen)
        exec(compile(adapter(source,name),'<pilot-'+name+'>','exec'),ns)
        variants[name]=ns['_update_jit']
    scope=dict(vars(driver),arm110=arm,limit110=limit,guard110=guard110,boundary110=boundary,
               counts110=counts110,variants110=variants,schedule110=schedule110,verify110=verify110,update109=update109)
    tree=ast.parse(driver110(Path(driver.__file__).read_text()))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_training')
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<pilot110>','exec'),scope)
    return scope['run_training']

import json,os,sys,time,hashlib,ast
from pathlib import Path as P
def need(ok,msg):
    if not ok:raise ValueError(msg)
def load(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,data):
    with f.open('x') as h:
        json.dump(data,h,sort_keys=True,allow_nan=False)
        h.flush()
        os.fsync(h.fileno())
def guard111(q,c,stage,deadline,now):
    b=load(q/'budget.json')
    need(b['job']=='__RSI_JOB_PRIMARY__' and b['final']==stage['final'] and b['end']==stage['end'] and
        stage['active'] is True and stage['allocation']==[0,1] and stage['start']<=now<deadline<=stage['final']<stage['end'] and
        stage['final']-stage['start']<=stage['total'] and stage['end']-stage['final']==14400,'budget')
    need(not any((p/k).exists() for p in (q,c.parent,c,c/'pair',c/'bu106',c/'online111',c/'online112',c/'online113',c/'online114',c/'online116',c/'online117') for k in ('STOP','PAUSE')),'stop')
def check_resume(pre,actual):
    need(pre==actual,'checkpoint state mismatch')
def proof111(agent,processor,state,fp,replay):
    rb=processor.replay_buffer
    need(len(rb)==5399+state['step'] and rb._v4_demo_count==5399 and rb.dataset_dict['dones'][len(rb)-1],'replay boundary')
    return dict(step=state['step'],updates=state['updates'],actor=fp(agent.actor_train_state),
                full=fp(agent.replace(_infer_cache=None)),replay=replay(rb),
                ledger={k:state[k] for k in ('optimizer_updates','update_remainder','pending110','frozen110','eligible_steps','warmup_steps')})
def mechanism(q,c,run,arm,guard,evaluate,fp,replay,restore_only=False):
    def callback(tag,agent,processor,state):
        guard()
        n=state['updates']
        h=proof111(agent,processor,state,fp,replay)
        if state['step']:
            host=run/('host-%s.json'%state['step'])
            h['host']=sha(host)
            import numpy as np
            for name,key in load(host)['replay_rngs'].items():
                need(np.array_equal(getattr(processor,name).rng,key),'replay rng')
            path=run/('proof-%s.json'%state['step'])
            if tag=='saved':
                write(path,h)
                return
            check_resume(load(path),h)
            if restore_only:
                need(tag=='initial' and n==32,'restore target')
                write(run/'restored111.json',h)
                raise Restored111()
            if tag=='initial':return
        else:
            need(tag=='initial' and not n and not restore_only,'fresh')
            if arm!='original':
                check_resume(load(c/'online114/runs/online114_original_842'/'initial111.json'),h)
            write(run/'initial111.json',h)
        if arm=='freeze':need(h['actor']==load(run/'initial111.json')['actor'],'actor changed')
        folder=run/('eval-%03d'%n)
        folder.mkdir()
        evaluate(agent,folder,n)
        guard()
        check_resume({k:v for k,v in h.items() if k!='host'},proof111(agent,processor,state,fp,replay))
    return callback
class Restored111(Exception):pass
def extract111(f,name,ns):
    node=next(x for x in ast.parse(f.read_text()).body if isinstance(x,ast.FunctionDef) and x.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(f),'exec'),ns)
    return ns[name]

PINS111={'qonline_stage.py': 'cc700fcdd489b483ccfd2fb4c6d0699b8552a2f02427b1b282f598d1017b0074', 'qonline_native.py': '519f535b0e37febaff5cbee1c0db4a3aecd61e1893af08d4f2e93d8fe1f27a34', 'qcheck_eval.py': '09665d2633f0b049bd4930d230f858fba65fafb2a406071ea44d1e981b21a0fe', 'qmask.py': '1e4cec810e9443d80c6cbeb4f2a53291dafab8a2b70cfa2ff0eedf60075f5c73'}
def run111():
    import numpy as np
    q=P(__file__).resolve().parent
    c=q.parent/'rsi-task5-force-1218/cross67'
    p=c/'pair'
    d=c/'online117'
    stage=load(d/'active.json')
    arm=os.environ['ARM']
    name='online117_'+arm+'_842'
    run=d/'runs'/name
    if arm=='original':
        need(os.environ.get('QRESTORE')=='1','no retrain')
        name='online114_original_842'
        run=c/'online114/runs'/name
    restore=os.environ.get('QRESTORE')=='1'
    deadline=int(os.environ['QDEADLINE'])
    def guard():
        guard111(q,c,stage,deadline,time.time())
        need(sha(q/'qentry117.py')==stage['entry'] and arm in stage['arms'],'entry')
        need(any('FLOCK' in l and l.split()[4]==str(os.getppid()) and l.split()[5].endswith(':'+str((q/'q72.lock').stat().st_ino)) for l in P('/proc/locks').read_text().splitlines()),'executor')
    guard()
    need([os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','EXPO_FSDP_DEVICES','MUJOCO_EGL_DEVICE_ID','CUDA_DEVICE_ORDER')]==['0,1','2','1','PCI_BUS_ID'],'devices')
    need(run.resolve()==run and run.exists()==restore,'no overwrite')
    if restore:
        need((run/'training-summary.json').is_file() and not (run/'restored111.json').exists(),'restore stage')
    for f,h in load(p/'矩阵.json')['pins_pair'].items():need(sha(q.parent/f)==h,'pair code')
    for f,h in PINS111.items():need(sha(q/f)==h,'dependencies')
    base=P('/trisol/output/rsi-next-task5-prep-1210')
    args=load(base/'baseline-180/启动配置.json')['命令'][3:]
    drop={'--output_dir','--run_name','--seed','--fsdp_devices','--libero_manifest','--keep_period'}
    args=[a for a in args if a.split('=')[0] not in drop]
    need(not any(a.startswith(('--overwrite','--resume','--decision_enabled','--hindsight_enabled')) for a in args),'flags')
    sys.argv=[sys.argv[0],*args,'--seed=842','--fsdp_devices=2','--libero_manifest='+str(p/'task.json'),'--keep_period=1','--output_dir='+str(run.parent),'--run_name='+name]+(['--resume'] if restore else [])
    os.environ.update(WANDB_MODE='disabled',WANDB_DISABLED='true',RSI_RENDER_REPORT=str(d/(name+('.restore' if restore else '')+'.egl.json')))
    os.environ['XLA_FLAGS']=(os.environ.get('XLA_FLAGS','')+' --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true').strip()
    sys.dont_write_bytecode=True
    os.chdir(base/'baseline-code')
    sys.path.insert(0,str(base/'baseline-code'))
    import expo_ft
    sys.path.insert(0,str(p))
    expo_ft.__path__.insert(0,str(p/'expo_ft'))
    import train_pi_robo as main
    from expo_ft import libero_driver as driver
    from expo_ft.agents.alg import expo_ft as model
    masked_update=weighted112
    need(P(main.__file__).resolve()==p/'train_pi_robo.py' and P(driver.__file__).resolve()==p/'expo_ft/libero_driver.py','paths')
    fp=extract111(q/'qcheck_eval.py','fingerprint',dict(hashlib=hashlib,require=need))
    replay=extract111(q/'qonline_native.py','replay_digest',dict(hashlib=hashlib,np=np,need=need))
    ev=extract111(q/'qonline_stage.py','evaluate',dict(need=need,write=write))
    def wrapper(flags,tasks,agent,processor,manager,save,log_dir,start_step):
        guard()
        need(len(tasks)==1 and flags.seed==842 and flags.replan_steps==5 and P(log_dir)==run and not flags.overwrite,'contract')
        need(bool(start_step)==restore and not flags.decision_enabled and not flags.hindsight_enabled,'mode')
        if restore:
            h=load(run/f'host-{start_step}.json')
            need(h['updates']==32 and h['step']==start_step and h['settings']['arm110']==arm,'restore target')
            for key,rng in h['replay_rngs'].items():getattr(processor,key).rng=np.asarray(rng,np.uint32)
            verify110(h,arm,dict(actor=int(agent.actor_train_state.step),editor=int(agent.edit_actor.step),critic=int(agent.critic.step),temperature=int(agent.temp.step),filter=int(agent.filter_critic.step)))
            import jax
            expected=load(run/f'proof-{start_step}.json')
            hostsha=sha(run/f'host-{start_step}.json')
            actual=dict(proof111(agent,processor,h,fp,replay),host=hostsha)
            rb=processor.replay_buffer
            diff=[k for k in expected if expected[k]!=actual[k]]
            parts=('critic','edit_actor','temp','filter_critic','target_critic','batch_encoder','actor_train_state')
            types={k:str(np.asarray(getattr(agent,k).step).dtype) for k in parts}
            write(d/(name+'.before.json'),dict(actual=actual,diff=diff,types=types))
            scalars={}
            def canonical(path,v):
                arr=np.asarray(v) if not hasattr(v,'shape') else v
                if arr.shape!=():return v
                w=jax.numpy.asarray(v)
                if str(arr.dtype)!=str(w.dtype):
                    need(np.isfinite(arr) and np.asarray(w).item()==np.asarray(arr).item(),'inexact scalar')
                    scalars[jax.tree_util.keystr(path)]=[str(arr.dtype),str(w.dtype)]
                return w
            agent=jax.tree_util.tree_map_with_path(canonical,agent)
            write(d/(name+'.scalars.json'),scalars)
            actual=dict(proof111(agent,processor,h,fp,replay),host=hostsha)
            write(d/(name+'.after.json'),actual)
            check_resume(expected,actual)
            write(d/'original117.json' if arm=='original' else run/'restored111.json',dict(step=start_step,proof=sha(run/f'proof-{start_step}.json')))
            return
        callback=mechanism(q,c,run,arm,guard,lambda a,f,n:ev(a,tasks[0],f,n),fp,replay)
        return bind110(driver,model,masked_update,arm,guard,callback)(flags,tasks,agent,processor,manager,save,log_dir,start_step)
    driver.run_training=wrapper
    if restore:
        import orbax.checkpoint as ocp
        opts=ocp.CheckpointManagerOptions(read_only=True,create=False,enable_async_checkpointing=False)
        handlers={k:ocp.PyTreeCheckpointHandler() for k in ('agent','params')}
        with ocp.CheckpointManager(str(run/'checkpoints'),item_handlers=handlers,options=opts) as mgr:
            main.initialize_checkpoint_dir=lambda *a,**kw:(mgr,True)
            main.app.run(main.main)
    else:main.app.run(main.main)
if __name__=='__main__':run111()
