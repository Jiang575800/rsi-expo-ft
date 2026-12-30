"""Only imported by an approved Q72 runner. No standalone execution or queue changes."""
from pathlib import Path
import hashlib,json,time,ast,textwrap,functools
import numpy as np
from qonline import Book,need,validate
ROOT=Path(__file__).resolve().parent
BASE=Path('/trisol/output/rsi-next-task5-prep-1210/baseline-180/runs/baseline')
STEP=31515
DEMOS=5399
EXPO='016d771c8e969ad2cb4f47371b63bbcb72027ed1e7e4b4b760140b9edbf2b2e5'
def digest(b):return hashlib.sha256(b).hexdigest()
def pack(data):return json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def load(p):return json.loads(p.read_bytes())
def write(p,obj):
    import os
    need(p.resolve().is_relative_to(ROOT) and not p.is_symlink(),'outside Q72')
    with p.open('xb') as f:
        f.write(pack(obj));f.flush();os.fsync(f.fileno())

def weighted_source(source):
    need(digest(source.encode())==EXPO,'EXPO changed')
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='EXPOLearner')
    f=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='_update_jit')
    raw=textwrap.dedent('\n'.join(source.splitlines()[f.decorator_list[0].lineno-1:f.end_lineno]))
    old='new_agent.update_actor(actor_batch, sub_actor_batch, lambda_sub)'
    need(raw.count(old)==1 and raw.count('actor_batch = actor_batch.copy()')==1,'actor hook')
    return raw.replace('actor_batch = actor_batch.copy()', 'actor_batch = actor_batch.copy()\n        importance = actor_batch.pop("q72_weights")').replace(old,'masked_update(new_agent, actor_batch, importance)')

@functools.lru_cache(None)
def weighted():
    import expo_ft.agents.alg.expo_ft as model
    from qmask import masked_update
    ns=dict(vars(model),masked_update=masked_update)
    exec(compile(weighted_source(Path(model.__file__).read_text()),'<qonline-actor>','exec'),ns)
    return ns['_update_jit']

def counts(a):
    return dict(critic=int(a.critic.step),actor=int(a.actor_train_state.step),editor=int(a.edit_actor.step),
                temperature=int(a.temp.step),filter=int(a.filter_critic.step))
def fingerprint(a):
    from qcheck_eval import fingerprint as fp
    return fp(a.replace(_infer_cache=None))

def host_check(run,step):
    h=load(run/f'host-{step}.json')
    validate(h)
    need(h['step']==step and h['completed_episodes']==h['episode'],'incomplete episode')
    meta=run/'checkpoints'/str(step)
    need(load(meta/'_CHECKPOINT_METADATA')['commit_timestamp_nsecs']>0 and
         all((meta/x).is_dir() for x in ['params','agent']),'uncommitted learner')
    return h

def restore(template,processor,run=BASE,step=STEP):
    """Fresh learner is initial SFT. Keep its inference state independent of restored actor."""
    import jax,orbax.checkpoint as ocp
    from expo_ft.agents.alg.expo_ft import restore_checkpoint
    from expo_ft.data.replay_buffer import restore_replay_buffer
    run=Path(run).resolve()
    need((run==BASE and step==STEP) or run.is_relative_to(ROOT),'source')
    h=host_check(run,step)
    original=host_check(BASE,STEP)
    need(h['settings']==original['settings'],'recipe changed')
    rb=processor.replay_buffer
    need(len(rb)==DEMOS and rb._capacity>DEMOS+step and rb._v4_demo_count==DEMOS,'demo prefix / replay capacity')
    opts=ocp.CheckpointManagerOptions(read_only=True,create=False,enable_async_checkpointing=False)
    handlers={k:ocp.PyTreeCheckpointHandler() for k in ('agent','params')}
    with ocp.CheckpointManager(str(run/'checkpoints'),item_handlers=handlers,options=opts) as m:
        need(step in m.all_steps(),'missing checkpoint')
        a=restore_checkpoint(m,template,step)
    need(counts(a)==h['optimizer_updates'],'optimizer restore')
    for source,begin,end in [(BASE,1,STEP),(run,STEP+1,step)]:
        if end<begin:continue
        folder=source/'checkpoints/buffers'
        ids={int(p.stem) for p in folder.glob('*.pkl') if p.stem.isdigit() and int(p.stem)<=end}
        need(ids==set(range(begin,end+1)),'replay gap or duplicate')
        restore_replay_buffer(source/'checkpoints',rb,up_to_step=end)
    need(len(rb)==DEMOS+step and rb._insert_index==len(rb),'wrapped replay')
    rb.restore_success_marks()
    ds=rb.dataset_dict
    need(ds['is_success'][:DEMOS].all() and ds['dones'][len(rb)-1] and
         int(ds['dones'][DEMOS:len(rb)].sum())==h['episode'],'replay boundary')
    rb.rng=jax.numpy.asarray(h['replay_rngs']['replay_buffer'],dtype=jax.numpy.uint32)
    aux=np.random.default_rng();aux.bit_generator.state=h['aux_rng']
    combine=jax.numpy.asarray(h['combine_rng'],dtype=jax.numpy.uint32)
    if run!=BASE:
        seal=load(run/f'qonline-seal-{step}.json')
        need(seal['host']==digest(pack(h)) and seal['learner']==fingerprint(a)
             and seal['replay']==replay_digest(rb),'roundtrip mismatch')
    return a,h,aux,combine

def replay_digest(rb):
    h=hashlib.sha256()
    for k in sorted(rb.dataset_dict):
        x=rb.dataset_dict[k][:len(rb)]
        need(not x.dtype.hasobject,'non-numeric replay')
        h.update(str((k,x.shape,str(x.dtype))).encode())
        for i in range(0,len(x),64):h.update(np.ascontiguousarray(x[i:i+64]).tobytes())
    return h.hexdigest()

def seal(run,manager,save,a,h,processor,aux,combine,book,arm):
    rb=processor.replay_buffer
    h.update(replay_rngs={'replay_buffer':np.asarray(rb.rng).tolist()},combine_rng=np.asarray(combine).tolist(),
             aux_rng=aux.bit_generator.state,q72_book=book.data,q72_arm=arm)
    validate(h)
    need(counts(a)==h['optimizer_updates'] and len(rb)==DEMOS+h['step'],'save drift')
    step=h['step']
    write(run/f'host-{step}.json',h)
    save(manager,a.replace(_infer_cache=None),step);manager.wait_until_finished()
    need(step in manager.all_steps(),'checkpoint absent')
    write(run/f'qonline-seal-{step}.json',dict(host=digest(pack(h)),learner=fingerprint(a),replay=replay_digest(rb)))

def one_update(agent,processor,combine,book,arm):
    import jax
    need(agent.actor_success_only and processor.offline_ratio==0 and processor.batch_size==65,'batch recipe')
    rb=processor.replay_buffer;starts=[]
    audit=rb._audit_v4_draw
    def capture(indices,batch,success_only):
        if success_only:starts.append(np.array(indices,copy=True))
        return audit(indices,batch,success_only)
    rb._audit_v4_draw=capture
    try:batch,main,combine=processor.next_batch(combine)
    finally:rb._audit_v4_draw=audit
    need(len(starts)==1 and starts[0].shape==(65,) and len(batch['actions'])==1300,'sampler')
    w,stats=book.weights(starts[0],arm,DEMOS+STEP)
    a=agent.replace(_infer_cache=None,rng=jax.device_put(agent.rng,agent.actor.replicated_sharding))
    before=counts(a)
    if arm=='B':
        out,m=a.update(a,batch,20,main,refresh_infer_cache=False)
    else:
        main=dict(main,q72_weights=jax.device_put(w,a.actor.data_sharding))
        out,m=weighted()(a,a,batch,20,main,None,0.)
    m=jax.device_get(m)
    delta={k:v-before[k] for k,v in counts(out).items()}
    skips=int(m['filter_skipped_updates'])
    need(0<=skips<=20 and delta==dict(critic=20,actor=1,editor=1,temperature=1,filter=20-skips),'update mismatch')
    need(all(np.isfinite(v).all() for k,v in m.items() if k.endswith('loss')),'loss')
    return out,combine,m,dict(stats,draw_sha=digest(starts[0].tobytes()))

class FrozenReference:
    """Use qscore math only, never its single-GPU initializer or fixed-pool files."""
    def __init__(self,template,rb):
        import jax
        self.actor=template.actor
        self.state=self.actor.inference_state(template.actor_train_state)
        need(int(template.actor_train_state.step)==0,'initial SFT required')
        self.rb=rb
        self.key=jax.random.PRNGKey(20261217)
    def episode(self,agent,ep,rows,edges,version):
        import jax
        from expo_ft.agents.alg.batch_utils import extract_critic_fields
        from expo_ft.networks.ensemble import subsample_image_ensemble
        from qscore import Scorer
        need(counts(agent)['actor']==version and agent._infer_cache is not None,'pre-episode Q')
        need(len(edges)==3 and list(edges)==sorted(edges) and 0<=edges[0]<=edges[-1]<=len(rows),'phase')
        c=agent._infer_cache
        s=object.__new__(Scorer)
        s.replay=self.rb;s.agent=agent
        head=jax.random.fold_in(self.key,0)
        s.idx=np.asarray(jax.random.choice(head,jax.numpy.arange(10),shape=(2,),replace=False))
        s.trees={'main':(c['batch_encoder_params'],c['target_critic_params'])}
        s.sub={'main':subsample_image_ensemble(head,c['target_critic_params'],2,10)}
        s.all_heads=all_heads(agent.target_critic.apply_fn)
        records=[]
        for t in range(0,len(rows)-4,5):
            obs=dict(rows[t]['observations']);obs.pop('rsi_task_id',None)
            x=extract_critic_fields(self.actor.process_raw_inputs(dict(obs),7,224),32,32,agent.critic_camera_keys)
            key=jax.random.fold_in(jax.random.fold_in(self.key,ep),t)
            candidates,_=self.actor.sample_actions(x,self.state,key,train=False,num_samples=4)
            ref=np.asarray(self.actor.process_transformed_outputs(candidates)).reshape(4,10,7)[:,:5].clip(-1,1)
            actual=np.stack([row['actions'] for row in rows[t:t+5]])
            normalized=s.normalize(obs,np.concatenate((actual[None],ref)),x)
            q,heads=s.evaluate(x,normalized)
            records.append(dict(start=t,phase=int(np.searchsorted(edges,t,side='right')),adv=float(q[0]-q[1:].mean()),
                 q=q.tolist(),heads=heads[:,0].tolist(),q_step=version,reference=ref.tolist(),action_sha=digest(actual.tobytes())))
        return records

@functools.lru_cache(None)
def all_heads(fn):
    import jax
    return jax.jit(lambda p,o,a,s:fn({'params':p},o,a,p=s,sample_num=10))
