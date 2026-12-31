"""五任务训练共用的事件记录、优化器计数核验和模型快照。"""
from protocol import *


def record(t,event):
    event.update(task=t,time=time.time())
    raw=json.dumps(event,allow_nan=False,ensure_ascii=False,separators=(',',':'))+'\n'
    with (run(t)/'events.jsonl').open('a') as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    print('EXPO',event['kind'],event['step'],event['episode'],event.get('wins',event.get('success','')),flush=True)

def counts(a,n):
    c=dict(outer=int(a.update_step),lora=int(a.pi05_train_state.step),critic=int(a.critic.step),
           encoder=int(a.batch_encoder.step),editor=int(a.edit_actor.step),temperature=int(a.temp.step))
    need(c==dict(outer=n,lora=n,critic=n*10,encoder=n*10,editor=n,temperature=n),'优化器更新数不符 '+str(c))
    need(a.train_pi05_actor and not a.filter_enabled and a.filter_critic is None and
         a.N==8 and a.ne_samples==8 and a.ne_samples_train==8 and a.replan_steps==10,'不是 plain EXPO')
    return c

def snapshot(t,name,a,stamp):
    import jax, numpy as np
    from faster.agents.pi05 import pi05_get_trainable_params
    # 保留所有变动张量，包括目标网络、LoRA、训练状态与随机键。基础权重按原始路径引用。
    s=a.pi05_train_state
    params=pi05_get_trainable_params(s,a.pi05_actor.train_config.trainable_filter)
    tree=dict(online_lora=params,optimizer=s.opt_state,lora_step=s.step)
    tree.update({k:getattr(a,k) for k in ('pi05_target_actor_params','batch_encoder','critic','target_critic',
                                         'edit_actor','temp','update_step','rng')})
    need(len(jax.tree.leaves(params))==20,'LoRA 数量')
    d=run(t)/'models'/name
    d.mkdir(parents=True,exist_ok=False)
    manifest=[]
    h=hashlib.sha256()
    with (d/'dynamic.bin').open('xb') as f:
        for path,value in jax.tree_util.tree_flatten_with_path(tree)[0]:
            v=np.asarray(jax.device_get(value))
            need(not v.dtype.hasobject and np.isfinite(v).all(),'模型张量非有限')
            b=v.tobytes()
            manifest.append(dict(key=jax.tree_util.keystr(path),shape=list(v.shape),dtype=str(v.dtype),offset=f.tell(),size=len(b)))
            f.write(b)
            h.update(b)
        f.flush()
        os.fsync(f.fileno())
    save(d/'index.json',dict(task=t,base=str(BASE),step=stamp,sha256=h.hexdigest(),arrays=manifest),once=True)
    return dict(name=name,sha256=h.hexdigest(),manifest=digest(d/'index.json'),tensors=len(manifest))
