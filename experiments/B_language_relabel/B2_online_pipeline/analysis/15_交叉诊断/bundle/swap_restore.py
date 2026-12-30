"""从在线 622 ON 逐张量恢复。优化器、目标策略副本不参与推理。"""
from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict
from optimize import fingerprints
from swap_proof import SRC as SOURCE,sha
def restore(template,meta):
    # 线上未导出优化器。三组从同一套新优化器及第 0 步学习率开始，绝不作为原在线断点接续。
    initial=template.cache_infer_params()
    assert fingerprints(initial)==meta["marks"][0]["params"]
    state=template.actor_train_state
    assert int(state.step)==0 and state.ema_decay is None
    props={"critic":"critic","target":"target_critic","encoder":"batch_encoder","editor":"edit_actor",
           "temperature":"temp","noise_q":"filter_critic"}
    stamp=meta["marks"][-1]["params"]
    updates={}
    with np.load(SOURCE/"weights.npz",allow_pickle=False) as z:
        assert set(z.files)=={group+"/"+name for group,vals in stamp.items() for name in vals}
        def lookup(group,path,x):
            name=jax.tree_util.keystr(path)
            y=z[group+"/"+name]
            assert sha(y.tobytes())==stamp[group][name]
            if y.dtype==np.dtype('V2') and x.dtype==jnp.bfloat16:y=y.view(jnp.bfloat16)
            assert y.shape==x.shape and y.dtype==x.dtype and np.isfinite(y).all()
            return jax.device_put(y,x.sharding)
        for g,attr in props.items():
            module=getattr(template,attr)
            tree=jax.tree_util.tree_map_with_path(lambda path,x:lookup(g,path,x),module.params)
            updates[attr]=replace(module,params=tree)
        lora=flatten_dict(state.params.filter(template.actor.train_config.trainable_filter).to_pure_dict(),sep="/")
        assert len(lora)==20 and all("lora" in k for k in lora)
        delta=jax.tree_util.tree_map_with_path(lambda path,x:lookup("vla",path,x),lora)
        new_params=jax.tree.map(lambda x:x,state.params)
        new_params.replace_by_pure_dict(unflatten_dict(delta,sep="/"))
        updates["actor_train_state"]=replace(state,params=new_params)
    model=template.replace(**updates).cache_infer_params()
    assert fingerprints(model)==stamp
    return model
