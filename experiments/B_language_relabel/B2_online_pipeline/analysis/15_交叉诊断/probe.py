"""用实际归档的 195 个终态张量在本机 CPU 测试恢复和交叉装配。模板仅含空值占位，非初始 SFT。"""
from pathlib import Path
from types import SimpleNamespace as NS
from dataclasses import dataclass,replace
import sys,ast,re,hashlib
import swap_proof as proof
from swap_proof import sha,pack,digest,read
home=Path(__file__).resolve().parent
sys.path.append(str(home.parent/'qstudy'))
import localcpu
import jax,jax.numpy as jnp,numpy as np
from flax import nnx
from flax.traverse_util import flatten_dict,unflatten_dict
SOURCE=home.parent/'demo/runs/dyn622on'
def load_fns(path,names):
    nodes=[n for n in ast.parse((home/'bundle'/path).read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(nodes,type_ignores=[]),path,'exec'),globals())
load_fns('optimize.py',{'tensors','hp','fingerprints'})
load_fns('swap_restore.py',{'restore'})
@dataclass
class Block:
    params:object
    step:int=0
    ema_decay:object=None
class Mock(NS):
    def replace(self,**changes):return Mock(**dict(vars(self),**changes))
    def cache_infer_params(self):
        return self.replace(_infer_cache=dict(actor_train_state=self.actor_train_state,edit_actor_params=self.edit_actor.params,
                          batch_encoder_params=self.batch_encoder.params,target_critic_params=self.target_critic.params))
class CPUPlaceholder(np.ndarray):
    @property
    def sharding(self):return jax.sharding.SingleDeviceSharding(jax.devices('cpu')[0])
def main():
    assert jax.default_backend()=='cpu' and digest(SOURCE/'weights.npz')==proof.WEIGHTS
    final=read(SOURCE/'weights.json')['marks'][-1]
    groups={}
    with np.load(SOURCE/'weights.npz',allow_pickle=False) as z:
        for g,stamp in final['params'].items():
            items={}
            for key in stamp:
                x=z[g+'/'+key]
                assert sha(x.tobytes())==stamp[key]
                raw=np.broadcast_to(np.zeros((),x.dtype),x.shape).view(CPUPlaceholder)
                path=tuple(ast.literal_eval(name) for name in re.findall(r'\[(.*?)\]',key))
                if g=='vla':
                    path=tuple(path[0].split('/'))
                    raw=nnx.Param(raw).to_state()
                items[path]=raw
            groups[g]=unflatten_dict(items)
    data={name:Block(groups[g]) for g,name in {'critic':'critic','target':'target_critic','encoder':'batch_encoder','editor':'edit_actor','temperature':'temp','noise_q':'filter_critic'}.items()}
    a=Mock(actor_train_state=Block(nnx.State(groups['vla'])),actor=NS(train_config=NS(trainable_filter=nnx.Param)),**data).cache_infer_params()
    shape_only=fingerprints(a)
    meta={'marks':[dict(params=shape_only),final]}
    b=restore(a,meta)
    assert fingerprints(b)==final['params'] and fingerprints(a)==shape_only
    combos=proof.combine(a,b)
    for mix,obj in combos.items():assert fingerprints(obj)==proof.expected(meta)[mix]
    print('CPU 验证通过，真实 U64 张量 195 个，含 LoRA 20 个，完整终态指纹',sha(pack(fingerprints(b))))
    print('交叉组合仅测试组件及推理缓存的一致性，初始状态为零值等形占位。')
if __name__=='__main__':main()
