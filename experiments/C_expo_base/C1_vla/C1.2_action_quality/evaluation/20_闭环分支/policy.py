"""冻结初始混合 SFT，每张 GPU 一个进程，顺序处理独立仿真进程的请求。"""
import sys, os, json, time, struct, hashlib
from pathlib import Path
from multiprocessing.connection import Listener
ROOT=Path.cwd()
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'baseline-code'))
import numpy as np
import jax
import openpi.training.sharding as sh
from configs.model.expo_ft_libero_v4_config import get_config
from expo_ft.utils.train_utils import build_pi05_config
from expo_ft.agents.vla.pi05 import Pi05Agent
dev=jax.devices()
assert len(dev)==1 and dev[0].platform=='gpu',dev
prompt=json.loads((ROOT/'baseline-180/task.json').read_text())['tasks'][0]['main_command']
c=get_config()
c.pi05_weight_loader_path=str(ROOT/'mixed-sft/checkpoints/pi05_libero/task5-mixed/999/params')
c.pi05_assets_dir='/trisol/output/rsi-task2-sol-1209/assets/official/assets'
c.pi05_asset_id='physical-intelligence/libero'
_,cfg,size,_=build_pi05_config(c)
assert cfg.weight_loader.require_complete
print(time.ctime(),dev,cfg.weight_loader,size,flush=True)
mesh=sh.make_mesh(1)
def shard(*axes):
    return jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(*axes))
actor,state,_=Pi05Agent.initialize(cfg,mesh,jax.random.split(jax.random.PRNGKey(42))[0],resume=False,
    data_sharding=shard(sh.DATA_AXIS),replicated_sharding=shard(),default_prompt=prompt,
    freeze_pi05_encoder=True,infer_device=dev[0])
actor.action_dim,actor.state_dim=7,8
assert actor.data_config.norm_stats is not None
assert (actor.model_config.paligemma_variant,actor.model_config.action_expert_variant)==('gemma_2b_lora','gemma_300m_lora')
state=actor.inference_state(state)
def predict(buf):
    seed,init,idx=struct.unpack_from('<III',buf)
    st=np.frombuffer(buf,dtype='<f4',count=8,offset=12)
    im,wrist=np.frombuffer(buf,dtype='u1',offset=44).reshape(2,256,256,3)
    x=actor.process_raw_inputs(dict(state=st,image=im,wrist_image=wrist,prompt=prompt),7,size)
    rng=jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed),0),init)
    for _ in range(idx+1):
        key,rng=jax.random.split(rng)
    a,_=actor.sample_actions(x,state,key,train=False,num_samples=8)
    out=actor.process_transformed_outputs(a[:1])[0].reshape(10,7)[:5]
    assert np.isfinite(out).all()
    return np.array(key,dtype='<u4').tobytes()+np.clip(out,-1,1).astype('<f4').tobytes()
test=struct.pack('<III',42,0,0)+bytes(32)+bytes([120])*(256*256*6)
for _ in range(3):
    start=time.time()
    print('TEST',hashlib.sha256(predict(test)).hexdigest(),time.time()-start,flush=True)
path='/tmp/rsi-branches-1216/'+os.environ['CUDA_VISIBLE_DEVICES']+'.sock'
n=0
with Listener(path,family='AF_UNIX',backlog=64) as s:
    start=time.time()
    print('READY',path,time.ctime(),flush=True)
    while True:
        with s.accept() as conn:
            buf=conn.recv_bytes()
            if buf==b'STOP':
                print('DONE',n)
                break
            out=predict(buf)
            conn.send_bytes(out)
            n+=1
            if n%200==0: print(time.ctime(),n,round(n/(time.time()-start),2),flush=True)
