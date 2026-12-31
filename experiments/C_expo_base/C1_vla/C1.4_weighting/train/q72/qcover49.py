import os,sys,json,hashlib,time,io,collections
from pathlib import Path as P
sys.dont_write_bytecode=True
Q=P(__file__).resolve().parent
sys.path.insert(0,str(Q))
from qforce36 import F,allowed,check,put,read,sha
assert allowed()
ack=check()
sys.path.insert(0,str(F))
os.environ['XLA_FLAGS']=(os.environ.get('XLA_FLAGS','')+' --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true').strip()
import fcandidate as c
import numpy as np
root=F/'cover49'
stage=sys.argv[1]
assert root.resolve()==root and stage in ('screen','replay','all') and os.environ['RSI_BC_GROUP']=='212_cover49_'+stage
design=read(root/'design.json')
assert sha(P(__file__))==design['code'] and sha(F/'bank36c/manifest.json')==design['manifest']
m=read(F/'bank36c/manifest.json');tau=m['tau']
assert tau==0.002095425374219241
start=time.time()
q=c.old_module();log=q.logs(q.RUN)
plan=read(Q/'plan.json');split=plan['split']
draw=np.array(plan['draws']['E2'][:130],np.int32);np.random.default_rng(742).shuffle(draw)
assert q.sha(draw)==m['draw_sha']['742']
freq=collections.Counter(draw.ravel())
rows=[];by={};old={b['row'] for b in m['blocks']}
for ep,(lo,hi) in zip(split['train_online'],split['ranges']['train_online'],strict=True):
 assert ep not in split['val_online']+split['val_seen_online'] and all(hi<=a or lo>=b for a,b in split['val_ranges'])
 e=log[ep];assert e['success'] and hi-lo==e['steps'] and hi==5399+e['step']
 for row in range(lo,hi-4):
  t=row-lo
  if not freq[row] or not t%5:continue
  assert row not in old
  z=dict(row=row,episode=ep,start=t,exposure=int(freq[row]),remaining=hi-row,valid=True,init=e['init_id'],phase=int(np.searchsorted(split['online_edges'][str(ep)],t,side='right')))
  rows.append(z);by[ep,t]=row
assert len(rows)==len(by)==1018 and sum(z['exposure'] for z in rows)==1674
sample=[]
for offset in range(1,5):
 pool=[z for z in rows if z['start']%5==offset]
 sample+=sorted(pool,key=lambda z:hashlib.sha256(('49/'+str(z['row'])).encode()).digest())[:8]
if stage!='screen':
 pilot=read(root/'screen.json')
 assert pilot['passed'] and pilot['sha']==sha(root/'screen.npz') and pilot['code']==design['code']
 with np.load(root/'screen.npz',allow_pickle=False) as f:fixed={k:f[k] for k in f.files}
if stage=='all':
 replay=read(root/'replay.json')
 assert replay['passed'] and replay['sha']==sha(root/'replay.npz') and replay['code']==design['code']
s=c.new_scorer(root)
import jax
from expo_ft.agents.alg.batch_utils import extract_critic_fields
def context(j,t):
 row=by[j,t];i=row-5399+1
 assert i==log[j]['step']-log[j]['steps']+t+1
 obs,a,_,_=q.read_step(q.RUN,i)
 assert obs['prompt']==s.prompt
 block=np.stack([a]+[q.read_step(q.RUN,k,False)[1] for k in range(i+1,i+5)])
 x=s.actor.process_raw_inputs(dict(obs),7,224)
 x=extract_critic_fields(x,32,32,s.agent.critic_camera_keys)
 assert x['critic_obs'].shape==(1,224,224,6) and x['critic_states'].shape==(1,32)
 return obs,block,x
s.context=context
records=[];blocks=[];digests={}
for z in (rows if stage=='all' else sample):
 assert allowed()
 j,t=z['episode'],z['start']
 obs,hist,x=context(j,t)
 digest=digests.setdefault(j,hashlib.sha256());digest.update(str(z['row']).encode())
 for arr in (obs['image'],obs['wrist_image'],obs['state'],hist):digest.update(arr.tobytes())
 key=jax.random.fold_in(jax.random.fold_in(s.key,j),t)
 candidate,_=s.actor.sample_actions(x,s.state,key,train=False,num_samples=4)
 raw=s.actor.process_transformed_outputs(candidate).reshape(4,10,7).astype(np.float32)
 normalized=s.normalize(obs,np.concatenate((hist[None],np.clip(raw[:,:5],-1,1))),x)
 values=np.concatenate((normalized,np.asarray(candidate[:,:5])))
 scores,heads=s.evaluate(x,values,'main')
 rec=dict(obs_sha=q.sha(np.asarray(x['critic_obs'])),state_sha=q.sha(np.asarray(x['critic_states'])),raw=hist,key=np.asarray(key).tolist(),normalized=values,sft_raw=raw[:,:5],scores={'main':{'q':scores}})
 report,data=c.regenerate(s,z,rec,tau)
 assert np.array_equal(raw,data['unclipped']) and np.array_equal(candidate,data['sft'])
 records.append(data)
 blocks.append(dict(z,action_sha=q.sha(hist),obs_sha=rec['obs_sha'],state_sha=rec['state_sha'],key=rec['key'],q=float(scores[0]),ref_q=scores[1:5].tolist()))
 if len(records)%16==0:print(stage,len(records),flush=True)
if stage=='all':assert {str(j):d.hexdigest() for j,d in digests.items()}==design['sources']
blob=c.npz_bytes(records)
with np.load(io.BytesIO(blob),allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
c.validate_arrays(arrays,blocks)
if stage!='screen':
 idx={int(row):i for i,row in enumerate(arrays['rows'])}
 ix=[idx[int(row)] for row in fixed['rows']]
 assert all(np.array_equal(fixed[k],arrays[k][ix]) for k in fixed)
assert check()==ack and allowed()
c.publish(root/(stage+'.npz'),blob)
put(root/(stage+'.json'),dict(passed=True,stage=stage,n=len(records),sha=sha(root/(stage+'.npz')),code=design['code'],elapsed=time.time()-start,tau=tau,blocks=blocks,training_allowed=False))
