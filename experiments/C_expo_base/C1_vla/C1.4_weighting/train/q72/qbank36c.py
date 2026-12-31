import os,sys,time,json,hashlib,io
from pathlib import Path as P
sys.dont_write_bytecode=True
Q=P(__file__).resolve().parent
sys.path.insert(0,str(Q))
from qforce36 import F,allowed,check,put,read,sha
assert allowed()
a=check()
sys.path.insert(0,str(F))
os.environ['XLA_FLAGS']=(os.environ.get('XLA_FLAGS','')+' --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true').strip()
import fcandidate as c
import numpy as np
root=F/'bank36c'
stage=sys.argv[1]
assert stage in ['screen','replay','all'] and os.environ['RSI_BC_GROUP']=='203_bank36c_'+stage
assert sha(P(__file__))==read(root/'design.json')['code']
start=time.time()
m,h,old=c.setup(F)
mod=c.old_module()
rows=c.pilot(m) if stage!='all' else m['blocks']
assert len(rows)==(32 if stage!='all' else 435)
if stage!='screen':
 pilot=read(root/'screen.json')
 assert pilot['passed'] and pilot['sha']==sha(root/'screen.npz') and pilot['code']==sha(P(__file__))
 with np.load(root/'screen.npz',allow_pickle=False) as f:fixed={k:f[k] for k in f.files}
s=c.new_scorer()
import jax
records=[];details=[];blocks=[]
for z,rec,d in c.sources(m,old,mod,rows):
 assert allowed()
 j,t=z['episode'],z['start']
 obs,hist,x=s.context(j,t)
 key=jax.random.fold_in(jax.random.fold_in(s.key,j),t)
 candidate,_=s.actor.sample_actions(x,s.state,key,train=False,num_samples=4)
 raw=s.actor.process_transformed_outputs(candidate).reshape(4,10,7).astype(np.float32)
 normalized=s.normalize(obs,np.concatenate((hist[None],np.clip(raw[:,:5],-1,1))),x)
 values=np.concatenate((normalized,np.asarray(candidate[:,:5])))
 q,heads=s.evaluate(x,values,'main')
 assert np.array_equal(values[0],rec['normalized'][0])
 new=dict(rec,normalized=values,sft_raw=raw[:,:5],scores={'main':{'q':q}})
 report,data=c.regenerate(s,z,new,m['tau'])
 assert np.array_equal(raw,data['unclipped']) and np.array_equal(candidate,data['sft'])
 oldq=np.array(rec['scores']['main']['q'])
 g,top,_=c.policy(q[:5],m['tau'])
 og,ot,_=c.policy(oldq[:5],m['tau'])
 details.append(dict(row=z['row'],cache=d,repeat=report,gate_changed=g!=og,top_changed=top!=ot,action_delta=float(np.max(abs(values-np.array(rec['normalized'])))),q_delta=float(np.max(abs(q-oldq)))))
 records.append(data)
 blocks.append(dict(row=z['row'],action_sha=z['action_sha'],state_sha=rec['state_sha'],key=rec['key'],q=float(q[0]),ref_q=q[1:5].tolist()))
 if len(records)%32==0:print(stage,len(records),flush=True)
blob=c.npz_bytes(records)
with np.load(io.BytesIO(blob),allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
c.validate_arrays(arrays,blocks)
if stage!='screen':
 idx={int(row):i for i,row in enumerate(arrays['rows'])}
 ix=[idx[int(row)] for row in fixed['rows']]
 metrics={k:dict(exact=bool(np.array_equal(fixed[k],arrays[k][ix])),max_abs=float(np.max(np.abs(fixed[k].astype(float)-arrays[k][ix].astype(float))))) for k in fixed}
 put(root/(stage+'.comparison.json'),dict(metrics=metrics,reference=pilot['sha'],candidate=c.sha(blob)))
 for k in fixed:
  if k in ('heads','q','q_recomputed'):np.testing.assert_allclose(fixed[k],arrays[k][ix],atol=c.Q_TOL,rtol=c.Q_TOL)
  else:assert np.array_equal(fixed[k],arrays[k][ix]),k
 for u,v in zip(fixed['q'],arrays['q'][ix],strict=True):
  assert c.policy(u.astype(float),m['tau'])[:2]==c.policy(v.astype(float),m['tau'])[:2]
  assert np.array_equal(np.argsort(u[1:]),np.argsort(v[1:]))
if stage=='all':
 replay=read(root/'replay.json')
 assert replay['passed'] and replay['sha']==sha(root/'replay.npz') and replay['code']==sha(P(__file__))
assert check()==a and allowed()
c.publish(root/(stage+'.npz'),blob)
put(root/(stage+'.json'),dict(passed=True,version='36c',stage=stage,n=len(records),sha=sha(root/(stage+'.npz')),code=sha(P(__file__)),source=h,elapsed=time.time()-start,details=details,training_allowed=False))
