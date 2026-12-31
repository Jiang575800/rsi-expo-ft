from pathlib import Path as P
import json,sys,hashlib
import numpy as np
root=P(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
import fcandidate as c
from faudit import branch_sample
def bank():
 m,h,old=c.setup(root.parent)
 stage=c.read(root/'all.json')
 assert stage['passed'] and stage['source']==h and stage['n']==435
 assert stage['code']==c.sha((c.OLD/'qbank36c.py').read_bytes())==c.read(root/'design.json')['code']
 assert c.sha((root/'all.npz').read_bytes())==stage['sha']
 with np.load(root/'all.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
 rows=[]
 for b,q in zip(m['blocks'],a['q'].astype(float),strict=True):
  v={k:b[k] for k in ['action_sha','episode','exposure','init','key','obs_sha','phase','remaining','row','start','state_sha','valid']}
  v.update(q=float(q[0]),ref_q=q[1:].tolist(),gate=bool(q[0]<q[1:].mean()),q_sd=float(q[1:].std()))
  rows.append(v)
 c.validate_arrays(a,rows)
 tau=float(np.median([b['q_sd'] for b in rows if b['exposure'] and b['gate']]))
 assert np.isfinite(tau) and tau>0
 data={}
 for i,b in enumerate(rows):
  q=a['q'][i].astype(float)
  gate,top,w=c.policy(q,tau)
  assert b['gate']==gate
  b.update(top=top,weights=w.tolist(),eligible=int((w>0).sum()),ess=float(1/(w@w)),max_weight=float(max(w)))
  data[b['row']]=dict(b,normalized=a['actions'][i],clipped=a['clipped'][i],recorded=a['observed'][i],recorded_raw=a['recorded_raw'][i],state=a['state'][i],q=q,weights=w)
 picks,_=branch_sample(rows)
 locked={k:m[k] for k in ['draw_sha','seeds','plan_sha','score_sha','contract_sha','cache_sha']}
 locked.update(source=h,version='36c',npz=stage['sha'],tau=tau,blocks=rows,branch=picks)
 return locked,data
def load_candidates():
 m,d=bank()
 assert c.read(root/'manifest.json')==m
 return d
