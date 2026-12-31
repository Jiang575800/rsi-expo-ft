from pathlib import Path as P
import sys,json,collections
import numpy as np
root=P(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
sys.path.insert(0,str(root.parent/'bank36c'))
import bankload as old
c=old.c
def bank():
 m,base=old.bank()
 assert m==c.read(root.parent/'bank36c/manifest.json') and m['tau']==0.002095425374219241
 plan=c.read(c.OLD/'plan.json',c.PLAN)
 freq=collections.Counter(np.asarray(plan['draws']['E2'][:130]).ravel())
 s=plan['split']
 desired={row:(ep,row-lo) for ep,(lo,hi) in zip(s['train_online'],s['ranges']['train_online'],strict=True) for row in range(lo,hi-4) if freq[row]}
 data={k:v for k,v in base.items() if k in desired}
 assert len(data)==277 and len(desired)==1295
 design=c.read(root/'design.json')
 assert design['code']==c.sha((c.OLD/'qcover49.py').read_bytes()) and design['tau']==m['tau']
 for stage in ('screen','replay','all'):
  rec=c.read(root/(stage+'.json'))
  assert rec['code']==design['code'] and rec['passed'] and rec['tau']==m['tau']
  assert rec['n']==len(rec['blocks'])==(1018 if stage=='all' else 32)
  assert rec['sha']==c.sha((root/(stage+'.npz')).read_bytes())
  with np.load(root/(stage+'.npz'),allow_pickle=False) as f:a={k:f[k] for k in f.files}
  c.validate_arrays(a,rec['blocks'])
  if stage=='screen':fixed=a
  else:
   idx={int(row):i for i,row in enumerate(a['rows'])}
   ix=[idx[int(row)] for row in fixed['rows']]
   assert all(np.array_equal(fixed[k],a[k][ix]) for k in fixed)
 blocks=[b for b in m['blocks'] if b['row'] in data]
 for i,z in enumerate(rec['blocks']):
  row=z['row']
  assert row not in data and z['start']%5 and desired[row]==(z['episode'],z['start']) and z['exposure']==freq[row]
  q=a['q'][i].astype(float)
  gate,top,w=c.policy(q,m['tau'])
  b=dict(z,gate=gate,top=top,weights=w.tolist(),ess=float(1/(w@w)),eligible=int((w>0).sum()),max_weight=float(max(w)),q_sd=float(q[1:].std()))
  blocks.append(b)
  data[row]=dict(b,normalized=a['actions'][i],clipped=a['clipped'][i],recorded=a['observed'][i],recorded_raw=a['recorded_raw'][i],state=a['state'][i],q=q,weights=w)
 assert data.keys()==desired.keys() and len({tuple(b['key']) for b in blocks})==1295
 gates=[b for b in blocks if b['gate']]
 hits=sum(b['exposure'] for b in gates)
 assert len(gates)>137 and hits>205
 return dict(version='49',strict=design['manifest'],tau=m['tau'],blocks=blocks,draw_sha=m['draw_sha'],npz=rec['sha'],hits=hits,unique=len(gates)),data
def load_candidates():
 m,d=bank()
 assert c.read(root/'manifest.json')==m
 return d
