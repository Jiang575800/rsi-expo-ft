from pathlib import Path as P
import os,sys,time,json,hashlib,runpy,fcntl
Q=P('/trisol/output/rsi-task5-q72-1217')
F=Q.parent/'rsi-task5-force-1218'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def put(p,z):
 tmp=p.with_name(p.name+'.tmp'+str(os.getpid()))
 with tmp.open('x') as h:json.dump(z,h,ensure_ascii=False,sort_keys=True);h.flush();os.fsync(h.fileno())
 os.link(tmp,p);tmp.unlink()
def allowed():
 return time.time()<1797758891 and not any((d/f).exists() for d in (Q,F) for f in ('STOP','PAUSE'))
jobs=[
 ('pilot','fcandidate.py',['--stage','pilot'],'candidates/pilot.json',1800),
 ('full','fcandidate.py',['--stage','full'],'candidates.json',7200),
 ('bp','fbranch.py',['--rep','1','--pilot'],'branches/rep1/pilot.json',1200),
 ('b1','fbranch.py',['--rep','1','--gpus','3'],'branches/rep1/result.json',5400)]
def check():
 a=read(F/'priority_ack.json')
 assert a['id']=='FORCE-PRIORITY-1219' and a['bridge']==sha(Q/'qforce36.py')
 assert all(sha(F/k)==v for k,v in a['inputs'].items())
 assert sha(Q/'q72.py')==a['executor'] and sha(Q/'plan.json')=='75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0'
 return a
def validate(i,a):
 stage,src,args,path,_=jobs[i]
 z=read(F/path)
 assert z['passed'] is True
 if i<2:
  assert z['n']==len(set(z['rows']))==(32 if i==0 else 435) and z['stage']==stage and z['manifest_sha']==a['inputs']['manifest.json'] and z['script_sha']==sha(F/src) and sha((F/path).with_suffix('.npz'))==z['npz_sha']
  if i:assert z['pilot_sha']==sha(F/'candidates/pilot.json')
 elif i==2:assert z['branches']==5 and sha(F/'branches/rep1'/f"{z['row']}.json")==z['sha']
 else:assert z['n']==24 and z['branches']==120 and z['rep']==1 and z['contract']==read(F/'branches/rep1/pilot.json')['contract']
 return sha(F/path)
def plan():
 if not allowed():return
 a=check()
 k=a['finish']
 if not (Q/'receipts'/f'{k}.ok.json').exists():return
 old=read(Q/'receipts'/f'{k}.ok.json')
 assert old['ok'] and old['rc']==0 and old['key']==k and old['plan']==sha(Q/'plan.json') and old['sha']==sha(Q/'qtrain.py') and old==read(Q/'receipts'/f'{k}.result.json')
 for i,(stage,src,args,path,limit) in enumerate(jobs):
  key='200_force36_'+stage
  q=Q/'queue'/f'{key}.json'
  ok=Q/'receipts'/f'{key}.ok.json'
  rec=F/'receipts'/f'{key}.json'
  spec=dict(script='qforce36.py',native=False,args=[str(i)],timeout=limit,tries=1,reserve=limit*12//10+90,expect=str(rec),requires=[k])
  if not q.exists():
   assert not rec.exists() and not (F/path).exists() and not (Q/(key+'.log')).exists()
   if allowed() and time.time()+spec['reserve']<1797758891:put(q,spec)
   return
  assert read(q)==spec
  if not ok.exists():return
  x=read(ok)
  assert x['ok'] and x['rc']==0 and x['spec']==spec and x['sha']==a['bridge'] and x['plan']==old['plan'] and x==read(Q/'receipts'/f'{key}.result.json') and read(rec)['output']==validate(i,a)
  k=key
 return k
if __name__=='__main__':
 sys.dont_write_bytecode=True
 a=check();i=int(sys.argv[1]);stage,src,args,path,limit=jobs[i]
 key='200_force36_'+stage
 assert os.environ['RSI_BC_GROUP']==key and allowed() and time.time()+limit<1797758891
 start=time.time()
 sys.path.insert(0,str(F));sys.argv=[str(F/src)]+args
 os.environ['PYTHONDONTWRITEBYTECODE']='1'
 runpy.run_path(str(F/src),run_name='__main__')
 assert check()==a
 put(F/'receipts'/f'{key}.json',dict(key=key,started=start,elapsed=time.time()-start,script=sha(F/src),output=validate(i,a),bridge=a['bridge']))
