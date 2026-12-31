import sys,os,time,runpy
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from qforce36 import F,Q,sha,read,allowed,put,check
D=F/'bank36c'
def verify():
 a=check()
 pins=read(D/'pins37.json')
 assert pins['bridge']==a['bridge'] and pins['wrapper']==sha(Q/'qbranch37.py')
 assert all(sha(D/k)==v for k,v in pins['files'].items())
 for step in ('screen','replay','all'):
  k='203_bank36c_'+step
  x=read(Q/'receipts'/(k+'.ok.json'))
  assert x==read(Q/'receipts'/(k+'.result.json')) and x['ok'] and x['rc']==0 and x['key']==k and x['spec']==read(Q/'queue'/(k+'.json'))
  z=read(D/(step+'.json'))
  assert z['code']==x['sha']==sha(Q/'qbank36c.py') and z['sha']==sha(D/(step+'.npz')) and z['passed'] and z['n']==(435 if step=='all' else 32)
  if step!='screen':
   cmp=read(D/(step+'.comparison.json'))
   assert cmp['candidate']==z['sha'] and cmp['reference']==read(D/'screen.json')['sha'] and len(cmp['metrics'])==12 and all(v['exact'] and v['max_abs']==0 for v in cmp['metrics'].values())
 return pins
def verify_branch(stage):
 d=D/'branches/rep1'
 p=d/('pilot.json' if stage=='bp' else 'result.json')
 z=read(p)
 assert z['passed'] and z['branches']==(5 if stage=='bp' else 120)
 if stage=='bp':assert sha(d/(str(z['row'])+'.json'))==z['sha']
 else:
  assert z['n']==24 and z['rep']==1 and z['contract']==read(d/'pilot.json')['contract']
  assert len(z['files'])==1 and set(z['files'][0])=={str(b['row']) for b in read(D/'manifest.json')['branch']}
  assert all(sha(d/(k+'.json'))==v for k,v in z['files'][0].items())
 return sha(p)
if __name__=='__main__':
 start=time.time()
 pins=verify()
 stage=sys.argv[1]
 key='204_force37_'+stage
 assert stage in ('bp','b1') and os.environ['RSI_BC_GROUP']==key and allowed()
 if stage=='b1':verify_branch('bp')
 os.environ['PYTHONDONTWRITEBYTECODE']='1'
 sys.path.insert(0,str(D))
 sys.argv=[str(D/'fbranch.py'),'--rep','1']+(['--pilot'] if stage=='bp' else ['--gpus','3'])
 runpy.run_path(str(D/'fbranch.py'),run_name='__main__')
 assert verify()==pins
 put(F/'receipts'/(key+'.json'),dict(key=key,started=start,elapsed=time.time()-start,output=verify_branch(stage),pins=sha(D/'pins37.json')))
