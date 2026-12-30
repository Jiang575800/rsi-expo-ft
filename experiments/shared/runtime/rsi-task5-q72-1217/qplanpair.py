"""FORCE 扩覆盖 260 步。父执行器仅在上一组完全退出时调用。"""
import os,sys,fcntl,hashlib,json,math,time,signal
from pathlib import Path as P
os.umask(0o077)
Q=P(__file__).resolve().parent
F=Q.parent/'rsi-task5-force-1218'
C=F/'cross67'
L=C/'pair'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,o):
 t=p.with_name('.'+p.name+'.'+str(os.getpid()))
 with t.open('x') as f:
  json.dump(o,f,ensure_ascii=False,sort_keys=True,indent=2);f.flush();os.fsync(f.fileno())
 try:os.link(t,p)
 finally:t.unlink()
def blocked():return any((d/k).exists() for d in (Q,F) for k in ['STOP','PAUSE'])
def checklogs(arm,logs):
 assert len(logs)==260
 assert sum(r['曝光']['门控行数'] for r in logs)==2072
 assert sum(r['曝光']['专家行数'] for r in logs)==12596
 for i,r in enumerate(logs,1):
  exp=r['曝光'];n=exp['门控行数']; experts=exp['专家行数']
  assert r['更新']==i and all(math.isfinite(r[j]) for j in ['损失','梯度范数','训练秒'])
  assert r['屏蔽曝光']==(0 if arm=='B' else (65-experts)*10 if arm=='E10' else 5*n)
  assert exp['候选行数']==(n if arm in ('T','U','D') else 0)
  assert abs(exp['原损失权重和']+exp['候选损失权重和']-650)<.001
  assert len(exp['选择'])==n and all(a['selected']==a.get(arm) for a in exp['选择'])
  if arm=='E10':assert r['在线权重和']==0
def verify(key,spec,entry,pre):
 ok=Q/'receipts'/(key+'.ok.json');z=read(ok)
 assert z['ok'] and z['rc']==0 and z['sha']==entry and z['spec']==spec and z['key']==key==z['name']
 assert z==read(Q/'receipts'/(key+'.result.json')) and z['plan']==sha(Q/'plan.json')
 out=F/'runs'/key;done=read(out/'完成.json');p=read(out/'预检.json')
 assert done['更新']==260 and done['Q与编辑器及温度更新']==[0]*4
 assert done['组']==key==p['组'] and done['训练种子']==spec['seed']==p['训练种子']
 assert p['实际步数']==260 and p['行号摘要']==p['完整260摘要']==pre['draw']
 assert done['屏蔽']==p['屏蔽']==pre['mask'] and p['代码散列'][spec['script']]==entry
 if spec['script']=='qfitpair.py':
  assert p['分片和渲染']==[2,1] and len(p['设备'])==2
  for tmp in ('train_pi_robo.py','expo_ft/libero_driver.py','task.json'):assert p['代码散列'][P(tmp).name]==sha(L/tmp)
  egl=read(F/('egl-'+key+'.json'))
  assert egl['egl_device_id']==egl['render_logical_gpu']==1 and egl['cuda_visible_devices']=='0,1' and len(egl['jax_devices'])==2
 ref=read(F/'runs/214_cover50_B_742/预检.json')
 assert all(ref[k]==p[k] for k in ('初始演员散列','初始LoRA散列','归一化散列','训练在线动作散列','清单散列'))
 checklogs(spec['arm'],[json.loads(x) for x in (out/'更新.jsonl').read_bytes().splitlines()])
 files=['完成.json','更新.jsonl','预检.json']; counts={}
 for n in [64,130,260]:
  fn=f'评估-{n:03d}.json';di=f'诊断-{n:03d}.json';e=read(out/fn)
  assert e['组']==key and e['训练种子']==spec['seed'] and e['更新']==n
  assert read(out/di)['LoRA散列']==done['LoRA散列'][str(n)]
  rows=e['逐局'];assert [x['初态'] for x in rows]==list(range(20,50))
  assert all(type(x['整任务成功']) is bool and 0<x['步']<=200 and len(x['动作'])==x['步'] for x in rows)
  counts[str(n)]=sum(x['整任务成功'] for x in rows)
  assert e['整任务成功']==counts[str(n)]
  files+=[fn,di]
 rec=dict(key=key,elapsed=z['seconds'],source=sha(ok),files={f:sha(out/f) for f in files},success=counts)
 dst=F/'receipts'/(key+'.json')
 if not dst.exists():put(dst,rec)
 assert read(dst)==rec
 return counts
def main():
 if blocked() or (C/'组齐.json').exists():return
 dep=read(C/'deployment.json');budget=read(Q/'budget.json')
 assert budget['job']=='__RSI_JOB_PRIMARY__' and budget['gpus']==3 and budget['final']>=dep['final'] and budget['end']>=dep['end']
 if time.time()>=dep['final']:return
 cfg=read(L/'矩阵.json')
 assert sha(C/'矩阵.json')==cfg['original_matrix']
 for name,h in cfg['pins_pair'].items():assert sha(Q.parent/name)==h,name
 assert cfg['jobs'][:9]==read(C/'矩阵.json')['jobs'][:9]
 assert cfg['planner']==sha(Q/'qplanpair.py') and cfg['preflight']==sha(C/'preflight.json')
 assert cfg['deployment']==sha(C/'deployment.json')
 for name,h in dep['pins'].items():assert sha(Q.parent/name)==h
 table=read(C/'preflight.json')
 assert len(cfg['jobs'])==12 and set(table)=={x['name'].split('_gpu01')[0] for x in cfg['jobs']}
 if not (Q/'receipts/260_cross67_B_842.ok.json').exists():return
 results={}
 for item in cfg['jobs']:
  key,spec=item['name'],item['spec']
  q=Q/'queue'/(key+'.json')
  ok=Q/'receipts'/(key+'.ok.json')
  if not q.exists():
   assert not ok.exists() and not (F/'runs'/key).exists() and not (Q/(key+'.log')).exists()
   if not blocked() and time.time()+spec['reserve']<dep['final']:
    put(q,spec)
    print('跨种子复核已排入',key,time.time(),flush=True)
   return
  assert read(q)==spec
  if not ok.is_file():return
  entry=dep['entry'] if spec['script']=='qfit67.py' else sha(Q/'qfitpair.py')
  results[key]=verify(key,spec,entry,table[key.split('_gpu01')[0]])
 put(C/'组齐.json',dict(finished=time.time(),scores=results,terminal=260,protocol='cross67/pair/矩阵.json',devices='前9组三卡，后3组双卡，跨配置对比待复核'))
 print('六组两种子已验收，交由云端决定后续',results,flush=True)
if __name__=='__main__':
 with (Q/'qplan.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  main()
