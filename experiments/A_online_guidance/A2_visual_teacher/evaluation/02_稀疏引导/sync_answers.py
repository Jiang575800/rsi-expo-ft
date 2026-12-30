"""按批上传已完成的真实决定与用量，保留每批摘要。绝不包含密钥或原始图像。"""
import deploy_local as deploy
import hashlib,os,time,pathlib,json,random
from sparse import _atomic
W=pathlib.Path.home()/'.codex/rsi-results/rsi-guide-single-1221'
deploy.folder='decisions'
def send(path):
 for j in range(4):
  try:
   deploy.upload(path);return
  except Exception as e:
   print('upload retry',j,type(e).__name__,flush=True)
   time.sleep(1+j)
 raise RuntimeError(path.name)
def sync_once():
 known=set()
 for f in W.glob('sent/*.ok'):
  known.update(json.loads(f.read_bytes())['names'])
 new=[i for i in sorted((W/'answers').glob('*.json')) if i.stem not in known]
 if not new: return len(known)
 batch={i.stem:json.loads(i.read_bytes()) for i in new[:10]}
 for name,rows in batch.items():
  assert all(i.get('status')=='completed' and i['model']=='gpt-6.2-sol' and i['effort']=='low' for i in rows)
 key=hashlib.sha256(json.dumps(batch,sort_keys=True).encode()).hexdigest()[:14]
 path=W/'sent'/('pack'+key+'.json')
 _atomic(path,batch)
 send(path)
 _atomic(path.with_suffix('.ok'),dict(names=list(batch),time=time.time(),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 print('sent',len(batch),'total',len(known)+len(batch),flush=True)
 return len(known)+len(batch)
if __name__=='__main__':
 os.umask(0o077)
 while time.time()<1797866000:
  total=sync_once()
  if total>=104:break
  time.sleep(10)
