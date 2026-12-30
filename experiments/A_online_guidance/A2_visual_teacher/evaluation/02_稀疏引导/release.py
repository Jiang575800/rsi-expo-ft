"""等待本轮的全部观测预采集结束再释放其余决策批次。即使客户端退出也会释放已核验的部分。"""
from pathlib import Path
import json,hashlib,time,os,fcntl
root=Path('/trisol/output/rsi-guide-single-1221')
os.chdir(root)
os.umask(0o077)
lock=open('release.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
start=time.time()
while time.time()<1798030500 and not Path('STOP').exists():
    n=len(list(Path('obs').glob('*/complete.json')))
    until=time.time()-start
    if n>=104 or until>=1500:
        for f in sorted(Path('pending').glob('pack*.json')):
            digest=hashlib.sha256(json.dumps(json.loads(f.read_bytes()),sort_keys=True).encode()).hexdigest()
            if f.stem!='pack'+digest[:14]:continue
            dest=Path('decisions')/f.name
            if dest.exists():continue
            tmp=root/(f.name+'.ready')
            tmp.write_bytes(f.read_bytes())
            tmp.replace(dest)
            print('收到',f.name,time.ctime(),flush=True)
        total=sum(len(json.loads(p.read_bytes())) for p in Path('decisions').glob('pack*.json'))
        if total>=104:break
    time.sleep(6)
print('交接结束',time.ctime())
