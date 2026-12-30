"""补图结束后以已有回执做首批独立续跑，禁用再调用，禁用第 2 卡。"""
import time,os
from bridge import state,WORK,dl,_read,_atomic,require
os.umask(0o077)
while True:
    st=state()
    if not st['alive'] or st['sent']:raise SystemExit('无须提前推理')
    if st['s']['phase']=='waiting_teacher':break
    time.sleep(10)
verdicts=[_read(p) for p in sorted((WORK/'verdict').glob('*.json'))]
require(0<len(verdicts)<=20,'首批范围变化，回到主队列')
_atomic(WORK/'early.json',verdicts[:15])
dl.folder='g30v1'
dl.upload(WORK/'early.json')
print(dl.run(f"""from pathlib import Path
import os,sys,subprocess,time
os.chdir({(dl.root+'/g30v1')!r});os.umask(0o077)
with open('early.log','xb',buffering=0) as f:
 p=subprocess.Popen([sys.executable,'-Bu','firstcuts.py'],stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
Path('early.pid').write_text(str(p.pid))
time.sleep(.5);print(p.pid,p.poll(),Path('early.log').read_text()[-240:])"""))
