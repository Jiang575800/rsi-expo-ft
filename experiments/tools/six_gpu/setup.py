from pathlib import Path
import hashlib,sys,os,subprocess as sp,time,types,concurrent.futures
os.umask(0o077)
src=Path(__file__).resolve().parents[1]/"history/任务1三卡在线RL-20261229"
code=(src/"transfer.py").read_text().split('if __name__ == "__main__":')[0]
cmd="bohr trisol train exec __RSI_JOB_TEACHER__ --team __RSI_TEAM_TEACHER__ -- python3 -B -c".split()
dp=types.SimpleNamespace(dl=types.SimpleNamespace(cmd=cmd))
exec(code.replace('from link import dp',''),globals())
WORK = Path(__file__).resolve().parents[1]
def upload_safe(n):
    data=(WORK/n).read_bytes() if n!='prepare.py' else (src/n).read_bytes()
    retry(lambda: upload(n,data))
    print("已校验",n,flush=True)
def remote(code):
    sp.run(cmd+[code],check=True)
if __name__=="__main__":
    assert digest((WORK/'config.zip').read_bytes())=='8d60d793cd96def0e21c50524ac4f0a919ef9c5fd16d5f41d569064853761278'
    shards=['lora-%03d'%i for i in range(48)]
    assert digest(b''.join((WORK/n).read_bytes() for n in shards))=='b18fbcc9f333fe12750849d5fa80342278079b2b56f0de1400c9d5ddc58dea4c'
    if 'setup' in sys.argv:
        upload_safe("config.zip")
        upload_safe("prepare.py")
        remote("""from pathlib import Path
import subprocess as sp,os,sys
os.umask(0o077)
root=Path('/trisol/output')
d=root/'rsi-guide-single-1221/rl1229three'
d.mkdir(parents=True,exist_ok=True)
for part in ['assets','install']:
 with (d/(part+'.log')).open('xb') as out:
  p=sp.Popen([sys.executable,'-B','-u',str(root/'transfer1229/prepare.py'),part],start_new_session=True,stdout=out,stderr=sp.STDOUT,stdin=sp.DEVNULL,cwd=d)
  print(part,p.pid)
 if part=='assets':
  import time
  time.sleep(1.5)""")
    if 'lora' in sys.argv:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(upload_safe,shards))
