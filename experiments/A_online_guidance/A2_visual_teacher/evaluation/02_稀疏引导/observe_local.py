"""通过 Trisol 命令行读取本任务已封存的观察，逐片校验，不连接推理接口。"""
import base64,json,os,sys,pty,time,hashlib,subprocess,select,signal,termios,tty
from pathlib import Path
from deploy_local import cmd,root
WORK=Path.home()/'.codex/rsi-results/rsi-guide-single-1221/obs'
SRC="""
import sys,os,tty,time,json,hashlib,base64,zlib
from pathlib import Path
r=Path(ROOT)/'obs'
if os.isatty(0):tty.setraw(0)
def line(x):
 print(x,flush=True)
def ack():
 return sys.stdin.readline().strip()
line('RSIREADY')
done=set(json.loads(ack()))
until=time.time()+7200
while time.time()<until and not (r.parent/'STOP').exists():
 opts=sorted((q for q in r.glob('*/complete.json') if q.parent.name not in done and q.parent.name in NAMES),key=lambda q:q.stat().st_mtime)
 if not opts:
  line('RSIIDLE')
  if ack()!='ok':break
  time.sleep(2)
  continue
 p=opts[0];folder=p.parent
 fs=[k for k in sorted(folder.glob('*.png'))]+[p]
 data=b''.join(k.read_bytes() for k in fs)
 line('RSIFILE '+json.dumps([folder.name,{k.name:k.stat().st_size for k in fs},hashlib.sha256(data).hexdigest()]))
 if ack()!='ok':break
 for a in range(0,len(data),159000):
  enc=base64.b64encode(data[a:a+159000]).decode()
  for i in range(0,len(enc),3900):line('RSIB '+enc[i:i+3900])
  line('RSIEND '+str(a))
  if ack()!='ok':sys.exit()
 done.add(folder.name)
 if len(done)>=104: break
""".replace('Path(ROOT)',f'Path({root!r})')
from sparse import schedule, PAIRS
def names():
 for i in (36,48):yield f'pilot-42-{i}'
 for seed,early in [(142,342),(242,442),(None,542)]:
  q=schedule(early)
  for i in range(30):
   if seed:yield f'full-{seed}-{PAIRS[i//2][i%2]:02}'
   if i%2==0 and i<28:yield f'early-{early}-{next(q)[0]:02}'
NAMES=list(names())[int(sys.argv[1])::int(sys.argv[2])]
SRC='NAMES='+repr(NAMES)+'\n'+SRC.replace('len(done)>=104','len(done.intersection(NAMES))>=len(NAMES)')
def transfer():
 os.umask(0o077)
 seen=[p.parent.name for p in WORK.glob('*/complete.json')]
 if set(NAMES).issubset(seen):return True
 m,s=pty.openpty();tty.setraw(s)
 args=cmd.copy();args.insert(5,'-i')
 p=subprocess.Popen(args+[SRC],stdout=s,stdin=s,stderr=s)
 os.close(s)
 data=bytearray();tail=b'';chunks=[]
 def send(v='ok'):os.write(m,(v+'\n').encode())
 try:
  while True:
   if not select.select([m],[],[],55)[0]:raise TimeoutError
   b=os.read(m,65536)
   if not b: break
   lines=(tail+b).split(b'\n');tail=lines.pop()
   for line in lines:
    line=line.rstrip(b'\r')
    if line==b'RSIREADY':send(json.dumps(seen));print('已连接',len(seen))
    elif line==b'RSIIDLE':send()
    elif line.startswith(b'RSIFILE '):
     name,sizes,digest=json.loads(line[8:]);data=bytearray();chunks=[]
     assert '/' not in name and '..' not in name
     send()
    elif line.startswith(b'RSIB '):chunks.append(line[5:])
    elif line.startswith(b'RSIEND '):
     assert len(data)==int(line[7:])
     data+=base64.b64decode(b''.join(chunks),validate=True);chunks=[]
     if len(data)==sum(sizes.values()):
      assert hashlib.sha256(data).hexdigest()==digest
      d=WORK/name;d.mkdir(mode=0o700,parents=True,exist_ok=True)
      off=0
      for k,n in sizes.items():
       assert '/' not in k and '..' not in k
       f=d/k
       tmp=d/(k+'.part');tmp.write_bytes(data[off:off+n]);tmp.replace(f)
       off+=n
      seen.append(name);print(len(seen),name,len(data),time.strftime('%T'),flush=True)
     send()
    elif b'Error' in line or b'error' in line:print(line[:100])
 finally:
  os.close(m)
  if p.poll() is None: p.terminate()
  try:p.wait(timeout=4)
  except subprocess.TimeoutExpired:p.kill()
if __name__=='__main__':
 for j in range(15):
  try:
   if transfer():break
  except Exception as e: print('传输重连',type(e).__name__,str(e)[:70],flush=True);time.sleep(2)
