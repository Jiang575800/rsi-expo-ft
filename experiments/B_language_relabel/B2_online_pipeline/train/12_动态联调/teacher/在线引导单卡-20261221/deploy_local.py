"""向现有 Trisol 工作区增量传送指定的实验代码，不接收密钥。"""
import base64, sys, os, zlib, pathlib, hashlib, subprocess, json, concurrent.futures as fut
root='/trisol/output/rsi-guide-single-1221'
cmd=['bohr','trisol','train','exec','__RSI_JOB_PRIMARY__','--team','__RSI_TEAM_PRIMARY__','--','python3','-B','-c']
def run(code):
 p=subprocess.run(cmd+[code],capture_output=True,text=True,timeout=100)
 if p.returncode: raise RuntimeError((p.stdout+p.stderr)[-600:])
 return p.stdout
def upload(spec):
 path=pathlib.Path(spec)
 if not path.is_file() or path.suffix not in ('.py','.sh','.md','.csv','.json') or path.name in ('ak.json',):raise ValueError(path)
 raw=path.read_bytes()
 if b'sk-proj-' in raw: raise ValueError(path)
 digest=hashlib.sha256(raw).hexdigest()
 data=base64.b64encode(zlib.compress(raw,9)).decode()
 pieces=[data[i:i+6500] for i in range(0,len(data),6500)]
 for i,piece in enumerate(pieces):
  code=f'''from pathlib import Path
import hashlib,zlib,base64,os
os.umask(0o077)
r=Path({root!r})
r.mkdir(mode=0o700,exist_ok=True)
p=r/{folder!r}
p.mkdir(mode=0o700,exist_ok=True)
assert not p.is_symlink()
d=p/{path.name!r}
part=p/(".part-"+{digest!r})
with open(part,{'wb' if not i else 'ab'!r}) as f:f.write({piece.encode()!r})
if {i+1==len(pieces)}:
 raw=zlib.decompress(base64.b64decode(part.read_bytes()))
 assert hashlib.sha256(raw).hexdigest()=={digest!r}
 if d.exists():
  assert d.read_bytes()==raw, "已有不同版本"
 else:
  with d.open("xb") as h:h.write(raw)
 assert d.read_bytes()==raw
 part.unlink()
print("ok")'''
  assert 'ok' in run(code)
 print(path.name,digest[:10],flush=True)
if __name__=='__main__':
 folder=sys.argv[1]; assert folder.isalnum()
 with fut.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(upload,sys.argv[2:]))
