"""仅通过已有的 bohr CLI 向本次作业的独立目录传送指定脚本，逐件对摘要。"""
import pathlib,sys,subprocess,base64,hashlib,zlib,concurrent.futures
D=pathlib.Path(__file__).resolve().parent
def send(name):
    p=D/name
    assert p.name==name and p.suffix in {".sh",".py"} and not p.is_symlink()
    raw=p.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    packed=base64.b64encode(zlib.compress(raw,9)).decode()
    assert len(packed)<60000
    script=f"""from pathlib import Path
import zlib,base64,os,hashlib
os.umask(0o077)
r=Path('/trisol/output/rsi-expo5-1226')
assert r.is_dir() and not r.is_symlink()
d=r/{name!r}
x=zlib.decompress(base64.b64decode({packed!r}))
assert hashlib.sha256(x).hexdigest()=={digest!r}
if d.exists() and d.read_bytes()!=x:
    b=r/'versions'/hashlib.sha256(d.read_bytes()).hexdigest()
    b.mkdir(parents=True,exist_ok=True)
    (b/d.name).write_bytes(d.read_bytes())
tmp=r/({name!r}+'.'+str(os.getpid()))
tmp.write_bytes(x)
tmp.replace(d)
assert d.read_bytes()==x
print('verified '+{digest!r})"""
    cmd=['bohr','trisol','train','exec','__RSI_JOB_PRIMARY__','--team','__RSI_TEAM_PRIMARY__','--','python3','-B','-c',script]
    q=subprocess.run(cmd,capture_output=True,text=True,timeout=45)
    if q.returncode or 'verified '+digest not in q.stdout:raise RuntimeError(name+': '+q.stderr[-240:])
    print(name,digest[:16])
if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(send,sys.argv[1:]))
