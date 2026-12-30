"""通过已登录 Trisol CLI 传递这次作业的脚本和结果。支持断点续取与逐块摘要。"""
from settings import *
import base64,io,zipfile,select,pty,tty,subprocess as sp,threading,concurrent.futures as ft
def invoke(code,data=None):
    m,s=pty.openpty()
    tty.setraw(s)
    child=sp.Popen([*CMD[:4],'-i',*CMD[4:],code],stdin=s,stdout=s,stderr=s)
    os.close(s)
    raw=bytearray()
    try:
        while select.select([m],[],[],75)[0]:
            try:block=os.read(m,262144)
            except OSError:break
            if not block:break
            raw.extend(block)
            if data is not None and b'RSIREADY' in raw:
                v=memoryview(base64.b64encode(data))
                while v:
                    if not select.select([],[m],[],45)[1]:raise TimeoutError()
                    v=v[os.write(m,v[:4096]):]
                data=None
        else:raise TimeoutError('传输超时')
        if child.wait(5) or b'RSIDONE' not in raw:raise OSError('Trisol 未完成传输')
        return bytes(raw)
    finally:
        os.close(m)
        if child.poll() is None:child.kill();child.wait()
def query(*cmd):
    p=sp.run(CMD[:-1]+list(cmd),capture_output=True,timeout=90)
    if p.returncode:
        lines=p.stdout.decode(errors='replace').splitlines()+p.stderr.decode(errors='replace').splitlines()
        raise RuntimeError(' '.join(l[:160] for l in lines if l.startswith(('AssertionError','ValueError','FileNotFoundError','BlockingIOError','OSError','RuntimeError')))[:380] or 'Trisol 远程执行失败')
    return p.stdout.decode(errors='replace')
def stat(verb='status',*args):
    assert verb in ('status','start','next')
    return json.loads(next(l.split('RSINIGHT ',1)[1] for l in query(ROOT+'/lease.py',sha((BASE/'bundle/manifest.json').read_bytes()),verb,*map(str,args)).splitlines() if l.startswith('RSINIGHT ')))
def stage():
    from build import build
    b=build()
    code=f"""import os,sys,tty,hashlib,io,zipfile,base64
from pathlib import Path
os.umask(0o077)
root=Path({ROOT!r})
root.mkdir(parents=True,exist_ok=True)
assert not root.is_symlink()
tty.setraw(0)
print('RSIREADY',flush=True)
data=bytearray()
n={(len(b)+2)//3*4}
while len(data)<n:
    part=os.read(0,min(n-len(data),65536))
    if not part:raise EOFError()
    data.extend(part)
raw=base64.b64decode(data,validate=True)
assert hashlib.sha256(raw).hexdigest()=={sha(b)!r}
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    for k in z.namelist():
        assert Path(k).name==k
        p=root/k
        assert not p.is_symlink()
        if p.exists():assert p.read_bytes()==z.read(k)
    for k in z.namelist():
        p=root/k
        if not p.exists():
            with p.open('xb') as fp:fp.write(z.read(k))
        assert p.read_bytes()==z.read(k)
print('RSIDONE',{sha(b)!r},flush=True)"""
    assert sha(b).encode() in invoke(code,b)
    return stat()
def fetch(name,filename,offset=0,length=-1):
    args(name)
    assert re.fullmatch(r'run1-init.json|done.json|extra.jsonl|weights.npz|weights.json|verified.zip|g\d\d-\d{2,3}\.zip|r\d\d\.zip|spec.json|run1.log|trained.json',filename)
    code=f"""import base64,hashlib
with open({(ROOT+'/'+name+'/'+filename)!r},'rb') as f:
    f.seek({offset})
    b=f.read({length})
print('RSIDATA',hashlib.sha256(b).hexdigest(),base64.b64encode(b).decode(),'RSIDONE')"""
    r=invoke(code)
    h,b=r.split(b'RSIDATA ',1)[1].split(b' ',1)
    raw=base64.b64decode(b.split(b' RSIDONE')[0],validate=True)
    assert sha(raw).encode()==h
    return raw
def receive(name,filename,expected):
    args(name)
    assert filename in ('weights.npz','verified.zip') and re.fullmatch('[a-f0-9]{64}',expected)
    dest=BASE/'runs'/name/filename
    if dest.exists():
        with dest.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==expected
        return
    info=query('-c',f"import os;print('BYTES',os.stat({(ROOT+'/'+name+'/'+filename)!r}).st_size)")
    size=int(info.split('BYTES ')[1].split()[0])
    assert 0<size<750*1024*1024
    block=4*1024*1024
    path=dest.with_suffix(dest.suffix+'.download')
    if path.exists():assert path.stat().st_size%block==0 or path.stat().st_size==size
    offset=path.stat().st_size if path.exists() else 0
    def part(start):
        for i in range(5):
            try:
                chunk=fetch(name,filename,start,block)
                assert len(chunk)==min(size-start,block)
                return chunk
            except Exception:
                if i>=4:raise
                time.sleep(2+i)
    with path.open('ab') as fp,ft.ThreadPoolExecutor(2) as pool:
        for i,b in enumerate(pool.map(part,range(offset,size,block))):
            fp.write(b)
            fp.flush()
    with path.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==expected
    if filename=='verified.zip':
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None and sha(z.read('plan.json'))==PLAN
            result=json.loads(z.read('result.json'))
            assert result['protocol']['spec']['name']==name and result['state']['updates']==64 and len(result['after'])==120
    path.rename(dest)
def collect(name):
    args(name)
    out=BASE/'runs'/name
    out.mkdir(parents=True,exist_ok=True)
    for f in ('spec.json','run1-init.json','weights.json','trained.json','done.json'):
        if not (out/f).exists():save(out/f,fetch(name,f))
    done=read(out/'done.json')
    assert done['weights']==read(out/'weights.json')['protocol']['weights']
    receive(name,'verified.zip',done['archive'])
    receive(name,'weights.npz',done['weights'])
    save(out/'collected.json',done)
    emit(event='归档和权重校验通过',name=name,**done)
def extra(name):
    out=BASE/'runs'/name/'extra.jsonl'
    n=out.stat().st_size if out.exists() else 0
    b=fetch(name,'extra.jsonl',n)
    if not b:return
    if not b.endswith(b'\n'):b=b[:b.rfind(b'\n')+1]
    for l in b.splitlines():
        row=json.loads(l)
        assert row['seed']>=812703 and row['version']==64 and not row['calls']
    with out.open('ab') as fp:fp.write(b)
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['stage']:print(stage())
    elif a==['status']:print(json.dumps(stat(),ensure_ascii=False))
    elif a[0]=='collect':collect(a[1])
    elif a[0]=='extra':extra(a[1])
    else:raise ValueError(a)
