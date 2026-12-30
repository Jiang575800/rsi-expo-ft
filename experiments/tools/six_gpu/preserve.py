"""向本机实验目录只添入此前未保存、且能校验的归档。"""
from pathlib import Path
import os,hashlib,json,shutil
os.umask(0o077)
root=Path(__file__).resolve().parent
base=Path.home()/'.codex/rsi-results/六卡在线对照-20261229'
base.mkdir(exist_ok=True,mode=0o700)
assert base.resolve()==base
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def retain(p,folder,expected):
    assert p.parent.resolve()==p.parent and not p.is_symlink()
    assert digest(p)==expected
    target=base/folder
    target.mkdir(exist_ok=True,parents=True)
    assert target.resolve()==target
    q=target/p.name
    assert not q.is_symlink()
    if q.exists():
        assert digest(q)==expected
        return
    with p.open('rb') as z,q.open('xb') as w:
        shutil.copyfileobj(z,w,1024**2);w.flush();os.fsync(w.fileno())
    assert digest(q)==expected
    print(folder,p.name,q.stat().st_size,expected[:12],flush=True)
for m in sorted((root/'weights').glob('*.meta.json')):
    info=json.loads(m.read_bytes())
    assert m.name==info['tag']+'.meta.json'
    retain(m.parent/(info['tag']+'.npz'),'任务5',info['sha256'])
    retain(m,'任务5',digest(m))
for part in ('demo','qstudy'):
    for m in sorted((root/part/'runs').glob('*/done.json')):
        d=m.parent
        if not (d/'checked.json').exists():continue
        info=json.loads(m.read_bytes())
        for name,key in [('verified.zip','archive'),('weights.npz','weights') if part=='demo' else ('lora.npz','lora')]:
            retain(d/name,'任务1/'+d.name,info[key])
        for name in ('done.json','checked.json'):
            retain(d/name,'任务1/'+d.name,digest(d/name))
for part in ('same621','swap622'):
    for m in sorted((root/part/'runs').glob('*/checked.json')):
        d=m.parent; info=json.loads(m.read_bytes())
        retain(d/'verified.zip','任务1/'+d.name,info['archive'])
        for name in ('done.json','checked.json'):
            retain(d/name,'任务1/'+d.name,digest(d/name))
