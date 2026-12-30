"""仅经 Trisol CLI 导出这一轮的可变推理参数及共用的冻结 LoRA，无写训练目录的操作。"""
from pathlib import Path
import json,os,concurrent.futures as ft,sys,subprocess as sp,time,hashlib,base64,zipfile
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'demo'))
import transfer as wire
wire.CMD=['/opt/homebrew/bin/bohr','trisol','train','exec','__RSI_JOB_PRIMARY__','--team','__RSI_TEAM_PRIMARY__','--','python3','-B','-c']
root='/trisol/output/rsi-task5-libero3-1229/inference-archive'
local=base/'weights'
local.mkdir(exist_ok=True)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
build="""
from pathlib import Path
import tensorstore as ts,numpy as np,hashlib,json,os,zipfile
os.umask(0o077)
src=Path('/trisol/output/rsi-task5-libero3-1229')
run=src/'runs/C'
ref=src.parent/'rsi-task5-online180-1229/runs/freeze'
out=src/'inference-archive'
out.mkdir(exist_ok=True)
assert out.resolve()==out
read=lambda p:json.loads(p.read_bytes())
p=ref if lab=='A060' else run
tag='E060' if lab=='A060' else lab
done=read(p/('eval-'+tag)/'complete.json')
proof=done['proof']
assert proof['actor']==read(run/'initial.json')['actor']==read(ref/'initial.json')['actor']
assert proof['ledger']['optimizer_updates']['actor']==0
cp=p/('eval-'+tag)/'weights'/str(done['updates']) if tag.startswith('U') else p/'checkpoints'/str(proof['step'])
assert (cp/'_CHECKPOINT_METADATA').is_file()
d=cp/'params'
kvs={'driver':'ocdbt','base':'file://'+str(d)+'/'}
names=sorted(n.decode().split('/')[0] for n in ts.KvStore.open(kvs).result().list().result() if n.endswith(b'/.zarray'))
assert len(names)==228
selected=[n for n in names if not n.startswith('actor_params.') or (lab=='U000' and 'lora_' in n)]
assert len(selected)==(177 if lab=='U000' else 157)
dest=out/(lab+'.npz')
if not dest.exists():
    raw={}
    records={}
    for n in selected:
        t=ts.open({'driver':'zarr','kvstore':kvs,'path':n},open=True,read=True).result()
        a=np.asarray(t.read().result())
        assert np.isfinite(a).all()
        records[n]=dict(dtype=str(a.dtype),shape=list(a.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest())
        raw[n]=a
    meta=dict(layout='orbax/params',tag=lab,source=str(cp),base='U000',eval=done,tensors=records)
    raw['metadata']=np.array(json.dumps(meta,sort_keys=True))
    temp=dest.with_suffix('.tmp'+str(os.getpid()))
    with temp.open('xb') as f:np.savez(f,**raw)
    with np.load(temp,allow_pickle=False) as z:
        assert all(z[n].tobytes()==raw[n].tobytes() for n in raw)
    os.link(temp,dest)
    temp.unlink()
with dest.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
print('RSI_ARCHIVE',dest.stat().st_size,sha)
"""
def pack(lab):
    assert lab in ['A060','U000','U032','E060','E120','E180']
    file=local/(lab+'.npz')
    info=file.with_suffix('.meta.json')
    cmd=wire.CMD[:8]+['env','CUDA_VISIBLE_DEVICES=','JAX_PLATFORMS=cpu','OPENBLAS_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1','bash','/trisol/output/rsi-next-task5-prep-1210/task5-env.sh','-c','lab='+repr(lab)+'\n'+build]
    resp=sp.run(cmd,timeout=200,stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
    if resp.returncode or 'RSI_ARCHIVE ' not in resp.stdout:raise RuntimeError(resp.stdout[-720:])
    n,h=resp.stdout.split('RSI_ARCHIVE ',1)[1].splitlines()[0].split()
    total=int(n)
    tensor_bytes=152313420+(199950336 if lab=='U000' else 0)
    assert tensor_bytes<total<tensor_bytes+1024**2,(lab,total)
    print(lab,'归档已封存',total,h,flush=True)
    if not file.exists():
        tmp=file.with_suffix('.npz.partial')
        block=4*1024*1024
        start=tmp.stat().st_size if tmp.exists() else 0
        assert start==total or (start<total and start%block==0)
        def fetch(off):
            for trial in range(5):
                try:
                    script=f"""import base64,hashlib
with open({(root+'/'+lab+'.npz')!r},'rb') as f:
    f.seek({off})
    b=f.read({block})
print('RSIDATA',hashlib.sha256(b).hexdigest(),base64.b64encode(b).decode(),'RSIDONE')"""
                    r=wire.invoke(script)
                    chk,b=r.split(b'RSIDATA ',1)[1].split(b' ',1)
                    raw=base64.b64decode(b.split(b' RSIDONE')[0],validate=True)
                    assert wire.sha(raw).encode()==chk and len(raw)==min(total-off,block)
                    return raw
                except Exception:
                    if trial==4:raise
                    time.sleep(2**trial)
        with ft.ThreadPoolExecutor(2) as pool,tmp.open('ab') as f:
            for b in pool.map(fetch,range(start,total,block)):
                f.write(b);f.flush()
        assert digest(tmp)==h
        tmp.rename(file)
    assert digest(file)==h
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None and len(z.namelist())==(178 if lab=='U000' else 158)
    wire.save(info,dict(tag=lab,bytes=total,sha256=h))
    print(lab,'下载与校验完成',flush=True)
if __name__=='__main__':
    for lab in sys.argv[1:]:pack(lab)
