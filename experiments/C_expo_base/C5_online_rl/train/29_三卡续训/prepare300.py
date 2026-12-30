"""三卡 C 组延长至 300 局，仅复制封存的 E180，在新目录调整两个预算字段。"""
import os, sys, json, hashlib, shutil, subprocess, fcntl, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / 'rsi-task5-libero3-1229'
OLD, RUN = SRC/'runs/C', ROOT/'runs/C'
END = 31224
PIN = {
    'train180.py':'719b86a835cfe9a627bb4b449c4ead3e7ace3bced79988521fa74f6feb8a64f9',
    'accept180.py':'13ea5115949a7f47384aeb7f7b92ba8fdf2764b70c798a5a1e9bc877740f3662',
    'queue180.py':'755d9369c78e3420f8e69b124241695759a18515157bb43920192942673eda1d',
    'runs/C/episodes.jsonl':'093d1333d9f19f71f1a1b03899cc241f4f344a8e92e82750bf0ba5d8bda04875',
    'runs/C/proof-31224.json':'266d00b2a3d77ced8008a5cf718e9b85847cbd3db4844e7919cca081b064d942',
    'runs/C/v4-host-settings.json':'261d5f38846b0b6fcc1932ca6b2aa3829322bb5d50e7ce9700ffb148d615ca3c',
    'runs/C/initial.json':'047bffba602fe0812980725ffebbfebc65c6cc7e1cb144acd56bd7b208888e74',
    'runs/C/accepted.json':'b9d1144eb07deefb6fc3b9baec506b8581e15ab526e9753eebf9067a0bfa9c8e'
}
def need(ok, reason):
    if not ok: raise ValueError(reason)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def store(p,v):
    need(ROOT in p.resolve().parents and p.resolve()==p, '输出目录')
    tmp=p.with_name(p.name+f'.tmp-{os.getpid()}-{time.time_ns()}')
    with tmp.open('x') as f:
        json.dump(v,f,ensure_ascii=False,allow_nan=False,sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)

def verify():
    need(ROOT==Path('/trisol/output/rsi-task5-libero3-300-1230') and OLD.resolve()==OLD and RUN.resolve()==RUN,'实验目录')
    for name,pin in PIN.items():need(sha(SRC/name)==pin,name)
    sys.path.insert(0,str(SRC))
    import train180 as t, accept180 as a
    need(Path(t.__file__).resolve()==SRC/'train180.py' and Path(a.__file__).resolve()==SRC/'accept180.py','原始入口')
    t.deps()
    need(sha(t.BASE3/'expo_ft/agents/alg/expo_ft.py')=='016d771c8e969ad2cb4f47371b63bbcb72027ed1e7e4b4b760140b9edbf2b2e5','训练模型')
    need(read(SRC/'queue-status.json')['phase']=='全部完成' and a.check(OLD)==read(OLD/'accepted.json'),'C180 验收')
    proof=read(OLD/'proof-31224.json')
    need(proof.pop('host')==sha(OLD/'host-31224.json') and read(OLD/'eval-E180/complete.json')['proof']==proof,'原始模型与回放')
    return t,a

def prepare():
    verify()
    need(not RUN.exists() and shutil.disk_usage(ROOT).free>220*(1<<30),'目的地已存在或空间不足')
    host=read(OLD/'host-31224.json')
    settings=host['settings']
    need(settings==read(OLD/'v4-host-settings.json') and settings['episode_budget']==180 and settings['replay_step_capacity']==36000,'预算')
    need(host['completed_episodes']==180 and host['updates']==510 and host['step']==END and not host['pending110'],'起点')
    files=sorted((OLD/'checkpoints/buffers').glob('*.pkl'))
    need([p.name for p in files]==[f'{i:012d}.pkl' for i in range(1,END+1)],'回放不连续')
    ck=OLD/'checkpoints/31224'
    need(read(ck/'_CHECKPOINT_METADATA')['commit_timestamp_nsecs']>0,'断点未保存完整')
    RUN.mkdir(parents=True)
    def one(p):
        need(p.resolve()==p and p.is_file(),'文件路径')
        dst=RUN/p.relative_to(OLD)
        dst.parent.mkdir(exist_ok=True,parents=True)
        h=hashlib.sha256()
        with p.open('rb') as f, dst.open('xb') as out:
            for data in iter(lambda:f.read(4<<20),b''):
                out.write(data)
                h.update(data)
        need(sha(dst)==h.hexdigest(),'复制后摘要不符')
        return h.hexdigest()
    others=[OLD/name for name in ('initial.json','episodes.jsonl')]+sorted(p for p in ck.rglob('*') if p.is_file())
    with ThreadPoolExecutor(max_workers=6) as pool:
        model=list(pool.map(one,others))
        buffers=list(pool.map(one,files))
    for name in ('proof-31224.json','host-31224.json','v4-host-settings.json'):
        (ROOT/'source').mkdir(exist_ok=True)
        shutil.copyfile(OLD/name,ROOT/'source'/name)
        need(sha(OLD/name)==sha(ROOT/'source'/name),'原始快照')
    settings.update(episode_budget=300,replay_step_capacity=60000)
    store(RUN/'v4-host-settings.json',settings)
    store(RUN/'host-31224.json',host)
    stamp=read(OLD/'proof-31224.json')
    stamp['host']=sha(RUN/'host-31224.json')
    store(RUN/'proof-31224.json',stamp)
    store(ROOT/'prepared.json',dict(original=PIN,model_files=len(model),model_hash=hashlib.sha256(''.join(model).encode()).hexdigest(),
        transition_count=len(buffers),transitions_hash=hashlib.sha256(''.join(buffers).encode()).hexdigest(),
        old_host=sha(OLD/'host-31224.json'),new_host=stamp['host'],changed=dict(episode_budget=[180,300],replay_step_capacity=[36000,60000])))
    print('E180 已核对复制',len(files),flush=True)

if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:] == ['check']:
        verify()
        print('原始验收和摘要通过')
    elif sys.argv[1:]==['prepare']:
        with (ROOT/'prepare.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
            prepare()
    elif sys.argv[1:]==['copy']:
        verify()
        with (ROOT/'prepare.log').open('xb') as log:
            p=subprocess.Popen([sys.executable,'-B','-u',__file__,'prepare'],cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
            print('复制进程',p.pid)
