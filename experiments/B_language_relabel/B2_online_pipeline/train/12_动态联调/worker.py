"""每个复测分支单独持有中继和回执。任何失联均只恢复相同请求，不改为规则决策。"""
from settings import *
import fcntl,types,base64,zipfile,io
import transfer
# 按版本固定原调用脚本及 W1 正式回执，不依赖后续编辑或旧中继进程。
SRC=BASE/'teacher'/SRC.name
OLD=BASE/'teacher'/OLD.name
W1=SRC/'回执'
for rel,h in read(BASE/'teacher/manifest.json').items():
    assert sha((BASE/'teacher'/rel).read_bytes())==h
def limited(fn,root,out,stage,key,items,schema):
    file=out/'calls'/stage/(key+'.json')
    if file.exists():return fn(stage,key,items,schema)
    # 同时最多两条真实推理，各卡错开。服务限流或其他失败会提高全局最短间隔。
    rate=root/'teacher-rate.json'
    guard=root/'teacher-global.lock'
    while time.time()<END and not (root.parent/'STOP').exists():
        slot=None
        with guard.open('a') as g:
            fcntl.flock(g,fcntl.LOCK_EX)
            state=read(rate) if rate.exists() else {'interval':5.,'next':0}
            delay=state['next']-time.time()
            if delay<=0:
                for i in (0,1):
                    f=(root/f'teacher-{i}.lock').open('a')
                    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        f.close()
                        continue
                    slot=f
                    state['next']=time.time()+state['interval']
                    save(rate,state,mutable=True)
                    break
        if slot is None:
            time.sleep(max(.5,min(delay,3)))
            continue
        with slot:
            ok=False
            try:
                if time.time()>=END:raise InterruptedError()
                data=fn(stage,key,items,schema)
                ok=True
                return data
            finally:
                with guard.open('a') as g:
                    fcntl.flock(g,fcntl.LOCK_EX)
                    state=read(rate)
                    if ok:state['interval']=max(5.,state['interval']*.95)
                    else:
                        state['interval']=min(22.,state['interval']*1.4)
                        state['next']=max(state['next'],time.time()+max(12,state['interval']))
                    save(rate,state,mutable=True)
    raise InterruptedError()
def configure(name,root=BASE/'runs'):
    seed,on=args(name)
    out=root/name
    out.mkdir(parents=True,exist_ok=True)
    save(out/'plan.json',(W1/'plan.json').read_bytes())
    assert sha((out/'plan.json').read_bytes())==PLAN
    sys.path.insert(0,str(OLD))
    import agents as ag, live, label
    sys.path.insert(0,str(SRC))
    # 保持原有视觉教师和提示，替换传输端点，杜绝动态导入旧部署入口。
    ag.LOG=live.LOG=label.LOG=out
    ag.LIMIT=1450
    actual=ag.call
    ag.call=label.call=lambda stage,key,items,schema:limited(actual,root,out,stage,key,items,schema)
    def disabled(*a,**kw):raise RuntimeError('禁止调用旧作业桥接')
    dp=types.SimpleNamespace(dl=types.SimpleNamespace(cmd=CMD),ROOT=ROOT+'/'+name)
    sys.modules['link']=types.SimpleNamespace(ag=ag,dp=dp,live=live,label=label,OUT=out,upload=disabled,get=disabled)
    sys.modules['stage']=types.SimpleNamespace(checked=disabled)
    import relay,serve
    assert Path(serve.__file__).parent==SRC and Path(relay.__file__).parent==SRC
    assert live.LOG==label.LOG==ag.LOG==relay.OUT==serve.OUT==out
    twin=root/('dyn'+str(seed)+('off' if on else 'on'))
    partners=[W1,twin] if seed==621 else [twin]
    original=serve.decide
    def decide(p):
        if (root.parent/'STOP').exists() or time.time()>=END:raise InterruptedError()
        if not p.stem.startswith('g'):
            assert on
            dest=out/('answer-'+p.stem+'.json')
            prior=W1/dest.name
            if seed==621 and not dest.exists() and prior.is_file() and read(prior)['input']==sha(p.read_bytes()):
                assert (W1/p.name).read_bytes()==p.read_bytes()
                record=read(prior)
                e=int(p.stem[1:])
                for tid,tail in zip(record['review']['threads'],('find','evidence'),strict=True):
                    inv=W1/'calls/relabel'/f'rl{e}_{tail}.json'
                    entry=read(inv)
                    assert entry['thread_id']==tid and entry['usage']['output_tokens']>0 and sha(ag.pack(entry['input']))==entry['request']
                    save(out/'calls/relabel'/inv.name,inv.read_bytes())
                assert serve.review(p)==record
                save(out/'shared'/(p.stem+'.json'),dict(source='w1',input=record['input'],threads=record['review']['threads']))
                save(dest,prior.read_bytes())
            return original(p)
        # 对同种子同观测使用同一条真教师回执，规避独立请求引入的额外差异。不同输入仍单独询问。
        with (root/f'pair-{seed}-{int(sha(p.read_bytes())[:6],16)%64}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            dest=out/('answer-'+p.stem+'.json')
            partner=next((d for d in partners if (d/dest.name).exists() and read(d/dest.name)["input"]==sha(p.read_bytes())),twin)
            peer=partner/dest.name
            cached=out/'calls/guide'/(p.stem+'.json')
            if not dest.exists() and not cached.exists() and peer.is_file():
                record=read(peer)
                if record['input']==sha(p.read_bytes()):
                    source=partner/'calls/guide'/cached.name
                    invoice=read(source)
                    assert record['threads']==[invoice['thread_id']] and invoice['usage']['output_tokens']>0
                    assert invoice['key']==p.stem and invoice['request']==sha(ag.pack(invoice['input']))
                    assert invoice['output']=={k:record[k] for k in ('choice','observation')}
                    assert (partner/p.name).read_bytes()==p.read_bytes()
                    save(out/'shared'/(p.stem+'.json'),dict(source=partner.name,request=invoice['request'],input=record['input'],thread=invoice['thread_id']))
                    save(cached,source.read_bytes())
                    # ag.call 遇到已有回执会重新校验图像、提示文本和结构摘要，不重复发起调用。
                    assert serve.guide(p)==record
                    save(dest,peer.read_bytes())
            return original(p)
    serve.decide=decide
    return out,ag,serve,relay
def short(name,serve,relay):
    # CLI 长连接不可用时，按摘要获取并原子提交一份待办。
    d=ROOT+'/'+name
    info=transfer.query('-c',f"""from pathlib import Path
import hashlib
d=Path({d!r})
todo=sorted(f for pat in ('g??-*.zip','r??.zip') for f in d.glob(pat) if not (d/('answer-'+f.stem+'.json')).exists())
if (d/'trained.json').exists():print('REQUEST trained')
elif (d/'STOP').exists() or (d.parent/'STOP').exists():print('REQUEST stop')
elif todo:print('REQUEST',todo[0].name,hashlib.sha256(todo[0].read_bytes()).hexdigest())
else:print('REQUEST wait')""")
    req=next(l.split()[1:] for l in info.splitlines() if l.startswith('REQUEST '))
    if req[0] in ('trained','stop','wait'):return req[0]
    filename,h=req
    raw=transfer.fetch(name,filename)
    p=relay.receive(filename,h,base64.b64encode(raw))
    a=serve.decide(p)
    b=a.read_bytes()
    assert read(a)['input']==h and len(b)<24000
    res=transfer.query('-c',f"""from pathlib import Path
import os,hashlib,base64
os.umask(0o077)
d=Path({d!r})
assert hashlib.sha256((d/{filename!r}).read_bytes()).hexdigest()=={h!r}
p=d/{a.name!r}
data=base64.b64decode({base64.b64encode(b)!r},validate=True)
if not p.exists():
    tmp=p.with_suffix('.part'+str(os.getpid()))
    tmp.write_bytes(data)
    try:os.link(tmp,p)
    except FileExistsError:pass
    finally:tmp.unlink()
assert p.read_bytes()==data
print('SAVED',hashlib.sha256(data).hexdigest())""")
    assert 'SAVED '+sha(b) in res
    return 'sent'
def run(name):
    out,ag,serve,relay=configure(name)
    with (out/'relay.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        save(out/'relay.pid',str(os.getpid()).encode(),mutable=True)
        failures=0
        while time.time()<END and not (BASE/'STOP').exists():
            try:
                if failures and failures%3==0:
                    res=short(name,serve,relay)
                    if res in ('trained','stop'):return
                    if res=='wait':time.sleep(5)
                else:
                    res=relay.session()
                    if res in ('TRAINED','STOP','FAILED'):return
                failures=0
            except InterruptedError:return
            except Exception as exc:
                failures+=1
                ledger=out/'codex_requests.jsonl'
                total=len(ledger.read_bytes().splitlines()) if ledger.is_file() else 0
                if total>=ag.LIMIT:
                    save(out/'LIMIT',str(total).encode())
                    emit(event='到达原定调用上限',name=name,total=total)
                    return
                # 有成功回传时不累计此前短暂限流造成的退避。
                answers=list(out.glob('answer-*.json'))
                if answers and time.time()-max(p.stat().st_mtime for p in answers)<20:failures=1
                wait=min(120,5*2**min(5,failures-1))
                emit(event='教师连接重试',name=name,error=type(exc).__name__,n=failures,delay=wait,attempts=total)
                time.sleep(wait)
if __name__=='__main__':run(sys.argv[1])
