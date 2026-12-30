"""经独立磁盘摘要核验的 C180 接续。保留原进程指纹，分开记录重新加载后的 E180 对照。"""
import inspect, json, hashlib, os, sys, time
from pathlib import Path
from prepare300 import ROOT, RUN, SRC, OLD, END, read, sha, store, verify, need
import train300 as common
from train300 import POINTS, check_origin, driver300, args300

DISK='159baa22c719c57b2e1f7ec27733816f75c17e79d947c93884d763a47289f30f'
LIVE='fa020d02ca6a59f4f7c5ba134dc8828c2a61111b09f4dbe1188d15800e9460b8'

def disk_state(agent,step,fp,model):
    if step!=END:
        return common.exact_state(agent,step,fp,model)
    import jax
    import numpy as np
    import tensorstore as ts
    live=agent.replace(_infer_cache=None)
    checkpoint=RUN/'checkpoints'/str(step)
    reference=read(OLD/'proof-31224.json')
    need(reference['full']==LIVE and fp(live)==DISK,'三卡磁盘分支摘要不匹配')
    need(fp(live.actor_train_state)==reference['actor'],'VLA 状态不一致')
    info=dict(archived_full=LIVE,disk_full=DISK,actor=reference['actor'],parts={},verified=False)
    for part,tree in zip(('agent','params'),model._split_params(live)):
        kv={'driver':'ocdbt','base':'file://'+str(checkpoint/part)+'/'}
        keys={n.decode().split('/')[0] for n in ts.KvStore.open(kv).result().list().result() if n.endswith(b'/.zarray')}
        seen=set()
        for path,v in jax.tree_util.tree_flatten_with_path(tree)[0]:
            label='.'.join(str(getattr(k,'key',getattr(k,'name',getattr(k,'idx',None)))) for k in path)
            need(label in keys and label not in seen,'恢复树键名')
            seen.add(label)
            arr=ts.open({'driver':'zarr','kvstore':kv,'path':label},open=True,read=True).result()
            raw=np.asarray(arr.read().result())
            cur=np.asarray(jax.device_get(v))
            need(raw.dtype==cur.dtype and raw.shape==cur.shape and raw.tobytes()==cur.tobytes(),'恢复张量不同 '+label)
            del raw,cur,arr
        need(keys==seen,'恢复树不完整')
        info['parts'][part]=len(seen)
    need(info['parts']==dict(agent=463,params=228),'叶子数')
    info['verified']=True
    store(ROOT/f'disk-verified-{os.getpid()}.json',info)
    return agent

def check_stamp(prior,original,current,tag):
    if current['step']==END and tag=='initial':
        need(original['full']==LIVE and current['full']==DISK,'独立磁盘指纹不一致')
        need(original.keys()==current.keys() and all(current[k]==original[k] for k in original if k!='full'),
             '冻结参数、回放、优化器计数、训练步或主机配置不符')
        store(ROOT/'disk-branch.json',dict(原训练证明=read(OLD/'proof-31224.json'),磁盘接续证明=current,
            说明='两份完整摘要不同。磁盘独立重算和三卡加载一致，按原断点单列重载对照。'))
    else:
        prior.check_resume(original,current)
        need(original==current,'训练状态不一致')

def preserve(run,step,a):
    """附加保留当前主机所见的可变训练张量及随机键，便于将来定位序列化差异。"""
    import jax,numpy as np
    target=run/f'live-{step}'
    target.mkdir()
    index={}
    for path,leaf in jax.tree_util.tree_flatten_with_path(a.replace(_infer_cache=None))[0]:
        parts=[str(getattr(k,'key',getattr(k,'name',getattr(k,'idx',None)))) for k in path]
        if parts[0] in ('actor_train_state','target_actor_params'): continue
        name='.'.join(parts)
        need(name not in index,'现场快照键冲突')
        arr=np.asarray(jax.device_get(leaf))
        need(not arr.dtype.hasobject,'现场张量类型')
        data=arr.tobytes()
        dest=target/f'{len(index):04d}.bin'
        with dest.open('xb') as f:f.write(data)
        index[name]=dict(file=dest.name,dtype=str(arr.dtype),shape=list(arr.shape),digest=hashlib.sha256(data).hexdigest())
    store(target/'index.json',index)

def override(t):
    src=inspect.getsource(common.override)
    src=t.once(src,'validate_agent300=exact_state','validate_agent300=disk_state,check_stamp300=check_stamp,save_live300=preserve')
    src=t.once(src,'prior.check_resume(read(path),stamp)\n                    check(read(path)==stamp,\'实际模型、回放、计数和主机状态须全部一致\')',
               'check_stamp300(prior,read(path),stamp,tag)')
    src=t.once(src,'for old,new in edits:',"""edits.extend([
        ("if mark is None:", "if tag=='initial' and ep==180: mark='E180R'\\n            if mark is None:"),
        ("store(path,stamp)", "store(path,stamp)\\n                    if ep in POINTS300: save_live300(run,s['step'],a)"),
        ("eval=['E210','E240','E270','E300']", "eval=['E180R','E210','E240','E270','E300']")])
    for old,new in edits:""")
    ns=dict(globals())
    exec(compile(src,'<接续配置>','exec'),ns)
    return ns['override'](t)

def preflight(t):
    common.preflight(t)
    override(t)
    need(read(OLD/'proof-31224.json')['full']==LIVE,'原断点变化')
    check_origin()

def fullcheck():
    t,a=verify()
    control=read(RUN/'eval-E180R/complete.json')
    need(control['episodes']==180 and control['updates']==510 and control['proof']['full']==DISK,'重载评估')
    need(control['proof']=={k:v for k,v in read(ROOT/'disk-branch.json')['磁盘接续证明'].items() if k!='host'},'重载状态')
    w,detail=a._evaluate(RUN,'E180R','expo',510)
    v,_=a._evaluate(RUN,'E180R','base',510)
    need(control['scores']==dict(base=len(v),expo=len(w)),'重载成绩')
    for ep in POINTS:
        step=read(RUN/f'eval-E{ep}/complete.json')['proof']['step']
        folder=RUN/f'live-{step}'
        index=read(folder/'index.json')
        need(len(index)>300 and all(sha(folder/item['file'])==item['digest'] for item in index.values()),'可变状态快照')
    result=common.fullcheck()
    result['重载对照']=dict(完整EXPO=len(w),VLA成功=len(v),成功初态=sorted(w),原进程指纹=LIVE,磁盘指纹=DISK)
    result['重载后配对']={tag:a._paired(w,set(data['成功初态'])) for tag,data in result['评估'].items() if data['训练局数']>180}
    store(RUN/'accepted.json',result)
    return result

if __name__=='__main__':
    os.umask(0o077)
    t,_=verify()
    if sys.argv[1:]==['audit']:
        print(fullcheck()['训练局数'])
    else:
        need(sys.argv[1:] in (['check'],['resume']),'仅允许完整断点接续')
        preflight(t)
        if sys.argv[1]=='resume':override(t)('C',True)
