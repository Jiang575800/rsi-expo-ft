"""从封存的三卡 C180 续训至 300 局。原始脚本只读，改动只在本进程内生效。"""
import ast
import inspect
import sys, time, os, json, hashlib
from pathlib import Path
from prepare300 import ROOT, RUN, SRC, OLD, END, read, sha, store, verify, need

POINTS = (210, 240, 270, 300)
TOTAL = (300-10)*3

def check_origin():
    origin = read(ROOT/'prepared.json')
    need(origin['transition_count']==END and origin['new_host']==sha(RUN/'host-31224.json'),'副本主机状态')
    original = read(OLD/'host-31224.json')
    original['settings'].update(episode_budget=300,replay_step_capacity=60000)
    need(original==read(RUN/'host-31224.json') and original['settings']==read(RUN/'v4-host-settings.json'),'仅可修改两个预算字段')
    a,b=read(OLD/'proof-31224.json'), read(RUN/'proof-31224.json')
    need(a.pop('host')==sha(OLD/'host-31224.json') and b.pop('host')==origin['new_host'] and a==b,'断点证明')
    need((RUN/'episodes.jsonl').read_bytes().startswith((OLD/'episodes.jsonl').read_bytes()),'原训练记录')
    need(sha(RUN/'initial.json')==sha(OLD/'initial.json'),'初始参数')
    k=max(int(p.name) for p in (RUN/'checkpoints').iterdir() if p.is_dir() and p.name.isdigit())
    proof=read(RUN/f'proof-{k}.json')
    need(k>=END and proof['host']==sha(RUN/f'host-{k}.json') and proof['step']==k and
         read(RUN/'checkpoints'/str(k)/'_CHECKPOINT_METADATA')['commit_timestamp_nsecs']>0,'断点未提交')
    need(not (RUN/'training-summary.json').exists() and not (RUN/'accepted.json').exists(),'已有终测')
    return k

def args300(t,arm):
    args=t.recipe(arm)
    changes={'--libero_episode_budget=180':'--libero_episode_budget=300','--max_steps=36000':'--max_steps=60000',
             '--output_dir='+str(SRC/'runs'):'--output_dir='+str(ROOT/'runs')}
    need(all(args.count(x)==1 for x in changes),'训练实参')
    return [changes.get(x,x) for x in args]

def driver300(t,p):
    fn=t.build(p)
    # 原函数的按局保存条件、终点断言。原来的按步存盘仍保留。
    group=[n for n in ast.walk(fn) if isinstance(n,ast.Tuple) and len(n.elts)==2 and [getattr(x,'value',None) for x in n.elts]==[60,120]]
    ends=[n for n in ast.walk(fn) if isinstance(n,ast.Constant) and n.value==180]
    need(len(group)==len(ends)==1,'终点位置不唯一')
    group[0].elts=[ast.Constant(value=k) for k in POINTS]
    ends[0].value=300
    return ast.fix_missing_locations(fn)

def exact_state(agent, step, fp, model):
    """模板恢复不一致时对照原始磁盘类型逐项诊断，完整状态摘要不符则绝不训练。"""
    import jax
    import numpy as np
    expected=read(RUN/f'proof-{step}.json')['full']
    initial=fp(agent.replace(_infer_cache=None))
    info=dict(step=step,template=initial,expected=expected,mismatch=[],unmatched=[],verified=False)
    path=ROOT/f'restore-{os.getpid()}.json'
    store(path,info)
    if initial!=expected:
        import tensorstore as ts
        # 原模型的更新可能改变某些槽的 dtype，模板恢复会把它转换回初始化的 dtype。
        def restore(part,tree):
            folder=RUN/'checkpoints'/str(step)/part
            kv={'driver':'ocdbt','base':'file://'+str(folder)+'/'}
            keys={k.decode().split('/')[0] for k in ts.KvStore.open(kv).result().list().result() if k.endswith(b'/.zarray')}
            def inspect_leaf(address,v):
                label='.'.join(str(getattr(k,'key',getattr(k,'name',getattr(k,'idx',None)))) for k in address)
                if label not in keys:
                    info['unmatched'].append([part,label])
                    return v
                arr=ts.open({'driver':'zarr','kvstore':kv,'path':label},open=True,read=True).result()
                raw=np.asarray(arr.read().result())
                live=np.asarray(jax.device_get(v))
                need(raw.shape==live.shape,'张量形状发生变化')
                if raw.dtype==live.dtype and raw.tobytes()==live.tobytes():return v
                info['mismatch'].append([part,label,str(raw.dtype),str(live.dtype)])
                if raw.dtype==live.dtype:
                    raise RuntimeError('同类型张量内容不同 '+label)
                # 以原始张量为准；在原分片上恢复，仍要求完整历史指纹吻合。
                restored=jax.device_put(raw,getattr(v,'sharding',None))
                need(str(restored.dtype)==str(raw.dtype) and np.asarray(restored).tobytes()==raw.tobytes(),'恢复发生精度损失')
                return restored
            return jax.tree_util.tree_map_with_path(inspect_leaf,tree)
        try:
            stripped,params=model._split_params(agent.replace(_infer_cache=None))
            agent=model._merge_params(restore('agent',stripped),restore('params',params))
        finally:
            store(path,info)
    info['full']=fp(agent.replace(_infer_cache=None))
    info['verified']=info['full']==expected
    store(path,info)
    need(info['verified'],'完整训练状态指纹不符，未执行更新')
    return agent

def override(t):
    code=inspect.getsource(t.train)
    edits=[
        ("flags.libero_episode_budget==180","flags.libero_episode_budget==300"),
        ("limit110=510","limit110=870"),
        ("eval=['U000','U032','E060','E120','E180']","eval=['E210','E240','E270','E300']"),
        ("ep in (60,120)","ep in POINTS300"),
        ("mark='E180'","mark='E300'"),
        ("prior.verify110(h,'freeze',counts(agent))", """agent = validate_agent300(agent,start_step,fp,model)
            prior.verify110(h,'freeze',counts(agent))"""),
        ("prior.check_resume(read(path),stamp)", """prior.check_resume(read(path),stamp)
                    check(read(path)==stamp,'实际模型、回放、计数和主机状态须全部一致')
                    if tag=='initial':
                        check(ep>=180 and u==(ep-10)*3 and not s['pending110'],'接续位置')
                        store(R/f'validated-{os.getpid()}.json',dict(ep=ep,step=s['step'],proof=proof,updates=u,when=time.time()))"""),
    ]
    for old,new in edits: code=t.once(code,old,new)
    ns=dict(vars(t),R=ROOT,store=store,__file__=str(Path(__file__).resolve()),POINTS300=POINTS,validate_agent300=exact_state,
            recipe=lambda arm:args300(t,arm),build=lambda prior:driver300(t,prior))
    exec(compile(code,'<C300>','exec'),ns)
    return ns['train']

def preflight(t):
    t.preflight()
    args300(t,'C')
    p=t.deps()
    t.fncode(driver300(t,p))
    override(t)
    stop=p.extract111(t.SOURCE,'training_budget_reached',{})
    for length in (200,137):
        s=read(RUN/'host-31224.json')
        marks=[]
        while not stop(s,60000,300):
            s['step']+=length
            n=t.settle(s,dict(complete=True,steps=length,success=False),10,1)
            take=t.schedule(s,n,TOTAL)
            s['updates']+=take
            need(take==3 and not s['pending110'],'更新数')
            if s['completed_episodes'] in POINTS: marks.append(s['updates'])
        need(s['completed_episodes']==300 and marks==[600,690,780,870] and s['step']<=60000,'阶段预算')
    print('续训预检通过',flush=True)

def fullcheck():
    t,a=verify()
    source=inspect.getsource(a._training)
    source=t.once(source,'len(lines) == 180','len(lines) == 300').replace('应为 180 条','应为 300 条')
    ns=dict(vars(a))
    exec(compile(source,'<训练计数300>','exec'),ns)
    rows=ns['_training'](RUN)
    need((RUN/'episodes.jsonl').read_bytes().startswith((OLD/'episodes.jsonl').read_bytes()),'旧局记录变化')
    initial=read(OLD/'initial.json')
    points={};wins={}
    for ep,u in [(0,0),(21,32),(60,150),(120,330),(180,510)]+[(n,(n-10)*3) for n in POINTS]:
        tag=f'U{u:03d}' if ep in (0,21) else f'E{ep:03d}'
        d=OLD if ep<=180 else RUN
        c=read(d/('eval-'+tag)/'complete.json')
        proof=c['proof']
        need(c['updates']==proof['updates']==u and c['episodes']==ep and proof['actor']==initial['actor'],'评估阶段')
        if ep>=60:
            step=rows[ep-1]['step']
            saved=read(d/f'proof-{step}.json')
            hpath=d/f'host-{step}.json'
            h=read(hpath)
            need(saved.pop('host')==sha(hpath) and proof==saved and h['completed_episodes']==ep and h['updates']==u and
                 h['optimizer_updates']==rows[ep-1]['optimizer_updates'] and not h['pending110'],'模型与评估时点不符')
            ck=d/'checkpoints'/str(step)
            need(read(ck/'_CHECKPOINT_METADATA')['commit_timestamp_nsecs']>0 and
                 all((ck/part/'_METADATA').is_file() for part in ('params','agent')),'断点不完整')
        v,_=a._evaluate(d,tag,'base',u)
        w,stats=a._evaluate(d,tag,'expo',u)
        need(c['scores']==dict(base=len(v),expo=len(w)),'评估汇总')
        points[tag]=dict(训练局数=ep,环境步=proof['step'],外层更新=u,EXPO成功=len(w),VLA成功=len(v),评估局数=30,
                        成功初态=sorted(w),曾入屉=stats['曾入屉'],曾关屉=stats['曾关屉'])
        wins[tag]=w
    need(len(rows)==300 and rows[-1]['updates']==TOTAL and rows[-1]['td_denoised_trajectories']==TOTAL*320,'训练终点')
    n=rows[-1]['step']
    need({p.name for p in (RUN/'checkpoints/buffers').glob('*.pkl')}=={f'{i:012d}.pkl' for i in range(1,n+1)},'回放不连续')
    result=dict(训练局数=len(rows),训练成功含预热=rows[-1]['online_successes'],环境步=n,更新=TOTAL,
                优化器更新=rows[-1]['optimizer_updates'],筛选器跳过=rows[-1]['filter_skipped_updates'],评估=points,
                配对={i+'→'+j:a._paired(wins[i],wins[j]) for i in ('U000','E180') for j in points if points[j]['训练局数']>180})
    store(RUN/'accepted.json',result)
    return result

if __name__=='__main__':
    os.umask(0o077)
    t,_=verify()
    if sys.argv[1:]==['audit']:
        print(fullcheck()['训练局数'])
    else:
        need(sys.argv[1:] in (['check'],['resume']),'仅允许完整断点接续')
        check_origin()
        preflight(t)
        if sys.argv[1]=='resume':override(t)('C',True)
