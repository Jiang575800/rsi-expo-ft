"""任务 5 额外动作种子的配对评估。必须手动 start，绝不触发训练或写入原实验目录。"""
from pathlib import Path
import datetime as dt
import copy, fcntl, hashlib, json, os, subprocess, sys, time

HERE = Path(__file__).resolve().parent
CLOUD = Path('/trisol/output/rsi-task5-holdout-1229v4')
CROOT = CLOUD.parent/'rsi-task5-libero3-1229'
OLD = CLOUD.parent/'rsi-task5-online180-1229/runs/freeze'
NEW = CROOT/'runs/C'
BASE = CLOUD.parent/'rsi-next-task5-prep-1210'
CLS = ('C060','A060','C180','C000')
SEEDS = (1042,2042,3042)
ENV_SEED = 42
IDS = tuple(range(20,50))
GPU_IDS = ('__RSI_GPU_0__', '__RSI_GPU_1__','__RSI_GPU_2__')
DEADLINE = int(dt.datetime(2026,12,30,8,tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp())
SOURCE = {'train180.py':'719b86a835cfe9a627bb4b449c4ead3e7ace3bced79988521fa74f6feb8a64f9',
          'accept180.py':'13ea5115949a7f47384aeb7f7b92ba8fdf2764b70c798a5a1e9bc877740f3662'}
PROTOCOL = dict(动作种子=list(SEEDS),环境种子=ENV_SEED,初态=list(IDS),顺序=list(CLS),
                重规划步数=5,最大步数=200,教师=False,基础策略=False,目标局数=360,
                截止时间='2026-12-30T08:00:00+08:00',说明='独立补测，禁止混入种子 42 的主比较')
def need(ok,why):
    if not ok:raise RuntimeError(why)
def read(p):return json.loads(p.read_bytes())
def digest(data):return hashlib.sha256(data).hexdigest()
def sha(p):return digest(p.read_bytes())
def store(p,v,immutable=False):
    need(HERE in p.resolve().parents and p==p.resolve(),'输出路径异常')
    p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.tmp-{os.getpid()}-{time.time_ns()}')
    with tmp.open('x') as f:
        json.dump(v,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    if immutable:
        if p.exists():
            need(read(p)==v,'已有结果与计划不符')
            tmp.unlink()
        else:
            tmp.rename(p)
    else:tmp.replace(p)
def shard(g):
    need(g in (0,1,2),'无效设备')
    return IDS[g::3]
def row_path(seed,label,i):
    need(seed in SEEDS and label in CLS and i in IDS,'分片范围外')
    return HERE/'rows'/str(seed)/label/f'{i:02}.json'
def valid(row,plan,seed,label,i):
    need(row['动作种子']==seed and row['初态']==i and row['组']==label and row['环境种子']==ENV_SEED,'行身份异常')
    need(row['GPU']==(i-20)%3 and row['模型']==plan['checkpoints'][label]['proof']['full'],'设备或模型异常')
    need(row['脚本']==plan['code'] and row['教师调用']==0 and row['基础策略'] is False,'评估协议改变')
    n=row['步'];win=row['整任务成功']
    need(type(n) is int and 1<=n<=200 and type(win) is bool and row['超时']==(n==200 and not win),'局长或状态异常')
    for k in ('入屉','关屉'):
        v=row[k]
        need((v is None and not win) or (type(v) is int and 0<=v<=n),'事件时点异常')
    need(len(row['动作摘要'])==64 and row['秒']>0,'动作或耗时缺失')
    return row

def pending(plan,g):
    for seed in SEEDS:
        for label in CLS:
            missing=[]
            for i in shard(g):
                p=row_path(seed,label,i)
                if p.exists():valid(read(p),plan,seed,label,i)
                else:missing.append(i)
            if missing:yield seed,label,missing

def aggregate(plan):
    totals={};n=0
    for seed in SEEDS:
        rows={}
        for label in CLS:
            results={}
            for i in IDS:
                p=row_path(seed,label,i)
                if p.exists():results[i]=valid(read(p),plan,seed,label,i)
            n+=len(results);rows[label]=results
        scores={k:dict(已完成=len(xs),成功=sum(x['整任务成功'] for x in xs.values()),
            总推理交互秒=sum(x['秒'] for x in xs.values())) for k,xs in rows.items()}
        contrasts={}
        for left,right in [('A060','C060'),('C000','C060'),('C000','C180'),('C060','C180')]:
            ids=sorted(rows[left].keys()&rows[right].keys())
            a={i for i in ids if rows[left][i]['整任务成功']}
            b={i for i in ids if rows[right][i]['整任务成功']}
            contrasts[left+'→'+right]=dict(配对数=len(ids),配对初态=ids,转成功=sorted(b-a),转失败=sorted(a-b),
                相同初态净增=len(b)-len(a),完整30局净增比例=(len(b)-len(a))/30 if len(ids)==30 else None)
        totals[str(seed)]=dict(按权重=scores,按相同初态配对=contrasts)
    return dict(协议=PROTOCOL,已完成=n,全量完成=n==PROTOCOL['目标局数'],分种子=totals)

def admission(data,queue,expected):
    need(queue.get('phase')=='全部完成' and queue.get('child') is None,'C 队列尚未完成')
    need(data==expected and data['组']=='C' and data['训练局数']==180 and data['更新']==510,'C 正式验收不通过')
    cnt=data['优化器更新']
    need(cnt['actor']==0 and cnt['critic']==5100 and cnt['editor']==cnt['temperature']==510,'更新计数异常')
def inventory(raw):
    cards={}
    for line in raw.strip().splitlines():
        k,u,total,used,free=map(str.strip,line.split(','))
        cards[int(k)]=(u,int(total),int(used),int(free))
    need(set(cards)=={0,1,2},'物理卡数量不符')
    for g,uuid in enumerate(GPU_IDS):
        u,total,used,free=cards[g]
        need(u==uuid and total>=80000 and used<512 and free>=76000,'设备不匹配或仍被占用')
    return cards
def available():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used,memory.free','--format=csv,noheader,nounits'],text=True,timeout=15)
    cards=inventory(raw)
    jobs=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15)
    need(not any(k in jobs for k in GPU_IDS),'发现未退出的计算进程')
    return cards
def time_ok(margin):
    return time.time()+margin<DEADLINE and not (HERE/'STOP').exists()
def sources():
    need(HERE==CLOUD and CROOT.resolve()==CROOT and NEW.resolve()==NEW and OLD.resolve()==OLD,'仅允许指定作业内独立目录')
    for f,h in SOURCE.items():need(sha(CROOT/f)==h,'训练或验收源码有变化')
    sys.path.insert(0,str(CROOT))
    import train180,accept180
    need(Path(train180.__file__).resolve().parent==CROOT and Path(accept180.__file__).resolve().parent==CROOT,'模块位置异常')
    train180.deps()
    need(sha(train180.BASE3/'expo_ft/agents/alg/expo_ft.py')=='016d771c8e969ad2cb4f47371b63bbcb72027ed1e7e4b4b760140b9edbf2b2e5','学习器代码变化')
    return train180,accept180

def check_models():
    train,accept=sources()
    q=read(CROOT/'queue-status.json')
    need(q.get('phase')=='全部完成' and (NEW/'accepted.json').is_file(),'C 组尚未完整验收，禁止启动')
    admission(read(NEW/'accepted.json'),q,accept.check(NEW))
    need(not (CROOT/'PAUSE').exists() and not (CROOT/'STOP').exists(),'C 组被暂停')
    orig=read(NEW/'initial.json')
    need(orig==read(OLD/'initial.json'),'A 与 C 的起点不一致')
    entries={}
    for label,root,tag,updates,epi in [('C060',NEW,'E060',150,60),('A060',OLD,'E060',216,60),
                                        ('C180',NEW,'E180',510,180),('C000',NEW,'U000',0,0)]:
        stage=root/('eval-'+tag)
        complete=read(stage/'complete.json')
        proof=complete['proof'];step=proof['step']
        need(complete['updates']==updates==proof['updates'] and complete['episodes']==epi and
             proof['actor']==orig['actor'] and proof['ledger']['optimizer_updates']['actor']==0,'权重时点或冻结状态异常')
        wins,_=accept._evaluate(root,tag,'expo',updates)
        need(len(wins)==complete['scores']['expo'],'原评估汇总冲突')
        if label=='A060':need(step==10428 and len(wins)==18,'历史 A 身份异常')
        if epi:
            path=root/'checkpoints'
            saved=read(root/f'proof-{step}.json')
            host=root/f'host-{step}.json'
            need(saved.pop('host')==sha(host) and saved==proof and read(host)['completed_episodes']==epi,'模型不匹配主机快照')
        else:
            path=stage/'weights'
            need(step==0 and read(stage/'weights-proof.json')['proof']==orig==proof,'初始模型权重异常')
        meta=path/str(step)/'_CHECKPOINT_METADATA'
        need(meta.resolve()==meta and read(meta)['commit_timestamp_nsecs']>0 and
             all((meta.parent/k).is_dir() for k in ('params','agent')),'断点未提交')
        entries[label]=dict(path=str(path),step=step,meta=sha(meta),proof=proof)
    return dict(protocol=PROTOCOL,code=sha(Path(__file__).resolve()),checkpoints=entries)
def pair_manifest(train,folder):
    f=folder/'task.json'
    v=read(train.TASK3);cfg=v['tasks'][0]
    need(cfg['test_init_ids']==list(IDS) and cfg['task_id']==5 and cfg['eval_max_episode_steps']==200,'评估任务不一致')
    cfg.update(fsdp_devices=1,render_gpu=0,infer_gpu=0)
    store(f,v,immutable=True)
    return f
def arguments(base,folder,manifest):
    remove={'--fsdp_devices','--libero_manifest','--libero_episode_budget','--checkpoint_model','--checkpoint_buffer',
            '--checkpoint_interval','--output_dir','--run_name','--keep_period'}
    args=[s for s in base if s.split('=')[0] not in remove]
    need(not any(s.startswith(('--hindsight_enabled','--decision_enabled','--overwrite','--resume','--libero_eval_only')) for s in args),'不允许改动模式')
    return args+['--fsdp_devices=1','--libero_manifest='+str(manifest),'--libero_eval_only','--resume',
                 '--output_dir='+str(folder),'--run_name=probe']

def one_trial(drv,EnvBase,agent,task,g,seed,label,i,plan):
    import numpy as np
    need(i in shard(g) and seed in SEEDS and label in CLS,'越界')
    start=time.monotonic()
    actions=hashlib.sha256()
    tracking={'入屉':None,'关屉':None,'步':0}
    class Env(EnvBase):
        def __init__(self,config,**kw):
            need(kw=={'split':'test','seed':seed},'随机数入口发生变化')
            # 仅更改策略噪声。环境重置的随机种子与主试验一致。
            full=copy.copy(config)
            full.test_init_ids=list(IDS)
            super().__init__(full,split='test',seed=ENV_SEED)
        def rec(self):
            for k,v in [('in','入屉'),('close','关屉')]:
                if tracking[v] is None and self._sim.env._eval_predicate(self.goals[k]):tracking[v]=tracking['步']
        def reset(self,init_id=None):
            need(init_id==i,'初态不匹配')
            obs=super().reset(init_id)
            self.goals={t[0].lower():t for t in self._sim.env.parsed_problem['goal_state']}
            self.rec();return obs
        def step(self,a):
            raw=np.asarray(a,dtype='<f4')
            need(raw.shape==(7,) and np.isfinite(raw).all(),'动作维度或数值异常')
            actions.update(raw.tobytes())
            out=super().step(a)
            tracking['步']+=1
            self.rec();return out
    old=task.config.test_init_ids
    need(list(old)==list(IDS),'初态集合异常')
    task.config.test_init_ids=[i]
    try:res=drv.evaluate(agent,[task],1,seed,5,'test',sft_only=False,env_factory=Env)
    finally:task.config.test_init_ids=old
    rows=res['tasks'][task.id]['trials']
    need(len(rows)==1 and rows[0]['init_id']==i and rows[0]['steps']==tracking['步'] and not res['sft_only']
         and rows[0]['command']==task.main_command and res['split']=='test','回合记录不一致')
    win=bool(rows[0]['success'])
    row=dict(tracking,动作种子=seed,初态=i,环境种子=ENV_SEED,GPU=g,组=label,整任务成功=win,
             超时=not win and tracking['步']==200,模型=plan['checkpoints'][label]['proof']['full'],
             动作摘要=actions.hexdigest(),教师调用=res['teacher_calls'],基础策略=False,脚本=plan['code'],
             秒=time.monotonic()-start,完成时间=time.time())
    return valid(row,plan,seed,label,i)

def worker(g):
    plan=check_models()
    need(read(HERE/'plan.json')==plan,'配置或证据变化')
    need(os.environ['CUDA_VISIBLE_DEVICES']==str(g) and os.environ['MUJOCO_EGL_DEVICE_ID']==str(g)
         and os.environ['EXPO_FSDP_DEVICES']=='1' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID','设备绑定异常')
    jobs=list(pending(plan,g))
    if not jobs or not time_ok(140):return
    train,_=sources()
    folder=HERE/f'gpu-{g}'/str(time.time_ns())
    manifest=pair_manifest(train,folder)
    (folder/'probe/checkpoints').mkdir(mode=0o700,parents=True,exist_ok=False)
    args=arguments(train.recipe('C'),folder,manifest)
    os.environ.update(RSI_RENDER_REPORT=str(folder/'renderer.json'),WANDB_MODE='disabled',WANDB_DISABLED='true')
    os.environ['XLA_FLAGS']=(os.environ.get('XLA_FLAGS','')+' --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true').strip()
    os.chdir(train.BASE3)
    sys.path.insert(0,str(train.BASE3))
    sys.argv=[sys.argv[0],*args]
    import train_pi_robo as main
    import jax
    import orbax.checkpoint as ocp
    from expo_ft import libero_driver as drv
    from expo_ft.agents.alg.expo_ft import restore_checkpoint
    from expo_ft.env.libero_pro_adapter import LiberoProEnv,episode_step_limit
    need(len(jax.devices())==1 and jax.devices()[0].platform=='gpu','单卡分片异常')
    fp=train.deps().extract111(train.Q/'qcheck_eval.py','fingerprint',dict(hashlib=hashlib,require=need))
    def validate(flags,tasks):
        need(flags.libero_eval_only and flags.resume and flags.fsdp_devices==1 and not flags.overwrite and
             not flags.decision_enabled and not flags.hindsight_enabled and not flags.libero_sft_only,'仅允许撤教师评估')
        drv._validate_single_task(flags,tasks)
        obj=tasks[0]
        need(obj.id=='libero90_task_5' and obj.config.fsdp_devices==1 and
             list(obj.config.test_init_ids)==list(IDS) and episode_step_limit(obj.config,'test')==200,'试验条件冲突')
    drv.validate_v4_run=validate
    def load(label):
        desc=plan['checkpoints'][label]
        class Pinned:
            def all_steps(self):return (desc['step'],)
            def restore(self,requested,**kwargs):
                need(requested in (None,desc['step']),'恢复步数偏移')
                path=Path(desc['path']);step=desc['step']
                need(sha(path/str(step)/'_CHECKPOINT_METADATA')==desc['meta'],'权重元数据变化')
                handlers={k:ocp.PyTreeCheckpointHandler() for k in ('agent','params')}
                opts=ocp.CheckpointManagerOptions(read_only=True,create=False,enable_async_checkpointing=False)
                with ocp.CheckpointManager(str(path),item_handlers=handlers,options=opts) as m:
                    need(step in m.all_steps(),'目标权重不存在')
                    return m.restore(step,**kwargs)
        return Pinned()
    main.initialize_checkpoint_dir=lambda *a,**kw:(load(jobs[0][1]),True)
    def verify_model(label,desc,agent):
        import numpy as np, tensorstore as ts
        from expo_ft.agents.alg.expo_ft import _split_params
        p=Path(desc['path'])/str(desc['step'])
        _,params=_split_params(agent.replace(_infer_cache=None))
        kv={'driver':'ocdbt','base':'file://'+str(p/'params')+'/'}
        ns={n.decode().split('/')[0] for n in ts.KvStore.open(kv).result().list().result() if n.endswith(b'/.zarray')}
        items={}
        for path,v in jax.tree_util.tree_flatten_with_path(params)[0]:
            name='.'.join(str(getattr(t,'key',getattr(t,'name',getattr(t,'idx',None)))) for t in path)
            need(name not in items,'参数键冲突')
            items[name]=v
        need(len(ns)==228 and set(items)==ns,'恢复与保存参数名不同 '+str(sorted(set(items)^ns)[:3]))
        hashes={}
        for name in sorted(ns):
            raw=ts.open({'driver':'zarr','kvstore':kv,'path':name},open=True,read=True).result()
            before=np.asarray(raw.read().result())
            after=np.asarray(jax.device_get(items[name]))
            need(before.dtype==after.dtype and before.shape==after.shape and digest(before.tobytes())==digest(after.tobytes()),'推理张量不一致 '+name)
            hashes[name]=[str(after.dtype),list(after.shape),digest(after.tobytes())]
            del before,after,raw
        check=dict(模型=desc['proof']['full'],保存位置=str(p),推理权重=hashes,恢复完整状态=fp(agent.replace(_infer_cache=None)))
        store(HERE/f'verified-{g}-{label}.json',check,immutable=True)
        print('逐一核对通过',g,label,len(ns),check['恢复完整状态']==check['模型'],flush=True)
    def run(flags,tasks,agent,proc,pinned,save,log_dir,start):
        validate(flags,tasks)
        need(flags.replan_steps==5 and agent.N==8 and start==plan['checkpoints'][jobs[0][1]]['step'],'首个模型恢复错误')
        for k,(seed,label,ids) in enumerate(jobs):
            if not time_ok(60):return
            if seed != SEEDS[0] and label==CLS[0] and not time_ok(620):return
            desc=plan['checkpoints'][label]
            if k:
                agent=restore_checkpoint(load(label),agent.replace(_infer_cache=None),step=desc['step'])
            agent=jax.tree_util.tree_map_with_path(train.canonical,agent)
            verify_model(label,desc,agent)
            agent=agent.cache_infer_params()
            for i in ids:
                if not time_ok(35):return
                row=one_trial(drv,LiberoProEnv,agent,tasks[0],g,seed,label,i,plan)
                store(row_path(seed,label,i),row,immutable=True)
                print(g,seed,label,i,row['整任务成功'],row['秒'],flush=True)
    drv.run_training=run
    main.app.run(main.main)

def supervise(lock):
    plan=check_models()
    need(time_ok(180),'剩余时间不足')
    available()
    store(HERE/'plan.json',plan,immutable=True)
    children=[]
    try:
        for g in range(3):
            if not list(pending(plan,g)):continue
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),EXPO_FSDP_DEVICES='1',MUJOCO_EGL_DEVICE_ID=str(g),
                     CUDA_DEVICE_ORDER='PCI_BUS_ID',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                     NUMBA_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled',WANDB_DISABLED='true')
            with (HERE/f'gpu-{g}.log').open('ab') as out:
                child=subprocess.Popen(['bash',str(BASE/'task5-env.sh'),str(HERE/'holdout.py'),'worker',str(g),str(lock.fileno())],
                    env=env,cwd=HERE,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),),start_new_session=True)
            children.append(child)
        store(HERE/'active.json',dict(pid=os.getpid(),children=[p.pid for p in children],started=time.time()))
        while any(p.poll() is None for p in children):
            time.sleep(2)
    finally:
        for p in children:p.wait()
        store(HERE/'summary.json',aggregate(plan))
        store(HERE/'finished.json',dict(pid=os.getpid(),codes=[p.returncode for p in children],end=time.time()))
    need(all(p.returncode==0 for p in children),'有分片异常退出，请核对各卡日志和已存回合')
def main():
    os.umask(0o077)
    need(sys.flags.dont_write_bytecode or os.environ.get('PYTHONDONTWRITEBYTECODE')=='1','请使用 python3 -B')
    args=sys.argv[1:]
    if args==['plan']:print(json.dumps(PROTOCOL,ensure_ascii=False));return
    need(HERE==CLOUD,'只能部署在专用目录')
    if args==['status']:
        print(json.dumps(aggregate(read(HERE/'plan.json')),ensure_ascii=False));return
    if args==['check']:
        plan=check_models();print('C 验收及权重核对通过',list(plan['checkpoints']),time_ok(180),available());return
    need(args and args[0] in ('start','supervise','worker'),'仅允许 plan、check、start、status')
    if args==['start']:
        need(time_ok(180),'截止时间或手动停止')
        plan=check_models()
        need(any(list(pending(plan,g)) for g in range(3)),'无待测样本')
        available()
        with (HERE/'run.lock').open('a+') as lock,(HERE/'run.log').open('ab') as out:
            fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
            p=subprocess.Popen([sys.executable,'-u','-B',str(HERE/'holdout.py'),'supervise',str(lock.fileno())],
               pass_fds=(lock.fileno(),),start_new_session=True,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,cwd=HERE)
            print('已启动校验进程',p.pid)
    else:
        with os.fdopen(int(args[-1]),'a+') as lock:
            need(os.path.samestat(os.fstat(lock.fileno()),(HERE/'run.lock').stat()),'队列锁错误')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args[0]=='supervise' and len(args)==2:supervise(lock)
            elif args[0]=='worker' and len(args)==3:worker(int(args[1]))
            else:raise ValueError('命令不支持')

if __name__=='__main__':main()
