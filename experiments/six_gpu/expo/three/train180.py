"""在任务 5 原始三卡环境中复用短跑的策略、采样及评估函数，按 180 个完整回合结算。"""
from pathlib import Path
import ast
import hashlib
import inspect
import json
import os
import random
import sys
import time

R = Path(__file__).resolve().parent
B = R.parent / 'rsi-next-task5-prep-1210'
Q = R.parent / 'rsi-task5-q72-1217'
C = R.parent / 'rsi-task5-force-1218/cross67'
PAIR = C / 'pair'
SOURCE = PAIR / 'expo_ft/libero_driver.py'
CONF = B / 'baseline-180/启动配置.json'
AGENT = B / 'baseline-code/expo_ft/agents/alg/agent.py'
ARMS = ('C',)
OLD = R.parent/'rsi-task5-online180-1229/runs/freeze'
DEADLINE = 1798588800  # 北京时间 2026-12-30 08:00
def approaching_end():
    return time.time() >= DEADLINE-120 or (R/'PAUSE').exists()
def lr(arm):
    check(arm=='C','仅运行 C')
    return 1e-4
BASE3 = B/'baseline-code'
TASK3 = B/'baseline-180/task.json'
PINS = {
    BASE3/'train_pi_robo.py':'0d849ba9bf2b5a5e3a3f65b0e7a39794693de641398700e2c603c25b494ea569',
    BASE3/'expo_ft/libero_driver.py':'96709289d9990e6dafe3d7832c55a8e06de7534ce6412672a60358c5537a0ce2',
    TASK3:'a64fac1ee2cbcb14b88425ebb639dc78fb8d045b75d40617ed7f5c4b35c3a8ae',
    Q/'qentry117.py':'fad554521cad831f396e0fda001c20db1966b49f8c880b0785eae2be40bdd9a2',
    AGENT:'371ec41b1e7375a9f0d8a40efa61f87d991d4ceb9bdefe5d877eab8ee61fabcd',
    CONF:'40f678ff11e62744e986393722086c830f230dd4c39041eb7e74decebe878591',
    B/'task5-env.sh':'4f380ca41d268e650787a0d574c3c8c6e2c31947dc56404e1efcaaf26ccaab08',
}

def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)

def read(p):
    return json.loads(p.read_bytes())

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def store(p, obj):
    check(R in p.resolve().parents, '不允许写入本次实验之外的路径')
    tmp = p.with_name(p.name + '.tmp.' + str(os.getpid()))
    with tmp.open('x') as h:
        json.dump(obj, h, ensure_ascii=False, allow_nan=False, sort_keys=True)
        h.flush()
        os.fsync(h.fileno())
    tmp.replace(p)

def deps():
    check(R == Path('/trisol/output/rsi-task5-libero3-1229'), '工作目录异常')
    for f,h in PINS.items():
        check(digest(f)==h, f.name)
    sys.path.insert(0, str(Q))
    import qentry117 as prior
    check(Path(prior.__file__).resolve()==Q/'qentry117.py', '入口不匹配')
    for f,h in read(PAIR/'矩阵.json')['pins_pair'].items():
        check(digest(R.parent/f)==h, f)
    for f,h in prior.PINS111.items():
        check(digest(Q/f)==h, f)
    ref=read(PAIR/'task.json')
    ref['tasks'][0].update(fsdp_devices=3,render_gpu=2,infer_gpu=0)
    check(ref==read(TASK3),'三卡清单的任务与示范不一致')
    recalibrate(prior)
    return prior

def recipe(arm):
    args = read(CONF)['命令'][3:]
    drop = {'--output_dir','--run_name','--seed','--fsdp_devices','--libero_manifest','--keep_period'}
    args = [a for a in args if a.split('=')[0] not in drop]
    check(arm in ARMS and not any(a.startswith(('--overwrite','--resume','--decision_enabled','--hindsight_enabled')) for a in args), '训练开关')
    required = ['--libero_episode_budget=180','--warmup_complete_episodes=10','--max_steps=36000',
                '--step_interval=40','--libero_update_budget=0','--num_updates=0','--utd_ratio=20',
                '--update_type=episode','--batch_size=65','--replan_steps=5','--libero_eval_episodes=30',
                '--checkpoint_buffer','--checkpoint_model','--config.td_candidate_mode=filtered_seed']
    check(all(args.count(a)==1 for a in required), '训练配置')
    path = next(x.split('=',1)[1] for x in args if x.startswith('--config.pi05_weight_loader_path='))
    check(Path(path).is_dir(), '原始混合 SFT 权重缺失')
    replacements={'--batch_size=65':'--batch_size=32','--utd_ratio=20':'--utd_ratio=10',
        '--num_updates=0':'--num_updates=3','--step_interval=40':'--step_interval=1'}
    args=[replacements.get(a,a) for a in args]
    args+=[f'--config.critic_lr={lr(arm)}',f'--config.actor_lr={lr(arm)}']
    return args+['--seed=842','--fsdp_devices=3','--libero_manifest='+str(TASK3),
                 '--output_dir='+str(R/'runs'),'--run_name='+arm]

def once(s, a, b):
    check(s.count(a)==1, '源码位置不唯一 '+a)
    return s.replace(a,b)

def schedule(state,earned,limit):
    n=state['updates']
    pending=state.get('pending110',0)+earned
    if (min(n,pending,earned)<0 or n>limit or state['update_remainder']!=0 or
        n+pending!=3*max(0,state['completed_episodes']-10)):
        raise ValueError('局末三次更新计数不一致')
    take=min(limit-n,pending)
    state['pending110']=pending-take
    return take

def settle(state,info,warmup,interval):
    check(warmup==10 and interval==1, '结算配置')
    if not info['complete']:
        state['budget_cut_steps']+=info['steps']
        return 0
    state['completed_episodes']+=1
    state['online_successes']+=int(info['success'])
    if state['completed_episodes']<=warmup:
        state['warmup_steps']+=info['steps']
        return 0
    state['eligible_steps']+=info['steps']
    return 3

def recalibrate(p):
    if p.schedule110 is schedule:
        return
    import re
    for f in (p.expert_weights,p.actor_draw,p.draw109,p.check109,p.update109,p.verify110):
        src=inspect.getsource(f)
        src=re.sub(r'\b(20|65|650|1300)\b',lambda m:{'20':'10','65':'32','650':'320','1300':'320'}[m.group()],src)
        if f is p.update109:
            src=once(src,'len(jax.devices())==2','len(jax.devices())==3')
        exec(compile(src,'<libero-' +f.__name__+'>','exec'),vars(p))
    p.schedule110=schedule

def valid_code():
    s=(BASE3/'expo_ft/libero_driver.py').read_text()
    for name in ('_validate_single_task','validate_v4_run'):
        fn=next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name==name)
        src=ast.get_source_segment(s,fn)
        if name=='_validate_single_task':
            src=once(src,'(batch_size, 20)','(batch_size, 10)').replace('20 个 {batch_size}', '10 个 {batch_size}')
        else:
            src=once(src,'= 65, 15','= 32, 15')
            src=once(src,'flags.num_updates != 0','flags.num_updates != 3')
            src=once(src,'flags.step_interval != 40','flags.step_interval != 1')
            src=src.replace('每 40 步更新一次','每个有效局更新三次')
        yield compile(src,'<libero-'+name+'>','exec')

def build(prior):
    src = prior.driver110(SOURCE.read_text())
    src = once(src,'flags.fsdp_devices==2','flags.fsdp_devices==3')
    # 每局所有已到期更新都执行完。保留原采样与核账函数，去掉试跑的更新数停止条件。
    src = once(src, "while state['updates']<limit110 and not training_budget_reached", "while not training_budget_reached")
    src = once(src, "state['updates']==limit110 or training_budget_reached",
                    "state['completed_episodes'] in (60,120) or training_budget_reached")
    src = once(src, '                diagnostics.append(entry)', '''                diagnostics.append(entry)
                if state['updates']==32:
                    boundary110("u32",agent,processor,state)''')
    src = once(src, 'if state["updates"]!=limit110 or state["last_save"]!=state["step"]:raise RuntimeError("incomplete pilot")',
               '''if state["completed_episodes"]!=180 or state["last_save"]!=state["step"] or state["pending110"] or state["updates"]<=32:raise RuntimeError("incomplete experiment")''')
    src=once(src,'flags.step_interval==40 and flags.batch_size==65 and flags.utd_ratio==20',
             'flags.step_interval==1 and flags.num_updates==3 and flags.batch_size==32 and flags.utd_ratio==10')
    src=once(src,'state["used_main_windows"] += 65','state["used_main_windows"] += 32')
    src=once(src,'state["used_critic_samples"] += 1300','state["used_critic_samples"] += 320')
    src=once(src,"settings['arm110']=arm110","settings.update(arm110=arm110, group=flags.run_name, critic_lr=flags.config.critic_lr, actor_lr=flags.config.actor_lr, fixed_per_complete_after_warmup=3)")
    src=once(src,'        ep = state["episode"]',"""        if end_night() and state['step']:
            if state.get('last_save')!=state['step']:
                state['last_save']=state['step']
                checkpoint()
            pause_night(state)
            return
        ep = state["episode"]""")
    return next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=='run_training')

def fncode(node):
    return compile(ast.Module(body=[node],type_ignores=[]), '<online180>', 'exec')

def checkpoint_init():
    # 本次全程保留所有完整局断点。
    s = once(AGENT.read_text(), 'max_to_keep=100,', 'max_to_keep=100,')
    return next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name=='initialize_checkpoint_dir')

def preflight():
    prior = deps()
    for arm in ARMS:
        recipe(arm)
    fncode(build(prior))
    fncode(checkpoint_init())
    list(valid_code())
    end = prior.extract111(SOURCE,'training_budget_reached',{})
    for length in (200,137,None):
        s = dict(updates=0,completed_episodes=0,warmup_steps=0,eligible_steps=0,update_remainder=0,online_successes=0)
        marks = []
        while not end(s,36000,180):
            count = settle(s,dict(complete=True,steps=length or (100+s['completed_episodes']%101),success=False),10,1)
            take = prior.schedule110(s,count,32 if s['updates']<32 else 510)
            s['updates']+=take
            if s['updates']==32:
                marks.append(s['completed_episodes'])
                check(s['pending110']==1,'跨 U032')
                s=json.loads(json.dumps(s))
                s['updates']+=prior.schedule110(s,0,510)
            n=s['updates']
            z=dict(actor=0,editor=n,temperature=n,critic=n*10,filter=n*10)
            s.update(settings=dict(arm110='freeze'),optimizer_updates=z,filter_skipped_updates=0,
                     frozen110=n,used_main_windows=n*32,used_critic_samples=n*320)
            prior.verify110(s,'freeze',z)
        check(marks==[21] and s['updates']==510 and not s['pending110'] and s['completed_episodes']==180,'局数与外层更新未对齐')
        print('局末核账',length,marks,s['updates'])
    print('preflight-ok')

def counts(a):
    return dict(actor=int(a.actor_train_state.step),editor=int(a.edit_actor.step),critic=int(a.critic.step),
                temperature=int(a.temp.step),filter=int(a.filter_critic.step))

def canonical(path, v):
    import jax
    import numpy as np
    arr = np.asarray(v) if not hasattr(v,'shape') else v
    if arr.shape!=():
        return v
    w = jax.numpy.asarray(v)
    if str(arr.dtype)!=str(w.dtype):
        check(np.isfinite(arr) and np.asarray(w).item()==np.asarray(arr).item(),'恢复时标量失真')
    return w

def train(arm, resume):
    prior = deps()
    run = R/'runs'/arm
    args = recipe(arm)
    check(run.resolve()==run and run.exists()==resume,'新建或续跑状态不匹配')
    check(not (run/'training-summary.json').exists(), '已有终测')
    def guard():
        check(not (R/'STOP').exists(),'用户暂停')
        check(os.environ['CUDA_VISIBLE_DEVICES']=='0,1,2' and os.environ['EXPO_FSDP_DEVICES']=='3'
              and os.environ['MUJOCO_EGL_DEVICE_ID']=='2' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID','三卡配置已改变')
    guard()
    os.environ.update(WANDB_MODE='disabled', WANDB_DISABLED='true', RSI_RENDER_REPORT=str(R/f'{arm}.{os.getpid()}.egl.json'))
    os.environ['XLA_FLAGS']=(os.environ.get('XLA_FLAGS','')+' --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true').strip()
    sys.argv = [sys.argv[0],*args]+(['--resume'] if resume else [])
    store(R/f'{arm}.{os.getpid()}.config.json',dict(arm=arm,args=sys.argv[1:],test_seed=42,train_seed=842,
          checkpoints=100,eval=['U000','U032','E060','E120','E180'],entry=digest(Path(__file__).resolve())))
    os.chdir(B/'baseline-code')
    sys.path.insert(0,str(B/'baseline-code'))
    import expo_ft
    # 采用已核验的三卡主入口和三卡配置校验。
    import train_pi_robo as main
    from expo_ft import libero_driver as driver
    from expo_ft.agents.alg import expo_ft as model
    import numpy as np
    import jax
    check(Path(main.__file__).resolve()==BASE3/'train_pi_robo.py' and Path(driver.__file__).resolve()==BASE3/'expo_ft/libero_driver.py','训练代码路径')
    check(Path(inspect.getfile(main.initialize_checkpoint_dir)).resolve()==AGENT,'断点代码路径')
    init_ns = dict(main.initialize_checkpoint_dir.__globals__)
    exec(fncode(checkpoint_init()),init_ns)
    main.initialize_checkpoint_dir = init_ns['initialize_checkpoint_dir']
    fp = prior.extract111(Q/'qcheck_eval.py','fingerprint',dict(hashlib=hashlib,require=check))
    replay = prior.extract111(Q/'qonline_native.py','replay_digest',dict(hashlib=hashlib,np=np,need=check))
    ev = prior.extract111(Q/'qonline_stage.py','evaluate',dict(need=check,write=store))
    def evidence(f, obj):
        check(f.name in ('identity.json','repeat.json'), '未预期的旧版回执')
        store(run/f.name,obj)
    prior.write = evidence

    for code in valid_code():
        exec(code,vars(driver))
    def wrapper(flags,tasks,agent,processor,manager,save,log_dir,start_step):
        check(flags.num_updates==3 and flags.batch_size==32 and flags.utd_ratio==10 and
              flags.config.actor_lr==lr(arm) and flags.config.critic_lr==lr(arm),'五项超参数')
        print('已核验',arm,flags.batch_size,flags.utd_ratio,flags.num_updates,flags.config.critic_lr,flags.config.actor_lr,flush=True)
        guard()
        check(len(tasks)==1 and len(jax.devices())==3 and flags.seed==842 and flags.replan_steps==5
              and flags.libero_episode_budget==180 and Path(log_dir)==run and not flags.overwrite,'运行参数')
        check(bool(start_step)==resume and not flags.decision_enabled and not flags.hindsight_enabled,'模式')
        devices=[str(k) for k in jax.devices()]
        mesh=list(agent.data_sharding.mesh.devices.shape)
        check(mesh==[1,3] and flags.fsdp_devices==3 and flags.replan_steps==5,'三卡参数网格')
        parts=sorted({str(v.sharding.spec) for v in jax.tree_util.tree_leaves(agent.actor_train_state)
                      if hasattr(getattr(v,'sharding',None),'spec')})
        store(run/'mesh.json',dict(mesh=mesh,devices=devices,specs=parts,batch_size=flags.batch_size,
              data_sharding=str(agent.actor.data_sharding),utd=flags.utd_ratio,per_episode=flags.num_updates,
              critic_lr=flags.config.critic_lr,actor_lr=flags.config.actor_lr))
        print('参数分片核验',mesh,devices,parts,flush=True)
        if resume:
            h = read(run/f'host-{start_step}.json')
            check(h['settings']['arm110']=='freeze' and h['settings']['group']==arm and h['step']==start_step,'恢复目标')
            for name,key in h['replay_rngs'].items():
                getattr(processor,name).rng = np.asarray(key,np.uint32)
            agent = jax.tree_util.tree_map_with_path(canonical,agent)
            prior.verify110(h,'freeze',counts(agent))

        def boundary(tag, a, proc, s):
            guard()
            ep, u = s['completed_episodes'], s['updates']
            print('阶段',arm,tag,ep,u,s['step'],time.time(),flush=True)
            proof = prior.proof111(a,proc,s,fp,replay)
            initial = run/'initial.json'
            if not s['step']:
                check(tag=='initial' and not resume and not u,'新运行初态')
                historical = read(C/'online114/runs/online114_original_842/initial111.json')
                store(initial,proof)
                delta = [k for k in historical if historical[k]!=proof[k]]
                print('与历史初始指纹的差异字段',delta,flush=True)
                check(not (set(delta)-{'full','actor'}),'起始计数或回放发生变化')
                store(run/'initial-comparison.json',dict(differences=delta,reference='双卡 A 同一起点',reevaluate=True))
            elif tag!='u32':
                host = run/f"host-{s['step']}.json"
                path = run/f"proof-{s['step']}.json"
                stamp = dict(proof,host=digest(host))
                for key,rng in read(host)['replay_rngs'].items():
                    check(np.array_equal(getattr(proc,key).rng,rng),'回放随机状态')
                if tag=='saved':
                    store(path,stamp)
                else:
                    prior.check_resume(read(path),stamp)
            if ep==10 and tag=='saved':
                old=read(OLD/'proof-1773.json')
                keys=[k for k in proof if proof[k]!=old[k]]
                x,y=read(OLD/'host-1773.json'),read(host)
                keys+=[k for k in ('replay_rngs','combine_rng','aux_rng') if x[k]!=y[k]]
                store(run/'warmup-comparison.json',dict(differences=keys,steps=s['step']))
                print('预热与历史差异项',keys,flush=True)
            if arm in ARMS:
                check(proof['actor']==read(initial)['actor'],'冻结组的 VLA 发生变化')
            mark = None
            if tag=='u32':
                mark='U032'
            elif tag=='initial' and ep==0:
                mark='U000'
            elif tag in ('saved','initial') and ep in (60,120):
                mark=f'E{ep:03d}'
            elif tag=='final':
                mark='E180'
            if mark is None:
                return
            folder = run/('eval-'+mark)
            if folder.exists():
                done = folder/'complete.json'
                if done.exists() and read(done)['proof']==proof:
                    return
                folder.rename(run/('earlier-'+mark+'-'+str(time.time_ns())))
            folder.mkdir()
            if mark in ('U000','U032'):
                # 局中更新的评测模型独立存放，禁止将其误读为完整局续训断点。
                m,_=main.initialize_checkpoint_dir(str(folder/'weights'),keep_period=None,overwrite=False,resume=False)
                try:
                    save(m,a.replace(_infer_cache=None),u)
                    m.wait_until_finished()
                    check((folder/'weights'/str(u)/'_CHECKPOINT_METADATA').is_file(),'权重未写完')
                finally:
                    m.close()
                store(folder/'weights-proof.json',dict(proof=proof,episodes=ep,updates=u))
            print('开始评估',arm,mark,ep,u,flush=True)
            py_rng, np_rng = random.getstate(),np.random.get_state()
            try:
                ev(a,tasks[0],folder,u)
            finally:
                random.setstate(py_rng)
                np.random.set_state(np_rng)
            guard()
            prior.check_resume(proof,prior.proof111(a,proc,s,fp,replay))
            score = {k:read(folder/f'qonline-{k}.json')['整任务成功'] for k in ('base','expo')}
            store(folder/'complete.json',dict(proof=proof,episodes=ep,updates=u,scores=score))
            print('评估完成',arm,mark,ep,u,score,flush=True)

        ns = dict(vars(model),masked_update=prior.weighted112,frozen=prior.frozen)
        exec(compile(prior.adapter(Path(model.__file__).read_text(),'expert'),'<expert>','exec'),ns)
        # 510 次为 170 个训练局的固定更新总数。
        def pause(s):
            step=s['step']
            proof=read(run/f'proof-{step}.json')
            check(proof['host']==digest(run/f'host-{step}.json') and proof['updates']==s['updates'],'晨间断点')
            store(run/'paused.json',dict(step=step,ep=s['completed_episodes'],updates=s['updates'],timestamp=time.time()))
            print('已在完整局边界保存',step,flush=True)
        scope = dict(vars(driver),arm110='freeze',limit110=510,guard110=guard,boundary110=boundary,
                     settle_v4_episode=settle,end_night=lambda: (R/'PAUSE').exists(),pause_night=pause,
                     counts110=counts,variants110={'expert':ns['_update_jit']},schedule110=prior.schedule110,
                     verify110=prior.verify110,update109=prior.update109)
        exec(fncode(build(prior)),scope)
        return scope['run_training'](flags,tasks,agent,processor,manager,save,log_dir,start_step)
    driver.run_training = wrapper
    main.app.run(main.main)

if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        preflight()
    else:
        check(len(sys.argv)==3 and sys.argv[2] in ('new','resume'),'请使用队列启动')
        train(sys.argv[1],sys.argv[2]=='resume')

