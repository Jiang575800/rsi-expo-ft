"""在任务 5 原始双卡环境中复用短跑的策略、采样及评估函数，按 180 个完整回合结算。"""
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
ARMS = ('freeze', 'original', 'expert')
PINS = {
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
    check(R == Path('/trisol/output/rsi-task5-online180-1229'), '工作目录异常')
    for f,h in PINS.items():
        check(digest(f)==h, f.name)
    sys.path.insert(0, str(Q))
    import qentry117 as prior
    check(Path(prior.__file__).resolve()==Q/'qentry117.py', '入口不匹配')
    for f,h in read(PAIR/'矩阵.json')['pins_pair'].items():
        check(digest(R.parent/f)==h, f)
    for f,h in prior.PINS111.items():
        check(digest(Q/f)==h, f)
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
    return args+['--seed=842','--fsdp_devices=2','--libero_manifest='+str(PAIR/'task.json'),
                 '--output_dir='+str(R/'runs'),'--run_name='+arm]

def once(s, a, b):
    check(s.count(a)==1, '源码位置不唯一 '+a)
    return s.replace(a,b)

def build(prior):
    src = prior.driver110(SOURCE.read_text())
    # 每局所有已到期更新都执行完。保留原采样与核账函数，去掉试跑的更新数停止条件。
    src = once(src, "while state['updates']<limit110 and not training_budget_reached", "while not training_budget_reached")
    src = once(src, "state['updates']==limit110 or training_budget_reached",
                    "state['completed_episodes'] in (60,120) or training_budget_reached")
    src = once(src, '                diagnostics.append(entry)', '''                diagnostics.append(entry)
                if state['updates']==32:
                    boundary110("u32",agent,processor,state)''')
    src = once(src, 'if state["updates"]!=limit110 or state["last_save"]!=state["step"]:raise RuntimeError("incomplete pilot")',
               '''if state["completed_episodes"]!=180 or state["last_save"]!=state["step"] or state["pending110"] or state["updates"]<=32:raise RuntimeError("incomplete experiment")''')
    return next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=='run_training')

def fncode(node):
    return compile(ast.Module(body=[node],type_ignores=[]), '<online180>', 'exec')

def checkpoint_init():
    # 仅在本进程内限制本次新建的模型断点数，保留最近两个断点和全部回放。
    s = once(AGENT.read_text(), 'max_to_keep=100,', 'max_to_keep=2,')
    return next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name=='initialize_checkpoint_dir')

def preflight():
    prior = deps()
    for arm in ARMS:
        recipe(arm)
    fncode(build(prior))
    fncode(checkpoint_init())
    settle = prior.extract111(SOURCE,'settle_v4_episode',{})
    end = prior.extract111(SOURCE,'training_budget_reached',{})
    for length in (200,137):
        s = dict(updates=0,completed_episodes=0,warmup_steps=0,eligible_steps=0,update_remainder=0,online_successes=0)
        marks = []
        while not end(s,36000,180):
            count = settle(s,dict(complete=True,steps=length,success=False),10,40)
            take = prior.schedule110(s,count,901)
            for k in range(take):
                s['updates']+=1
                if s['updates']==32:
                    marks.append(s['completed_episodes'])
        check(len(marks)==1 and s['updates']==170*length//40 and not s['pending110'] and
              s['warmup_steps']==10*length and s['completed_episodes']==180, '局数与外层更新未对齐')
        print('合成步长核账',length,'第32次更新所在局',marks,'总更新',s['updates'],'余步',s['update_remainder'])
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
        check(os.environ['CUDA_VISIBLE_DEVICES']=='0,1' and os.environ['EXPO_FSDP_DEVICES']=='2'
              and os.environ['MUJOCO_EGL_DEVICE_ID']=='1' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID','双卡配置已改变')
    guard()
    os.environ.update(WANDB_MODE='disabled', WANDB_DISABLED='true', RSI_RENDER_REPORT=str(R/f'{arm}.{os.getpid()}.egl.json'))
    os.environ['XLA_FLAGS']=(os.environ.get('XLA_FLAGS','')+' --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true').strip()
    sys.argv = [sys.argv[0],*args]+(['--resume'] if resume else [])
    store(R/f'{arm}.{os.getpid()}.config.json',dict(arm=arm,args=sys.argv[1:],test_seed=42,train_seed=842,
          checkpoints=2,eval=['U000','U032','E060','E120','E180'],entry=digest(Path(__file__).resolve())))
    os.chdir(B/'baseline-code')
    sys.path.insert(0,str(B/'baseline-code'))
    import expo_ft
    sys.path.insert(0,str(PAIR))
    expo_ft.__path__.insert(0,str(PAIR/'expo_ft'))
    import train_pi_robo as main
    from expo_ft import libero_driver as driver
    from expo_ft.agents.alg import expo_ft as model
    import numpy as np
    import jax
    check(Path(main.__file__).resolve()==PAIR/'train_pi_robo.py' and Path(driver.__file__).resolve()==SOURCE,'训练代码路径')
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

    def wrapper(flags,tasks,agent,processor,manager,save,log_dir,start_step):
        guard()
        check(len(tasks)==1 and len(jax.devices())==2 and flags.seed==842 and flags.replan_steps==5
              and flags.libero_episode_budget==180 and Path(log_dir)==run and not flags.overwrite,'运行参数')
        check(bool(start_step)==resume and not flags.decision_enabled and not flags.hindsight_enabled,'模式')
        if resume:
            h = read(run/f'host-{start_step}.json')
            check(h['settings']['arm110']==arm and h['step']==start_step,'恢复目标')
            for name,key in h['replay_rngs'].items():
                getattr(processor,name).rng = np.asarray(key,np.uint32)
            agent = jax.tree_util.tree_map_with_path(canonical,agent)
            prior.verify110(h,arm,counts(agent))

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
                check(not delta, '起点与历史 U32 不同')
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
            if arm=='freeze':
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
        # 901 超过 36,000 步能够获得的全部更新，仅用于旧函数的计数校验。
        scope = dict(vars(driver),arm110=arm,limit110=flags.max_steps//40+1,guard110=guard,boundary110=boundary,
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

