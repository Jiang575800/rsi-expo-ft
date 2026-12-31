"""CPU 核对原版任务、参数、权重及 LoRA 形状。仅使用本地资产。"""
from protocol import *
def verify():
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('JAX_PLATFORMS')=='cpu','预检必须在CPU')
    os.chdir(SRC)

    sys.argv=argv(29)
    import tensorflow_probability.substrates.jax
    import train_robo as tr
    import jax
    from scripts.libero.libero_runtime import get_libero_task_info, _torch_load
    from faster.agents import pi05 as pi
    from faster.agents.pi05_expo_learner import Pi05EXPOLearner
    import importlib.metadata as m
    out={'源码':digest(X/'sources.json'),'时间':time.time(),'任务':{},'运行环境':{n:m.version(n) for n in (
        'flax','optax','orbax-checkpoint','jax','chex','tensorflow-probability','numpy','robosuite','mujoco','gym','torch')}}
    need(out['运行环境'] == PLAN['runtime'], '实际 Python 依赖与锁定版本不符')
    flags = tr.FLAGS
    flags(sys.argv)
    for t,name in NAMES.items():
        flags.libero_task_id=t
        flags.max_steps=STOPS[t]
        flags.log_dir=str(run(t)/"official")
        validate(flags,t)
        q,p=get_libero_task_info(repo_path=str(SIM),variant='libero',suite_or_group='libero_90',task_id=t,
                bddl_root='',init_root='',image_flip_mode='')
        n=len(_torch_load(q.init_states_path))
        need(q.task_name==name and n==50 and q.max_episode_length==400 and q.image_flip_mode=='rot180',name)
        out['任务'][t]=dict(名称=name,初态数=n,步数=STOPS[t],指令=q.task_prompt,参数=argv(t)[1:],
                          任务文件=digest(q.bddl_path),初态文件=digest(q.init_states_path))
        print(t,name,n,flush=True)
        ref=PLAN['tasks'][str(t)]
        need(out['任务'][t]['任务文件']==ref['bddl'] and
             out['任务'][t]['初态文件']==ref['initial_states'],'任务或初态文件不同')
        p.config_dir.cleanup()
    kw=dict(flags.config)
    kw.pop('model_cls')
    tr._configure_pi_expo_kwargs(kw)
    cfg=pi.pi05_train_config_with_lora_finetune(kw['pi05_train_config'])
    out['归一化']=sorted(cfg.data.create(cfg.assets_dirs,cfg.model).norm_stats)
    state,sh=pi._init_train_state(cfg,jax.random.key(SEED),kw['pi05_mesh'],resume=True)
    params=pi._load_weights_and_validate(cfg.weight_loader,pi._state_to_pure_dict(state.params))
    out['基础张量']=len(jax.tree.leaves(params))
    out['基础参数']=sum(x.size for x in jax.tree.leaves(params))
    out['模型张量']=len(jax.tree.leaves(state.params))
    out['LoRA张量']=len(jax.tree.leaves(pi.pi05_get_trainable_params(state,cfg.trainable_filter)))
    need((out['基础张量'],out['模型张量'],out['LoRA张量'])==(51,71,20),'参数数目异常')
    out['基础元数据']=digest(BASE/'params/_METADATA')
    out['归一化摘要']=digest(BASE/'assets/physical-intelligence/libero/norm_stats.json')
    out['分词表']=digest(ROOT/'openpi-cache/big_vision/paligemma_tokenizer.model')
    need(out['基础参数']==3353433872, '基座参数总量不同')
    print('预检通过',out['基础参数'],out['LoRA张量'])
if __name__=='__main__':verify()
