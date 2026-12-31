"""同一张卡依次执行两到三个独立的作者训练循环。只在初测和完整回合边界切换。"""
import gc,inspect,random,os,sys,tempfile,contextlib,time
from protocol import *
from reproduce import counts,record,snapshot
import math
from compressed import compact

def generator_code(text):
    def change(a,b):
        nonlocal text
        need(text.count(a)==1,'作者入口变化 '+a[:36])
        text=text.replace(a,b)
    change('    pretrain_utd_ratio =', '''    agent = park(agent)
    yield 'initial'
    agent = restore(agent)
    pretrain_utd_ratio =''')
    change('agent, update_info = agent.update(batch, FLAGS.utd_ratio)',
           'agent, update_info = local_update(agent, batch, FLAGS.utd_ratio)')
    change('    inference_stats = flush_inference_stats(inference_stats, FLAGS.max_steps', '''
        if should_run_online_update and i < FLAGS.max_steps and (completed_online_episodes == 1 or completed_online_episodes % QUANTUM == 0):
            agent = park(agent)
            yield 'episode'
            agent = restore(agent)
    inference_stats = flush_inference_stats(inference_stats, FLAGS.max_steps''')
    return compile(text,'<EXPO独立循环>','exec')

def park(agent):
    import jax
    leaves,shape=jax.tree_util.tree_flatten(agent)
    specs=[x.sharding if isinstance(x,jax.Array) else None for x in leaves]
    host=jax.device_get(leaves)
    return host,specs,shape

def restore(state):
    import jax
    host,specs,shape=state
    leaves=[jax.device_put(x,sh) if sh is not None else x for x,sh in zip(host,specs)]
    return jax.tree_util.tree_unflatten(shape,leaves)

def backed(parent,t):
    import numpy as np
    class Replay(compact(parent)):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.local_files=[]
            for key in ('observations','next_observations'):
                raw=self.dataset_dict[key]
                need(raw.dtype==np.uint8 and raw.shape[0]==80000,'回放容量或类型错误')
                f=tempfile.TemporaryFile(dir=run(t))
                self.local_files.append(f)
                self.dataset_dict[key]=np.memmap(f,mode='w+',shape=raw.shape,dtype=raw.dtype)
    return Replay

def task(t,tr,quantum):
    import scripts.libero.libero_bridge as bridge
    bridge.SERVER_PATH=X/'egl_bridge.py'
    from scripts.libero.libero_bridge import make_libero_envs_bridge
    from faster.agents.pi05_expo_learner import Pi05EXPOLearner
    import numpy as np,jax
    current=dict(episode=0,controls=0,calls=0,updates=0,within=0,step=0)
    scores=[]
    pending={}
    samples=[]
    wrapped={}
    wrap=tr._wrap_pi_obs_env_pair
    original_eval=tr.maybe_evaluate_robo
    original_update=Pi05EXPOLearner.update
    def wrap_pair(*args,**kwargs):
        env,test=wrap(*args,**kwargs)
        need(env is not test and env.task_name==test.task_name==NAMES[t],'任务身份')
        need(env.max_episode_length==test.max_episode_length==400 and env.num_initial_states==test.num_initial_states==50,'环境初态')
        wrapped.update(train=env,test=test)
        act=env.step
        check=test.step
        def train_step(action):
            need(not pending,'局末更新未完成')
            result=act(action)
            _,_,done,info=result
            n=int(info['chunk_steps'])
            need(1<=n<=10,'动作块长度')
            current['controls']+=n
            current['within']+=n
            current['step']=current['calls']
            current['calls']+=1
            if done:
                ep=info['episode']
                need(1<=ep['length']==current['within']<=400 and ep['return'] in (0,1),'训练成败或步长')
                pending.update(success=int(ep['return']),length=current['within'],initial=current['episode']%50)
                current['within']=0
            return result
        def test_step(action):
            result=check(action)
            _,_,done,info=result
            if done:
                ep=info['episode']
                need(ep['return'] in (0,1) and 1<=ep['length']<=400,'测试成败或步长')
                samples.append(dict(initial=20+len(samples),success=int(ep['return']),length=int(ep['length'])))
            return result
        env.step=train_step
        test.step=test_step
        return env,test
    def update(self,batch,utd_ratio):
        need(pending and utd_ratio==10 and len(batch['actions'])==320,'局末更新节奏或批量')
        agent,info=original_update(self,batch,utd_ratio)
        current['updates']+=1
        if current['updates']%3==0:
            current['episode']+=1
            state=counts(agent,3*current['episode'])
            need(all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(info)),'非有限更新')
            event=dict(current,kind='episode',optimizer=state,**pending)
            pending.clear()
            if current['episode']==1 or (OUTPUT/'PAUSE').exists():
                event['model']=snapshot(t,'episode-'+str(current['episode']),agent,current)
            record(t,event)
            if (OUTPUT/'PAUSE').exists():
                save(run(t)/'paused.json',event,once=True)
                raise SystemExit(77)
        return agent,info
    def evaluate(agent,env,*args,**kwargs):
        i=int(kwargs['step'])
        need(env is wrapped['test'] and i==current['step']==len(scores)*2000 and kwargs['num_episodes']==20,'测试时点')
        need(current['calls']==(0 if i==0 else i+1) and not pending and not samples,'计数不符')
        state=counts(agent,3*current['episode'])
        need(env._fixed_eval==(SEED+1,20),'测试初态')
        record(t,dict(current,kind='testing',optimizer=state))
        result=original_eval(agent,env,*args,**kwargs)
        wins=sum(x['success'] for x in samples)
        need(len(samples)==20 and math.isclose(float(result['return']),wins/20,abs_tol=1e-6),'测试回执')
        need(abs(sum(x['length'] for x in samples)/20-result['length'])<1e-4,'测试时长')
        snap=snapshot(t,f'step-{i}',agent,current)
        event=dict(current,kind='eval',optimizer=state,wins=wins,total=20,rows=list(samples),model=snap)
        save(run(t)/f'eval-{i}.json',event,once=True)
        record(t,event)
        samples.clear()
        scores.append(wins)
        return result
    ns=dict(vars(tr))
    ns.update(_make_libero_envs=make_libero_envs_bridge,_wrap_pi_obs_env_pair=wrap_pair,
              maybe_evaluate_robo=evaluate,local_update=update,QUANTUM=quantum,
              RoboImageReplayBuffer=backed(tr.RoboImageReplayBuffer,t),park=park,restore=restore)
    exec(generator_code(inspect.getsource(tr.main)),ns)
    validate(tr.FLAGS,t)
    try:
        yield from ns['main']([sys.argv[0]])
    finally:
        for env in wrapped.values():env.close()
    need(current['calls']==STOPS[t]+1 and len(scores)==STOPS[t]//2000+1 and not pending,'缺少测点')
    need(current['updates']==3*current['episode'] and current['episode']>0,'局末更新')
    save(run(t)/'complete.json',dict(current,task=t,wins=scores,seed=SEED,events=digest(run(t)/'events.jsonl')),once=True)

def lane(g,tasks):
    os.umask(0o077)
    os.chdir(SRC)
    sys.argv=argv(tasks[0])
    import tensorflow_probability.substrates.jax
    import train_robo as tr
    import jax,numpy as np
    plan=PLAN
    need(tasks and len(set(tasks)) == len(tasks) and all(t in NAMES for t in tasks) and os.environ['CUDA_VISIBLE_DEVICES']==str(g),'卡分派')
    need(len(jax.devices())==1 and jax.devices()[0].platform=='gpu','单卡隔离')
    tr.FLAGS(sys.argv)
    rngs={}
    contexts={t:task(t,tr,plan['rotation']) for t in tasks}
    while contexts:
        for t in list(contexts):
            start=load(run(t)/'start.json')
            need(start['task']==t and start['gpu']==g and start['argv']==argv(t),'任务配置')
            sys.argv=argv(t)
            f=tr.FLAGS
            f.libero_task_id=t
            f.max_steps=STOPS[t]
            f.log_dir=str(run(t)/'official')
            validate(f,t)
            if t in rngs:
                random.setstate(rngs[t][0]);np.random.set_state(rngs[t][1])
            save(OUTPUT/f'card-{g}.json',dict(task=t,time=time.time(),pid=os.getpid(),remaining=list(contexts)))
            print('上卡',g,t,time.time(),flush=True)
            with (run(t)/'run.log').open('a',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                try:phase=next(contexts[t])
                except StopIteration:
                    del contexts[t]
                    phase='finished'
                except BaseException:
                    import traceback
                    traceback.print_exc()
                    raise
                finally:
                    rngs[t]=(random.getstate(),np.random.get_state())
            gc.collect()
            print('本次结束',g,t,phase,time.time(),flush=True)
if __name__=='__main__':
    lane(int(sys.argv[1]),list(map(int,sys.argv[2:])))
