"""任务 5 固定模型、前十个筛查初态的进程内复测与跨进程重载复测。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'rsi-next-task5-prep-1210'
CODE = SOURCE / 'baseline-code'
OLD = ROOT.parent / 'rsi-task5-fixed-1216' / 'runs' / 'E2_42_520'
TASK = 'libero90_task_5'
IDS = list(range(20,30))
SEED = 42


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def fingerprint(tree):
    """分叶拷回 CPU，避免一次复制整个模型。"""
    import jax
    import numpy as np
    h = hashlib.sha256()
    for i, x in enumerate(jax.tree.leaves(tree)):
        arr = np.asarray(jax.device_get(x))
        require(not arr.dtype.hasobject, '出现不可复现的对象指纹')
        h.update(str((i, arr.shape, str(arr.dtype))).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def prepare(out, resume=False):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(CODE)
    sys.path.insert(0, str(CODE))
    os.environ['RSI_RENDER_REPORT'] = str(out / 'egl.json')
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ.setdefault('MUJOCO_EGL_DEVICE_ID','2')
    config = read(SOURCE/'baseline-180/启动配置.json')['命令'][3:]
    omit = {'--output_dir','--run_name','--libero_episode_budget','--checkpoint_buffer',
            '--checkpoint_model','--keep_period','--overwrite','--resume','--libero_eval_only'}
    sys.argv = [sys.argv[0], *(arg for arg in config if arg.split('=')[0] not in omit),
                f'--output_dir={out}', '--run_name=check']
    if resume:
        sys.argv.extend(['--resume','--libero_eval_only'])
    import train_pi_robo as main
    main.init_wandb = lambda *a, **kw: None
    main.wandb = SimpleNamespace(config=SimpleNamespace(update=lambda *a, **kw: None))
    return main


def evaluate(agent, task):
    import jax
    import numpy as np
    from expo_ft import libero_driver
    from expo_ft.env.libero_pro_adapter import LiberoProEnv, episode_step_limit
    require(task.id==TASK and list(task.config.test_init_ids)==list(range(20,50)), '初态错误')
    require(episode_step_limit(task.config,'test')==200, '评估时限错误')
    rows=[]

    class TraceAgent:
        def __init__(self, model):
            self.model = model

        def replace(self, **kwargs):
            return TraceAgent(self.model.replace(**kwargs))

        def sample_actions(self, obs, **kwargs):
            row=rows[-1]
            plan, model, info=self.model.sample_actions(obs, **kwargs)
            if row['步']==0:
                row['随机键']=np.asarray(jax.random.key_data(self.model.rng)).tolist()
                row['下一键']=np.asarray(jax.random.key_data(model.rng)).tolist()
                row['首块']=np.asarray(plan).tolist()
                require(np.shape(plan)==(10,7) and kwargs['only_base_actions'], '非预期采样')
                key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(42),0),row['初态'])
                np.testing.assert_array_equal(row['随机键'],np.asarray(key))
            return plan, TraceAgent(model), info

    class TraceEnv(LiberoProEnv):
        def reset(self, init_id=None):
            obs=super().reset(init_id)
            self.goals={g[0].lower():g for g in self._sim.env.parsed_problem['goal_state']}
            require(set(self.goals)=={'in','close'}, '任务谓词错误')
            self.row={'初态':int(init_id),'步':0,'入屉':None,'关屉':None,
                      '初始观测':{k:fingerprint(obs[k]) for k in ('image','wrist_image','state')}}
            rows.append(self.row)
            self.digest=hashlib.sha256()
            self.track()
            return obs

        def track(self):
            for goal, tag in [('in','入屉'),('close','关屉')]:
                if self.row[tag] is None and self._sim.env._eval_predicate(self.goals[goal]):
                    self.row[tag]=self.row['步']

        def step(self, action):
            self.digest.update(np.asarray(action).tobytes())
            result=super().step(action)
            self.row['动作摘要']=self.digest.hexdigest()
            self.row['步']+=1
            self.track()
            return result

    metrics=libero_driver.evaluate(TraceAgent(agent.cache_infer_params()),[task],len(IDS),42,5,'test',
                                   sft_only=True,env_factory=TraceEnv)
    require(metrics['teacher_calls']==0 and metrics['sft_only'] and metrics['split']=='test', '评估配置错误')
    require([r['初态'] for r in rows]==IDS, '初态集合错误')
    for row,t in zip(rows,metrics['tasks'][TASK]['trials'],strict=True):
        require((row['初态'],row['步'])==(t['init_id'],t['steps']), '轨迹步数错误')
        row['整任务成功']=bool(t['success'])
        require(0<row['步']<=200 and (row['整任务成功'] or row['步']==200), '时限错误')
    return rows


def compare(left,right):
    keys=('初态','步','入屉','关屉','整任务成功','初始观测','随机键','下一键','首块','动作摘要')
    diffs=[]
    for a,b in zip(left,right,strict=True):
        changes=[k for k in keys if k in a and a[k]!=b[k]]
        if changes:
            record={'初态':a['初态'],'差异':changes}
            if '首块' in changes:
                record['首块最大绝对差']=max(abs(u-v) for x,y in zip(a['首块'],b['首块'],strict=True)
                                           for u,v in zip(x,y,strict=True))
            diffs.append(record)
    return {'一致':not diffs,'差异':diffs,'成功翻转数':sum('整任务成功' in d['差异'] for d in diffs),
            '成功数':[sum(bool(r['整任务成功']) for r in rows) for rows in (left,right)]}


def main():
    start=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['repeat','reload'],required=True)
    parser.add_argument('--attempt',required=True)
    arg=parser.parse_args()
    require(re.fullmatch('[a-zA-Z0-9_-]+',arg.attempt),'非法编号')
    parent=ROOT/'checks'/arg.attempt
    out=parent/arg.mode
    repeat=arg.mode=='repeat'
    old=read(OLD/'评估-520.json')
    require(old['更新']==520 and old['组']=='E2_42_520', '原模型错误')
    ref=None if repeat else read(parent/'repeat/result.json')
    ckpts=OLD/'checkpoints'
    meta=ckpts/'520/_CHECKPOINT_METADATA'
    require(read(meta)['commit_timestamp_nsecs']>0, '检查点未提交')
    entry=prepare(out,resume=True)
    import orbax.checkpoint as ocp
    from expo_ft import libero_driver
    handlers={k:ocp.PyTreeCheckpointHandler() for k in ('agent','params')}
    options=ocp.CheckpointManagerOptions(read_only=True,create=False,enable_async_checkpointing=False)

    class Pinned:
        def all_steps(self):
            return (520,)
        def restore(self, requested, **kwargs):
            require(requested in (None,520),'检查点漂移')
            return manager.restore(520,**kwargs)

    def check(flags,tasks,agent,processor,pinned,save_checkpoint,log_dir,start_step):
        require(flags.libero_eval_only and flags.resume and not flags.decision_enabled
                and not flags.hindsight_enabled and not flags.overwrite,'只读配置错误')
        require((len(tasks),flags.seed,flags.replan_steps,agent.N)==(1,42,5,8),'布局错误')
        require(start_step==int(agent.actor_train_state.step)==520,'恢复步数错误')
        require(all(int(x.step)==0 for x in (agent.critic,agent.filter_critic,agent.edit_actor,agent.temp)),
                '有额外 RL 更新')
        cfg=flags.config
        ids={'演员参数':fingerprint(agent.actor_train_state.params),
             '归一化':sha(Path(cfg.pi05_assets_dir)/cfg.pi05_asset_id/'norm_stats.json'),
             '元数据':sha(meta),'初态':IDS,'旧评估':sha(OLD/'评估-520.json')}
        save(out/'fingerprints.json',ids)
        runs=[]
        for i in range(2 if repeat else 1):
            begin=time.monotonic()
            runs.append(evaluate(agent,tasks[0]))
            save(out/f'pass{i+1}.json',{'秒':time.monotonic()-begin,'逐局':runs[-1]})
            print(arg.mode,i+1,'完成，成功数',sum(r['整任务成功'] for r in runs[-1]),flush=True)
        match=repeat or ids==ref['指纹']
        diff=compare(runs[0] if repeat else ref['首轮'],runs[-1])
        result={'passed':match and diff['一致'],'指纹一致':match,'指纹':ids,'模式':arg.mode,
                '复测':diff,'与旧训练进程对照':compare(old['逐局'][:10],runs[0]),
                '脚本':sha(Path(__file__).resolve()),'首轮':runs[0],'秒':time.monotonic()-start}
        save(out/'result.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='首轮'},ensure_ascii=False),flush=True)

    with ocp.CheckpointManager(str(ckpts),item_handlers=handlers,options=options) as manager:
        require(520 in manager.all_steps(),'原模型不存在')
        entry.initialize_checkpoint_dir=lambda *a,**kw:(Pinned(),True)
        libero_driver.run_training=check
        entry.app.run(entry.main)


if __name__=='__main__':
    main()
