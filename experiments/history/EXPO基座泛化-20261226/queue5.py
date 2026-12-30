"""Trisol 上持续运行的两卡串行先导队列。未启动的阶段在 PAUSE 存在时等待。"""
from pathlib import Path
import datetime as dt
import os, fcntl, sys, time, json, subprocess as sp, traceback

R=Path('/trisol/output/rsi-expo5-1226')
GOALS=('5S','5L')
TRAIN=[(g,a) for g in GOALS for a in ('W','F','E','M')]
EXTRA=[(g,a) for g in GOALS for a in ('swap-M','cross-E','cross-M')]
PIPE=TRAIN+EXTRA
GPU_IDS=['__RSI_GPU_0__','__RSI_GPU_1__']

def out(goal,arm):
    return R/'run'/goal/arm[-1]/'baseline'

def read(path):
    return json.loads(path.read_text())

def atomic(path,data):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    t.replace(path)

def train_args(goal,arm,params=None):
    assert goal in GOALS and arm in ('W','F','E','M')
    if params is None:
        params=read(R/'sft/complete.json')['params']
    return [
        '--config_task=configs/task/libero_pro.py','--config=configs/model/expo_ft_libero_v4_config.py',
        '--libero_experiment_v4','--seed=101','--fsdp_devices=2','--num_data=30',
        f'--libero_manifest={R}/data/{goal}.json',f'--output_dir={out(goal,arm).parent}',
        '--num_updates=0','--libero_update_budget=0','--num_batch=1','--replan_steps=5',
        '--max_steps=13000','--update_type=episode','--step_interval=40','--warmup_complete_episodes=10',
        '--timeout_target=terminal_zero','--batch_size=65','--utd_ratio=20','--sub_batch_size=15',
        '--lambda_sub=0.0','--checkpoint_interval=2600','--config.td_candidate_mode=filtered_seed',
        '--config.filter_N=8','--config.filter_num_qs=2','--config.filter_temperature=0.0',
        '--config.filter_n_edit=8','--config.filter_add_delayed_obs=False',
        f'--config.pi05_weight_loader_path={params}',
        '--config.pi05_assets_dir=/trisol/output/rsi-task2-sol-1209/assets/official/assets',
        '--config.pi05_asset_id=physical-intelligence/libero','--config.pi05_actor_warmup_steps=0',
        '--checkpoint_buffer','--checkpoint_model','--libero_eval_episodes=30',
        '--run_name=baseline','--libero_episode_budget=0',
    ]+(['--libero_freeze_vla'] if arm=='F' else [])

def launch_spec(goal,arm):
    env={'RSI_GOAL':goal,'RSI_ARM':arm[-1],'RSI_TARGET_UPDATES':'260',
         'RSI_WARMUP_DIR':str(out(goal,'W'))}
    cmd=['bash',str(R/'env.sh')]
    if '-' in arm:
        cmd.extend([str(R/'swap5.py'),'--goal',goal])
        if arm.startswith('cross'): cmd.extend(['--cross-arm',arm[-1]])
    else:
        cmd.extend(['train_pi_robo.py',*train_args(goal,arm)])
    return env,cmd

def complete(goal,arm):
    path=out(goal,arm)
    if '-' in arm:
        f=path/(arm.split('-')[0]+'-evaluation.json')
        return f.is_file() and bool(read(f))
    warm=arm=='W'
    f=path/('warmup.complete.json' if warm else 'u260.complete.json')
    if not f.is_file():return False
    stamp=read(f)
    if (stamp['identity']['arm']!=arm or stamp['identity']['goal']!=goal or
            stamp['identity']['seed']!=101 or stamp['updates']!=(0 if warm else 260)):
        raise ValueError(f'完成凭据错误 {f}')
    names=['evaluation','training-summary']+(['sft-evaluation','p-repeat-check'] if warm else
        ['vla-evaluation','equal-budget','dev-65','dev-130'])
    for key in names:
        if not read(path/(key+'.json')):raise ValueError(f'评估缺失 {path}/{key}')
    return True

def stamp(phase,event=True,**kwargs):
    record=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),pid=os.getpid(),
                phase=phase,gpus=[0,1],**kwargs)
    atomic(R/'queue-status.json',record)
    if event:
        line=json.dumps(record,ensure_ascii=False)
        print(line,flush=True)
        with (R/'history.jsonl').open('a') as f:f.write(line+'\n')

def wait_available(name):
    for i in range(720):
        inventory=sp.check_output(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True)
        rows=[s.split(', ') for s in inventory.strip().splitlines()][:2]
        if [r[0] for r in rows]!=GPU_IDS:
            raise RuntimeError('两张 GPU 的物理映射发生变化，拒绝误用其他卡')
        if (R/'PAUSE').exists():
            reason='手动暂停'
        elif any(int(r[1])>=512 for r in rows):
            reason='等待本组两卡释放'
        elif os.statvfs(R).f_bavail*os.statvfs(R).f_frsize < (110<<30):
            raise RuntimeError('可用空间不足 110 GiB')
        else:
            return
        stamp(reason,i%20==0,name=name)
        time.sleep(30)
    raise TimeoutError('等待超时')

def await_sft():
    pid=int((R/'sft.pid').read_text())
    for i in range(720):
        if (R/'sft/complete.json').is_file():
            x=read(R/'sft/complete.json')
            path=Path(x['params'])
            assert x['steps']==1000 and len(x['sha256'])==64
            assert (R/'sft').resolve() in path.resolve().parents and (path/'_METADATA').is_file()
            stamp('共享微调完成',sha256=x['sha256'])
            return
        try:
            running=b'sft5.py' in Path('/proc/%d/cmdline'%pid).read_bytes()
        except OSError:
            running=False
        if not running and not (R/'sft/complete.json').exists():
            raise RuntimeError('共享微调中止，请核查 sft.log')
        stamp('共享微调',i==0,child=pid,log='sft.log',queued=[g+'-'+a for g,a in TRAIN if a!='W'])
        time.sleep(20)
    raise TimeoutError('未收到共享权重完成凭据')

def run_job(goal,arm,lock):
    name=goal+'-'+arm
    log=R/'logs'/(name+'.log')
    if complete(goal,arm):
        stamp('已有完成记录',name=name)
        return True
    dependency=arm[-1] if '-' in arm else 'W'
    if arm!='W' and not complete(goal,dependency):
        stamp('缺少前置结果',name=name)
        return False
    env,cmd=launch_spec(goal,arm)
    atomic(R/'logs'/(name+'.json'),dict(env=env,argv=cmd,cwd=str(R/'code')))
    for attempt in (1,2):
        wait_available(name)
        with log.open('ab',buffering=0) as logf:
            proc=sp.Popen(cmd,env={**os.environ,**env},cwd=R/'code',stdin=sp.DEVNULL,
                          stdout=logf,stderr=sp.STDOUT,pass_fds=(lock.fileno(),))
            info=dict(name=name,attempt=attempt,child=proc.pid,log=str(log.relative_to(R)))
            stamp('进行中',**info)
            while proc.poll() is None:
                try:proc.wait(timeout=30)
                except sp.TimeoutExpired:stamp('进行中',False,**info)
        if complete(goal,arm):
            stamp('已完成',rc=proc.returncode,**info)
            return True
        stamp('缺少完成凭据',rc=proc.returncode,**info)
        if attempt==1:time.sleep(60)
    return False

def main():
    assert Path(__file__).resolve()==R/'queue5.py'
    os.umask(0o077)
    with (R/'queue.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (R/'queue.pid').write_text(str(os.getpid()))
        try:
            (R/'logs').mkdir(exist_ok=True)
            atomic(R/'pipeline.json',dict(seed=101,eval_seed=7042,gpus=[0,1],jobs=[g+'-'+a for g,a in PIPE]))
            smoke=read(R/'smoke.json')
            assert smoke['5S']['init']==smoke['5L']['init']
            assert (smoke['5S']['hits'],smoke['5L']['hits'])==(60,30)
            await_sft()
            failures=[]
            for g,a in PIPE:
                if not run_job(g,a,lock):
                    failures.append(g+'-'+a)
            stamp('存在技术缺测' if failures else '先导已完成',failures=failures)
            return int(bool(failures))
        except BaseException as exc:
            stamp('异常中止',reason=str(exc)[:500])
            raise

if __name__=='__main__':
    sys.exit(main())
