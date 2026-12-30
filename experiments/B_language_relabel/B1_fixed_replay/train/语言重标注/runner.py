"""单张已获准的 A100 上按序完成预设实验。原始失败目录保留，任务完成后由上级持有工作区锁。"""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import sys
import time
from audit import require
from pilot import TRAIN, STEPS, EVAL, digest, read_cache
from compare import compare, collect

def log(event, **info):
    record = dict(time=datetime.now(timezone.utc).isoformat(), event=event, **info)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    with Path('events.jsonl').open('a') as f:
        print(json.dumps(record, ensure_ascii=False), file=f)

def once(arm, seed):
    final = Path('base' if arm == 'base' else f'{arm}-{seed}')
    if final.exists():
        cfg, _ = collect(final, arm, seed)
        require(cfg['pilot']==digest(Path('pilot.py')), '禁止混用异版训练')
        log('跳过已完整的组', arm=str(final))
        return
    for attempt in range(2):
        work = Path(f'pending-{final}-{time.time_ns()}')
        args = [sys.executable,'-B','-u','pilot.py',arm,'--cache','cache','--out',str(work)]
        if arm != 'base':
            args.extend(['--seed',str(seed)])
        log('启动',arm=str(final),work=str(work),attempt=attempt+1)
        env=dict(os.environ,RSI_RENDER_REPORT=str(work)+'.renderer.json')
        with Path(str(work)+'.log').open('xb') as f:
            child=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,env=env)
            log('子进程',arm=str(final),pid=child.pid)
            ret=child.wait()
        if ret:
            log('异常',arm=str(final),code=ret,work=str(work))
            if attempt or not (work/'loss.jsonl').is_file():
                raise RuntimeError(f'{work} 运行中断')
            time.sleep(10)
            continue
        cfg,trials=collect(work,arm,seed)
        if arm!='base':
            require(len((work/'loss.jsonl').read_text().splitlines())==STEPS and (work/'lora.npz').is_file(),'训练回执不完整')
        require(len(trials)==30*len(EVAL),'评测数量不满')
        work.rename(final)
        log('完成',arm=str(final),success=sum(int(v['success']) for v in trials.values()),episodes=len(trials))
        return

def main():
    require(os.environ['CUDA_VISIBLE_DEVICES']=='2' and os.environ['MUJOCO_EGL_DEVICE_ID']=='2','物理卡不符')
    _,h=read_cache(Path('cache'))
    log('观测缓存核验完成',sha=h)
    for i, seed in enumerate(TRAIN):
        for arm in ('relabel','replay','main'):
            once(arm,seed)
        if not i:
            once('base',None)
        results=compare(Path('.'),TRAIN[:i+1])
        out=Path(f'paired-{seed}.json')
        if not out.exists():
            out.write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False))
        require(json.loads(out.read_bytes())==json.loads(json.dumps(results,allow_nan=False)),'已有不同结果')
        log('成对比较完成',seeds=TRAIN[:i+1],result=results['逐对比']['relabel - replay'])
        if Path('verify_results.py').exists() and i in (0,2):
            checked=subprocess.check_output([sys.executable,'-B','verify_results.py','.']+(['--pilot'] if i==0 else []))
            json.loads(checked)
            Path(f'verified-{seed}.json').write_bytes(checked)
    log('预设试验完成，保留项目锁')

if __name__=='__main__':
    main()
