"""沿用 005、006、007 的任务清单与验收函数，故障和续接记录分开保留。"""
import sys,os,time,runpy,shutil,json
from pathlib import Path
import dispatch,scale,coverage
from protocol import *
from safe_job import INTERRUPTED
HERE=HOME/'recovery'
normal_unit=dispatch.unit

def protected(name,cmd,validate,timeout=7200,attempts=2):
    while shutil.disk_usage(HOME).free < 6*2**30:
        print('空间不足，暂缓新组',name,flush=True)
        time.sleep(60)
    job=[name] if name in INTERRUPTED else cmd
    return normal_unit(name,['safe_job.py',*job],validate,timeout=max(timeout,6*3600),attempts=attempts)

def proceed(number,stage,func):
    queue=OLD/f'run-{number}.json'
    require(read(queue)==['queue.py',stage,digest(HOME/(stage+'.py'))],'原排程不符')
    tag=HERE/f'run-{number}'
    if tag.with_suffix('.done').exists():return
    if not tag.with_suffix('.started').exists():
        atomic(tag.with_suffix('.started'),dict(pid=os.getpid(),started=time.time()))
    print('开始接续',number,stage,flush=True)
    func()
    atomic(tag.with_suffix('.done'),dict(pid=os.getpid(),finished=time.time()))

def coverage_rest():
    dispatch.build()
    for spec in coverage.plan():
        if not scale.ready(spec[0]):dispatch.group(*spec)
        else:dispatch.validate_group(HOME/spec[0],*spec[1:])

if __name__=='__main__':
    pid=read(HERE/'supervisor.pid')
    require(os.getppid()==pid and not (OLD/'RELEASE').exists(),'续接调度器不符')
    require(any(x.resolve()==OLD.parent/'gpu2.lock' for x in Path(f'/proc/{pid}/fd').iterdir()),'卡锁丢失')
    require(os.environ['CUDA_VISIBLE_DEVICES']==os.environ['MUJOCO_EGL_DEVICE_ID']=='2','设备变化')
    scale.plan_check()
    dispatch.unit=scale.unit=protected
    proceed('005','coverage',coverage_rest)
    proceed('006','scale',scale.main)
    proceed('007','finish',lambda:runpy.run_path(str(HOME/'finish.py'),run_name='__main__'))
