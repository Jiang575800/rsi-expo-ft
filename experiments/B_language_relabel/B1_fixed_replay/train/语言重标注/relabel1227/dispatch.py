"""单卡串行调度。每次尝试用新目录，通过验收才发布，复用已完成结果。"""
from protocol import *
import subprocess, traceback, shutil
from datetime import datetime, timezone, timedelta

def log(event,**kw):
    stamp=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    line=json.dumps(dict(time=stamp,event=event,**kw),ensure_ascii=False)
    print(line,flush=True)
    with (HOME/'events.jsonl').open('a') as f:print(line,file=f)

def unit(name,cmd,validate,timeout=7200,attempts=2):
    target=HOME/name
    if target.exists():
        validate(target)
        log('复用已验收结果',name=name)
        return target
    for attempt in range(attempts):
        out=HOME/f'tmp-{name}-{time.time_ns()}'
        env=dict(os.environ,RSI_RENDER_REPORT=str(out.with_suffix('.render.json')))
        log('启动',name=name,work=out.name,attempt=attempt+1)
        try:
            require(shutil.disk_usage(HOME).free>5*2**30,'磁盘空间不足')
            with out.with_suffix('.log').open('xb') as f:
                subprocess.run([sys.executable,'-B','-u',*map(str,cmd),str(out)],cwd=HOME,env=env,
                    stdout=f,stderr=subprocess.STDOUT,check=True,timeout=timeout)
            validate(out)
            require(not target.exists(),'不得覆盖已发布结果')
            out.rename(target)
            log('验收通过',name=name,work=out.name)
            return target
        except Exception as e:
            log('尝试失败',name=name,work=out.name,error=str(e)[-550:])
            traceback.print_exc()
            if attempt+1>=attempts:raise
            time.sleep(10)

def validate_group(folder,kind,arm,seed,src):
    scale=kind=='scale'
    # 调整验收器的实验常量，退出时恢复，防止轮次之间串用。
    previous=(pilot.EVAL,pilot.STEPS,compare.EVAL,compare.STEPS,pilot.schedule)
    try:
        cache_id=None
        if arm!='base':
            meta=read(src/'verified.json')
            cache_id=meta['sha256']
            require(digest(src/'data.npz')==cache_id,'缓存变更')
        if scale:
            pilot.EVAL=compare.EVAL=EVAL
            pilot.STEPS=compare.STEPS=130
            if arm!='base':pilot.schedule=lambda s:schedule(s,5*len(meta['records']))
        cfg,data,receipt=vr.verified_arm(folder,arm,None if arm=='base' else seed,cache_id)
        if kind in ('coverage','repeat'):
            old=read(OLD/f'{arm}-{seed}'/'config.json')
            require(all(cfg[k]==old[k] for k in old if k!='cache'),'复现实验配置发生变化')
        summary=dict(验证=receipt,指标=vr.summarize(data),配置摘要=digest(folder/'config.json'))
        proof=folder/'checked.json'
        if proof.exists():require(read(proof)==summary,'已发布的结果有变化')
        else:atomic(proof,summary)
    finally:
        pilot.EVAL,pilot.STEPS,compare.EVAL,compare.STEPS,pilot.schedule=previous

def group(name,kind,arm,seed,src):
    return unit(name,['worker.py',kind,arm,seed,src],lambda p:validate_group(p,kind,arm,seed,src))

def build():
    def verify(p):
        require(read(p/'verified.json')['records']==initial(),'清单变化')
        cache(p)
    return unit('staged',['worker.py','build','na',0,'.'],verify,timeout=1800)
