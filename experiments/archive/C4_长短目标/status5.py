"""只读状态。只查询本次队列和自己的训练进程，不回显环境变量或其他作业。"""
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import subprocess as sp
import sys
from queue5 import R,TRAIN,EXTRA,out,read,complete

def proc(pid):
    base=Path('/proc')/str(pid)
    try:
        v=(base/'stat').read_text().split(') ',1)[1].split()
        return dict(pid=pid,state=v[0],parent=int(v[1]),session=int(v[3]),tty=int(v[4]))
    except OSError:return dict(pid=pid,state='进程已退出')

def summary():
    now=dt.datetime.now(dt.timezone.utc)
    status=read(R/'queue-status.json')
    heartbeat=int((now-dt.datetime.fromisoformat(status['utc'])).total_seconds())
    queue=proc(status['pid'])
    info={'核对时间':now.isoformat(timespec='seconds'),'状态':status,'心跳距今秒数':heartbeat,'队列':queue}
    if 'child' in status:
        child=status['child']
        info['当前进程']=proc(child)
        devices=sp.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory',
                                 '--format=csv,noheader,nounits'],text=True)
        info['本进程显存MiB']={s[1]:s[2] for row in devices.splitlines() if (s:=row.split(', '))[0]==str(child)}
    log=(R/'sft.log').read_text(errors='replace')
    progress=re.findall(r'Step (\d+): grad_norm=([^,]+), loss=([^,]+), param_norm=([0-9.]+)',log)
    if progress:info['共享微调最近记录']=dict(zip(('step','grad_norm','loss','param_norm'),progress[-1]))
    info['共享微调已提交']=(R/'sft/complete.json').exists()
    stages={}
    for g,a in TRAIN+EXTRA:
        job=out(g,a)
        name=g+'-'+a
        if complete(g,a):
            stages[name]='已完成'
        elif '-' not in a and (job/'episodes.jsonl').exists():
            lines=(job/'episodes.jsonl').read_text().splitlines()
            if lines:
                try: row=json.loads(lines[-1])
                except ValueError: row=json.loads(lines[-2]) if len(lines)>1 else {}
                stages[name]={k:row[k] for k in ('step','updates','completed_episodes','eligible_steps') if k in row}
            else:stages[name]='正在初始化'
        elif status.get('name')==name:
            stages[name]=status['phase']
        elif (R/'logs'/(name+'.log')).is_file():stages[name]='尚无完成凭据，查分支日志'
        else:stages[name]='等待前置任务'
    info['各阶段']=stages
    if '--proof' in sys.argv:
        info['示范']=read(R/'data/receipt.json')
        info['判分实测']=read(R/'smoke.json')
        info['微调清单']=read(R/'sft/manifest.json')
        info['入口核验']=[l for l in (R/'entry-check.log').read_text().splitlines() if ' 通过 ' in l]
        paths=[*R.glob('*.py'),R/'env.sh',R/'code/train_pi_robo.py',
               *[R/'code/expo_ft'/p for p in ('libero_driver.py','env/libero_pro_adapter.py',
                   'agents/alg/expo_ft.py','data/replay_buffer.py','data/batch_processor.py')]]
        info['程序摘要']={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
        if info['共享微调已提交']:info['微调终点']=read(R/'sft/complete.json')
    return info

if __name__=='__main__':
    print(json.dumps(summary(),ensure_ascii=False,indent=2))
