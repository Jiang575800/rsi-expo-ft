"""只读监测已有三卡 EXPO 作业，远端按 5 秒采样，本地持久记录。"""
from pathlib import Path
import sys,json,time,subprocess as sp,os,fcntl
os.umask(0o077)
here=Path(__file__).resolve().parent
script="""
import time, json, subprocess as sp
from pathlib import Path
r=Path('/trisol/output/rsi-task5-libero3-1229')
run=r/'runs/C'
def ep():
    p=run/'episodes.jsonl'
    if not p.exists():return {}
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-196608))
        for row in reversed(f.read().splitlines()):
            try:return json.loads(row)
            except ValueError:pass
    return {}
for _ in range(30):
    q=json.loads((r/'queue-status.json').read_bytes())
    g=sp.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True)
    d=[list(map(float,l.split(','))) for l in g.splitlines()]
    assert [x[0] for x in d]==[0,1,2]
    a=ep()
    f=r/'C.log'
    with f.open('rb') as fh:
        fh.seek(max(0,f.stat().st_size-1024))
        lines=fh.read().decode(errors='replace').splitlines()
    tail=(lines or [''])[-1][:145]
    t=time.time()
    print('RSISEQ',json.dumps(dict(t=t,g=d,phase=q['phase'],eval=sorted(p.parent.name for p in run.glob('eval-*/complete.json')),e=a.get('completed_episodes',0),u=a.get('updates',0),s=a.get('step',0),w=a.get('online_successes',0),sec=a.get('performance',{}).get('outer_update_seconds',0),log_mtime=f.stat().st_mtime,tail=tail),ensure_ascii=False),flush=True)
    if q['phase']!='训练与评估' or t>1798588800:break
    time.sleep(5)
"""
cmd=['/opt/homebrew/bin/bohr','trisol','train','exec','__RSI_JOB_PRIMARY__','--team','__RSI_TEAM_PRIMARY__','--','python3','-B','-u','-c',script]
def go():
    with (here/'w1.lock').open('a') as lock,(here/'w1.jsonl').open('a') as file:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.time()<1798588800:
            done=False
            p=sp.Popen(cmd,stdout=sp.PIPE,stderr=sp.DEVNULL,text=True)
            for line in p.stdout:
                if line.startswith('RSISEQ '):
                    obj=json.loads(line[7:])
                    print(line[7:].strip(),file=file,flush=True)
                    done=obj['phase']!='训练与评估'
            p.wait()
            if done:return
            time.sleep(4 if p.returncode==0 else 18)
def summary():
    src=here/'w1.jsonl'
    if not src.exists() or not src.stat().st_size:return print('尚未取得样本')
    rows=[json.loads(x) for x in src.read_text().splitlines() if x.endswith('}')]
    r=rows[-1]
    print('W1 快照秒',round(time.time()-r['t']),r['phase'],r['eval'],'E/U/步/成功',r['e'],r['u'],r['s'],r['w'],'更新秒',round(r['sec'],1),'日志秒',round(time.time()-r['log_mtime']),r['tail'][:105])
    for sec in [180,900]:
        a=[x for x in rows if x['t']>=r['t']-sec]
        print('近',sec,'秒',len(a),'点，三卡均值、同采样点下三卡最低利用率的峰值',*[round(sum(x['g'][i][2] for x in a)/len(a),1) for i in range(3)],max(min(g[2] for g in x['g']) for x in a))
if __name__=='__main__':
    if sys.argv[1:]==['go']:go()
    else:summary()
