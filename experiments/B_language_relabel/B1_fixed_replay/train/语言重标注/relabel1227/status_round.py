"""只读回查第二轮调度、计算进程、采集和验收。快照只在本地创建。"""
import sys,json,hashlib,base64,zlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from cloud import remote
from deploy import payload,target,sha

QUERY=r"""
from datetime import datetime,timedelta,timezone
import shutil
f=work/'relabel1227'
def read(p):
    return json.loads(p.read_bytes())
def gpu(scope,fields):
    return subprocess.check_output(['nvidia-smi','--id=2',f'--query-{scope}={fields}','--format=csv,noheader'],text=True).strip()
def children(pid):
    q=Path(f'/proc/{pid}/task/{pid}/children')
    return [int(x) for x in q.read_text().split()] if q.exists() else []
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
now=datetime.now(timezone(timedelta(hours=8)))
orig_pid=int((work/'supervisor.pid').read_text())
recovery=f/'recovery'
resumed=(recovery/'supervisor.pid').exists()
pid=read(recovery/'supervisor.pid') if resumed else orig_pid
files=Path(f'/proc/{pid}/fd')
jobs={}
active=children(pid)
workers=[p for x in active for p in children(x)]
for q in sorted(work.glob('run-*.json')):
    if int(q.stem.split('-')[1])<5:continue
    result=Path(str(q)+'.exit')
    child=Path(str(q)+'.pid')
    stage='运行中' if Path(str(q)+'.started').exists() else '待执行'
    if result.exists():stage='已退出 '+result.read_text().strip()
    jobpid=int(child.read_text()) if child.exists() else None
    if stage=='运行中' and jobpid not in active:stage='原进程已中断'
    if resumed and (recovery/(q.stem+'.started')).exists():
        jobpid=active[0] if active else None
        stage='续接中' if active else '等待接续'
        if (recovery/(q.stem+'.done')).exists():
            stage='接续完成'
            jobpid=read(recovery/(q.stem+'.done'))['pid']
    jobs[q.stem]=dict(状态=stage,参数=read(q),进程=jobpid)
lines=(f/'events.jsonl').read_text().splitlines()
events=[json.loads(l) for l in lines if l.endswith('}')]
activity={}
for ev in reversed(events):
    if ev['event']!='启动':continue
    p=f/ev['work']
    activity=dict(组=ev['name'],启动时间=ev['time'],尝试=ev['attempt'],工作目录=ev['work'])
    if (p/'restored.json').exists():activity['断点核验']=read(p/'restored.json')
    if (p/'config.json').exists():
        cfg=read(p/'config.json')
        activity.update(训练种子=cfg['train_seed'],评测种子=cfg['eval_seeds'],起点=cfg['checkpoint'],
            计划更新=cfg.get('steps',0),已写评测=sum(x.stat().st_size>0 for x in p.glob('[0-9]*-*.json')))
        if ev['name'].startswith('coverage-'):
            orig=read(work/(cfg['arm']+'-'+str(cfg['train_seed']))/'config.json')
            activity['首轮除缓存外配置相同']=all(cfg[k]==orig[k] for k in orig if k!='cache')
    if (p/'loss.jsonl').exists():
        losses=[json.loads(x) for x in (p/'loss.jsonl').read_text().splitlines() if x.endswith('}')]
        activity['已写更新']=len(losses)
        if losses:
            import math
            activity.update(损失可加且有限=all(all(math.isfinite(v) for v in row.values()) and
                math.isclose(row['actor_loss'],row['actor_main_loss']+cfg['weight']*row['actor_sub_loss'],rel_tol=1e-4,abs_tol=1e-6)
                for row in losses),末次损失=losses[-1]['actor_loss'])
    render=p.with_suffix('.render.json')
    if render.exists():
        d=read(render)
        activity['渲染']={k:d[k] for k in ('egl_device_id','cuda_visible_devices','renderer','physics')}
    break
staged=read(f/'staged/verified.json')
rows=staged['records']
plan=read(f/'plan.json')
groups={q.parent.name:read(q)['指标'] for q in sorted(f.glob('*/checked.json')) if not q.parent.name.startswith('tmp-')}
collected={}
for i in [1,2,3]:
    p=f/f'pool-{i}'/'collection.json'
    collected[str(i)]={k:v for k,v in read(p).items() if k!='清单'} if p.exists() else dict(已采集=len(list((f/f'attempts-{i}').glob('*.json'))))
snap=dict(北京时间=now.isoformat(timespec='seconds'),云端=str(f),作业='__RSI_JOB_PRIMARY__',
    调度器=pid,进程存活=files.exists(),保留物理2号卡锁=files.exists() and any(x.resolve()==root/'gpu2.lock' for x in files.iterdir()),
    存在释放标记=(work/'RELEASE').exists(),队列=jobs,当前调度子进程=active,当前工作进程=workers,
    卡=gpu('gpu','index,name,uuid,utilization.gpu,memory.used,memory.total'),计算进程=gpu('compute-apps','pid,used_memory'),
    存储可用GiB=round(shutil.disk_usage(f).free/2**30,1),代码及计划={x:digest(work/x) for x in versions},
    一致=all(digest(work/x)==h for x,h in versions.items()),复演=dict(摘要=staged['sha256'],局数=len(rows),窗口数=sum(len(r['starts']) for r in rows),
    控制步={k:sum(r['counts'][k] for r in rows) for k in rows[0]['counts']}),
    预定组数=[len(plan[x]) for x in ('监督覆盖组','扩样组')],已验收局数=sum(x['总数'] for x in groups.values()),
    已验收组=groups,最近启动=activity,采集=collected,最近事件=events[-8:],累计失败尝试=sum(e['event']=='尝试失败' for e in events),
    完整报告={p.name:digest(p) for p in (f/'verified-coverage.json',f/'verified-scale.json',f/'complete.json') if p.exists()})
if resumed:
    v=read(recovery/'resume.json')
    snap['接续记录']=dict(原进程=orig_pid,原调度尾部=(work/'supervisor.log').read_text().splitlines()[-3:],
        接续程序=v,摘要一致=all(digest(f/n)==h for n,h in v.items()),接续尝试=len(list(recovery.glob('attempt-*.pid'))),
        接续后失败次数=sum(e['event']=='尝试失败' and e['time']>='2026-12-27T18:49:16+08:00' for e in events))
print('RSI_SNAPSHOT_'+base64.b64encode(zlib.compress(json.dumps(snap,ensure_ascii=False).encode())).decode())
"""

def main():
    names=list(json.loads((HERE/'versions.json').read_text()))+['windows.csv','queue_entry.py','versions.json']
    version={target(n):sha(payload(n)) for n in names}
    value=remote('versions='+repr(version)+'\n'+QUERY).split('RSI_SNAPSHOT_')[1].splitlines()[0]
    snap=json.loads(zlib.decompress(base64.b64decode(value)))
    ts=snap['北京时间'][:19].replace('-','').replace(':','').replace('T','-')
    path=HERE.parent/'回执'/f'第二轮-{ts}.json'
    with path.open('x') as f:json.dump(snap,f,ensure_ascii=False,indent=2)
    print(path.name)
    print(json.dumps({k:v for k,v in snap.items() if k not in ('最近事件','代码及计划','已验收组')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
