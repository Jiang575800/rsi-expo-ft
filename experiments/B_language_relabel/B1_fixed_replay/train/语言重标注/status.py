"""从云端取回可复核的进度和成组结果。不下载画面或整份权重，不生成未配对的成功率。"""
from pathlib import Path
from cloud import remote, HERE
import json
import hashlib

CODE = r"""
from pathlib import Path
import time, json, subprocess, fcntl
from datetime import datetime, timezone, timedelta
from pilot import digest
from verify_results import verify_cache,verify_losses,verify_episode,verify_config,verify_lora
from audit import require
root=Path('.').resolve()
ts=datetime.now(timezone(timedelta(hours=8)))
s={'检查时间':ts.isoformat(timespec='seconds'),'目录':str(root.resolve())}
lock=(root.parent/'gpu2.lock').open('rb')
try:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fcntl.flock(lock,fcntl.LOCK_UN)
    busy=False
except BlockingIOError:
    busy=True
pid=int(Path('supervisor.pid').read_text())
s['调度']={'进程':pid,'存活':Path('/proc',str(pid)).exists(),'工作区2号卡锁':busy,
           '待释放标记':Path('RELEASE').exists(),'运行记录':Path('supervisor.log').read_text().splitlines()[-6:],
           '队列':{p.stem:(Path(str(p)+'.exit').read_text() if Path(str(p)+'.exit').exists()
                           else '运行' if Path(str(p)+'.started').exists() else '待执行')
                   for p in sorted(root.glob('run-*.json'))}}
s['设备']=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=index,name,utilization.gpu,memory.used','--format=csv,noheader'],text=True).strip()
s['版本']={p.name:digest(p) for p in root.glob('*.py')}
s['复演摘要']=verify_cache(root)
s['窗口数']=len(json.loads(Path('cache/verified.json').read_bytes())['windows'])
s['显卡可见范围']=json.loads(Path('render.json').read_bytes())['cuda_visible_devices']
s['分组']={}
for f in sorted(root.glob('*/config.json')):
    d=f.parent
    cfg=json.loads(f.read_bytes())
    verify_config(cfg,cfg['arm'],cfg['train_seed'],s['复演摘要'])
    item={'输入':cfg['arm'],'训练种子':cfg['train_seed'],'起点':cfg['checkpoint'],
        '训练配置摘要':digest(f),'有完整终测':(d/'complete.json').exists()}
    if (d/'loss.jsonl').exists():
        item['已更新']=len((d/'loss.jsonl').read_text().splitlines())
        if item['已更新']==65:
            item['训练验收']=verify_losses(d/'loss.jsonl',cfg['weight'])
            if (d/'lora.npz').exists() and time.time()-(d/'lora.npz').stat().st_mtime>3:
                item['LoRA摘要']=verify_lora(d/'lora.npz')
    episodes=[g for g in sorted(d.glob('8*-*.json')) if time.time()-g.stat().st_mtime>1]
    stamps=[g.stat().st_mtime for g in episodes]
    keys=set()
    for g in episodes:
        z,i=map(int,g.stem.split('-'))
        rec=json.loads(g.read_bytes())
        verify_episode(rec,i,z)
        keys.add(tuple(rec['first_keys'][0]))
    require(len(keys)==len(episodes),'重复首个随机键')
    item['已核验主令评测局数']=len(episodes)
    if len(stamps)>1:item['局间平均秒数']=round((max(stamps)-min(stamps))/(len(stamps)-1),2)
    s['分组'][d.name]=item
s['完整结果']={f.stem:json.loads(f.read_bytes()) for f in root.glob('verified-*.json')}
print('RSI_RESULT '+json.dumps(s,ensure_ascii=False,allow_nan=False))
"""

def snapshot():
    stdout=remote(f"""
result=subprocess.run(['/trisol/output/rsi-task2-sol-1209/runtime/env/bin/python','-B','-c',{CODE!r}],
    cwd=work,capture_output=True,text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',
    OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
if result.returncode:raise RuntimeError(result.stderr[-480:])
print(result.stdout)
""")
    info=json.loads(next(v for v in stdout.splitlines() if v.startswith('RSI_RESULT ')).split(' ',1)[1])
    info['本地与云端版本一致']=all(hashlib.sha256((HERE/k).read_bytes()).hexdigest()==v for k,v in info['版本'].items())
    return info


if __name__=='__main__':
    data=snapshot()
    if 'verified-623' in data['完整结果']:
        from conclusion import render
        report=render(data['完整结果']['verified-623'])
        results=HERE/'回执'/'任务1事后重标注撤教师终测.md'
        results.parent.mkdir(exist_ok=True)
        if not results.exists():
            with results.open('x') as f:f.write(report)
        if results.read_text()!=report:raise ValueError('回读发现不同版本的终测结果')
    path=HERE/'回执'/(data['检查时间'][:19].replace('-','').replace(':','').replace('T','-')+'.json')
    path.parent.mkdir(exist_ok=True)
    with path.open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2)
    print(path.name)
    print(json.dumps({k:v for k,v in data.items() if k!='版本'},ensure_ascii=False,indent=2))
