"""仅回读阶段切换队列，按时间戳保留可核验的实验快照。"""
import base64
import hashlib
import json
from pathlib import Path
import time
import zlib

from deploy_local import root,run

QUERY = """
from pathlib import Path
import base64,hashlib,json,subprocess,time,sys,zlib
from collections import Counter
root=Path(ROOT_PATH)
o=root/'stage'
sys.path.insert(0,str(root/'stagecode'))
import stage_run as g
import stage_model as m
import stage_report as report
def read(p):
    return json.loads(p.read_bytes())
info={}
for n in [5,45,63,2,1]:
    cfg,params,weight=m.settings(n)
    lib=root.parent/'rsi-task2-sol-1209/assets/libero/libero/libero'
    bddl=next(q for q in (lib/'bddl_files/libero_90').glob('*.bddl')
              if hashlib.sha256(q.read_bytes()).hexdigest()==cfg.bddl_sha256)
    init=(lib/'init_files/libero_90')/(bddl.stem+'.pruned_init')
    assert hashlib.sha256(init.read_bytes()).hexdigest()==cfg.init_sha256
    assert all(' '.join(p) in ' '.join(bddl.read_text().lower().split()) for p in g.GOALS[n])
    info[n]=dict(主令=cfg.main_command,子命令=m.NEXT[n],目标=g.GOALS[n],时限=cfg.eval_max_episode_steps,
                 权重=str(params),训练权重摘要=weight,任务文件=m.REC[n][0],任务摘要=m.REC[n][1],
                 初态摘要=cfg.init_sha256,定义摘要=cfg.bddl_sha256)
names=('watch.json','heartbeat.json','主动介入汇总.json','主动介入汇总.md')
files={key:(o/key).read_text() for key in names if (o/key).exists()}
files['阶段清单.json']=json.dumps(info,ensure_ascii=False,indent=2)
progress={}
sample={}
for folder in sorted((o/'batches').glob('t*')):
    batch=folder/'result.json'
    if batch.exists():
        data=read(batch)
        report._check(data)
        progress[folder.name]=dict(完成=30,计入=True)
    else:
        pairs=sorted((folder/'pairs').glob('*.json'))
        progress[folder.name]=dict(完成=2*len(pairs),计入=False)
        if not pairs:continue
        pair=read(pairs[0])
        assert pair[0]['init']==pair[1]['donor'] and pair[1]['init']==pair[0]['donor']
        for row in pair:
            path=folder/row['session']/str(row['init'])
            a=read(path/'A.json')
            assert g.first(a)==row['anchor']
            pool={None:a}
            for key in ('S','M','L'):
                z=row['arms'][key]
                cut=z['cut']
                if (path/(key+'.json')).exists():
                    b=read(path/(key+'.json'))
                    g.assert_pair(a,b,cut)
                    pool[cut]=b
                assert z==g.brief(pool[cut],row['anchor'])
        sample[folder.name]=pair
files['配对抽查.json']=json.dumps(sample,ensure_ascii=False,indent=2)
workers={}
for name in ['watch','worker']:
    pid=int((o/(name+'.pid')).read_text())
    f=Path('/proc')/str(pid)/'cmdline'
    workers[name]=[pid,f.exists() and str(root/f'stagecode/stage_{name}.py').encode() in f.read_bytes().split(b'\\0')]
gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True)
data=dict(时间=time.time(),截止=m.END,先前任务状态=read(root/'timing2/watch.json'),进程=workers,卡2=gpu.strip(),
          批次=progress,同进程验收=[read(q) for q in sorted(o.glob('checks/*/verified.json'))],
          代码={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in (root/'stagecode').glob('*.py')},
          异常轮转=(o/'watch.log').read_text().count("异常批次保留"))
files["主动介入回执.json"]=json.dumps(data,ensure_ascii=False,indent=2)
raw=json.dumps(files,ensure_ascii=False).encode()
print('DATA',hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode())
"""


def fetch():
    response=run(QUERY.replace('ROOT_PATH',repr(root)))
    _,sha,payload=next(l for l in response.splitlines() if l.startswith('DATA ')).split()
    raw=zlib.decompress(base64.b64decode(payload,validate=True))
    assert hashlib.sha256(raw).hexdigest()==sha
    files=json.loads(raw)
    data=json.loads(files['主动介入回执.json'])
    for name,h in data['代码'].items():
        assert Path(name).name==name and hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
    folder=Path('回执')/time.strftime('%Y%m%d-%H%M%S',time.localtime(data['时间']))
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,content in files.items():
        assert Path(name).name==name and name.endswith(('.md','.json'))
        if name.endswith('.md'):
            name=Path(name).stem+'-'+folder.name+'.md'
        (folder/name).write_text(content)
    print(folder,len(data['代码']),data['进程'],data['卡2'],data['异常轮转'],data['批次'])


if __name__=='__main__':
    fetch()
