"""只读从指定训练作业取回摘要。用时间戳目录保留每份回执。"""
import os,time,hashlib,base64,json,zlib
from pathlib import Path
from deploy_local import run,root
REPORTS=['watch.json','heartbeat.json','smoke1/单卡验收.json','trials/pilot-42/summary.json',
         'trials/稀疏实验报告.md','trials/稀疏实验报告.json','运行汇总.md','运行汇总.json','分支汇总.md','分支汇总.json']
def fetch():
    code=f"""from pathlib import Path
from collections import Counter
import json,time,zlib,hashlib,base64,os,subprocess
r=Path({root!r})
out={{}}
for p in {REPORTS!r}:
 f=r/p
 if f.is_file():out[p]=f.read_text()
db={{}}
for directory in ('decisions','pending'):
 for p in (r/directory).glob('pack*.json'):
  d=json.loads(p.read_bytes())
  assert p.stem=='pack'+hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:14]
  for k,v in d.items():assert db.setdefault(k,v)==v
procs={{}}
for name in ('acquire','watch','release','status'):
 f=r/(name+'.pid')
 if f.exists():
  pid=int(f.read_text());procs[name]=[pid,Path(f'/proc/{{pid}}').exists()]
info=dict(时间=time.time(),进程=procs,已采集场景=len(list(r.glob('obs/*/complete.json'))),接收场景=len(db),按种子场景数=Counter(k.split('-')[1] for k in db),预采有效决策=sum(map(len,db.values())),首个PUT数=sum(any(x['choice']=='PUT' for x in v) for v in db.values()),决策摘要=hashlib.sha256(json.dumps(db,sort_keys=True).encode()).hexdigest(),已保存局数=len(list(r.glob('trials/*/episodes/*.json'))),已保存分支对数=len(list(r.glob('robust/*/pairs/*.json'))),部署代码={{str(f.relative_to(r)):hashlib.sha256(f.read_bytes()).hexdigest() for folder in ('v1','control') for f in (r/folder).iterdir() if f.suffix in ('.sh','.py')}})
out['云端回执.json']=json.dumps(info,ensure_ascii=False,indent=2)
raw=json.dumps(out,ensure_ascii=False).encode()
print('RSI '+hashlib.sha256(raw).hexdigest()+' '+base64.b64encode(zlib.compress(raw,9)).decode())"""
    stdout=run(code)
    _,digest,txt=next(l for l in stdout.splitlines() if l.startswith('RSI ')).split(' ')
    raw=zlib.decompress(base64.b64decode(txt,validate=True))
    assert hashlib.sha256(raw).hexdigest()==digest
    output=json.loads(raw)
    assert set(output)<=set(REPORTS+['云端回执.json'])
    info=json.loads(output['云端回执.json'])
    folder=Path('回执')/time.strftime('%Y%m%d-%H%M%S',time.localtime(info['时间']))
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,content in output.items():
        file=Path(name)
        local=file.stem+'-'+folder.name+'.md' if file.suffix=='.md' else file.name
        (folder/local).write_text(content)
    print(folder,{k:v for k,v in info.items() if k!='部署代码'})
if __name__=='__main__':fetch()
