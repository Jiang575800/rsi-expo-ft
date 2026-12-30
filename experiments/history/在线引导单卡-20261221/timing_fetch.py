"""回读时机实验的云端状态、旧现场分层、配对检查及完整批次报告。"""
import base64
import hashlib
import json
from pathlib import Path
import time
import zlib
from deploy_local import root, run


def fetch():
    script = """
from pathlib import Path
from collections import Counter
import base64,hashlib,json,time,subprocess,zlib
import sys
root=Path(ROOT_DIR)
o=root/'timing2'
sys.path.insert(0,str(root/'timingv3'))
import timing_run as tr
def read(f):return json.loads(f.read_bytes())
files={}
for name in ['watch.json','heartbeat.json','旧现场分层复核.json','训练初态分层复核.json','时机实验汇总.json','时机实验汇总.md']:
    f=o/name
    if f.exists():files[name]=f.read_text()
checks={p.parent.name:read(p) for p in o.glob("checks/*/check.json")}
workers={}
for k in ('worker','watch'):
    pid=int((o/(k+'.pid')).read_text())
    workers[k]=[pid,Path('/proc/'+str(pid)+'/cmdline').exists()]
steps={}
for t in (115,130):
    counts=Counter()
    for seed in (142,242):
        for i in range(20,50):
            a=tr.original(seed,i)
            if tr.classify(a)=='slow':
                counts[tr.classify(a,t)+('_成功' if a['success'] else '_失败')]+=1
    steps[t]=counts
items=list(o.glob("batches/*/*/item.json"))
saved=list(o.glob("batches/*/*/*/B*.json"))
verified=Counter()
for p in items:
    v=read(p)
    fields=p.parent/v["session"]
    plan={a['cut'] for a in v['arms'].values() if a['cut'] is not None}
    available={int(path.stem[1:]) for path in fields.glob("B*.json")}
    assert available==plan
    verified['切点']+=len(plan)
    if v['mode']=='fresh':
        verified['新现场']+=1
        for t in (100,115,130):
            if v['arms']['A']['step']<=t:continue
            images=[fields/f'frames/{n}.png' for n in (t-20,t-10,t)]
            if all(f.is_file() and f.stat().st_size>30 for f in images):
                verified[str(t)+'步三帧']+=1
pilot=[]
for batch,init in (("anchor-3200042",32),("anchor-3200142",34),("fresh-2200042",21)):
    p=o/'batches'/batch/str(init)/'item.json'
    if not p.exists():continue
    x=read(p)
    case=p.parent/x['session']
    a=read(case/'A.json')
    tests=[]
    for bfile in sorted(case.glob('B*.json')):
        b=read(bfile)
        result=tr.s.check_pair(a,b)
        assert result['ok'] and result['first_prompt_diff']==b['cut'] and b['control_verified']
        tests.append(dict(t=b['cut'],main_check=True,prefix=True))
    pilot.append(dict(batch=batch,init=init,cuts=tests,frames=len(list(case.glob('frames/*.png')))))
previous=read(next((root/'timing').glob('batches/original-142/32/B085.json')))
actual=tr.original(142,32,'C')
delta=max(abs(x-y) for l,q in zip(previous['rows'][85:90],actual['rows'][85:90]) for x,y in zip(l['action'],q['action']))
gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True)
receipt=dict(时间=time.time(),截止=tr.DEADLINE,进程=workers,卡2=gpu.strip(),历史分支对=len(list(root.glob('robust/*/pairs/*.json'))),
            未计入的跨进程检查=dict(原终局=actual['success'],复演终局=previous['success'],首块最大差=delta),
            原始主令复查=steps,进程内重复=checks,先行配对=pilot,完整现场验收=verified,完整批次=len(list(o.glob('batches/*/result.json'))),
            已完成现场=Counter(p.parent.parent.name.split('-')[0] for p in items),已落盘切点=len(saved),
            代码={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'timingv3').glob('*.py')})
files['时机回执.json']=json.dumps(receipt,ensure_ascii=False,indent=2)
raw=json.dumps(files,ensure_ascii=False).encode()
print("DATA",hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw,9)).decode())
""".replace("ROOT_DIR",repr(root))
    response=run(script)
    _, digest, payload=next(line for line in response.splitlines() if line.startswith("DATA ")).split()
    raw=zlib.decompress(base64.b64decode(payload,validate=True))
    assert hashlib.sha256(raw).hexdigest()==digest
    files=json.loads(raw)
    info=json.loads(files["时机回执.json"])
    for name,h in info["代码"].items():
        assert Path(name).name==name and hashlib.sha256(Path(name).read_bytes()).hexdigest()==h, name
    folder=Path("回执")/time.strftime("%Y%m%d-%H%M%S",time.localtime(info["时间"]))
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,content in files.items():
        assert Path(name).name==name and name.endswith((".md",".json"))
        if name.endswith(".md"):
            name=Path(name).stem+"-"+folder.name+".md"
        (folder/name).write_text(content)
    print(folder,{k:v for k,v in info.items() if k!="代码"},len(info["代码"]))


if __name__=="__main__":
    fetch()
