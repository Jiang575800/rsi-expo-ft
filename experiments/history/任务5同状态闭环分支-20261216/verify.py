"""独立复核冻结权重和三张推理卡上相同输入的数值差异。"""
from pathlib import Path
from multiprocessing.connection import Client
import json, struct, hashlib
root=Path.cwd()
params=root/'mixed-sft/checkpoints/pi05_libero/task5-mixed/999/params'
def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()
files=sorted(p for p in params.rglob('*') if p.is_file())
entries=[(p.relative_to(params).as_posix(),sha256(p)) for p in files]
sha=hashlib.sha256(json.dumps(entries,separators=(',',':')).encode()).hexdigest()
refs=[json.loads((root/f).read_text())['SFT权重摘要'] for f in ['baseline-180/启动配置.json','mixed-sft-holdout-30/评估配置.json']]
assert refs==[sha,sha]
r=[]
for gpu in range(3):
    with Client(f'/tmp/rsi-branches-1216/{gpu}.sock',family='AF_UNIX') as c:
        c.send_bytes(struct.pack('<III',42,0,0)+bytes(32)+bytes([120])*(256*256*6))
        res=c.recv_bytes()
    r.append(dict(gpu=gpu,key=res[:8].hex(),digest=hashlib.sha256(res).hexdigest(),actions=struct.unpack('<35f',res[8:])))
assert len(set(x['key'] for x in r))==1
delta=max(abs(a-b) for x in r for y in r for a,b in zip(x['actions'],y['actions']))
print(json.dumps(dict(weight_sha=sha,refs=refs,files=len(entries),synthetic=r,max_abs=delta,baseline_task=sha256(root/'baseline-180/task.json')),ensure_ascii=False))
