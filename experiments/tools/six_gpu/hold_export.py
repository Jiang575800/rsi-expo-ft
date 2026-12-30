"""只读收集三卡主试验验收后的额外动作种子复测。"""
from setup import *
raw=retry(lambda:download("""
import json
p=Path('rsi-task5-holdout-1229v4')
get=lambda f:json.loads(f.read_bytes())
v={'推理权重核验':{f.name:get(f) for f in sorted(p.glob('verified-*.json'))},'配置':get(p/'plan.json'),'进程':get(p/'active.json'),'逐局':[get(f) for f in sorted(p.glob('rows/*/*/*.json'))]}
for k,f in [('汇总','summary.json'),('退出','finished.json')]:
 if (p/f).is_file():v[k]=get(p/f)
data=json.dumps(v,ensure_ascii=False,sort_keys=True).encode()
"""))
s=json.loads(raw)
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'expo/holdout'))
import holdout as h
plan=s['配置']
assert h.sha(root/'expo/holdout/holdout.py')==plan['code'] and plan['protocol']==h.PROTOCOL
groups={}
for r in s['逐局']:
 k=r['动作种子'],r['组']
 proof=s['推理权重核验'][f"verified-{r['GPU']}-{k[1]}.json"]
 assert proof['模型']==r['模型'] and len(proof['推理权重'])==228
 d=groups.setdefault(k,{})
 assert r['初态'] not in d
 d[r['初态']]=h.valid(r,plan,*k,r['初态'])['整任务成功']
for k,m in groups.items():print(k,len(m),sum(m.values()))
if '汇总' in s:
 assert len(s['逐局'])==s['汇总']['已完成']
 print(s['退出'])
 file=root/'evidence'/('补测独立动作种子-'+str(len(s['逐局']))+'.json')
 if not file.exists():file.write_bytes(raw)
 assert file.read_bytes()==raw
