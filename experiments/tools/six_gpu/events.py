"""仅对既定评估细分 LIBERO 任务 5 的首次入屉、关屉事件。"""
import json,zipfile,statistics as s
from pathlib import Path
base=Path(__file__).resolve().parent/'evidence'
def load(g):
 z=zipfile.ZipFile(max(base.glob(g+'-*.zip'),key=lambda p:p.stat().st_mtime))
 tests={}
 for f in z.namelist():
    if f.endswith('complete.json'):
        key=f.split('/')[0]
        for mode in ['expo','base']:
            raw=json.loads(z.read(f'{key}/qonline-{mode}.json'))
            x={r['初态']:r for r in raw['逐局']}
            assert set(x)==set(range(20,50))
            tests[key+'-'+mode]=x
 return tests
def summary(x):
 y=list(x.values()); entered=[r for r in y if r['入屉'] is not None]
 closed=[r for r in y if r['关屉'] is not None]
 return {'成功':sum(r['整任务成功'] for r in y),'入屉':len(entered),'关屉':len(closed),'未见入屉':30-len(entered),'曾入屉后未成功':sum(not r['整任务成功'] for r in entered),'其中未见关屉':sum(not r['整任务成功'] and r['关屉'] is None for r in entered),'入屉步中位数':s.median([r['入屉'] for r in entered]) if entered else None}
a,c=load('A'),load('C')
ref=a['E060-expo']
assert a['U000-expo']==c['U000-expo']
for k,v in c.items():
 if 'base' in k: assert v==a['U000-base']
report={}
for label,data in [('单独VLA',a['U000-base']),('起点EXPO',a['U000-expo']),('旧第32次',a['U032-expo']),('旧第60局',ref)]+[('新'+key[:4],v) for key,v in c.items() if key.endswith('expo') and not key.startswith('U000')]:
 report[label]=summary(data);print(label,report[label])
if 'E060-expo' in c:
 x=c['E060-expo'];w=[k for k in ref if ref[k]['整任务成功'] and not x[k]['整任务成功']]
 report['相对旧第60局丢失的初态']={str(k):x[k] for k in w}
 print('丢失',len(w),'未入屉',sum(x[k]['入屉'] is None for k in w),'曾入屉未见关屉',sum(x[k]['入屉'] is not None and x[k]['关屉'] is None for k in w))
(base/f'任务5阶段事件-{len(c)}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
