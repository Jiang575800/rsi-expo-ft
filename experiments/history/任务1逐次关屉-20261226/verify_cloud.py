"""只读重验历史批次、预热、分支全轨迹与 30 条真实判断的归属。"""
from bridge import dl, HERE,_read,_atomic
from pathlib import Path
import json
def audit():
    result=dl.run(f"""import json,sys,os
from pathlib import Path
os.chdir('{dl.root}/g30v1')
sys.path.insert(0,os.getcwd())
from branches import load,verify,sha
sm,sr,cfg,archive=load()
read=sm.s._read
summary=read(Path('summary.json'))
ctl=read(Path('controls.json'))
warm=read(Path('warm.json'))
assert warm['repeat'] and warm['same'] and warm['steps']==[[v['action'],v['state']] for v in archive[20][0]['rows']]
assert len(ctl)==len(summary)==30
out=[]
for i,(r,c) in enumerate(zip(summary,ctl),20):
 a,arms=archive[i]
 assert r['init']==c['init']==i
 meta=read(Path('obs')/f'{{i}}.json')
 assert r['observations']==meta['sha'] and meta['n']==(a['step']-1)//5*5 and meta['a_sha']==c['arms']['A']['sha']
 t=r['cut']
 line=dict(init=i,cut=t,source=r['source'],observations=meta['n'])
 if r['source']=='new':
  f=Path('detail')/f'{{i}}.json'
  d=read(f)
  assert sha(f)==r['detail_sha256'] and all(r[k]==v for k,v in verify(sr,cfg,a,t,d).items())
  line.update(sha=sha(f),prefix=d['probe']['prefix_steps'],delta=d['probe']['max_abs'],checked_controls=d['probe']['controls'])
 else:
  ref=arms[r['source']]
  assert all(ref[k]==r[k] for k in ('cut','success','step'))
  line['sha']=r['archive']
 out.append(line)
print('AUDIT '+json.dumps(dict(warm_same=warm['same'],warm_repeat=warm['repeat'],warm_length=len(warm['steps']),rows=out,code={{x.name:sha(x) for x in Path('.').glob('*.py')}})))""")
    data=json.loads(next(x[6:] for x in result.splitlines() if x.startswith('AUDIT ')))
    _atomic(HERE/'回执'/'云端轨迹核验.json',data)
    print('历史主令复现',data['warm_same'],'新分支',sum(x['source']=='new' for x in data['rows']),
          '动作差最大值',max(x.get('delta',0) for x in data['rows']),
          '观测帧',sum(x['observations'] for x in data['rows']))
if __name__=='__main__':audit()
