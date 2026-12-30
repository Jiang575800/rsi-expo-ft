"""按实际介入后的整条 G 轨迹拆分物理终态，不借用另一条轨迹的未来状态。"""
import csv,io,json,collections
from bridge import dl,HERE,_read,_atomic
def main():
    data=dl.run(f"""import os,hashlib,json
from pathlib import Path
d=Path({(dl.root+'/g30v1')!r});os.chdir(d)
def read(p):return json.loads(Path(p).read_bytes())
out=[]
for v,x in zip(read('summary.json'),read('controls.json')):
 i=v['init'];t=v['cut'];k=v['source']
 if k=='new':
  f=d/'detail'/f'{{i}}.json'
  assert hashlib.sha256(f.read_bytes()).hexdigest()==v['detail_sha256']
  g=read(f)['trajectory']
 else:
  f=d.parent/'stage/batches/t1-4200042'/x['path']/(k+'.json')
  assert hashlib.sha256(f.read_bytes()).hexdigest()==v['archive']
  g=read(f)
 assert all(g[key]==v[key] for key in ('success','cut','init','step','seed'))
 rows=g['rows']
 z=rows[-1]
 assert bool(z['stage'] and z['target'])==v['success']
 out.append(dict(布局=i,主令成功=int(x['arms']['A']['success']),真值成功=int(x['arms']['S']['success']),
             视觉成功=int(v['success']),视觉切令步=t,切时已关=v['closed_at_cut'],切时连续五步已关=v['stable_at_cut'],
             切后首次满足关屉步=next((row['step'] for row in rows[t:] if row['stage']),None) if t else None,
             切后首次满足碗在柜顶步=next((row['step'] for row in rows[t:] if row['target']),None) if t else None,
             结束步=g['step'],结束时抽屉关闭=int(z['stage']),结束时碗在柜顶=int(z['target'])))
print('ENDPOINTS '+json.dumps(out,ensure_ascii=False))""")
    rows=json.loads(next(x[10:] for x in data.splitlines() if x.startswith('ENDPOINTS ')))
    assert [x['布局'] for x in rows]==list(range(20,50))
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    _atomic(HERE/'回执'/'终局拆解.csv',buf.getvalue().encode('utf-8-sig'))
    for group in [rows,[x for x in rows if x['切时已关'] is False],[x for x in rows if x['主令成功'] and not x['视觉成功']]]:
        print(collections.Counter((x['结束时抽屉关闭'],x['结束时碗在柜顶']) for x in group))
if __name__=='__main__':main()
