"""训练种子 622 组件交叉评估。保留完整四元组，按布局重采样。"""
from pathlib import Path
import json, csv, io
import numpy as np
w=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
r=w/'swap622/runs'
dest=w/'scores'
def rows():
    records={}
    def add(i,s,mode,h,win,shut,bowl,n):
        key=(int(i),int(s))
        group=records.setdefault(key,dict(布局=key[0],动作种子=key[1],初态指纹=h))
        assert group['初态指纹']==h and mode not in group
        group.update({mode:int(win),mode+'关屉':int(shut),mode+'放碗':int(bowl),mode+'步':int(n)})
    for x in csv.DictReader((dest/'任务1撤教师逐局.csv').open(encoding='utf-8-sig')):
        if x['训练种子']=='622' and x['实验'] in ('训练前','on') and x['执行方式']=='expo':
            add(x['布局'],x['动作种子'],('V0N0' if x['实验']=='训练前' else 'V64N64'),x['初态指纹'],x['成功'],x['终局关屉'],x['终局放碗'],x['控制步'])
    assert len(records)==60
    shards=[]
    for idx in range(3):
        d=r/('swap'+str(idx))
        if (d/'checked.json').exists():
            shards.append(str(idx))
            for x in read(d/'result.json')['test']:
                add(x['i'],x['seed'],x['mix'],x['start'],x['success'],x['closed'],x['placed'],x['n'])
    a=read(r/('comparison-'+''.join(shards)+'.json'))
    matched=[]
    for y in a['matched']:
        row=records[y['i'],y['seed']]
        assert row['初态指纹']==y['start'] and all(row[k]==v for k,v in y['score'].items())
        matched.append(row)
    return a,matched

def main():
    report, matched=rows()
    keys=('V0N0','V0N64','V64N0','V64N64')
    scores={k:[sum(x[k+t] for x in matched) for t in ['','关屉','放碗']] for k in keys}
    assert {k:v[0] for k,v in scores.items()}==report['paired_only']['wins']
    print('完整配对',len(matched),'成功、终局关屉、放碗',scores)
    if not report['complete']:return
    assert len(matched)==60 and len({r['布局'] for r in matched})==30
    rng=np.random.default_rng(622)
    sample=rng.integers(0,30,size=(20000,30))
    effect={}
    for a,b in [(1,0),(2,0),(3,0),(3,1),(3,2)]:
        key=keys[a]+'-'+keys[b]
        dif=np.asarray([x[keys[a]]-x[keys[b]] for x in sorted(matched,key=lambda x:(x['布局'],x['动作种子']))]).reshape((30,2)).mean(axis=1)
        assert np.isclose(dif.mean()*100,report['paired_only']['effects'][key]['pp'])
        effect[key]=dict(变化百分点=round(float(100*dif.mean()),2),布局区间=np.round(np.percentile(100*dif[sample].mean(axis=1),[2.5,97.5]),2).tolist())
    print(effect)
    p=io.StringIO()
    out=csv.DictWriter(p,fieldnames=list(matched[0]));out.writeheader();out.writerows(matched)
    (dest/'任务1交叉评估逐对.csv').write_bytes(p.getvalue().encode('utf-8-sig'))
    (dest/'任务1交叉评估分解.json').write_text(json.dumps(dict(训练种子=622,整任务与终局关屉及放碗=scores,配对差异=effect),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
