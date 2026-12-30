"""只读逐局核验 621 同现场四组，按预先指定的完整动作种子批次做中途诊断。"""
import sys,json,base64,zlib,hashlib
from pathlib import Path
from statistics import mean,median
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from cloud import remote
QUERY=r"""
from protocol import *
import zlib,base64
originals()
files={'B0':OLD/'replay-621','C0':OLD/'relabel-621','B1':HOME/'coverage-replay-621',
       'C1':HOME/'coverage-relabel-621','A':OLD/'main-621','冻结':OLD/'base'}
if historical:
    files['C1']=HOME/'tmp-coverage-relabel-621-1798347250870690555'
    require(n==2 and len([x for x in files['C1'].glob('[0-9]*-*.json') if x.stat().st_size])==56,'原始有效样本数变化')
elif not files['C1'].exists():
    choices=[x for x in HOME.glob('tmp-coverage-relabel-621-*') if (x/'restored.json').exists()]
    require(len(choices)==1,'恢复现场不唯一')
    files['C1']=choices[0]
configs={a:read(p/'config.json') for a,p in files.items()}
for tag,cfg in configs.items():
    ref=read((HOME/'staged' if tag.endswith('1') else OLD/'cache')/'verified.json')['sha256']
    arm={'A':'main','冻':'base','B':'replay','C':'relabel'}[tag[0]]
    vr.verify_config(cfg,arm,None if arm=='base' else 621,ref)
    if arm!='base':require(cfg['demos']==configs['B0']['demos'] and cfg['aux']==configs['B0']['aux'],'采样变化')
def fetch(s,i):
    row={}
    ds={}
    for tag,p in files.items():
        d=read(p/f'{s}-{i}.json')
        vr.verify_episode(d,i,s)
        ds[tag]=d
        t,c=d['stable'],d['contact']
        r=d['rows']
        lift=t is not None and any(v['bowl_height']-r[0]['bowl_height']>=.05 for v in r[t:])
        row[tag]=[int(d['success']),t,None if c is None else c-t,int(d['placed_open']),
            int(t is not None and all(x['closed'] for x in r[t:])),int(lift),
            int(any(v['placed'] for v in r)),None if t is None else sum(v['cabinet_contact'] for v in r[t:t+50])]
    longest=max(ds.values(),key=lambda x:len(x['first_keys']))
    for x in ds.values():
        require(x['start']==longest['start'] and x['first_keys']==longest['first_keys'][:len(x['first_keys'])],'起点或动作随机键不符')
    return [s,i,row]
data=dict(训练种子=621,布局=list(range(20,50)),动作种子=list(pilot.EVAL[:n]),
    来源={a:str(p.relative_to(OLD)) for a,p in files.items()},
    组内字段=['成功','关稳步','关稳后触碗耗时','开屉放碗','关稳后未重开','关稳后升高5厘米','曾上柜','关稳后50步内触柜步数'],
    逐局=[fetch(s,i) for s in pilot.EVAL[:n] for i in range(20,50) if not historical or s==pilot.EVAL[0] or i<46])
print('RSL'+base64.b64encode(zlib.compress(json.dumps(data,ensure_ascii=False).encode())).decode())
"""

def fetch(n,historical=False):
    assert 1<=n<=5
    code='n='+str(n)+'\nhistorical='+repr(historical)+'\n'+QUERY
    s=remote(f"""p=subprocess.run(['/trisol/output/rsi-task2-sol-1209/runtime/env/bin/python','-B','-c',{code!r}],cwd=work/'relabel1227',env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True)
assert p.returncode==0,p.stderr[-400:]
print(p.stdout)""")
    return json.loads(zlib.decompress(base64.b64decode(s.split('RSL')[1].splitlines()[0])))

def diag(d):
    rows=[r for _,_,r in d['逐局']]
    n=len(rows)
    assert len(set((s,i) for s,i,_ in d['逐局']))==n
    layout=np.array([i-20 for s,i,_ in d['逐局']])
    assert set(layout)==set(range(30))
    def success(v):return v[0]
    def closed(v):return int(v[1] is not None)
    def quick(v):return int(v[2] is not None and v[2]<=80)
    def wait(v):return min(80, v[2] if v[2] is not None else 80)
    def flags(v):return [success(v),closed(v),quick(v),*v[3:7]]
    def counts(tag):return np.array([flags(r[tag]) for r in rows])
    rng=np.random.default_rng(20261224)
    idx=rng.integers(30,size=(10000,30))
    def effect(diff):
        sums=np.bincount(layout,weights=diff)
        sizes=np.bincount(layout)
        boot=sums[idx].sum(1)/sizes[idx].sum(1)*100
        return [round(float(diff.mean()*100),2),*np.round(np.quantile(boot,[.025,.975]),2).tolist()]
    def paired(a,b):
        diff=counts(a)-counts(b)
        return dict(救回=int((diff[:,0]==1).sum()),损失=int((diff[:,0]==-1).sum()),
                    差值与布局区间=[effect(x) for x in diff.T])
    def stages(a,b,subset):
        x=[r for r in subset if closed(r[a]) and closed(r[b])]
        y=[r for r in x if r[a][2] is not None and r[b][2] is not None]
        diff=[r[a][2]-r[b][2] for r in y]
        groups={}
        for k in ('00','01','10','11'):
            sub=[r for r in subset if f'{closed(r[b])}{closed(r[a])}'==k]
            groups[k]=[len(sub),sum(success(r[a])-success(r[b]) for r in sub)]
        return dict(均关稳=len(x),及时触碗=[sum(quick(r[g]) for r in x) for g in (b,a)],
            均关稳成功=[sum(success(r[g]) for r in x) for g in (b,a)],
            封顶80平均耗时=[round(mean(wait(r[g]) for r in x),3) for g in (b,a)],
            触柜步数=[round(mean(r[g][7] for r in x),3) for g in (b,a)],
            均触碗=len(y),均触碗时重标注更慢=sum(x>0 for x in diff),中位耗时差=median(diff),
            分关稳情况及成功净差=groups)
    shared=[r for r in rows if all(closed(r[t]) for t in ('B0','C0','B1','C1'))]
    shared_touch=[r for r in shared if all(r[t][2] is not None for t in ('B0','C0','B1','C1'))]
    pairs=[('C1','B1'),('C0','B0'),('C1','C0'),('B1','B0'),('C1','A'),('C1','冻结')]
    return dict(每组局数=n,指标=['整局','关稳','及时触碗','开屉放碗','关稳未重开','关稳后升高5厘米','曾上柜'],
        各组={g:counts(g).sum(0).tolist() for g in rows[0]},
        组间={a+'−'+b:paired(a,b) for a,b in pairs},
        交互差值与布局区间=[effect(x) for x in (counts('C1')-counts('B1')-counts('C0')+counts('B0')).T],
        分阶段={t:[stages('C0','B0',sub),stages('C1','B1',sub)] for t,sub in [('各自配对',rows),('四组均关稳',shared),('四组均触碗',shared_touch)]})

if __name__=='__main__':
    n=int(sys.argv[1])
    historical='--historical' in sys.argv
    d=fetch(n,historical)
    summary=diag(d)
    path=HERE.parent/'回执'/('第二轮621中断前56局配对诊断.json' if historical else f'第二轮621重评前{n*30}局配对诊断.json')
    data=dict(说明='固定训练种子 621，按相同布局和动作种子配对。区间按布局重采样一万次。分阶段按原窗、补窗排列，组内次序为 B、C。',汇总=summary,**d)
    if path.exists():assert json.loads(path.read_bytes())==data
    else:
        with path.open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2)
    print(path.name)
    print(json.dumps(summary,ensure_ascii=False))
