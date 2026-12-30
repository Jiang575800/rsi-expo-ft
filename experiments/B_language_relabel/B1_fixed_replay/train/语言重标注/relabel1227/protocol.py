"""任务 1 第二轮固定条件、窗口和输入验证。"""
import os, sys, json, csv, hashlib, time
from pathlib import Path
from collections import Counter
import numpy as np
HOME = Path(__file__).resolve().parent
OLD = HOME.parent
sys.path.append(str(OLD))
import pilot, audit, compare, verify_results as vr
from audit import require, stable, MAIN
from pilot import digest
from compare import read

FROZEN = {
    'pilot.py':'254296c03c433d5cfb7750078bff50b31bedc2f72fb8afb7ddb4b0cc7dfdf3ce',
    'audit.py':'2960140ba227472c0da59cd1afc38ec89ff1afa159e47250de0387dd87092cdd',
    'compare.py':'518fd45b0e112d9fa41163cae6c30fc3882959750c0dfcefaa62d5a134cf9c63',
    'verify_results.py':'c30dc2c149bbe283b509040cdd119de134e0279cf1071127154918c9c3473451',
    'verified-623.json':'e7667e50696b3c949f41941fb09b1ed1a976d7d81cdceb371ad7016d51c397d0'}
CSV_SHA = '42d84d86f073b2c801896c181efcd11ba40883182348e66b85314b7ebfc517d7'
QUOTAS = {i:8 if i in (0,6,12) else 4 for i in (0,2,3,4,5,6,8,11,12,13)}
TRAIN = tuple(range(721,726))
EVAL = tuple(range(812801,812806))
LIMIT = 160
POOLS = (1,2,3)

def atomic(path,content):
    tmp=path.with_name(path.name+f'.{time.time_ns()}.tmp')
    pilot.write_json(tmp,content)
    os.link(tmp,path)
    tmp.unlink()

def originals():
    for name,h in FROZEN.items():
        require(digest(OLD/name)==h,'首轮摘要变化 '+name)
    require(digest(HOME/'windows.csv')==CSV_SHA,'窗口清单变化')

def check(d,seed,init):
    r=d['rows']
    require(init in QUOTAS and (d['seed'],d['init'],d['arm'])==(seed,init,'A')
            and d['cut'] is None and not d['put_steps'] and not d['decisions']
            and not d['origin']['closed'] and not d['origin']['placed'],'采集身份或初态错误')
    require(0 < len(r)==d['step']<=d['cap']<=250 and (d['success'] or len(r)==d['cap']),'终止错误')
    require(all(v['step']==j and v['prompt']==MAIN and len(v['action'])==7
                and all(vr.finite(a) and abs(a)<=1 for a in v['action'])
                and vr.valid_digest(v['state']) and vr.finite(v['bowl_height'])
                and (v['closed'] and v['placed'])==(d['success'] and j==len(r))
                for j,v in enumerate(r,1)), '主令轨迹异常')

def select(d):
    r=d['rows']
    t=stable(r)
    n=len(r)
    if not d['success']:return '未成功',None
    if t is None:return '未关稳',None
    if any(v['placed'] or v['contact'] for v in r[:t]):return '提前放碗或触碗',None
    if not all(v['closed'] for v in r[t:]):return '重开',None
    if n<t+80:return '后段不足80步',None
    D=next((v['step'] for v in r[t:] if v['double_contact']),None)
    if D is None:return '无双指同触',None
    H=next((v['step'] for v in r[D:] if v['bowl_height']-r[0]['bowl_height']>=.05),None)
    if H is None:return '无抬升',None
    starts=[t,t+10,D-10,H-5,n-10]
    if any(b-a<10 for a,b in zip(starts,starts[1:])):return '窗口重叠',None
    return '入选',dict(starts=starts,events=[t,D,H,n],states=[r[a-1]['state'] for a in starts],
        counts={k:sum(int(v[k]) for a in starts for v in r[a:a+10])
                for k in ('cabinet_contact','contact','double_contact','placed')},
        trajectory=hashlib.sha256(''.join(v['state'] for v in r).encode()).hexdigest())

def initial():
    originals()
    with (HOME/'windows.csv').open(encoding='utf-8-sig') as f:
        listed=list(csv.DictReader(f))
    runs,chosen=pilot.primary()
    require(len(listed)==len(chosen)==65,'窗口数量错误')
    records=[]
    for j in range(0,65,5):
        rows=listed[j:j+5]
        seed,i=chosen[j]['种子'],chosen[j]['初态']
        src=runs[seed,i,'A']
        path=OLD.parent/src['path']
        require(digest(path)==src['sha256'],'原轨迹摘要不符')
        d=read(path)
        check(d,seed,i)
        reason,info=select(d)
        require(info is not None,reason)
        for k,v in enumerate(rows):
            require((int(v['采集种子']),int(v['训练初态']),v['来源'],v['来源摘要'])==(seed,i,src['path'],src['sha256'])
                    and int(v['观测时已执行步'])==info['starts'][k] and v['起点指纹']==info['states'][k]
                    and [int(v[x]) for x in ('关稳步','双指初触步','首升5厘米步','终局步')]==info['events'],
                    '预登记窗口不符')
        records.append(dict(path=str(path),sha=src['sha256'],seed=seed,init=i,**info))
    require(Counter(x['init'] for x in records)=={i:q//4 for i,q in QUOTAS.items()},'配额不符')
    require([sum(x['counts'][k] for x in records) for k in ('cabinet_contact','contact','double_contact','placed')]==[61,311,262,13],'监督覆盖不符')
    return records

def schedule(seed,n):
    require(seed in TRAIN and n in (65,260),'扩样参数错误')
    rng=np.random.default_rng(seed+20000)
    pairs=np.concatenate([rng.permutation(n) for _ in range(260//n)]).reshape(130,2)
    rng=np.random.default_rng(seed+30000)
    return pairs,np.stack([rng.choice(30,6,replace=False) for _ in range(130)])

def cache(folder):
    path=folder/'data.npz'
    meta=read(folder/'verified.json')
    require(meta['sha256']==digest(path),'缓存摘要变化')
    n=5*len(meta['records'])
    require(n in (65,260) and all(r['init'] in QUOTAS for r in meta['records']),'缓存来源错误')
    with np.load(path,allow_pickle=False) as f:
        data={k:f[k] for k in ('image','wrist_image','state','actions')}
    require(all(data[k].shape==(n,256,256,3) and data[k].dtype==np.uint8 for k in ('image','wrist_image'))
            and data['state'].shape==(n,8) and data['actions'].shape==(n,10,7)
            and np.isfinite(data['state']).all() and np.isfinite(data['actions']).all(),'复演格式异常')
    return data,meta['sha256']
