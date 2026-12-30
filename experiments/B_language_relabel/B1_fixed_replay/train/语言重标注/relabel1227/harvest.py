"""新主令采集与分层抽样。只接收固定训练初态，每一次尝试都单独落盘。"""
from protocol import *
from worker import replay,save

def key(pool,i,j):
    require(pool in POOLS and i in QUOTAS and 1<=j<=LIMIT,'超出预先采集范围')
    return 9300000+pool*100000+i*1000+j

def subset(records,pool):
    rng=np.random.default_rng(122700+pool)
    indices=[]
    for i,q in QUOTAS.items():
        take=[j for j,r in enumerate(records) if r['init']==i]
        require(len(take)==q,'布局配额不足')
        indices+=sorted(map(int,rng.choice(take,q//4,replace=False)))
    require(len(indices)==13 and len(records)==52,'样本规模不符')
    return indices

def previous(pool):
    seen,states=set(),set()
    for folder in [HOME/'staged']+[HOME/f'pool-{i}'/'large' for i in POOLS if i!=pool]:
        if not (folder/'verified.json').exists():continue
        for item in read(folder/'verified.json')['records']:
            seen.add(item['trajectory'])
            states.update(item['states'])
    return seen,states

def collect(pool,generate):
    seen,states=previous(pool)
    folder=HOME/f'attempts-{pool}'
    folder.mkdir(exist_ok=True)
    records,ledger=[],[]
    for i,q in QUOTAS.items():
        take=0
        for j in range(1,LIMIT+1):
            seed=key(pool,i,j)
            path=folder/f'{seed}.json'
            if not path.exists():
                require(generate is not None,'缺采集回执')
                d=generate(i,seed)
                check(d,seed,i)
                atomic(path,d)
            d=read(path)
            check(d,seed,i)
            require(d['cap']==250 and len(d['blocks'])==(len(d['rows'])+4)//5
                    and all(x['prompt']==MAIN for x in d['blocks']),'主令采集不完整')
            why,info=select(d)
            if info and (info['trajectory'] in seen or len(set(info['states']))<5 or states.intersection(info['states'])):
                why,info='轨迹或窗口重复',None
            h=digest(path)
            if info:
                seen.add(info['trajectory'])
                states.update(info['states'])
                records.append(dict(seed=seed,init=i,sha=h,path=str(path),**info))
                take+=1
            ledger.append(dict(init=i,seed=seed,success=d['success'],reason=why,sha=h))
            if generate:print('采集',pool,i,seed,why,take,q,flush=True)
            if take==q:break
    by_layout={}
    for i,q in QUOTAS.items():
        rows=[x for x in ledger if x['init']==i]
        by_layout[str(i)]=dict(尝试=len(rows),成功=sum(x['success'] for x in rows),
            目标=q,分项=dict(Counter(x['reason'] for x in rows)))
    summary=dict(池=pool,尝试=len(ledger),成功=sum(x['success'] for x in ledger),入选=len(records),
        成功率=sum(x['success'] for x in ledger)/len(ledger),入选率=len(records)/len(ledger),
        逐布局=by_layout,尝试上限=LIMIT,清单=ledger)
    return records,summary

def verify_pool(folder,pool):
    records,summary=collect(pool,None)
    require(summary==read(folder/'collection.json'),'采集清单不符')
    if len(records)!=52:
        require(read(folder/'short.json')=={'accepted':len(records)},'缺额记录异常')
        return False
    ids=subset(records,pool)
    require(read(folder/'large/verified.json')['records']==records
            and read(folder/'small/verified.json')['records']==[records[k] for k in ids],'嵌套抽样不符')
    large,_=cache(folder/'large')
    small,_=cache(folder/'small')
    slots=[5*j+k for j in ids for k in range(5)]
    for k in large:require(np.array_equal(small[k],large[k][slots]),'小池未严格嵌套')
    return True

def build_pool(out,factory,base,pool):
    import rsi_single as u, jax
    from sparse import rollout
    require(factory.split=='train' and list(factory.config.train_init_ids)==list(range(14)),'只允许训练初态')
    require(u.WEIGHTS==vr.CHECKPOINT,'采集策略起点变化')
    frozen=None
    def generate(i,seed):
        nonlocal frozen
        if frozen is None:
            actor,state=pilot.init_model(u,factory.config)
            frozen=u.FrozenAgent(actor,actor.inference_state(state),jax.random.PRNGKey(42))
        require(i in QUOTAS,'采集初态越界')
        return rollout(base,frozen,factory,i,seed,'A')
    out.mkdir()
    records,summary=collect(pool,generate)
    atomic(out/'collection.json',summary)
    if len(records)!=52:
        atomic(out/'short.json',dict(accepted=len(records)))
        return
    data=replay(records,factory,base)
    ids=subset(records,pool)
    slots=[5*j+k for j in ids for k in range(5)]
    save(out/'large',data,records)
    save(out/'small',{k:v[slots] for k,v in data.items()},[records[j] for j in ids])

if __name__=='__main__':
    originals()
    pool,out=int(sys.argv[1]),Path(sys.argv[2])
    require(pool in POOLS,'池编号错误')
    pilot.make_cache=lambda folder,factory,base:build_pool(folder,factory,base,pool)
    sys.argv=['pilot.py','cache','--cache',str(out)]
    pilot.main()
