"""每个进程只处理一次复演或一个训练评测组。训练沿用首轮实现。"""
from protocol import *
from contextlib import closing

def replay(records,factory,base):
    samples=[]
    for entry in records:
        path=Path(entry['path'])
        require(digest(path)==entry['sha'],'源轨迹摘要不符')
        d=read(path)
        check(d,entry['seed'],entry['init'])
        info=select(d)[1]
        require(info and all(entry[k]==v for k,v in info.items()),'事件或选窗变化')
        with closing(factory()) as env:
            obs=env.reset(init_id=d['init'])
            sensors=base.Sensors(env)
            require(base.fingerprint(env,obs)==d['start'],'初态复演不符')
            for t,v in enumerate(d['rows']):
                if t in entry['starts']:
                    row={k:np.array(obs[k],copy=True) for k in ('image','wrist_image','state')}
                    row['actions']=np.asarray([a['action'] for a in d['rows'][t:t+10]],np.float32)
                    samples.append(row)
                obs,_,done,timeout=env.step(np.asarray(v['action'],np.float32))
                sensed=sensors.read(obs)
                require(base.fingerprint(env,obs)==v['state'] and not timeout and done==(t+1==d['step'])
                    and all(sensed[k]==v[k] for k in ('closed','contact','double_contact','placed','cabinet_contact'))
                    and abs(sensed['bowl_height']-v['bowl_height'])<1e-8, f'复演漂移 {path.name} 第 {t+1} 步')
        print('通过整局复演',entry['seed'],entry['init'],len(samples),flush=True)
    return {k:np.stack([r[k] for r in samples]) for k in samples[0]}

def save(folder,data,records):
    folder.mkdir()
    np.savez(folder/'data.npz',**data)
    pilot.write_json(folder/'verified.json',dict(sha256=digest(folder/'data.npz'),records=records))
    cache(folder)

def coverage_cache(folder,factory,base):
    records=initial()
    old,_=pilot.read_cache(OLD/'cache')
    data=replay(records,factory,base)
    mask=[5*j+k for j in range(13) for k in (0,1)]
    for k in data:
        require(np.array_equal(data[k][mask],old[k][mask]),'原窗复演差异 '+k)
    save(folder,data,records)

def run_job(kind,arm,seed,folder,out):
    originals()
    if kind=='build':
        pilot.make_cache=coverage_cache
        sys.argv=['pilot.py','cache','--cache',str(out)]
    else:
        require(kind in ('repeat','coverage','scale'),'未知阶段')
        if kind!='repeat':pilot.read_cache=cache
        if kind=='scale':
            pilot.STEPS=130
            pilot.TRAIN=TRAIN
            pilot.EVAL=EVAL
            if arm!='base':
                n=5*len(read(folder/'verified.json')['records'])
                pilot.schedule=lambda s:schedule(s,n)
        if kind in ('coverage','repeat'):
            original=pilot.demos
            cfg=read(OLD/f'{arm}-{seed}'/'config.json')
            def demos(task,ids,s):
                demo,indices=original(task,ids,s)
                require(indices==cfg['demos'] and pilot.schedule(s)[0].tolist()==cfg['aux'],'首轮采样未对齐')
                return demo,indices
            pilot.demos=demos
        sys.argv=['pilot.py',arm,'--cache',str(folder),'--out',str(out)]
        if arm!='base':sys.argv+=['--seed',str(seed)]
    pilot.main()

if __name__=='__main__':
    kind,arm,seed,folder,out=sys.argv[1:]
    run_job(kind,arm,int(seed),Path(folder),Path(out))
