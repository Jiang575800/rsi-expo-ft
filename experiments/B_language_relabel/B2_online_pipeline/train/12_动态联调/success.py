"""保留真实成功局的整窗监督材料，仅读取在线轨迹，后续统一在 U64 分支使用。"""
import numpy as np,hashlib
def preserve_success(d,raw,path):
    n=d['n']
    if not d['success'] or n<10:return
    assert n==len(raw)==len(d['rows']) and d['mode']=='train'
    ticks=np.arange(0,n-9,5,dtype=np.int32)
    assert ticks.size and int(ticks[-1])+10<=n
    data={k:np.stack([raw[int(t)][k] for t in ticks]) for k in ('state','image','wrist_image')}
    source=hashlib.sha256(path.read_bytes()).hexdigest()
    windows=[d['rows'][int(t):int(t)+10] for t in ticks]
    data.update(t=ticks,source=np.asarray(source),train_sha256=np.asarray(source),
                cmd=np.asarray([[s['cmd'] for s in w] for w in windows],dtype='<U5'),
                actions=np.asarray([[s['action'] for s in w] for w in windows],dtype=np.float32),
                fingerprint=np.asarray([d['start'] if t==0 else d['rows'][int(t)-1]['state'] for t in ticks],dtype='<U64'),
                **{k:np.asarray(d[k],dtype=np.int64) for k in ('e','i','seed','version','n')})
    for k in ('image','wrist_image'):
        assert data[k].shape==(len(ticks),256,256,3) and data[k].dtype==np.uint8
    assert data['state'].shape==(len(ticks),8) and np.isfinite(data['state']).all()
    assert data['actions'].shape==(len(ticks),10,7) and np.isfinite(data['actions']).all()
    assert data['cmd'].shape==(len(ticks),10) and set(data['cmd'].ravel())<={'MAIN','PUT','CLOSE'}
    target=path.parent/f"qsuccess-{d['e']:02d}.npz"
    part=target.with_suffix('.part')
    assert not target.exists()
    with part.open('xb') as f:np.savez_compressed(f,**data)
    with np.load(part,allow_pickle=False) as z:
        assert set(z.files)==set(data)
        for k,v in data.items():assert v.dtype==z[k].dtype and np.array_equal(z[k],v)
    part.rename(target)
    print("成功局原始观测已复核",d['e'],len(ticks),source,target.stat().st_size,flush=True)
