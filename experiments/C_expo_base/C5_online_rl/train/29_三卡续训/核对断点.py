"""只读复核 C 组续训断点与对应快照。依赖 TensorStore 和 NumPy。"""
import argparse
import ast
import collections
import concurrent.futures
import hashlib
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def audit(ck, root=Path("runs/C")):
    root = root.resolve()
    if not (root / "checkpoints" / str(ck)).is_dir():
        raise FileNotFoundError("请用 --run-dir 指定含 checkpoints、proof 和 live 的运行目录。")
    import tensorstore as ts
    import numpy as np

    d=root/'checkpoints'/str(ck);ref=read(root/f'proof-{ck}.json')
    meta={};mapping={}
    for part in ('agent','params'):
        loc={'driver':'ocdbt','base':'file://'+str(d/part)+'/'}
        keys={n.decode().split('/')[0] for n in ts.KvStore.open(loc).result().list().result() if n.endswith(b'/.zarray')}
        meta[part]=[ast.literal_eval(k) for k in read(d/part/'_METADATA')['tree_metadata']]
        items={'.'.join(ast.literal_eval(k)) for k,v in read(d/part/'_METADATA')['tree_metadata'].items() if not v['value_metadata']['skip_deserialize']}
        assert items==keys
        for label in keys:
            mapping[(part,label)]=ts.open({'driver':'zarr','kvstore':loc,'path':label},open=True,read=True)
    picks=[]
    for k in meta["agent"]:
        if len(k)==2 and k[1]=="params" and k[0]!="target_critic":
            prefix=('actor' if k[0]=='actor_train_state' else k[0])+'_params'
            picks.extend((k+v[1:],"params",'.'.join(v)) for v in meta['params'] if v[0]==prefix)
        elif ('agent','.'.join(k)) in mapping:picks.append((k,"agent",'.'.join(k)))

    assert len(picks)==len(mapping)==len(set((a,b) for _,a,b in picks))
    def one(p):
        k,part,label=p
        return (k,np.asarray(mapping[part,label].result().read().result()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        arr=list(pool.map(one,picks))
    def fp(values):
        h=hashlib.sha256()
        for i,x in enumerate(values):
            h.update(str((i,x.shape,str(x.dtype))).encode());h.update(x.tobytes())
        return h.hexdigest()
    actor=fp([a for k,a in arr if k[0]=='actor_train_state'])
    h=fp([a for k,a in arr])

    live=read(root/f'live-{ck}/index.json')
    seen=set();diff=[]
    def compare(k,a):
        name='.'.join(k)
        if k[0] in ('actor_train_state','target_actor_params'):return a
        cache=live[name];seen.add(name)
        assert list(a.shape)==cache['shape'] and str(a.dtype)==cache['dtype']
        binary=root/f'live-{ck}'/cache['file']
        assert hashlib.sha256(binary.read_bytes()).hexdigest()==cache['digest']
        if hashlib.sha256(a.tobytes()).hexdigest()==cache['digest']:return a
        b=np.fromfile(root/f'live-{ck}'/cache['file'],dtype=cache['dtype']).reshape(cache['shape'])
        assert hashlib.sha256(b.tobytes()).hexdigest()==cache['digest']
        diff.append(k[0])
        return b
    alt=fp([compare(k,a) for k,a in arr])
    assert seen==set(live) and len(arr)==691 and actor==ref['actor']
    return dict(步=ck,张量总数=len(arr),快照数=len(seen),冻结策略一致=actor==ref['actor'],训练时摘要=ref["full"],
                常规断点摘要=h,常规断点一致=h==ref["full"],差异张量数=len(diff),差异分布=dict(collections.Counter(diff)),
                结合快照摘要=alt,结合快照一致=alt==ref["full"])

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", type=int, help="断点对应的累计环境步数")
    cli.add_argument("--run-dir", type=Path, default=Path("runs/C"), help="C 组运行目录")
    args = cli.parse_args()
    print(json.dumps(audit(args.step, args.run_dir), ensure_ascii=False, allow_nan=False))
