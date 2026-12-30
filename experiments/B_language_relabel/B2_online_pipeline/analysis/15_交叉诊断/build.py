"""从已经实际运行的两个冻结版本抽取初始化、撤教师回路、逐张量恢复函数。"""
from swap_proof import *
import ast
LOCAL=Path(__file__).resolve().parent
BUNDLE=LOCAL/'bundle'
ORIG=LOCAL.parent/'same621/bundle'
FROZEN=LOCAL.parent/'qstudy/bundle'
DEMO=LOCAL.parent/'demo/runs/dyn622on'
def replace(text,a,b):
    assert text.count(a)==1,a
    return text.replace(a,b)
def make_keys():
    sys.path.append(str(LOCAL.parent/'qstudy'))
    import localcpu,jax
    assert jax.__version__=='0.5.3' and jax.default_backend()=='cpu'
    out={}
    for s,i in KEYS:
        key=jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(s),0),i)
        out[f'{s}-{i}']=[jax.random.fold_in(key,t).tolist() for t in range(0,250,5)]
    return out
def generate():
    for p,h in [(ORIG,SAME_HASH),(FROZEN,Q_HASH)]:
        assert digest(p/'manifest.json')==h
        for k,v in read(p/'manifest.json').items():assert digest(p/k)==v
    run=(ORIG/'run1.py').read_text()
    old=next(l for l in run.splitlines() if l.startswith("assert D==Path("))
    run=replace(run,old,f'''assert D==Path({str(HERE)!r})/("swap"+str(spec["gpu"])) and SEED==622 and ON and spec["evaluation_only"]''')
    run=replace(run,'import proof as validation','import swap_proof as validation')
    cycle=(ORIG/'cycle.py').read_text()
    a=cycle.index("            if (D / 'STOP').exists()")
    b=cycle.index('            cmd = next_command(',a)
    cycle=cycle[:a]+cycle[b:]
    cycle=replace(cycle,"assert mode in ('expo', 'vla')","assert mode == 'expo'")
    assert 'ask(' not in cycle and 'proc.insert_transition' not in cycle and 'DEADLINE and train' not in cycle
    engine=(FROZEN/'engine.py').read_text()
    restore=next(ast.get_source_segment(engine,n) for n in ast.parse(engine).body if getattr(n,'name',None)=='restore')
    restore='''"""从在线 622 ON 逐张量恢复。优化器、目标策略副本不参与推理。"""
from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict
from optimize import fingerprints
from swap_proof import SRC as SOURCE,sha
'''+restore+'\n'
    keys=make_keys()
    meta,table=reference(DEMO,keys)
    expected(meta)
    files={'run1.py':run,'cycle.py':cycle,'swap_restore.py':restore,'keys.json':pack(keys).decode()}
    for f in ('optimize.py','dispatch.py','rules.py','plan.json'):files[f]=(ORIG/f).read_text()
    for f in ('lease.py','swap_proof.py'):files[f]=(LOCAL/f).read_text()
    BUNDLE.mkdir(exist_ok=True)
    files['manifest.json']=pack({n:sha(t.encode()) for n,t in files.items()}).decode()
    for n,t in files.items():
        if n.endswith('.py'):compile(t,n,'exec')
        (BUNDLE/n).write_bytes(t.encode())
    return digest(BUNDLE/'manifest.json')
if __name__=='__main__':print(generate())
