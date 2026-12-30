"""按已冻结的动态组源码构建仅评测入口，删除在线与教师分支。"""
from proof import *
import ast
LOCAL=Path(__file__).resolve().parent
DETAIL=LOCAL.parent/'demo/bundle'
FROZEN=LOCAL.parent/'qstudy/bundle'
def replace(text,a,b):
    assert text.count(a)==1,a
    return text.replace(a,b)
def generate():
    assert digest(DETAIL/'manifest.json')==ORIGINAL
    for k,h in read(DETAIL/'manifest.json').items():assert digest(DETAIL/k)==h
    assert digest(FROZEN/'cycle.py')=='71c1aaf3c78b8a6e2c6ce78e0d5fc6dae9572b17d468d76a9de8ddb1e3330d85'
    assert digest(FROZEN/'optimize.py')=='52942bd43d30a295406e05423f7eee515ebba44a99ce2f2a7b12a1000bebe35f'
    run=(DETAIL/'run1.py').read_text()
    a=run.index('assert D==Path('); b=run.index('assert os.environ',a)
    run=run[:a]+f'assert D==Path({str(HERE/NAME)!r}) and SEED==621 and ON and spec["evaluation_only"]\n'+run[b:]
    run=replace(run,'decision_interval=10, external_agents=True, hindsight=ON, update_budget=BUDGET,','external_agents=False, evaluation_only=True, hindsight=False, update_budget=0,')
    run=replace(run,'        import cycle\n\n        return cycle.run(a, proc, task, f, protocol)','        import proof as validation\n        return validation.run(a, proc, task, protocol)')
    run=replace(run,'    # 本轮外部 Agent 客户端负责选令和标注。原训练入口内置的教师关闭，避免重复调用。','    # 复用原初始化和动作选择流程，无训练、无选令、无重标。')
    cycle=(FROZEN/'cycle.py').read_text()
    cycle=replace(cycle,"if (D / 'STOP').exists() or (time.time() >= DEADLINE and train):","if (D / 'STOP').exists() or (D.parent / 'STOP').exists() or (D.parent.parent / 'night1229demov2' / 'STOP').exists() or time.time() >= DEADLINE:")
    assert 'proc.insert_transition' not in cycle and 'ask(' not in cycle
    files={'cycle.py':cycle,'run1.py':run,'optimize.py':(FROZEN/'optimize.py').read_text()}
    for n in ('dispatch.py','rules.py','plan.json'):files[n]=(DETAIL/n).read_text()
    for n in ('proof.py','lease.py'):files[n]=(LOCAL/n).read_text()
    dest=LOCAL/'bundle'
    dest.mkdir(exist_ok=True)
    files['manifest.json']=pack({n:sha(v.encode()) for n,v in files.items()}).decode()
    for n,v in files.items():
        if n.endswith('.py'):compile(v,n,'exec')
        (dest/n).write_bytes(v.encode())
    return sha(files['manifest.json'].encode())
if __name__=='__main__':print(generate())
