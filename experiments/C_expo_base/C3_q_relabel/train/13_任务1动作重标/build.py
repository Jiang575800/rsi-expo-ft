"""用本夜已核验的 BSA 初始化及闭环评测入口构建独立离线分支。"""
import ast, io, zipfile, json, hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
DETAIL=HERE.parent/"demo/bundle"
DIR=HERE/"bundle"
def sha(x):return hashlib.sha256(x).hexdigest()
def source(name):
    path=DETAIL/name
    assert sha(path.read_bytes())==json.loads((DETAIL/"manifest.json").read_text())[name]
    return path.read_text()
def subset(src,keep):
    tree=ast.parse(src)
    return "\n\n".join(ast.get_source_segment(src,fn) for fn in tree.body if isinstance(fn,ast.FunctionDef) and fn.name in keep)+"\n"

def generate():
    run=source("run1.py")
    run=run.replace('"""本轮采用单卡小批量初始化。训练和推理均使用原 EXPOLearner。"""','"""从 BSA 训练后的同一 U64 重新开启仅 LoRA 的离线增量对照。"""')
    a=run.index('assert D==Path(');b=run.index("assert os.environ",a)
    run=run[:a]+'''assert spec["arm"] in ("A","B","D","U") and ON
assert D==Path("/trisol/output/rsi-guide-single-1221/qstudy1229v2")/("q"+str(SEED)+spec["arm"].lower())
'''+run[b:]
    run=run.replace("decision_interval=10, external_agents=True, hindsight=ON, update_budget=BUDGET,","external_agents=False, offline_only=True, offline_budget=BUDGET,")
    run=run.replace('        import cycle\n\n        return cycle.run','        import engine\n\n        return engine.run')
    run=run.replace('return engine.run(a, proc, task, f, protocol)','return engine.run(a, proc, task, protocol)')
    assert 'return engine.run(a, proc, task, protocol)' in run
    opt=source("optimize.py")
    opt=opt[:opt.index("def steps(")]+subset(opt,{"tensors","hp","fingerprints"})
    cycle=source("cycle.py")
    cycle=cycle[:cycle.index("def frame(")]+subset(cycle,{"metrics","episode"})
    cycle=cycle.replace('    train = mode == "train"','    assert mode in ("expo","vla") and proc is None and e==0\n    train = False')
    cycle=cycle.replace("lambda tick, active: ask(e, tick, obs, frames, active)","None")
    # 保留原闭环计算，剔除不会使用的教师与训练代码。
    class Evaluation(ast.NodeTransformer):
        def visit_If(self,n):
            if isinstance(n.test,ast.Name) and n.test.id=="train":
                return [self.visit(x) for x in n.orelse]
            return self.generic_visit(n)
    cycle=ast.unparse(ast.fix_missing_locations(Evaluation().visit(ast.parse(cycle))))+"\n"
    assert "ask(" not in cycle and "proc.insert_transition" not in cycle and "sample_actions" in cycle
    files={"run1.py":run,"cycle.py":cycle,"optimize.py":opt}
    for n in ("dispatch.py","rules.py","plan.json"):files[n]=source(n)
    for n in ("study.py","engine.py","lease.py"):files[n]=(HERE/n).read_text()
    for name,body in files.items():
        if name.endswith(".py"):compile(body,name,"exec")
    files["manifest.json"]=json.dumps({k:sha(v.encode()) for k,v in files.items()},sort_keys=True)
    DIR.mkdir(exist_ok=True)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for k,v in files.items():
            (DIR/k).write_text(v)
            z.writestr(k,v)
    return buf.getvalue()

if __name__=="__main__":
    b=generate();print(len(b),sha((DIR/"manifest.json").read_bytes()))
