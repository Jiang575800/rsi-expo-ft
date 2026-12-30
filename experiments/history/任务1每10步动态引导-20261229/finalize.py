"""归档三组轨迹、两路配对结果、回放及本次权重。重复执行不触发训练与在线推理。"""
from link import HERE,OUT,dp,get,ag,NAME
import json,subprocess as sp
from collect_single import receive,fetch,retry
import replay_rl,verify_rl,compare

def archives(folder):
    if folder==NAME:
        root=OUT
        done=json.loads(get("done.json").read_bytes())
    else:
        assert folder in ("hr1229on","hr1229off")
        root=OUT/folder
        root.mkdir(exist_ok=True)
        flag=root/"done.json"
        if not flag.exists():
            out=retry(lambda:dp.remote("print('DONE10 '+(w.parent/"+repr(folder)+"/'done.json').read_text())"))
            done=json.loads(next(x[7:] for x in out.splitlines() if x.startswith("DONE10 ")))
            ag.save(flag,done)
        done=json.loads(flag.read_bytes())
    assert done["state"]["updates"]==64
    target=root/"verified.zip"
    if not target.exists():
        receive(folder,"verified.zip",target,done["archive"])
    assert compare.sha(target)==done["archive"]

def finish():
    archives(NAME)
    verified=verify_rl.verify()
    s,r,_=verified
    print("独立核验",s["scores"],s["teachers"],s["optimizers"],flush=True)
    replay_rl.make(verified)
    sp.run(["node","check_replay.js"],cwd=HERE,check=True)
    for folder in ("hr1229on","hr1229off"):archives(folder)
    comp=compare.run()
    compare.write_report(s,r,comp)
    fetch()
    assert json.loads((OUT/"联合权重复核.json").read_bytes())["sha256"]==s["weights"]
    assert json.loads((OUT/"weights.json").read_bytes())["marks"]==r["marks"]
    return dict(scores=s["scores"],updates=s["optimizers"],teachers=s["teachers"],restored=s["restored"],
                switches=len(s["switches"]),weights=s["weights"],archive=s["archive"])
if __name__=="__main__":print(finish())
