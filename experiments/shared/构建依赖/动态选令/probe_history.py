"""仅用上次留存的训练观测检查新教师输入，回执与新训练完全分离。"""
from pathlib import Path
import zipfile,json,io
from link import OUT,HERE,ag,live
import serve

def main():
    old=HERE.parent/"任务1在线RL三阶段Agent-20261229"/"回执"
    root=HERE/"历史输入检查"
    root.mkdir(exist_ok=True)
    ag.LOG=live.LOG=serve.OUT=root
    ag.LIMIT=6
    ag.save(root/"plan.json",json.loads((OUT/"plan.json").read_bytes()))
    for e in (7,5):
        p=root/f"g{e:02d}-100.zip"
        if not p.exists():
            with zipfile.ZipFile(old/p.name) as z,zipfile.ZipFile(old/f"r{e:02d}.zip") as r,zipfile.ZipFile(p,"x") as new:
                meta=json.loads(z.read("meta.json"))
                meta["plan"]=ag.sha((root/"plan.json").read_bytes())
                new.writestr("meta.json",ag.pack(meta))
                for t in [0,90,96,97,98,99,100]:
                    name=f"{e}-{t}.jpg"
                    new.writestr(name,(r if t==90 else z).read(name))
        ans=serve.guide(p)
        ag.save(root/("answer-"+p.stem+".json"),ans)
        with zipfile.ZipFile(old/"verified.zip") as z:
            d=json.loads(z.read(f"train-{e:02d}.json"))
        print("旧观测",e,ans["choice"],"连续关严",all(x["closed"] for x in d["rows"][95:100]))
if __name__=="__main__":main()
