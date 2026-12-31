"""产生前 264 次更新的离线 BC 对照索引。只在内存构造映射，标准输出为 JSON。"""
import json
import random
from pathlib import Path

folder=Path(__file__).resolve().parent
root=next(p for p in folder.parents if (p/"00_HOME.md").exists())
read=lambda p:json.loads(p.read_text(encoding="utf-8"))
draw=read(folder/"抽样复核.json")
logpath=root/read(folder/"证据清单.json")["收录位置"]/"rsi-next-task5-prep-1210/baseline-180/runs/baseline/episodes.jsonl"
log=list(map(json.loads,logpath.read_text().splitlines()))
demo=draw["示范总步数"]
b=draw["回放起点"][:264]
assert len(b)==264 and all(len(row)==65 for row in b)
# 相同回放行号对应相同的原始观测和控制。在线从 demo 开始，包含未抽中的失败行。
meta={}
by_group={}
for v in read(folder/"示范与成功局.json"):
    if "训练局" not in v or v["训练局"]>67:
        continue
    j=v["训练局"]
    r=log[j-1]
    assert r["success"] and v["本体最大误差"]<=1e-6 and v["完成"]==[[v["步数"],v["步数"]]]
    offset=demo+r["step"]-r["steps"]
    put=v["入屉"][0][0]
    for t in range(v["步数"]):
        noisy=sum(t+1<k<=t+10 for k in v["夹爪符号切换步"])>=2
        group=(j,t>=put,t%5)
        meta[offset+t]=(group,noisy)
        if not noisy and t+10<=v["步数"]:
            by_group.setdefault(group,[]).append(offset+t)

rng=random.Random(42)
a,c,replaced,unmatched=[],[],[],[]
for step,batch in enumerate(b,1):
    current=next(r for r in log if r["updates"]>=step)
    limit=demo+current["step"]-5
    a.append([idx if idx<demo else rng.randrange(demo) for idx in batch])
    copy=batch.copy()
    for col,idx in enumerate(batch):
        assert idx<limit
        if idx<demo or not meta[idx][1]:
            continue
        group=meta[idx][0]
        # 找相同轨迹、入屉前后同一侧、相同五步相位，且当次已经可抽的最近完整窗。
        choices=[k for k in by_group.get(group,[]) if k<limit]
        if not choices:
            unmatched.append([step,col,idx])
            continue
        other=min(choices,key=lambda x:(abs(x-idx),x))
        assert meta[other]==(group,False)
        copy[col]=other
        replaced.append([step,col,idx,other])
    c.append(copy)
assert len(replaced)+len(unmatched)==199
assert sum(x!=y for u,v in zip(b,a) for x,y in zip(u,v))==5372
print(json.dumps(dict(说明="仅为离线抽样计划，未训练。每行一次更新，每列一个10步窗的零基全池起点。示范0–5398，在线行号减5398即原存档文件的步号。局尾重复末动作，不跨局。变更明细为一次起算的更新序号、零基列号、原起点、新起点。",仅示范A=a,原样B=b,局部替换C=c,变更明细=replaced,未匹配=unmatched),ensure_ascii=False))
