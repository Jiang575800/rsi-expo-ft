"""把每个布局的两个动作种子放在一起重采样，保留逐对的得失。"""
from link import OUT,HERE,ag
from stage import BASE
import json,zipfile,hashlib
from collections import Counter
import numpy as np

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def compare(left,right):
    expected={(i,s) for i in range(20,50) for s in (812701,812702)}
    assert set(left)==set(right)==expected
    rows=[]
    for k in sorted(expected):
        a,b=left[k],right[k]
        assert a["start"]==b["start"]
        rows.append(dict(layout=k[0],seed=k[1],base=int(a["success"]),dynamic=int(b["success"]),
                         base_steps=a["n"],dynamic_steps=b["n"]))
    rescued=sum(i["dynamic"]>i["base"] for i in rows)
    lost=sum(i["dynamic"]<i["base"] for i in rows)
    delta=np.array([i["dynamic"]-i["base"] for i in rows]).reshape(30,2).mean(axis=1)
    rng=np.random.default_rng(621)
    boot=rng.choice(delta,size=(20000,30),replace=True).mean(axis=1)*100
    return dict(base=sum(i["base"] for i in rows),dynamic=sum(i["dynamic"] for i in rows),
                rescued=rescued,lost=lost,delta_pp=round(float(delta.mean())*100,2),
                interval_pp=np.quantile(boot,[.025,.975]).round(2).tolist(),pairs=rows)

def run():
    inputs={}
    blocks={}
    protocol=None
    common_train={}
    meta={}
    for arm in ("dynamic","hr1229on","hr1229off"):
        d=OUT if arm=="dynamic" else OUT/arm
        path=d/"verified.zip"
        receipt=json.loads((d/"done.json").read_bytes())
        assert sha(path)==receipt["archive"]
        with zipfile.ZipFile(path) as z:
            r=json.loads(z.read("result.json"))
            p=r["protocol"]
            assert p["checkpoint"]==BASE and p["update_budget"]==64 and p["expert_end"]==6475
            assert p["hindsight"]==(arm!="hr1229off")
            assert p["weights"]==receipt["weights"] and p["plan"]==hashlib.sha256(z.read("plan.json")).hexdigest()
            signature=(p["code"],p["driver"],p["raw_manifest"],p["demo"],
                       json.loads(z.read("plan.json"))["menu"],
                       [s for s in p["args"] if not s.startswith(("--output_dir=","--libero_manifest=","--lambda_sub="))])
            if protocol is None: protocol=signature
            assert signature==protocol
            assert r["state"]["updates"]==64 and r["marks"][-1]["counters"]["critic"]==1280
            assert r["marks"][-1]["counters"]["actor"]==r["marks"][-1]["counters"]["editor"]==64
            assert r["state"]==receipt["state"] and len(r["updates"])==64
            for record in r["train"]:
                key=(record["i"],record["seed"],record["start"])
                assert common_train.setdefault(record["e"],key)==key
                if arm!="dynamic":
                    a=json.loads(z.read(f'train-{record["e"]:02}.json'))
                    assert all(x["t"] in (100,150) for x in a["decisions"])
                    assert all(x["cmd"]==("PUT" if a["cut"] and a["cut"] < x["step"] <= a["cut"]+50 else "MAIN") for x in a["rows"])
            meta[arm]=dict(sha256=receipt["archive"],train=r["state"],interaction_steps=sum(x["n"] for x in r["train"]),
                           initial=r["marks"][0]["params"]==meta.get("_init",r["marks"][0]["params"]))
            if arm=="dynamic":meta["_init"]=r["marks"][0]["params"]
            for stage in (["before","after"] if arm=="dynamic" else ["after"]):
                assert len(r[stage])==120
                for m in r[stage]:
                    mode,i,s=m["mode"],m["i"],m["seed"]
                    ep=json.loads(z.read(f"{stage}-{mode}-{s}-{i}.json"))
                    assert all(ep[k]==m[k] for k in ("mode","n","seed","i","start","success","version"))
                    assert ep["version"]==(64 if stage=="after" else 0) and not ep["decisions"] and m["calls"]==0
                    assert all(x["cmd"]=="MAIN" for x in ep["rows"])
                    assert m["success"]==bool(ep["rows"][-1]["closed"] and ep["rows"][-1]["placed"])
                    for b in ep["blocks"]:
                        assert b["cmd"]=="MAIN" and blocks.setdefault((i,s,b["t"]),b["key"])==b["key"]
                        if mode=="vla":assert b["idx"]==0 and not b["scores"]
                        else:assert len(b["scores"])==16 and np.argmax(b["scores"])==b["idx"]
                    inputs.setdefault((arm,stage,mode),{})[(i,s)]=m
    del meta["_init"]
    totals={}
    for k in ("expo","vla"):
        totals[k]={}
        for source,stage,label in (("dynamic","before","sft"),("hr1229on","after","fixed_on"),("hr1229off","after","fixed_off")):
            totals[k][label]=compare(inputs[source,stage,k],inputs["dynamic","after",k])
    result=dict(meta=meta,paired=totals)
    ag.save(OUT/"撤教师配对复核.json",result)
    return result

def write_report(s,r,comp):
    def row(label,mode,v):
        lo,hi=v["interval_pp"]
        return f'| {label} | {mode} | {v["base"]}/60 | {v["dynamic"]}/60 | {v["rescued"]} | {v["lost"]} | {v["delta_pp"]:+.2f} | [{lo:.2f}, {hi:.2f}] |'
    root="workspace/RSI/运行日志/"+HERE.name
    lines=["# 任务 1 每 10 步动态引导的撤教师配对结果","",
           f'本轮预热 10 局，累计采集 {len(r["train"])} 局，成功 {r["state"]["online_successes"]} 局。完成 64 次 VLA 和 Editor 更新、1,280 次 Q 更新。训练时调用在线教师 {s["teachers"]["guide"]} 次，实际切令 {len(s["switches"])} 次，其中恢复主令 {s["restored"]} 次。来自失败局的 {len(s["failure_windows"])} 个不同窗口合计抽样 {sum(s["failure_windows"].values())} 次。',
           "", "## 配对结果","",
           "首看固定检查且开启重标注的 EXPO 与本轮 EXPO。所有测试只有完整主令。正差值表示动态组净增加的成功率。区间单位为百分点，按 30 个布局重采样，每个布局保留两条动作种子。","",
           "| 参照组 | 路径 | 参照成功 | 动态成功 | 救回 | 损失 | 差值 | 95% 区间 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for label,key in (("固定检查＋重标注","fixed_on"),("训练前","sft"),("固定检查、无重标注","fixed_off")):
        for k in ("expo","vla"):
            lines.append(row(label,"完整 EXPO" if k=="expo" else "单独 VLA",comp["paired"][k][key]))
    lines.extend(["","单一训练种子 621。区间仅反映测试布局的不确定性。与固定检查组相比，选令频率、可选子令、恢复逻辑和视觉提示同时变化，不能单独归因到 10 步间隔。未重标注组还同时改变了辅助损失。","",
                  "## 训练预算与可比性",""])
    for arm,m in comp["meta"].items():
        lines.append(f'- {arm} 共 {m["interaction_steps"]} 个环境步。初始网络摘要与动态组'+("一致。" if m["initial"] else "不同，需谨慎解读。"))
    diag=s["put_diagnostics"]
    lines.extend(["","## 在线选令复核","",
        f'转入 PUT 共 {diag["count"]} 次，其中 {diag["early"]} 次切换时未关严，{diag["unstable"]} 次未连续关严 5 帧。未关严的切换中有 {diag["back_before_closed"]} 次在关严前改回 MAIN 或 CLOSE，{diag["later_closed"]} 次后续实际关严。两类可能重合。未关严就选放碗只能提示潜在误切，不能直接判定教师的意图或切令的因果影响。',
        "","## 逐局切令","", "| 局 | 步数 | 成功 | 切换时点与新指令 |", "| --- | --- | --- | --- |"])
    for m in r["train"]:
        seq="、".join(str(a["step"])+" "+a["choice"] for a in s["switches"] if a["ep"]==m["e"])
        lines.append(f'| {m["e"]} | {m["n"]} | {"是" if m["success"] else "否"} | {seq or "保持主令"} |')
    lines.extend(["",f"[[{root}/回执/撤教师配对复核.json|逐对明细]] · [[{root}/回执/独立复核.json|更新与执行]] · [[{root}/动态引导训练回放.html|双视角回放]]"])
    p=HERE/"动态引导配对结果.md"
    text="\n".join(lines)+"\n"
    if p.exists():assert p.read_text()==text
    else:p.write_text(text)
if __name__=="__main__":run()
