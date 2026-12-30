"""在本地只读复核固定运行。仅依赖 Python 3.10+，JSON 输出到标准输出。"""
from collections import Counter
from pathlib import Path
from statistics import mean, median
import hashlib
import json
import math

here = Path(__file__).resolve().parent
root = next(p for p in here.parents if (p / "00_HOME.md").is_file())
read = lambda path: json.loads(path.read_text(encoding="utf-8"))
manifest = read(here / "证据清单.json")
raw = root / manifest["收录位置"]
for rec in manifest["文件"]:
    assert hashlib.sha256((raw / rec["相对路径"]).read_bytes()).hexdigest() == rec["SHA256"]
base = raw / "rsi-next-task5-prep-1210"
old = root / "raw/data/RSI长程基座2026-12-12/任务5"
draw = read(here / "抽样复核.json")
exp = draw["回放起点"]
assert len(exp) == 743 and all(len(x) == 65 for x in exp)
def rows(arm):
    return list(map(json.loads, (base/arm/"runs/baseline/episodes.jsonl").read_text().splitlines()))

train, freeze = [rows(x) for x in ("baseline-180","baseline-frozen-vla-180")]
assert len(train) == len(freeze) == 180
assert [a["init_id"] for a in train] == [a["init_id"] for a in freeze]
assert all(a["complete"] and (a["success"] or a["steps"] == 200) for a in train+freeze)

def segment(data):
    success = [a for a in data if a["success"]]
    updates = [u for a in data for u in a["outer_updates"]]
    elapsed = [e["performance"]["outer_update_seconds"] for e in data]
    times = [u["outer_seconds"] for u in updates]
    timeouts = [t for e,t in zip(data,elapsed) if not e["success"]]
    assert math.isclose(sum(elapsed),sum(times))
    return dict(局数=len(data),成功数=len(success),成功平均步=mean(e["steps"] for e in success),
                初态次数=dict(Counter(e["init_id"] for e in data)),成功初态次数=dict(Counter(e["init_id"] for e in success)),
                更新次数=len(updates),更新总秒=sum(times),每轮更新中位秒=median(times) if times else None,
                每局更新均秒=mean(elapsed),每局更新中位秒=median(elapsed),超时局更新中位秒=median(timeouts) if timeouts else None)

def stages(trials):
    assert [t["初态"] for t in trials] == list(range(20,50))
    goals = [t["首次达成步"] for t in trials]
    assert all([g[0].lower() for g in t["子目标"]]==["in","close"] for t in trials)
    ids = [j for t in trials for j in t["选中索引"]]
    return dict(曾入屉=sum(i is not None for i,c in goals),曾关未入=sum(i is None and c is not None for i,c in goals),
                成功=sum(t["成功"] for t in trials),选编辑块数=sum(x>=8 for x in ids),记录选择块数=len(ids))

def paired(a,b):
    assert list(a)==list(b)==list(range(20,50))
    good=[i for i in a if b[i]["success"] and not a[i]["success"]]
    bad=[i for i in a if a[i]["success"] and not b[i]["success"]]
    both=[i for i in a if a[i]["success"] and b[i]["success"]]
    n=len(good)+len(bad)
    p=min(1,2*sum(math.comb(n,j) for j in range(1+min(len(good),len(bad))))/2**n)
    return dict(成功数=[sum(t["success"] for t in v.values()) for v in (a,b)],新增=good,损失=bad,配对双侧精确p=p,
                共同成功=both,共同成功中更快=sum(b[i]["steps"]<a[i]["steps"] for i in both),
                共同成功平均步=[mean(v[i]["steps"] for i in both) for v in (a,b)] if both else None)

diagnoses = {}
full = {}
for p in sorted(old.glob("*/*.json")):
    d = read(p)
    if "子目标轨迹" not in d:
        continue
    name = p.parent.name+"/"+p.stem
    diagnoses[name] = stages(d["子目标轨迹"])
    full[name] = {t["初态"]:dict(success=t["成功"],steps=t["动作步"]) for t in d["子目标轨迹"]}
data = read(base/"mixed-sft-holdout-stages-30/配对结果.json")["逐局"]
s,f = [{t["初态"]:t[col] for t in data} for col in ("初始SFT","冻结双关")]
assert list(f.values()) == read(base/"baseline-frozen-vla-180/runs/baseline/evaluation.json")["tasks"]["libero90_task_5"]["trials"]
w,m,z = [full[k+"/完整双关复测"] for k in ("中间检查点-1780","中间检查点-12353","动作选择诊断")]
swapped = full["初始VLA搭配最终Q/初始VLA搭配最终Q及编辑"]
pairs = {"预热到中途":paired(w,m),"中途到终点":paired(m,z),"终点换回原VLA":paired(z,swapped),
         "原双关复测到重训冻结":paired(z,f),"混合SFT复测到重训冻结":paired(s,f)}
both = pairs["混合SFT复测到重训冻结"]["共同成功"]
pairs["混合SFT复测到重训冻结"]["共同成功首次入屉平均步"] = [mean(x[i]["first_stage_steps"]["in"] for i in both) for x in (s,f)]
windows = read(base/"mixed-sft/windows.json")
assert len(windows)==8000
stats = dict(核验文件数=len(manifest["文件"]),SFT窗口={k:dict(总计=sum(t==k for t,e,j in windows),
           属于示范30至49=sum(t==k and int(e.split("_")[-1])>=30 for t,e,j in windows)) for k in ("MAIN","PUT","CLOSE")},
           训练={arm:{f"{a+1}–{b}":segment(values[a:b]) for a,b in ((0,10),(10,67),(67,180),(10,180))}
                 for arm,values in [("原双关",train),("冻结",freeze)]},诊断=diagnoses,配对=pairs)
metrics = read(here/"示范与成功局.json")
demos=[v for v in metrics if "示范" in v]
online=[v for v in metrics if "训练局" in v]
assert [v["步数"] for v in demos] == draw["示范长度"]
assert [v["训练局"] for v in online]==[j+1 for j,e in enumerate(train) if e["success"]]
assert all((v["步数"],v["初态"])==(train[v["训练局"]-1]["steps"],train[v["训练局"]-1]["init_id"]) for v in online)
exact=[v for v in online if v["本体最大误差"]<=1e-6 and v["完成"]==[[v["步数"],v["步数"]]]]
stats["复演"]=dict(成功局=len(online),逐步一致且同一步成功=len(exact),末步成功一致=sum(v["完成"]==[[v["步数"],v["步数"]]] for v in online),
               严格一致子集中曾入后失去=sum(len(v["入屉"])>1 for v in exact),
               严格一致子集中曾提前关屉=sum(v["关屉"][0][0]<v["入屉"][0][0] for v in exact),
               严格一致子集中入屉至成功中位步=median(v["步数"]-v["入屉"][0][0] for v in exact) if exact else None)
def quality(group):
    return dict(轨迹=len(group),平均步=mean(v["步数"] for v in group),
                夹爪符号切换分布=dict(sorted(Counter(len(v["夹爪符号切换步"]) for v in group).items())),
                夹爪切换多于两次=sum(len(v["夹爪符号切换步"])>2 for v in group),
                低位移五步窗占比=sum(len(v["低位移窗口起点"]) for v in group)/sum(v["步数"]-5 for v in group),
                末端路径长度均值=mean(v["末端路径长度"] for v in group),
                平移动作相邻差均值=mean(v["平移动作相邻差均值"] for v in group),
                五步边界和块内平均差=[mean(v["平移动作相邻差分块均值"][j] for v in group) for j in (0,1)])
stats["原始动作特征"]={k:quality(v) for k,v in [("示范",demos),("在线全部",online),("预热",online[:6]),
                  ("在线前67局的成功局",online[:27]),("在线68至180局的成功局",online[27:])]}
# 以实际抽样窗口为分母，夹爪切换从 1 起计，窗口最多含 9 对相邻真实动作。
features={}
start=0
for e in demos+online:
    if "训练局" in e:
        start=draw["示范总步数"]+train[e["训练局"]-1]["step"]-e["步数"]
    for t in range(e["步数"]):
        count=sum(t+1<j<=t+10 for j in e["夹爪符号切换步"])
        features[start+t]=(count>=2,t in e["低位移窗口起点"],len(e["夹爪符号切换步"])>2)
    start+=e["步数"]
def tally(xs):
    return dict(窗口数=len(xs),窗内至少两次夹爪换向=sum(features[i][0] for i in xs),
                起点后五步低位移=sum(features[i][1] for i in xs),来自多于两次夹爪换向局=sum(features[i][2] for i in xs))
stats["抽中窗口的动作特征"]={f"{a+1}–{b}":{name:tally([i for batch in exp[a:b] for i in batch if (i<draw["示范总步数"])==demo])
             for name,demo in [("示范",True),("在线",False)]} for a,b in ((0,130),(0,264),(264,743),(0,743))}
g = read(here/"夹爪与动作核查.json")
assert [v["动作散列"] for v in g if v["来源"]=="原双关"] == [v["动作散列"] for v in online]
assert all(t[k]==v[k] for t,v in zip(g,metrics) for k in ("步数","平移动作相邻差均值","夹爪符号切换步"))
assert [v["序号"] for v in g if v["来源"]=="冻结"] == [i for i,e in enumerate(freeze,1) if e["success"]]
stats["夹爪对照"]={}
for arm in ("示范","原双关","冻结"):
    a=[v for v in g if v["来源"]==arm]
    stats["夹爪对照"][arm]=dict(成功轨迹=len(a),指令换向多于两次=sum(len(v["夹爪符号切换步"])>2 for v in a),
       强换向多于两次=sum(v["强换向数"]>2 for v in a),
       指间距运动多于两段={k:sum(v["间距运动段数"][k]>2 for v in a) for k in ("5","10","15","20")},
       指令换向多于两次但十毫米运动不超过两段=sum(len(v["夹爪符号切换步"])>2 and v["间距运动段数"]["10"]<=2 for v in a),
       五步边界和块内平均差=[mean(v["平移动作相邻差分块均值"][j] for v in a) for j in (0,1)])
stats["温度"]=read(here/"温度.json")
assert len(stats["温度"])==14 and all(math.isclose(math.exp(v["温度对数"]),v["温度"]) for v in stats["温度"])
stats["本体最大误差"]=max(v["本体最大误差"] for v in online)
checkpoints=[read(p) for p in (base/"baseline-180/runs/baseline").glob("host-*.json")]
checkpoints.append(read(old/"原评估/中间检查点状态.json"))
stats["末批训练损失"]={str(v["updates"]):v["last_losses"]["actor_loss"] for v in sorted(checkpoints,key=lambda t:t["updates"])}
print(json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False))
