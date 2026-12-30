"""任务 1 U64 冻结分支。只读取 ON 组成功轨迹、核验窗口与原模型，不采集、不请求教师。"""
from pathlib import Path
from hashlib import sha256
import io, json, os, time, zipfile
import numpy as np

ARMS=("A","B","D","U")
JOB="__RSI_JOB_TEACHER__"
TEAM="__RSI_TEAM_TEACHER__"
SFT="654daa75ecf87cefef88bac3cc14864d66e8771a9357c8dc736cd5cbdfef8775"
PLAN="6e28c4b0847f681a9debaa7a70fc814e8cbbe9b8e37441828823ddf14137a799"
ONLINE="night1229demov2"
ONLINE_HASH="3b7d3750d35eb8306bf08c01584a59238a22e83fa7d4531b4e38d62a3f18c907"
ROOT=Path("/trisol/output/rsi-guide-single-1221/qstudy1229v2")
EVAL=(812701,812702)
IDS=tuple(range(20,50))
UPDATES=64
END=1798588800


def sha(x):
    return sha256(x).hexdigest()


def digest(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):h.update(chunk)
    return h.hexdigest()


def pack(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def read(path):
    return json.loads(path.read_bytes())


def getnp(raw):
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def validate_success(d,raw,arrays):
    assert d["mode"]=="train" and d["success"] and 0<=d["i"]<14 and d["n"]>=10
    assert d["n"]==len(d["rows"]) and d["rows"][-1]["reward"]==1
    assert all(bool(row["terminal"])==(j+1==d["n"]) for j,row in enumerate(d["rows"]))
    assert all(int(arrays[k])==d[k] for k in ("e","i","seed","version","n"))
    assert str(arrays["source"])==str(arrays["train_sha256"])==sha(raw)
    times=np.arange(0,d["n"]-9,5,dtype=np.int32)
    assert np.array_equal(arrays["t"],times)
    count=len(times)
    for name in ("image","wrist_image"):
        a=arrays[name]
        assert a.shape==(count,256,256,3) and a.dtype==np.uint8 and (a.max(axis=(1,2,3))>1).all()
    assert arrays["state"].shape==(count,8) and np.isfinite(arrays["state"]).all()
    assert arrays["actions"].shape==(count,10,7) and arrays["actions"].dtype==np.float32
    assert np.isfinite(arrays["actions"]).all() and np.abs(arrays["actions"]).max()<=1
    out={}
    for pos,t in enumerate(times.tolist()):
        w=d["rows"][t:t+10]
        assert np.array_equal(arrays["actions"][pos],np.asarray([v["action"] for v in w],np.float32))
        assert arrays["cmd"][pos].tolist()==[v["cmd"] for v in w]
        sig=d["start"] if not t else d["rows"][t-1]["state"]
        assert arrays["fingerprint"][pos]==sig
        key=f'{d["e"]:02d}-{t:03d}'
        out[key]=dict(e=d["e"],i=d["i"],t=t,version=d["version"],state_hash=sig,commands=arrays["cmd"][pos].tolist(),
            sample={k:arrays[k][pos] for k in ("image","wrist_image","state","actions")})
    return out


def load_input(src,seed):
    from dispatch import check_episode
    from rules import audit
    assert src.name==f"dyn{seed}on" and src.resolve()==src
    done=read(src/"done.json")
    assert done["state"]["updates"]==64
    assert digest(src/"verified.zip")==done["archive"] and digest(src/"weights.npz")==done["weights"]
    meta=read(src/"weights.json")
    p=meta["protocol"]
    assert p["checkpoint"]==SFT and p["weights"]==done["weights"] and p["seed"]==seed
    assert p["hindsight"] and p["update_budget"]==64 and p["decision_interval"]==10 and p["expert_end"]==6475
    assert p["plan"]==PLAN and p["spec"]==read(src/"spec.json") and p["spec"]["job"]==JOB and p["spec"]["team"]==TEAM
    assert digest(src/"manifest.json")==p["spec"]["manifest"]==ONLINE_HASH
    source_files=read(src/"manifest.json")
    assert all(digest(src/k)==v==source_files[k] for k,v in p["files"].items())
    counters=meta["marks"][-1]["counters"]
    assert counters["critic"]==1280 and counters["actor"]==counters["editor"]==64
    with zipfile.ZipFile(src/"verified.zip") as z:
        assert len(set(z.namelist()))==len(z.namelist())
        get=lambda name:json.loads(z.read(name))
        result=get("result.json")
        assert result["state"]==done["state"] and meta=={k:result[k] for k in ("marks","protocol")}
        assert len(result["updates"])==64 and len(result["after"])==120
        assert sha(z.read("samples.npz"))==p["samples"]
        aux=getnp(z.read("samples.npz"))
        assert sha(z.read("plan.json"))==PLAN
        pool={};accepted={};episodes={};expected=set()
        for e,m in enumerate(result["train"],1):
            raw=z.read(f"train-{e:02d}.json")
            d=json.loads(raw)
            check_episode(d)
            assert d["e"]==e and d["seed"]==seed+e and d["i"]==m["i"] and d["i"]<14 and d["version"]==m["version"]
            assert d["mode"]=="train" and d["success"]==m["success"]
            episodes[e]=d
            r=audit(d,get(f"answer-r{e:02d}.json")["review"],sha(raw))
            assert r["windows"]==get(f"audit-{e:02d}.json")["windows"]
            for w in r["windows"]:
                assert w["id"] not in accepted
                accepted[w["id"]]=w
            if d["success"] and d["n"]>=10:
                file=f"qsuccess-{e:02d}.npz"
                expected.add(file)
                pool.update(validate_success(d,raw,getnp(z.read(file))))
        assert expected=={f for f in z.namelist() if f.startswith("qsuccess-")}
        assert len(pool)>=2 and len(episodes)==done["state"]["completed_episodes"]
        assert len(accepted)==len(aux["ids"])>0 and set(accepted)==set(aux["ids"].tolist())
        sub={}
        for j,k in enumerate(aux["ids"].tolist()):
            w=accepted[k]
            tr=episodes[w["e"]]["rows"][w["start"]:w["last"]]
            assert np.array_equal(aux["actions"][j],np.asarray([row["action"] for row in tr],np.float32))
            sub[k]=dict(label=w["label"],sample={n:aux[n][j] for n in ("image","wrist_image","state","actions")})
        for ui,u in enumerate(result["updates"],1):
            assert ui==u["u"] and len(u["main"])==6 and all(0<=idx<6475 for idx in u["main"])
            assert len(u["ids"])==2 and u["aux_weight"]==.25 and u["prompts"]==[sub[k]["label"] for k in u["ids"]]
        reference=get("after-expo-812701-20.json")
        return done,meta,sub,pool,result["updates"],reference


def sampling(seed,pool,updates):
    # 先锁定采样再算 Q。每轮遍历所有合规起点后才允许重复。
    rng=np.random.default_rng([seed,4829])
    ids=sorted(pool)
    assert len(ids)>=2 and len(updates)==UPDATES
    choices=[]
    while len(choices)<UPDATES*2:choices.extend(rng.permutation(ids).tolist())
    rows=[]
    for j,u in enumerate(updates):
        online=choices[2*j:2*j+2]
        assert len(online)==2 and len(u["main"])==6 and len(u["ids"])==2
        rows.append(dict(main=list(u["main"]),aux=list(u["ids"]),online=online,
                        uniform=rng.random(2).tolist(),step=j+1))
    return rows


def gate(q):
    q=np.asarray(q,np.float64)
    assert q.shape==(5,) and np.isfinite(q).all()
    return bool(q[0]<np.mean(q[1:]))


def freeze_distribution(bank):
    accepted=[np.std(x["q"][1:]) for x in bank.values() if gate(x["q"])]
    # 零命中或完全同分仍须生成可审计的阴性记录。
    tau=float(np.median(accepted)) if accepted else 0.
    for rec in bank.values():
        q=np.asarray(rec["q"][1:],np.float64)
        p=q>=q.mean()
        logits=(q-q.max())/max(1e-12,tau)
        w=p*np.exp(logits)
        w/=w.sum()
        rec.update(gate=gate(rec["q"]),p=w.tolist(),effective=float(1./np.sum(w*w)),top=int(q.argmax()))
    return tau


def choose(arm,rec,f):
    assert arm in ARMS and 0<=f<1
    if arm in ("A","B") or not rec["gate"]:return None
    if arm=="U":return int(f*4)
    idx=int(np.searchsorted(np.cumsum(rec["p"]),f,side="right"))
    if idx==4:idx=max(i for i,w in enumerate(rec["p"]) if w>0)
    assert rec["p"][idx]>0
    return idx


def paired(results):
    # 同训练种子的同初态两次动作复测先取均值，独立单位仍为 30 个布局。
    assert {"A","B","D"}<=results.keys() and set(results)<=set(ARMS)
    first=results["A"]
    shared=("source_weights","source_archive","seed","recipe_hash","plan_hash","bank_hash","updates","optimizer_initial")
    assert all(all(r[k]==first[k] for k in shared) for r in results.values())
    assert all(r["arm"]==a and len(r["test"])==120 for a,r in results.items())
    out={}
    for mode in ("vla","expo"):
        rows={}
        for arm,r in results.items():
            m={(d["i"],d["seed"]):d for d in r["test"] if d["mode"]==mode}
            assert set(m)=={(i,s) for i in IDS for s in EVAL} and len(m)==60
            assert all(d["calls"]==0 and d["version"]==64 for d in m.values())
            rows[arm]=m
        for key in rows["A"]:
            ref=rows["A"][key]
            assert all(m[key]["start"]==ref["start"] for m in rows.values())
            keys={}
            for m in rows.values():
                for pos,rng in enumerate(m[key]["keys"]):assert keys.setdefault(pos,rng)==rng
        stats={a:sum(int(x["success"]) for x in m.values()) for a,m in rows.items()}
        pairs={}
        for a,b in [("B","A"),("D","B"),("D","A"),("U","B"),("D","U")]:
            if a not in rows or b not in rows:continue
            diff=np.array([[int(rows[a][i,s]["success"])-int(rows[b][i,s]["success"]) for s in EVAL] for i in IDS])
            rng=np.random.default_rng(41377)
            draws=rng.choice(diff.mean(axis=1),size=(20000,30),replace=True).mean(axis=1)
            pairs[a+"-"+b]=dict(gains=int((diff>0).sum()),losses=int((diff<0).sum()),delta_pp=float(diff.mean()*100),
                                 layout_ci_pp=np.round(np.quantile(draws,[.025,.975])*100,2).tolist())
        out[mode]=dict(success=stats,pairs=pairs)
    info={k:first[k] for k in ("train_windows","aux_windows","train_successes","train_layouts","gate_exposures","unique_eligible","unique_sampled") if k in first}
    return dict(training_seed=first["seed"],episodes_per_arm_mode=60,layouts=30,action_seeds=list(EVAL),scores=out,data=info)
