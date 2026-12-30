"""任务 1。单卡完整 EXPO 和本地视觉教师按观测交互，轮末再学习。"""

from run1 import SEED, DEADLINE, spec, ON, BUDGET, D, write, waitfile, sha, u
from contextlib import closing
from dispatch import next_command, check_episode, MENU_IDS
from pathlib import Path
import os, sys, io, json, zipfile, time, traceback
import numpy as np
from PIL import Image
import jax
import task1_zero_api as base
from expo_ft.libero_driver import settle_v4_episode


def read(p):
    return json.loads(p.read_bytes())


MENU = read(D / "plan.json")["menu"]
CASES = [12, 8, 5, 6, 9, 1, 2, 3, 4, 7, 10, 11, 0, 13, 8, 9, 5, 6]
CASES=(CASES[:14]*3)
TEST=list(range(20,50))
assert len(CASES)==42 and set(CASES)==set(range(14))
assert (
    MENU["MAIN"] == base.MAIN
    and MENU["PUT"] == base.PUT
    and MENU["CLOSE"] == "close the top drawer of the cabinet"
)
assert [read(D / "plan.json")["plan"][k] for k in ("action", "first", "second")] == [
    "accept",
    "CLOSE",
    "PUT",
]


def frame(obs):
    im = Image.fromarray(np.concatenate([obs["image"], obs["wrist_image"]], axis=1))
    assert im.size == (512, 256)
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=95, subsampling=0)
    return b.getvalue()


def send(name, meta, data):
    dest = D / (name + ".zip")
    temp = dest.with_suffix(".part")
    with zipfile.ZipFile(temp, "w") as z:
        for k, b in [
            (
                "meta.json",
                json.dumps(meta, sort_keys=True, ensure_ascii=False).encode(),
            ),
            *data.items(),
        ]:
            z.writestr(zipfile.ZipInfo(k), b)
    if dest.exists():
        assert sha(dest) == sha(temp), name
    else:
        temp.replace(dest)
    return sha(dest)


def ask(e, t, obs, frames, active):
    name = f"g{e:02d}-{t}"
    meta = dict(
        ep=e,
        t=t,
        plan=sha(D / "plan.json"),
        state=np.asarray(obs["state"]).tolist(),
        active=active,
    )
    token = send(
        name, meta, {f"{e}-{k}.jpg": frames[k] for k in sorted({0, t - 10, *range(t - 4, t + 1)})}
    )
    print("等待在线教师", name, time.time(), flush=True)
    p = D / ("answer-" + name + ".json")
    waitfile(p)
    ans = read(p)
    assert (
        ans["input"] == token
        and ans["ep"] == e
        and ans["t"] == t
        and ans["active"] == active and ans["choice"] in MENU_IDS
        and ans["threads"]
    )
    print("在线选令", e, t, ans["choice"], flush=True)
    return ans


def teacher_off(a, task, phase):
    out = []
    for k in ("vla", "expo"):
        for key in (812701, 812702):
            for i in TEST:
                d, _ = episode(a, task, i, 0, k, key, None)
                write(D / f"{phase}-{k}-{key}-{i}.json", d)
                m = metrics(d)
                out.append(m)
                print(phase,k,key,i,m["success"],m["n"],flush=True)
    return out


def metrics(d):
    return {
        **{
            k: d[k]
            for k in (
                "e",
                "i",
                "mode",
                "n",
                "success",
                "start",
                "seed",
                "version",
            )
        },
        "closed": d["rows"][-1]["closed"],
        "placed": d["rows"][-1]["placed"],
        "ever_closed": any(x["closed"] for x in d["rows"]),
        "ever_placed": any(x["placed"] for x in d["rows"]),
        "edited": sum(x["idx"] >= 8 for x in d["blocks"]),
        "blocks": len(d["blocks"]),
        "calls": len(d["decisions"]),
        "close_steps": sum(x["cmd"] == "CLOSE" for x in d["rows"]),
        "switches": sum(a["active"] != a["choice"] for a in d["decisions"]),
        "put_steps": sum(x["cmd"] == "PUT" for x in d["rows"]),
    }


def episode(a, task, i, e, mode, seed, proc):
    train = mode == "train"
    assert train == (proc is not None) and (
        i in (task.train_init_ids if train else TEST)
    )
    policy = a
    rows = []
    blocks = []
    decisions = []
    frames = {}
    raw = []
    cmd = "MAIN"
    if train:
        proc.on_episode_start()
    with closing(u.Factory(task, "train" if train else "test")()) as env:
        obs = env.reset(init_id=i)
        sense = base.Sensors(env)
        start = base.fingerprint(env, obs)
        origin = sense.read(obs)
        if train:
            frames[0] = frame(obs)
        for t in range(0, 250, 5):
            if (D / "STOP").exists() or (time.time()>=DEADLINE and train):
                raise RuntimeError("已暂停")
            cmd = next_command(train, t, cmd,
                lambda tick, active: ask(e, tick, obs, frames, active), decisions)
            key = jax.random.fold_in(base.initial_key(seed, i), t)
            plan, policy, info = policy.replace(rng=key).sample_actions(
                {**obs, "prompt": MENU[cmd], "rsi_task_id": 0},
                only_base_actions=mode == "vla",
            )
            idx = info.get("selected", 0)
            scores = info.get("scores", [])
            if mode != "vla":
                assert (
                    len(scores) == 16
                    and int(np.argmax(scores)) == idx
                    and np.isfinite(scores).all()
                )
            blocks.append(dict(t=t, idx=idx, scores=scores, key=key.tolist(), cmd=cmd))
            for action in np.asarray(plan)[:5]:
                act = np.clip(action, -1, 1).astype(np.float32)
                assert act.shape == (7,) and np.isfinite(act).all()
                if train:
                    raw.append(
                        {
                            k: np.array(obs[k], copy=True)
                            for k in ("state", "image", "wrist_image")
                        }
                    )
                prev = obs
                obs, r, done, timeout = env.step(act)
                n = len(rows) + 1
                sensors = sense.read(obs)
                assert bool(done) == bool(
                    sensors["closed"] and sensors["placed"]
                ) and bool(timeout) == (n == 250 and not done)
                assert float(r) == float(done), (n, r, done)
                rows.append(
                    dict(
                        step=n,
                        action=act.tolist(),
                        reward=float(r),
                        cmd=cmd,
                        terminal=bool(done or timeout),
                        state=base.fingerprint(env, obs),
                        **sensors,
                    )
                )
                if train:
                    proc.insert_transition(
                        dict(
                            observations={
                                **prev,
                                "rsi_task_id": 0,
                                "prompt": MENU["MAIN"],
                            },
                            actions=act,
                            rewards=float(r),
                            dones=bool(done or timeout),
                            masks=float(not (done or timeout)),
                            is_hil=False,
                        )
                    )
                    if n % 5 == 0 or n % 10 >= 6 or done:
                        frames[n] = frame(obs)
                if done or timeout:
                    break
            if done or timeout:
                break
    assert done or timeout
    d = dict(
        e=e,
        i=i,
        seed=seed,
        mode=mode,
        start=start,
        origin=origin,
        version=int(a.actor_train_state.step),
        n=n,
        success=bool(done),
        decisions=decisions,
        rows=rows,
        blocks=blocks,
        main=MENU["MAIN"],
    )
    check_episode(d)
    if train:
        proc.on_episode_done(d["success"])
        path = D / f"train-{e:02d}.json"
        write(path, d)
        if ON: preserve_success(d,raw,path)
        if not ON:
            return d, []
        source = sha(path)
        send(
            f"r{e:02d}",
            {e: dict(n=n, source=source)},
            {f"{e}-{j}.jpg": b for j, b in frames.items() if j % 5 == 0 or j == n},
        )
        print("已采集", metrics(d), time.time(), flush=True)
    else:
        assert not decisions and all(v["cmd"] == "MAIN" for v in rows)
    return d, raw


def run(a, proc, task, f, protocol):
    print("开始撤教师初评", flush=True)
    a = a.cache_infer_params()
    before = teacher_off(a, task, "before") if ON and SEED!=621 else []
    write(D / "before.json", before)
    state = dict(
        updates=0,
        completed_episodes=0,
        warmup_steps=0,
        eligible_steps=0,
        update_remainder=0,
        online_successes=0,
    )
    data = []
    train = []
    learner = None
    for e, i in enumerate(CASES, 1):
        assert not (D / "STOP").exists()
        d, raw = episode(a, task, i, e, "train", SEED + e, proc)
        data.append((d,raw))
        print("在线采集",e,d["version"],d["success"],d["n"],flush=True)
        train.append(metrics(d))
        count = settle_v4_episode(
            state, dict(complete=True, steps=d["n"], success=d["success"]), 10, 40
        )
        if not count:
            continue
        if learner is None:
            waitfile(D / "optimize.py")
            from optimize import Learner

            learner = Learner(a, proc, protocol)
        for x, obs in data:
            e0 = x["e"]
            response = D / f"answer-r{e0:02d}.json"
            if ON: waitfile(response)
            learner.add(x, obs, read(response) if ON else None)
        data.clear()
        del raw, obs
        state["uncapped_last_count"]=count
        count=min(count,BUDGET-state["updates"])
        a = learner.fit(a, count, e)
        state["updates"] += count
        assert state["updates"] == int(a.actor_train_state.step)
        if state["updates"] == BUDGET:
            break
    assert state["updates"]==BUDGET and any(x["version"]>0 for x in train)
    assert bool(learner.used)==ON and (not ON or any(w["e"]>11 for w in learner.windows.values()))
    assert not set(TEST).intersection(CASES)
    write(D/"trained.json",dict(episodes=e,updates=BUDGET,labels=len(learner.windows),used=learner.used,steps=state,versions=[x["version"] for x in train]))
    learner.export(a)
    after = teacher_off(a, task, "after")
    assert len(after)==120 and len(before)==(120 if ON and SEED!=621 else 0)
    assert all(x["calls"]==x["put_steps"]==x["close_steps"]==0 and x["version"]==BUDGET for x in after)
    assert {(x['mode'],x['seed'],x['i'],x['start']) for x in before} <= {(x['mode'],x['seed'],x['i'],x['start']) for x in after}
    learner.finish(a, train, state, before, after)
    # 主终测封存后，只在空档补测独立随机键，保留每局轨迹。与主比较分开。
    extra=[]
    for extra_seed in range(812703,812903):
        for i in TEST:
            for mode in ("expo","vla"):
                if time.time()>=DEADLINE-24 or any((D/n).exists() for n in ("NEXT","STOP")):
                    write(D/"extra-end.json",dict(count=len(extra),at=time.time()))
                    return
                d,_=episode(a,task,i,0,mode,extra_seed,None)
                m=metrics(d)
                assert not m["calls"] and m["version"]==BUDGET and not m["put_steps"] and not m["close_steps"]
                write(D/f"extra-{mode}-{extra_seed}-{i}.json",d)
                extra.append(m)
                with (D/"extra.jsonl").open("a") as fp:
                    print(json.dumps(m,sort_keys=True),file=fp)
                print("独立补测",len(extra),mode,extra_seed,i,m["success"],flush=True)

"""保留真实成功局的整窗监督材料，仅读取在线轨迹，后续统一在 U64 分支使用。"""
import numpy as np,hashlib
def preserve_success(d,raw,path):
    n=d['n']
    if not d['success'] or n<10:return
    assert n==len(raw)==len(d['rows']) and d['mode']=='train'
    ticks=np.arange(0,n-9,5,dtype=np.int32)
    assert ticks.size and int(ticks[-1])+10<=n
    data={k:np.stack([raw[int(t)][k] for t in ticks]) for k in ('state','image','wrist_image')}
    source=hashlib.sha256(path.read_bytes()).hexdigest()
    windows=[d['rows'][int(t):int(t)+10] for t in ticks]
    data.update(t=ticks,source=np.asarray(source),train_sha256=np.asarray(source),
                cmd=np.asarray([[s['cmd'] for s in w] for w in windows],dtype='<U5'),
                actions=np.asarray([[s['action'] for s in w] for w in windows],dtype=np.float32),
                fingerprint=np.asarray([d['start'] if t==0 else d['rows'][int(t)-1]['state'] for t in ticks],dtype='<U64'),
                **{k:np.asarray(d[k],dtype=np.int64) for k in ('e','i','seed','version','n')})
    for k in ('image','wrist_image'):
        assert data[k].shape==(len(ticks),256,256,3) and data[k].dtype==np.uint8
    assert data['state'].shape==(len(ticks),8) and np.isfinite(data['state']).all()
    assert data['actions'].shape==(len(ticks),10,7) and np.isfinite(data['actions']).all()
    assert data['cmd'].shape==(len(ticks),10) and set(data['cmd'].ravel())<={'MAIN','PUT','CLOSE'}
    target=path.parent/f"qsuccess-{d['e']:02d}.npz"
    part=target.with_suffix('.part')
    assert not target.exists()
    with part.open('xb') as f:np.savez_compressed(f,**data)
    with np.load(part,allow_pickle=False) as z:
        assert set(z.files)==set(data)
        for k,v in data.items():assert v.dtype==z[k].dtype and np.array_equal(z[k],v)
    part.rename(target)
    print("成功局原始观测已复核",d['e'],len(ticks),source,target.stat().st_size,flush=True)
