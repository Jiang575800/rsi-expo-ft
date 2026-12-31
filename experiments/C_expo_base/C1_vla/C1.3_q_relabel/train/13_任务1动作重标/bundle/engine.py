"""从 U64 的同一快照创建独立离线分支，固定 Q、编码器、筛选器、编辑器和温度。"""
from dataclasses import replace
from pathlib import Path
import hashlib, json, os, time, zipfile
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict
import optax
from openpi.training import sharding
from expo_ft.agents.alg.expo_ft import batch_encode
from expo_ft.agents.alg.batch_utils import extract_critic_fields
from expo_ft.data.replay_buffer import _critic_key_to_storage
from expo_ft.libero_driver import encode_aux_batch
from run1 import D,SEED,spec,write
from cycle import MENU,episode,metrics
from optimize import fingerprints,tensors
from study import *

ARM=spec["arm"]
SOURCE=ROOT.parent/ONLINE/f"dyn{SEED}on"
assert D==ROOT/f"q{SEED}{ARM.lower()}" and ARM in ARMS


def guard(margin=50):
    if time.time()>=END-margin or any((p/"STOP").exists() for p in (D,ROOT,SOURCE.parent,SOURCE)):
        raise InterruptedError("停止条件成立，仅保留已写结果")


def save_npz(path,**items):
    temp=path.with_suffix(".pending")
    with temp.open("xb") as f:np.savez(f,**items)
    with np.load(temp,allow_pickle=False) as data:
        assert len(items)==len(data.files) and all(data[k].tobytes()==v.tobytes() for k,v in items.items())
    assert not path.exists()
    temp.rename(path)


def tree_hash(tree):
    h=hashlib.sha256()
    for path,x in jax.tree_util.tree_leaves_with_path(tree):
        a=np.asarray(x)
        h.update(pack((jax.tree_util.keystr(path),str(a.dtype),a.shape)))
        h.update(a.tobytes())
    return h.hexdigest()


def restore(template,meta):
    # 线上未导出优化器。三组从同一套新优化器及第 0 步学习率开始，绝不作为原在线断点接续。
    initial=template.cache_infer_params()
    assert fingerprints(initial)==meta["marks"][0]["params"]
    state=template.actor_train_state
    assert int(state.step)==0 and state.ema_decay is None
    props={"critic":"critic","target":"target_critic","encoder":"batch_encoder","editor":"edit_actor",
           "temperature":"temp","noise_q":"filter_critic"}
    stamp=meta["marks"][-1]["params"]
    updates={}
    with np.load(SOURCE/"weights.npz",allow_pickle=False) as z:
        assert set(z.files)=={group+"/"+name for group,vals in stamp.items() for name in vals}
        def lookup(group,path,x):
            name=jax.tree_util.keystr(path)
            y=z[group+"/"+name]
            assert sha(y.tobytes())==stamp[group][name]
            if y.dtype==np.dtype('V2') and x.dtype==jnp.bfloat16:y=y.view(jnp.bfloat16)
            assert y.shape==x.shape and y.dtype==x.dtype and np.isfinite(y).all()
            return jax.device_put(y,x.sharding)
        for g,attr in props.items():
            module=getattr(template,attr)
            tree=jax.tree_util.tree_map_with_path(lambda path,x:lookup(g,path,x),module.params)
            updates[attr]=replace(module,params=tree)
        lora=flatten_dict(state.params.filter(template.actor.train_config.trainable_filter).to_pure_dict(),sep="/")
        assert len(lora)==20 and all("lora" in k for k in lora)
        delta=jax.tree_util.tree_map_with_path(lambda path,x:lookup("vla",path,x),lora)
        new_params=jax.tree.map(lambda x:x,state.params)
        new_params.replace_by_pure_dict(unflatten_dict(delta,sep="/"))
        updates["actor_train_state"]=replace(state,params=new_params)
    model=template.replace(**updates).cache_infer_params()
    assert fingerprints(model)==stamp
    return model


def calibrate(a,task,reference):
    guard(100)
    d,_=episode(a,task,20,0,"expo",812701,None)
    assert d["version"]==0 and reference["version"]==64
    equality={k:d[k]==reference[k] for k in d if k!="version"}
    write(D/"calibration.json",dict(复核=equality,复演步数=d["n"],源模型更新=64,离线已更新=0,教师调用=len(d["decisions"])))
    assert all(v for k,v in equality.items() if k!="blocks"),"源模型复演轨迹不符"
    assert all(all(b[k]==c[k] for k in ("idx","key","cmd","t")) for b,c in zip(d["blocks"],reference["blocks"],strict=True))
    print("同模型复演逐步核验通过",equality,flush=True)


def make_bank(a,buffer,pool,plan):
    # 每个抽到的不同成功起点只算一次。候选完整十步在裁剪之后按真实回放规范归一化。
    actor=a.actor
    assert a.num_qs==10 and a.num_min_qs==2 and a.replan_steps==5 and a.action_dim==7
    cache=a._infer_cache
    qfn=a.target_critic.apply_fn
    @jax.jit
    def predict(params,x,act,st):
        return qfn({"params":params},x,act,p=st,sample_num=10)
    bank={};arrays={}
    rootkey=jax.random.PRNGKey(120000+SEED)
    for key in sorted(set(k for row in plan for k in row["online"])):
        guard()
        window=pool[key]
        sample=window["sample"]
        obs={k:v.copy() for k,v in sample.items() if k!="actions"}
        obs["prompt"]=MENU["MAIN"]
        x=actor.process_raw_inputs(obs.copy(),a.action_dim,a.resize_size)
        x=extract_critic_fields(x,actor.model_config.action_dim,a.state_dim,a.critic_camera_keys)
        rng=jax.random.fold_in(jax.random.fold_in(rootkey,window["e"]),window["t"])
        candidate,_=actor.sample_actions(x,cache["actor_train_state"],rng,train=False,num_samples=4)
        raw=np.asarray(actor.process_transformed_outputs(candidate),np.float32).reshape(4,10,7)
        assert np.isfinite(raw).all()
        clipped=np.clip(raw,-1,1)
        actions=[]
        for values in (sample["actions"],*clipped):
            data=buffer._preprocess_single_transition(dict(obs,actions=values.copy(),rewards=0.,masks=1.,dones=False))
            action=np.asarray(data["actions"][:,:7],np.float32)
            assert action.shape==(10,7) and np.isfinite(action).all()
            np.testing.assert_allclose(np.asarray(data["state"])[:a.state_dim],np.asarray(x["critic_states"])[0],rtol=0,atol=3e-6)
            actions.append(action)
        normalized=np.stack(actions)
        enc=batch_encode(a.batch_encoder.apply_fn,cache["batch_encoder_params"],x["critic_obs"][:1],stop_gradient=True)
        st=x["critic_states"]
        if a.critic_task_count:
            from expo_ft.agents.alg.expo_ft import task_features
            st=jnp.concatenate([st,jnp.asarray(task_features(0,a.critic_task_count)).reshape(1,-1)],axis=-1)
        heads=np.asarray(predict(cache["target_critic_params"],jnp.repeat(enc,5,axis=0),
                                 jnp.asarray(normalized[:,:5].reshape(5,35)),jnp.repeat(st,5,axis=0)))
        assert heads.shape==(10,5) and np.isfinite(heads).all(),heads.shape
        q=heads[[9,1]].min(axis=0).astype(float)
        rec={k:v for k,v in window.items() if k!="sample"}
        rec.update(q=q.tolist(),heads=heads.tolist(),rng=np.asarray(rng).tolist(),normalized_sha=sha(normalized.tobytes()),
                   clipped=int(np.sum(raw!=clipped)),raw_sha=sha(raw.tobytes()))
        bank[key]=rec
        arrays[key]=normalized
        if len(bank)%16==0:print("冻结评分器已核验",len(bank),flush=True)
    tau=freeze_distribution(bank)
    save_npz(D/"normalized.npz",**arrays)
    write(D/"bank.json",dict(source_step=64,heads=[9,1],scored_steps=5,temperature=tau,rows=bank))
    return bank,arrays


def schedule(plan,bank):
    rows=[]
    for row in plan:
        pair=[choose(ARM,bank[k],f) for k,f in zip(row["online"],row["uniform"],strict=True)]
        assert len(pair)==2
        rows.append(dict(row,chosen=pair))
    hit=sum(bank[k]["gate"] for row in rows for k in row["online"])
    changed=sum(x is not None for row in rows for x in row["chosen"])
    assert changed==(hit if ARM in ("D","U") else 0)
    write(D/"draws.json",dict(rows=rows,gate_exposures=hit,replaced_steps=changed*5,online_steps=1280 if ARM!="A" else 0))
    return rows,hit


def inputs(a,buffer,sub,pool,arrays,row):
    # 主令和子令沿用 U64 相同抽样清单。只退火在线槽会混淆预算，所以另行累加等权损失。
    ds=buffer.dataset_dict
    ids=np.asarray(row["main"],np.int32)
    assert len(ids)==6 and np.all((ids>=0)&(ids<6475))
    image={};mask={}
    for name in buffer._gather_camera_keys:
        storage=_critic_key_to_storage(name)
        image[name]=ds[storage][ids].astype(np.float32)/255.*2.-1.
        mask[name]=ds[storage+"_mask"][ids]
    main=dict(image=image,image_mask=mask,full_actions=ds["actions"][ids,:,:7],
              **{k:ds[k][ids] for k in ("state","tokenized_prompt","tokenized_prompt_mask")})
    def encode(items):
        return encode_aux_batch([{**{k:v.copy() for k,v in it["sample"].items()},"prompt":MENU[it.get("label","MAIN")]} for it in items],
                                a.actor.input_transforms,a.actor.input_model_transforms,7)
    aux=encode([sub[key] for key in row["aux"]])
    online=encode([pool[key] for key in row["online"]])
    original=np.stack([arrays[key][0] for key in row["online"]])
    np.testing.assert_allclose(original,online["full_actions"],rtol=0,atol=2e-6)
    candidate=np.stack([arrays[key][0 if idx is None else idx+1] for key,idx in zip(row["online"],row["chosen"],strict=True)])
    active=np.asarray([v is not None for v in row["chosen"]],np.float32)
    seed=jax.random.fold_in(jax.random.PRNGKey(320000+SEED),row["step"])
    def batch(items,idx):
        items=jax.device_put(items,a.data_sharding)
        items["image"]=a.data_augmentation_fn(jax.random.fold_in(seed,idx),items["image"])
        return a.actor.prepare_batch_for_actor(items)
    return (seed,batch(main,1),batch(aux,2),batch(online,3),a.actor._pad_actions(jnp.asarray(candidate)),jnp.asarray(active))


def compile_fit(actor):
    cfg=actor.train_config
    assert cfg.ema_decay is None and "lora" in actor.model_config.paligemma_variant
    diff=nnx.DiffState(0,cfg.trainable_filter)
    def step(state,key,main,aux,online,proposed,selected,gain):
        model=nnx.merge(state.model_def,state.params)
        model.train()
        train_rng=jax.random.fold_in(key,state.step)
        def objective(m):
            base=jnp.mean(m.compute_loss(train_rng,*main,train=True))
            auxiliary=jnp.mean(m.compute_loss(jax.random.fold_in(train_rng,1),*aux,train=True))
            # 同一观测、同一键、同一维度，两个独立十步上下文。只改前五项直接监督。
            k=jax.random.fold_in(train_rng,2)
            real=m.compute_loss(k,*online,train=True)
            alt=m.compute_loss(k,online[0],proposed,train=True)
            assert real.shape==alt.shape==(2,10)
            mask=(jnp.arange(10)[None,:]<5)&(selected[:,None]>0)
            online_loss=jnp.mean(jnp.where(mask,alt,real))
            return base+.25*auxiliary+gain*online_loss,(base,auxiliary,online_loss,jnp.max(jnp.abs(alt-real)*(1-selected[:,None])))
        (total,(base,auxiliary,raw,identity)),g=nnx.value_and_grad(objective,argnums=diff,has_aux=True)(model)
        trainable=state.params.filter(cfg.trainable_filter)
        updates,opt=state.tx.update(g,state.opt_state,trainable)
        nnx.update(model,optax.apply_updates(trainable,updates))
        next_state=replace(state,step=state.step+1,params=nnx.state(model),opt_state=opt)
        return next_state,dict(main=base,aux=auxiliary,online=raw,total=total,lr=cfg.lr_schedule.create()(state.step),
                               identity=identity,grad_norm=optax.global_norm(g))
    return jax.jit(step,out_shardings=(actor.train_state_sharding,actor.replicated_sharding))


def run(template,proc,task,protocol):
    guard()
    start=time.time()
    done,meta,sub,pool,updates,reference=load_input(SOURCE,SEED)
    for k in ("checkpoint","code","demo","driver","expert_end","raw_manifest","plan"):
        assert meta["protocol"][k]==protocol[k]
    print("已核对 U64 来源和可用窗口",SEED,ARM,len(sub),len(pool),flush=True)
    model=restore(template,meta)
    opthash=tree_hash(model.actor_train_state.opt_state)
    initial=fingerprints(model)
    calibrate(model,task,reference)
    plan=sampling(SEED,pool,updates)
    write(D/"schedule.json",plan)
    bank,arrays=make_bank(model,proc.replay_buffer,pool,plan)
    assert fingerprints(model)==initial
    rows,hit=schedule(plan,bank)
    print("冻结候选库完成",len(bank),"门控曝光",hit,flush=True)
    common=dict(seed=SEED,source_weights=done["weights"],source_archive=done["archive"],
                recipe_hash=spec["manifest"],optimizer_initial=opthash,plan_hash=digest(D/"schedule.json"),
                bank_hash=digest(D/"bank.json"),train_windows=len(pool),aux_windows=len(sub),
                train_successes=len({w['e'] for w in pool.values()}),train_layouts=len({w['i'] for w in pool.values()}),
                unique_sampled=len(bank),unique_eligible=sum(x["gate"] for x in bank.values()),
                gate_exposures=hit,replacement_steps=hit*5 if ARM in ("D","U") else 0,
                arm=ARM,online_weight=0.0 if ARM=="A" else .25,aux_weight=.25,initial_step=64)
    write(D/"inputs.json",common)
    gain=jnp.asarray(common["online_weight"],dtype=jnp.float32)
    actor=model.actor
    state=model.actor_train_state
    fit=compile_fit(actor)
    for row in rows:
        guard()
        t0=time.time()
        features=inputs(model,proc.replay_buffer,sub,pool,arrays,row)
        with sharding.set_mesh(actor.mesh):
            state,obj=fit(state,*features,gain)
        metrics_now={k:float(v) for k,v in jax.device_get(obj).items()}
        assert int(state.step)==row["step"] and np.isfinite(list(metrics_now.values())).all()
        assert metrics_now["identity"]<=3e-5 and metrics_now["grad_norm"]>0,metrics_now
        assert np.isclose(metrics_now["total"],metrics_now["main"]+.25*metrics_now["aux"]+common["online_weight"]*metrics_now["online"],rtol=3e-5)
        write(D/f'offline-{row["step"]:02d}.json',dict(step=int(state.step),seconds=time.time()-t0,**metrics_now))
        print("离线更新",row["step"],metrics_now,time.time()-t0,flush=True)
    model=model.replace(actor_train_state=state).cache_infer_params()
    final=fingerprints(model)
    assert all(final[k]==initial[k] for k in final if k!="vla") and final["vla"]!=initial["vla"]
    vla={k:np.asarray(x) for k,x in tensors(model)["vla"].items()}
    save_npz(D/"lora.npz",**vla)
    common.update(updates=64,lora=digest(D/"lora.npz"),prep_training_seconds=time.time()-start)
    write(D/"trained.json",dict(common,params=final))
    print("仅改变 LoRA，开始撤教师终测",flush=True)
    tests=[]
    # 两种模式在同一布局和动作种子下交错完成，便于早间逐对核验。
    for seed in EVAL:
        for i in IDS:
            for mode in ("expo","vla"):
                guard()
                d,_=episode(model,task,i,0,mode,seed,None)
                assert d["mode"]==mode and d["i"]==i and d["seed"]==seed and d["e"]==0 and d["version"]==64
                assert not d["decisions"] and all(x["cmd"]=="MAIN" for x in d["rows"])
                assert all(len(b["scores"])==(16 if mode=="expo" else 0) for b in d["blocks"])
                m=metrics(d)
                m["keys"]=[b["key"] for b in d["blocks"]]
                write(D/f"eval-{mode}-{seed}-{i}.json",d)
                tests.append(m)
                print("撤教师",len(tests),mode,seed,i,m["success"],flush=True)
    assert len(tests)==120 and fingerprints(model)==final
    write(D/"result.json",dict(common,test=tests,seconds=time.time()-start))
    with zipfile.ZipFile(D/"verified.part","x",compression=zipfile.ZIP_DEFLATED) as z:
        for pattern in ("*.json","normalized.npz"):
            for p in sorted(D.glob(pattern)):z.write(p,p.name)
    (D/"verified.part").rename(D/"verified.zip")
    score={mode:sum(x["success"] for x in tests if x["mode"]==mode) for mode in ("expo","vla")}
    write(D/"done.json",dict(archive=digest(D/"verified.zip"),lora=common["lora"],score=score,finished=time.time(),updates=64,tests=120))
    print("离线配对分支完成",ARM,score,flush=True)
