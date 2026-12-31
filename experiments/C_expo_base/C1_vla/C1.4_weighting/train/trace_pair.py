"""成功池严格起点重标。训练标签、增强和监督预算均独立于真实环境转移。"""

import copy
import dataclasses
import functools
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "rsi-task5-q72-1217"
ARMS = ("B", "BP", "M", "T", "U", "D", "E10", "CHECK")
SEEDS = (742, 842, 942)
NROW, H, C, DIM, DEMO = 65, 10, 5, 7, 5399


def check(x, s):
    if not x:
        raise ValueError(s)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def choose(w, seed, step, i):
    # U 将 D 的概率（含零权重）均匀重排。两臂共用同一分位随机数。
    def rng(purpose):
        h = hashlib.sha256(f"FORCE-v1/{seed}/{step}/{i}/{purpose}".encode()).digest()
        return np.random.default_rng(int.from_bytes(h[:16], "little"))

    u = rng("draw").random()
    perm = rng("permute").permutation(4)

    def sample(p):
        return int(np.searchsorted(np.cumsum(p) / np.sum(p), u, side="right"))

    return sample(w), sample(w[perm]), float(u), perm.tolist()


def verify_bank(bank, manifest, draws, split):
    """核对每条缓存只对应本局同起点的真实前五步。"""
    episodes = dict(
        zip(split["train_online"], split["ranges"]["train_online"], strict=True)
    )
    tau = float(manifest["tau"])
    check(0 < tau < np.inf, "温度异常")
    indexed = {v["row"]: v for v in manifest["blocks"]}
    check(
        len(indexed) == len(manifest["blocks"]) == len(bank) == 1295
        and indexed.keys() == bank.keys(),
        "边界集合有误",
    )
    chosen = set(map(int, draws[:130].ravel()))
    std = []
    for row, c in bank.items():
        m = indexed[row]
        lo, hi = episodes[m["episode"]]
        check(
            lo + m["start"] == row
            and m["start"] >= 0
            and row in chosen and m["exposure"] == int((draws[:130] == row).sum())
            and row + C <= hi,
            "起点、阶段或终局不符",
        )
        q = np.array([m["q"], *m["ref_q"]], dtype=float)
        np.testing.assert_allclose(c["q"], q, rtol=0, atol=1e-7)
        means = q[1:].mean()
        gate = bool(q[0] < means)
        top = int(q[1:].argmax())
        check(
            gate == c["gate"] == m["gate"] and top == c["top"] == m["top"],
            "门控或候选次序改变",
        )
        if gate:
            raw = np.exp((q[1:] - q[1:].max()) / tau) * (q[1:] >= means)
            w = raw / raw.sum()
            for p in (m["weights"], c["weights"]):
                np.testing.assert_allclose(w, p, rtol=1e-7, atol=1e-9)
            if row in chosen and m["start"] % C == 0:
                std.append(q[1:].std())
        arr = np.asarray(c["normalized"])
        check(
            arr.shape == (4, H, DIM) and np.isfinite(arr).all(),
            "候选必须为独立完整十步",
        )
    check(
        len(std) == 137 and abs(np.median(std) - tau) < 1e-9, "温度使用了非登记训练状态"
    )


def verify_replay(bank, replay):
    """比对 VLA 输入、主体状态和实际监督，拒绝静默降精度。"""
    ds = replay.dataset_dict
    for row, c in bank.items():
        state = np.asarray(ds["state"][row], dtype=np.float32)
        np.testing.assert_allclose(state, c["state"], atol=2e-6, rtol=0)
        np.testing.assert_allclose(
            ds["actions"][row, :C, :DIM], c["recorded"], atol=2e-6, rtol=0
        )


def schedule(draws, positions, bank, seed, arm):
    """只改与候选行号相同的 BC 窗口；在设备外生成所有候选索引和校验。"""
    check(arm in ARMS and seed in SEEDS, "组名或种子未登记")
    check(
        draws.shape == (len(draws), NROW) and positions.shape == (*draws.shape, H),
        "清单形状错误",
    )
    check(len(draws) % 130 == 0, "须从整轮清单构造，验收再取前缀")
    eligible = np.asarray(positions) >= 0
    hits = np.isin(draws, [r for r, c in bank.items() if c["gate"]])
    check(eligible[hits, :C].all(), "末尾不满五步")
    expected = sum(c['exposure'] for c in bank.values() if c['gate'])
    distinct = sum(int(c['gate']) for c in bank.values())
    check(expected>205 and distinct>137 and len(bank)==1295, "coverage mismatch")
    cap = int(hits.sum(axis=1).max())
    check(cap > 0, "技术验收无有效样本")
    check((hits.reshape(-1, 130, NROW).sum((1, 2)) == expected).all(), "每轮命中次数不同")
    check(np.unique(draws[hits]).size == distinct, "不同命中起点数不同")
    method = "D" if arm == "CHECK" else arm
    schedule = []
    budget = np.ones((len(draws), NROW, H), dtype=np.float32)
    for j, (starts, gate, valid, w) in enumerate(
        zip(draws, hits, eligible, budget, strict=True)
    ):
        batch_index = np.flatnonzero(gate)
        labels = np.zeros((cap, H, DIM), dtype=np.float32)
        mask = np.zeros(cap, dtype=np.float32)
        slot = np.zeros(cap, dtype=np.int32)
        slot[: len(batch_index)] = batch_index
        choices = []
        for k, i in enumerate(batch_index):
            row = int(starts[i])
            c = bank[row]
            d, u, value, perm = choose(
                np.asarray(c["weights"], dtype=float), seed, j + 1, int(i)
            )
            idx = {"D": d, "U": u, "T": int(c["top"])}
            check(float(c["weights"][d]) > 0 and 0 <= u < 4, "候选抽样非法")
            a = idx.get(method)
            if a is not None:
                labels[k] = c["normalized"][a]
                mask[k] = 1
            choices.append(
                {
                    "row": row,
                    "slot": int(i),
                    "D": d,
                    "U": u,
                    "T": idx["T"],
                    "selected": a,
                    "uniform": value,
                    "permutation": perm,
                }
            )
        if method in ("D", "U", "T", "M"):
            w[gate, :C] = 0.0
        scale = 1.0
        if method == "M":
            keep = (w > 0) & valid
            check(keep.any(), "本批无剩余真实在线位置")
            scale = float(valid.sum() / keep.sum())
            w[keep] = scale
        elif method == "E10":
            # 次数不变、专家独占损失，单列有效批量。
            expert = starts < DEMO
            check(expert.any(), "批内无专家")
            scale = float(NROW / expert.sum())
            w[:] = scale * expert[:, None]
        if method != "E10":
            np.testing.assert_array_equal(w[~valid], 1.0)
            np.testing.assert_allclose(
                w[valid].sum(dtype=np.float64) + mask.sum() * C,
                int(valid.sum()),
                rtol=1e-6,
            )
        if method in ("D", "T", "U"):
            np.testing.assert_array_equal(w[:, C:], 1.0)
        np.testing.assert_allclose(
            w.sum(dtype=np.float64) + mask.sum() * C, NROW * H, rtol=1e-6
        )
        schedule.append(
            (
                w,
                slot,
                labels,
                mask,
                {
                    "选择": choices,
                    "门控行数": len(choices),
                    "候选行数": int(mask.sum()),
                    "归一化倍数": scale,
                    "专家行数": int((starts < DEMO).sum()),
                    "真实在线位置": int(valid.sum()),
                    "原损失权重和": float(w.sum(dtype=np.float64)),
                    "候选损失权重和": int(mask.sum() * C),
                },
            )
        )
    choices = [c for *_, d in schedule for c in d["选择"]]
    report = {
        "臂": arm,
        "训练种子": seed,
        "静态候选行数": cap,
        "每轮不同命中起点": distinct,
        "每轮门控次数": expected,
        "每轮更改位置": expected*C if method in ("D", "U", "T", "M") else 0,
        "每轮在线位置": int(eligible[:130].sum()),
        "每轮全部位置": 84500,
        "门控摘要": digest(hits),
        "权重摘要": digest(budget),
        "候选选择摘要": digest(
            np.asarray([[x["T"], x["D"], x["U"]] for x in choices], dtype=np.int32)
        ),
        "候选重合次数": {
            a + b: sum(c[a] == c[b] for c in choices)
            for a, b in (("D", "U"), ("T", "U"), ("D", "T"))
        },
        "总门控曝光": len(choices),
    }
    return schedule, report


def dense(actions,w,slot,labels,active):
    result=np.array(actions,copy=True).reshape(65,10,7)
    mask=np.zeros((65,10),np.float32)
    assert np.all((active==0)|(active==1))
    for i in np.flatnonzero(active):
        j=int(slot[i])
        assert 0<=j<65 and not mask[j].any() and np.all(w[j,:5]==0)
        result[j]=labels[i]
        mask[j,:5]=1
    base=w+mask
    if active.any():np.testing.assert_array_equal(base,np.ones_like(w))
    return result,base,mask

@functools.lru_cache(maxsize=4)
def compile_step(actor,mode):
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx
    cfg=actor.train_config
    check(cfg.ema_decay is None and "lora" in actor.model_config.paligemma_variant,"unsupported config")
    check(mode in ('native','train','trace','pair'),'mode')
    diff=nnx.DiffState(0,cfg.trainable_filter)
    rep=actor.replicated_sharding
    state_s=actor.train_state_sharding
    data_s=actor.data_sharding

    def term(rng,state,batch,weights):
        model=nnx.merge(state.model_def,state.params)
        model.train()
        def objective(m,key,obs,actions):
            items=m.compute_loss(key,obs,actions,train=True)
            return (jnp.mean(items) if mode=="native" else jnp.mean(items*weights)),items
        (_,items),grad=nnx.value_and_grad(objective,argnums=diff,has_aux=True)(
            model,jax.random.fold_in(rng,state.step),*batch)
        return items,grad

    def finish(state,items,grad):
        model=nnx.merge(state.model_def,state.params)
        model.train()
        params=state.params.filter(cfg.trainable_filter)
        updates,opt=state.tx.update(grad,state.opt_state,params)
        new=optax.apply_updates(params,updates)
        nnx.update(model,new)
        nxt=dataclasses.replace(state,step=state.step+1,params=nnx.state(model),opt_state=opt)
        out=dict(actor_loss=jnp.mean(items),actor_grad_norm=optax.global_norm(grad),
                 actor_lr=cfg.lr_schedule.create()(state.step),actor_state_step=state.step)
        if mode!='train':out.update(items=items,gradients=grad,params=new,updates=updates)
        return nxt,out

    evaluate=jax.jit(term,in_shardings=(rep,state_s,data_s,rep),out_shardings=(rep,rep))
    update=jax.jit(finish,in_shardings=(state_s,rep,rep),out_shardings=(state_s,rep))
    def step(rng,state,batch,policy,has_relabel):
        obs,actions=batch
        repl,base,mask=policy
        if mode=='trace' and has_relabel:
            np.testing.assert_array_equal(np.asarray(actions),np.asarray(repl))
            np.testing.assert_array_equal(np.asarray(base),np.ones((65,10)))
        # Exact decomposition into native full batch plus paired prefix difference.
        # All passes use the same state, batch order, augmentation, noise and time.
        if mode=='native':
            base=jnp.ones_like(base)
        orig,g=evaluate(rng,state,batch,base)
        items=orig*base
        if has_relabel and mode!='native':
            old,g0=evaluate(rng,state,batch,mask)
            new,g1=evaluate(rng,state,(obs,repl),mask)
            g=jax.tree.map(lambda x,y,z:x+(z-y),g,g0,g1)
            items=items+(new-old)*mask
        return update(state,items,g)
    return step
def apply(agent, batch, data, mode="train"):
    """仅临时替换当前 actor 的训练函数，保持外层随机数和目标网逻辑。"""
    import jax

    actor = agent.actor
    fn = compile_step(actor, mode)
    w, slot, labels, active = data[:4]
    dense_labels,weights,mask=dense(batch['full_actions'],w,slot,labels,active)
    padded=actor._pad_actions(jax.device_put(dense_labels,actor.data_sharding))
    policy=jax.device_put((padded,weights,mask),actor.data_sharding)
    wrapper = copy.copy(actor)
    wrapper.train_step = lambda key, state, x: fn(key, state, x, policy, bool(np.any(active)))
    updated, out = agent.replace(actor=wrapper).update_actor(batch)
    return updated.replace(actor=actor), out
