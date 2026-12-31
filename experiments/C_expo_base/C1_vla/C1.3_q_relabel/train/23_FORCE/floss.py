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
        len(indexed) == len(manifest["blocks"]) == len(bank) == 435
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
            and m["start"] % C == 0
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
            if row in chosen:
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
    cap = int(hits.sum(axis=1).max())
    check(cap > 0, "技术验收无有效样本")
    check((hits.reshape(-1, 130, NROW).sum((1, 2)) == 205).all(), "每轮命中次数不同")
    check(np.unique(draws[hits]).size == 137, "不同命中起点数不同")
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
        "每轮不同命中起点": 137,
        "每轮门控次数": 205,
        "每轮更改位置": 1025 if method in ("D", "U", "T", "M") else 0,
        "每轮在线位置": 21520,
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


def fm(model, obs, labels, noise, t):
    """复写当前 Pi0 的速度场损失，时间与噪声由整批分配后显式传入。"""
    import jax.numpy as jnp
    from openpi.models.pi0 import make_attn_mask

    time = t[..., None, None]
    x = time * noise + (1 - time) * labels
    target = noise - labels
    p, pm, pa = model.embed_prefix(obs)
    s, sm, sa, ada = model.embed_suffix(obs, x, t)
    valid = jnp.concatenate([pm, sm], axis=1)
    mask = make_attn_mask(valid, jnp.concatenate([pa, sa], axis=0))
    pos = jnp.cumsum(valid, axis=1) - 1
    (_, out), _ = model.PaliGemma.llm(
        [p, s], mask=mask, positions=pos, adarms_cond=[None, ada]
    )
    prediction = model.action_out_proj(out[:, -model.action_horizon :])
    return jnp.mean(jnp.square(prediction - target), axis=-1)


def losses(model, key, obs, actions, policy):
    import jax
    from openpi.models import model as base

    weights, slots, candidates, present = policy
    key0, key1, key2 = jax.random.split(key, 3)
    augmented = base.preprocess_observation(key0, obs, train=True)
    noise = jax.random.normal(key1, actions.shape)
    time = jax.random.beta(key2, 1.5, 1, actions.shape[:-2]) * 0.999 + 0.001
    real = fm(model, augmented, actions, noise, time)
    # 完整十步标签形成两个独立上下文。小批的每行复用该行原始随机量。
    gathered = jax.tree.map(lambda v: v[slots], augmented)
    proposed = fm(
        model, gathered, jax.lax.stop_gradient(candidates), noise[slots], time[slots]
    )
    check(
        real.shape == (65, 10) and proposed.shape == (slots.shape[0], 10),
        "逐项损失维度错误",
    )
    # 每项只有一个来源。填充候选权重为零，重复槽采用加法、不覆盖真实行。
    direct = real * weights
    return direct.at[slots, :C].add(proposed[:, :C] * present[:, None])


@functools.lru_cache(maxsize=4)
def compile_step(actor, mode):
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx

    cfg = actor.train_config
    check(
        cfg.ema_decay is None and "lora" in actor.model_config.paligemma_variant,
        "不支持的训练配置",
    )
    check(mode in ("native", "trace", "train"), "未定义训练模式")
    diff = nnx.DiffState(0, cfg.trainable_filter)

    def train_step(rng, state, batch, policy):
        m = nnx.merge(state.model_def, state.params)
        m.train()

        def objective(model, key, obs, actions, signals):
            if mode == "native":
                items = model.compute_loss(key, obs, actions, train=True)
            else:
                items = losses(model, key, obs, actions, signals)
            return jnp.mean(items), items

        (loss, items), g = nnx.value_and_grad(objective, argnums=diff, has_aux=True)(
            m, jax.random.fold_in(rng, state.step), *batch, policy
        )
        params = state.params.filter(cfg.trainable_filter)
        updates, opt = state.tx.update(g, state.opt_state, params)
        new = optax.apply_updates(params, updates)
        nnx.update(m, new)
        next_state = dataclasses.replace(
            state, step=state.step + 1, params=nnx.state(m), opt_state=opt
        )
        out = {
            "actor_loss": loss,
            "actor_grad_norm": optax.global_norm(g),
            "actor_lr": cfg.lr_schedule.create()(state.step),
            "actor_state_step": state.step,
        }
        if mode != "train":
            out.update(items=items, gradients=g, params=new, updates=updates)
        return next_state, out

    return jax.jit(
        train_step,
        in_shardings=(
            actor.replicated_sharding,
            actor.train_state_sharding,
            actor.data_sharding,
            actor.data_sharding,
        ),
        out_shardings=(actor.train_state_sharding, actor.replicated_sharding),
        donate_argnums=(1,) if mode == "train" else (),
    )


def apply(agent, batch, data, mode="train"):
    """仅临时替换当前 actor 的训练函数，保持外层随机数和目标网逻辑。"""
    import jax

    actor = agent.actor
    fn = compile_step(actor, mode)
    w, slot, labels, active = data[:4]
    padded = actor._pad_actions(jax.device_put(labels, actor.data_sharding))
    policy = jax.device_put((w, slot, padded, active), actor.data_sharding)
    wrapper = copy.copy(actor)
    wrapper.train_step = lambda key, state, x: fn(key, state, x, policy)
    updated, out = agent.replace(actor=wrapper).update_actor(batch)
    return updated.replace(actor=actor), out
