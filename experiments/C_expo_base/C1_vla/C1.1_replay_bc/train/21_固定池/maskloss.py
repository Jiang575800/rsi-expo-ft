"""E6 至 E10 的固定池监督对照。训练期才调用，不改回放或验证口径。"""

import copy
import dataclasses
import functools
import hashlib
import json
from collections import Counter

import numpy as np


def weights_for_run(draws, split, directory, base, arm, demos=5399, horizon=10):
    """为每次更新生成 (65,10) 权重。局尾填充映射回最后一次真实控制。"""
    if arm == "E10" and base == "E2":
        starts = np.asarray(draws, dtype=np.int32)
        assert starts.ndim == 2 and len(starts) % 130 == 0 and starts.shape[1] == 65
        valid = np.zeros_like(starts, dtype=bool)
        for group in ("train_demo", "train_online"):
            for lo, hi in split["ranges"][group]:
                valid |= (starts >= lo) & (starts < hi)
        assert valid.all()
        for lo, hi in split["val_ranges"]:
            assert not ((starts >= lo) & (starts < hi)).any()
        keep = starts < demos
        n = keep.sum(axis=1)
        assert n.min() > 0 and n.max() < starts.shape[1]
        assert np.all(n.reshape(-1, 130).sum(axis=1) == 6298)
        # 保留 E2 全部输入、随机数与专家位置，仅让专家样本产生直接损失并按本批有效数取均值。
        weights = np.repeat(
            (keep * (starts.shape[1] / n[:, None]))[..., None], horizon, axis=2
        ).astype("float32")
        np.testing.assert_array_equal(weights[~keep], 0.0)
        np.testing.assert_allclose(
            weights.sum((1, 2)), starts.shape[1] * horizon, rtol=1e-6
        )
        return weights, {
            "基准": base,
            "屏蔽组": arm,
            "每轮专家起点": 6298,
            "每轮屏蔽曝光数": 21520,
            "训练总屏蔽曝光数": int((~keep).sum()) * horizon,
            "批内专家起点范围": [int(n.min()), int(n.max())],
            "训练权重散列": hashlib.sha256(weights.tobytes()).hexdigest(),
            "归一化": "仅 E2 原有专家计算损失，每批按有效专家样本数归一化。有效批量和每个专家的权重均与 E1 有差别。",
        }
    pair = ("E8", "E9") if arm in ("E8", "E9") else ("E6", "E7")
    if base not in ("E2", "E5") or arm not in pair:
        raise ValueError("屏蔽实验分组不符")
    mask_buf = (directory / "masks.json").read_bytes()
    score_buf = (directory / "scores.json").read_bytes()
    variants = json.loads(mask_buf)[base]
    items = json.loads(score_buf)
    by_row = {x["row"]: x for x in items}
    if len(items) != len(by_row):
        raise ValueError("动作行号重复")
    ends = {}
    for j, (lo, hi) in zip(
        split["train_online"], split["ranges"]["train_online"], strict=True
    ):
        if not demos <= lo < hi:
            raise ValueError("在线区间起止不符")
        for row in range(lo, hi):
            s = by_row[row]
            if (s["j"], s["t"], s["end"]) != (j, row - lo, hi - 1):
                raise ValueError(f"轨迹或动作位置不匹配 {row}")
            ends[row] = hi - 1
    if set(ends) != set(by_row):
        raise ValueError("动作分数必须恰好覆盖在线训练局")
    starts = np.asarray(draws, dtype=np.int32)
    if starts.ndim != 2 or len(starts) % 130 or starts.min() < 0:
        raise ValueError("训练清单维度异常")
    for lo, hi in split["val_ranges"]:
        if np.any((starts >= lo) & (starts < hi)):
            raise ValueError("清单包含留出数据")
    online = starts >= demos
    # 仅对在线窗映射。相邻训练局物理行号可能连续，禁止跨局。
    real = np.fromiter((ends[int(s)] for s in starts[online]), dtype=np.int32)
    actual = np.minimum(starts[online, None] + np.arange(horizon), real[:, None])
    counts = Counter(map(int, actual.ravel()))
    cycles = len(starts) // 130
    if any(base in s and counts[i] != s[base] * cycles for i, s in by_row.items()):
        raise ValueError("在线动作曝光次数与清单不符")

    def exposure(tag):
        selected = variants[tag]
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("无屏蔽动作或屏蔽动作重复")
        mass = Counter()
        n = Counter()
        for row in selected:
            s = by_row[row]
            if not s["matched"] or not counts[row]:
                raise ValueError(f"未匹配或零曝光的动作 {row}")
            part = (s["j"], s["phase"])
            mass[part] += counts[row]
            n[part] += 1
        return n, mass

    if exposure(pair[0]) != exposure(pair[1]):
        raise ValueError("两组逐局逐阶段屏蔽行数或曝光量未配平")

    masked = np.zeros((*starts.shape, horizon), dtype=bool)
    masked[online] = np.isin(actual, variants[arm])
    # 专家总权重与每个位置都固定，在线余下位置在本批内均分原在线总权重。
    removed = masked.sum(axis=(1, 2))
    total = online.sum(axis=1) * horizon
    if np.any(total <= removed):
        raise ValueError("存在没有可用在线监督的批次")
    scale = total / (total - removed)
    weights = np.where(
        masked, 0.0, np.where(online[:, :, None], scale[:, None, None], 1.0)
    ).astype("float32")
    np.testing.assert_array_equal(weights[~online], 1.0)
    np.testing.assert_allclose(
        weights.sum((1, 2)), starts.shape[1] * horizon, rtol=1e-6
    )
    np.testing.assert_allclose(
        (weights * online[:, :, None]).sum((1, 2)), total, rtol=1e-6
    )
    summary = {
        "基准": base,
        "屏蔽组": arm,
        "屏蔽行数": len(variants[arm]),
        "每轮屏蔽曝光数": int(removed.sum()) // cycles,
        "训练总屏蔽曝光数": int(removed.sum()),
        "训练总在线位置数": int(total.sum()),
        "每批最大在线权重": float(scale.max()),
        "逐局逐阶段配平": True,
        "屏蔽清单散列": hashlib.sha256(mask_buf).hexdigest(),
        "逐位置分数散列": hashlib.sha256(score_buf).hexdigest(),
        "训练权重散列": hashlib.sha256(weights.tobytes()).hexdigest(),
        "归一化": "专家各位置权重 1，在线有效位置按该批原在线位置总数重分配。屏蔽位置保留为模型输入，直接 FM 损失权重为 0。",
    }
    return weights, summary


@functools.lru_cache(maxsize=1)
def _compile_masked(actor):
    """沿用 Pi05Agent.train_step 的 LoRA、噪声、优化器、FSDP 与步数。"""
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx

    cfg = actor.train_config
    if cfg.ema_decay is not None or "lora" not in actor.model_config.paligemma_variant:
        raise ValueError("屏蔽对照仅适用于当前无 EMA 的 LoRA 训练")
    diff_state = nnx.DiffState(0, cfg.trainable_filter)

    def train_step(rng, state, batch, weights):
        model = nnx.merge(state.model_def, state.params)
        model.train()
        obs, actions = batch
        train_rng = jax.random.fold_in(rng, state.step)

        def objective(m, key, observation, labels, importance):
            errors = m.compute_loss(key, observation, labels, train=True)
            if errors.shape != importance.shape:
                raise ValueError("FM 损失和逐动作权重维度不符")
            return jnp.mean(errors * importance)

        loss, grads = nnx.value_and_grad(objective, argnums=diff_state)(
            model, train_rng, obs, actions, weights
        )
        params = state.params.filter(cfg.trainable_filter)
        updates, opt_state = state.tx.update(grads, state.opt_state, params)
        nnx.update(model, optax.apply_updates(params, updates))
        new_state = dataclasses.replace(
            state, step=state.step + 1, params=nnx.state(model), opt_state=opt_state
        )
        return new_state, {
            "actor_loss": loss,
            "actor_grad_norm": optax.global_norm(grads),
            "actor_lr": cfg.lr_schedule.create()(state.step),
            "actor_state_step": state.step,
        }

    return jax.jit(
        train_step,
        in_shardings=(
            actor.replicated_sharding,
            actor.train_state_sharding,
            actor.data_sharding,
            actor.data_sharding,
        ),
        out_shardings=(actor.train_state_sharding, actor.replicated_sharding),
        donate_argnums=(1,),
    )


def masked_update(agent, batch, weights):
    """仅本步替换浅拷贝上的训练函数，原 update_actor 负责 RNG、分片和目标网络。"""
    import jax

    actor = agent.actor
    step = _compile_masked(actor)
    factors = jax.device_put(weights, actor.data_sharding)
    wrapped = copy.copy(actor)
    wrapped.train_step = lambda key, state, data: step(key, state, data, factors)
    updated, info = agent.replace(actor=wrapped).update_actor(batch)
    return updated.replace(actor=actor), info
