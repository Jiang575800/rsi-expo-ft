"""三卡固定池 FM 损失和 LoRA 批梯度方向诊断。只读，不推进训练随机数。"""

import functools
import math
import random
import statistics
import time
from itertools import combinations

SEED = 61216017
BATCH = 6
LOSSES = ("train_demo", "train_online", "val_demo", "val_online", "val_seen_online")
PAIRS = ("demo_demo", "demo_online", "online_online")


def _draw(indices, seed, batches):
    """将候选表等长分段、每段抽一个不同起点，再打乱批次。"""
    ids = list(dict.fromkeys(map(int, indices)))
    count = min(len(ids) // BATCH, batches) * BATCH
    if not count:
        raise ValueError("诊断起点不足一批")
    rng = random.Random(seed)
    ids = [
        ids[rng.randrange(i * len(ids) // count, (i + 1) * len(ids) // count)]
        for i in range(count)
    ]
    rng.shuffle(ids)
    return [ids[i : i + BATCH] for i in range(0, count, BATCH)]


def _summary(values):
    return {
        k: {
            "mean": statistics.fmean(v),
            "negative_fraction": sum(x < 0 for x in v) / len(v),
            "n": len(v),
            "cosines": v,
        }
        for k, v in values.items()
    }


@functools.lru_cache(maxsize=1)
def _compile(actor):
    import jax
    import jax.numpy as jnp
    from flax import nnx

    rep = actor.replicated_sharding
    inputs = (rep, actor.train_state_sharding, actor.data_sharding)
    mask = nnx.DiffState(0, actor.train_config.trainable_filter)

    def objective(model, key, batch):
        obs, actions = batch
        return jnp.mean(model.compute_loss(key, obs, actions, train=True))

    def forward(key, state, batch):
        model = nnx.merge(state.model_def, state.params)
        model.train()
        return objective(model, key, batch)

    def backward(key, state, batch):
        model = nnx.merge(state.model_def, state.params)
        model.train()
        loss, grads = nnx.value_and_grad(objective, argnums=mask)(model, key, batch)
        # 只对训练时更新的叶求导。返回实际梯度，不含 Adam 预处理和权重衰减。
        leaves = jax.tree.leaves(grads)
        return loss, tuple(x.astype(jnp.float32) for x in leaves)

    @jax.jit
    def dot(left, right):
        return sum(jnp.sum(a * b) for a, b in zip(left, right, strict=True))

    return (
        jax.jit(forward, in_shardings=inputs, out_shardings=rep),
        jax.jit(backward, in_shardings=inputs, out_shardings=(rep, rep)),
        dot,
    )


def measure(agent, replay, fixed_batch, probe, gradients=True):
    """返回 JSON 兼容字典。训练池探针在各组通用，E1 的在线探针仅是参照。"""
    import jax
    import numpy as np
    from openpi.training import sharding

    start = time.monotonic()
    actor, state = agent.actor, agent.actor_train_state
    step = int(state.step)
    trainable = state.params.filter(actor.train_config.trainable_filter)
    params = jax.tree.leaves(trainable)
    if not params or "lora" not in actor.model_config.paligemma_variant:
        raise ValueError("未找到预期的 LoRA 参数")
    count = sum(int(p.size) for p in params)
    report = {
        "step": step,
        "seed": SEED,
        "batch_size": BATCH,
        "trainable_parameters": count,
        "loss": {},
        "loss_batches": {},
        "grad": None,
    }
    forward, backward, dot = _compile(actor)
    val_indices = {i for name in LOSSES if name.startswith("val") for i in probe[name]}

    def batch_result(indices, seed, gradient):
        if gradient and not set(indices).isdisjoint(val_indices):
            raise ValueError("验证数据不参与梯度诊断")
        ids = np.asarray(indices, dtype=np.int32)
        if (
            ids.min() < 0
            or ids.max() >= len(replay)
            or not replay.dataset_dict["is_success"][ids].all()
        ):
            raise ValueError(f"诊断起点越界或未成功 {indices}")
        # 与原训练同样进行外部增强及模型内部预处理。不同检查点不折入 step。
        key, augmentation = jax.random.split(jax.random.PRNGKey(seed))
        batch = fixed_batch(replay, ids, agent)
        batch["image"] = agent.data_augmentation_fn(augmentation, batch["image"])
        prepared = actor.prepare_batch_for_actor(batch)
        prepared = jax.tree.map(
            lambda x: jax.device_put(x, actor.data_sharding), prepared
        )
        key = jax.device_put(key, actor.replicated_sharding)
        with sharding.set_mesh(actor.mesh):
            result = (backward if gradient else forward)(key, state, prepared)
        loss, grad = result if gradient else (result, None)
        value = float(loss)
        if not math.isfinite(value):
            raise ValueError("FM 损失非有限数")
        return value, grad

    # 不同子集用相同噪声、时间和增强流，验证只前向，固定窗口和固定键跨时间点复用。
    for k, name in enumerate(LOSSES):
        if name.startswith("train") and not set(probe[name]).isdisjoint(val_indices):
            raise ValueError("训练与验证探针重叠")
        records = []
        for i, indices in enumerate(_draw(probe[name], SEED + 200 + k, 6)):
            seed = SEED + i
            loss, _ = batch_result(indices, seed, False)
            records.append({"loss": loss, "indices": indices, "seed": seed})
        report["loss_batches"][name] = records
        report["loss"][name] = statistics.fmean(x["loss"] for x in records)
    print("固定 FM 探针", step, report["loss"], flush=True)

    if gradients:
        all_values = {k: [] for k in PAIRS}
        detail = {"by_phase": {}, "batches": []}
        for phase_id, phase in enumerate(sorted(probe["phase"])):
            base = SEED + 1000 + phase_id * 100
            phase_rows = probe["phase"][phase]
            draws = [
                _draw(phase_rows[src], base + 50 + i, 4)
                for i, src in enumerate(("demo", "online"))
            ]
            size = min(map(len, draws))
            if size < 2:
                raise ValueError(f"{phase} 不足两批，不能估计同来源参照")
            vectors = []
            for i, src in enumerate(("demo", "online")):
                for j, indices in enumerate(draws[i][:size]):
                    # 各批独立的 FM 噪声与增强，避免共享噪声使跨来源余弦人为升高。
                    seed = base + i * 10 + j
                    loss, vec = batch_result(indices, seed, True)
                    norm = math.sqrt(float(dot(vec, vec)))
                    if (
                        not math.isfinite(norm)
                        or norm <= 0
                        or sum(int(v.size) for v in vec) != count
                    ):
                        raise ValueError("LoRA 梯度范数或维度异常")
                    vectors.append((src, vec, norm))
                    detail["batches"].append(
                        {
                            "phase": phase,
                            "source": src,
                            "batch": j,
                            "seed": seed,
                            "indices": indices,
                            "loss": loss,
                            "norm": norm,
                        }
                    )
            values = {k: [] for k in PAIRS}
            for (a, x, u), (b, y, v) in combinations(vectors, 2):
                cosine = float(dot(x, y)) / (u * v)
                if not math.isfinite(cosine) or abs(cosine) > 1.0001:
                    raise ValueError("LoRA 梯度余弦异常")
                kind = a + "_" + b
                values[kind].append(cosine)
                all_values[kind].append(cosine)
            detail["by_phase"][phase] = _summary(values)
            print(
                "LoRA 梯度",
                step,
                phase,
                {k: statistics.fmean(v) for k, v in values.items()},
                flush=True,
            )
            del vectors, x, y, vec
        detail["all"] = _summary(all_values)
        report["grad"] = detail
    if int(agent.actor_train_state.step) != step:
        raise RuntimeError("诊断改变了训练步数")
    report["seconds"] = time.monotonic() - start
    return report
