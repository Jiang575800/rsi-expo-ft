"""固定池动作块筛选和在线监督权重。独立运行时仅生成并验证掩码。"""

import copy
import dataclasses
import functools
import hashlib
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PLAN_SHA = "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0"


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


# 固定池每 130 步重复同一批起点的多重集合。每个训练种子有独立的随机对照。
SEEDS = tuple(range(42, 1000, 100))
BINS = ("Q1", "Q2", "Q3", "Q4", "Q5")
HARD = ("L", "H", "R", "R2", *BINS)
C, HORIZON, DEMOS, ROWS = 5, 10, 5399, 5399 + 12353
PHASES = ("接近", "近物", "搬运", "关屉")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed_draws(data, seed, steps):
    """先按整轮重排再切前缀，同种子各臂共享起点、顺序和每步噪声。"""
    if seed not in SEEDS or steps not in (64, 130, 260, 520):
        raise ValueError("未预登记的种子或固定池终点")
    draws = np.array(data["draws"]["E2"], dtype=np.int32)
    if draws.shape != (520, 65) or not (0 <= draws.min() <= draws.max() < ROWS - C):
        raise ValueError("固定池清单维度或范围异常")
    rng = np.random.default_rng(seed)
    counts = np.sort(draws[:130].ravel())
    for i in range(0, len(draws), 130):
        cycle = draws[i : i + 130]
        np.testing.assert_array_equal(np.sort(cycle.ravel()), counts)
        if (cycle >= DEMOS).sum() != 2152:
            raise ValueError("每轮在线起点曝光异常")
        if seed != 42:
            rng.shuffle(cycle, axis=0)
    return draws[:steps]


def supervision_map(draws, split):
    """映射真实控制到全部十步窗口，保留专家与填充原损失，禁止跨轨迹。"""
    ends = np.zeros(ROWS, dtype=np.int32)
    for group in ("train_demo", "train_online"):
        for lo, hi in split["ranges"][group]:
            if ends[lo:hi].any() or not 0 <= lo < hi <= ROWS:
                raise ValueError("训练局区间重合或越界")
            ends[lo:hi] = hi
    if not ends[draws].all() or any(
        ends[lo:hi].any() for lo, hi in split["val_ranges"]
    ):
        raise ValueError("训练起点不在固定池或训练验证集重合")
    positions = draws[..., None] + np.arange(HORIZON)
    valid = (draws[..., None] >= DEMOS) & (positions < ends[draws, None])
    return np.where(valid, positions, -1)


def score_blocks(items, split, counts):
    """核对每一个可评分执行块的真实起点、闭开区间、阶段和监督曝光。"""
    cells = {}
    reference = {}
    intervals = zip(split["train_online"], split["ranges"]["train_online"], strict=True)
    for ep, (lo, hi) in intervals:
        edges = split["online_edges"][str(ep)]
        for phase in range(4):
            cells[ep, phase] = []
        for t in range(0, hi - lo - C + 1, C):
            phase = sum(t >= edge for edge in edges)
            reference[lo + t] = (ep, t, phase)
    seen = set()
    for item in items:
        row = item["row"]
        key = item["episode"], item["start"], item["phase"]
        if row in seen or reference.get(row) != key or item["length"] != C:
            raise ValueError(f"块 {row} 重复、错位、填充或跨入留出集")
        seen.add(row)
        dose = int(counts[row : row + C].sum())
        if not item["valid"] or not dose:
            continue
        if not math.isfinite(item["adv"]):
            raise ValueError("有效块的优势不是有限数")
        ep, t, phase = key
        cells[ep, phase].append(
            {
                "row": row,
                "start": t,
                "episode": ep,
                "phase": phase,
                "exposure": dose,
                "adv": item["adv"],
            }
        )
    for cell in cells.values():
        cell.sort(key=lambda x: x["row"])
        values = [b["adv"] for b in cell]
        for b in cell:
            rank = sum(v < b["adv"] for v in values) + 0.5 * values.count(b["adv"])
            b["pct"] = rank / len(values)
    return cells, len(reference)


def pattern(rows, blocks):
    """记录连续段、加权时刻、分位和相对优势，用于检查残余错配。"""
    runs = []
    prev = None
    for row in sorted(rows):
        if prev is None or prev + C != row:
            runs.append(0)
        runs[-1] += C
        prev = row
    dose = sum(blocks[r]["exposure"] for r in rows)

    def avg(k):
        return sum(blocks[r][k] * blocks[r]["exposure"] for r in rows) / dose

    return {
        "runs": runs,
        "time": avg("start"),
        "pct": avg("pct"),
        "adv": avg("adv"),
        "exposure": dose,
    }


def match_cell(cell, blocks):
    """仅比较块数和实际曝光完全相同的组合，无法配平则共同降档或排除。"""
    rows = [b["row"] for b in cell]
    total = sum(b["exposure"] for b in cell)
    bins = {}
    # 主约束为整块、每层实际曝光不超过 20%，块数也不超过向上取整的 20%。
    for k in range(1, math.ceil(len(rows) / 5) + 1):
        for sel in itertools.combinations(rows, k):
            dose = sum(blocks[r]["exposure"] for r in sel)
            if dose * 5 <= total:
                bins.setdefault((k, dose), []).append(sel)
    options = []
    for (k, dose), choices in bins.items():
        if len(choices) < 2:
            continue
        stats = {sel: pattern(sel, blocks) for sel in choices}
        ordered = sorted(choices, key=lambda s: (stats[s]["pct"], stats[s]["adv"]))
        low, high = ordered[0], ordered[-1]
        spread = stats[high]["pct"] - stats[low]["pct"]
        if spread < 1e-9:
            continue
        # 每层先保证两端能分开，再权衡对比分位、剂量、时刻和连续段长度。
        # 层内 R 均匀抽样，允许与 L 和 H 自然重合，不依据结果重抽。
        span = max(rows) - min(rows) + C
        dt = abs(stats[high]["time"] - stats[low]["time"]) / span
        gap = abs(len(stats[high]["runs"]) - len(stats[low]["runs"])) / k
        cross = stats[low]["pct"] < 0.5 < stats[high]["pct"]
        priority = (
            cross,
            dose * (0.5 + spread) / (1 + 0.25 * dt + 0.1 * gap),
            len(choices),
        )
        options.append((priority, choices, low, high))
    if not options:
        return [], {}
    _, choices, low, high = max(options, key=lambda z: z[0])
    selected = {"L": low, "H": high}
    for i, arm in enumerate(BINS):
        target = (i + 0.5) / 5

        def distance(sel, target=target):
            return sum(
                blocks[r]["exposure"] * (blocks[r]["pct"] - target) ** 2 for r in sel
            )

        selected[arm] = min(choices, key=distance)
    return choices, selected


def rng_for(seed, ep, phase, arm):
    key = hashlib.sha256(f"q72/{seed}/{ep}/{phase}/{arm}".encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8], "big"))


def build_masks(plan, scores, score_sha):
    draws = fixed_draws(plan, 42, 130)
    pos = supervision_map(draws, plan["split"])
    counts = np.bincount(pos[pos >= 0], minlength=ROWS)
    cells, available = score_blocks(scores, plan["split"], counts)
    blocks = {b["row"]: b for cell in cells.values() for b in cell}
    scored = int(sum(b["exposure"] for b in blocks.values()))
    total = int((draws >= DEMOS).sum()) * HORIZON
    if not scored:
        raise ValueError("缺少真实可评分的正曝光块")
    seeds = {str(s): {a: {} for a in (*HARD, "S", "P")} for s in SEEDS}
    strata = []
    for (ep, phase), cell in cells.items():
        choices, selected = match_cell(cell, blocks)
        rows = [b["row"] for b in cell]
        soft = [0.5 + b["pct"] for b in cell]
        item = {
            "episode": ep,
            "phase": phase,
            "label": PHASES[phase],
            "eligible": len(cell),
            "exposure": sum(b["exposure"] for b in cell),
            "options": len(choices),
            "selected": selected,
            "stats": {a: pattern(v, blocks) for a, v in selected.items()},
        }
        strata.append(item)
        for seed in SEEDS:
            arm_weights = seeds[str(seed)]
            arm_weights["S"].update(zip(rows, soft, strict=True))
            perm = rng_for(seed, ep, phase, "P").permutation(soft).tolist()
            arm_weights["P"].update(zip(rows, perm, strict=True))
            if not choices:
                continue
            chosen = selected.copy()
            for arm in ("R", "R2"):
                idx = int(rng_for(seed, ep, phase, arm).integers(len(choices)))
                chosen[arm] = choices[idx]
            if seed == 42:
                item["stats"].update(
                    {a: pattern(chosen[a], blocks) for a in ("R", "R2")}
                )
            for arm, rows_to_mask in chosen.items():
                arm_weights[arm].update(dict.fromkeys(rows_to_mask, 0.0))

    matched = [s for s in strata if s["options"]]
    mass = sum(s["exposure"] for s in matched)
    dose = sum(s["stats"]["L"]["exposure"] for s in matched)

    def overlap(a, b):
        shared = set(a).intersection(b)
        n = sum(blocks[r]["exposure"] for r in shared)
        return {
            "重合块": len(shared),
            "重合曝光": n,
            "重合比例": n / dose if dose else None,
        }

    summary = {
        "总层数": len(strata),
        "配平层数": len(matched),
        "完整五步块数": available,
        "正曝光可评分块数": len(blocks),
        "每轮在线位置": total,
        "填充位置": total - int(counts.sum()),
        "真实在线曝光": int(counts.sum()),
        "可评分曝光": scored,
        "可评分曝光率": scored / int(counts.sum()),
        "匹配层曝光率": mass / scored,
        "每轮屏蔽曝光数": dose,
        "实际剂量": dose / scored,
        "占全部在线位置比例": dose / total,
        "分组": {},
        "随机重合": {},
        "阶段": {},
        "说明": "整块同轨迹同阶段等块数等实际曝光，层内目标上限20%，短尾与填充不筛。随机组从同曝光可行集合均匀抽取，允许重合。Q1至Q5按距目标分位中心的曝光加权平方距离选取，实际分位与重合需核验。",
    }
    for i, name in enumerate(PHASES):
        parts = [s for s in strata if s["phase"] == i]
        summary["阶段"][name] = {
            "层数": len(parts),
            "配平层数": sum(bool(s["options"]) for s in parts),
            "可评分曝光": sum(s["exposure"] for s in parts),
            "屏蔽曝光": sum(s["stats"].get("L", {}).get("exposure", 0) for s in parts),
        }
    if dose:
        for arm in HARD:
            rows = seeds["42"][arm]
            stats = pattern(rows, blocks)
            segs = [n for s in matched for n in s["stats"][arm]["runs"]]
            summary["分组"][arm] = {
                "块数": len(rows),
                "位置数": C * len(rows),
                "曝光": stats["exposure"],
                "曝光加权分位": stats["pct"],
                "曝光加权优势": stats["adv"],
                "加权起始步": stats["time"],
                "连续段数": len(segs),
                "平均连续步": sum(segs) / len(segs),
                "与低分重合": overlap(rows, seeds["42"]["L"]),
                "与高分重合": overlap(rows, seeds["42"]["H"]),
            }
        for s, m in seeds.items():
            summary["随机重合"][s] = {
                a + "_" + b: overlap(m[a], m[b])
                for a in ("R", "R2")
                for b in ("L", "H", "R")
                if a != b
            }
    return {
        "plan_sha": PLAN_SHA,
        "score_sha": score_sha,
        "code_sha": sha(Path(__file__)),
        "summary": summary,
        "blocks": list(blocks.values()),
        "strata": strata,
        "seeds": seeds,
    }


def normalize(raw, eligible):
    """按批恢复全部参与筛选的在线监督总量，其余位置严格不变。"""
    axes = (1, 2)
    mass = eligible.sum(axis=axes)
    remain = (raw * eligible).sum(axis=axes)
    fallback = (mass > 0) & (remain == 0)
    raw[fallback] = 1
    scale = np.divide(mass, remain, out=np.ones(len(mass)), where=remain > 0)
    weights = np.where(eligible, raw * scale[:, None, None], 1.0).astype(np.float32)
    return weights, scale, fallback


def verify_pairs(masks, seed, pos):
    """独立按回放行号复算每个硬屏蔽臂逐层整块数、位置数及曝光。"""
    counts = np.bincount(pos[pos >= 0], minlength=ROWS)
    blocks = {b["row"]: b for b in masks["blocks"]}
    summary = masks["summary"]
    totals = {}
    for arm in HARD:
        aux = {}
        for k, v in masks["seeds"][str(seed)][arm].items():
            row = int(k)
            b = blocks[row]
            if v != 0 or row + C > ROWS:
                raise ValueError("硬屏蔽需要完整合法的执行块")
            n = int(counts[row : row + C].sum())
            if n != b["exposure"] or n <= 0:
                raise ValueError("执行块监督曝光复算不一致")
            part = b["episode"], b["phase"]
            old = aux.get(part, (0, 0, 0))
            aux[part] = (old[0] + 1, old[1] + C, old[2] + n)
        totals[arm] = aux
    if any(t != totals["L"] for t in totals.values()):
        raise ValueError("逐轨迹逐阶段的配平校验失败")
    if sum(t[-1] for t in totals["L"].values()) != summary["每轮屏蔽曝光数"]:
        raise ValueError("总量与分组摘要不符")
    return totals["L"]


def weights_for_run(plan, draws, arm, seed, root=ROOT):
    """权重仅用于直接 FM 损失，图像、原始十步标签和前向输入不变。"""
    pos = supervision_map(draws, plan["split"])
    online = draws >= DEMOS
    total = online.sum(axis=1) * HORIZON
    report = {
        "基准": "E2",
        "屏蔽组": arm,
        "训练总在线位置数": int(total.sum()),
        "填充曝光数": int(total.sum() - (pos >= 0).sum()),
    }
    eligible = pos >= 0
    weights = np.ones(pos.shape, dtype=np.float32)
    scale = np.ones(len(draws))
    fallback = np.zeros(len(draws), dtype=bool)
    if arm == "E10":
        # 专家曝光对照。专家出现次数不变，单个专家权重上调，另报有效批量。
        scale = draws.shape[1] / (~online).sum(axis=1)
        weights *= ((~online) * scale[:, None])[..., None]
        report["归一化"] = "仅专家计算损失，每批按有效专家数重归一化。"
    elif arm != "B":
        if arm not in (*HARD, "S", "P"):
            raise ValueError("未登记的对照组")
        path = root / "qmasks.json"
        raw = path.read_bytes()
        masks = json.loads(raw)
        if (masks["plan_sha"], masks["score_sha"], masks["code_sha"]) != (
            PLAN_SHA,
            sha(root / "qscore.json"),
            sha(Path(__file__)),
        ):
            raise ValueError("清单与当前评分、数据或掩码代码不一致")
        baseline = supervision_map(fixed_draws(plan, seed, 130), plan["split"])
        totals = verify_pairs(masks, seed, baseline)
        if arm in HARD and not totals:
            raise ValueError("未找到可配平且方向有区分度的整块")
        rates = np.ones(ROWS + 1)
        valid = np.zeros(ROWS + 1, dtype=bool)
        for b in masks["blocks"]:
            valid[b["row"] : b["row"] + C] = True
        for k, v in masks["seeds"][str(seed)][arm].items():
            row = int(k)
            if not valid[row : row + C].all() or not 0 <= v <= 1.5:
                raise ValueError("块权重或边界异常")
            rates[row : row + C] = v
        eligible = valid[pos]  # -1 哨兵始终指向不参与筛选的末格
        weights, scale, fallback = normalize(rates[pos], eligible)
        np.testing.assert_array_equal(weights[~eligible], 1)
        if not np.any(weights != 1):
            raise ValueError("未产生有效监督差异")
        if arm in HARD and len(draws) % 130 == 0 and not fallback.any():
            expected = masks["summary"]["每轮屏蔽曝光数"]
            if not np.all(
                (weights == 0).reshape(-1, 130 * 65 * 10).sum(axis=1) == expected
            ):
                raise ValueError("逐窗口曝光复算不一致")
        report.update(
            {
                "屏蔽清单散列": hashlib.sha256(raw).hexdigest(),
                "分数散列": masks["score_sha"],
                "可评分曝光": int(eligible.sum()),
                "逐局逐阶段配平": bool(
                    arm in HARD and not fallback.any() and len(draws) % 130 == 0
                ),
                "配平层数": len(totals),
                "总层数": masks["summary"]["总层数"],
                "种子内权重标签": f"q72/{seed}/episode/phase/{arm}",
                "归一化": "专家、填充、不可评分位置权重1。以本批可评分在线位置数恢复其权重和，全部屏蔽则恢复原权重。",
            }
        )
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("监督权重出现非有限值或负值")
    np.testing.assert_allclose(
        weights.sum((1, 2), dtype=np.float64), 65 * HORIZON, rtol=1e-6
    )
    if arm != "E10":
        np.testing.assert_array_equal(weights[~online], 1)
        np.testing.assert_allclose(
            (weights * online[..., None]).sum((1, 2), dtype=np.float64),
            total,
            rtol=1e-6,
        )
    zeros = int((weights == 0).sum())
    report.update(
        {
            "训练总屏蔽曝光数": zeros,
            "每轮屏蔽曝光数": zeros // (len(draws) // 130)
            if not len(draws) % 130
            else None,
            "实际剂量": zeros / int(eligible.sum()) if arm != "E10" else 1.0,
            "在线全遮回退次数": int(fallback.sum()),
            "回退更新": (np.flatnonzero(fallback) + 1).tolist(),
            "归一化倍数": scale.tolist(),
            "归一化范围": [float(scale.min()), float(scale.max())],
            "每批最大在线权重": float(weights[online].max()),
            "训练权重散列": hashlib.sha256(weights.tobytes()).hexdigest(),
        }
    )
    return weights, report


def main():
    if sha(ROOT / "plan.json") != PLAN_SHA:
        raise ValueError("固定池计划散列不一致")
    plan = json.loads((ROOT / "plan.json").read_bytes())
    buf = (ROOT / "qscore.json").read_bytes()
    masks = build_masks(plan, json.loads(buf), hashlib.sha256(buf).hexdigest())
    for seed in SEEDS:
        pos = supervision_map(fixed_draws(plan, seed, 130), plan["split"])
        verify_pairs(masks, seed, pos)
    output = ROOT / "qmasks.json"
    blob = json.dumps(masks, ensure_ascii=False, allow_nan=False, indent=2).encode()
    if output.exists() and output.read_bytes() != blob:
        raise ValueError("已登记的掩码不同，拒绝覆盖")
    if not output.exists():
        # 同一文件系统内原子发布，拒绝覆盖已有清单。
        tmp = ROOT / f".qmasks.{os.getpid()}.part"
        try:
            with tmp.open("xb") as f:
                f.write(blob)
            os.link(tmp, output)
        finally:
            tmp.unlink(missing_ok=True)
    print(json.dumps(masks["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
