"""固定 E2 前 16 批依次做原始、全一和全一第 8 步重载后的等价性验收。

命令行用 --attempt v1 配合 --mode native、ones、resume 顺序独立运行。
仅训练 actor。恢复从同一只读回放重建固定采样清单，不代表在线缓冲池可恢复。
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

from qcheck_eval import (
    CODE,
    ROOT,
    SOURCE,
    TASK,
    fingerprint,
    prepare,
    read,
    require,
    save,
    sha,
)

PLAN_SHA = "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0"
STEPS, CUT, DEMO, ONLINE, BATCH, HORIZON, SEED = 16, 8, 5399, 12353, 65, 10, 42


def imports(entry):
    # 旧 fixed_bc.py 在导入时会注册训练入口，复用其中的样本转换但不运行其入口。
    os.environ.update(
        RSI_BC_GROUP="验收", TRAIN_KEY=str(SEED), END_STEP=str(STEPS), ARM="E2"
    )
    app_run = entry.app.run
    try:
        entry.app.run = lambda *a, **kw: None
        import fixed_bc

        require(
            Path(fixed_bc.__file__).resolve() == ROOT / "fixed_bc.py",
            "固定池模块导入路径异常",
        )
        return fixed_bc
    finally:
        entry.app.run = app_run


def get_draws(manifest):
    import numpy as np

    require(sha(manifest) == PLAN_SHA, "固定清单漂移")
    data = read(manifest)
    draws = np.asarray(data["draws"]["E2"][:130], dtype=np.int32)
    require(
        draws.shape == (130, BATCH)
        and draws.min() >= 0
        and draws.max() < DEMO + ONLINE - 5,
        "起点越界",
    )
    require(
        (draws < DEMO).sum() == 6298 and (draws >= DEMO).sum() == 2152, "首轮曝光量错误"
    )
    valid = np.zeros_like(draws, dtype=bool)
    groups = data["split"]["ranges"]
    for group, n in (("train_demo", 25), ("train_online", 13)):
        require(len(groups[group]) == n, "训练轨迹数变化")
        for lo, hi in groups[group]:
            valid |= (draws >= lo) & (draws < hi)
    require(valid.all(), "起点不在训练集")
    for lo, hi in data["split"]["val_ranges"]:
        require(not ((draws >= lo) & (draws < hi)).any(), "起点包含验证轨迹")
    for key in ("val_demo", "val_online", "val_seen_online"):
        require(
            set(data["probe"][key]).isdisjoint(draws.ravel().tolist()), "训练与探针混用"
        )
    return draws[:STEPS]


def source_ids(flags):
    cfg = flags.config
    files = [
        ROOT / x
        for x in (
            "plan.json",
            "qcheck_bc.py",
            "qcheck_eval.py",
            "fixed_bc.py",
            "qmask.py",
        )
    ]
    files.extend(
        [
            CODE / "train_pi_robo.py",
            CODE / "expo_ft/agents/alg/expo_ft.py",
            SOURCE / "baseline-180/启动配置.json",
            Path(cfg.pi05_assets_dir) / cfg.pi05_asset_id / "norm_stats.json",
        ]
    )
    return {str(p): sha(p) for p in files}


def restore(folder, agent):
    import orbax.checkpoint as ocp
    from expo_ft.agents.alg.expo_ft import restore_checkpoint

    path = folder / "check" / "checkpoints"
    require(
        read(path / str(CUT) / "_CHECKPOINT_METADATA")["commit_timestamp_nsecs"] > 0,
        "恢复点尚未提交",
    )
    handlers = {key: ocp.PyTreeCheckpointHandler() for key in ("agent", "params")}
    options = ocp.CheckpointManagerOptions(
        read_only=True, create=False, enable_async_checkpointing=False
    )
    with ocp.CheckpointManager(
        str(path), item_handlers=handlers, options=options
    ) as manager:
        require(CUT in manager.all_steps(), "缺少第 8 步检查点")
        return restore_checkpoint(manager, agent, step=CUT)


def counters(agent):
    return [
        int(x.step)
        for x in (agent.critic, agent.filter_critic, agent.edit_actor, agent.temp)
    ]


def snapshot(agent, step, replay, draws, weights, folder):
    """保留可训练参数和优化器的逐叶数值，基座与目标网络保留完整字节摘要。"""
    import jax
    import numpy as np

    t = time.monotonic()
    state = agent.actor_train_state
    require(
        int(state.step) == step and state.ema_params is None, "更新计数或 EMA 设置错误"
    )
    require(counters(agent) == [0, 0, 0, 0], "BC 以外的参数发生了更新")
    trainable = state.params.filter(agent.actor.train_config.trainable_filter)
    stats = {
        "更新": step,
        "参数": fingerprint(state.params),
        "目标网络": fingerprint(agent.target_actor_params),
        "随机键": fingerprint(agent.rng),
        "其他更新": counters(agent),
        "回放键": fingerprint(replay.rng),
        "未来起点": fingerprint(draws[step:]),
        "未来权重": fingerprint(weights[step:]),
    }
    for key, tree in [("可训练参数", trainable), ("优化器", state.opt_state)]:
        stats[key] = fingerprint(tree)
        leaves = jax.tree.leaves(tree)
        require(leaves, "未找到优化器或可训练参数")
        # 采用流式读取，避免把整个状态在主存中再复制一份。
        with (folder / f"{step:02d}-{key}.npyseq").open("xb") as stream:
            for leaf in leaves:
                arr = np.asarray(jax.device_get(leaf))
                require(np.isfinite(arr).all(), f"{key}非有限数")
                np.save(
                    stream,
                    arr.astype(np.float64) if str(arr.dtype) == "bfloat16" else arr,
                    allow_pickle=False,
                )
    save(folder / f"state-{step:02d}.json", stats)
    print("验收快照", step, "秒", round(time.monotonic() - t, 2), flush=True)
    return stats


def numerics(file_a, file_b):
    import numpy as np

    total = changed = 0
    max_abs = norm2 = delta2 = 0.0
    with file_a.open("rb") as a, file_b.open("rb") as b:
        while a.peek(1):
            left, right = (
                np.load(f, allow_pickle=False).astype(np.float64, copy=False)
                for f in (a, b)
            )
            require(left.shape == right.shape, "数值对照张量形状不符")
            diff = left - right
            changed += int(np.count_nonzero(diff))
            total += left.size
            norm2 += float(np.sum(left * left))
            delta2 += float(np.sum(diff * diff))
            max_abs = max(max_abs, float(np.max(np.abs(diff), initial=0.0)))
        require(not b.peek(1), "对照张量数量不符")
    return {
        "元素数": total,
        "不一致数": changed,
        "最大绝对差": max_abs,
        "相对L2": (delta2 / norm2) ** 0.5 if norm2 > 0 else None,
        "差值L2": delta2**0.5,
    }


def contrast(ref, result, folder_ref, folder):
    summary = {
        "配置一致": ref["配置"] == result["配置"],
        "各点": {},
        "抽样或键差异": [],
        "损失或梯度差异": [],
    }
    for step, snap in result["状态"].items():
        original = ref["状态"][step]
        diff = [k for k in original if original[k] != snap[k]]
        info = {"差异": diff}
        for key in ("可训练参数", "优化器"):
            if key in diff:
                name = f"{int(step):02d}-{key}.npyseq"
                info[key] = numerics(folder_ref / name, folder / name)
        summary["各点"][step] = info
    for row in result["更新记录"]:
        index = row["更新"]
        old = ref["更新记录"][index - 1]
        require(old["更新"] == index, "参照更新顺序错误")
        for k in ("起点", "图像增强键", "权重", "训练键", "输入", "出口键"):
            if row[k] != old[k]:
                summary["抽样或键差异"].append([index, k])
        for k in ("损失", "梯度范数", "学习率"):
            if row[k] != old[k]:
                summary["损失或梯度差异"].append(
                    [index, k, old[k], row[k], abs(row[k] - old[k])]
                )
    summary["逐位一致"] = bool(
        summary["配置一致"]
        and not summary["抽样或键差异"]
        and not summary["损失或梯度差异"]
        and not any(v["差异"] for v in summary["各点"].values())
    )
    return summary


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["native", "ones", "resume"], required=True)
    parser.add_argument("--attempt", required=True)
    arg = parser.parse_args()
    require(re.fullmatch("[a-zA-Z0-9_-]+", arg.attempt), "非法编号")
    mode = arg.mode
    parent = ROOT / "checks" / arg.attempt
    out = parent / mode
    ref_mode = {"ones": "native", "resume": "ones"}.get(mode)
    ref = read(parent / ref_mode / "result.json") if ref_mode else None
    ref_dir = parent / ref_mode / ref["目录"] if ref_mode else None
    if ref_dir:
        require(
            ref_dir.resolve().parent == parent / ref_mode and ref["模式"] == ref_mode,
            "参照结果路径不符",
        )
    if (out / "result.json").exists():
        require(read(out / "result.json")["模式"] == mode, "已有结果模式不符")
        print("该模式已完成，保留结果。")
        return
    folder = out / f"trial-{time.time_ns()}"
    entry = prepare(folder)
    fixed = imports(entry)
    import jax
    import numpy as np
    from expo_ft import libero_driver

    import qmask

    draws = get_draws(ROOT / "plan.json")
    weights = np.ones((STEPS, BATCH, HORIZON), dtype=np.float32)

    def train(
        flags, tasks, agent, processor, manager, save_checkpoint, log_dir, start_step
    ):
        require(
            (len(tasks), tasks[0].id, start_step, flags.seed, flags.batch_size)
            == (1, TASK, 0, SEED, BATCH),
            "任务配置异常",
        )
        require(
            not any(
                (
                    flags.resume,
                    flags.overwrite,
                    flags.decision_enabled,
                    flags.hindsight_enabled,
                    flags.libero_eval_only,
                )
            ),
            "只允许固定池 BC",
        )
        require(
            int(agent.actor_train_state.step) == 0
            and flags.replan_steps == 5
            and agent.action_horizon == HORIZON
            and flags.fsdp_devices == 3,
            "训练配置异常",
        )
        replay = processor.replay_buffer
        require(len(replay) == DEMO, "示范条数异常")
        processor.restore(
            SOURCE / "baseline-180/runs/baseline/checkpoints", up_to_step=ONLINE
        )
        require(
            len(replay) == DEMO + ONLINE
            and replay.dataset_dict["is_success"][draws].all(),
            "回放异常",
        )
        fixed.check_batch_path(replay, agent)
        config = {
            "代码与数据": source_ids(flags),
            "批量": BATCH,
            "训练种子": SEED,
            "起点摘要": fingerprint(draws),
            "权重摘要": fingerprint(weights),
            "模型": str(flags.config.pi05_weight_loader_path),
            "分片": int(flags.fsdp_devices),
            "动作时域": HORIZON,
            "回放行数": len(replay),
        }
        require(
            ref is None or ref["配置"] == config, "参照配置或代码已改变，需分开记录"
        )
        result = {
            "模式": mode,
            "目录": folder.name,
            "配置": config,
            "状态": {},
            "更新记录": [],
        }
        initial = CUT if mode == "resume" else 0
        if mode == "resume":
            agent = restore(ref_dir, agent)
        result["状态"][str(initial)] = snapshot(
            agent, initial, replay, draws, weights, folder
        )
        if mode == "resume":
            print(
                "第 8 步恢复完全一致",
                ref["状态"][str(CUT)] == result["状态"][str(CUT)],
                flush=True,
            )
        for update in range(initial + 1, STEPS + 1):
            begin = time.monotonic()
            starts = draws[update - 1]
            weight = weights[update - 1]
            batch = fixed.fixed_batch(replay, starts, agent)
            key, aug = jax.random.split(
                jax.random.fold_in(jax.random.PRNGKey(SEED), update)
            )
            batch["image"] = agent.data_augmentation_fn(aug, batch["image"])
            digest = fingerprint(batch)
            agent = agent.replace(
                rng=jax.device_put(key, agent.actor.replicated_sharding)
            )
            if mode == "native":
                agent, info = agent.update_actor(batch)
            else:
                agent, info = qmask.masked_update(agent, batch, weight)
            loss, lr, grad = map(
                float,
                jax.device_get(
                    (info["actor_loss"], info["actor_lr"], info["actor_grad_norm"])
                ),
            )
            require(
                np.isfinite([loss, grad]).all() and np.isclose(lr, 5e-5, rtol=1e-4),
                "训练数值异常",
            )
            require(
                int(agent.actor_train_state.step) == update
                and counters(agent) == [0, 0, 0, 0],
                "更新计数错误",
            )
            row = {
                "更新": update,
                "起点": fingerprint(starts),
                "图像增强键": fingerprint(aug),
                "训练键": fingerprint(key),
                "出口键": fingerprint(agent.rng),
                "权重": fingerprint(weight),
                "输入": digest,
                "损失": loss,
                "梯度范数": grad,
                "学习率": lr,
                "训练秒": time.monotonic() - begin,
            }
            result["更新记录"].append(row)
            with (folder / "更新.jsonl").open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            print(
                "更新",
                update,
                "损失",
                loss,
                "梯度",
                grad,
                "秒",
                round(row["训练秒"], 2),
                flush=True,
            )
            if update in (CUT, STEPS):
                result["状态"][str(update)] = snapshot(
                    agent, update, replay, draws, weights, folder
                )
                if mode == "ones" and update == CUT:
                    save_checkpoint(manager, agent, CUT)
                    manager.wait_until_finished()
                    require(CUT in manager.all_steps(), "第 8 步保存失败")
        if ref:
            result["比较"] = contrast(ref, result, ref_dir, folder)
        result["passed"] = result["比较"]["逐位一致"] if ref else True
        result["秒"] = time.monotonic() - start
        save(folder / "result.json", result)
        save(out / "result.json", result)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k not in ("更新记录", "状态", "配置")
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    libero_driver.run_training = train
    entry.app.run(entry.main)


if __name__ == "__main__":
    main()
