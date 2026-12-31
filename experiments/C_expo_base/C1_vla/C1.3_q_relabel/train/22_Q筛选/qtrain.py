"""固定池 Q 分层监督对照，训练与闭环评估均在同一进程内完成。"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = Path("/trisol/output/rsi-next-task5-prep-1210")
CODE = SOURCE / "baseline-code"
GROUP = os.environ["RSI_BC_GROUP"]
sys.path.insert(0, str(CODE))
os.chdir(CODE)

import jax
import jax.numpy as jnp
import numpy as np
import train_pi_robo as main
from expo_ft import libero_driver
from expo_ft.agents.alg.batch_utils import prepare_critic_batch
from expo_ft.data.replay_buffer import _critic_key_to_storage
from expo_ft.env.libero_pro_adapter import LiberoProEnv, episode_step_limit
from expo_ft.subtasks._storage import write_json

BATCH_SIZE, DEMO_ROWS, ORIGINAL_STEPS = 65, 5399, 12353
SEED = int(os.environ["TRAIN_KEY"])
STOP = int(os.environ["END_STEP"])
CHECKS = tuple(n for n in (64, 130, 260, 520) if n <= STOP)
ARM = os.environ["ARM"]
from metrics import measure

from qmask import PLAN_SHA, fixed_draws, masked_update, sha, weights_for_run


def fixed_batch(replay, starts, agent):
    storage = replay.dataset_dict
    images, masks = {}, {}
    for camera in replay._gather_camera_keys:
        key = _critic_key_to_storage(camera)
        img = jnp.asarray(replay._gather(key, storage[key], starts))
        images[camera] = (
            img.astype(np.float32) / 255.0 * 2.0 - 1.0 if img.dtype == np.uint8 else img
        )
        masks[camera] = jnp.asarray(storage[key + "_mask"][starts])
    values = {
        key: jnp.asarray(storage[key][starts])
        for key in (
            "state",
            "tokenized_prompt",
            "tokenized_prompt_mask",
            "token_ar_mask",
            "token_loss_mask",
        )
        if key in storage
    }
    actions = jnp.asarray(storage["actions"][starts])
    values.update(
        image=images,
        image_mask=masks,
        full_actions=actions.reshape(
            len(starts), agent.action_horizon, agent.actor.model_config.action_dim
        )[..., : agent.action_dim].reshape(len(starts), -1),
    )
    jax.block_until_ready(values)
    return replay.apply_data_sharding(values, agent.data_sharding)


def check_batch_path(replay, agent):
    # 与原采样器在同一批起点上核对送进 VLA 的全部张量。
    replay.rng = jax.random.PRNGKey(42)
    key, _ = jax.random.split(replay.rng)
    candidate = np.flatnonzero(
        replay.dataset_dict["is_success"][: len(replay) - replay._replan_steps]
    )
    starts = candidate[
        np.asarray(jax.random.randint(key, (BATCH_SIZE,), 0, len(candidate)))
    ]
    raw = replay.sample_jax(BATCH_SIZE, success_only=True)
    native = replay.apply_data_sharding(
        replay._convert_to_openpi_format(raw), agent.data_sharding
    )
    native = prepare_critic_batch(
        native,
        agent.actor.model_config.action_dim,
        agent.action_dim,
        agent.state_dim,
        agent.action_horizon,
        agent.replan_steps,
        agent.critic_camera_keys,
    )
    expected = agent.actor.prepare_batch_for_actor(native)
    actual = agent.actor.prepare_batch_for_actor(fixed_batch(replay, starts, agent))
    for left, right in zip(
        jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
    print("固定起点的图像、掩码、指令、本体及动作与原 BC 路径逐张量一致", flush=True)


def evaluate_stage(agent, task, update, folder):
    begin = time.monotonic()
    if episode_step_limit(task.config, "test") != 200:
        raise ValueError("测试时限有变")
    rows = []

    class StageEnv(LiberoProEnv):
        def reset(self, init_id=None):
            observation = super().reset(init_id)
            goals = self._sim.env.parsed_problem["goal_state"]
            self.trial_goals = {goal[0].lower(): goal for goal in goals}
            if set(self.trial_goals) != {"in", "close"}:
                raise ValueError("任务 5 评估谓词异常")
            self.trial_row = {"初态": int(init_id), "入屉": None, "关屉": None, "步": 0}
            rows.append(self.trial_row)
            self.record_stages()
            return observation

        def record_stages(self):
            for key, name in (("in", "入屉"), ("close", "关屉")):
                if self.trial_row[name] is None and self._sim.env._eval_predicate(
                    self.trial_goals[key]
                ):
                    self.trial_row[name] = self.trial_row["步"]

        def step(self, action):
            result = super().step(action)
            self.trial_row["步"] += 1
            self.record_stages()
            return result

    metric = libero_driver.evaluate(
        agent.cache_infer_params(),
        [task],
        30,
        42,
        5,
        "test",
        sft_only=True,
        env_factory=StageEnv,
    )
    trials = metric["tasks"][task.id]["trials"]
    if [r["init_id"] for r in trials] != list(range(20, 50)) or metric[
        "teacher_calls"
    ] != 0:
        raise ValueError("评估初态或教师调用异常")
    if [(r["init_id"], r["steps"]) for r in trials] != [
        (r["初态"], r["步"]) for r in rows
    ]:
        raise ValueError("评估阶段与整局记录不一致")
    for row, completed in zip(rows, trials, strict=True):
        row["整任务成功"] = completed["success"]
        row["超时"] = row["步"] == 200 and not row["整任务成功"]
        row["入屉后至结束"] = (
            row["步"] - row["入屉"] if row["入屉"] is not None else None
        )
        if row["步"] > 200 or (row["整任务成功"] and row["入屉"] is None):
            raise ValueError("闭环成功与逐步事件不一致")
    result = {
        "组": GROUP,
        "训练种子": SEED,
        "评估种子": 42,
        "评估秒": time.monotonic() - begin,
        "未入屉": sum(r["入屉"] is None for r in rows),
        "入屉后未完成": sum(
            r["入屉"] is not None and not r["整任务成功"] for r in rows
        ),
        "超时": sum(r["超时"] for r in rows),
        "更新": update,
        "局数": len(rows),
        "曾入屉": sum(r["入屉"] is not None for r in rows),
        "曾关屉": sum(r["关屉"] is not None for r in rows),
        "整任务成功": sum(r["整任务成功"] for r in rows),
        "逐局": rows,
        "评估": metric,
    }
    write_json(folder / f"评估-{update:03d}.json", result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"逐局", "评估"}},
            ensure_ascii=False,
        ),
        flush=True,
    )

    return result["评估秒"]


def actor_sha(agent, full=False):
    """起点取完整 VLA 指纹，其后仅取可训练参数指纹。"""
    params = agent.actor_train_state.params
    if not full:
        params = params.filter(agent.actor.train_config.trainable_filter)
    h = hashlib.sha256()
    leaves = jax.tree.leaves(params)
    if not leaves:
        raise ValueError("没有可用的演员参数")
    for i, x in enumerate(leaves):
        arr = np.asarray(jax.device_get(x))
        if arr.dtype.hasobject:
            raise ValueError("参数指纹不可复现")
        h.update(str((i, arr.shape, str(arr.dtype))).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def verify_replay(replay, split):
    """回放每个十步窗口应由真实执行行构成，尾端只复制本局最后一步。"""
    storage = replay.dataset_dict
    actions = storage["actions"]
    h = hashlib.sha256()
    for lo, hi in split["ranges"]["train_online"]:
        if (
            not storage["dones"][lo - 1]
            or not storage["dones"][hi - 1]
            or storage["dones"][lo : hi - 1].any()
            or not storage["is_success"][lo:hi].all()
        ):
            raise ValueError("成功回放与登记的单局边界不一致")
        expected = np.minimum(np.arange(lo, hi)[:, None] + np.arange(10), hi - 1)
        actual = np.asarray(actions[lo:hi])
        np.testing.assert_array_equal(actual, actions[expected, 0])
        h.update(actual.tobytes())
    return h.hexdigest()


def run_training(
    flags, tasks, agent, processor, manager, save_checkpoint, log_dir, start_step
):
    started = time.monotonic()
    folder = Path(log_dir)
    if (
        folder.resolve() != (ROOT / "runs" / GROUP).resolve()
        or (folder / "更新.jsonl").exists()
        or (folder / "完成.json").exists()
    ):
        raise ValueError("训练目录不属于当前组或已有记录")
    if (
        len(tasks) != 1
        or tasks[0].id != "libero90_task_5"
        or (
            start_step,
            flags.seed,
            flags.batch_size,
            agent.action_horizon,
            agent.replan_steps,
        )
        != (0, 42, BATCH_SIZE, 10, 5)
        or flags.decision_enabled
        or flags.hindsight_enabled
        or flags.resume
    ):
        raise ValueError("任务5固定池的基线配置不一致")
    manifest = ROOT / "plan.json"
    if sha(manifest) != PLAN_SHA or PLAN_SHA != os.environ["PLAN_SHA"]:
        raise ValueError("固定池清单散列不一致")
    data = json.loads(manifest.read_bytes())
    draws = fixed_draws(data, SEED, STOP)
    probe = data["probe"]
    for key in ("val_demo", "val_online", "val_seen_online"):
        if not set(probe[key]).isdisjoint(draws.ravel()):
            raise ValueError("验证探针与训练集起点重合")
    factors, mask_report = weights_for_run(data, draws, ARM, SEED)
    print(
        "屏蔽预检",
        {k: v for k, v in mask_report.items() if k != "归一化倍数"},
        flush=True,
    )
    replay = processor.replay_buffer
    if len(replay) != DEMO_ROWS:
        raise ValueError(f"原回放示范有 {len(replay)} 步，期望 {DEMO_ROWS} 步")
    original = SOURCE / "baseline-180/runs/baseline/checkpoints"
    processor.restore(original, up_to_step=ORIGINAL_STEPS)
    if (
        len(replay) != DEMO_ROWS + ORIGINAL_STEPS
        or not replay.dataset_dict["is_success"][draws].all()
    ):
        raise ValueError("固定回放长度或成功标记异常")
    valid_sha = verify_replay(replay, data["split"])
    check_batch_path(replay, agent)
    cfg = flags.config
    code = [
        Path(__file__),
        ROOT / "qmask.py",
        ROOT / "metrics.py",
        CODE / "train_pi_robo.py",
        CODE / "expo_ft/libero_driver.py",
        CODE / "expo_ft/data/replay_buffer.py",
        CODE / "expo_ft/agents/alg/expo_ft.py",
    ]
    write_json(
        folder / "预检.json",
        {
            "组": GROUP,
            "屏蔽": mask_report,
            "回放行数": len(replay),
            "清单散列": PLAN_SHA,
            "评估初态": list(range(20, 50)),
            "训练种子": SEED,
            "评估种子": 42,
            "训练批量": BATCH_SIZE,
            "行号摘要": hashlib.sha256(draws.tobytes()).hexdigest(),
            "更新点": list(CHECKS),
            "基座": cfg.pi05_weight_loader_path,
            "代码散列": {p.name: sha(p) for p in code},
            "训练在线动作散列": valid_sha,
            "归一化散列": sha(
                Path(cfg.pi05_assets_dir) / cfg.pi05_asset_id / "norm_stats.json"
            ),
            "初始演员散列": actor_sha(agent, full=True),
            "初始LoRA散列": actor_sha(agent),
            "设备": [str(d) for d in jax.devices()],
            "JAX": jax.__version__,
            "NumPy": np.__version__,
        },
    )

    def diagnostic(model, n):
        stats = measure(model, replay, fixed_batch, probe, gradients=n in (130, 520))
        if int(model.actor_train_state.step) != n or not all(
            np.isfinite(v) for v in stats["loss"].values()
        ):
            raise ValueError("训练步或验证损失异常")
        stats["LoRA散列"] = actor_sha(model)
        write_json(folder / f"诊断-{n:03d}.json", stats)
        print("探针", n, stats["loss"], stats["seconds"], flush=True)
        return stats["LoRA散列"]

    def counters(policy):
        return tuple(
            int(sub.step)
            for sub in (
                policy.critic,
                policy.filter_critic,
                policy.edit_actor,
                policy.temp,
            )
        )

    if int(agent.actor_train_state.step) != 0 or counters(agent) != (0, 0, 0, 0):
        raise ValueError("必须从公共初始模型开始")
    times = {
        "预检": time.monotonic() - started,
        "训练": 0.0,
        "评估": 0.0,
        "保存": 0.0,
        "诊断": 0.0,
    }
    checkpoints = {}
    with (folder / "更新.jsonl").open("x") as log:
        for update, starts in enumerate(draws, 1):
            begin = time.monotonic()
            batch = fixed_batch(replay, starts, agent)
            key = jax.random.fold_in(jax.random.PRNGKey(SEED), update)
            key, augmentation = jax.random.split(key)
            batch["image"] = agent.data_augmentation_fn(augmentation, batch["image"])
            weights = factors[update - 1]
            agent, info = masked_update(
                agent.replace(rng=jax.device_put(key, agent.actor.replicated_sharding)),
                batch,
                weights,
            )
            loss, lr, grad = map(
                float,
                jax.device_get(
                    (info["actor_loss"], info["actor_lr"], info["actor_grad_norm"])
                ),
            )
            if not np.isfinite([loss, grad]).all() or not np.isclose(
                lr, 5e-5, rtol=1e-4
            ):
                raise ValueError(f"第 {update} 次更新损失、梯度或学习率异常")
            if int(agent.actor_train_state.step) != update or counters(agent) != (
                0,
                0,
                0,
                0,
            ):
                raise ValueError("固定池更新了非预期网络")
            elapsed = time.monotonic() - begin
            times["训练"] += elapsed
            log.write(
                json.dumps(
                    {
                        "更新": update,
                        "屏蔽曝光": int((weights == 0).sum()),
                        "有效位置最大权重": float(weights.max()),
                        "在线权重和": float(
                            weights[starts >= DEMO_ROWS].sum(dtype=np.float64)
                        ),
                        "归一化倍数": mask_report["归一化倍数"][update - 1],
                        "回退": update in mask_report["回退更新"],
                        "损失": loss,
                        "梯度范数": grad,
                        "学习率": lr,
                        "训练秒": elapsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            log.flush()
            if update == 1 or update % 8 == 0:
                print(
                    f"{GROUP} 第 {update} 次 LoRA 更新，loss={loss:.5f}，lr={lr:.6g}",
                    flush=True,
                )
            if update in CHECKS:
                if update in (130, 260, 520):
                    begin = time.monotonic()
                    save_checkpoint(manager, agent, update)
                    manager.wait_until_finished()
                    times["保存"] += time.monotonic() - begin
                begin = time.monotonic()
                checkpoints[str(update)] = diagnostic(agent, update)
                times["诊断"] += time.monotonic() - begin
                times["评估"] += evaluate_stage(agent, tasks[0], update, folder)
    write_json(
        folder / "完成.json",
        {
            "组": GROUP,
            "训练种子": SEED,
            "更新": len(draws),
            "屏蔽": mask_report,
            "Q与编辑器及温度更新": list(counters(agent)),
            "耗时秒": times,
            "总秒": time.monotonic() - started,
            "LoRA散列": checkpoints,
        },
    )


libero_driver.run_training = run_training
main.app.run(main.main)
