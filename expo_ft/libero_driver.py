"""Synchronous LIBERO control, keeping the teacher and replay prompts independent."""

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import logging
import uuid
from types import SimpleNamespace
from pathlib import Path

import numpy as np


def collect_episode(
    env,
    sample,
    replan_steps,
    budget,
    episode_id,
    record,
    *,
    menu=None,
    decide=None,
    archive=None,
    reset_id=None,
):
    """Execute actual controls. env emits o(t+1), reward(t) and the two terminal flags."""
    if replan_steps < 1 or budget < 1:
        raise ValueError("Expected positive replan interval and interaction budget")
    obs = env.reset() if reset_id is None else env.reset(init_id=reset_id)
    main = env.main_command
    menu = {"MAIN": main} if menu is None else menu
    if menu["MAIN"] != main:
        raise ValueError("Menu belongs to a different LIBERO task")
    writer = archive.begin(episode_id, obs) if archive is not None else None
    active = "MAIN"
    steps = blocks = 0
    decisions = []
    terminated = truncated = False
    while steps < budget and not (terminated or truncated):
        if decide is not None and blocks and blocks % 5 == 0:
            try:
                active = decide(obs, main, active, menu, episode_id=episode_id, step=steps)
            except (OSError, RuntimeError):
                if writer is not None:
                    writer.save_partial()
                raise
            decisions.append({"step": steps, "id": active})
        plan = np.asarray(sample({**obs, "prompt": menu[active]}))
        if plan.ndim != 2 or plan.shape[1] != 7 or len(plan) < replan_steps:
            raise ValueError(f"Invalid action plan shape {plan.shape}")
        for proposed in plan[:replan_steps]:
            if not np.isfinite(proposed).all():
                raise ValueError("Non-finite control")
            action = np.clip(proposed, -1, 1).astype(np.float32)
            replay_obs = {**obs, "prompt": main}
            obs, reward, terminated, truncated = env.step(action)
            steps += 1
            ended = bool(terminated or truncated)
            # Treat a final mid-episode budget boundary as a truncation in replay.
            record(
                dict(
                    observations=replay_obs,
                    actions=action,
                    rewards=float(reward),
                    dones=ended or steps == budget,
                    masks=float(not terminated),
                    is_hil=False,
                )
            )
            if writer is not None:
                writer.append(action, obs, float(reward), ended, float(not terminated), active, blocks)
            if ended or steps == budget:
                break
        blocks += 1
    complete = bool(terminated or truncated)
    if writer is not None:
        if complete:
            writer.seal()
        else:
            writer.save_partial()
    return dict(
        episode=episode_id,
        steps=steps,
        complete=complete,
        success=bool(terminated and reward > 0),
        decisions=decisions,
        main_command=main,
    )


def encode_aux_batch(samples, input_transforms, model_transforms, action_dim):
    """Apply the checkpoint training transforms to raw, real H-step labels exactly once."""
    if not samples:
        return None
    rows = [model_transforms(input_transforms(dict(row))) for row in samples]

    def images(key):
        array = np.stack([row["image"][key] for row in rows])
        return array.astype(np.float32) / 127.5 - 1 if array.dtype == np.uint8 else array

    data = {
        "image": {k: images(k) for k in rows[0]["image"]},
        "image_mask": {k: np.stack([r["image_mask"][k] for r in rows]) for k in rows[0]["image_mask"]},
        "full_actions": np.stack([r["actions"][..., :action_dim] for r in rows]),
    }
    for key in (
        "state",
        "tokenized_prompt",
        "tokenized_prompt_mask",
        "token_ar_mask",
        "token_loss_mask",
    ):
        if rows[0].get(key) is not None:
            data[key] = np.stack([r[key] for r in rows])
    return data


def write_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


@dataclass(frozen=True)
class TaskSpec:
    id: str
    main_command: str
    demo_path: Path
    config: SimpleNamespace


def read_tasks(manifest, defaults):
    manifest = Path(manifest).resolve()
    entries = json.loads(manifest.read_text())["tasks"]
    if not entries:
        raise ValueError("Expected at least one LIBERO task")
    tasks = []
    seen = set()
    for entry in entries:
        name = entry["id"]
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError(f"Duplicate or invalid task id {name!r}")
        seen.add(name)
        values = dict(defaults)
        values.update(entry)
        command = entry["main_command"].strip()
        if not command:
            raise ValueError(f"Empty main command for {name}")
        tasks.append(
            TaskSpec(name, command, manifest.parent / entry["demo_path"], SimpleNamespace(**values))
        )
    return tasks


def load_joint_demos(tasks, episodes_per_task):
    from expo_ft.env.libero_pro_adapter import load_demo_transitions

    rows = []
    for index, task in enumerate(tasks):
        demo = load_demo_transitions(
            task.demo_path,
            task.main_command,
            num_episodes=episodes_per_task,
            demo_ids=getattr(task.config, "demo_ids", None),
        )
        if not demo:
            raise ValueError(f"No successful training demonstrations for {task.id}")
        for row in demo:
            row["observations"] = {
                **row["observations"],
                "prompt": task.main_command,
                "rsi_task_id": index,
            }
        rows.extend(demo)
    return rows


def validate_v3_run(flags, tasks):
    """核对第三版单任务、数据分割和更新口径。"""
    if len(tasks) != 1:
        raise ValueError("第三版每个进程只训练或评估一个 LIBERO 任务")
    task = tasks[0].config
    test_ids = task.test_init_ids
    train_ids = task.train_init_ids
    if flags.libero_eval_episodes != 30 or len(test_ids) != 30 or len(set(test_ids)) != 30:
        raise ValueError("第三版须声明并评估 30 个不同的留出初态")
    if not train_ids or (task.train_suite == task.test_suite and set(train_ids) & set(test_ids)):
        raise ValueError("第三版须指定训练初态，同一套件的训练与留出初态不能重叠")
    demo_ids = getattr(task, "demo_ids", None)
    if demo_ids is None or len(demo_ids) != 30 or len(set(demo_ids)) != 30:
        raise ValueError("第三版任务清单须指定 30 条不同的示范")
    if not getattr(flags.config, "pi05_lora", False):
        raise ValueError("第三版须使用从单任务 LoRA SFT 检查点加载的 π₀.₅")
    if flags.libero_sft_only or flags.libero_eval_only:
        return
    if flags.num_data != 30:
        raise ValueError("第三版在线回放须用所列 30 条示范初始化")
    if (flags.update_type != "episode" or type(flags.num_updates) is not int or flags.num_updates < 1
            or flags.num_batch != 1 or flags.libero_update_budget != 0):
        raise ValueError("第三版在每个完整回合结束后按任务配置执行固定次数的外层更新")
    if (flags.batch_size, flags.utd_ratio) != (64, 20):
        raise ValueError("第三版每次外层更新使用 20 个 64 样本的价值小批次，以及 64 个主任务行为克隆窗口")
    if flags.sub_batch_size != 16:
        raise ValueError("第三版附加批量须设为 16")
    if flags.hindsight_enabled and (not np.isfinite(flags.lambda_sub) or flags.lambda_sub <= 0):
        raise ValueError("启用轮末重标注时，第三版辅助损失权重须为有限正数")
    if flags.max_steps < 1 or getattr(flags.config, "pi05_actor_warmup_steps", -1) != 0:
        raise ValueError("第三版须指定正数在线采集预算，并关闭在线 actor 学习率预热")
    if flags.config.n_edit_samples < 1:
        raise ValueError("第三版须启用 EXPO-FT 动作编辑器和温度更新")


def evaluate(agent, tasks, episodes, seed, replan_steps, split, *, sft_only=False, env_factory=None):
    """Use one shared learner, no teacher, and the task's declared held-out initial states."""
    import jax
    from expo_ft.env.libero_pro_adapter import ORIGINAL_LIBERO_SUITES

    if env_factory is None:
        from expo_ft.env.libero_pro_adapter import LiberoProEnv as env_factory
    results = {}
    for tid, task in enumerate(tasks):
        fresh_per_init = getattr(task.config, f"{split}_suite", None) in ORIGINAL_LIBERO_SUITES
        env = None
        trials = []
        with ExitStack() as environments:
            init_ids = getattr(task.config, f"{split}_init_ids")
            if episodes > len(init_ids):
                raise ValueError(
                    f"{task.id}: eval requests more trials than distinct {split} init rows"
                )

            def sample(obs):
                nonlocal agent
                plan, agent, _ = agent.sample_actions(
                    {**obs, "rsi_task_id": tid}, only_base_actions=sft_only
                )
                return plan

            for init_id in init_ids[:episodes]:
                # 原版 LIBERO 的重复 reset 会重采样场景外观。逐初态新建与单局 SFT 筛选一致。
                if env is None or fresh_per_init:
                    environments.close()
                    env = env_factory(task.config, split=split, seed=seed)
                    environments.callback(env.close)
                    if env.main_command != task.main_command:
                        raise ValueError(f"Evaluation task language disagrees with the manifest for {task.id}")
                key = jax.random.fold_in(jax.random.PRNGKey(seed), tid)
                agent = agent.replace(rng=jax.random.fold_in(key, int(init_id)))
                info = collect_episode(
                    env,
                    sample,
                    replan_steps,
                    task.config.max_episode_steps,
                    f"eval-{tid}-{init_id}",
                    lambda row: None,
                    reset_id=init_id,
                )
                logging.info(
                    "LIBERO %s %s init=%s success=%s steps=%s",
                    split,
                    task.id,
                    init_id,
                    info["success"],
                    info["steps"],
                )
                trials.append(
                    {
                        "init_id": int(init_id),
                        "steps": info["steps"],
                        "success": info["success"],
                        "command": info["main_command"],
                    }
                )
        successes = sum(r["success"] for r in trials)
        results[task.id] = dict(
            trials=trials,
            successes=successes,
            episodes=len(trials),
            success_rate=successes / len(trials),
        )
    return dict(
        tasks=results,
        macro_success_rate=float(np.mean([x["success_rate"] for x in results.values()])),
        teacher_calls=0,
        sft_only=sft_only,
        split=split,
    )


def run_training(flags, tasks, agent, processor, manager, save_checkpoint, log_dir, start_step):
    """LIBERO synchronous host loop. All task episodes update the same EXPOLearner."""
    import jax
    from expo_ft.data.replay_buffer import save_replay_buffer_transition
    from expo_ft.env.libero_pro_adapter import LiberoProEnv
    from expo_ft.subtasks import EpisodeArchive, Teacher
    from expo_ft.subtasks.teacher import DECISION_API, DECISION_MODEL

    experiment_v3 = getattr(flags, "libero_experiment_v3", False)
    out = Path(log_dir)
    if getattr(flags, "libero_sft_only", False):
        write_json(
            out / "sft-evaluation.json",
            evaluate(
                agent,
                tasks,
                flags.libero_eval_episodes,
                flags.seed,
                flags.replan_steps,
                "test",
                sft_only=True,
            ),
        )
        return
    resume_file = out / f"host-{start_step}.json"
    identity = hashlib.sha256(Path(flags.libero_manifest).read_bytes()).hexdigest()
    # Match update regime, task ordering, and SFT initialization when resuming.
    update_budget = getattr(flags, "libero_update_budget", 0)
    settings = dict(
        update_budget=update_budget,
        manifest=identity,
        tasks=[t.id for t in tasks],
        seed=flags.seed,
        offline_ratio=getattr(flags, "offline_ratio", 0),
        num_data=getattr(flags, "num_data", 0),
        checkpoint_buffer=flags.checkpoint_buffer,
        assets_dir=str(getattr(flags.config, "pi05_assets_dir", "")),
        asset_id=str(getattr(flags.config, "pi05_asset_id", "")),
        sft=str(flags.config.pi05_weight_loader_path),
        config=flags.config.pi05_config_name,
        actor_warmup_steps=getattr(flags.config, "pi05_actor_warmup_steps", -1),
        replan=flags.replan_steps,
        decision=flags.decision_enabled,
        hindsight=flags.hindsight_enabled,
        lambda_sub=flags.lambda_sub,
        batch=flags.batch_size,
        utd=flags.utd_ratio,
        sub_batch=flags.sub_batch_size,
        round_episodes=flags.num_batch,
        update_type=flags.update_type,
        num_updates=flags.num_updates,
        step_interval=flags.step_interval,
    )
    if experiment_v3:
        settings.pop("step_interval")
        settings.update(experiment_version=3, pi05_lora=getattr(flags.config, "pi05_lora", False))
    state = dict(
        step=0,
        episode=0,
        updates=0,
        attempted_since=0,
        eligible_episodes=0,
        completed=[[] for _ in tasks],
        labels={},
        versions=[None for _ in tasks],
        settings=settings,
    )
    if experiment_v3:
        state.update(used_critic_samples=0, used_main_windows=0, used_aux_windows=0, last_losses={},
                     optimizer_updates=dict(critic=0, actor=0, editor=0, temperature=0))
    aux_rng = np.random.default_rng(flags.seed + 43)
    if start_step:
        state = json.loads(resume_file.read_text())
        keys = (
            ("manifest", "tasks", "sft", "config", "assets_dir", "asset_id", "replan", "pi05_lora")
            if flags.libero_eval_only
            else settings
        )
        if (any(state["settings"].get(k) != settings.get(k) for k in keys)
                or state["settings"].get("experiment_version") != settings.get("experiment_version")
                or state["step"] != start_step):
            raise ValueError("LIBERO checkpoint and run configuration disagree")
        aux_rng.bit_generator.state = state["aux_rng"]
    elif (out / "episodes.jsonl").exists():
        raise FileExistsError("Use a new run_name or resume the existing LIBERO run")
    if flags.libero_eval_only:
        if not start_step:
            raise ValueError("Evaluation-only requires a restored trained checkpoint")
        write_json(
            out / "evaluation.json",
            evaluate(agent, tasks, flags.libero_eval_episodes, flags.seed, flags.replan_steps, "test"),
        )
        return
    if flags.decision_enabled:
        # Older host checkpoints predate the Decisions route. Their accepted episodes
        # retain their original teacher, and subsequent resumes keep this boundary.
        state["settings"].setdefault("decision_route", {
            "api": DECISION_API, "model": DECISION_MODEL, "after_step": start_step,
        })
    log_path = out / "episodes.jsonl"
    if start_step:
        # A failed attempt can already have immutable teacher receipts and sealed
        # episodes beyond the committed Orbax step. Use fresh IDs for the new work.
        state["attempt"] = uuid.uuid4().hex
        if log_path.exists():
            lines = log_path.read_bytes().splitlines(keepends=True)
            kept = []
            for line in lines:
                try:
                    item = json.loads(line)
                except (UnicodeDecodeError, ValueError):
                    break
                if item["step"] > start_step:
                    break
                kept.append(line)
            if len(kept) < len(lines):
                log_path.rename(out / f"episodes-before-{state['attempt']}.jsonl")
                log_path.write_bytes(b"".join(kept))
        for name, rng in state.get("replay_rngs", {}).items():
            getattr(processor, name).rng = jax.numpy.asarray(rng, dtype=jax.numpy.uint32)
    elif not experiment_v3:
        write_json(
            out / "sft-baseline.json",
            evaluate(agent, tasks, 1, flags.seed, flags.replan_steps, "train", sft_only=True),
        )
    enabled = flags.decision_enabled or flags.hindsight_enabled
    if enabled and experiment_v3:
        from expo_ft.subtasks.teacher import ASTRA_62_MODEL

        teacher = Teacher(root=out, model=ASTRA_62_MODEL, v3_horizon=agent.action_horizon)
    else:
        teacher = Teacher(root=out) if enabled else None
    menus, archives = [], []
    for i, task in enumerate(tasks):
        menu = teacher.build_menu(task.main_command) if enabled else {"MAIN": task.main_command}
        menus.append(menu)
        archive = (
            EpisodeArchive(
                out / "trajectories" / str(i), task.main_command, menu,
                horizon=agent.action_horizon, require_trainable=experiment_v3,
            )
            if flags.hindsight_enabled
            else None
        )
        if archive is not None and state["versions"][i] is not None:
            archive.restore(state["versions"][i])
        archives.append(archive)
    combine_rng = jax.random.PRNGKey(flags.seed + 100)
    if start_step:
        combine_rng = np.asarray(state["combine_rng"], np.uint32)

    def publish(i):
        report = archives[i].publish(teacher, state["completed"][i])
        state["versions"][i] = report["version"]
        state["labels"][tasks[i].id] = report

    def optimizer_steps(learner):
        return jax.device_get(dict(critic=learner.critic.step, actor=learner.actor_train_state.step,
                                   editor=learner.edit_actor.step, temperature=learner.temp.step))

    def update(count):
        nonlocal agent, combine_rng
        if update_budget:
            count = min(count, update_budget - state["updates"])
        for _ in range(count):
            batch, main, combine_rng = processor.next_batch(combine_rng)
            if main is None:
                raise RuntimeError(
                    "Success replay unexpectedly empty; verify the loaded main-command demonstrations"
                )
            if experiment_v3 and (len(batch["actions"]) != flags.batch_size * flags.utd_ratio
                                  or len(main["actions"]) != flags.batch_size):
                raise RuntimeError("第三版更新未取得一整批主任务回放与行为克隆样本")
            steps_before = optimizer_steps(agent) if experiment_v3 else None
            raw = []
            available = [
                archive for archive in archives if archive is not None and archive.window_count
            ]
            if available and flags.lambda_sub > 0:
                # Choose uniformly across all cumulative eligible windows of all tasks.
                sizes = np.array([a.window_count for a in available], np.float64)
                counts = aux_rng.multinomial(flags.sub_batch_size, sizes / sizes.sum())
                for archive, n in zip(available, counts):
                    if n:
                        raw.extend(archive.sample(int(n), aux_rng))
            # sample_actions leaves the RNG on the inference device; training runs on the full mesh.
            agent = agent.replace(rng=jax.device_put(agent.rng, agent.actor.replicated_sharding))
            if getattr(agent, "_infer_cache", None) is not None:
                agent = agent.replace(_infer_cache=None)
            if raw:
                if not experiment_v3:
                    main = jax.tree.map(lambda a: a[: flags.batch_size - len(raw)], main)
                sub = encode_aux_batch(
                    raw,
                    agent.actor.input_transforms,
                    agent.actor.input_model_transforms,
                    agent.action_dim,
                )
                agent, metrics = agent.update(
                    agent,
                    batch,
                    flags.utd_ratio,
                    main,
                    sub_actor_batch=sub,
                    lambda_sub=flags.lambda_sub,
                )
            else:
                agent, metrics = agent.update(agent, batch, flags.utd_ratio, main)
            # Surface numerical failures before treating a parameter update as complete.
            losses = {
                k: float(v)
                for k, v in jax.device_get(metrics).items()
                if k.endswith("loss") and np.ndim(v) == 0
            }
            if not all(np.isfinite(v) for v in losses.values()):
                raise FloatingPointError(f"Non-finite training loss at step {state['step']}: {losses}")
            if experiment_v3:
                completed = {k: int(v) - int(steps_before[k]) for k, v in optimizer_steps(agent).items()}
                if completed != dict(critic=flags.utd_ratio, actor=1, editor=1, temperature=1):
                    raise RuntimeError(f"第三版优化器步数不符合协议：{completed}")
                for name, steps in completed.items():
                    state["optimizer_updates"][name] += steps
                state["used_critic_samples"] += len(batch["actions"])
                state["used_main_windows"] += len(main["actions"])
            if flags.hindsight_enabled:
                state["used_aux_windows"] = state.get("used_aux_windows", 0) + len(raw)
            state["updates"] += 1
            state["last_losses"] = losses

    def updates_due():
        if flags.num_updates:
            state["attempted_since"] = 0
            return flags.num_updates
        count, state["attempted_since"] = divmod(state["attempted_since"], flags.step_interval)
        return count

    def checkpoint():
        state["replay_rngs"] = {}
        for name in ("replay_buffer", "offline_replay_buffer"):
            buffer = getattr(processor, name, None)
            if buffer is not None and hasattr(buffer, "rng"):
                state["replay_rngs"][name] = np.asarray(buffer.rng).tolist()
        state["aux_rng"] = aux_rng.bit_generator.state
        state["combine_rng"] = np.asarray(combine_rng).tolist()
        write_json(out / f"host-{state['step']}.json", state)
        save_checkpoint(manager, agent, state["step"])
        manager.wait_until_finished()

    while state["step"] < flags.max_steps:
        ep = state["episode"]
        tid = ep % len(tasks)
        task = tasks[tid]
        env = LiberoProEnv(task.config, split="train", seed=flags.seed + ep)
        episode_id = f"ep-{ep:09d}"
        if "attempt" in state:
            episode_id += "-" + state["attempt"]
        processor.on_episode_start()

        def sample(obs):
            nonlocal agent
            if obs["prompt"] == "" or env.main_command != task.main_command:
                raise ValueError(f"Training BDDL language disagrees with the manifest for {task.id}")
            plan, agent, _ = agent.sample_actions({**obs, "rsi_task_id": tid})
            return plan

        def record(row):
            state["step"] += 1
            if not experiment_v3:
                state["attempted_since"] += 1
            row["observations"]["rsi_task_id"] = tid
            processor.insert_transition(row)
            if flags.checkpoint_buffer:
                save_replay_buffer_transition(out / "checkpoints", row, step=state["step"])
            if not experiment_v3 and flags.update_type == "step" and ep >= 10 and state["step"] >= flags.batch_size:
                if flags.num_updates or state["step"] % flags.step_interval == 0:
                    update(flags.num_updates or 1)

        try:
            info = collect_episode(
                env,
                sample,
                flags.replan_steps,
                flags.max_steps - state["step"],
                episode_id,
                record,
                menu=menus[tid],
                decide=teacher.decision if flags.decision_enabled else None,
                archive=archives[tid],
            )
        finally:
            env.close()
        processor.on_episode_done(info["success"])
        state["episode"] += 1
        if info["complete"]:
            state["completed"][tid].append(episode_id)
        if flags.hindsight_enabled:
            if experiment_v3:
                if info["complete"]:
                    publish(tid)
            elif state["step"] == flags.max_steps:
                for i, ids in enumerate(state["completed"]):
                    if ids:
                        publish(i)
            elif info["complete"] and len(state["completed"][tid]) % flags.num_batch == 0:
                publish(tid)
        if experiment_v3:
            if info["complete"]:
                update(flags.num_updates)
        elif info["complete"] and ep >= 10 and state["step"] >= flags.batch_size:
            if flags.update_type == "episode":
                update(updates_due())
            elif flags.update_type == "batch":
                state["eligible_episodes"] += 1
                if state["eligible_episodes"] >= flags.num_batch:
                    update(updates_due())
                    state["eligible_episodes"] = 0
        elif ep < 10:
            state["attempted_since"] = 0
        info.update(task=task.id, task_index=tid, step=state["step"], updates=state["updates"])
        if experiment_v3:
            info.update({key: state[key] for key in (
                "used_critic_samples", "used_main_windows", "used_aux_windows", "optimizer_updates",
            )})
        with log_path.open("a") as log:
            log.write(json.dumps(info) + "\n")
        if flags.checkpoint_model and (
            state["step"] == flags.max_steps
            or (
                flags.checkpoint_interval
                and state["step"] - state.get("last_save", start_step) >= flags.checkpoint_interval
            )
        ):
            state["last_save"] = state["step"]
            checkpoint()
    if not experiment_v3 and not state["updates"]:
        raise RuntimeError(
            "No online updates occurred. Increase interaction budget beyond the EXPO-FT learner warm-up."
        )
    if update_budget and state["updates"] != update_budget:
        raise RuntimeError(
            f"Expected {update_budget} online updates, got {state['updates']}; increase max_steps"
        )
    write_json(
        out / "evaluation.json",
        evaluate(agent, tasks, flags.libero_eval_episodes, flags.seed, flags.replan_steps, "test"),
    )
    decided = {"total": 0, "subcommand": 0, "fallback": {}}
    if flags.decision_enabled:
        accepted = {row["episode"]: row["step"] for row in map(json.loads, log_path.read_text().splitlines())}
        cutover = state["settings"]["decision_route"]["after_step"]
        receipts = {}
        for path in (out / "teacher" / "decisions").glob("*.json"):
            receipt = json.loads(path.read_text())
            episode = receipt["episode"]
            if episode in accepted:
                slot = (episode, receipt["step"])
                # If both transports left receipts, count the one used by this episode.
                matches_route = (receipt.get("api") == DECISION_API) == (accepted[episode] > cutover)
                if slot not in receipts or matches_route:
                    receipts[slot] = receipt
        for receipt in receipts.values():
            decided["total"] += 1
            decided["subcommand"] += int(receipt["id"] != "MAIN")
            if receipt["failure"]:
                by_reason = decided["fallback"]
                by_reason[receipt["failure"]] = by_reason.get(receipt["failure"], 0) + 1
    summary = {key: state[key] for key in ("step", "episode", "updates", "settings", "versions", "labels", "last_losses")}
    summary.update(used_aux_windows=state.get("used_aux_windows", 0), decisions=decided)
    if experiment_v3:
        summary.update(
            completed_episodes=sum(map(len, state["completed"])),
            env_steps_per_outer_update=state["step"] / state["updates"] if state["updates"] else None,
            used_critic_samples=state["used_critic_samples"],
            used_main_windows=state["used_main_windows"],
            optimizer_updates=state["optimizer_updates"],
        )
    write_json(out / "training-summary.json", summary)
