"""Synchronous LIBERO control, keeping the teacher and replay prompts independent."""

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import logging
import os
import shutil
import time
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
    decision_interval_blocks=5,
    decide_on_reset=False,
    guide=None,
    archive=None,
    reset_id=None,
    timeout_target=None,
):
    """Execute actual controls. env emits o(t+1), reward(t) and the two terminal flags."""
    if replan_steps < 1 or budget < 1:
        raise ValueError("Expected positive replan interval and interaction budget")
    if decision_interval_blocks < 1:
        raise ValueError("Teacher decision interval must be positive")
    if guide is not None and (decide is not None or archive is not None):
        raise ValueError("逐块自由生成只用于独立评估，不能混用固定菜单选令或重标注")
    if timeout_target not in (None, "terminal_zero", "legacy_skip"):
        raise ValueError(f"Unknown timeout_target {timeout_target}")
    end_reason = None
    obs = env.reset() if reset_id is None else env.reset(init_id=reset_id)
    main = env.main_command
    menu = {"MAIN": main} if menu is None else menu
    if menu["MAIN"] != main:
        raise ValueError("Menu belongs to a different LIBERO task")
    writer = archive.begin(episode_id, obs) if archive is not None else None
    active = "MAIN"
    steps = blocks = 0
    decisions = []
    history, block_prompts = [], []
    terminated = truncated = False
    while steps < budget and not (terminated or truncated):
        refresh = decide is not None and (decide_on_reset or blocks > 0) and blocks % decision_interval_blocks == 0
        if refresh:
            try:
                active = decide(obs, main, active, menu, episode_id=episode_id, step=steps)
            except (OSError, RuntimeError):
                if writer is not None:
                    writer.save_partial()
                raise
            decisions.append({"step": steps, "id": active})
        # active 属于当前回合，非选令块继续使用上次选中的指令。
        instruction = menu[active]
        if guide is not None:
            instruction = guide(obs, main, episode_id=episode_id, step=steps, history=history)
            history.append(dict(step=steps, observation=obs, instruction=instruction))
        if guide is not None or decide is not None:
            block_prompts.append(dict(step=steps, instruction=instruction, queried=guide is not None or refresh))
        plan = np.asarray(sample({**obs, "prompt": instruction}))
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
            if terminated:
                end_reason = "success" if reward > 0 else "terminal_failure"
            elif truncated:
                end_reason = "task_timeout"
            elif steps == budget:
                end_reason = "budget_cut"
            timeout_terminal = truncated and not terminated and timeout_target == "terminal_zero"
            record(
                dict(
                    observations=replay_obs,
                    actions=action,
                    rewards=0.0 if timeout_terminal else float(reward),
                    dones=ended or steps == budget,
                    masks=float(not (terminated or timeout_terminal)),
                    **({"end_reason": end_reason, "terminated": bool(terminated), "truncated": bool(truncated)}
                       if end_reason and timeout_target is not None else {}),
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
        **({"block_prompts": block_prompts} if block_prompts else {}),
        main_command=main,
        **({"end_reason": end_reason} if timeout_target is not None else {}),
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


def _validate_single_task(flags, tasks, *, batch_size=64, sub_batch_size=16, sft_eval_episodes=30):
    if len(tasks) != 1:
        raise ValueError("单任务协议每个进程只训练或评估一个 LIBERO 任务")
    task = tasks[0].config
    test_ids = task.test_init_ids
    train_ids = task.train_init_ids
    if len(test_ids) != 30 or len(set(test_ids)) != 30:
        raise ValueError("单任务协议须声明并评估 30 个不同的留出初态")
    eval_episodes = sft_eval_episodes if flags.libero_sft_only else 30
    if flags.libero_eval_episodes != eval_episodes:
        raise ValueError(f"单任务协议的本阶段须评估 {eval_episodes} 局")
    if not train_ids or (task.train_suite == task.test_suite and set(train_ids) & set(test_ids)):
        raise ValueError("单任务协议须指定训练初态，同一套件的训练与留出初态不能重叠")
    demo_ids = getattr(task, "demo_ids", None)
    if demo_ids is None or len(demo_ids) != 30 or len(set(demo_ids)) != 30:
        raise ValueError("单任务协议任务清单须指定 30 条不同的示范")
    guided = getattr(flags, "libero_sft_guided", False)
    if guided and (not flags.libero_sft_only or not getattr(flags, "libero_experiment_v4", False)
                   or getattr(flags.config, "pi05_lora", None) is not False):
        raise ValueError("逐块引导评估必须使用官方 π₀.₅ LIBERO 参数并关闭 LoRA")
    if not guided and not getattr(flags.config, "pi05_lora", False):
        raise ValueError("单任务协议须使用从单任务 LoRA SFT 检查点加载的 π₀.₅")
    if flags.libero_sft_only or flags.libero_eval_only:
        return
    if flags.num_data != 30:
        raise ValueError("单任务协议在线回放须用所列 30 条示范初始化")
    if (flags.batch_size, flags.utd_ratio) != (batch_size, 20):
        raise ValueError(f"单任务协议每次外层更新使用 20 个 {batch_size} 样本的价值小批次，以及 {batch_size} 个主任务行为克隆窗口")
    if flags.sub_batch_size != sub_batch_size:
        raise ValueError(f"单任务协议附加批量须设为 {sub_batch_size}")
    if flags.hindsight_enabled and (not np.isfinite(flags.lambda_sub) or flags.lambda_sub <= 0):
        raise ValueError("启用轮末重标注时，单任务协议辅助损失权重须为有限正数")
    if flags.max_steps < 1 or getattr(flags.config, "pi05_actor_warmup_steps", -1) != 0:
        raise ValueError("单任务协议须指定正数在线采集预算，并关闭在线 actor 学习率预热")
    if flags.config.n_edit_samples < 1:
        raise ValueError("单任务协议须启用 EXPO-FT 动作编辑器和温度更新")


def validate_v3_run(flags, tasks):
    _validate_single_task(flags, tasks)
    if flags.libero_sft_only or flags.libero_eval_only:
        return
    if (flags.update_type != "episode" or type(flags.num_updates) is not int or flags.num_updates < 1
            or flags.num_batch != 1 or flags.libero_update_budget != 0):
        raise ValueError("第三版在每个完整回合结束后按任务配置执行固定次数的外层更新")


def validate_v4_run(flags, tasks):
    from expo_ft.env.libero_gpu import SIX_GPU_BOTH
    from expo_ft.env.libero_pro_adapter import episode_step_limit

    batch_size, sub_batch_size = 65, 15
    if flags.fsdp_devices == SIX_GPU_BOTH["fsdp_devices"]:
        if flags.libero_sft_only or not (flags.libero_eval_only or (flags.decision_enabled and flags.hindsight_enabled)):
            raise ValueError("六卡配置只用于第四版双开及其终测")
        batch_size = SIX_GPU_BOTH["batch_size"]
        sub_batch_size = SIX_GPU_BOTH["sub_batch_size"]
    elif flags.fsdp_devices not in (3, 5):
        raise ValueError("第四版正式运行使用三卡或五卡，双开可指定六卡")
    sft_eval_episodes = 30 if getattr(flags, "libero_sft_holdout", False) else 10
    _validate_single_task(flags, tasks, batch_size=batch_size, sub_batch_size=sub_batch_size,
                          sft_eval_episodes=sft_eval_episodes)
    if getattr(tasks[0].config, "fsdp_devices", flags.fsdp_devices) != flags.fsdp_devices:
        raise ValueError("任务清单分片数与训练参数不符")
    if len(set(tasks[0].config.train_init_ids)) < 10:
        raise ValueError("第四版 SFT 门槛需要 10 个不同的训练初态")
    for split in ("train", "test"):
        episode_step_limit(tasks[0].config, split)
    if flags.libero_sft_only or flags.libero_eval_only:
        return
    if (flags.update_type != "episode" or flags.num_updates != 0 or flags.num_batch != 1
            or flags.step_interval != 40 or flags.libero_update_budget != 0
            or flags.warmup_complete_episodes not in (0, 10)):
        raise ValueError("第四版按完整回合结算，每 40 步更新一次，预热可取 10 局或 0 局")
    if getattr(flags, "offline_ratio", 0) != 0:
        raise ValueError("第四版将示范与在线转移置于同一持久回放")
    if getattr(flags.config, "valids_keep_terminal_windows", False):
        raise ValueError("第四版须屏蔽未执行满的末端动作窗")
    if flags.timeout_target not in ("legacy_skip", "terminal_zero"):
        raise ValueError("未知的超时目标模式")


def settle_v4_episode(state, info, warmup, interval):
    """只用本回合真实执行步结算；预算残局与预热控制步不产生更新。"""
    if not info["complete"]:
        state["budget_cut_steps"] += info["steps"]
        return 0
    state["completed_episodes"] += 1
    state["online_successes"] += int(info["success"])
    if state["completed_episodes"] <= warmup:
        state["warmup_steps"] += info["steps"]
        return 0
    state["eligible_steps"] += info["steps"]
    count, state["update_remainder"] = divmod(state["update_remainder"] + info["steps"], interval)
    return count


def evaluate(agent, tasks, episodes, seed, replan_steps, split, *, sft_only=False, env_factory=None, guide=None):
    """用同一组初态与噪声评估。逐块教师仅用于冻结 SFT 的训练初态对照。"""
    import jax
    from expo_ft.env.libero_pro_adapter import ORIGINAL_LIBERO_SUITES, episode_step_limit

    if guide is not None and (not sft_only or split != "train"):
        raise ValueError("逐块教师仅用于 SFT 训练初态对照")
    if env_factory is None:
        from expo_ft.env.libero_pro_adapter import LiberoProEnv as env_factory
    results = {}
    teacher_calls = 0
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
                    episode_step_limit(task.config, split),
                    f"guided-{task.id}-{seed}-{init_id}" if guide else f"eval-{tid}-{init_id}",
                    lambda row: None,
                    reset_id=init_id,
                    guide=guide,
                )
                if guide is not None:
                    if not info["complete"]:
                        raise ValueError("全引导评估出现未完成的回合")
                    teacher_calls += len(info["block_prompts"])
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
                        **({"block_prompts": info["block_prompts"]} if guide is not None else {}),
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
        teacher_calls=teacher_calls,
        sft_only=sft_only,
        split=split,
    )


def isolate_v4_uncommitted(out, start_step, attempt):
    """只移动未进入 Orbax 提交的回放和旁车，教师账本与不可变轨迹保留原位。"""
    evidence = out / "uncommitted" / attempt
    active = out / "checkpoints" / "buffers"
    if active.is_dir() and not start_step:
        evidence.mkdir(parents=True, exist_ok=True)
        active.rename(evidence / "buffers")
    elif active.is_dir():
        for path in active.iterdir():
            slot = path.name.split(".", 1)[0]
            if slot.isdigit() and int(slot) > start_step:
                dest = evidence / "buffers"
                dest.mkdir(parents=True, exist_ok=True)
                path.rename(dest / path.name)
    for host in out.glob("host-*.json"):
        slot = host.stem.removeprefix("host-")
        if slot.isdigit() and int(slot) > start_step:
            evidence.mkdir(parents=True, exist_ok=True)
            host.rename(evidence / host.name)
    for name in ("training-summary.json", "evaluation.json"):
        path = out / name
        if path.is_file():
            evidence.mkdir(parents=True, exist_ok=True)
            path.rename(evidence / name)


def training_budget_reached(state, max_steps, episode_budget):
    if episode_budget:
        return state["completed_episodes"] >= episode_budget
    return state["step"] >= max_steps


def run_training(flags, tasks, agent, processor, manager, save_checkpoint, log_dir, start_step):
    """LIBERO synchronous host loop. All task episodes update the same EXPOLearner."""
    import jax
    from expo_ft.env.libero_pro_adapter import LiberoProEnv
    from expo_ft.subtasks import EpisodeArchive, Teacher
    from expo_ft.subtasks.teacher import DECISION_API, DECISION_MODEL, require_v4_menu_approval

    if flags.checkpoint_buffer:
        from expo_ft.data.replay_buffer import save_replay_buffer_transition

    experiment_v3 = getattr(flags, "libero_experiment_v3", False)
    experiment_v4 = getattr(flags, "libero_experiment_v4", False)
    single_task = experiment_v3 or experiment_v4
    episode_budget = getattr(flags, "libero_episode_budget", 0)
    filtered = experiment_v4 and flags.config.td_candidate_mode == "filtered_seed"

    performance = dict(infer_cache_refreshes=0, infer_cache_logical_bytes=0, infer_cache_seconds=0.0,
                       outer_update_seconds=0.0)

    def rollout_agent(learner):
        if experiment_v4 and learner._infer_cache is None:
            start = time.perf_counter()
            learner = learner.cache_infer_params()
            cache = jax.block_until_ready(learner._infer_cache)
            performance["infer_cache_refreshes"] += 1
            performance["infer_cache_seconds"] += time.perf_counter() - start
            # 数组逻辑字节数；同设备复用及分片互传的实际总线流量由 profiler 测量。
            performance["infer_cache_logical_bytes"] += sum(getattr(x, "nbytes", 0) for x in jax.tree.leaves(cache))
        return learner

    out = Path(log_dir)
    if getattr(flags, "libero_sft_only", False):
        with ExitStack() as session:
            options = {}
            if getattr(flags, "libero_sft_guided", False):
                from expo_ft.subtasks.teacher import ASTRA_62_MODEL

                teacher = Teacher(root=out, model=ASTRA_62_MODEL, transport="platform_proxy")
                session.callback(teacher.close)
                options["guide"] = teacher.guide
            split = "train" if experiment_v4 and not getattr(flags, "libero_sft_holdout", False) else "test"
            result = evaluate(rollout_agent(agent), tasks, flags.libero_eval_episodes,
                              flags.seed, flags.replan_steps, split, sft_only=True, **options)
        if experiment_v4:
            result["performance"] = performance
            result["policy"] = "official_pi05_libero" if options else "expert_lora_sft"
        write_json(out / "sft-evaluation.json", result)
        return
    enabled = flags.decision_enabled or flags.hindsight_enabled
    approved_menu = None
    menu_approval = os.environ.get("RSI_V4_MENU_APPROVAL")
    if experiment_v4 and enabled and not flags.libero_eval_only:
        approved_menu = require_v4_menu_approval(out, tasks[0].main_command, menu_approval)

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
    decision_interval_blocks = 5
    if experiment_v4:
        if approved_menu is not None:
            settings["teacher_menu_approval"] = menu_approval
        if getattr(flags, "fsdp_devices", 5) != 5:
            settings["fsdp_devices"] = flags.fsdp_devices
        settings.update(experiment_version=4, pi05_lora=flags.config.pi05_lora,
                        warmup_complete_episodes=flags.warmup_complete_episodes,
                        timeout_target=flags.timeout_target, max_steps=flags.max_steps,
                        teacher_transport="platform_proxy", td_candidate_mode=flags.config.td_candidate_mode,
                        filter_N=getattr(flags.config, "filter_N", None),
                        filter_num_qs=getattr(flags.config, "filter_num_qs", None),
                        filter_n_edit=getattr(flags.config, "filter_n_edit", None),
                        filter_temperature=getattr(flags.config, "filter_temperature", None))
    if episode_budget:
        settings["episode_budget"] = episode_budget
        settings["replay_step_capacity"] = settings.pop("max_steps")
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
    if single_task:
        state.update(used_critic_samples=0, used_main_windows=0, used_aux_windows=0, last_losses={},
                     optimizer_updates=dict(critic=0, actor=0, editor=0, temperature=0))
    if experiment_v4:
        state.update(completed_episodes=0, online_successes=0, eligible_steps=0, warmup_steps=0,
                     update_remainder=0, budget_cut_steps=0, filter_skipped_updates=0,
                     filter_valid_rows=0, td_denoised_trajectories=0)
        state.update(performance=performance, draw_counts={})
        if filtered:
            state["optimizer_updates"]["filter"] = 0
    restart_from_sft = experiment_v4 and getattr(flags, "resume", False) and not start_step and not flags.libero_eval_only
    if experiment_v4 and not flags.libero_eval_only:
        identity_path = out / "v4-host-settings.json"
        previous = json.loads(identity_path.read_text()) if identity_path.exists() else None
        # 旧断点延续原本的首次选令时间，避免同一条曲线中途改协议。
        if flags.decision_enabled:
            if previous is None:
                settings.update(decide_on_reset=True, decision_interval_blocks=1)
            else:
                for key in ("decide_on_reset", "decision_interval_blocks"):
                    if key in previous:
                        settings[key] = previous[key]
            decision_interval_blocks = settings.get("decision_interval_blocks", 5)
        if previous is not None:
            if previous != settings:
                raise ValueError("第四版续训配置与本组首次启动记录不符")
        else:
            has_history = (out / "episodes.jsonl").exists() or any((out / "checkpoints" / "buffers").glob("*.pkl"))
            if restart_from_sft and has_history:
                raise ValueError("零断点恢复缺少第四版配置身份，无法核对已有回放")
            write_json(identity_path, settings)
    aux_rng = np.random.default_rng(flags.seed + 43)
    if start_step:
        state = json.loads(resume_file.read_text())
        keys = (
            ("manifest", "tasks", "sft", "config", "assets_dir", "asset_id", "replan", "pi05_lora")
            if flags.libero_eval_only
            else settings
        )
        if flags.libero_eval_only and experiment_v4:
            keys = (*keys, "td_candidate_mode", "filter_N", "filter_num_qs", "filter_n_edit", "filter_temperature")
        if (any(state["settings"].get(k) != settings.get(k) for k in keys)
                or state["settings"].get("experiment_version") != settings.get("experiment_version")
                or state["step"] != start_step):
            raise ValueError("LIBERO checkpoint and run configuration disagree")
        aux_rng.bit_generator.state = state["aux_rng"]
        if experiment_v4:
            performance = state["performance"]
    elif (out / "episodes.jsonl").exists() and not restart_from_sft:
        raise FileExistsError("Use a new run_name or resume the existing LIBERO run")
    if flags.libero_eval_only:
        if not start_step:
            raise ValueError("Evaluation-only requires a restored trained checkpoint")
        write_json(
            out / "evaluation.json",
            evaluate(rollout_agent(agent), tasks, flags.libero_eval_episodes, flags.seed, flags.replan_steps, "test"),
        )
        return
    if flags.decision_enabled:
        # Older host checkpoints predate the Decisions route. Their accepted episodes
        # retain their original teacher, and subsequent resumes keep this boundary.
        state["settings"].setdefault("decision_route", {
            "api": DECISION_API, "model": DECISION_MODEL, "after_step": start_step,
        })
    log_path = out / "episodes.jsonl"
    if start_step or restart_from_sft:
        # A failed attempt can already have immutable teacher receipts and sealed
        # episodes beyond the committed Orbax step. Use fresh IDs for the new work.
        state["attempt"] = uuid.uuid4().hex
        if experiment_v4:
            isolate_v4_uncommitted(out, start_step, state["attempt"])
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
                backup = out / f"episodes-before-{state['attempt']}.jsonl"
                shutil.copyfile(log_path, backup)
                truncated = log_path.with_suffix(".jsonl.tmp")
                truncated.write_bytes(b"".join(kept))
                truncated.replace(log_path)
        for name, rng in state.get("replay_rngs", {}).items():
            getattr(processor, name).rng = jax.numpy.asarray(rng, dtype=jax.numpy.uint32)
    elif not single_task:
        write_json(
            out / "sft-baseline.json",
            evaluate(agent, tasks, 1, flags.seed, flags.replan_steps, "train", sft_only=True),
        )
    if enabled and single_task:
        from expo_ft.subtasks.teacher import ASTRA_62_MODEL

        transport = {"transport": "platform_proxy", "v4_menu": True} if experiment_v4 else {}
        teacher = Teacher(root=out, model=ASTRA_62_MODEL, v3_horizon=agent.action_horizon, **transport)
    else:
        teacher = Teacher(root=out) if enabled else None
    menus, archives = [], []
    for i, task in enumerate(tasks):
        if approved_menu is not None:
            menu = approved_menu
        else:
            menu = teacher.build_menu(task.main_command) if enabled else {"MAIN": task.main_command}
        menus.append(menu)
        archive = (
            EpisodeArchive(
                out / "trajectories" / str(i), task.main_command, menu,
                horizon=agent.action_horizon, require_trainable=single_task,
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
        steps = dict(critic=learner.critic.step, actor=learner.actor_train_state.step,
                     editor=learner.edit_actor.step, temperature=learner.temp.step)
        if filtered:
            steps["filter"] = learner.filter_critic.step
        return jax.device_get(steps)

    def update(count):
        nonlocal agent, combine_rng
        if update_budget:
            count = min(count, update_budget - state["updates"])
        diagnostics = []
        for _ in range(count):
            if experiment_v4:
                start = time.perf_counter()
            batch, main, combine_rng = processor.next_batch(combine_rng)
            if main is None:
                raise RuntimeError(
                    "Success replay unexpectedly empty; verify the loaded main-command demonstrations"
                )
            if single_task and (len(batch["actions"]) != flags.batch_size * flags.utd_ratio
                                  or len(main["actions"]) != flags.batch_size):
                raise RuntimeError("单任务更新未取得一整批价值样本与主任务行为克隆样本")
            steps_before = optimizer_steps(agent) if single_task else None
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
            update_kwargs = {"refresh_infer_cache": False} if experiment_v4 else {}
            if raw:
                if not single_task:
                    main = jax.tree.map(lambda a: a[: flags.batch_size - len(raw)], main)
                sub = encode_aux_batch(
                    raw,
                    agent.actor.input_transforms,
                    agent.actor.input_model_transforms,
                    agent.action_dim,
                )
                update_kwargs.update(sub_actor_batch=sub, lambda_sub=flags.lambda_sub)
            agent, metrics = agent.update(agent, batch, flags.utd_ratio, main, **update_kwargs)
            # Surface numerical failures before treating a parameter update as complete.
            metrics = jax.device_get(metrics)
            losses = {
                k: float(v)
                for k, v in metrics.items()
                if k.endswith("loss") and np.ndim(v) == 0
            }
            if not all(np.isfinite(v) for v in losses.values()):
                raise FloatingPointError(f"Non-finite training loss at step {state['step']}: {losses}")
            if single_task:
                completed = {k: int(v) - int(steps_before[k]) for k, v in optimizer_steps(agent).items()}
                expected = dict(critic=flags.utd_ratio, actor=1, editor=1, temperature=1)
                if experiment_v4:
                    state["td_denoised_trajectories"] += int(metrics["td_denoised_trajectories"])
                    if filtered:
                        skip = int(metrics["filter_skipped_updates"])
                        if not 0 <= skip <= flags.utd_ratio:
                            raise RuntimeError(f"筛选器跳过数非法：{skip}")
                        expected["filter"] = flags.utd_ratio - skip
                        state["filter_skipped_updates"] += skip
                        state["filter_valid_rows"] += int(metrics["filter_valid_rows"])
                if expected != completed:
                    raise RuntimeError(f"优化器实际步数 {completed} 与预期 {expected} 不符")
                for name, steps in completed.items():
                    state["optimizer_updates"][name] += steps
                state["used_critic_samples"] += len(batch["actions"])
                state["used_main_windows"] += len(main["actions"])
            if flags.hindsight_enabled:
                state["used_aux_windows"] = state.get("used_aux_windows", 0) + len(raw)
            state["updates"] += 1
            state["last_losses"] = losses
            if experiment_v4:
                elapsed = time.perf_counter() - start
                performance["outer_update_seconds"] += elapsed
                draws = processor.replay_buffer.v4_draw_counts
                for key, value in draws.items():
                    state["draw_counts"][key] = state["draw_counts"].get(key, 0) + value
                entry = dict(update=state["updates"], outer_seconds=elapsed, **draws)
                if filtered:
                    entry.update(filter_loss=float(metrics["filter_critic_loss"]),
                                 filter_grad_norm=float(metrics["filter_critic_grad_norm"]),
                                 filter_valid_rows=int(metrics["filter_valid_rows"]), filter_skipped_updates=skip)
                    if not np.isfinite(entry["filter_grad_norm"]):
                        raise FloatingPointError(f"非有限筛选器梯度：{entry}")
                diagnostics.append(entry)
        return diagnostics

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
        checkpoint_agent = agent.replace(_infer_cache=None) if experiment_v4 else agent
        save_checkpoint(manager, checkpoint_agent, state["step"])
        manager.wait_until_finished()

    while not training_budget_reached(state, flags.max_steps, episode_budget):
        ep = state["episode"]
        tid = ep % len(tasks)
        task = tasks[tid]
        if experiment_v4:
            before = performance.copy()
        agent = rollout_agent(agent)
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
            if not single_task:
                state["attempted_since"] += 1
            row["observations"]["rsi_task_id"] = tid
            processor.insert_transition(row)
            if flags.checkpoint_buffer:
                save_replay_buffer_transition(out / "checkpoints", row, step=state["step"])
            if not single_task and flags.update_type == "step" and ep >= 10 and state["step"] >= flags.batch_size:
                if flags.num_updates or state["step"] % flags.step_interval == 0:
                    update(flags.num_updates or 1)

        remaining_control_steps = env.max_episode_steps if episode_budget else flags.max_steps - state["step"]
        # Hold the episode connection across online selection and the final annotation.
        with ExitStack() as session:
            if experiment_v4 and teacher is not None:
                session.callback(teacher.close)
            try:
                info = collect_episode(
                    env,
                    sample,
                    flags.replan_steps,
                    remaining_control_steps,
                    episode_id,
                    record,
                    menu=menus[tid],
                    decide=teacher.decision if flags.decision_enabled else None,
                    decision_interval_blocks=decision_interval_blocks,
                    decide_on_reset=settings.get("decide_on_reset", False),
                    archive=archives[tid],
                    timeout_target=flags.timeout_target if experiment_v4 else None,
                )
            finally:
                env.close()
            if episode_budget and not info["complete"]:
                raise RuntimeError("按回合训练须完成当前回合后再结算")
            processor.on_episode_done(info["success"])
            state["episode"] += 1
            if info["complete"]:
                state["completed"][tid].append(episode_id)
            if flags.hindsight_enabled:
                if single_task:
                    if info["complete"]:
                        publish(tid)
                elif state["step"] == flags.max_steps:
                    for i, ids in enumerate(state["completed"]):
                        if ids:
                            publish(i)
                elif info["complete"] and len(state["completed"][tid]) % flags.num_batch == 0:
                    publish(tid)
        if experiment_v4:
            count = settle_v4_episode(state, info, flags.warmup_complete_episodes, flags.step_interval)
            info["outer_updates"] = update(count)
            info["performance"] = {k: value - before[k] for k, value in performance.items()}
            info.update(processor.replay_buffer.v4_pool_counts())
            info["updates_this_episode"] = count
            info["init_id"] = env.last_init_id
        elif experiment_v3:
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
        if experiment_v4:
            info.update({key: state[key] for key in (
                "completed_episodes", "online_successes", "eligible_steps", "warmup_steps",
                "update_remainder", "budget_cut_steps", "td_denoised_trajectories", "filter_skipped_updates",
            )})
        if single_task:
            info.update({key: state[key] for key in (
                "used_critic_samples", "used_main_windows", "used_aux_windows", "optimizer_updates",
            )})
        with log_path.open("a") as log:
            log.write(json.dumps(info) + "\n")
        if flags.checkpoint_model and (
            training_budget_reached(state, flags.max_steps, episode_budget)
            or (experiment_v4 and info["complete"] and flags.warmup_complete_episodes > 0
                and state["completed_episodes"] == flags.warmup_complete_episodes)
            or (
                flags.checkpoint_interval
                and state["step"] - state.get("last_save", start_step) >= flags.checkpoint_interval
            )
        ):
            state["last_save"] = state["step"]
            checkpoint()
    if not single_task and not state["updates"]:
        raise RuntimeError(
            "No online updates occurred. Increase interaction budget beyond the EXPO-FT learner warm-up."
        )
    if update_budget and state["updates"] != update_budget:
        raise RuntimeError(
            f"Expected {update_budget} online updates, got {state['updates']}; increase max_steps"
        )
    write_json(
        out / "evaluation.json",
        evaluate(rollout_agent(agent), tasks, flags.libero_eval_episodes, flags.seed, flags.replan_steps, "test"),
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
    if single_task:
        summary.update(
            completed_episodes=sum(map(len, state["completed"])),
            env_steps_per_outer_update=state["step"] / state["updates"] if state["updates"] else None,
            used_critic_samples=state["used_critic_samples"],
            used_main_windows=state["used_main_windows"],
            optimizer_updates=state["optimizer_updates"],
        )
    if experiment_v4:
        summary.update({key: state[key] for key in (
            "warmup_steps", "eligible_steps", "update_remainder", "budget_cut_steps", "online_successes",
            "td_denoised_trajectories", "filter_valid_rows", "filter_skipped_updates",
        )})
        summary.update(performance=performance, draw_counts=state["draw_counts"])
        summary["eligible_steps_per_outer_update"] = state["eligible_steps"] / state["updates"] if state["updates"] else None
    write_json(out / "training-summary.json", summary)
