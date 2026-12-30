#!/usr/bin/env python3
"""在任务 5 的独立副本上安装双卡预热、分支续训与配对评估。"""
import hashlib
import os
from pathlib import Path
import sys

TRAIN = "train_pi_robo.py"
DRIVER = "expo_ft/libero_driver.py"
HASHES = {
    TRAIN: "697edd3fb10f49e6b610df0f33212b5b7c8ef599d6777f8477d734cee6f76adf",
    DRIVER: "ecc5aec787163eca37c8b6b1aa69598798f0005563eccb8842f574371b73266a",
}
FINAL_HASHES = {
    TRAIN: "b2e75cc171540a22e1fedd2bd00653ae6d57f7d3300a8a9c23c22b3b8bb1229b",
    DRIVER: "17782c271c7b168b7cde6e82912c2232e094859f363297b3b13bf55b3b9d1716",
}

# 以历史 Orbax 保存格式读写，只维护最新一次成功提交的断点。
MANAGER = '''
def initialize_checkpoint_dir(checkpoint_dir, *, keep_period, overwrite, resume):
    import orbax.checkpoint as ocp

    checkpoint_dir = epath.Path(checkpoint_dir).resolve()
    if overwrite or keep_period:
        raise ValueError("先导实验保留每个分支最新一次提交，禁止清空或累积模型")
    if checkpoint_dir.exists() and not resume:
        raise FileExistsError(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    manager = ocp.CheckpointManager(
        checkpoint_dir,
        item_handlers={"agent": ocp.PyTreeCheckpointHandler(), "params": ocp.PyTreeCheckpointHandler()},
        options=ocp.CheckpointManagerOptions(
            max_to_keep=1, create=False, async_options=ocp.AsyncOptions(timeout_secs=7200)
        ),
    )
    return manager, bool(manager.all_steps())
'''

PILOT = '''
def _pilot_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_immutable(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _pilot_fork(source, out, step):
    """仅共享已提交且只读的模型分片和回放，日志、配置和控制文件独立。"""
    import tempfile

    host = f"host-{step}.json"
    src = source / "checkpoints"
    snapshot = src / str(step)
    if not all((snapshot / item).is_dir() for item in ("agent", "params")):
        raise RuntimeError("预热模型没有完整提交")
    if {int(p.stem) for p in (src / "buffers").glob("*.pkl") if p.stem.isdigit()} != set(range(1, step + 1)):
        raise RuntimeError("预热回放步号不连续")
    with tempfile.TemporaryDirectory(prefix=".fork-", dir=out) as temp:
        stage = Path(temp)
        for name in (host, "episodes.jsonl", "v4-host-settings.json"):
            shutil.copy2(source / name, stage / name)
            (stage / name).replace(out / name)
        dest = stage / "checkpoints"
        dest.mkdir()
        shutil.copytree(snapshot, dest / str(step), copy_function=_copy_immutable)
        shutil.copytree(src / "buffers", dest / "buffers", copy_function=_copy_immutable)
        dest.rename(out / "checkpoints")


def pilot_setup(flags, tasks):
    arm, goal = os.environ["RSI_ARM"], os.environ["RSI_GOAL"]
    target = int(os.environ.get("RSI_TARGET_UPDATES", "260"))
    if arm not in ("W", "F", "E", "M") or goal not in ("5S", "5L") or target not in (130, 260):
        raise ValueError("无效的组别、任务或更新预算")
    if (flags.overwrite or flags.libero_episode_budget or flags.libero_update_budget
            or not flags.checkpoint_buffer or not flags.checkpoint_model
            or flags.warmup_complete_episodes != 10 or flags.fsdp_devices != 2
            or flags.libero_freeze_vla != (arm == "F")
            or flags.decision_enabled or flags.hindsight_enabled):
        raise ValueError("组别与双卡无教师训练参数不匹配")
    task = tasks[0]
    if (len(tasks) != 1 or task.id != "libero90_task_5"
            or set(task.config.train_init_ids) != set(range(14))
            or list(task.config.test_init_ids) != list(range(20, 50))):
        raise ValueError("任务 5 训练、开发、测试初态必须依次为 0–13、14–19、20–49")
    out = (Path(flags.output_dir) / flags.run_name).resolve()
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(arm=arm, goal=goal, freeze_vla=flags.libero_freeze_vla,
                    seed=flags.seed, manifest=_pilot_hash(Path(flags.libero_manifest)))
    if arm != "W":
        source = Path(os.environ["RSI_WARMUP_DIR"]).resolve()
        if source == out:
            raise ValueError("预热和分支目录不能相同")
        warm = json.loads((source / "warmup.complete.json").read_text())
        step = int(warm["step"])
        expected = dict(identity, arm="W", freeze_vla=False)
        if (warm["identity"] != expected or warm["completed_episodes"] != 10 or warm["updates"] != 0
                or warm["host_sha256"] != _pilot_hash(source / f"host-{step}.json")
                or warm["episodes_sha256"] != _pilot_hash(source / "episodes.jsonl")):
            raise ValueError("分支与预热快照不匹配")
        identity.update(warmup=str(source), warmup_step=step, warmup_sha256=warm["host_sha256"])
    marker = out / "pilot.json"
    ckpt = out / "checkpoints"
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise ValueError("续训组别、预热快照或任务与首次启动不一致")
    else:
        if ckpt.exists() or (out / "episodes.jsonl").exists() or (out / "v4-host-settings.json").exists():
            raise FileExistsError("检测到未登记来源的历史数据")
        write_json(marker, identity)
    if arm != "W" and not ckpt.exists():
        _pilot_fork(source, out, step)
    flags.resume = ckpt.exists()


def _pilot_due(state, count, target):
    """完整回合可能跨过里程碑，剩余更新在下次采样前用相同回放补齐。"""
    before = state["updates"]
    if before >= target:
        raise RuntimeError("已到更新上限")
    stop = min(x for x in (65, 130, target) if x > before)
    actual = min(count, stop - before)
    state["rsi_pending"] = count - actual
    return actual


def _pilot_done(state, arm, target):
    return state["completed_episodes"] >= 10 if arm == "W" else state["updates"] >= target
'''

DRIVE = '''
    arm = os.environ["RSI_ARM"]
    target = 0 if arm == "W" else int(os.environ.get("RSI_TARGET_UPDATES", "260"))
    pilot = json.loads((out / "pilot.json").read_text())
    if arm != "W" and (start_step < pilot["warmup_step"] or state["completed_episodes"] < 10):
        raise RuntimeError("分支必须从完整预热快照或本分支后续提交恢复")
    if state["updates"] > target:
        raise ValueError("已恢复模型超过本次更新预算，禁止降级")
    if state.get("rsi_arm", "W") != arm and not (
            state.get("rsi_arm") == "W" and not state["updates"] and state["completed_episodes"] == 10):
        raise ValueError("禁止跨训练分支载入")
    state["rsi_arm"] = arm

    def assess(name, *, base=False, dev=False, trained_steps=None):
        from dataclasses import replace

        # 配对评估不推进训练策略、回放或环境消耗的随机数。
        import random
        py_state, np_state = random.getstate(), np.random.get_state()
        eval_tasks = tasks
        if dev:
            cfg = SimpleNamespace(**dict(vars(tasks[0].config), test_init_ids=list(range(14, 20))))
            eval_tasks = [replace(tasks[0], config=cfg)]
        try:
            result = evaluate(rollout_agent(agent), eval_tasks, 6 if dev else 30, flags.seed,
                              flags.replan_steps, "test", sft_only=base, record_drawer_stages=True)
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
        result.update(arm=arm, goal=pilot["goal"], updates=state["updates"],
                      eligible_steps=state["eligible_steps"] if trained_steps is None else trained_steps,
                      split="dev" if dev else "test", seed=flags.seed, first_candidate_only=base)
        write_json(out / name, result)
        logging.info("已写入 %s，组别 %s，更新 %d，成功率 %.4f",
                     name, arm, state["updates"], result["macro_success_rate"])

    def milestone():
        if state["updates"] in (65, 130):
            name = f"dev-{state['updates']}.json"
            if not (out / name).exists():
                assess(name, dev=True)

    milestone()
    while not _pilot_done(state, arm, target):
        if state["step"] >= flags.max_steps:
            raise RuntimeError("回放容量不足，尚未达到更新预算")
        carry = update(state.pop("rsi_pending", 0))
'''

SETTLE = '''
            if not info["complete"]:
                raise RuntimeError("回放容量不足，未完成当前回合")
            previous = state["eligible_steps"]
            count = settle_v4_episode(state, info, flags.warmup_complete_episodes, flags.step_interval)
            if previous < 10400 < state["eligible_steps"]:
                # 这个回合尚未做任何梯度更新。记录截止点前最后一个完整回合对应的策略。
                assess("equal-budget.json", trained_steps=previous)
            count = _pilot_due(state, count, target) if arm != "W" else 0
            info["outer_updates"] = carry + update(count)
            info["carried_updates"] = len(carry)
            info["rsi_pending"] = state.get("rsi_pending", 0)
            info["rsi_arm"] = arm
            if state["updates"] + state.get("rsi_pending", 0) != state["eligible_steps"] // flags.step_interval:
                raise RuntimeError("实际更新数、待结算数与有效交互步不一致")
'''

FINAL = '''
    if arm == "W" or target == 260:
        assess("evaluation.json")
        if arm == "W":
            assess("sft-evaluation.json", base=True)
        else:
            if state["eligible_steps"] == 10400:
                write_json(out / "equal-budget.json", json.loads((out / "evaluation.json").read_text()))
            assess("vla-evaluation.json", base=True)
'''

FINISH = '''
    summary.update(rsi_arm=arm, rsi_goal=pilot["goal"], freeze_vla=freeze_vla,
                   rsi_pending=state.get("rsi_pending", 0))
    if state["updates"] != target or state["budget_cut_steps"]:
        raise RuntimeError("未达到指定更新数或有未完成的回合")
    write_json(out / "training-summary.json", summary)
    if arm == "W":
        if state["completed_episodes"] != 10 or state["eligible_steps"] != 0:
            raise RuntimeError("预热检查失败")
        write_json(out / "warmup.complete.json", dict(
            identity=pilot, step=state["step"], completed_episodes=10, updates=0,
            host_sha256=_pilot_hash(out / f"host-{state['step']}.json"),
            episodes_sha256=_pilot_hash(log_path),
        ))
    else:
        write_json(out / f"u{target}.complete.json", dict(identity=pilot, step=state["step"], updates=target))
'''


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"补丁锚点缺失或不唯一 {old!r}")
    return text.replace(old, new)


def train(text):
    text = once(text, "from expo_ft.agents import initialize_checkpoint_dir", MANAGER)
    text = once(text, "FLAGS.fsdp_devices == 3:", "FLAGS.fsdp_devices == 2:")
    text = once(text, "available_devices != 3", "available_devices != 2")
    text = text.replace("三卡", "双卡").replace("三张", "两张")
    text = once(text, " or not FLAGS.libero_episode_budget\n", "\n")
    text = once(text, "任务 5 双关训练只更新 Q 和动作编辑器。", "任务 5 只冻结 VLA，照常更新 Q、动作编辑器与温度。")
    text = once(text, "    mesh = openpi_sharding.make_mesh(FLAGS.fsdp_devices)", '''
    if not libero or not FLAGS.libero_experiment_v4:
        raise ValueError("此副本专用于 LIBERO 第四版先导实验")
    if not (FLAGS.libero_eval_only or FLAGS.libero_sft_only):
        from expo_ft.libero_driver import pilot_setup
        pilot_setup(FLAGS, tasks)
    mesh = openpi_sharding.make_mesh(FLAGS.fsdp_devices)''')
    return text


def driver(text):
    text = once(text, "def run_training(", PILOT + "\n\ndef run_training(")
    text = once(text, "flags.fsdp_devices not in (3, 5)", "flags.fsdp_devices != 2")
    text = once(text, "第四版正式运行使用三卡或五卡，双开可指定六卡", "先导实验使用双卡")
    text = once(text, '        "温度": learner.temp.params,\n', "")
    text = once(text, '    if freeze_vla:\n        settings["freeze_vla_and_temperature"] = True',
                '    settings.update(rsi_goal=os.environ["RSI_GOAL"], rsi_protocol="task5-paired-v1")')
    text = once(text, 'temperature=int(not freeze_vla)', 'temperature=1')
    text = once(text, '                diagnostics.append(entry)', '''                entry["rsi_bc_trace"] = processor.replay_buffer.rsi_bc_trace
                diagnostics.append(entry)''')
    text = once(text, '''            def sample(obs):
                nonlocal agent
                plan, agent, _ = agent.sample_actions(''', '''            def sample(obs):
                nonlocal agent, block
                agent = agent.replace(rng=jax.random.fold_in(init_key, block))
                block += 1
                plan, agent, _ = agent.sample_actions(''')
    text = once(text, "                agent = agent.replace(rng=jax.random.fold_in(key, int(init_id)))",
                "                init_key = jax.random.fold_in(key, int(init_id))\n                block = 0")
    text = once(text, '                    if stage_step != info["steps"] or (info["success"] and not all(stage_info["final_stages"].values())):',
                '''                    final = stage_info["final_stages"]
                    achieved = final["in"] if os.environ["RSI_GOAL"] == "5S" else final["in"] and final["close"]
                    if stage_step != info["steps"] or bool(info["success"]) != bool(achieved):''')
    text = once(text, "    while not training_budget_reached(state, flags.max_steps, episode_budget):", DRIVE)
    text = once(text, '''            count = settle_v4_episode(state, info, flags.warmup_complete_episodes, flags.step_interval)
            info["outer_updates"] = update(count)''', SETTLE)
    text = once(text, '            info["updates_this_episode"] = count',
                '            info["updates_this_episode"] = len(info["outer_updates"])')
    text = once(text, "            training_budget_reached(state, flags.max_steps, episode_budget)",
                '            _pilot_done(state, arm, target) or state["updates"] in (65, 130)')
    text = once(text, "            checkpoint()\n    if not single_task", '''            checkpoint()
            milestone()
    if not single_task''')
    text = once(text, '''    write_json(
        out / "evaluation.json",
        evaluate(rollout_agent(agent), tasks, flags.libero_eval_episodes, flags.seed, flags.replan_steps,
                 "test", record_drawer_stages=freeze_vla),
    )''', FINAL)
    text = once(text, '    write_json(out / "training-summary.json", summary)', FINISH)
    return text


def paired_evaluation(text):
    """训练采样种子不动，固定评估种子，在相同开发初态上复核首候选可重复性。"""
    text = once(text, "    on_reset=None,\n", "    on_reset=None,\n    trace=None,\n")
    text = once(text, "    if on_reset is not None:", '''    if trace is not None:
        actions_hash, state_hash = hashlib.sha256(), hashlib.sha256()
        def array_hash(x):
            return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        trace["initial_state"] = np.asarray(obs["state"]).tolist()
        trace["initial_sha256"] = {k: array_hash(obs[k]) for k in ("state", "image", "wrist_image")}
        state_hash.update(np.ascontiguousarray(obs["state"]).tobytes())
    if on_reset is not None:''')
    text = once(text, "            obs, reward, terminated, truncated = env.step(action)", '''            if trace is not None:
                actions_hash.update(np.ascontiguousarray(action).tobytes())
                if not steps:
                    trace["first_action"] = action.tolist()
            obs, reward, terminated, truncated = env.step(action)
            if trace is not None:
                state_hash.update(np.ascontiguousarray(obs["state"]).tobytes())''')
    text = once(text, "    complete = bool(terminated or truncated)", '''    if trace is not None:
        trace.update(final_state=np.asarray(obs["state"]).tolist(), last_action=action.tolist(),
                     actions_sha256=actions_hash.hexdigest(), states_sha256=state_hash.hexdigest())
    complete = bool(terminated or truncated)''')
    text = once(text, "guide=None, record_drawer_stages=False):",
                "guide=None, record_drawer_stages=False, record_trace=False):")
    text = once(text, "                stage_info = {}", '                stage_info = {"trace": {}} if record_trace else {}')
    text = once(text, "                    on_reset=record_stages if record_drawer_stages else None,",
                '''                    on_reset=record_stages if record_drawer_stages else None,
                    trace=stage_info.get("trace"),''')
    text = once(text, "    def assess(name, *, base=False, dev=False, trained_steps=None):",
                '''    eval_seed = 7042

    def assess(name, *, base=False, dev=False, trained_steps=None, repeat=False):''')
    text = once(text, "eval_tasks, 6 if dev else 30, flags.seed,",
                "eval_tasks, 5 if repeat else (6 if dev else 30), eval_seed,")
    text = once(text, "sft_only=base, record_drawer_stages=True)",
                "sft_only=base, record_drawer_stages=True, record_trace=repeat)")
    text = once(text, "seed=flags.seed, first_candidate_only=base", "seed=eval_seed, first_candidate_only=base")
    text = once(text, '        assess("evaluation.json")', '''        if arm == "W":
            repeat = []
            for i in (1, 2):
                name = f"p-repeat-{i}.json"
                assess(name, base=True, dev=True, repeat=True)
                repeat.append(json.loads((out / name).read_text())["tasks"][tasks[0].id]["trials"])
            checks = []
            for a, b in zip(*repeat, strict=True):
                checks.append(dict(init_id=a["init_id"], identical=a == b,
                                   initial_match=a["trace"]["initial_sha256"] == b["trace"]["initial_sha256"],
                                   action_match=a["trace"]["actions_sha256"] == b["trace"]["actions_sha256"],
                                   state_match=a["trace"]["states_sha256"] == b["trace"]["states_sha256"],
                                   result_match=(a["success"], a["steps"]) == (b["success"], b["steps"])))
            write_json(out / "p-repeat-check.json", dict(seed=eval_seed, goal=pilot["goal"], trials=checks,
                       all_identical=all(x["identical"] for x in checks)))
        assess("evaluation.json")''')
    return text


def patched(name, original):
    digest = hashlib.sha256(original).hexdigest()
    source = original.decode()
    marker = "# RSI 双卡先导补丁 SHA256="
    if digest == HASHES[name]:
        body = {TRAIN: train, DRIVER: driver}[name](source).rstrip() + "\n"
    elif name == DRIVER and digest == "09bdade7f3c23c004c962c49060a5726bc4775f53117ed282f29e7bd4930b715":
        body = source.rpartition(marker)[0]
    elif digest == FINAL_HASHES[name]:
        compile(source, name, "exec")
        return original
    else:
        raise ValueError(f"{name} SHA256 不符 {digest}")
    if name == DRIVER:
        body = paired_evaluation(body)
    compile(body, name, "exec")
    return (body + marker + hashlib.sha256(body.encode()).hexdigest() + "\n").encode()


def install(root):
    root = Path(root).resolve(strict=True)
    if "raw" in root.parts or "baseline-frozen-vla-180" in root.parts:
        raise ValueError("请传入独立副本，禁止改动原始代码")
    changes = {}
    for name in HASHES:
        path = root / name
        if path.resolve() != path:
            raise ValueError("拒绝更新符号链接")
        original = path.read_bytes()
        output = patched(name, original)
        if output != original:
            changes[path] = output
    for path, output in changes.items():
        temp = path.with_suffix(".pilot.tmp")
        with temp.open("xb") as handle:
            handle.write(output)
        temp.chmod(path.stat().st_mode & 0o777)
        os.replace(temp, path)
    print("双卡先导入口检查通过，修改文件数", len(changes))


if __name__ == "__main__":
    install(sys.argv[1])
