"""任务 5 的独立 300 步测试。前 200 步与原闭环评估逐局核对。

在原三卡环境执行 timing_eval.py --run E2_42_520 --step 520。
--check-only 只查清单、回执、检查点元数据，不加载模型或启动环境。
"""

import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "rsi-next-task5-prep-1210"
TASK = "libero90_task_5"
IDS = list(range(20, 50))
SEED = 42
SHORT, LONG = 200, 300


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source(run, step):
    require(re.fullmatch(r"E[0-9]+_[0-9]+_(130|260|520)(_r[0-9]+)?", run), "组名异常")
    source = ROOT / "runs" / run
    pre = read(source / "预检.json")
    require(pre["组"] == run and step in pre["更新点"], "检查点与训练回执不一致")
    require(pre["评估初态"] == IDS and pre["评估种子"] == SEED, "评估初态或种子变化")
    reference = source / f"评估-{step:03d}.json"
    old = read(reference)
    metric = old["评估"]
    require(old["组"] == run and old["更新"] == step, "原评估组或步数错误")
    require(metric["sft_only"] and metric["teacher_calls"] == 0 and metric["split"] == "test",
            "原评估策略或划分变化")
    require([r["初态"] for r in old["逐局"]] == IDS and old["局数"] == len(IDS), "原评估不完整")
    require(old["整任务成功"] == sum(r["整任务成功"] for r in old["逐局"]), "原成功数错误")
    trials = metric["tasks"][TASK]["trials"]
    for r, t in zip(old["逐局"], trials, strict=True):
        require((r["初态"], r["步"], r["整任务成功"]) == (t["init_id"], t["steps"], t["success"]),
                "原评估逐局不一致")
        require(0 < r["步"] <= SHORT and (r["整任务成功"] or r["步"] == SHORT), "原评估时限异常")
    ckpt = source / "checkpoints" / str(step)
    meta = ckpt / "_CHECKPOINT_METADATA"
    require(read(meta)["commit_timestamp_nsecs"] > 0, "检查点未完成提交")
    files = [meta, *(ckpt / k / f for k in ("agent", "params") for f in ("_METADATA", "manifest.ocdbt"))]
    ids = {
        "组": run, "更新": step, "评估种子": SEED, "训练种子": pre["训练种子"],
        "原评估散列": sha(reference),
        "检查点元数据散列": {str(f.relative_to(ckpt)): sha(f) for f in files},
    }
    return ckpt.parent, old, ids


def prefix(row):
    """成功即停止。晚于第 200 步的首次事件在原时限内应为空。"""
    return {
        "初态": row["初态"], "步": min(row["步"], SHORT),
        "整任务成功": row["200步成功"],
        **{k: v if v is not None and v <= SHORT else None
           for k in ("入屉", "关屉") for v in (row[k],)},
    }


def summarize(rows, metric, old, ids):
    require([r["初态"] for r in rows] == IDS, "延长评估初态或局数不完整")
    require(metric["teacher_calls"] == 0 and metric["sft_only"] and metric["split"] == "test",
            "延长评估策略或划分异常")
    differences = []
    for r, t, baseline in zip(rows, metric["tasks"][TASK]["trials"], old["逐局"], strict=True):
        require((r["初态"], r["步"]) == (t["init_id"], t["steps"]), "延长评估逐局不一致")
        success = bool(t["success"])
        require(0 < r["步"] <= LONG and (success or r["步"] == LONG), "延长评估时限异常")
        r["首次整任务"] = r["步"] if success else None
        r["200步成功"] = success and r["步"] <= SHORT
        r["300步成功"] = success
        short = prefix(r)
        changed = {k: [baseline[k], v] for k, v in short.items() if v != baseline[k]}
        if changed:
            differences.append({"初态": r["初态"], "原值与复测值": changed})
    recovered = [r for r in rows if r["300步成功"] and not r["200步成功"]]
    counts = {k: sum(r[k] for r in rows) for k in ("200步成功", "300步成功")}
    require(counts["300步成功"] == metric["tasks"][TASK]["successes"], "延长评估成功数异常")
    return {
        **ids, **counts, "局数": len(rows), "新增成功": len(recovered),
        "新增成功初态": [r["初态"] for r in recovered],
        "新增中200步内曾入屉": sum(prefix(r)["入屉"] is not None for r in recovered),
        "前200步复现": not differences, "逐局差异": differences,
        "核对范围": "同初态、试验步数、首次入屉、首次关屉、整任务成功。原回执未保存逐帧动作。",
        "逐局": rows,
    }


def evaluate(agent, task, old, ids):
    from expo_ft import libero_driver
    from expo_ft.env.libero_pro_adapter import LiberoProEnv, episode_step_limit

    require(task.id == TASK and list(task.config.test_init_ids) == IDS, "任务或初态改变")
    require(episode_step_limit(task.config, "test") == SHORT, "原时限并非 200 步")
    settings = dict(vars(task.config), eval_max_episode_steps=LONG)
    extended = dataclasses.replace(task, config=SimpleNamespace(**settings))
    rows = []

    class StageEnv(LiberoProEnv):
        def reset(self, init_id=None):
            obs = super().reset(init_id)
            self.goals = {goal[0].lower(): goal for goal in self._sim.env.parsed_problem["goal_state"]}
            require(set(self.goals) == {"in", "close"}, "任务 5 谓词变化")
            self.row = {"初态": int(init_id), "步": 0, "入屉": None, "关屉": None,
                        "首次出屉": None, "200步时在屉内": None, "200步时已关屉": None}
            rows.append(self.row)
            self.events()
            return obs

        def events(self):
            row = self.row
            inside, closed = (bool(self._sim.env._eval_predicate(self.goals[k])) for k in ("in", "close"))
            if inside and row["入屉"] is None:
                row["入屉"] = row["步"]
            if closed and row["关屉"] is None:
                row["关屉"] = row["步"]
            if not inside and row["入屉"] is not None and row["首次出屉"] is None:
                row["首次出屉"] = row["步"]
            if row["步"] == SHORT:
                row.update({"200步时在屉内": inside, "200步时已关屉": closed})

        def step(self, action):
            transition = super().step(action)
            self.row["步"] += 1
            self.events()
            return transition

    # evaluate 按任务编号、初态分别 fold_in，与 fixed_bc 的每局第一块密钥相同。
    metric = libero_driver.evaluate(agent.cache_infer_params(), [extended], len(IDS), SEED,
                                    5, "test", sft_only=True, env_factory=StageEnv)
    return summarize(rows, metric, old, ids)


def restore_and_test(ckpts, old, ids, out):
    code = SOURCE / "baseline-code"
    os.chdir(code)
    sys.path.insert(0, str(code))
    os.environ["RSI_RENDER_REPORT"] = str(out / "egl.json")
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "2")
    config = read(SOURCE / "baseline-180/启动配置.json")["命令"][3:]
    omit = {"--output_dir", "--run_name", "--libero_episode_budget", "--checkpoint_buffer",
            "--checkpoint_model", "--keep_period", "--overwrite", "--resume", "--libero_eval_only"}
    sys.argv = [sys.argv[0], *(arg for arg in config if arg.split("=")[0] not in omit),
                "--resume", "--libero_eval_only", f"--output_dir={out}", "--run_name=eval"]

    import train_pi_robo as main
    import orbax.checkpoint as ocp
    from expo_ft import libero_driver

    step = ids["更新"]
    handlers = {key: ocp.PyTreeCheckpointHandler() for key in ("agent", "params")}
    options = ocp.CheckpointManagerOptions(read_only=True, create=False, enable_async_checkpointing=False)

    class Pinned:
        """限定 restore_checkpoint 默认读取显式指定的步数，不随最新检查点漂移。"""
        def all_steps(self):
            return (step,)

        def restore(self, requested, **kwargs):
            require(requested in (None, step), "不允许切换检查点")
            return manager.restore(step, **kwargs)

    def evaluation_only(flags, tasks, agent, processor, pinned, save_checkpoint, log_dir, start_step):
        require(flags.libero_eval_only and flags.resume and not flags.decision_enabled
                and not flags.hindsight_enabled and not flags.overwrite, "仅允许无教师只读评估")
        require((len(tasks), flags.seed, flags.replan_steps, agent.N) == (1, SEED, 5, 8),
                "评估布局或采样参数变化")
        require(start_step == step and int(agent.actor_train_state.step) == step, "恢复的更新步数不匹配")
        require(all(int(x.step) == 0 for x in (agent.critic, agent.filter_critic, agent.edit_actor, agent.temp)),
                "检查点包含额外的 RL 更新")
        result = evaluate(agent, tasks[0], old, ids)
        ok = result["前200步复现"]
        dest = out / ("result.json" if ok else f"mismatch-{os.getpid()}.json")
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        tmp.replace(dest)
        print(json.dumps({k: v for k, v in result.items() if k not in ("逐局", "检查点元数据散列")},
                         ensure_ascii=False), flush=True)
        require(ok, f"未复现原评估的全部逐局记录，已隔离差异报告 {dest}")

    with ocp.CheckpointManager(str(ckpts), item_handlers=handlers, options=options) as manager:
        require(step in manager.all_steps(), "指定步数不可用")
        main.initialize_checkpoint_dir = lambda *a, **kw: (Pinned(), True)
        main.init_wandb = lambda *a, **kw: None
        main.wandb = SimpleNamespace(config=SimpleNamespace(update=lambda *a, **kw: None))
        libero_driver.run_training = evaluation_only
        main.app.run(main.main)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--step", type=int, choices=(130, 260, 520), required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    ckpts, old, ids = check_source(args.run, args.step)
    if args.check_only:
        print(json.dumps(ids, ensure_ascii=False))
        return
    os.umask(0o077)
    out = ROOT / "timing" / args.run / str(args.step)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "result.json").is_file():
            existing = read(out / "result.json")
            require(existing["前200步复现"] and all(existing[k] == v for k, v in ids.items()),
                    "已有回执与当前检查点不匹配，保留原文件")
            print("该检查点已评估，保留现有回执")
            return
        restore_and_test(ckpts, old, ids, out)


if __name__ == "__main__":
    main()
