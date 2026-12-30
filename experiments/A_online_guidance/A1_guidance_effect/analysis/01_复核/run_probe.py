"""冻结策略测试。无参数只校验 14 个历史前缀，不导入推理引擎。"""

import json
import os
import sys
import time
from functools import partial
from hashlib import sha256
from pathlib import Path

from guidance import (
    BLOCK,
    BUDGET,
    HORIZON,
    collect,
    describe,
    paired_summary,
    require,
    rollout,
    verify,
)
from online_sol import EFFORT, LIMITS, MODEL, VERSION, SolTeacher

HERE = Path(__file__).resolve().parent
SOURCE = (
    HERE.parents[3] / "raw/data/RSI在线引导2026-12-19/零API"
    if len(HERE.parents) > 3
    else None
)
LOCK = "8c17d785b7df2078f57c9f373aaef6a63dafce166d8d22379e08bea3b82cf580"
ENGINE = {
    "task1_zero_api.py": "04a9258fb9b7e92cc4b8f6dc3dbe74bb2e11989f2ca8439344513f1c236103de",
    "task1_zero_api_core.py": "9eb21ea18eb7767048bbd02ee60402ac32e66cd52bf15282aea21319d14cbf59",
    "task1_zero_api_metrics.py": "bd2564fe59c56870ac91f0a67cf658f8b9951ac73451a1cf85400f12da4abc9c",
}
PINNED = {
    "train_pi_robo.py": "41b8f0399a03609bb3d6781a9c0a5d3a7bd004116c0322bd937e1e87ba757c5b",
    "expo_ft/libero_driver.py": "aaa87a8f3a45a8ce1a8247fc569f47bccbce37426f4397502f4a07a43334a904",
    "expo_ft/env/libero_pro_adapter.py": "05b383b7f534cc761ed7bc31e737ef454ac4eb9386a01973f3688f864d5f155d",
    "scripts/libero_v4/run.py": "f0bb5feec40d5b67d1b1d9c468aadc9c3e2e80bdfcb61ac32838680463aea5d3",
}
MANIFEST = "fe0914989b5e1304428e310dffece57b55c37d012d48cd663a91b25147210406"
STAGES = tuple(k for k in LIMITS if k != "panel")
LABELS = "cc1d7c97acec729e095dd2b6b1f82ff2682fd1d6ea8daea727521981e6a13c7a"
FILES = (
    "launch.sh",
    "run_probe.py",
    "guidance.py",
    "online_sol.py",
    "sol_transport.py",
    "panel.py",
)


def checked(path, digest):
    b = path.read_bytes()
    require(sha256(b).hexdigest() == digest, f"文件摘要变化，需核查 {path.name}")
    return b


def snapshots(folder):
    lock = json.loads(checked(folder / "锁定快照.json", LOCK))
    records = []
    for name in lock["selected"]:
        snapshot = json.loads((folder / "分支结果" / (name + ".json")).read_bytes())[
            "snapshot"
        ]
        raw = (
            json.dumps(snapshot, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode()
        require(
            sha256(raw).hexdigest() == lock["snapshot_sha256"][name]["json"], "前缀变化"
        )
        records.append(snapshot)
    require(len(records) == len({r["init_id"] for r in records}) == 14, "快照集不完整")
    return records


def plan(folder):
    rows = snapshots(folder)
    return {
        "性质": "本地校验。是否介入及切回时刻均由 Sol 的真实回答决定。",
        "模型": MODEL,
        "推理强度": EFFORT,
        "版本": VERSION,
        "封存初态": [s["init_id"] for s in rows],
        "各阶段教师调用上限": LIMITS,
        "分阶段实际执行上限（含复演，控制步）": {
            "panel": 0,
            "smoke": 2 * 4 * HORIZON,
            "locked": (len(rows) * 3 + 2) * HORIZON,
            "每个all": 30 * 3 * HORIZON,
            "每个budget": 4 * BUDGET,
        },
    }


def metadata(stage):
    return {
        "方案": stage,
        "模型": MODEL,
        "推理强度": EFFORT,
        "版本": VERSION,
        "入口摘要": {p: sha256((HERE / p).read_bytes()).hexdigest() for p in FILES},
    }


def run_stage(base, stage, agent, make_env, output, records, task_config, teacher):
    start = time.monotonic()
    info = {**metadata(stage), "权重": base.WEIGHTS, "环境种子": 42, "更新数": 0}
    base.write(output / "开始.json", info)
    if stage.startswith("budget-"):
        from expo_ft.env.libero_pro_adapter import LiberoProEnv

        require(tuple(task_config.train_init_ids) == tuple(range(14)), "采集初态变化")
        make_env = partial(LiberoProEnv, task_config, split="train", seed=42)
    run_one = partial(rollout, base, agent, make_env, teacher=teacher)

    def save(n, group):
        path = output / "分支" / f"{n:03d}.json"
        require(not path.exists(), "不允许覆盖原始结果")
        base.write(path, group)
        print(n, {a: describe(g) for a, g in group.items()}, flush=True)

    if stage.startswith("budget-"):
        results = collect(int(stage.split("-")[1]), run_one, save)
    else:
        groups = []
        if stage.startswith("all-"):
            cases = [(i, int(stage.split("-")[1]), None) for i in range(20, 50)]
        else:
            cases = [
                (r["init_id"], 42, r)
                for r in records
                if stage == "locked" or r["init_id"] in (36, 48)
            ]
        for n, (init, seed, snap) in enumerate(cases):
            a = run_one(init, seed, "A", snapshot=snap)
            if snap is not None and init in (36, 48):
                repeat = run_one(init, seed, "A", snapshot=snap)
                require(repeat == a, "A/A 复演失败，停止该批次")
                base.write(output / f"重复主令-{init}.json", repeat)
            group = {
                "A": a,
                **{arm: run_one(init, seed, arm, snapshot=snap) for arm in "BC"},
            }
            verify(group)
            save(n, group)
            anchor = snap["step"] if snap is not None else group["B"]["cut"]
            groups.append({arm: describe(run, anchor) for arm, run in group.items()})
        results = {
            "汇总": paired_summary(groups),
            "逐对": groups,
            "用途": "工程验收，不入统计"
            if stage == "smoke"
            else ("人工选定现场" if stage == "locked" else "全部初态，含未触发"),
        }
        if stage == "locked":
            strict_ids = {21, 23, 26, 29, 32, 36, 37, 39, 41, 48}
            strict = [g for g in groups if g["A"]["初态"] in strict_ids]
            require(len(strict) == 10, "明确停滞的初态不完整")
            results["人工明确停滞"] = paired_summary(strict)
            accepted = [g for g in strict if g["B"]["触发步"] is not None]
            results["明确停滞且实际介入"] = (
                paired_summary(accepted) if accepted else None
            )
    result = {
        **info,
        **teacher.stats(),
        "结果": results,
        "评估秒数": time.monotonic() - start,
    }
    base.write(output / "完整结果.json", result)
    return result


def execute():
    stage = os.environ["GUIDE_STAGE"]
    require(stage in STAGES, "实验阶段不符")
    previous = Path(os.environ["GUIDE_ORIGINAL"])
    runtime = previous / "后续阶段"
    for name, digest in ENGINE.items():
        checked(runtime / name, digest)
    for name, digest in PINNED.items():
        checked(Path.cwd() / name, digest)
    manifests = [
        arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--libero_manifest=")
    ]
    require(manifests == [os.environ["GUIDE_MANIFEST"]], "传入任务清单与核验目标不同")
    checked(Path(manifests[0]), MANIFEST)
    records = snapshots(previous / "证据") if stage in ("smoke", "locked") else []
    sys.path.insert(0, str(runtime))
    import task1_zero_api as base

    # 复用冻结权重核验、动作采样和环境封装，禁用旧教师回调。
    def dispatch(
        agent,
        tasks,
        episodes,
        seed,
        replan_steps,
        split,
        *,
        sft_only=False,
        env_factory=None,
        guide=None,
    ):
        from expo_ft.env.libero_pro_adapter import LiberoProEnv, episode_step_limit

        (task,) = tasks
        require(
            sft_only
            and guide is None
            and seed == 42
            and replan_steps == BLOCK
            and task.id == "libero90_task_1"
            and task.main_command == base.MAIN
            and agent.N == 8
            and split == "test"
            and int(task.config.settle_steps) == 10
            and episode_step_limit(task.config, split) == base.LIMIT == HORIZON,
            "任务、冻结评估或动作口径与计划不符",
        )
        if stage.startswith("budget-"):
            require(
                episode_step_limit(task.config, "train") == HORIZON,
                "训练初态时限与方案不符",
            )
        config = agent.actor.model_config
        require(
            (config.paligemma_variant, config.action_expert_variant)
            == ("gemma_2b_lora", "gemma_300m_lora"),
            "混合 SFT LoRA 未启用",
        )
        loader = agent.actor.train_config.weight_loader
        require(
            loader.require_complete and agent.actor.data_config.norm_stats is not None,
            "混合 SFT 权重或归一化资产未完整载入",
        )
        output = Path(os.environ["GUIDE_OUTPUT"])
        output.mkdir(parents=True, exist_ok=False)
        teacher = SolTeacher(stage, output)
        make_env = partial(LiberoProEnv, task.config, split="test", seed=42)
        result = run_stage(
            base, stage, agent, make_env, output, records, task.config, teacher
        )
        base.write(
            output / "运行核验.json",
            {
                "weights": base.WEIGHTS,
                "lora": True,
                "updates": 0,
                "checkpoint_path": str(loader.params_path),
                "loaded_normalization": True,
                "task": task.id,
                "main": base.MAIN,
                "subgoal": base.PUT,
                **teacher.stats(),
            },
        )
        return result

    base.evaluate = dispatch
    base.main()


def run_panel():
    from panel import evaluate_panel

    require(os.environ["GUIDE_STAGE"] == "panel", "非固定画面复核阶段")
    folder = Path(os.environ["GUIDE_ORIGINAL"]) / "证据"
    checked(folder / "人工核验.json", LABELS)
    lock = json.loads(checked(folder / "锁定快照.json", LOCK))
    for name in lock["selected"]:
        checked(
            folder / "待核验候选" / (name + ".png"),
            lock["snapshot_sha256"][name]["png"],
        )
    output = Path(os.environ["GUIDE_OUTPUT"])
    output.mkdir(parents=True, exist_ok=False)
    teacher = SolTeacher("panel", output)
    info = metadata("panel")
    (output / "开始.json").write_text(json.dumps(info, ensure_ascii=False))
    result = evaluate_panel(folder, teacher)
    final = {**info, **teacher.stats(), "结果": result}
    part = output / "结果.part"
    part.write_text(json.dumps(final, ensure_ascii=False, allow_nan=False))
    part.replace(output / "完整结果.json")
    print(json.dumps(result["汇总"], ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(json.dumps(plan(SOURCE), ensure_ascii=False, indent=2))
    elif sys.argv[1:] == ["--panel"]:
        run_panel()
    else:
        execute()
