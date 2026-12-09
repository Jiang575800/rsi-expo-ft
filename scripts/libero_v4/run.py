"""第四版官方权重全引导对照、示范微调及四组在线消融。"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from expo_ft.env.libero_gpu import SIX_GPU_BOTH, configure_egl
from scripts.libero_v3.run import ROOT, checkpoint_sha256, final_sft_params, git, json_once, sha256, verify_official
from scripts.libero_v4.paired import record_guidance_result, record_paired_result


ARMS = {"baseline": {"decision": False, "hindsight": False}, "both": {"decision": True, "hindsight": True}}
RUN_ARMS = {**ARMS, "decision": {"decision": True, "hindsight": False},
            "hindsight": {"decision": False, "hindsight": True}}
TEACHER_ARMS = ("decision", "hindsight", "both")
SFT_EVALUATIONS = ("sft-eval", "sft-guided")


def load_config(path):
    spec = json.loads(path.read_text())
    task, online, gpu = spec["task"], spec["online"], spec["gpu"]
    if spec["schema_version"] != 4 or spec["arms"] != ARMS:
        raise ValueError("第四版正式组为双关和双开")
    if (len(task["demo_ids"]) != 30 or len(task["test_init_ids"]) != 30 or
            not task["main_command"].strip() or task["train_suite"] != task["test_suite"]):
        raise ValueError("须指定同一套件的主命令、30 条示范及 30 个测试初态")
    for key in ("train_init_ids", "test_init_ids", "demo_ids"):
        ids = task[key]
        if not ids or len(ids) != len(set(ids)) or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(f"无效或重复的编号：{key}")
    if (set(task["train_init_ids"]) & set(task["test_init_ids"]) or
            min(task["train_max_episode_steps"], task["eval_max_episode_steps"]) < 1):
        raise ValueError("训练与终测须使用互斥初态和正数时限")
    provenance = spec["environment_provenance"]
    for digest in (task["demo_sha256"], provenance["bddl_sha256"], provenance["init_sha256"]):
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("配置中缺少有效的资源 SHA-256")
    sft = spec["sft"]
    if (not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", spec["experiment_id"]) or
            (sft["base_config"], sft["asset_id"]) != ("pi05_libero", "physical-intelligence/libero") or
            sft["num_demos"] != len(task["demo_ids"]) or sft["batch_size"] != 65 or
            not 0 <= sft["warmup_steps"] < sft["steps"] or sft["save_interval"] < 1 or
            not math.isfinite(sft["peak_lr"]) or not 0 < sft["decay_lr"] <= sft["peak_lr"]):
        raise ValueError("任务 LoRA 训练配置无效")
    if spec.get("sft_gate") != {"episodes": 10, "min_successes": 3, "max_successes": 9} or len(task["train_init_ids"]) < 10:
        raise ValueError("SFT 须在 10 个训练初态上评估，成功 3–9 局方可开始在线训练")
    if (online["update_type"], online["step_interval"], online["warmup_complete_episodes"], online["timeout_target"],
            online["batch_size"], online["sub_batch_size"], online["utd_ratio"], online["eval_episodes"],
            online["replan_steps"], online["publish_episodes"]) != ("episode", 40, 10, "terminal_zero", 65, 15, 20, 30, 5, 1):
        raise ValueError("在线配置与第四版正式协议不一致")
    if (spec["fsdp_devices"] != 5 or gpu["physics"] != "native" or gpu["render_backend"] != "egl" or
            gpu["infer_gpu"] != 0 or not 0 <= gpu["render_gpu"] < spec["fsdp_devices"]):
        raise ValueError("正式组需要五卡、原生动力学与独立可配置的 EGL 渲染设备")
    if spec["teacher"]["transport"] != "platform_proxy":
        raise ValueError("双开教师使用平台代理")
    return spec


def build_commands(spec, output, params, official):
    online = spec["online"]
    flags = dict(seed=spec["seed"], fsdp_devices=spec["fsdp_devices"], num_data=len(spec["task"]["demo_ids"]),
                 libero_manifest=output / "task.json", output_dir=output / "runs", num_updates=0, libero_update_budget=0,
                 num_batch=online["publish_episodes"])
    for key in ("replan_steps", "max_steps", "update_type", "step_interval", "warmup_complete_episodes",
                "timeout_target", "batch_size", "utd_ratio", "sub_batch_size", "lambda_sub", "checkpoint_interval"):
        flags[key] = online[key]
    model = dict(spec["td"], pi05_weight_loader_path=params, pi05_assets_dir=official / "assets",
                 pi05_asset_id=spec["sft"]["asset_id"], pi05_actor_warmup_steps=online["actor_warmup_steps"])
    flags.update({f"config.{key}": value for key, value in model.items()})
    common = [sys.executable, "-u", "train_pi_robo.py", "--config_task=configs/task/libero_pro.py",
              "--config=configs/model/expo_ft_libero_v4_config.py", "--libero_experiment_v4"]
    commands = {"sft": [sys.executable, "-m", "scripts.libero_v3.sft", str(output / "sft-manifest.json")]}
    for stage in SFT_EVALUATIONS:
        eval_flags = flags.copy()
        if stage == "sft-guided":
            eval_flags["config.pi05_weight_loader_path"] = official / "params"
            eval_flags["config.pi05_lora"] = False
        commands[stage] = [*common, *(f"--{k}={v}" for k, v in eval_flags.items()), f"--run_name={stage}",
                           "--libero_sft_only", f"--libero_eval_episodes={spec['sft_gate']['episodes']}"]
    commands["sft-guided"].append("--libero_sft_guided")
    for arm, switches in RUN_ARMS.items():
        arm_flags = flags
        if arm == "both" and (override := spec.get("both_online")) is not None:
            arm_flags = dict(flags, libero_manifest=output / "task-both.json")
            for key in ("fsdp_devices", "batch_size", "sub_batch_size"):
                arm_flags[key] = override[key]
        commands[arm] = [*common, *(f"--{k}={v}" for k, v in arm_flags.items()), "--checkpoint_buffer", "--checkpoint_model",
                         f"--libero_eval_episodes={online['eval_episodes']}", f"--run_name={arm}",
                         *(f"--{k}_enabled" for k, on in switches.items() if on)]
    return commands


def resolve_sft(receipt, params_override, expected):
    proof = json.loads(receipt.read_text())
    if proof.get("stage") != "sft" or proof.get("params_sha256") != expected:
        raise ValueError("SFT 回执的阶段或权重摘要不符")
    params = (params_override or Path(proof["artifact"])).resolve()
    if checkpoint_sha256(params) != expected:
        raise ValueError("SFT 权重文件树摘要与回执不符")
    return params


def sft_identity(spec, norm_sha256, assets_lock_sha256):
    task = spec["task"]
    return dict(task={k: task[k] for k in ("id", "task_id", "train_suite", "main_command", "demo_sha256", "demo_ids")},
                sft={k: v for k, v in spec["sft"].items() if k != "legacy_v3"},
                seed=spec["seed"], fsdp_devices=spec["fsdp_devices"], openpi_revision=spec["openpi_revision"],
                norm_sha256=norm_sha256, official_assets_lock_sha256=assets_lock_sha256)


def record_sft_plan(config, spec, output, demo_root, official, openpi, *, guided_probe=False):
    config_key = config.relative_to(ROOT).as_posix()
    dirty = git(ROOT, "status", "--porcelain", "--untracked-files=no")
    if ((dirty and not guided_probe) or
            git(ROOT, "show", f"HEAD:{config_key}") != config.read_text().strip()):
        raise ValueError("请使用已提交的代码和实验配置")
    if (git(openpi, "rev-parse", "HEAD") != spec["openpi_revision"] or
            git(openpi, "status", "--porcelain", "--untracked-files=no")):
        raise ValueError("OpenPI 与锁定的第三版源码不一致")
    task = spec["task"]
    demo = (demo_root / task["demo_path"]).resolve()
    if not demo.is_relative_to(demo_root) or sha256(demo) != task["demo_sha256"]:
        raise ValueError("本任务示范的路径或 SHA-256 不符")
    lock = ROOT / "configs/experiments/libero_v3/pi05-libero-assets.json"
    assets = json.loads(lock.read_text())
    if assets["source"] != spec["sft"]["official_checkpoint"]:
        raise ValueError("SFT 官方预训练权重来源与资源清单不一致")
    norm = f"assets/{spec['sft']['asset_id']}/norm_stats.json"
    verify_official(official, {"objects": {norm: assets["objects"][norm]}})
    norm_digest, lock_digest = sha256(official / norm), sha256(lock)
    config_digest = sha256(config)
    manifest = dict(experiment=spec, code_revision=git(ROOT, "rev-parse", "HEAD"), config_sha256=config_digest,
                    config_path=config_key, openpi_root=str(openpi), official_params=str(official / "params"),
                    official_assets=str(official / "assets"), official_assets_lock_sha256=lock_digest,
                    norm_sha256=norm_digest, task_manifest=str(output / "task.json"),
                    sft_checkpoint_root=str(output / "sft"), sft_final_params=str(final_sft_params(spec, output)),
                    lerobot_home=str(output / "lerobot"), sft_resume_if_interrupted=True,
                    sft_repo_id=f"rsi-v4/{spec['experiment_id']}-{config_digest[:12]}",
                    sft_identity=sft_identity(spec, norm_digest, lock_digest))
    if dirty:
        # 仅独立试跑可在提交前验证，代码变动后须使用新的试跑目录。
        patch = git(ROOT, "diff", "--binary", "HEAD")
        manifest["probe_diff_sha256"] = hashlib.sha256(patch.encode()).hexdigest()
    resources = spec["environment_provenance"]
    entry = dict(task, demo_path=str(demo), bddl_sha256=resources["bddl_sha256"], init_sha256=resources["init_sha256"],
                 fsdp_devices=spec["fsdp_devices"], **spec["gpu"])
    plan_path = output / "sft-manifest.json"
    checkpoint_dir = Path(manifest["sft_final_params"]).parent.parent
    if not plan_path.exists() and (any(checkpoint_dir.glob("*")) or (output / "run-manifest.json").exists()):
        raise ValueError("已有输出缺少此次任务的 SFT 输入记录，请为本次实验使用独立输出目录")
    json_once(output / "task.json", {"tasks": [entry]})
    if (override := spec.get("both_online")) is not None:
        both_task = dict(entry, fsdp_devices=override["fsdp_devices"], render_gpu=override["render_gpu"])
        json_once(output / "task-both.json", {"tasks": [both_task]})
    json_once(plan_path, manifest)
    return manifest


def read_sft_receipt(receipt, plan):
    proof = json.loads(receipt.read_text())
    digest = proof.get("params_sha256")
    if proof.get("stage") != "sft" or not re.fullmatch("[0-9a-f]{64}", str(digest)):
        raise ValueError("SFT 回执缺少有效的阶段或参数摘要")
    identity = proof.get("sft_identity")
    if identity == plan["sft_identity"]:
        return digest, identity
    legacy = plan["experiment"]["sft"].get("legacy_v3")
    if not legacy or digest != legacy["params_sha256"]:
        raise ValueError("SFT 回执与本任务的指令、示范或训练配置不一致")
    config = ROOT / legacy["config_path"]
    if sha256(config) != legacy["config_sha256"]:
        raise ValueError("旧版 SFT 来源配置摘要不一致")
    source = json.loads(config.read_text())
    legacy_identity = sft_identity(source, plan["norm_sha256"], plan["official_assets_lock_sha256"])
    expected = dict(plan["sft_identity"], fsdp_devices=legacy_identity["fsdp_devices"],
                    sft=dict(plan["sft_identity"]["sft"], batch_size=legacy_identity["sft"]["batch_size"]))
    if legacy_identity != expected or (identity is not None and identity != legacy_identity):
        raise ValueError("旧版 SFT 来源与当前任务、示范或回执不一致")
    return digest, legacy_identity


def ensure_sft(output, plan, source, params_override, *, train, lock_fd):
    local = output / "sft.complete.json"
    if source is not None or local.exists():
        receipt = source or local
        digest, identity = read_sft_receipt(receipt, plan)
        params = resolve_sft(receipt, params_override, digest)
        if local.exists():
            if read_sft_receipt(local, plan) != (digest, identity) or Path(json.loads(local.read_text())["artifact"]) != params:
                raise ValueError("已记录的本次 SFT 起点与所选权重不一致")
            return params, digest, identity
        origin = dict(receipt_sha256=sha256(receipt))
    else:
        if not train:
            raise FileNotFoundError("缺少本任务 SFT，请先执行 sft 阶段或提供本任务的 --sft-receipt")
        params = Path(plan["sft_final_params"])
        official = Path(plan["official_params"]).parent
        assets = json.loads((ROOT / "configs/experiments/libero_v3/pi05-libero-assets.json").read_text())
        verify_official(official, assets)
        cmd = build_commands(plan["experiment"], output, params, official)["sft"]
        env = openpi_environment(plan)
        env.update(HF_LEROBOT_HOME=plan["lerobot_home"], WANDB_MODE="disabled")
        # An orphaned trainer still owns the run lock until its checkpoint writes finish.
        subprocess.run(cmd, env=env, cwd=ROOT, check=True, pass_fds=(lock_fd,))
        digest = checkpoint_sha256(params)
        identity = plan["sft_identity"]
        origin = dict(sft_manifest_sha256=sha256(output / "sft-manifest.json"))
    json_once(local, dict(stage="sft", artifact=str(params), params_sha256=digest,
                          sft_identity=identity, origin=origin))
    return params, digest, identity


def openpi_environment(manifest):
    env = os.environ.copy()
    openpi = Path(manifest["openpi_root"])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(openpi / "src"), str(openpi / "packages/openpi-client/src"), env.get("PYTHONPATH"))))
    return env


def sft_gate_result(result, manifest):
    spec = manifest["experiment"]
    task, gate = spec["task"], spec["sft_gate"]
    episodes = gate["episodes"]
    data = json.loads(result.read_text())
    if data["split"] != "train" or data["sft_only"] is not True or data["teacher_calls"] != 0:
        raise ValueError("SFT 门槛须使用训练初态、主命令和零教师调用")
    report = data["tasks"][task["id"]]
    trials = report["trials"]
    if ([trial["init_id"] for trial in trials] != task["train_init_ids"][:episodes] or
            any(type(trial["success"]) is not bool or trial["command"] != task["main_command"]
                or not 1 <= trial["steps"] <= task["train_max_episode_steps"] for trial in trials)):
        raise ValueError("SFT 逐局结果与锁定的初态、主命令或时限不符")
    successes = sum(trial["success"] for trial in trials)
    if report["successes"] != successes or report["episodes"] != episodes:
        raise ValueError("SFT 逐局结果与汇总不符")
    return dict(sft_params_sha256=manifest["sft_params_sha256"], **gate, successes=successes,
                passed=gate["min_successes"] <= successes <= gate["max_successes"])


def preview_observation(stage_dir, manifest):
    """按训练清单取双相机和本体状态，取图进程不接收教师凭据。"""
    import numpy as np

    spec = manifest["experiment"]
    task = spec["task"]
    task_path = Path(manifest["task_manifest"])
    if stage_dir.name == "both" and "both_online" in spec:
        task_path = task_path.with_name("task-both.json")
    env = openpi_environment(manifest)
    for key in ("OPENAI_API_KEY", "RSI_TEACHER_API_KEY"):
        env.pop(key, None)
    configure_stage_gpus(env, spec, stage_dir.name)
    env.update(CUDA_VISIBLE_DEVICES=env["MUJOCO_EGL_DEVICE_ID"], EXPO_FSDP_DEVICES="1",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", RSI_RENDER_REPORT=str(stage_dir / "menu-renderer.json"))
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "observation.npz"
        subprocess.run([sys.executable, "-m", "scripts.libero_v4.menu_observation", str(task_path),
                        str(spec["seed"]), str(dest)], env=env, cwd=ROOT, check=True, stdin=subprocess.DEVNULL)
        with np.load(dest, allow_pickle=False) as data:
            if (data["task_id"].item() != task["task_id"] or data["main_command"].item() != task["main_command"]
                    or data["init_id"].item() != task["train_init_ids"][0]):
                raise ValueError("菜单观测与任务或训练初态不符")
            return {"image": data["image"], "wrist_image": data["wrist_image"], "state": data["state"],
                    "prompt": task["main_command"]}


def _check_online_review(stage_dir, review):
    if stage_dir.name in ("decision", "both") and "guidance" not in review:
        settings = stage_dir / "v4-host-settings.json"
        if not settings.is_file() or json.loads(settings.read_text()).get("teacher_menu_approval") != review["approval"]:
            raise ValueError("旧菜单缺少双视角完成条件，请使用新目录预览菜单")


def _generate_menu(stage_dir, task, teacher_config, fixed_candidate, manifest):
    from expo_ft.subtasks import Teacher

    observation = None
    if stage_dir.name in ("decision", "both"):
        if manifest is None:
            raise ValueError("在线选令菜单需要训练任务清单以获取双视角观测")
        observation = preview_observation(stage_dir, manifest)
    model = teacher_config["responses_model"]
    previous_model = os.environ.get("RSI_TEACHER_MODEL")
    os.environ["RSI_TEACHER_MODEL"] = model
    try:
        teacher = Teacher(stage_dir, model=model, menu_dir=stage_dir / "menus",
                          transport=teacher_config["transport"], v4_menu=True)
        try:
            kwargs = {"observation": observation} if observation is not None else {}
            teacher.build_menu(task["main_command"], fixed_candidate=fixed_candidate, **kwargs)
        finally:
            teacher.close()
    finally:
        if previous_model is None:
            os.environ.pop("RSI_TEACHER_MODEL", None)
        else:
            os.environ["RSI_TEACHER_MODEL"] = previous_model


def preview_both_menu(stage_dir, task, teacher_config, *, fixed_candidate=None, manifest=None):
    from expo_ft.subtasks.teacher import v4_menu_review

    path = stage_dir / "menu-review.json"
    if not path.is_file():
        _generate_menu(stage_dir, task, teacher_config, fixed_candidate, manifest)
    review = v4_menu_review(stage_dir, task["main_command"])
    _check_online_review(stage_dir, review)
    if fixed_candidate is not None and review["subtasks"] != fixed_candidate["subtasks"]:
        raise ValueError("审核回执与指定子命令不符")
    json_once(path, review)
    label = {"decision": "仅在线选令", "hindsight": "仅重标注"}.get(stage_dir.name, "双开")
    lines = [f"{label}待审核 · {task['id']}", f"主命令  {review['main_command']}"]
    guidance = review.get("guidance")
    if guidance:
        lines.extend((f"任务描述  {guidance['task_description']}", f"观测说明  {guidance['observation_guide']}"))
    for index, row in enumerate(review["subtasks"], start=1):
        lines.append(f"{index}. {row['subtask_id']}  {row['instruction']}")
        if guidance:
            lines.append(f"   完成条件  {guidance['completion_conditions'][row['subtask_id']]}")
    lines.extend((f"菜单回执  {path}", f"确认后启动参数  --approve-menu={review['approval']}"))
    print("\n".join(lines), flush=True)


def configure_stage_gpus(env, spec, stage):
    gpu = spec["gpu"]
    if (override := spec.get("both_online")) is not None:
        count = spec["fsdp_devices"]
        if stage == "both":
            count = override["fsdp_devices"]
            gpu = dict(gpu, render_gpu=override["render_gpu"])
        visible = env.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(override["fsdp_devices"]))))
        devices = visible.split(",")
        if len(devices) < count:
            raise ValueError(f"{stage} 需要 {count} 张可见 GPU")
        env.update(CUDA_VISIBLE_DEVICES=",".join(devices[:count]), EXPO_FSDP_DEVICES=str(count))
    configure_egl(env, gpu)


def run_stage(stage, output, manifest, resume, *, lock_fd=None, menu_approval=None, fixed_candidate=None):
    spec = manifest["experiment"]
    stage_dir = output / "runs" / stage
    result = stage_dir / ("sft-evaluation.json" if stage in SFT_EVALUATIONS else "evaluation.json")
    receipt = output / f"{stage}.complete.json"
    previous = None
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if not result.is_file() or previous.get("evaluation_sha256") != sha256(result):
            raise ValueError(f"阶段回执与逐局评估不符：{result}")
        if stage not in SFT_EVALUATIONS:
            return previous
    else:
        stage_dir.mkdir(parents=True, exist_ok=True)
        env = openpi_environment(manifest)
        env.update(WANDB_MODE="disabled", RSI_RENDER_REPORT=str(stage_dir / "renderer.json"))
        configure_stage_gpus(env, spec, stage)
        if stage == "sft-guided":
            assets = json.loads((ROOT / "configs/experiments/libero_v3/pi05-libero-assets.json").read_text())
            verify_official(Path(manifest["official_params"]).parent, assets)
        if stage in TEACHER_ARMS or stage == "sft-guided":
            env.pop("RSI_TEACHER_QUEUE", None)
            env.update(RSI_TEACHER_TRANSPORT=spec["teacher"]["transport"], RSI_TEACHER_MODEL=spec["teacher"]["responses_model"],
                       RSI_TEACHER_MENU_DIR=str(stage_dir / "menus"))
            if not env.get("RSI_TEACHER_PROXY") or not env.get("RSI_TEACHER_BUDGET"):
                raise ValueError("视觉教师需要 RSI_TEACHER_PROXY 与已有的 RSI_TEACHER_BUDGET")
        if stage in TEACHER_ARMS:
            if menu_approval is None:
                preview_both_menu(stage_dir, spec["task"], spec["teacher"], fixed_candidate=fixed_candidate,
                                  manifest=manifest)
                return None
            from expo_ft.subtasks.teacher import require_v4_menu_approval

            require_v4_menu_approval(stage_dir, spec["task"]["main_command"], menu_approval)
            _check_online_review(stage_dir, json.loads((stage_dir / "menu-review.json").read_text()))
            env["RSI_V4_MENU_APPROVAL"] = menu_approval
        cmd = list(manifest["commands"][stage])
        if resume:
            cmd.append("--resume")
        subprocess.run(cmd, env=env, cwd=ROOT, check=True, pass_fds=() if lock_fd is None else (lock_fd,))
    proof = dict(stage=stage, artifact=str(result), evaluation_sha256=sha256(result))
    if stage == "sft-eval":
        proof.update(sft_gate_result(result, manifest))
    elif stage == "sft-guided":
        proof.update(record_guidance_result(output, spec, result), policy="official_pi05_libero",
                     official_assets_lock_sha256=manifest["official_assets_lock_sha256"],
                     baseline_sft_params_sha256=manifest["sft_params_sha256"])
    if previous is not None and previous != proof:
        raise ValueError("SFT 门槛或引导回执与当前权重、逐局结果或通过条件不符")
    json_once(receipt, proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("stage", choices=("check", "prepare", "sft", *RUN_ARMS, *SFT_EVALUATIONS, "all"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--demo-root", type=Path)
    parser.add_argument("--official-checkpoint", type=Path, help="官方 pi05_libero 目录，训练 SFT 时须含完整参数")
    parser.add_argument("--sft-receipt", type=Path, help="可选，复用本任务已完成的 SFT")
    parser.add_argument("--sft-params", type=Path, help="迁移后的参数目录，须与回执文件树摘要一致")
    parser.add_argument("--openpi-root", type=Path, default=ROOT / "expo_ft/agents/vla/openpi")
    parser.add_argument("--render-gpu", type=int, choices=range(5), help="EGL 渲染卡的可见序号，写入本次不可变清单")
    parser.add_argument("--resume", action="store_true", help="从所选在线组自己的断点与回放恢复")
    parser.add_argument("--both-gpus", type=int, choices=(6,), help="双开改用六卡，SFT 及其准入评估沿用五卡")
    menu_options = parser.add_mutually_exclusive_group()
    menu_options.add_argument("--approve-menu", help="人工确认过的双开菜单摘要，从待审核输出取得")
    menu_options.add_argument("--menu-candidate", type=Path, help="预览所用的固定子命令 JSON，原文提交审核")
    args = parser.parse_args()
    config, output = args.config.resolve(), args.output.resolve()
    spec = load_config(config)
    if args.both_gpus is not None:
        if args.stage not in ("check", "prepare", "both"):
            parser.error("--both-gpus 须用于预览、准备或双开")
        if not args.sft_receipt and args.stage != "check":
            parser.error("六卡双开须通过 --sft-receipt 指定原五卡 SFT 回执")
        spec["both_online"] = SIX_GPU_BOTH.copy()
    if args.render_gpu is not None:
        spec["gpu"]["render_gpu"] = args.render_gpu
    if args.resume and args.stage not in RUN_ARMS:
        parser.error("--resume 须指定一个在线组")
    if (args.approve_menu is not None or args.menu_candidate is not None) and args.stage not in (*TEACHER_ARMS, "all"):
        parser.error("菜单选项仅用于教师阶段")
    fixed_candidate = None
    if args.menu_candidate is not None:
        fixed_candidate = json.loads(args.menu_candidate.read_text(encoding="utf-8"))
        if not isinstance(fixed_candidate, dict):
            parser.error("--menu-candidate 需要包含 subtasks 的 JSON 对象")
    if args.stage == "check":
        commands = build_commands(spec, output, args.sft_params or final_sft_params(spec, output),
                                  args.official_checkpoint or Path("<官方pi05_libero目录>"))
        print(json.dumps(dict(experiment=spec, commands=commands), ensure_ascii=False, indent=2))
        return
    if not (args.demo_root and args.official_checkpoint):
        parser.error("实际运行需要 --demo-root 和 --official-checkpoint")
    if args.sft_params and not args.sft_receipt:
        parser.error("--sft-params 须同时提供 --sft-receipt")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        official = args.official_checkpoint.resolve()
        plan = record_sft_plan(config, spec, output, args.demo_root.resolve(), official, args.openpi_root.resolve(),
                               guided_probe=args.stage == "sft-guided")
        params, digest, identity = ensure_sft(output, plan, args.sft_receipt, args.sft_params,
                                             train=args.stage in ("sft", "all"), lock_fd=lock.fileno())
        manifest = dict(plan, sft_final_params=str(params), sft_params_sha256=digest, sft_identity=identity,
                        sft_receipt_sha256=sha256(output / "sft.complete.json"),
                        commands=build_commands(spec, output, params, official))
        json_once(output / "run-manifest.json", manifest)
        if args.stage in ("sft", "prepare"):
            return
        gate = run_stage("sft-eval", output, manifest, False, lock_fd=lock.fileno())
        outcome = "通过" if gate["passed"] else "未通过"
        score = (f"SFT 评估成功 {gate['successes']}/{gate['episodes']} 局，{outcome}继续训练门槛"
                 f"（成功 {gate['min_successes']}–{gate['max_successes']} 局，优先 3–5 局）")
        if args.stage == "sft-eval":
            print(score, flush=True)
            return
        if args.stage == "sft-guided":
            guided = run_stage(args.stage, output, manifest, False, lock_fd=lock.fileno())
            print(f"同一组 {gate['episodes']} 局，主命令成功 {gate['successes']} 局，全引导成功 {guided['successes']} 局。"
                  f"共执行 {guided['total']} 条子命令，去重后 {guided['unique']} 条。", flush=True)
            return
        if not gate["passed"]:
            raise SystemExit(score)
        print(score, flush=True)
        for stage in ARMS if args.stage == "all" else (args.stage,):
            if run_stage(stage, output, manifest, args.resume, lock_fd=lock.fileno(),
                         menu_approval=args.approve_menu, fixed_candidate=fixed_candidate) is None:
                return
        record_paired_result(output, spec["task"])


if __name__ == "__main__":
    main()
