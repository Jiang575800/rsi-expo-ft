"""第四版单任务运行入口，复用第三版 SFT；两个在线组独立采集、更新和终测。"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from expo_ft.env.libero_gpu import configure_egl
from scripts.libero_v3.run import ROOT, checkpoint_sha256, git, json_once, sha256, verify_official
from scripts.libero_v4.paired import record_paired_result


ARMS = {"baseline": {"decision": False, "hindsight": False}, "both": {"decision": True, "hindsight": True}}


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
    for digest in (task["demo_sha256"], provenance["bddl_sha256"], provenance["init_sha256"], spec["sft"]["params_sha256"]):
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("配置中缺少有效的资源 SHA-256")
    if (online["update_type"], online["step_interval"], online["warmup_complete_episodes"], online["timeout_target"],
            online["batch_size"], online["sub_batch_size"], online["utd_ratio"], online["eval_episodes"],
            online["replan_steps"], online["publish_episodes"]) != ("episode", 40, 10, "terminal_zero", 64, 16, 20, 30, 5, 1):
        raise ValueError("在线配置与第四版正式协议不一致")
    if (spec["fsdp_devices"] != 4 or gpu["physics"] != "native" or gpu["render_backend"] != "egl" or
            gpu["infer_gpu"] != 0 or not 0 <= gpu["render_gpu"] < spec["fsdp_devices"]):
        raise ValueError("正式组需要四卡、原生动力学与独立可配置的 EGL 渲染设备")
    if spec["teacher"]["transport"] != "platform_proxy":
        raise ValueError("双开教师使用平台代理")
    return spec


def build_commands(spec, output, params, official):
    online = spec["online"]
    flags = dict(seed=spec["seed"], fsdp_devices=spec["fsdp_devices"], num_data=len(spec["task"]["demo_ids"]),
                 libero_manifest=output / "task.json", output_dir=output / "runs", num_updates=0, libero_update_budget=0,
                 libero_eval_episodes=online["eval_episodes"], num_batch=online["publish_episodes"])
    for key in ("replan_steps", "max_steps", "update_type", "step_interval", "warmup_complete_episodes",
                "timeout_target", "batch_size", "utd_ratio", "sub_batch_size", "lambda_sub", "checkpoint_interval"):
        flags[key] = online[key]
    model = dict(spec["td"], pi05_weight_loader_path=params, pi05_assets_dir=official / "assets",
                 pi05_asset_id=spec["sft"]["asset_id"], pi05_actor_warmup_steps=online["actor_warmup_steps"])
    flags.update({f"config.{key}": value for key, value in model.items()})
    common = [sys.executable, "-u", "train_pi_robo.py", "--config_task=configs/task/libero_pro.py",
              "--config=configs/model/expo_ft_libero_v4_config.py", "--libero_experiment_v4",
              "--checkpoint_buffer", "--checkpoint_model", *(f"--{k}={v}" for k, v in flags.items())]
    commands = {"sft-eval": [*common, "--run_name=sft-eval", "--libero_sft_only"]}
    for arm, switches in spec["arms"].items():
        commands[arm] = [*common, f"--run_name={arm}", *(f"--{k}_enabled" for k, on in switches.items() if on)]
    return commands


def resolve_sft(receipt, params_override, expected):
    proof = json.loads(receipt.read_text())
    if proof.get("stage") != "sft" or proof.get("params_sha256") != expected:
        raise ValueError("SFT 回执与配置锁定的第三版权重不符")
    params = (params_override or Path(proof["artifact"])).resolve()
    if checkpoint_sha256(params) != expected:
        raise ValueError("SFT 权重文件树摘要与回执不符")
    return params


def record_run(config, spec, output, demo_root, receipt, params_override, official, openpi):
    config_key = config.relative_to(ROOT).as_posix()
    if (git(ROOT, "status", "--porcelain", "--untracked-files=no") or
            git(ROOT, "show", f"HEAD:{config_key}") != config.read_text().strip()):
        raise ValueError("请使用已提交的代码和实验配置")
    if (git(openpi, "rev-parse", "HEAD") != spec["openpi_revision"] or
            git(openpi, "status", "--porcelain", "--untracked-files=no")):
        raise ValueError("OpenPI 与锁定的第三版源码不一致")
    task = spec["task"]
    demo = (demo_root / task["demo_path"]).resolve()
    if not demo.is_relative_to(demo_root) or sha256(demo) != task["demo_sha256"]:
        raise ValueError("本任务示范的路径或 SHA-256 不符")
    params = resolve_sft(receipt, params_override, spec["sft"]["params_sha256"])
    lock = ROOT / "configs/experiments/libero_v3/pi05-libero-assets.json"
    norm = f"assets/{spec['sft']['asset_id']}/norm_stats.json"
    norm_lock = json.loads(lock.read_text())["objects"][norm]
    verify_official(official, {"objects": {norm: norm_lock}})
    commands = build_commands(spec, output, params, official)
    manifest = dict(experiment=spec, code_revision=git(ROOT, "rev-parse", "HEAD"), config_sha256=sha256(config),
                    config_path=config_key, openpi_root=str(openpi), sft_final_params=str(params),
                    sft_receipt_sha256=sha256(receipt), norm_sha256=sha256(official / norm),
                    commands=commands)
    resources = spec["environment_provenance"]
    entry = dict(task, demo_path=str(demo), bddl_sha256=resources["bddl_sha256"], init_sha256=resources["init_sha256"],
                 fsdp_devices=spec["fsdp_devices"], **spec["gpu"])
    json_once(output / "task.json", {"tasks": [entry]})
    json_once(output / "run-manifest.json", manifest)
    return manifest


def run_stage(stage, output, manifest, resume):
    spec = manifest["experiment"]
    stage_dir = output / "runs" / stage
    result = stage_dir / ("sft-evaluation.json" if stage == "sft-eval" else "evaluation.json")
    receipt = output / f"{stage}.complete.json"
    if receipt.exists():
        if json.loads(receipt.read_text()).get("evaluation_sha256") != sha256(result):
            raise ValueError(f"阶段回执与逐局评估不符：{result}")
        return
    stage_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(WANDB_MODE="disabled", RSI_RENDER_REPORT=str(stage_dir / "renderer.json"))
    configure_egl(env, spec["gpu"])
    openpi = Path(manifest["openpi_root"])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(openpi / "src"), str(openpi / "packages/openpi-client/src"), env.get("PYTHONPATH"))))
    if stage == "both":
        env.pop("RSI_TEACHER_QUEUE", None)
        env.update(RSI_TEACHER_TRANSPORT=spec["teacher"]["transport"], RSI_TEACHER_MODEL=spec["teacher"]["responses_model"],
                   RSI_TEACHER_MENU_DIR=str(stage_dir / "menus"))
        if not env.get("RSI_TEACHER_PROXY") or not env.get("RSI_TEACHER_BUDGET"):
            raise ValueError("双开需要 RSI_TEACHER_PROXY 与已有的 RSI_TEACHER_BUDGET")
    cmd = list(manifest["commands"][stage])
    if resume:
        cmd.append("--resume")
    subprocess.run(cmd, env=env, cwd=ROOT, check=True)
    json_once(receipt, dict(stage=stage, artifact=str(result), evaluation_sha256=sha256(result)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("stage", choices=("check", "prepare", *ARMS, "sft-eval", "all"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--demo-root", type=Path)
    parser.add_argument("--official-checkpoint", type=Path, help="含第三版所用归一化文件的目录")
    parser.add_argument("--sft-receipt", type=Path)
    parser.add_argument("--sft-params", type=Path, help="已迁移的第三版 SFT 参数目录")
    parser.add_argument("--openpi-root", type=Path, default=ROOT / "expo_ft/agents/vla/openpi")
    parser.add_argument("--render-gpu", type=int, choices=range(4), help="EGL 渲染卡的可见序号，写入本次不可变清单")
    parser.add_argument("--resume", action="store_true", help="从所选在线组自己的断点与回放恢复")
    args = parser.parse_args()
    config, output = args.config.resolve(), args.output.resolve()
    spec = load_config(config)
    if args.render_gpu is not None:
        spec["gpu"]["render_gpu"] = args.render_gpu
    if args.resume and args.stage not in ARMS:
        parser.error("--resume 须指定一个在线组")
    if args.stage == "check":
        commands = build_commands(spec, output, args.sft_params or Path("<第三版SFT参数>"),
                                  args.official_checkpoint or Path("<第三版归一化目录>"))
        print(json.dumps(dict(experiment=spec, commands=commands), ensure_ascii=False, indent=2))
        return
    if not all((args.demo_root, args.official_checkpoint, args.sft_receipt)):
        parser.error("实际运行需要 --demo-root、--official-checkpoint 和 --sft-receipt")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = record_run(config, spec, output, args.demo_root.resolve(), args.sft_receipt,
                              args.sft_params, args.official_checkpoint.resolve(), args.openpi_root.resolve())
        if args.stage == "prepare":
            return
        for stage in ARMS if args.stage == "all" else (args.stage,):
            run_stage(stage, output, manifest, args.resume)
        if args.stage != "sft-eval":
            record_paired_result(output, spec["task"])


if __name__ == "__main__":
    main()
