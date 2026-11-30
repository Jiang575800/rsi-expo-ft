"""解析已归档的单任务配置，依次启动 LoRA、留出评估及两组在线对照。"""
import argparse
import base64
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
STAGES = ("sft", "sft-eval", "baseline", "both")


def validate_config(spec):
    task, sft, online = spec["task"], spec["sft"], spec["online"]
    if spec["schema_version"] != 2 or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", spec["experiment_id"]):
        raise ValueError("运行配置版本或实验编号无效")
    if "tasks" in spec or not isinstance(task, dict) or not task["main_command"].strip():
        raise ValueError("每份配置须指定一个任务及其官方主命令")
    demo_path = Path(task["demo_path"])
    if demo_path.is_absolute() or ".." in demo_path.parts or not re.fullmatch(r"[0-9a-f]{64}", task["demo_sha256"]):
        raise ValueError("示范路径须相对数据目录，并提供 SHA-256")
    for ids, count, label in ((task["demo_ids"], 30, "示范"), (task["test_init_ids"], 30, "评估初态"),
                              (task["train_init_ids"], len(task["train_init_ids"]), "采集初态")):
        if len(ids) != count or not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != count:
            raise ValueError(f"{label}编号需要非负、互异且达到规定数量")
    if task["train_suite"] != task["test_suite"] or set(task["train_init_ids"]) & set(task["test_init_ids"]):
        raise ValueError("采集与评估须使用同一个套件下的互斥初态")
    if (sft["num_demos"], online["eval_episodes"]) != (30, 30):
        raise ValueError("第三版每个任务使用 30 条示范及 30 局评估")
    if (sft["batch_size"], online["batch_size"], online["sub_batch_size"], online["utd_ratio"]) != (64, 64, 16, 20):
        raise ValueError("本版预热和在线主批量均为 64，附加批量为 16，UTD 为 20")
    if (online["update_type"] != "episode" or "step_interval" in online
            or type(online["updates_per_episode"]) is not int or online["updates_per_episode"] < 1
            or online["publish_episodes"] != 1):
        raise ValueError("每个完整回合结束并发布可用标签后，按任务清单规定的正整数次数更新")
    if (sft["base_config"], sft["asset_id"]) != ("pi05_libero", "physical-intelligence/libero"):
        raise ValueError("第三版使用官方 π₀.₅ LIBERO 架构及归一化")
    devices = spec["fsdp_devices"]
    if (devices < 1 or sft["batch_size"] % devices or online["sub_batch_size"] % devices
            or not math.isfinite(online["lambda_sub"]) or online["lambda_sub"] <= 0
            or not 0 <= sft["warmup_steps"] < sft["steps"] or sft["save_interval"] < 1
            or not 0 < sft["decay_lr"] <= sft["peak_lr"]
            or online["max_steps"] < 1 or online["replan_steps"] != 5):
        raise ValueError("SFT、设备或辅助监督参数无效")
    if spec["teacher"] != {"menu_audit_retries": 1, "transport": "stream", "decision_model": "gpt-6-luna",
                           "decision_endpoint": "/v1/decisions", "responses_model": "gpt-6.2-astra",
                           "responses_endpoint": "/v1/responses"}:
        raise ValueError("第三版菜单审核允许一次重试，教师使用持久中继、Luna Decisions 与 Astra Responses")
    if spec["arms"] != {"sft-eval": {"decision": False, "hindsight": False},
                        "baseline": {"decision": False, "hindsight": False},
                        "both": {"decision": True, "hindsight": True}}:
        raise ValueError("运行配置须包含 LoRA 评估、双关与双开")


def load_config(path):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(spec)
    return spec


def final_sft_params(spec, output):
    sft = spec["sft"]
    return output / "sft" / sft["base_config"] / spec["experiment_id"] / str(sft["steps"] - 1) / "params"


def build_commands(spec, output, *, official=None):
    sft, online = spec["sft"], spec["online"]
    official = official or Path("<官方pi05_libero目录>")
    manifest = output / "task.json"
    commands = {"sft": [sys.executable, "-m", "scripts.libero_v3.sft", str(output / "run-manifest.json")]}
    common = [
        sys.executable, "-u", "train_pi_robo.py",
        "--config_task=configs/task/libero_pro.py", "--config=configs/model/expo_ft_libero_v3_config.py",
        "--libero_experiment_v3", f"--libero_manifest={manifest}", f"--num_data={sft['num_demos']}",
        f"--config.pi05_weight_loader_path={final_sft_params(spec, output)}",
        f"--config.pi05_assets_dir={official / 'assets'}", f"--config.pi05_asset_id={sft['asset_id']}",
        f"--config.pi05_actor_warmup_steps={online['actor_warmup_steps']}",
        f"--seed={spec['seed']}", f"--fsdp_devices={spec['fsdp_devices']}",
        f"--output_dir={output / 'runs'}", f"--replan_steps={online['replan_steps']}",
        f"--max_steps={online['max_steps']}", f"--update_type={online['update_type']}",
        f"--num_updates={online['updates_per_episode']}",
        f"--batch_size={online['batch_size']}", f"--utd_ratio={online['utd_ratio']}",
        f"--sub_batch_size={online['sub_batch_size']}", f"--lambda_sub={online['lambda_sub']}",
        f"--libero_eval_episodes={online['eval_episodes']}", "--libero_update_budget=0", f"--num_batch={online['publish_episodes']}",
        "--checkpoint_model", "--checkpoint_buffer", f"--checkpoint_interval={online['checkpoint_interval']}",
    ]
    for arm, switches in spec["arms"].items():
        command = [*common, f"--run_name={arm}"]
        if arm == "sft-eval":
            command.append("--libero_sft_only")
        if switches["decision"]:
            command.append("--decision_enabled")
        if switches["hindsight"]:
            command.append("--hindsight_enabled")
        commands[arm] = command
    return commands


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args]).decode().strip()


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_official(official, asset_lock):
    import google_crc32c

    for relative_path, obj in asset_lock["objects"].items():
        path = official / relative_path
        if path.stat().st_size != obj["bytes"]:
            raise ValueError(f"官方文件大小不匹配：{path}")
        checksum = google_crc32c.Checksum()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024**2), b""):
                checksum.update(chunk)
        if base64.b64encode(checksum.digest()).decode("ascii") != obj["crc32c"]:
            raise ValueError(f"官方文件 CRC32C 不匹配：{path}")


def checkpoint_sha256(params):
    files = sorted(path for path in params.rglob("*") if path.is_file())
    if not files:
        raise FileNotFoundError(f"检查点没有参数文件：{params}")
    entries = [(path.relative_to(params).as_posix(), sha256(path)) for path in files]
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def json_once(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != data:
            raise ValueError(f"现有运行记录与本次配置不一致：{path}")
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def record_run(config, spec, output, demo_root, official, openpi, commands):
    revision = git(ROOT, "rev-parse", "HEAD")
    config_key = config.relative_to(ROOT).as_posix()
    if git(ROOT, "status", "--porcelain", "--untracked-files=no") or (
            git(ROOT, "show", f"HEAD:{config_key}") != config.read_text(encoding="utf-8").strip()):
        raise ValueError("运行前须把本次代码和实验配置提交到 Git")
    if git(openpi, "rev-parse", "HEAD") != spec["openpi_revision"] or git(openpi, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("OpenPI 源码与实验配置锁定版本不一致")
    asset_lock_path = ROOT / "configs/experiments/libero_v3/pi05-libero-assets.json"
    asset_lock = json.loads(asset_lock_path.read_text(encoding="utf-8"))
    if asset_lock["source"] != spec["sft"]["official_checkpoint"]:
        raise ValueError("官方初始化来源与权重文件锁不一致")
    verify_official(official, asset_lock)
    task = spec["task"]
    demo_path = (demo_root / task["demo_path"]).resolve()
    if sha256(demo_path) != task["demo_sha256"]:
        raise ValueError("示范文件的 SHA-256 与配置不一致")
    params = official / "params"
    norm = official / "assets" / spec["sft"]["asset_id"] / "norm_stats.json"
    resolved = {
        "experiment": spec, "code_revision": revision, "config_path": config_key, "config_sha256": sha256(config),
        "openpi_root": str(openpi), "official_params": str(params), "official_assets": str(official / "assets"),
        "norm_sha256": sha256(norm), "official_assets_lock_sha256": sha256(asset_lock_path),
        "task_manifest": str(output / "task.json"),
        "sft_checkpoint_root": str(output / "sft"), "sft_final_params": str(final_sft_params(spec, output)),
        "lerobot_home": str(output / "lerobot"),
        "teacher_queue": str(output / "teacher-queue"), "commands": commands,
    }
    json_once(output / "run-manifest.json", resolved)
    json_once(output / "task.json", {"tasks": [{**task, "demo_path": str(demo_path)}]})
    return resolved


def run_stage(stage, output, manifest):
    receipt = output / f"{stage}.complete.json"
    artifact = Path(manifest["sft_final_params"]) if stage == "sft" else (
        output / "runs" / stage / ("sft-evaluation.json" if stage == "sft-eval" else "evaluation.json"))
    if receipt.is_file():
        if not artifact.exists():
            raise FileNotFoundError(f"运行回执对应的产物缺失：{artifact}")
        return
    if stage != "sft":
        final = Path(manifest["sft_final_params"])
        sft_receipt = output / "sft.complete.json"
        if not sft_receipt.is_file() or not final.is_dir():
            raise FileNotFoundError(f"此阶段需要本次任务已完成的 LoRA 检查点：{final}")
        if json.loads(sft_receipt.read_text(encoding="utf-8"))["params_sha256"] != checkpoint_sha256(final):
            raise ValueError("LoRA 检查点与本次 SFT 运行回执不一致")
    env = os.environ.copy()
    env.update(WANDB_MODE="disabled", RSI_TEACHER_MODEL=manifest["experiment"]["teacher"]["responses_model"],
               RSI_TEACHER_QUEUE=manifest["teacher_queue"], RSI_TEACHER_MENU_DIR=str(output / "menus"),
               HF_LEROBOT_HOME=manifest["lerobot_home"])
    openpi = Path(manifest["openpi_root"])
    search_paths = [str(openpi / "src"), str(openpi / "packages/openpi-client/src")]
    if env.get("PYTHONPATH"):
        search_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(search_paths)
    if stage == "both":
        from expo_ft.subtasks import relay

        queue = relay.queue_directory(manifest["teacher_queue"])
        heartbeat_path = queue / "heartbeat.json"
        heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8")) if heartbeat_path.is_file() else {}
        if (heartbeat.get("transport") != "stream" or time.time() - heartbeat.get("time", 0) > 45
                or heartbeat.get("model") != env["RSI_TEACHER_MODEL"]
                or heartbeat.get("decision_backend") != relay.DECISION_BACKEND):
            raise RuntimeError("双开组需要已连接到本次队列且模型匹配的 Mac 持久中继")
    subprocess.run(manifest["commands"][stage], cwd=ROOT, env=env, check=True)
    if not artifact.exists():
        raise FileNotFoundError(f"阶段退出后缺少产物：{artifact}")
    result = {"stage": stage, "artifact": str(artifact)}
    if stage == "sft":
        result["params_sha256"] = checkpoint_sha256(artifact)
    json_once(receipt, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("stage", choices=("check", "all", *STAGES))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--demo-root", type=Path)
    parser.add_argument("--official-checkpoint", type=Path)
    parser.add_argument("--openpi-root", type=Path, default=ROOT / "expo_ft/agents/vla/openpi")
    args = parser.parse_args()
    config, output = args.config.resolve(), args.output.resolve()
    spec = load_config(config)
    official = args.official_checkpoint.resolve() if args.official_checkpoint else None
    openpi = args.openpi_root.resolve()
    commands = build_commands(spec, output, official=official)
    if args.stage == "check":
        print(json.dumps({"experiment": spec, "commands": commands, "teacher_queue": str(output / "teacher-queue")},
                         ensure_ascii=False, indent=2))
        return
    if args.demo_root is None or official is None:
        parser.error("实际运行需要 --demo-root 与 --official-checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = record_run(config, spec, output, args.demo_root.resolve(), official, openpi, commands)
        for stage in STAGES if args.stage == "all" else (args.stage,):
            run_stage(stage, output, manifest)


if __name__ == "__main__":
    main()
