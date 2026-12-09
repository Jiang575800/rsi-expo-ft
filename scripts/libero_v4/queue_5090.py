"""SXP_132 上串行执行任务 28 对照与条件消融。凭据只从启动管道读取。"""
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from expo_ft.subtasks import Teacher
from expo_ft.subtasks._storage import read_json, write_json
from expo_ft.subtasks.budget import Budget
from scripts.libero_v4 import run
from scripts.libero_v4.paired import record_paired_result


ROOT = run.ROOT.parent
SOURCE = ROOT.parent / "rsi-task28-hindsight-sxp132-1206"
RUNTIME = SOURCE / "runtime"
OPENPI = SOURCE / "sources/code/expo_ft/agents/vla/openpi"
OFFICIAL = ROOT.parent / "rsi-v4-composite-5090-1206/official"
OUT = Path("/data1/users/sxp") / ROOT.name / "task28"
CONFIG = run.ROOT / "configs/experiments/libero_v4/libero90_task28.json"
GPUS = (2, 0, 3, 5, 4)
LEDGER = ROOT / "teacher/budget.jsonl"


def status(state, **details):
    record = {"state": state, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **details}
    record["budget"] = Budget(LEDGER).status()
    write_json(ROOT / "status.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def configure():
    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, GPUS)),
        EXPO_FSDP_DEVICES="5", JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false",
        XLA_PYTHON_CLIENT_ALLOCATOR="platform", JAX_ENABLE_COMPILATION_CACHE="false",
        LD_PRELOAD=str(RUNTIME / "compat/nccl-2.32.6/libnccl.so.2"),
        PYNPUT_BACKEND="dummy", MPLBACKEND="Agg", WANDB_MODE="disabled", PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
        __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
        LIBERO_CONFIG_PATH=str(SOURCE / "libero-config"), OPENPI_DATA_HOME=str(RUNTIME / "openpi-cache"),
        PATH=f"{RUNTIME / 'env/bin'}:{os.environ['PATH']}",
        PYTHONPATH=os.pathsep.join(map(str, (run.ROOT, SOURCE / "sources/pro"))),
        RSI_TEACHER_MODEL="gpt-6.2-astra", RSI_TEACHER_TRANSPORT="platform_proxy",
        RSI_TEACHER_PROXY="http://127.0.0.1:7890", RSI_TEACHER_BUDGET=str(LEDGER),
    )
    for key in ("RSI_TEACHER_QUEUE", "RSI_TEACHER_ENDPOINT", "RSI_V4_MENU_APPROVAL", "OPENAI_API_KEY"):
        os.environ.pop(key, None)
    for name in ("TMPDIR", "XDG_CACHE_HOME", "HF_HOME"):
        folder = ROOT / "runtime" / name
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(folder)


def prepare(lock_fd):
    """核验已有专家组的权重、环境、训练配置和逐局结果，复用一次正式评估。"""
    spec = run.load_config(CONFIG)
    source = SOURCE / "experiment"
    previous = read_json(source / "run-manifest.json")
    if previous["config_sha256"] != run.sha256(CONFIG) or previous["experiment"] != spec:
        raise ValueError("旧实验与本轮任务或配置不一致")
    plan = run.record_sft_plan(CONFIG, spec, OUT, SOURCE / "demos", OFFICIAL, OPENPI, guided_probe=True)
    params, digest, identity = run.ensure_sft(OUT, plan, source / "sft.complete.json", None,
                                             train=False, lock_fd=lock_fd)
    manifest = dict(plan, sft_final_params=str(params), sft_params_sha256=digest, sft_identity=identity,
                    sft_receipt_sha256=run.sha256(OUT / "sft.complete.json"),
                    commands=run.build_commands(spec, OUT, params, OFFICIAL))
    run.json_once(OUT / "run-manifest.json", manifest)
    path = source / "runs/sft-eval/sft-evaluation.json"
    proof = read_json(source / "sft-eval.complete.json")
    if (proof["stage"] != "sft-eval" or proof["evaluation_sha256"] != run.sha256(path)
            or run.sft_gate_result(path, manifest) != {k: proof[k] for k in run.sft_gate_result(path, manifest)}):
        raise ValueError("专家评估与权重或初态不符")
    dest = OUT / "runs/sft-eval/sft-evaluation.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    run.json_once(dest, read_json(path))
    run.json_once(OUT / "sft-eval.complete.json", dict(proof, artifact=str(dest), evaluation_sha256=run.sha256(dest)))
    run.run_stage("sft-eval", OUT, manifest, False, lock_fd=lock_fd)
    return manifest


def wait_for_memory(stage):
    while True:
        rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.free",
                                        "--format=csv,noheader,nounits"], text=True)
        devices = {int(i): (name, int(free)) for i, name, free in
                   (line.split(",") for line in rows.splitlines())}
        if any("RTX 5090" not in devices[i][0] for i in GPUS):
            raise RuntimeError("指定设备不是本次 5090")
        free = [devices[i][1] for i in GPUS]
        if stage == "sft-guided":
            ready = free[0] >= 20000 and min(free) >= 4000
        else:
            ready = free[0] >= 29200 and min(free) >= 20500
        if ready:
            return
        status("等待显存", stage=stage, free_mib=free)
        time.sleep(60)


def execute(stage, manifest, lock_fd, approval=None):
    if not (OUT / f"{stage}.complete.json").exists():
        wait_for_memory(stage)
    status("运行中", stage=stage)
    resume = stage in run.RUN_ARMS and (OUT / "runs" / stage / "v4-host-settings.json").exists()
    return run.run_stage(stage, OUT, manifest, resume, lock_fd=lock_fd, menu_approval=approval)


def experiment4(manifest, lock_fd):
    from scripts.libero_v4.guidance_analysis import select_menu

    spec = manifest["experiment"]
    execute("baseline", manifest, lock_fd)
    status("筛选实测菜单")
    with closing(Teacher(OUT / "selection", model=spec["teacher"]["responses_model"],
                         transport="platform_proxy", v4_menu=True)) as teacher:
        candidate = select_menu(OUT, teacher)
    for stage in ("decision", "hindsight", "both"):
        directory = OUT / "runs" / stage
        status("审核实测指令", stage=stage)
        run.preview_both_menu(directory, spec["task"], spec["teacher"], fixed_candidate=candidate, manifest=manifest)
        review = read_json(directory / "menu-review.json")
        if review["subtasks"] != candidate["subtasks"] or review["main_command"] != spec["task"]["main_command"]:
            raise ValueError("候选指令或顺序与回执不符")
        if stage == "both":
            path = ROOT / "approved-menu.txt"
            while not path.exists() or path.read_text().strip() != review["approval"]:
                status("双开等待用户确认实测菜单", review=str(directory / "menu-review.json"))
                time.sleep(60)
        execute(stage, manifest, lock_fd, review["approval"])
    record_paired_result(OUT, spec["task"])
    results = {}
    for stage in run.RUN_ARMS:
        result = OUT / "runs" / stage / "evaluation.json"
        if read_json(OUT / f"{stage}.complete.json")["evaluation_sha256"] != run.sha256(result):
            raise ValueError("终测回执不匹配")
        data = read_json(result)
        report = data["tasks"][spec["task"]["id"]]
        trials = report["trials"]
        if (data["teacher_calls"] or data["split"] != "test" or data["sft_only"]
                or [r["init_id"] for r in trials] != spec["task"]["test_init_ids"]
                or any(r["command"] != spec["task"]["main_command"] for r in trials)):
            raise ValueError("四组终测口径不一致")
        results[stage] = {"successes": sum(t["success"] for t in trials), "episodes": len(trials),
                          "success_rate": report["success_rate"]}
    write_json(OUT / "experiment4.json", results)
    status("实验 4 已完成", results=results)


def main():
    os.umask(0o077)
    configure()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Budget.initialize_v4(LEDGER)
        key = sys.stdin.readline().strip().strip('"')
        if not key.startswith("sk-") or not key.isascii() or any(c.isspace() for c in key):
            raise ValueError("启动管道未收到合法凭据")
        os.environ["RSI_TEACHER_API_KEY"] = key
        try:
            status("核验专家 SFT 和配对初态")
            manifest = prepare(lock.fileno())
            execute("sft-guided", manifest, lock.fileno())
            status("分析实验 2")
            from scripts.libero_v4 import guidance_analysis

            analysis = guidance_analysis.analyze(OUT)
            report = str(OUT / "experiment2-analysis.md")
            if not analysis["improved"]:
                status("实验 2 未超过专家组，结束", report=report)
            elif len(guidance_analysis.successful_subtask_ids(analysis)) < 2:
                status("实验 2 成功局中不同的非主命令少于两条，不启动实验 4，结束", report=report)
            else:
                experiment4(manifest, lock.fileno())
        except Exception as exc:
            status("中断", reason=type(exc).__name__)
            traceback.print_exc()
            raise SystemExit(1) from None


if __name__ == "__main__":
    main()
