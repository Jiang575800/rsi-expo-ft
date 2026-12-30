"""在任务 28 成功退出后，串行运行第四版三项任务。"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "rsi-task28-hindsight-sxp132-1206"
CODE = ROOT / "code"
RUNTIME = PREVIOUS / "runtime"
OPENPI = PREVIOUS / "sources/code/expo_ft/agents/vla/openpi"
PHYSICAL_GPUS = (0, 2, 3, 4, 5)
TASK_IDS = (5, 63, 45)


def read_json(path):
    return json.loads(path.read_text())


def exit_status(path):
    return (path.read_text().strip() or None) if path.is_file() else None


def set_status(state, **details):
    path = ROOT / "queue-status.json"
    value = {"state": state, **details}
    if path.is_file() and read_json(path) == value:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def predecessor_status(root):
    for name in ("prepare", "sft-gate", "hindsight"):
        exit_code = exit_status(root / f"{name}.exit")
        if exit_code not in (None, "0"):
            return f"任务 28 的 {name} 阶段退出码为 {exit_code}，等待恢复"
    if exit_status(root / "hindsight.exit") != "0":
        return "等待任务 28 仅轮末重标注组成功退出"
    receipt = root / "experiment/hindsight.complete.json"
    evaluation = root / "experiment/runs/hindsight/evaluation.json"
    if not receipt.is_file() or not evaluation.is_file():
        return "任务 28 已退出，等待完整终测回执"
    proof = read_json(receipt)
    if proof.get("stage") != "hindsight" or proof.get("evaluation_sha256") != hashlib.sha256(evaluation.read_bytes()).hexdigest():
        return "任务 28 的完成回执与终测摘要不符"
    return None


def gpu_blockers():
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used", "--format=csv,noheader,nounits",
    ], text=True)
    devices = {int(index): (uuid, name, int(memory))
               for index, uuid, name, memory in (map(str.strip, row.split(",")) for row in rows.splitlines())}
    if any(index not in devices or "RTX 5090" not in devices[index][1] for index in PHYSICAL_GPUS):
        raise RuntimeError("指定的五张 RTX 5090 与服务器设备枚举不符")
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader",
    ], text=True).splitlines()
    active = {entry.strip() for entry in processes}
    return [index for index in PHYSICAL_GPUS if devices[index][0] in active or devices[index][2] >= 256]


def wait_for_resources(**details):
    while True:
        if reason := predecessor_status(PREVIOUS):
            set_status("等待前置任务", reason=reason, **details)
        elif not (ROOT / "assets.ready").is_file():
            exit_code = exit_status(ROOT / "assets.exit")
            set_status("等待公共资源", asset_exit=exit_code, **details)
        elif busy := gpu_blockers():
            set_status("等待指定显卡释放", busy=busy, **details)
        else:
            return
        time.sleep(30)


def environment():
    env = os.environ.copy()
    env.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, PHYSICAL_GPUS)),
        EXPO_FSDP_DEVICES="5", JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_MEM_FRACTION="0.90",
        CUDA_ROOT=str(RUNTIME / "env/lib/python3.12/site-packages/nvidia/cuda_nvcc"),
        PYNPUT_BACKEND="dummy", MPLBACKEND="Agg", WANDB_MODE="disabled", PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
        __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
        LIBERO_CONFIG_PATH=str(ROOT / "libero-config"),
        PATH=f"{RUNTIME / 'env/bin'}:{env['PATH']}",
        PYTHONPATH=os.pathsep.join(map(str, (CODE, OPENPI / "src", OPENPI / "packages/openpi-client/src", ROOT / "libero"))),
    )
    for name, folder in (("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "cache"), ("HF_HOME", "hf"),
                         ("JAX_COMPILATION_CACHE_DIR", "jax-cache"), ("OPENPI_DATA_HOME", "openpi-cache")):
        path = ROOT / "runtime" / folder
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    return env


def task_spec(task_id):
    return read_json(ROOT / "configs" / f"libero90_task{task_id}.json")


def run_path(task_id):
    return ROOT / "runs" / f"task{task_id}"


def execute_stage(task_id, stage, *arguments, env=None):
    config = CODE / "configs/experiments/libero_v4" / f"libero90_task{task_id}.json"
    command = [str(RUNTIME / "env/bin/python"), "-u", "-m", "scripts.libero_v4.run", str(config), stage,
               "--output", str(run_path(task_id)), "--demo-root", str(ROOT / "demos"),
               "--openpi-root", str(OPENPI), "--official-checkpoint", str(ROOT / "official"), *arguments]
    with (ROOT / "logs" / f"task{task_id}-{stage}.log").open("a") as log:
        subprocess.run(command, cwd=CODE, env=env or environment(), stdout=log, stderr=subprocess.STDOUT,
                       check=True, pass_fds=(LOCK_FD,))


def gate_score(task_id):
    gate = read_json(run_path(task_id) / "sft-eval.complete.json")
    if gate["passed"] is not (3 <= gate["successes"] <= 9):
        raise ValueError("准入回执与第四版规则不一致")
    return gate["successes"]


def eligible_tasks(scores):
    return sorted((task_id for task_id in TASK_IDS if 3 <= scores.get(task_id, -1) <= 9),
                  key=lambda task_id: scores[task_id] >= 6)


def execute_queue():
    scores, failures, finished = {}, {}, []
    for task_id in TASK_IDS:
        wait_for_resources(next_task=task_id)
        try:
            for stage in ("sft", "sft-eval"):
                set_status("筛选任务", task=task_id, stage=stage, scores=scores, failures=failures)
                execute_stage(task_id, stage)
            scores[task_id] = gate_score(task_id)
        except (subprocess.CalledProcessError, OSError, ValueError) as error:
            failures[task_id] = str(error)
    for task_id in eligible_tasks(scores):
        wait_for_resources(next_task=task_id)
        set_status("运行双关", task=task_id, scores=scores, failures=failures)
        try:
            execute_stage(task_id, "baseline")
            finished.append(task_id)
        except (subprocess.CalledProcessError, OSError, ValueError) as error:
            failures[task_id] = str(error)
    set_status("双关阶段结束", scores=scores, failures=failures, baseline_finished=finished,
               both_pending=finished)


def open_teacher_environment():
    env = environment()
    if not env.get("RSI_TEACHER_API_KEY"):
        raise RuntimeError("双开需要已授权的教师凭据交接")
    budget = Path(env.get("RSI_TEACHER_BUDGET", str(PREVIOUS / "teacher/budget.jsonl")))
    if not budget.is_file() or not budget.with_name(budget.name + ".head").is_file():
        raise RuntimeError("未找到现有教师预算账本及其锁文件")
    env.setdefault("RSI_TEACHER_PROXY", "http://127.0.0.1:38148")
    env["RSI_TEACHER_BUDGET"] = str(budget)
    return env


def teacher_stage(task_id, approval, resume):
    if predecessor_status(PREVIOUS) is not None:
        raise RuntimeError("前置任务尚未通过终测回执核验")
    if not (run_path(task_id) / "baseline.complete.json").is_file() or not 3 <= gate_score(task_id) <= 9:
        raise RuntimeError("此任务须先通过 SFT 准入并完成双关")
    candidate = ROOT / "menus" / f"libero90_task{task_id}.json"
    env = open_teacher_environment()
    if approval is None:
        execute_stage(task_id, "both", "--menu-candidate", str(candidate), env=env)
        return
    review = read_json(run_path(task_id) / "runs/both/menu-review.json")
    if (review["approval"] != approval or review["subtasks"] != read_json(candidate)["subtasks"] or
            review["main_command"] != task_spec(task_id)["task"]["main_command"]):
        raise ValueError("人工确认摘要与候选主命令、子命令或顺序不一致")
    if busy := gpu_blockers():
        raise RuntimeError(f"所需显卡仍被占用：{busy}")
    extra = ("--resume",) if resume else ()
    execute_stage(task_id, "both", "--approve-menu", approval, *extra, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=TASK_IDS, help="为已经完成双关的任务预览或运行双开")
    parser.add_argument("--approval", help="由实验负责人明确确认的菜单摘要")
    parser.add_argument("--resume", action="store_true", help="按原批准菜单恢复双开")
    args = parser.parse_args()
    if (args.approval and args.task is None) or (args.resume and not args.approval):
        parser.error("确认摘要需要任务编号，续跑还需要已确认的菜单摘要")
    with (ROOT / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        global LOCK_FD
        LOCK_FD = lock.fileno()
        if args.task is None:
            execute_queue()
        else:
            teacher_stage(args.task, args.approval, args.resume)


if __name__ == "__main__":
    main()
