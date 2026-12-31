"""仅本次队列的容器内巡检。无网络授权，结果和告警写入作业输出卷。"""

import contextlib
import datetime
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import controller as c

R = c.R
D = R / "巡检记录"
P = Path("/proc")
FINAL = {"预算收尾", "截止"}
WORK = ("fixed_bc.py", "masked_bc.py", "timing_eval.py")
GROUP = r"E(?:10|[1-9])_(?:42|142|242)_(?:130|260|520)(?:_r[0-9]+)?"
NAMES = re.compile(rf"(?:{GROUP}|time_{GROUP}_(?:130|260|520)(?:_r[0-9]+)?)")
LOCKS = ("extension.lock", "control.lock")
LABEL = {
    "running": "运行中",
    "stalled": "超过半小时未见进度，保留现场",
    "orphan": "调度退出，等待现有子进程结束",
    "locked": "调度锁占用",
    "unknown": "无法确认显卡状态",
    "busy": "设备占用，暂缓恢复",
    "wait": "等待复核",
    "limit": "已达恢复次数上限",
    "budget": "剩余时间不足以重启",
    "restart": "已发起恢复",
    "final": "已停止调度",
    "unsafe": "进程或结果未通过核验，保留现场",
    "error": "巡检遇到错误，稍后重试",
    "closing": "等待本队列结束",
}


def decide(
    *,
    final,
    controller,
    workers,
    locked,
    gpu,
    missing_seconds,
    attempts,
    total,
    remaining,
    stalled,
):
    if final:
        return "final"
    if controller:
        return "stalled" if stalled else "running"
    if workers:
        return "orphan"
    if locked:
        return "locked"
    if gpu is None:
        return "unknown"
    if gpu:
        return "busy"
    if attempts >= 2 or total >= 5:
        return "limit"
    if remaining <= 540:
        return "budget"
    if missing_seconds < 90 * (2**attempts):
        return "wait"
    return "restart"


def now():
    return datetime.datetime.now(c.TZ).isoformat(timespec="seconds")


def append(filename, obj):
    with (D / filename).open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def save(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def argv(pid):
    return (P / str(pid) / "cmdline").read_bytes().split(b"\0")


def owned(pid, birth, name):
    """发信号前重查 PID、启动时钟、进程组、脚本、参数、日志及工作路径。"""
    row = c.proc(pid)
    if (
        not row
        or row[0] in ("Z", "X")
        or row[2:] != (pid, birth)
        or not NAMES.fullmatch(name)
    ):
        return False
    base = P / str(pid)
    try:
        args = argv(pid)
        if (base / "fd/1").resolve(strict=True) != R / (name + ".log") or (
            base / "cwd"
        ).resolve(strict=True) != (c.SRC / "baseline-code").resolve():
            return False
        if name.startswith("time_"):
            m = re.fullmatch(rf"time_({GROUP})_(130|260|520)(?:_r[0-9]+)?", name)
            ok = bool(
                m
                and os.fsencode(R / "timing_eval.py") in args
                and args[-5:-1] == [b"--run", m[1].encode(), b"--step", m[2].encode()]
            )
        else:
            ok = (
                any(os.fsencode(R / p) in args for p in WORK[:2])
                and ("--run_name=" + name).encode() in args
                and os.fsencode("--output_dir=" + str(c.RUNS)) in args
            )
        return ok and c.living(pid, birth)
    except (OSError, RuntimeError):
        return False


def inventory():
    sched = []
    workers = []
    scripts = {os.fsencode(R / p) for p in WORK}
    for base in P.glob("[0-9]*"):
        pid = int(base.name)
        try:
            args = argv(pid)
            if os.fsencode(R / "controller.py") in args:
                sched.append(pid)
            if scripts.intersection(args):
                workers.append(pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return sched, workers


def locked():
    with contextlib.ExitStack() as stack:
        for n in LOCKS:
            lock = stack.enter_context((R / n).open("r+"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    return False


def gpu_info():
    def query(kind, cols):
        return (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--query-{kind}={cols}",
                    "--format=csv,noheader,nounits",
                ],
                timeout=8,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
            .splitlines()
        )

    try:
        usage = [
            list(map(int, line.split(",")))
            for line in query("gpu", "index,utilization.gpu,memory.used")
        ]
        if sorted(row[0] for row in usage) != [0, 1, 2]:
            return None, []
        return list(map(int, query("compute-apps", "pid"))), usage
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, []


def stop_request(s):
    return c.stopped() or s["stage"] in FINAL


def verify_all():
    if (
        not __debug__
        or hashlib.sha256((R / "plan.json").read_bytes()).hexdigest() != c.SHA
    ):
        raise ValueError("清单校验未通过")
    for p in c.RUNS.glob("*/完成.json"):
        name = p.parent.name
        if not re.fullmatch(GROUP, name):
            raise ValueError("组名异常")
        c.verify(name, int(name.split("_")[2]))


def start_again(s, memory, key):
    verify_all()
    if (
        (R / "暂停恢复").exists()
        or inventory() != ([], [])
        or locked()
        or gpu_info()[0] != []
    ):
        return "unsafe"
    if c.read(R / "status.json") != s or stop_request(s) or c.END - time.time() <= 540:
        return "unsafe"
    # 锁由原 controller 在启动时独占。先保存次数，以防守护进程同时退出。
    memory["counts"][key] = memory["counts"].get(key, 0) + 1
    memory["absent"] = time.time()
    save(D / "恢复次数.json", memory)
    with (R / "control.log").open("ab") as log:
        p = subprocess.Popen(
            ["bash", str(R / "start.sh")],
            cwd=R,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    append(
        "恢复.jsonl",
        {"at": now(), "pid": p.pid, "group": key, "attempt": memory["counts"][key]},
    )
    return "restart"


def quiet_for(s):
    name = s.get("run") or ""
    if not NAMES.fullmatch(name):
        return time.time() - (R / "status.json").stat().st_mtime
    folder = c.RUNS / name
    candidates = [
        R / "status.json",
        R / (name + ".log"),
        folder / "更新.jsonl",
        *folder.glob("*.json"),
    ]
    return time.time() - max(
        item.stat().st_mtime for item in candidates if item.is_file()
    )


def clean_orphans(workers):
    recent = {}
    for line in (R / "events.jsonl").read_text().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if "birth" in event:
            recent[event["child"]] = event
    for pid in workers:
        event = recent.get(pid)
        if not event:
            continue
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not owned(pid, event["birth"], event["run"]):
                break
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                break
            append(
                "恢复.jsonl",
                {"at": now(), "pid": pid, "group": event["run"], "signal": sig.name},
            )
            for _ in range(20):
                if not c.living(pid, event["birth"]):
                    break
                time.sleep(1)


def inspect_once():
    s = c.read(R / "status.json")
    key = re.sub(r"_r[0-9]+$", "", s.get("run") or "queue")
    ctl, work = inventory()
    gpu, usage = gpu_info()
    final = stop_request(s)
    lock = locked() if not ctl else True
    mem = D / "恢复次数.json"
    history = c.read(mem) if mem.exists() else {"counts": {}, "absent": None}
    t = time.time()
    old = history["absent"]
    history["absent"] = (
        None if (ctl or work or lock or final or gpu != []) else (old or t)
    )
    if history["absent"] != old:
        save(mem, history)
    n = history["counts"]
    action = decide(
        final=final,
        controller=bool(ctl),
        workers=len(work),
        locked=lock,
        gpu=None if gpu is None else bool(gpu),
        missing_seconds=t - (history["absent"] or t),
        attempts=n.get(key, 0),
        total=sum(n.values()),
        remaining=c.END - t,
        stalled=quiet_for(s) > 1800,
    )
    if action == "restart":
        try:
            action = start_again(s, history, key)
        except Exception as exc:
            append(
                "异常.jsonl",
                {"at": now(), "kind": type(exc).__name__, "phase": "恢复核验"},
            )
            action = "unsafe"
    if final and (ctl or work):
        # 优先交由原调度器截止。仅在其消失或截止后 45 秒仍未退出时补查。
        if work and (not ctl or t >= c.END + 45) and c.stopped():
            clean_orphans(work)
            ctl, work = inventory()
        if ctl or work:
            action = "closing"
    return {
        "at": now(),
        "timestamp": int(time.time()),
        "pid": os.getpid(),
        "stage": s["stage"],
        "run": s.get("run"),
        "controllers": ctl,
        "workers": work,
        "gpu_pids": gpu,
        "gpu_stats": usage,
        "restarts": sum(n.values()),
        "action": action,
        "text": LABEL[action],
    }


def record(entry):
    latest = D / "状态.json"
    prev = c.read(latest) if latest.exists() else {}
    save(latest, entry)
    append("巡检.jsonl", entry)
    action = entry["action"]
    if action != prev.get("action") and (
        action not in ("running", "wait", "closing")
        or prev.get("action")
        in (
            "restart",
            "orphan",
            "unsafe",
            "stalled",
            "busy",
            "unknown",
            "limit",
            "error",
        )
    ):
        label = "自动巡检 · " + datetime.datetime.now(c.TZ).strftime("%m%d-%H%M%S")
        desc = entry["text"] + "。"
        if action == "final":
            desc = "本队列的调度和训练进程均已退出。"
        if action == "running":
            desc = "已再次检测到本队列调度进程。"
        save(
            D / (label + ".json"),
            {"text": desc + f"本次守护共尝试恢复 {entry['restarts']} 次。"},
        )
    try:
        data = json.loads(
            subprocess.check_output(
                [sys.executable, "-B", str(R / "report.py")],
                cwd=R,
                timeout=30,
                stderr=subprocess.DEVNULL,
            )
        )
        save(D / "待同步.json", data)
        if action == "final":
            save(D / "收尾.json", data)
            return True
    except Exception as exc:
        append(
            "异常.jsonl", {"at": now(), "kind": type(exc).__name__, "phase": "进度留存"}
        )
    return False


def main():
    os.umask(0o077)
    D.mkdir(mode=0o700, exist_ok=True)
    with (D / "server_watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if (D / "收尾.json").exists():
            return
        while time.time() < c.END + 600:
            try:
                entry = inspect_once()
                if record(entry):
                    return
            except Exception as exc:
                append(
                    "异常.jsonl",
                    {"at": now(), "kind": type(exc).__name__, "phase": "巡检"},
                )
            delay = c.END - time.time()
            time.sleep(10 if delay <= 0 else min(60, max(1, delay)))


if __name__ == "__main__":
    main()
