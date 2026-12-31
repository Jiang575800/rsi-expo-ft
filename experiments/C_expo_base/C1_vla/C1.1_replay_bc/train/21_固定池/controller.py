"""三卡队列，延长到 18 日中午。旧 E5 在原进程内完成。"""

import datetime
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent
SRC = R.parent / "rsi-next-task5-prep-1210"
RUNS = R / "runs"
TZ = datetime.timezone(datetime.timedelta(hours=8))
END = datetime.datetime(2026, 12, 18, 12, tzinfo=TZ).timestamp()
SHA = "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0"
CURRENT = "E5_142_520"


def read(f):
    return json.loads(f.read_text())


def save(f, d):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(f)


def publish(stage, **more):
    r = dict(
        stage=stage,
        pid=os.getpid(),
        at=datetime.datetime.now(TZ).isoformat(timespec="seconds"),
        **more,
    )
    save(R / "status.json", r)
    with (R / "events.jsonl").open("a") as out:
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(r, flush=True)


def stopped():
    return time.time() >= END or (R / "STOP").exists()


def proc(pid):
    """用启动时钟和进程组识别具体进程，兼容由容器 1 号进程回收的已结束作业。"""
    try:
        row = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return row[0], int(row[1]), int(row[2]), int(row[19])
    except (FileNotFoundError, ProcessLookupError):
        return None


def living(pid, birth):
    row = proc(pid)
    return bool(row and row[0] not in ("Z", "X") and row[2:] == (pid, birth))


def retire_previous():
    """仅处理本次延时前已暂停且持有本目录锁的旧调度进程，不对作业或进程组发信号。"""
    s = read(R / "status.json")
    assert (s["run"], s["pid"], s["child"]) == (CURRENT, 334837, 801750)
    assert proc(334837) == ("T", 1, 334837, 400808615)
    assert proc(801750)[1:] == (334837, 801750, 405402500)
    assert Path("/proc/334837/fd/3").resolve() == R / "control.lock" and Path(
        "/proc/801750/fd/1"
    ).resolve() == R / (CURRENT + ".log")
    for pid, filename in ((334837, "controller.py"), (801750, "fixed_bc.py")):
        assert os.fsencode(R / filename) in Path(
            f"/proc/{pid}/cmdline"
        ).read_bytes().split(b"\0")
    assert not stopped()
    # 旧脚本把 17 日中午作为内存常量，恢复运行会误停正在计算的 E5。
    os.kill(334837, signal.SIGKILL)


def guard(pid, birth, name, child=None):
    while child.poll() is None if child else living(pid, birth):
        if stopped():
            for sig in (signal.SIGTERM, signal.SIGKILL):
                if living(pid, birth):
                    os.killpg(pid, sig)
                for _ in range(20):
                    if child:
                        child.poll()
                    if not living(pid, birth):
                        break
                    time.sleep(1)
            if living(pid, birth):
                raise RuntimeError("截止后进程状态仍需人工核验")
            publish("截止", run=name)
            return False
        time.sleep(3)
    if child and child.returncode:
        raise RuntimeError(f"{name} 退出码 {child.returncode}")
    return True


def verify(name, end):
    folder = RUNS / name
    result = read(folder / "完成.json")
    assert result["更新"] == end and result["组"] == name
    assert result["Q与编辑器及温度更新"] == [0] * 4
    assert len((folder / "更新.jsonl").read_text().splitlines()) == end
    assert read(folder / "预检.json")["清单散列"] == SHA
    for n in [32, 64, 130, 260, 520]:
        if n <= end:
            ev = read(folder / f"评估-{n:03d}.json")
            assert ev["组"] == name and ev["更新"] == n
            assert [e["初态"] for e in ev["逐局"]] == list(range(20, 50))
            assert sum(e["整任务成功"] for e in ev["逐局"]) == ev["整任务成功"]
            assert read(folder / f"诊断-{n:03d}.json")["step"] == n
    return name


def adopt():
    # 无需重新加载基座、回放或优化器，也不重新计步。
    if not living(801750, 405402500):
        return True
    assert Path("/proc/801750/fd/1").resolve() == R / (CURRENT + ".log")
    publish(
        "训练与评估",
        run=CURRENT,
        child=801750,
        arm="E5",
        seed=142,
        target=520,
        birth=405402500,
        extension=True,
    )
    if not guard(801750, 405402500, CURRENT):
        return False
    verify(CURRENT, 520)
    publish("完成单组", run=CURRENT)
    return True


def idle():
    for _ in range(30):
        if stopped():
            return False
        use = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if not use:
            return True
        time.sleep(3)
    raise RuntimeError("设备另有进程，保护当前任务")


def worker(cmd, env, name, stage, **meta):
    if not idle() or stopped():
        return False
    with (R / (name + ".log")).open("xb") as log:
        p = subprocess.Popen(
            cmd,
            cwd=SRC / "baseline-code",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        birth = proc(p.pid)[3]
        publish(stage, run=name, child=p.pid, birth=birth, **meta)
        return guard(p.pid, birth, name, p)


def launch(arm, seed, end):
    assert arm in (
        "E1",
        "E2",
        "E3",
        "E4",
        "E5",
        "E6",
        "E7",
        "E8",
        "E9",
        "E10",
    ) and end in (130, 260, 520)
    assert hashlib.sha256((R / "plan.json").read_bytes()).hexdigest() == SHA
    assert (R / "base.json").is_file()
    if stopped():
        return False
    first = name = f"{arm}_{seed}_{end}"
    n = 0
    while (R / (name + ".log")).exists() or (RUNS / name).exists():
        if (RUNS / name / "完成.json").exists():
            return verify(name, end)
        n += 1
        name = f"{first}_r{n}"
    commands = read(SRC / "baseline-180/启动配置.json")["命令"][3:]
    remove = {
        "--output_dir",
        "--run_name",
        "--libero_episode_budget",
        "--checkpoint_buffer",
        "--checkpoint_model",
        "--keep_period",
    }
    args = [arg for arg in commands if arg.split("=", 1)[0] not in remove]
    env = dict(
        os.environ,
        RSI_BC_GROUP=name,
        ARM=arm,
        TRAIN_KEY=str(seed),
        END_STEP=str(end),
        BASELINE="0",
        PLAN_SHA=SHA,
        MASK_BASE="E2",
        RSI_RENDER_REPORT=str(R / f"egl-{name}.json"),
    )
    script = "masked_bc.py" if arm in ("E6", "E7", "E8", "E9", "E10") else "fixed_bc.py"
    cmd = [
        sys.executable,
        "-u",
        str(R / script),
        *args,
        f"--output_dir={RUNS}",
        f"--run_name={name}",
        "--keep_period=1",
    ]
    if not worker(cmd, env, name, "训练与评估", arm=arm, seed=seed, target=end):
        return False
    verify(name, end)
    publish("完成单组", run=name)
    return name


def main():
    os.chdir(R)
    with open(R / "extension.lock", "a") as ext, open(R / "control.lock", "a") as lock:
        fcntl.flock(ext, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1:] == ["--handover"]:
            retire_previous()
        elif sys.argv[1:]:
            raise ValueError("调度参数错误")
        for _ in range(40):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.1)
        else:
            raise RuntimeError("已存在调度进程")
        state = read(R / "status.json")
        if (
            "birth" in state
            and living(state["child"], state["birth"])
            and state["child"] != 801750
        ):
            raise RuntimeError("已有运行中的子进程，不重复启动")
        try:
            if not adopt() or stopped():
                return
            # 在在训进程完成后读取本轮的分析策略。
            from extension import proceed

            proceed(launch, worker, publish, END)
            if read(R / "status.json")["stage"] != "截止":
                publish("截止" if stopped() else "预算收尾")
        except BaseException as error:
            prev = read(R / "status.json")
            publish("出错", run=prev.get("run"), cause=type(error).__name__)
            raise


if __name__ == "__main__":
    main()
