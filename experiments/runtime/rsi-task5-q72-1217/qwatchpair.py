"""本轮独立守护。每分钟记录，每20分钟正式巡检，每6小时形成阶段回执。"""

import fcntl, os, sys, subprocess, signal, time, json, re
from pathlib import Path
import q72pair as q

R = q.R
D = R / "monitor"
B = q.read(R / "budget.json")
P = Path("/proc")


def append(name, x):
    with (D / name).open("a") as f:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")


def held(p):
    with (R / p).open("a") as l:
        try:
            fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def workers():
    out = []
    for a in P.glob("[0-9]*/cmdline"):
        try:
            argv = a.read_bytes().split(b"\0")
            if any(
                x.startswith(os.fsencode(R) + b"/")
                and x.endswith(b".py")
                and not x.endswith((b"/q72.py", b"/qwatch67.py"))
                for x in argv
            ):
                out.append(int(a.parent.name))
        except (ProcessLookupError, FileNotFoundError):
            pass
    return out


def identity(s):
    pid = s.get("worker")
    if (
        not pid
        or not s.get("identity")
        or s["identity"][0] != pid
        or q.proc(pid) != s["identity"]
    ):
        return False
    p = P / str(pid)
    try:
        return (
            (p / "fd/1").resolve(strict=True) == R / (s["name"] + ".log")
            and os.fsencode(R / s["script"])
            in (p / "cmdline").read_bytes().split(b"\0")
            and q.proc(pid) == s["identity"]
        )
    except OSError:
        return False


def stop_owned(ids):
    for f in q.A.glob("*.start.json"):
        s = q.read(f)
        if s["worker"] not in ids or not identity(s):
            continue
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not identity(s):
                break
            os.killpg(s["worker"], sig)
            append("actions.jsonl", dict(at=q.stamp(), name=s["name"], signal=sig.name))
            for _ in range(20):
                if not identity(s):
                    break
                time.sleep(1)


def ledger():
    groups = []
    for path in sorted(q.A.glob("*.start.json")):
        s = q.read(path)
        name = s["name"]
        f = q.A / (name + ".result.json")
        result = q.read(f) if f.is_file() else {}
        base = (R.parent / "rsi-task5-force-1218" if name.startswith(("260_cross67_", "214_cover50_", "211_force38_")) else R) / "runs" / name
        tr = base / "更新.jsonl"
        ev = []
        for e in sorted(base.glob("评估-*.json")):
            try:
                z = q.read(e)
                if len(z["逐局"]) == 30:
                    ev.append([z["更新"], z["整任务成功"], z["曾入屉"]])
            except (ValueError, KeyError):
                pass
        groups.append(
            dict(
                name=name,
                started=s["started"],
                ok=result.get("ok"),
                rc=result.get("rc"),
                seconds=result.get("seconds"),
                steps=len(tr.read_bytes().splitlines()) if tr.exists() else 0,
                evals=ev,
            )
        )
    return groups


def tick():
    t = int(time.time())
    s = q.read(R / "status.json")
    stop = t >= B["end"] or (R / "STOP").exists()
    locked = held("q72.lock")
    outer = held("q72.outer.lock")
    ids = workers()
    if stop and ids and (not locked or t >= B["end"] + 40):
        stop_owned(ids)
        ids = workers()
    try:
        gpu = q.gpu()
        metrics = [
            list(map(int, x.split(",")))
            for x in subprocess.check_output(
                [
                    "nvidia-smi",
                    "--id=0,1","--query-gpu=index,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                timeout=8,
                text=True,
            ).splitlines()
        ]
    except (ValueError, subprocess.SubprocessError, OSError):
        gpu = None
        metrics = []
    summary = ledger()
    active = next((a for a in reversed(summary) if a["name"] == s.get("name")), {})
    state = "执行中" if ids else "等待"
    if stop:
        state = "已停止" if not ids and not locked else "正在收尾"
    elif not locked:
        state = "调度退出待复核"
        if ids:
            state = "仍有进程，禁止重启"
        elif (
            not outer
            and gpu == []
            and len(metrics) == 2
            and not (R / "PAUSE").exists() and not any((q.PAIR.parent.parent/k).exists() for k in ('STOP','PAUSE'))
            and t < B["final"] - 600
        ):
            state = "确认空闲"
            hist = D / "recovery.json"
            a = q.read(hist) if hist.exists() else dict(first=t, times=[])
            if (
                t - a["first"] >= 90
                and len(a["times"]) < 4
                and (not a["times"] or t - a["times"][-1] >= 240)
                and not held("q72.lock")
                and not held("q72.outer.lock")
                and not workers()
                and not q.gpu()
                and not (R / "STOP").exists()
            ):
                a["times"].append(t)
                q.put(hist, a)
                with (R / "run72.log").open("ab") as f:
                    p = subprocess.Popen(
                        ["bash", "startpair.sh"],
                        stdin=subprocess.DEVNULL,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        cwd=R,
                        start_new_session=True,
                    )
                state = "已尝试恢复调度"
                append("actions.jsonl", dict(at=q.stamp(), pid=p.pid, action=state))
            else:
                q.put(hist, a)
    elif ids and identity(s):
        name = s["name"]
        base = (R.parent / "rsi-task5-force-1218" if name.startswith(("260_cross67_", "214_cover50_", "211_force38_")) else R) / "runs" / name
        files = [R / (name + ".log"), *base.glob("*.json*")]
        if t - max(x.stat().st_mtime for x in files if x.exists()) > 1800:
            state = "半小时未见进展，需复核，不抢占"
    elif not ids and t - s["utc"] > 1200:
        state = "等待新决策超过20分钟"
    if locked or ids or gpu != []:
        hist = D / "recovery.json"
        if hist.exists():
            a = q.read(hist)
            a["first"] = t
            q.put(hist, a)
    ended = stop and not ids and not locked
    v = dict(
        utc=t,
        at=q.stamp(),
        pid=os.getpid(),
        state=state,
        held=locked,
        workers=ids,
        owned=identity(s),
        gpu=gpu,
        stats=metrics,
        current=active,
        left=max(0, B["end"] - t),
        groups=summary,
    )
    q.put(D / "latest.json", v)
    append("samples.jsonl", {k: x for k, x in v.items() if k != "groups"})
    slot = (t - B["t0"]) // 1200
    if not (D / f"check-{slot:03}.json").is_file():
        q.put(D / f"check-{slot:03}.json", v)
    block = (t - B["t0"]) // 21600
    if block >= 1 and not (D / f"summary-{block:02}.json").exists():
        q.put(D / f"summary-{block:02}.json", v)
    if (R / "qreportpair.py").is_file() and (
        ended
        or t >= B["final"]
        or not (D / "report.time").exists()
        or t - (D / "report.time").stat().st_mtime > 1180
    ):
        with (D / "report.log").open("ab") as log:
            if (
                subprocess.run(
                    [sys.executable, "-B", "qreportpair.py"],
                    cwd=R,
                    timeout=90,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ).returncode
                == 0
            ):
                (D / "report.time").touch()
    if ended:
        q.put(D / "final.json", v)
    return ended


if __name__ == "__main__":
    os.umask(0o077)
    os.chdir(R)
    D.mkdir(exist_ok=True)
    with (D / "watch.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        while time.time() <= B["end"] + 600:
            try:
                if tick():
                    break
            except Exception as exc:
                append(
                    "errors.jsonl",
                    dict(
                        at=q.stamp(),
                        err=type(exc).__name__,
                        line=exc.__traceback__.tb_lineno,
                    ),
                )
            time.sleep(60 if B["end"] > time.time() + 60 else 5)
