"""本任务唯一的顺序执行器。所有结果在新目录追加，退出后从未完成的组重试。"""

import fcntl, subprocess, os, sys, time, json, signal, hashlib, re, datetime
from pathlib import Path

R = Path(__file__).resolve().parent
S = R.parent / "rsi-next-task5-prep-1210"
Q = R / "queue"
A = R / "receipts"
TZ = datetime.timezone(datetime.timedelta(hours=8))


def read(p):
    return json.loads(p.read_text())


def put(p, v):
    t = p.with_suffix(".part")
    t.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False))
    t.replace(p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stamp():
    return datetime.datetime.now(TZ).isoformat(timespec="seconds")


def log(event, **values):
    d = dict(at=stamp(), utc=int(time.time()), pid=os.getpid(), event=event, **values)
    with (R / "events.jsonl").open("a") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    put(R / "status.json", d)
    print(d, flush=True)


PAIR=R.parent/'rsi-task5-force-1218/cross67/pair'
ALLOW=['__RSI_GPU_0__','__RSI_GPU_1__']
def gpu():
    def smi(cmd):
        return subprocess.check_output(['nvidia-smi','--id=0,1',cmd,'--format=csv,noheader'],timeout=10,text=True).splitlines()
    if [s.strip() for s in smi('--query-gpu=uuid')]!=ALLOW:raise RuntimeError('GPU 映射变化')
    return [int(row.split(',')[0]) for row in smi('--query-compute-apps=pid,gpu_uuid') if row.split(',')[-1].strip() in ALLOW]


def proc(pid):
    try:
        s = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        if s[0] not in ("X", "Z"):
            return [int(s[2]), int(s[19])]
    except (FileNotFoundError, ProcessLookupError):
        pass


def active():
    for cmd in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if any(
                x.startswith(os.fsencode(R) + b"/q")
                and x.endswith(b".py")
                and int(cmd.parent.name) != os.getpid()
                for x in cmd.read_bytes().split(b"\0")
            ):
                return True
        except (FileNotFoundError, ProcessLookupError):
            pass
    return False


def original_args():
    drop = {
        "--output_dir",
        "--run_name",
        "--libero_episode_budget",
        "--checkpoint_buffer",
        "--checkpoint_model",
        "--keep_period",
    }
    return [
        x
        for x in read(S / "baseline-180/启动配置.json")["命令"][3:]
        if x.split("=", 1)[0] not in drop
    ]


def args():
    a=original_args()
    for old,new in [('--fsdp_devices=3','--fsdp_devices=2'),('--libero_manifest='+str(S/'baseline-180/task.json'),'--libero_manifest='+str(PAIR/'task.json'))]:
        assert a.count(old)==1
        a[a.index(old)]=new
    return a


def stop():
    return time.time() >= B["end"] or (R / "STOP").exists()


def run(k, spec, attempt):
    name = k if attempt == 0 else k + "_r" + str(attempt)
    script = spec["script"]
    assert script=="qfitpair.py" and name==k and spec==next(j['spec'] for j in read(PAIR/'矩阵.json')['jobs'][-3:] if j['name']==k)
    if any((d/n).exists() for d in [R,PAIR.parent.parent] for n in ['STOP','PAUSE']):return
    if (
        not re.fullmatch(r"(?:q[a-zA-Z0-9_]+|fixed_bc)\.py", script)
        or not (R / script).is_file()
    ):
        raise ValueError("未批准的训练入口")
    if (R / script).is_symlink():
        raise ValueError("入口不能是链接")
    if stop() or active() or gpu():
        return
    sha0 = sha(R / "plan.json")
    assert sha0 == "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0"
    cmd = ["bash", str(S / "task5-env.sh"), str(R / script)]
    if spec.get("native", True):
        cmd += args() + [
            f"--output_dir={R}/runs",
            f"--run_name={name}",
            "--keep_period=1",
        ]
    cmd += spec.get("args", [])
    e = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0,1",
        EXPO_FSDP_DEVICES="2",
        MUJOCO_EGL_DEVICE_ID="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        TRAIN_KEY=str(spec.get("seed", 42)),
        END_STEP=str(spec.get("end", 16)),
        ARM=spec.get("arm", "E2"),
        RSI_BC_GROUP=name,
        BASELINE="0",
        MASK_BASE="E2",
        PLAN_SHA=sha0,
        RSI_RENDER_REPORT=str(R / ("egl-" + name + ".json")),
    )
    for key, val in spec.get("env", {}).items():
        assert re.fullmatch("Q[A-Z0-9_]+", key)
        e[key] = str(val)
    t = time.time()
    if stop():
        return
    with (R / (name + ".log")).open("xb") as out:
        p = subprocess.Popen(
            cmd,
            cwd=S / "baseline-code",
            env=e,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        identity = proc(p.pid)
        meta = dict(
            name=name,
            key=k,
            worker=p.pid,
            identity=identity,
            script=script,
            sha=sha(R / script),
            plan=sha0,
            spec=spec,
            started=t,
        )
        put(A / (name + ".start.json"), meta)
        log("启动", **meta)
        while p.poll() is None:
            if stop() or time.time() >= t + spec.get("timeout", 14400):
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    if (
                        identity
                        and proc(p.pid) == identity
                        and identity[0] == p.pid
                        and Path(f"/proc/{p.pid}/fd/1").resolve() == R / (name + ".log")
                    ):
                        os.killpg(p.pid, sig)
                    try:
                        p.wait(timeout=18)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                break
            time.sleep(3)
    ok = p.returncode == 0
    if spec.get("expect"):
        expected = R / spec["expect"].replace("{name}", name)
        ok = ok and expected.is_file()
    if script in ("fixed_bc.py", "qtrain.py") and ok:
        f = R / "runs" / name
        ok = (
            read(f / "完成.json")["更新"]
            == int(e["END_STEP"])
            == len((f / "更新.jsonl").read_text().splitlines())
        )
        if script == "qtrain.py":
            for n in (64, 130, 260, 520):
                if n <= int(e["END_STEP"]):
                    z = read(f / f"评估-{n:03d}.json")
                    assert len(z["逐局"]) == 30 and [
                        x["初态"] for x in z["逐局"]
                    ] == list(range(20, 50))
                    assert z["整任务成功"] == sum(x["整任务成功"] for x in z["逐局"])
    result = dict(
        **meta,
        ok=ok,
        rc=p.returncode,
        seconds=round(time.time() - t, 2),
        finished=stamp(),
    )
    put(A / (name + ".result.json"), result)
    if ok:
        put(A / (k + ".ok.json"), result)
    log(
        "已完成" if ok else "失败",
        name=name,
        seconds=result["seconds"],
        rc=p.returncode,
    )


def dispatch():
    if (R / "PAUSE").exists() or active() or gpu():
        return
    for path in sorted(Q.glob("*.json")):
        k = path.stem
        if k not in {j['name'] for j in read(PAIR/'矩阵.json')['jobs'][-3:]}:continue
        if (
            not re.fullmatch("[A-Za-z0-9_]+", k)
            or (A / (k + ".ok.json")).exists()
            or (Q / (k + ".skip")).exists()
        ):
            continue
        s = read(path)
        if not all((A / (x + ".ok.json")).is_file() for x in s.get("requires", [])):
            continue
        if not (R / s["script"]).is_file() or not all(
            (R / x).is_file() for x in s.get("files", [])
        ):
            continue
        if B["final"] - time.time() < s.get("reserve", s.get("estimate", 1200)):
            continue
        for i in range(min(3, s.get("tries", 2))):
            name = k if i == 0 else k + "_r" + str(i)
            if not (R / (name + ".log")).exists() and not (R / "runs" / name).exists():
                if (
                    i
                    and time.time()
                    - (R / ((k if i == 1 else k + "_r1") + ".log")).stat().st_mtime
                    < 65
                ):
                    break
                run(k, s, i)
                return


if __name__ == "__main__":
    os.umask(0o077)
    os.chdir(R)
    Q.mkdir(exist_ok=True)
    A.mkdir(exist_ok=True)
    B = read(R / "budget.json")
    with (R / "q72.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        log("就绪")
        while not stop():
            try:
                if (R / "qplanpair.py").is_file():
                    with (R / "planning.log").open("ab") as f:
                        subprocess.run(
                            ["python3", "-B", str(R / "qplanpair.py")],
                            stdin=subprocess.DEVNULL,
                            stdout=f,
                            stderr=subprocess.STDOUT,
                            timeout=65,
                            check=True,
                        )
                dispatch()
                put(
                    R / "scheduler.json",
                    dict(
                        pid=os.getpid(),
                        time=time.time(),
                        status="等待下一项",
                        at=stamp(),
                    ),
                )
            except Exception as ex:
                log("调度异常", kind=type(ex).__name__)
            time.sleep(12)
        log("截止")
