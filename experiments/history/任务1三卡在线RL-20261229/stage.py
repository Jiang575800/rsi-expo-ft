"""等待本次三卡启动。传送任务所需的执行文件和源权重，不读取旧训练回放。"""

import sys, time, json, subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from link import dp, HERE, OUT, upload
import transfer


def wait():
    job, team = dp.dl.cmd[4], dp.dl.cmd[6]
    assert (job, team) == ("__RSI_JOB_TRIAL__", "__RSI_TEAM_TEACHER__")
    previous = None
    while True:
        p = sp.run(
            ["bohr", "trisol", "train", "get", job, "--team", team, "-o", "json"],
            capture_output=True,
        )
        if not p.returncode:
            d = json.loads(p.stdout)
            if d["status"] == "running":
                try:
                    print(
                        dp.remote("""import subprocess as sp
print(sys.version)
print(sp.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.used','--format=csv'],text=True))
print('可用空间', os.statvfs('/trisol/output').f_bavail*os.statvfs('/trisol/output').f_frsize)
"""),
                        flush=True,
                    )
                    return
                except RuntimeError:
                    pass
            elif d["status"] in (
                "failed",
                "succeeded",
                "canceled",
                "cancelled",
                "stopped",
            ):
                raise RuntimeError(d["status"])
            current = (
                d["status"],
                d.get("reason"),
                (d.get("message") or "")[:120].split("?")[0],
            )
            if previous != current:
                print(time.strftime("%H:%M:%S"), *current, flush=True)
                previous = current
        time.sleep(60)


def push():
    files = [OUT / "plan.json"] + [
        HERE / k for k in ("lease.py", "cycle.py", "run1.py", "rules.py", "optimize.py")
    ]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(upload, files))


def setup():
    transfer.retry(
        lambda: transfer.upload(
            "config.zip", (transfer.WORK / "config.zip").read_bytes()
        )
    )
    print("配置就绪", flush=True)
    upload(HERE / "prepare.py")
    print(
        dp.remote("""import subprocess as sp
os.chdir(w)
with open("setup.log","xb") as f:
 p=sp.Popen(['python3','-B','-u','prepare.py','all'],stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True)
print("准备环境",p.pid)"""),
        flush=True,
    )


if __name__ == "__main__":
    if "wait" in sys.argv:
        wait()
    if "setup" in sys.argv:
        setup()
    if "push" in sys.argv:
        push()
    if "relay" in sys.argv:
        parts = [transfer.WORK / ("lora-%03d" % i) for i in range(48)]
        assert (
            transfer.digest(b"".join(p.read_bytes() for p in parts))
            == "b18fbcc9f333fe12750849d5fa80342278079b2b56f0de1400c9d5ddc58dea4c"
        )
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(transfer.piece, range(48)))
