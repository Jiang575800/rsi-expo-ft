"""只有指定的 JAX 双卡探针成功才替换尚在排队的三卡作业。"""

import hashlib, json, os, sys, time, subprocess as sp, fcntl, uuid
from pathlib import Path

os.umask(0o077)
HERE = Path(__file__).resolve().parent
DEST = HERE.parent / "任务1两卡在线RL-20261229"
TEAM = "__RSI_TEAM_TEACHER__"
CHECK = "__RSI_JOB_RETRY__"
OLD = "__RSI_JOB_TRIAL__"
NAME = "rsi-task1-expo-two-1229"
IMAGE = "registry.dp.tech/deepmodeling/python:3.12-slim-bullseye"
DIGEST = "6028f9bcb087136b5abb4442c154d3181ea25d697fcc6fc29aa02607440afbbd"
TEMP = Path(__file__).resolve().parents[2]
FILES = "link.py lease.py run1.py cycle.py optimize.py prepare.py stage.py transfer.py pipeline.py collect.py serve.py verify_rl.py rules.py test_rules.py replay_rl.py check_replay.js playback.html".split()
changes = {
    "run1.py": [
        ("= 3, 2, 0", "= 2, 1, 0"),
        ('("0,1,2", "2", "3")', '("0,1", "1", "2")'),
        ("fsdp_devices=3", "fsdp_devices=2"),
        ("len(jax.devices()) == 3", "len(jax.devices()) == 2"),
        ("len(x.sharding.device_set) == 3", "len(x.sharding.device_set) == 2"),
    ],
    "lease.py": [
        ("len(uid) == 3", "len(uid) == 2"),
        ('CUDA_VISIBLE_DEVICES="0,1,2"', 'CUDA_VISIBLE_DEVICES="0,1"'),
        ('MUJOCO_EGL_DEVICE_ID="2"', 'MUJOCO_EGL_DEVICE_ID="1"'),
        ('EXPO_FSDP_DEVICES="3"', 'EXPO_FSDP_DEVICES="2"'),
    ],
    "prepare.py": [
        ("len(jax.devices())==3", "len(jax.devices())==2"),
        ("len(ver) == 3", "len(ver) == 2"),
    ],
    "verify_rl.py": [
        ("fsdp_devices=3", "fsdp_devices=2"),
        ('["jax_devices"]) == 3', '["jax_devices"]) == 2'),
    ],
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build(job):
    assert job.isdigit() and job not in (CHECK, OLD)
    cfg = {}
    for name in FILES:
        body = (HERE / name).read_text()
        for a, b in changes.get(name, []):
            assert body.count(a) == 1, (name, a)
            body = body.replace(a, b)
        body = (
            body.replace("rl1229three", "rl1229two")
            .replace("三卡", "两卡")
            .replace(OLD, job)
        )
        if name in ("pipeline.py", "transfer.py"):
            body = body.replace('.ok"', f'.{job}.ok"')
        if name.endswith(".py"):
            compile(body, name, "exec")
        cfg[name] = body.encode()
    assert all(
        job.encode() in cfg[n]
        for n in ("run1.py", "stage.py", "link.py", "pipeline.py")
    )
    source = HERE / "回执"
    planner = sorted((source / "calls/planner").glob("*.json"))
    assert len(planner) == 4
    ledger = (source / "codex_requests.jsonl").read_text().splitlines()
    assert len(ledger) == 4 and all(json.loads(l)["stage"] == "planner" for l in ledger)
    for f in [*planner, source / "plan.json", source / "codex_requests.jsonl"]:
        cfg[str(f.relative_to(HERE))] = f.read_bytes()
    return cfg


def preflight():
    build("0")
    h = hashlib.sha256()
    for i in range(48):
        h.update((TEMP / f"lora-{i:03d}").read_bytes())
    assert (
        h.hexdigest()
        == "b18fbcc9f333fe12750849d5fa80342278079b2b56f0de1400c9d5ddc58dea4c"
    )
    assert (
        sha((TEMP / "config.zip").read_bytes())
        == "8d60d793cd96def0e21c50524ac4f0a919ef9c5fd16d5f41d569064853761278"
    )
    print("两卡入口、命令、模型包和代码清单检查通过", flush=True)


def cli(*args, timeout=70):
    p = sp.run(
        ["bohr", "trisol", "train", *args, "--team", TEAM, "--no-input"],
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if p.returncode:
        raise RuntimeError(p.stderr.split("?")[0][-350:])
    return p.stdout


def read(job):
    return json.loads(cli("get", job, "-o", "json"))


def eligible(d):
    return (
        str(d["id"]) == CHECK
        and d["status"] == "succeeded"
        and d["cluster_name"] == "bsa"
        and d["resources"]["gpu_count"] == 2
        and d["custom_config"]["image_ref"] == IMAGE
        and sha(json.dumps(d["custom_config"]["command"], sort_keys=True).encode())
        == DIGEST
    )


def watch():
    prev = None
    while True:
        try:
            d = read(CHECK)
        except (RuntimeError, sp.TimeoutExpired, json.JSONDecodeError):
            time.sleep(30)
            continue
        now = (d["status"], d.get("reason"))
        if now != prev:
            print(time.strftime("%H:%M:%S"), now, flush=True)
            prev = now
        if d["status"] == "succeeded":
            if not eligible(d):
                raise RuntimeError("探针身份或启动配置不一致，保留三卡")
            return d
        if d["status"] in ("failed", "canceled", "cancelled", "stopped", "terminating"):
            raise RuntimeError("探针未通过，保留三卡")
        time.sleep(20 if d["status"] == "running" else 35)


def pending(d):
    return (
        str(d["id"]) == OLD
        and d["name"] == "rsi-task1-expo-cli37-1229"
        and d["status"] in ("queued", "preparing")
        and d["resources"]["gpu_count"] == 3
    )


def save(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        assert p.read_bytes() == data, p
    else:
        with p.open("xb") as f:
            f.write(data)


def switch():
    checked = watch()
    assert eligible(checked)
    preflight()
    old = read(OLD)
    assert old["created_by"] == checked["created_by"] and pending(old), (
        "三卡已不在队列，避免重复训练"
    )
    assert not DEST.exists()
    command = "umask 077; cd /trisol/output || exit 1; echo RSI_BOOT; python3 -V; nvidia-smi -L; for i in $(seq 1 5400); do if test -f rsi-guide-single-1221/rl1229two/RETRIEVED; then exit 0; fi; sleep 2; done; exit 1"
    spec = cli(
        "submit",
        NAME,
        "--framework",
        "custom",
        "--mode",
        "lora",
        "--gpu-count",
        "2",
        "--cluster",
        "bsa",
        "--image-ref",
        IMAGE,
        "--dataset",
        "__RSI_DATASET_REF__",
        "--base-model",
        "rlinf-pi05-libero-130-fullshot-sft:1",
        "--no-output-model",
        "--checkpoint-disable",
        "--backoff-limit",
        "0",
        "--command",
        "/bin/bash",
        "--command=-lc",
        "--command=" + command,
        "--idempotency-key",
        str(uuid.uuid5(uuid.NAMESPACE_URL, TEAM + "/" + CHECK + "/" + NAME)),
    )
    print(spec[:220], flush=True)
    new = read(NAME)
    job = str(new["id"])
    assert (
        new["name"] == NAME
        and new["created_by"] == old["created_by"]
        and new["status"] in ("preparing", "queued", "running")
        and new["resources"]["gpu_count"] == 2
    )
    for k, b in build(job).items():
        save(DEST / k, b)
    proof = dict(
        probe=CHECK,
        probe_status=checked["status"],
        probe_command_sha256=DIGEST,
        old=OLD,
        job=job,
        team=TEAM,
        fsdp_devices=2,
    )
    save(DEST / "回执/双卡切换.json", json.dumps(proof, indent=2).encode())

    def local(*args):
        sp.run([sys.executable, "-B", "-u", *args], cwd=DEST, check=True)

    local("-m", "unittest", "-q", "test_rules.py")
    local("verify_rl.py", "calls")
    if not pending(read(OLD)):
        if read(job)["status"] in ("preparing", "queued", "running"):
            cli("stop", job)
        raise RuntimeError("原作业已不在队列，取消重复申请")
    print(cli("stop", OLD), flush=True)
    print("已切换", job, flush=True)
    local("stage.py", "wait", "setup", "push", "relay")
    local("pipeline.py", "--release")


if __name__ == "__main__":
    preflight()
    if sys.argv[1:] == ["--watch-and-switch"]:
        with (HERE / "回执/switch-two.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            switch()
