"""只在第三张 A100 空闲时运行，独立目录和进程锁。"""

import fcntl, os, sys, subprocess as sp, time
from pathlib import Path

os.umask(0o077)
D = Path(__file__).resolve().parent
B = Path("/trisol/output/rsi-task2-sol-1209/runtime")
assert D.parent.name == "rsi-guide-single-1221" and D.name == "dyn10task11229"
os.chdir(D)
name = sys.argv[1]
assert name == "run1" and not any(D.glob("run1.*log"))
assert not (D/"STOP").exists()
assert name.isidentifier() and name.startswith("run") and not Path("done.json").exists()
import hashlib, json
# 与前序对照使用同一互斥锁，确认两组已终测归档后再新开进程。
prior = (D.parent / "gpu2-hindsight1229.lock").open("r")
fcntl.flock(prior, fcntl.LOCK_EX | fcntl.LOCK_NB)
for case in ("hr1229on", "hr1229off"):
    prev = D.parent / case
    done = json.loads((prev / "done.json").read_bytes())
    assert done["state"]["updates"] == 64
    assert done["archive"] == hashlib.sha256((prev / "verified.zip").read_bytes()).hexdigest()
for file, h in json.loads((D/"manifest.json").read_bytes()).items():
    assert hashlib.sha256((D/file).read_bytes()).hexdigest()==h
reserved = D.parent / "relabel1226/relabel1227"
proof = json.loads((reserved/"complete.json").read_text())
assert not (reserved.parent/"RELEASE").exists()
assert (reserved/"recovery/attempt-1.exit").read_text().strip() == "0"
assert (reserved/"recovery/run-007.done").exists()
assert all(hashlib.sha256((reserved/k).read_bytes()).hexdigest()==h for k,h in proof["回执摘要"].items())
pid = int((reserved/"recovery/supervisor.pid").read_text())
assert Path(f"/proc/{pid}/cwd").resolve()==reserved
assert Path(f"/proc/{pid}/fd/3").resolve()==D.parent/"gpu2.lock"
assert not Path(f"/proc/{pid}/task/{pid}/children").read_text().strip()
assert not sp.check_output(["nvidia-smi","-i","2","--query-compute-apps=pid","--format=csv,noheader"]).strip()
print("用户保留的任务 1 调度器已完成队列，继续持锁",pid)
lock = (D.parent / "gpu2-task1-continuation.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
uid, mem = (
    sp.check_output(
        [
            "nvidia-smi",
            "-i",
            "2",
            "--query-gpu=uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    .strip()
    .split(", ")
)
assert uid == "__RSI_GPU_2__" and int(mem) < 512
env = dict(
    os.environ,
    CUDA_DEVICE_ORDER="PCI_BUS_ID",
    CUDA_VISIBLE_DEVICES="2",
    MUJOCO_EGL_DEVICE_ID="2",
    EXPO_FSDP_DEVICES="1",
    PATH=str(B / "env/bin") + ":" + os.environ["PATH"],
    LD_LIBRARY_PATH=str(B / "egl/lib") + ":" + os.getenv("LD_LIBRARY_PATH", ""),
    __EGL_VENDOR_LIBRARY_FILENAMES=str(B / "nvidia-user/10_nvidia.json"),
    PYOPENGL_PLATFORM="egl",
    MUJOCO_GL="egl",
    JAX_PLATFORMS="cuda",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    JAX_ENABLE_COMPILATION_CACHE="false",
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
    GUIDE_ROOT=str(D.parent),
    GUIDE_OUTPUT=str(D),
    RSI_RENDER_REPORT=str(D / "egl.json"),
    WANDB_MODE="disabled",
    WANDB_DISABLED="true",
    XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true",
)
with open(name + ".log", "xb") as log:
    p = sp.Popen(
        [str(B / "env/bin/python"), "-B", "-u", name + ".py"],
        stdin=sp.DEVNULL,
        stdout=log,
        stderr=sp.STDOUT,
        cwd=D,
        env=env,
        start_new_session=True,
        pass_fds=(lock.fileno(),prior.fileno()),
    )
    Path(name + ".pid").write_text(str(p.pid))
    print(name, p.pid, uid, time.time())
