"""在新团队的三卡作业内运行，独立目录和进程锁。"""

import fcntl, os, sys, subprocess as sp, time
from pathlib import Path

os.umask(0o077)
D = Path(__file__).resolve().parent
B = Path("/trisol/output/rsi-task2-sol-1209/runtime")
assert D.parent.name == "rsi-guide-single-1221" and D.name == "rl1229three"
os.chdir(D)
name = sys.argv[1]
assert name.isidentifier() and name.startswith("run") and not Path("done.json").exists()
lock = (D / "fsdp.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
uid = (
    sp.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    .strip()
    .splitlines()
)
assert len(uid) == 3 and all(int(v.split(",")[1]) < 1000 for v in uid), uid
assert (D / "reconstruction.json").is_file()
env = dict(
    os.environ,
    CUDA_DEVICE_ORDER="PCI_BUS_ID",
    CUDA_VISIBLE_DEVICES="0,1,2",
    MUJOCO_EGL_DEVICE_ID="2",
    EXPO_FSDP_DEVICES="3",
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
        pass_fds=(lock.fileno(),),
    )
    Path(name + ".pid").write_text(str(p.pid))
    print(name, p.pid, uid, time.time())
