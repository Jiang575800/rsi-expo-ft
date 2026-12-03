"""为双相机 EGL 渲染配置设备，并在运行目录记录实际上下文与 GPU 映射。"""
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess


SIX_GPU_BOTH = dict(fsdp_devices=6, batch_size=66, sub_batch_size=18, render_gpu=5)


def require_gpus(count):
    import jax

    devices = jax.local_devices()
    if len(devices) != count or any(device.platform != "gpu" for device in devices):
        raise RuntimeError(f"需要 {count} 张可见 GPU，实际设备：{devices}")
    return devices


def configure_egl(env, gpu):
    """render_gpu 按进程可见设备的顺序编号，robosuite 使用宿主 EGL 枚举序号。"""
    logical = gpu["render_gpu"]
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if type(logical) is not int or logical < 0:
        raise ValueError("EGL 渲染卡须为非负整数")
    physical = logical
    if visible is not None:
        devices = [v.strip() for v in visible.split(",")]
        if logical >= len(devices) or not all(v.isdigit() for v in devices):
            raise ValueError("此版 robosuite 的 EGL 设备映射需要数字 CUDA_VISIBLE_DEVICES")
        physical = int(devices[logical])
    env.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID=str(physical))
    return physical


def render_options(task):
    if getattr(task, "render_backend", None) != "egl":
        return {}
    if os.environ.get("MUJOCO_GL") != "egl":
        raise RuntimeError("须在导入 MuJoCo 前配置 EGL")
    return {"render_gpu_device_id": int(os.environ["MUJOCO_EGL_DEVICE_ID"])}


@lru_cache(maxsize=1)
def _gpu_inventory():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name", "--format=csv,noheader"], text=True
    ).splitlines()


def record_renderer(task, wrapper):
    if getattr(task, "render_backend", None) != "egl":
        return
    from OpenGL import GL

    wrapper.sim._render_context_offscreen.gl_ctx.make_current()
    vendor = (GL.glGetString(GL.GL_VENDOR) or b"").decode()
    renderer = (GL.glGetString(GL.GL_RENDERER) or b"").decode()
    if "nvidia" not in vendor.lower() or not renderer:
        raise RuntimeError(f"未检测到计划中的 NVIDIA EGL 渲染器：{vendor} / {renderer}")
    devices = require_gpus(task.fsdp_devices)
    report = Path(os.environ["RSI_RENDER_REPORT"])
    details = dict(backend="egl", physics="native", vendor=vendor, renderer=renderer,
                   egl_device_id=int(os.environ["MUJOCO_EGL_DEVICE_ID"]), render_logical_gpu=task.render_gpu,
                   infer_logical_gpu=task.infer_gpu, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   jax_devices=[str(d) for d in devices], nvidia_smi=_gpu_inventory())
    report.parent.mkdir(parents=True, exist_ok=True)
    if report.exists():
        if json.loads(report.read_text()) != details:
            raise RuntimeError(f"当前 GPU 映射或渲染器与已有记录不符：{report}")
        return
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(report)
