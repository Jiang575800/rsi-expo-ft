"""诊断专用。保留 LIBERO 控制器和双相机，将 MjSim 的动力学子步送到 MJX。"""

from contextlib import contextmanager
import time


def _compile_step(sim, gpu_index, stats):
    import jax
    import mujoco
    from mujoco import mjx

    devices = jax.local_devices(backend="gpu")
    if not 0 <= gpu_index < len(devices):
        raise ValueError(f"所选物理 GPU {gpu_index} 不在可见设备 {devices} 内")
    device = devices[gpu_index]
    model, data = sim.model._model, sim.data._data
    device_model = mjx.put_model(model, device=device)
    template = mjx.put_data(model, data, device=device)
    compiled = jax.jit(mjx.step).lower(device_model, template).compile()
    stats.update(device=str(device), jax_version=jax.__version__, mujoco_version=mujoco.__version__)

    def step():
        # 原生控制器在每个子步写入 ctrl，还可能更新施加的力和 mocap 状态。
        start = time.perf_counter()
        current = jax.block_until_ready(mjx.put_data(model, data, device=device))
        uploaded = time.perf_counter()
        advanced = jax.block_until_ready(compiled(device_model, current))
        integrated = time.perf_counter()
        mjx.get_data_into(data, model, advanced)
        stats["upload_s"] += uploaded - start
        stats["integrate_s"] += integrated - uploaded
        stats["download_s"] += time.perf_counter() - integrated
        stats["substeps"] += 1

    return step


@contextmanager
def mjx_physics(env, gpu_index):
    """reset 与静置后进入，再以原 env.step(action) 运行，离开时恢复该实例。"""
    sim = env._sim.sim
    stats = dict(substeps=0, upload_s=0., integrate_s=0., download_s=0.)
    start = time.perf_counter()
    step = _compile_step(sim, gpu_index, stats)
    stats["setup_compile_s"] = time.perf_counter() - start
    previous = vars(sim).get("step")
    sim.step = step
    try:
        yield stats
    finally:
        if previous is None:
            del sim.step
        else:
            sim.step = previous
