"""只由原调度器以 queue.py 启动，保留 Python 标准库同名模块的导入行为。"""
import os
from pathlib import Path

if __name__ != '__main__':
    _stdlib = Path(os.__file__).with_name('queue.py')
    exec(compile(_stdlib.read_bytes(), str(_stdlib), 'exec'))
else:
    import sys, subprocess, hashlib
    home = Path(__file__).resolve().parent
    supervisor = int((home/'supervisor.pid').read_text())
    if os.getppid() != supervisor or supervisor != 393545 or (home/'RELEASE').exists():
        raise RuntimeError('原调度器状态变化')
    if not any(p.resolve() == home.parent/'gpu2.lock' for p in Path(f'/proc/{supervisor}/fd').iterdir()):
        raise RuntimeError('原调度器未持卡锁')
    gpu = subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid','--format=csv,noheader'],text=True)
    if gpu.strip() != '__RSI_GPU_2__' or any(
            os.getenv(k) != '2' for k in ('CUDA_VISIBLE_DEVICES','MUJOCO_EGL_DEVICE_ID')):
        raise RuntimeError('物理 2 号卡不符')
    folder = home/'relabel1227'
    stage, sha = sys.argv[1:]
    if stage not in ('coverage','scale','finish','repair'):
        raise ValueError(stage)
    os.chdir(folder)
    script = Path(stage+'.py')
    if hashlib.sha256(script.read_bytes()).hexdigest() != sha:
        raise RuntimeError('调度脚本摘要变化')
    os.environ.update(GUIDE_OUTPUT=str(folder),RSI_RENDER_REPORT=str(folder/f'render-{os.getpid()}.json'))
    os.execv(sys.executable,[sys.executable,'-B','-u',str(script)])
