"""只读使用已缓存的本机 CPU 依赖。"""
import sys,os
from pathlib import Path
os.environ.update(JAX_PLATFORMS="cpu",CUDA_VISIBLE_DEVICES="")
for wheel in sorted((Path.home()/".cache/uv/wheels-v5/pypi").glob("*/*")):
    if wheel.is_dir() and ("-py3-" in wheel.name or "-cp311" in wheel.name or "abi3" in wheel.name or "py2.py3" in wheel.name):
        sys.path.append(str(wheel))
import jax,flax,optax,numpy as np
if __name__=="__main__":print(jax.__version__,jax.devices(),flax.__version__,optax.__version__)
