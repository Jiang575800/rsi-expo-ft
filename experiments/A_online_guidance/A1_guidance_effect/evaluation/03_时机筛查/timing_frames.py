"""主令局旁路留存指定步的双相机 PNG。每个原始局使用独立目录。"""

import sys
from contextlib import suppress
from pathlib import Path

import sparse as s

STEPS = (80, 90, 95, 100, 105, 110, 115, 120, 130)


class _Frames:
    def __init__(self, env, outdir):
        self._wrapped = env
        self._capture_dir = outdir
        self._capture_step = 0

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def reset(self, *args, **kwargs):
        result = self._wrapped.reset(*args, **kwargs)
        self._capture_step = 0
        return result

    def step(self, *args, **kwargs):
        result = self._wrapped.step(*args, **kwargs)
        self._capture_step += 1
        t = self._capture_step
        if t in STEPS:
            try:
                s._atomic(Path(self._capture_dir) / f"{t}.png", s._frame(result[0]))
            except Exception as exc:
                # 截图缺失留给后续验收；不重试环境步，也不覆盖已有的不同画面。
                with suppress(Exception):
                    print(f"未保存第 {t} 步画面 {type(exc).__name__}", file=sys.stderr, flush=True)
        return result


def collect(factory, outdir):
    """把返回值直接作为 sparse.rollout 的 factory 参数，t 为已执行控制步数。"""
    def wrapped(*args, **kwargs):
        return _Frames(factory(*args, **kwargs), outdir)

    return wrapped
