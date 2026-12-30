"""按任务 1 预登记的规则筛选自然停滞切点。"""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
import math


FIRST_OBSERVATION_STEP = 50
LAST_CUT_STEP = 190
CONTROLS_PER_BLOCK = 5
WINDOW_CONTROLS = 20
PROGRESS_METERS = 0.02


@dataclass(frozen=True)
class _Observation:
    placed: bool
    distance: float
    double_contact: bool
    bowl_height: float


def _reached_progress_threshold(change: float) -> bool:
    # 两个米制读数相减时，容许 2 cm 判定边界上的浮点舍入误差。
    return change >= PROGRESS_METERS or math.isclose(
        change, PROGRESS_METERS, rel_tol=0.0, abs_tol=1e-12
    )


def _has_three_consecutive(flags: Iterable[bool]) -> bool:
    consecutive = 0
    for flag in flags:
        consecutive = consecutive + 1 if flag else 0
        if consecutive == 3:
            return True
    return False


class StallGate:
    """逐控制步输入观测，在符合条件的动作块边界返回真。"""

    def __init__(self) -> None:
        # 窗口保留起点读数和其后的 20 个控制步。
        self._window: deque[_Observation] = deque(maxlen=WINDOW_CONTROLS + 1)

    def observe(
        self,
        step: int,
        *,
        closed: bool,
        placed: bool,
        distance: float,
        double_contact: bool,
        bowl_height: float,
    ) -> bool:
        if not FIRST_OBSERVATION_STEP <= step <= LAST_CUT_STEP:
            return False
        if not closed:
            self._window.clear()
            return False

        self._window.append(_Observation(placed, distance, double_contact, bowl_height))
        if step % CONTROLS_PER_BLOCK or len(self._window) <= WINDOW_CONTROLS:
            return False

        start = self._window[0]
        best_distance = min(sample.distance for sample in self._window)
        return not (
            any(sample.placed for sample in self._window)
            or _reached_progress_threshold(start.distance - best_distance)
            or _has_three_consecutive(sample.double_contact for sample in self._window)
            or _has_three_consecutive(
                _reached_progress_threshold(sample.bowl_height - start.bowl_height)
                for sample in self._window
            )
        )
