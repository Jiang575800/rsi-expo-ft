"""验证发送给教师图像的坐标系以及不可见坐标的失败处理。"""
from types import SimpleNamespace

import numpy as np
import pytest

from expo_ft.subtasks.bowl_reference import project_target
from expo_ft.subtasks.left_bowl import TARGET


def view(position):
    model = SimpleNamespace(camera_name2id={"agentview": 0}.__getitem__, cam_fovy=np.array([90.0]))
    data = SimpleNamespace(cam_xpos=np.zeros((1, 3)), cam_xmat=np.eye(3).reshape(1, 9),
                           body_xpos=np.array([position]))
    domain = SimpleNamespace(obj_body_id={TARGET: 0}, sim=SimpleNamespace(data=data, model=model))
    return SimpleNamespace(_sim=SimpleNamespace(env=domain))


def test_projection_gives_final_rgb_col_row():
    # 非方形图且横纵坐标不同，可以检测误用宽度求焦距、翻错轴和行列互换。
    assert project_target(view([0.2, -0.4, -1.0]), (100, 200, 3)) == [90, 70]


@pytest.mark.parametrize("position", ([0, 0, 1], [5, 0, -1], [float("nan"), 0, -1]))
def test_invalid_projection_never_draws_a_clamped_marker(position):
    with pytest.raises(ValueError):
        project_target(view(position), (100, 200, 3))
