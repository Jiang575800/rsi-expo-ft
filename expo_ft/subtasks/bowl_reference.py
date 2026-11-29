"""把固定目标的初始世界坐标投影到发送给教师的 agentview 图像。"""
import numpy as np

from .left_bowl import TARGET


def _project_body(env, shape, name):
    height, width, channels = shape
    if channels != 3 or width < 1 or height < 1:
        raise ValueError("固定视角须为非空 RGB 图像")
    domain = env._sim.env
    sim = domain.sim
    camera = sim.model.camera_name2id("agentview")
    origin = sim.data.cam_xpos[camera]
    axes = np.asarray(sim.data.cam_xmat[camera]).reshape(3, 3)
    xyz = sim.data.body_xpos[domain.obj_body_id[name]]
    x, y, z = axes.T @ (xyz - origin)
    fovy = float(sim.model.cam_fovy[camera])
    if not np.all(np.isfinite([x, y, z, fovy])) or z >= 0 or not 0 < fovy < 180:
        raise ValueError("固定相机无法投影目标")
    focal = height / (2 * np.tan(np.deg2rad(fovy) / 2))
    # OpenGL 视口的原点在左下；适配器发给 VLA/教师的 RGB 将帧在两轴反转。
    # 像素中心按整数编号，故对称中心在 (size-1)/2。
    u = (width - 1) / 2 - focal * x / (-z)
    v = (height - 1) / 2 - focal * y / (-z)
    col, row = int(np.rint(u)), int(np.rint(v))
    if not (0 <= col < width and 0 <= row < height):
        raise ValueError("目标中心投影超出固定视角图像")
    return [col, row]


def project_target(env, shape):
    """返回固定相机原始输入分辨率下的 [列, 行]，左上角为 [0, 0]。"""
    return _project_body(env, shape, TARGET)
