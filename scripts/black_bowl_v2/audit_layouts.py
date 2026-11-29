"""用场景中自由物体的初始位置核对示范与留出布局是否重叠。"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from expo_ft.env.libero_pro_adapter import LiberoProEnv

manifest, output = map(Path, sys.argv[1:])
task = json.loads(manifest.read_text())["tasks"][0]
env = LiberoProEnv(SimpleNamespace(**task, control_hz=20, image_size=256), seed=42)
try:
    model = env._sim.env.sim.model
    # MjSimState.flatten() 先存仿真时间，随后为 qpos。
    objects = {model.joint_id2name(i): int(model.jnt_qposadr[i]) + 1 for i in range(model.njnt)
               if model.jnt_type[i] == 0}
    if len(objects) < 2 or not all(any(name in key for key in objects) for name in
                                   ("akita_black_bowl_1", "akita_black_bowl_2")):
        raise ValueError(f"场景中的可动物体与黑碗任务不符 {list(objects)}")
    states = env._states.copy()
finally:
    env.close()
with h5py.File(task["demo_path"]) as f:
    names = sorted(f["data"], key=lambda s: int(s.split("_")[-1]))
    initial = np.stack([f["data"][name].attrs["init_state"] for name in names])
# 比较各自由物体在桌面上的布局。示范已静置，垂直坐标可以与原始初态不同。
coord = [[offset, offset + 1] for offset in objects.values()]
distance = np.linalg.norm(initial[:, None, coord] - states[None, :, coord], axis=-1).max(axis=-1)
rank = np.argsort(distance, axis=1)
records = []
for i, name in enumerate(names):
    first, second = rank[i, :2]
    records.append(dict(demo=int(name.split("_")[-1]), init=int(first), max_xy_error_m=float(distance[i, first]),
                        next_nearest_m=float(distance[i, second])))
report = dict(objects=objects, initial_states=len(states), matches=records)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"objects": list(objects), "unique_nearest": len({r["init"] for r in records}),
                  "worst_match_m": max(r["max_xy_error_m"] for r in records),
                  "min_second_m": min(r["next_nearest_m"] for r in records)}))
