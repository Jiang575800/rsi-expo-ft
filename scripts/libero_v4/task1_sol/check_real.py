"""用已核验的历史同局画面检查实际出站内容，并测一次整局的重标注开销。"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from expo_ft.subtasks.teacher import ASTRA_62_MODEL, Teacher
from PIL import Image

from replay_inputs import main, menu, obs, old

root = Path(__file__).resolve().parent
d = root / "real-replay-check"
os.environ.update(
    SOL_SUPPLEMENT=str(root / "additional-15.jsonl"),
    SOL_REVIEW=str(root / "runs/both/menu-review.json"),
    RSI_TEACHER_API_KEY=sys.stdin.readline().strip(),
)
trial = json.loads((old / "guided/trial-00.json").read_text())
assert json.loads((old / "diagnostics/guided/trial-00.json").read_text())["verified"]
t = Teacher(d, v4_menu=True, v3_horizon=10, model=ASTRA_62_MODEL, transport="platform_proxy")
t._proxy.journal = d / "requests"
print("开始前", t.budget.status())
for j in (25, 100):
    result = t.decision(obs(j), main, "CLOSE", menu, episode_id="sol-task1-real-check", step=j)
    print("观测步", j, "抽屉关闭真值", trial["goals"][j][0], "选择", result)
print("决策后", t.budget.status())
frames = []
for i, path in enumerate(sorted((old / "guided/frames/0").glob("*.png"))):
    step = int(path.stem)
    a, b = np.split(np.asarray(Image.open(path)), 2, axis=1)
    frames.append((i, step, dict(image=a, wrist_image=b)))
print("重标注帧数", len(frames))
x = t.annotate(frames, main, menu)
print("重标注", [(e["subtask_id"], e["start_frame"], e["evidence_frame"]) for e in x["events"]])
print("结算后", t.budget.status())
t.close()
