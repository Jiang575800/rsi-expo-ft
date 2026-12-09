"""读取已保存的双视角画面、机器人状态和审核菜单。"""

import json
import os
from pathlib import Path

import numpy as np
from expo_ft.subtasks import relay
from expo_ft.subtasks.teacher import (
    DECISION_MODEL,
    VisualMenu,
)
from PIL import Image

root = Path(__file__).resolve().parent
old = Path(os.environ["RSI_PAIR_DIR"]).resolve() / "results"
r = json.loads((root / "runs/both/menu-review.json").read_text())
main = r["main_command"]
menu = VisualMenu({"MAIN": main, **{x["subtask_id"]: x["instruction"] for x in r["subtasks"]}}, r["guidance"])
states = json.loads((old / "guided/trial-00.json").read_text())["states"]


def obs(step):
    a, b = np.split(np.asarray(Image.open(old / f"guided/frames/0/{step:03d}.png")), 2, axis=1)
    return dict(image=a, wrist_image=b, prompt=main, state=np.array(states[step // 5], np.float32))


assert DECISION_MODEL == "gpt-6.2-sol" and relay.DECISION_BACKEND["api"] == "/v1/responses"
