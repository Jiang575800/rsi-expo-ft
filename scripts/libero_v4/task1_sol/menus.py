import json
import os
import shutil
from pathlib import Path

from expo_ft.subtasks.teacher import v4_menu_review
from scripts.libero_v4 import run

root = Path(__file__).resolve().parent
src = Path(os.environ["RSI_PAIR_DIR"]).resolve() / "visual-menu-v1/task1-v2/decision"
orig = json.loads((src / "menu-review.json").read_text())
for name in ("both", "decision", "hindsight"):
    d = root / "runs" / name
    if not (d / "menus").exists():
        shutil.copytree(src / "menus", d / "menus")
    review = v4_menu_review(d, orig["main_command"])
    assert review["subtasks"] == orig["subtasks"] and review["guidance"] == orig["guidance"]
    run.json_once(d / "menu-review.json", review)
    run.preview_both_menu(
        d, dict(id="libero90_task_1", main_command=orig["main_command"]), {}, fixed_candidate=orig
    )
