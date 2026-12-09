"""在用户确认菜单和总额后校验三个摘要，绝不复用其他目录的人工回执。"""

import argparse
import json
from pathlib import Path

from expo_ft.subtasks.supplement import Budget
from expo_ft.subtasks.teacher import require_v4_menu_approval
from scripts.libero_v4.run import json_once

root = Path(__file__).resolve().parent
arms = ("both", "decision", "hindsight")
parser = argparse.ArgumentParser(description=__doc__)
for name in arms:
    parser.add_argument(f"--approve-{name}", required=True)
parser.add_argument("--approved-total-usd", choices=(35,), type=int, required=True)
args = parser.parse_args()
plan = json.loads((root / "plan.json").read_text())
task = plan["experiment"]["task"]
if task["task_id"] != 1:
    raise ValueError("此脚本只用于任务 1")
approvals = {}
for name in arms:
    approval = getattr(args, f"approve_{name}")
    menu = require_v4_menu_approval(root / "runs" / name, task["main_command"], approval)
    if list(menu) != ["MAIN", "CLOSE", "PUT"] or not all(menu.guidance["completion_conditions"].values()):
        raise ValueError("菜单顺序或完成判据不符")
    approvals[name] = approval
json_once(
    root / "authorized.json",
    dict(approvals=approvals, aggregate_limit_usd=args.approved_total_usd, additional_usd=15, task_id=1),
)
Budget.initialize_v4(root / "additional-15.jsonl")
