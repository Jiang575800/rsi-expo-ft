import json
import os
from pathlib import Path

from scripts.libero_v4 import run

root = Path(__file__).resolve().parent
plan = json.loads((root / "plan.json").read_text())
d = root / "runs/baseline"
d.mkdir(exist_ok=True)
os.environ["RSI_RENDER_REPORT"] = str(d / "renderer.json")
run.configure_stage_gpus(os.environ, plan["experiment"], "baseline")
args = plan["commands"]["baseline"]
os.execv(args[0], args)
