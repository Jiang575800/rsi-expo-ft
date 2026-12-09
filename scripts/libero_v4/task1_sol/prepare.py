import json
import os
from pathlib import Path

from scripts.libero_v4 import run

root = Path(__file__).resolve().parent
pair = Path(os.environ["RSI_PAIR_DIR"]).resolve()
mix = pair.parent / "mix8"
sft = json.loads((mix / "complete.json").read_text())
spec = run.load_config(run.ROOT / "configs/experiments/libero_v4/libero90_task28.json")
task = spec["task"]
src = json.loads((pair / "visual-menu-v1/task.json").read_text())["tasks"][0]
for k in ("id", "task_id", "main_command", "bddl_sha256", "init_sha256"):
    task[k] = src[k]
(demo,) = (pair.parents[1] / "expert-hindsight").glob("*_demo.hdf5")
task.pop("demo_url")
task.update(
    demo_path=str(demo),
    demo_sha256="a2c70d561c0a4e88528a97e8fe2d402add7e5d17a225cc7c877f883431c764ce",
    train_max_episode_steps=250,
    eval_max_episode_steps=250,
    fsdp_devices=5,
    **spec["gpu"],
)
spec.pop("environment_provenance")
spec.update(
    experiment_id="libero90-task1-sol-low-v4-1209",
    arms=run.RUN_ARMS,
    sft=dict(
        steps=1000, batch_size=8, num_demos=50, subsegments=99, asset_id=spec["sft"]["asset_id"], receipt=sft
    ),
)
spec.pop("sft_gate")
spec["teacher"].update(decision_model="gpt-6.2-sol", decision_endpoint="/v1/responses", decision_effort="low")
assert (
    run.checkpoint_sha256(Path(sft["params"]))
    == sft["sha256"]
    == "15a5508a867eaae4882ef21db7ac2deffaf127df342a99ae813dbf89cae3d800"
)
assert run.sha256(demo) == task["demo_sha256"]
run.json_once(root / "task.json", {"tasks": [task]})
official = Path(os.environ["RSI_OFFICIAL_DIR"]).resolve()
spec["sft_gate"] = {"episodes": 10}
commands = run.build_commands(spec, root, Path(sft["params"]), official)
spec.pop("sft_gate")
run.json_once(root / "plan.json", dict(experiment=spec, commands={k: commands[k] for k in run.RUN_ARMS}))
print("任务、示范和混合权重已核验", flush=True)
