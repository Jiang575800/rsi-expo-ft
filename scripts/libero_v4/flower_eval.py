"""在同一份 LIBERO-90 FlowerVLA 权重上做主命令与逐块教师的配对评估。"""

import argparse
import hashlib
import os
import sys
import time
from collections import Counter
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from expo_ft.env.libero_pro_adapter import LiberoProEnv
from expo_ft.libero_driver import collect_episode
from expo_ft.subtasks import Teacher
from expo_ft.subtasks._storage import locked, read_json, write_json
from expo_ft.subtasks.budget import Budget
from expo_ft.subtasks.platform_proxy import BeforeSubmission
from expo_ft.subtasks.teacher import AstraInputCountError, instruction_key
from scripts.libero_v3.run import json_once, sha256
from scripts.libero_v4.paired import _paired_counts

CHECKPOINT = "a610281db97d0612e710d75d39241198e8eaf345324e06ef6aa72023d1da21f5"


def _fingerprint(obs):
    h = hashlib.sha256()
    for key in ("image", "wrist_image", "state"):
        h.update(obs[key].tobytes())
    return h.hexdigest()


def rollout(env, policy, init_id, seed, guide, frame_dir=None, expected_initial=None):
    """两组采用同一重置、随机种子和控制周期。只给学生恢复原始 OpenGL 方向。"""
    prompts, actions, states = [], [], []
    initial = None
    policy.reset(seed + init_id)

    def checked_guide(obs, *args, **kwargs):
        if (
            kwargs["step"] == 0
            and expected_initial
            and _fingerprint(obs) != expected_initial
        ):
            raise ValueError("主命令和教师组初态不同，已在请求教师前停止")
        return guide(obs, *args, **kwargs)

    def sample(obs):
        nonlocal initial
        if not prompts:
            initial = _fingerprint(obs)
        prompts.append(
            {
                "step": len(actions),
                "instruction": obs["prompt"],
                "queried": guide is not None,
            }
        )
        states.append(obs["state"].tolist())
        if frame_dir is not None:
            from PIL import Image

            frame_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(
                np.concatenate((obs["image"], obs["wrist_image"]), axis=1)
            ).save(frame_dir / f"{len(actions):02d}.png")
        front, wrist = (
            np.ascontiguousarray(obs[k][::-1, ::-1]) for k in ("image", "wrist_image")
        )
        return policy.predict(front, wrist, obs["prompt"])

    info = collect_episode(
        env,
        sample,
        5,
        env.max_episode_steps,
        f"flower-task28-{seed}-{init_id}",
        lambda row: actions.append(row["actions"].tolist()),
        reset_id=init_id,
        guide=checked_guide if guide else None,
    )
    if not info["complete"] or (guide and info["block_prompts"] != prompts):
        raise ValueError("回合不完整或实际学生指令与教师记录不符")
    return {
        "init_id": init_id,
        "seed": seed + init_id,
        "initial_hash": initial,
        "command": info["main_command"],
        "steps": info["steps"],
        "success": info["success"],
        "block_prompts": prompts,
        "states": states,
        "actions": actions,
    }


def summarize(main, guided):
    if len(main) != 10 or len(guided) != 10:
        raise ValueError("需要完整的十对初态")
    counts, examples = Counter(), {}
    won, lost = [], []
    for i, (left, right) in enumerate(zip(main, guided, strict=True)):
        if (
            any(
                left[k] != right[k]
                for k in ("initial_hash", "command", "seed", "init_id")
            )
            or left["init_id"] != i
            or left["command"] != main[0]["command"]
        ):
            raise ValueError("两组初态、主命令或种子不匹配")
        for is_guided, trial in ((False, left), (True, right)):
            blocks = trial["block_prompts"]
            if (
                type(trial["success"]) is not bool
                or not 1 <= trial["steps"] <= 60
                or [b["step"] for b in blocks] != list(range(0, trial["steps"], 5))
            ):
                raise ValueError("逐块指令记录缺失或回合无效")
            for block in blocks:
                text = block["instruction"]
                key = instruction_key(text)
                if (
                    block["queried"] is not is_guided
                    or not key
                    or (is_guided and key == ("main",))
                    or (not is_guided and text != trial["command"])
                ):
                    raise ValueError("主命令或教师指令不符")
                if is_guided:
                    counts[key] += 1
                    examples.setdefault(key, text)
        if left["success"] != right["success"]:
            (won if right["success"] else lost).append(i)
    a, b = [[t["success"] for t in data] for data in (main, guided)]
    _, _, p = _paired_counts(a, b)
    result = {
        "main_successes": sum(a),
        "guided_successes": sum(b),
        "episodes": len(a),
        "main_only": lost,
        "guided_only": won,
        "success_rate_delta": (sum(b) - sum(a)) / len(a),
        "mcnemar_exact_two_sided_p": p,
        "teacher_calls": counts.total(),
        "unique": len(counts),
        "repeats": counts.total() - len(counts),
        "commands": [
            {"instruction": examples[k], "count": n} for k, n in counts.most_common()
        ],
    }
    main_blocks = counts[instruction_key(main[0]["command"])]
    if main_blocks:
        result["main_blocks"] = main_blocks
    return result


def menu_candidate(result, main_command):
    main_key = instruction_key(main_command)
    subtasks = (
        r["instruction"]
        for r in result["commands"]
        if instruction_key(r["instruction"]) != main_key
    )
    return {
        "subtasks": [
            {"subtask_id": f"STEP_{i:03}", "instruction": text}
            for i, text in enumerate(subtasks, 1)
        ]
    }


def _guide(teacher):
    def request(*args, **kwargs):
        for attempt in range(4):
            try:
                return teacher.guide(*args, **kwargs)
            except (BeforeSubmission, AstraInputCountError):
                if attempt == 3:
                    raise
                time.sleep(3 * 2**attempt)

    return request


def run(args):
    from expo_ft.subtasks import teacher as teacher_module
    from scripts.libero_v4 import flower_policy

    spec = read_json(args.config)
    task = spec["task"]
    env_spec = spec["environment_provenance"]
    if (
        task["task_id"] != 28
        or task["train_suite"] != "libero_90"
        or task["train_init_ids"][:10] != list(range(10))
        or task["train_max_episode_steps"] != 60
        or spec["online"]["replan_steps"] != 5
    ):
        raise ValueError("本次对照限定任务 28、初态 0–9、60 步和 5 步重规划")
    cfg = SimpleNamespace(
        **task,
        image_size=256,
        control_hz=20,
        fsdp_devices=1,
        render_gpu=0,
        infer_gpu=0,
        render_backend="egl",
        bddl_sha256=env_spec["bddl_sha256"],
        init_sha256=env_spec["init_sha256"],
    )
    out = args.output
    if sha256(args.weights / "model.safetensors") != CHECKPOINT:
        raise ValueError("FlowerVLA 权重摘要不符")
    manifest = {
        "policy": "mbreuss/flower_libero_90",
        "checkpoint_sha256": CHECKPOINT,
        "model_config_sha256": sha256(args.weights / "config.json"),
        "task_config_sha256": sha256(args.config),
        "policy_code_sha256": sha256(Path(flower_policy.__file__)),
        "evaluator_sha256": sha256(Path(__file__)),
        "teacher_prompt_sha256": sha256(
            Path(teacher_module.__file__).with_name("teacher_prompts.toml")
        ),
        "teacher": spec["teacher"]["responses_model"],
        "env": vars(cfg),
        "seed": spec["seed"],
        "replan_steps": 5,
    }
    json_once(out / "manifest.json", manifest)
    policy = flower_policy.FlowerPolicy(args.weights)
    for name in ("main", "guided"):
        if args.arm not in (name, "paired"):
            continue
        guided = name == "guided"
        root = out / name
        root.mkdir(exist_ok=True)
        if guided:
            if not (out / "main/evaluation.json").is_file():
                raise ValueError("请先完成主命令组")
            controls = read_json(out / "main/evaluation.json")["trials"]
            if not os.environ.get("RSI_TEACHER_API_KEY"):
                key = sys.stdin.readline().strip().strip('"')
                if not key.startswith("sk-") or any(c.isspace() for c in key):
                    raise ValueError("需要从启动管道读取教师凭据")
                os.environ["RSI_TEACHER_API_KEY"] = key
            budget = Budget(Path(os.environ["RSI_TEACHER_BUDGET"]))
            print("教师账本", budget.status(), flush=True)
        ctx = (
            closing(
                Teacher(root, model=manifest["teacher"], transport="platform_proxy")
            )
            if guided
            else nullcontext()
        )
        trials = []
        with ctx as teacher:
            for i in range(10):
                path = root / f"trial-{i:02d}.json"
                if not path.is_file():
                    with closing(
                        LiberoProEnv(cfg, split="train", seed=spec["seed"])
                    ) as env:
                        if (
                            env.main_command != task["main_command"]
                            or env._convention != "opengl"
                        ):
                            raise ValueError("主命令或相机方向不符")
                        row = rollout(
                            env,
                            policy,
                            i,
                            spec["seed"],
                            _guide(teacher) if guided else None,
                            root / "frames" / str(i),
                            controls[i]["initial_hash"] if guided else None,
                        )
                    write_json(path, row)
                row = read_json(path)
                if (
                    row["init_id"] != i
                    or row["command"] != task["main_command"]
                    or row["seed"] != spec["seed"] + i
                ):
                    raise ValueError("已有的逐局结果不符合本轮条件")
                trials.append(row)
                print(
                    name,
                    i,
                    row["success"],
                    row["steps"],
                    "累计成功",
                    sum(t["success"] for t in trials),
                    flush=True,
                )
        summary = {
            "policy": manifest["policy"],
            "arm": name,
            "trials": trials,
            "successes": sum(t["success"] for t in trials),
            "teacher_calls": sum(
                b["queried"] for t in trials for b in t["block_prompts"]
            ),
        }
        json_once(root / "evaluation.json", summary)
        if guided:
            result = summarize(controls, trials)
            json_once(out / "guidance-summary.json", result)
            json_once(
                out / "menu-candidate.json",
                menu_candidate(result, task["main_command"]),
            )
            print("配对结果", result, "教师账本", budget.status(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/libero_v4/libero90_task28.json"),
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("main", "guided", "paired"), default="paired")
    args = parser.parse_args()
    os.umask(0o077)
    with locked(args.output / ".run.lock"):
        run(args)
