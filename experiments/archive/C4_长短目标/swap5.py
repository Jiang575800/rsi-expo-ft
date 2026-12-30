"""在已提交的 U260 模型上评估。--goal 指训练目标，--cross-arm E 或 M 评估另一目标的首候选。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

EVAL_SEED = 7042
TASK = "libero90_task_5"
OTHER = {"5S": "5L", "5L": "5S"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def swap_cache(learner, original):
    """只替换推理缓存中有变化的 LoRA 张量。保留最终的编码器、目标 Q 和动作编辑器。"""
    import jax
    import numpy as np
    from flax.traverse_util import flatten_dict, unflatten_dict

    cache = dict(learner._infer_cache)
    actor = cache["actor_train_state"]
    actual = flatten_dict(actor.params.to_pure_dict())
    expected = flatten_dict(original)
    if actual.keys() != expected.keys():
        raise ValueError("共享 SFT 与最终 VLA 的参数结构不同")
    changes = {}
    for key, value in actual.items():
        base = expected[key]
        if value.shape != base.shape:
            raise ValueError(f"张量形状不一致 {key}")
        if not np.array_equal(np.asarray(value), base):
            if "lora" not in "/".join(map(str, key)).lower():
                raise ValueError(f"发现非 LoRA 变化 {key}")
            changes[key] = jax.device_put(base, learner.actor.infer_sharding)
    if not changes:
        raise ValueError("最终 VLA 与共享 SFT 完全相同，请核查 M 组检查点")
    params = jax.tree.map(lambda x: x, actor.params)
    params.replace_by_pure_dict(unflatten_dict({**actual, **changes}))
    swapped = flatten_dict(params.to_pure_dict())
    if expected.keys() != swapped.keys() or any(
            not np.array_equal(np.asarray(swapped[k]), v) for k, v in expected.items()):
        raise RuntimeError("替换后推理参数与共享 SFT 不符")
    cache["actor_train_state"] = actor._replace(params=params)
    return learner.replace(_infer_cache=cache), dict(
        verified_tensors=len(expected), replaced_lora_tensors=len(changes)
    )


def check_result(result, meta, command):
    group = result["tasks"][TASK]
    rows = group["trials"]
    if (any(result.get(k) != v for k, v in meta.items()) or result["split"] != "test"
            or result["teacher_calls"] != 0 or bool(result["sft_only"]) != meta["first_candidate_only"]
            or [r["init_id"] for r in rows] != list(range(20, 50))
            or any(r["command"] != command or set(r["first_stage_steps"]) != {"in", "close"} for r in rows)
            or group["successes"] != sum(bool(r["success"]) for r in rows)):
        raise ValueError("评估身份、初态、指令或阶段结果不匹配")
    if not meta["first_candidate_only"] and result["swap"]["replaced_lora_tensors"] < 1:
        raise ValueError("缺少替换成功回执")


def eval_args(args, manifest):
    # 交叉评估从另一份清单构造推理提示和环境，仍在原训练分支中恢复模型。
    drop = {"--libero_manifest", "--libero_eval_episodes", "--libero_eval_only", "--resume"}
    argv = [a for a in args if a.partition("=")[0] not in drop]
    if any(a.partition("=")[0] in {"--overwrite", "--libero_sft_only", "--libero_freeze_vla",
                                    "--decision_enabled", "--hindsight_enabled"} for a in argv):
        raise ValueError("训练参数与独立评估不兼容")
    return argv + ["--libero_eval_only", "--resume", "--libero_eval_episodes=30",
                   f"--libero_manifest={manifest}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", choices=tuple(OTHER), required=True, help="训练目标")
    parser.add_argument("--cross-arm", choices=("E", "M"), help="在另一任务上仅评估此组的 VLA 首候选")
    args = parser.parse_args()
    goal = args.goal
    arm = args.cross_arm or "M"
    cross = bool(args.cross_arm)
    test = OTHER[goal] if cross else goal
    root = Path(os.environ["R"]).resolve()
    out = root / "run" / goal / arm / "baseline"
    dest = out / ("cross-evaluation.json" if cross else "swap-evaluation.json")
    manifest = root / "data" / f"{test}.json"
    train = root / "data" / f"{goal}.json"
    receipt = read(root / "data/receipt.json")
    for path in (train, manifest):
        if sha(path) != receipt["files"][path.name]:
            raise ValueError("任务清单与准备阶段不一致")
    done = read(out / "u260.complete.json")
    step, identity = done["step"], done["identity"]
    host = out / f"host-{step}.json"
    state = read(host)
    sft = read(root / "sft/complete.json")
    params = Path(sft["params"])
    if (done["updates"] != 260 or state["updates"] != 260 or step != state["step"]
            or identity != read(out / "pilot.json") or identity["goal"] != goal
            or identity["arm"] != arm or identity["freeze_vla"] or state["rsi_arm"] != arm
            or identity["manifest"] != sha(train) or state["settings"]["manifest"] != sha(train)
            or Path(state["settings"]["sft"]) != params or not (params / "_METADATA").is_file()
            or sft["manifest_sha256"] != sha(root / "sft/manifest.json")):
        raise ValueError("未找到与本次目标、分组和 SFT 匹配的 U260 断点")
    meta = dict(arm=arm, train_goal=goal, goal=test, updates=260, checkpoint_step=step,
                eligible_steps=state["eligible_steps"], first_candidate_only=cross,
                seed=EVAL_SEED, train_seed=identity["seed"], sft_sha256=sft["sha256"],
                host_sha256=sha(host), eval_manifest_sha256=sha(manifest),
                mode="cross_vla" if cross else "initial_vla_final_q_editor")
    command = receipt["menu"][test]
    if dest.exists():
        check_result(read(dest), meta, command)
        print("沿用已核对的配对评估", dest, flush=True)
        return
    if Path.cwd().resolve() != root / "code":
        raise RuntimeError("请从本轮独立代码目录运行评估")
    os.environ.update(RSI_ARM=arm, RSI_GOAL=goal, RSI_TARGET_UPDATES="260")
    from queue5 import train_args
    sys.argv = [str(root / "code/train_pi_robo.py"), *eval_args(train_args(goal, arm), manifest)]
    os.environ["RSI_GOAL"] = test
    # 必须先设好 sys.argv，再加载 ml_collections 和 absl 的配置项。
    import train_pi_robo as training
    from expo_ft import libero_driver as driver
    from expo_ft.utils.train_utils import _restore_pi05_params
    from scripts.libero_v3.run import checkpoint_sha256

    def evaluate_restored(flags, tasks, learner, processor, manager, save_checkpoint, log_dir, start_step):
        if (not flags.libero_eval_only or not flags.resume or flags.seed != identity["seed"]
                or flags.replan_steps != 5 or flags.fsdp_devices != 2 or flags.libero_freeze_vla
                or Path(log_dir).resolve() != out or start_step != step
                or Path(flags.config.pi05_weight_loader_path) != params
                or len(tasks) != 1 or tasks[0].id != TASK or tasks[0].main_command != command
                or list(tasks[0].config.test_init_ids) != list(range(20, 50))):
            raise ValueError("恢复出的模型、任务、初态或评估参数不匹配")
        steps = dict(critic=int(learner.critic.step), actor=int(learner.actor_train_state.step),
                     editor=int(learner.edit_actor.step), temperature=int(learner.temp.step))
        if (any(steps[k] != state["optimizer_updates"][k] for k in steps)
                or steps != dict(critic=5200, actor=260, editor=260, temperature=260)):
            raise ValueError(f"恢复出的优化器步数不符 {steps}")
        learner = learner.cache_infer_params()
        swap = None
        if not cross:
            if checkpoint_sha256(params) != sft["sha256"]:
                raise ValueError("共享 SFT 权重摘要不符")
            learner, swap = swap_cache(learner, _restore_pi05_params(str(params)))
            print("已核对换回的 VLA", swap, flush=True)
        result = driver.evaluate(learner, tasks, 30, EVAL_SEED, 5, "test",
                                 sft_only=cross, record_drawer_stages=True)
        result.update(meta, swap=swap, optimizer_updates=steps)
        check_result(result, meta, command)
        driver.write_json(dest, result)
        check_result(read(dest), meta, command)
        print("配对评估完成", dest, result["macro_success_rate"], flush=True)

    # 沿用原 Orbax 恢复和双卡分片。回调不触碰训练循环、断点提交和主结果 evaluation.json。
    driver.run_training = evaluate_restored
    training.app.run(training.main)


if __name__ == "__main__":
    main()
