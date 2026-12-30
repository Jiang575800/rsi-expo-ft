"""本轮采用单卡小批量初始化。训练和推理均使用原 EXPOLearner。"""

import os, time, sys, hashlib, json, inspect, textwrap
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent.parent / "v1"))
import rsi_single as u
spec=json.loads((D/"spec.json").read_bytes())
SEED=spec["seed"]
ON=spec["on"]
BUDGET=64
DEADLINE=1798588800
assert spec["job"]=="__RSI_JOB_TEACHER__" and spec["team"]=="__RSI_TEAM_TEACHER__"
assert D==Path('/trisol/output/rsi-guide-single-1221/swap622_1229')/("swap"+str(spec["gpu"])) and SEED==622 and ON and spec["evaluation_only"]
assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['MUJOCO_EGL_DEVICE_ID']==str(spec["gpu"])
assert os.environ["EXPO_FSDP_DEVICES"]=="1"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, obj):
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()
    if p.exists():
        assert p.read_bytes() == raw
    else:
        part = p.with_suffix(".tmp")
        part.write_bytes(raw)
        part.replace(p)


def waitfile(p):
    for _ in range(216000):
        if (D / "STOP").exists() or time.time()>=DEADLINE:
            raise RuntimeError("已暂停")
        if p.exists() and p.stat().st_size:
            return
        time.sleep(0.2)
    raise TimeoutError(p.name)


def main():
    task = u.task_config(u.HOLDOUT / "task1.json")
    for root, files in ((u.CODE, u.SOURCES), (u.ENGINE, u.MODULES)):
        for name, h in files.items():
            u.checked(root / name, h)
    pins = {
        "train_pi_robo.py": "41b8f0399a03609bb3d6781a9c0a5d3a7bd004116c0322bd937e1e87ba757c5b",
        "expo_ft/libero_driver.py": "aaa87a8f3a45a8ce1a8247fc569f47bccbce37426f4397502f4a07a43334a904",
        "expo_ft/data/replay_buffer.py": "90e9c21682e7daea69c737685c55699ffbe285d65c4a4aad94d87a9879bd2a78",
        "expo_ft/data/batch_processor.py": "de37dee8b4c9afb867dc7dad527da621a7c7b9eaf20f03ec47a65e63da933dbd",
    }
    for file, h in pins.items():
        u.checked(u.CODE / file, h)
    u.checked(u.ASSETS / u.ASSET_ID / "norm_stats.json", u.NORM)
    assert sha(Path(task.demo_path)) == task.demo_sha256
    u.configure()
    proof = json.loads((D.parent.parent / "rl1229three/reconstruction.json").read_bytes())
    assert proof["previous"] == u.WEIGHTS and proof["tensors"] == 71
    assert (
        proof["receipt"]
        == sha(u.HOLDOUT / "receipt.json")
        == "7a48496f0702427d834a5be080c6e0a02ea185575cee23ff94df888b4ddc57ed"
    )
    from openpi.models.model import restore_params
    import numpy as np
    from flax.traverse_util import flatten_dict

    orig = json.loads((u.HOLDOUT / "receipt.json").read_bytes())["leaves"]
    leaves = flatten_dict(restore_params(u.PARAMS, restore_type=np.ndarray), sep="/")
    assert set(leaves) == set(orig) and len(orig) == 71
    for k, x in leaves.items():
        assert str(x.dtype) == orig[k]["dtype"] and list(x.shape) == orig[k]["shape"]
        assert hashlib.sha256(np.ascontiguousarray(x)).hexdigest() == orig[k]["sha256"]
    del leaves, x
    print("重读并逐一比对原混合 SFT 71 个参数张量通过", flush=True)

    os.chdir(u.CODE)
    run = Path(__file__).stem
    path = D / (run + "-task.json")
    write(path, dict(tasks=[vars(task)]))
    args = [
        "--config_task=configs/task/libero_pro.py",
        "--config=configs/model/expo_ft_libero_v4_config.py",
        "--libero_experiment_v4",
        f"--seed={SEED}",
        "--fsdp_devices=1",
        "--num_data=30",
        "--libero_manifest=" + str(path),
        "--output_dir=" + str(D / "runs"),
        "--run_name=" + run,
        "--num_updates=0",
        "--libero_update_budget=0",
        "--num_batch=1",
        "--replan_steps=5",
        "--max_steps=10500",
        "--update_type=episode",
        "--step_interval=40",
        "--warmup_complete_episodes=10",
        "--timeout_target=terminal_zero",
        "--batch_size=6",
        "--utd_ratio=20",
        "--sub_batch_size=2",
        f"--lambda_sub={0.25 if ON else 0.0}",
        "--config.td_candidate_mode=filtered_seed",
        "--config.pi05_weight_loader_path=" + str(u.PARAMS),
        "--config.pi05_assets_dir=" + str(u.ASSETS),
        "--config.pi05_asset_id=" + u.ASSET_ID,
        "--config.pi05_actor_warmup_steps=0",
        "--libero_eval_episodes=60",
        "--libero_episode_budget=42",
    ]
    sys.argv = [sys.argv[0]] + args
    import train_pi_robo as train
    from scripts.libero_v4.run import checkpoint_sha256
    from expo_ft import libero_driver as dr
    from expo_ft.data.replay_buffer import PiReplayBuffer
    from expo_ft.agents.alg.expo_ft import EXPOLearner
    import jax

    assert checkpoint_sha256(u.PARAMS) == proof["actual"]
    print("已核验真实模型和任务", task.id, u.WEIGHTS, jax.devices())

    def validate(f, t):
        assert (
            len(t) == 1
            and t[0].id == task.id
            and t[0].main_command == task.main_command
            and len(t[0].config.demo_ids) == 30
        )
        assert f.fsdp_devices == len(jax.devices()) == 1 and (
            f.batch_size,
            f.utd_ratio,
            f.sub_batch_size,
        ) == (6, 20, 2)
        assert (
            f.offline_ratio == 0
            and f.config.pi05_lora
            and f.config.n_edit_samples == 8
            and f.config.N == 8
        )
        assert (
            f.config.actor_success_only
            and f.libero_eval_episodes == 60
            and f.libero_episode_budget == 42
        )
        assert (
            f.config.td_candidate_mode == "filtered_seed"
            and f.lambda_sub == (0.25 if ON else 0.0)
            and f.timeout_target == "terminal_zero"
        )
        assert not f.decision_enabled and not f.hindsight_enabled and not f.resume

    # 复用原初始化和动作选择流程，无训练、无选令、无重标。
    dr.validate_v4_run = validate

    def instrument(cls, fn, old, new):
        method = getattr(cls, fn)
        src = textwrap.dedent(inspect.getsource(method))
        assert src.count(old) == 1, fn
        ns = dict(method.__globals__)
        exec(compile(src.replace(old, new), "<demo-" + fn + ">", "exec"), ns)
        setattr(cls, fn, ns[fn])

    # 只限制主任务模仿的抽样范围，Q 的原回放不动。记录实际抽样与 16 选 1 的动作索引。
    instrument(
        PiReplayBuffer,
        "sample_jax",
        "if len(eligible_indices) == 0:",
        "if success_only: eligible_indices = eligible_indices[eligible_indices < self._v4_demo_count]\n        if len(eligible_indices) == 0:",
    )
    instrument(
        EXPOLearner,
        "sample_actions",
        'sample_info = {"sample_time": sample_time}',
        'sample_info = {"sample_time": sample_time, "selected": int(idx), "scores": np.asarray(qs).reshape(-1).tolist()}',
    )

    def body(f, tasks, a, proc, manager, save, log_dir, start_step):
        assert len(proc.replay_buffer) == 6475
        assert not start_step and a.n_edit_samples == a.N == 8
        buf = proc.replay_buffer
        assert buf._v4_demo_count == len(buf) > 0
        protocol = dict(
            checkpoint=u.WEIGHTS,
            raw_manifest=u.MANIFEST,
            demo=task.demo_sha256,
            expert_end=len(buf),
            args=args,
            plan=sha(D / "plan.json"),
            driver=pins,
            code=u.SOURCES,
            run=run,
            external_agents=False, evaluation_only=True, hindsight=False, update_budget=0, gpu=spec["gpu"], seed=SEED, spec=spec, reconstruction=proof,
        )
        write(D / (run + "-init.json"), protocol)
        print("模型和回放初始化完成", len(buf), time.time(), flush=True)
        waitfile(D / "cycle.py")
        import swap_proof as validation
        return validation.run(a, proc, task, protocol)

    dr.run_training = body
    train.app.run(train.main)


if __name__ == "__main__":
    main()
