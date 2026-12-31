"""固定池 FORCE 技术验收及训练（只在授权 GPU 队列内由原生任务启动）。"""

import json
import os
import re
import sys
import time
from pathlib import Path

import fcandidate
import floss
from floss import OLD, ROOT, check

GROUP = os.environ["RSI_BC_GROUP"]
ARM = os.environ["ARM"]
SEED = int(os.environ["TRAIN_KEY"])
STOP = int(os.environ["END_STEP"])
TEC = ARM == "CHECK"
PROOF = (
    GROUP if TEC else os.environ.get("QFORCE_CHECK", os.environ.get("FORCE_CHECK", ""))
)
CHECKS = [STOP] if TEC else [n for n in (64, 130, 260, 520) if n <= STOP]
RUNS = ROOT / "runs"
SOURCE = ROOT.parent / "rsi-next-task5-prep-1210"
CODE = SOURCE / "baseline-code"
LOCK = re.compile(r"[A-Za-z0-9_-]+")
check(LOCK.fullmatch(GROUP) and LOCK.fullmatch(PROOF), "组名或技术验收组名无效")
check(ARM in floss.ARMS and SEED in floss.SEEDS, "未知分组")
check(
    (SEED == 742 and STOP in (8, 16))
    if TEC
    else (SEED == 742 and STOP == 130 and ARM != "E10")
    or (SEED in (842, 942) and STOP in (260, 520)),
    "训练预算或种子不符",
)
check(RUNS.resolve() == RUNS and not (RUNS / GROUP).exists(), "目录越界或重用")
for flag, expected in (("--output_dir", RUNS), ("--run_name", GROUP)):
    check(
        [x for x in sys.argv[1:] if x.split("=", 1)[0] == flag]
        == [f"{flag}={expected}"],
        "输出路径不唯一",
    )
check(
    not any(
        x.split("=")[0] in ("--overwrite", "--resume", "--libero_eval_only")
        for x in sys.argv[1:]
    ),
    "禁止覆盖、重载或独立评估",
)
os.umask(0o077)
sys.dont_write_bytecode = True
os.chdir(CODE)
sys.path[:0] = [str(CODE), str(OLD)]
import jax
import numpy as np
import train_pi_robo as main
from expo_ft import libero_driver
from expo_ft.subtasks._storage import write_json
from flax import nnx
from qmask import PLAN_SHA, fixed_draws, sha, supervision_map

import feval
from feval import fingerprint, read

# 仅复用数据转换、诊断与校验，禁止原入口执行。
run = main.app.run
try:
    main.app.run = lambda *args, **kwargs: None
    import qtrain as base

    check(Path(base.__file__).resolve() == OLD / "qtrain.py", "旧训练模块来源错误")
finally:
    main.app.run = run


def invariants(agent):
    frozen = agent.actor_train_state.params.filter(
        nnx.Not(agent.actor.train_config.trainable_filter)
    )
    check(jax.tree.leaves(frozen), "模型不存在冻结子树")
    return {
        "冻结基座": fingerprint(frozen),
        "其他网络": fingerprint(
            [
                s.params
                for s in (
                    agent.critic,
                    agent.filter_critic,
                    agent.edit_actor,
                    agent.temp,
                )
            ]
        ),
    }


def check_pixels(bank, replay, agent):
    """比较增强前的同起点原图。浮点 SHA 只在完全相同的 Q 预处理路径间比较。"""
    import hashlib

    from expo_ft.agents.alg.batch_utils import extract_critic_fields
    from expo_ft.data.replay_buffer import _critic_key_to_storage

    ref = fcandidate.old_module()
    ds = replay.dataset_dict
    check(
        tuple(agent.critic_camera_keys) == ("base_0_rgb", "left_wrist_0_rgb"),
        "Q 输入相机或顺序变化",
    )
    h = hashlib.sha256()
    for row, c in sorted(bank.items()):
        obs, a, _, _ = ref.read_step(ref.RUN, row - floss.DEMO + 1)
        np.testing.assert_array_equal(a, c["recorded_raw"][0])
        original = agent.actor.process_raw_inputs(dict(obs), 7, 224)
        critic = extract_critic_fields(original, 32, 32, agent.critic_camera_keys)
        images = np.asarray(critic["critic_obs"])
        state = np.asarray(critic["critic_states"])
        check(
            images.shape == (1, 224, 224, 6)
            and floss.digest(images) == c["obs_sha"]
            and floss.digest(state) == c["state_sha"],
            f"候选与评分视图不一致，起点 {row}",
        )
        pixels = []
        for key in agent.critic_camera_keys:
            name = _critic_key_to_storage(key)
            pixels.append(
                replay._gather(name, ds[name], np.asarray([row], np.int32))[0]
            )
            check(bool(ds[name + "_mask"][row]), f"相机无效 {name} 行 {row}")
        raw = np.concatenate(pixels, axis=-1)
        check(raw.dtype == np.uint8, "原回放图像量化方式变更")
        np.testing.assert_array_equal(np.rint((images[0] + 1) * 127.5), raw)
        np.testing.assert_allclose(
            images[0], raw.astype(np.float32) / 255 * 2 - 1, rtol=0, atol=2e-6
        )
        for name in ("tokenized_prompt", "tokenized_prompt_mask"):
            np.testing.assert_array_equal(np.asarray(original[name])[0], ds[name][row])
        h.update(str(row).encode())
        h.update(raw.tobytes())
    return h.hexdigest()


def sample(agent, replay, starts, u):
    batch = base.fixed_batch(replay, starts, agent)
    key, aug = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(SEED), u))
    batch["image"] = agent.data_augmentation_fn(aug, batch["image"])
    return agent.replace(
        rng=jax.device_put(key, agent.actor.replicated_sharding)
    ), batch


def delta(a, b):
    n = changed = 0
    norm = diff = peak = 0.0
    for x, y in zip(a, b, strict=True):
        check(x.shape == y.shape and x.dtype == y.dtype, "逐叶形状或精度不一致")
        x = x.astype(np.float64, copy=False)
        err = x - y.astype(np.float64, copy=False)
        n += x.size
        changed += int(np.count_nonzero(err))
        norm += float(np.sum(x * x))
        diff += float(np.sum(err * err))
        peak = max(peak, float(np.max(np.abs(err), initial=0)))
    check(n and np.isfinite([norm, diff, peak]).all(), "等价检查非有限值")
    return {
        "元素": n,
        "差异": changed,
        "相对L2": (diff / max(norm, 1e-30)) ** 0.5,
        "最大绝对差": peak,
    }


def equivalence(agent, replay, draws, plans, folder):
    # 同一增强结果、时间与噪声。整个验收不捐赠或覆盖训练状态。
    j = max(range(len(draws)), key=lambda i: int(plans[i][3].sum()))
    model, batch = sample(agent, replay, draws[j], j + 1)
    w, slots, _, keep, meta = plans[j]
    original = np.asarray(batch["full_actions"]).reshape(65, 10, 7)
    check(
        keep.sum() > 0 and meta["候选行数"] == int(keep.sum()), "恒等测试没有真实命中行"
    )
    labels = original[slots]
    vanilla = (np.ones_like(w), slots, labels, np.zeros_like(keep))
    identity = (w, slots, labels, keep)

    def one(mode, policy):
        updated, info = floss.apply(model, batch, policy, mode)
        check(int(updated.actor_train_state.step) == 1, "一步技术验收异常")
        result = {
            k: [np.asarray(jax.device_get(x)) for x in jax.tree.leaves(info[k])]
            for k in ("items", "gradients", "params", "updates", "actor_loss")
        }
        result["params"] = [
            np.asarray(jax.device_get(x))
            for x in jax.tree.leaves(
                updated.actor_train_state.params.filter(
                    model.actor.train_config.trainable_filter
                )
            )
        ]
        check(result["items"][0].shape == (65, 10), "损失维度不符")
        return result

    # 不按成绩放宽阈值。分别检查全损失、直接改动行、参数及更新量，防止冻结参数掩盖误差。
    limits = {
        "items": 0.002,
        "gradients": 0.01,
        "params": 0.0001,
        "updates": 0.05,
        "actor_loss": 0.0001,
    }
    report = {
        "组": GROUP,
        "更新前验收批序号": j + 1,
        "有效行": slots[keep > 0].tolist(),
        "相对L2阈值": limits,
        "逐项绝对阈值": 0.005,
        "passed": False,
    }
    baseline = one("native", vanilla)
    for name, policy in (("无重标", vanilla), ("恒等重标", identity)):
        actual = one("trace", policy)
        stats = {k: delta(baseline[k], actual[k]) for k in limits}
        for label, mask in [("原专家", draws[j] < 5399), ("命中行", w[:, 0] == 0)]:
            stats[label] = delta(
                [baseline["items"][0][mask]], [actual["items"][0][mask]]
            )
        stats["passed"] = (
            all(stats[k]["相对L2"] <= v for k, v in limits.items())
            and stats["items"]["最大绝对差"] <= 0.005
            and max(stats[k]["相对L2"] for k in ("原专家", "命中行")) <= 0.002
        )
        report[name] = stats
        del actual
    check(int(agent.actor_train_state.step) == 0, "技术验收污染训练参数")
    report["passed"] = bool(report["无重标"]["passed"] and report["恒等重标"]["passed"])
    write_json(folder / "一步等价.json", report)
    print("一步验收", report, flush=True)
    check(report["passed"], "等价未通过，禁止进入正式训练")
    floss.compile_step.cache_clear()
    jax.clear_caches()
    return report


def run_training(
    flags, tasks, agent, processor, manager, save_checkpoint, log_dir, start_step
):
    start = time.monotonic()
    folder = Path(log_dir)
    check(
        folder.resolve() == RUNS / GROUP and not (folder / "更新.jsonl").exists(),
        "目录错误",
    )
    check(
        len(tasks) == 1
        and tasks[0].id == "libero90_task_5"
        and (
            start_step,
            flags.seed,
            flags.batch_size,
            agent.action_horizon,
            agent.replan_steps,
        )
        == (0, 42, 65, 10, 5)
        and not (
            flags.decision_enabled
            or flags.hindsight_enabled
            or flags.resume
            or flags.overwrite
        ),
        "与固定池配置不一致",
    )
    check(
        agent.actor.data_sharding.is_fully_replicated,
        "FSDP 模式要求批次轴不分片，静态候选小批不满足",
    )
    check(
        len(jax.devices()) == 3 and all("A100" in d.device_kind for d in jax.devices()),
        "仅许原授权三卡",
    )
    check(
        sha(OLD / "plan.json") == fcandidate.PLAN == PLAN_SHA == os.environ["PLAN_SHA"],
        "计划版本不符",
    )
    manifest = read(ROOT / "manifest.json")
    data = read(OLD / "plan.json")
    all_draws = fixed_draws(data, SEED, max(130, STOP))
    positions = supervision_map(all_draws, data["split"])
    probe = data["probe"]
    for k in ("val_demo", "val_online", "val_seen_online"):
        check(set(probe[k]).isdisjoint(all_draws.ravel()), "验证泄漏")
    bank = fcandidate.load_candidates()
    floss.verify_bank(bank, manifest, all_draws, data["split"])
    plans, report = floss.schedule(all_draws, positions, bank, SEED, ARM)
    draws = all_draws[:STOP]
    plans = plans[:STOP]
    replay = processor.replay_buffer
    check(len(replay) == 5399, "示范长度异常")
    processor.restore(
        SOURCE / "baseline-180/runs/baseline/checkpoints", up_to_step=12353
    )
    check(
        len(replay) == 5399 + 12353
        and replay.dataset_dict["is_success"][all_draws].all(),
        "固定回放或成功标记异常",
    )
    valid_sha = base.verify_replay(replay, data["split"])
    floss.verify_replay(bank, replay)
    pixels_sha = check_pixels(bank, replay, agent)
    base.check_batch_path(replay, agent)
    cfg = flags.config
    norm = sha(Path(cfg.pi05_assets_dir) / cfg.pi05_asset_id / "norm_stats.json")
    check(norm == fcandidate.NORM, "动作归一化变更")
    from openpi.models import pi0

    code = [
        ROOT / n
        for n in ("ftrain.py", "floss.py", "feval.py", "fcandidate.py", "fbranch.py")
    ]
    code += [
        OLD / n
        for n in ("qmask.py", "qtrain.py", "qcheck_eval.py", "qstress.py", "metrics.py")
    ]
    code += [
        CODE / n
        for n in (
            "train_pi_robo.py",
            "expo_ft/libero_driver.py",
            "expo_ft/data/replay_buffer.py",
            "expo_ft/agents/alg/expo_ft.py",
        )
    ]
    code += [
        Path(pi0.__file__),
        Path(sys.modules[type(agent.actor).__module__].__file__),
    ]
    sources = {
        "代码散列": {p.name: sha(p) for p in code},
        "候选散列": {
            n: sha(ROOT / n)
            for n in ("manifest.json", "candidates.json", "candidates.npz")
        },
        "训练在线动作散列": valid_sha,
        "边界双相机散列": pixels_sha,
        "归一化散列": norm,
        "初始演员散列": base.actor_sha(agent, full=True),
        "初始LoRA散列": base.actor_sha(agent),
        "初始优化器": fingerprint(agent.actor_train_state.opt_state),
        "清单散列": PLAN_SHA,
        "基座": str(cfg.pi05_weight_loader_path),
        "JAX": jax.__version__,
        "NumPy": np.__version__,
    }
    if not TEC:
        proof = RUNS / PROOF
        done = read(proof / "完成.json")
        check(
            done["passed"]
            and done["组"] == PROOF
            and done["臂"] == "CHECK"
            and done["训练种子"] == 742
            and done["更新"] in (8, 16)
            and read(proof / "技术验收.json")["passed"]
            and read(proof / "一步等价.json")["passed"]
            and read(proof / f"复测-{done['更新']:03d}.json")["稳定"],
            "技术验收未通过",
        )
        pre = read(proof / "预检.json")
        check(
            all(pre[k] == v for k, v in sources.items()),
            "技术验收版本和本次训练来源有变化",
        )
    common = {"组": GROUP, "臂": ARM, "训练种子": SEED, "技术验收编号": PROOF}
    write_json(
        folder / "预检.json",
        dict(
            **common,
            **sources,
            门控=report,
            回放行数=len(replay),
            训练批量=65,
            更新点=CHECKS,
            评估种子=42,
            评估初态=list(range(20, 30 if TEC else 50)),
            行号摘要=floss.digest(draws),
            设备=[str(d) for d in jax.devices()],
        ),
    )

    def counters(policy):
        return [
            int(sub.step)
            for sub in (
                policy.critic,
                policy.filter_critic,
                policy.edit_actor,
                policy.temp,
            )
        ]

    check(
        int(agent.actor_train_state.step) == 0 and counters(agent) == [0] * 4,
        "初始计数不符",
    )
    if TEC:
        frozen = invariants(agent)
        equivalence(agent, replay, draws, plans, folder)
        check(
            base.actor_sha(agent) == sources["初始LoRA散列"]
            and fingerprint(agent.actor_train_state.opt_state) == sources["初始优化器"],
            "一步测试改动了训练状态",
        )
    times = {
        "预检": time.monotonic() - start,
        "训练": 0.0,
        "诊断": 0.0,
        "评估": 0.0,
        "保存": 0.0,
    }
    checkpoints = {}
    stable = stress_ok = None
    n_effective = 0
    with (folder / "更新.jsonl").open("x") as log:
        for u, (starts, policy) in enumerate(zip(draws, plans, strict=True), 1):
            t = time.monotonic()
            agent, batch = sample(agent, replay, starts, u)
            agent, info = floss.apply(agent, batch, policy)
            loss, lr, grad = map(
                float,
                jax.device_get(
                    (info["actor_loss"], info["actor_lr"], info["actor_grad_norm"])
                ),
            )
            check(
                np.isfinite([loss, grad]).all() and np.isclose(lr, 5e-5, rtol=1e-4),
                "损失、梯度或学习率异常",
            )
            check(
                int(agent.actor_train_state.step) == u and counters(agent) == [0] * 4,
                "固定池更新非预期网络",
            )
            elapsed = time.monotonic() - t
            times["训练"] += elapsed
            meta = policy[-1]
            n_effective += meta["候选损失权重和"]
            record = dict(
                **meta,
                更新=u,
                起点=floss.digest(starts),
                损失=loss,
                学习率=lr,
                梯度范数=grad,
                训练秒=elapsed,
            )
            log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            log.flush()
            if u == 1 or u % 8 == 0:
                print(GROUP, u, loss, lr, grad, elapsed, flush=True)
            if u not in CHECKS:
                continue
            if u in (130, 260, 520):
                t = time.monotonic()
                save_checkpoint(manager, agent, u)
                manager.wait_until_finished()
                times["保存"] += time.monotonic() - t
            t = time.monotonic()
            model_sha = base.actor_sha(agent)
            checkpoints[str(u)] = model_sha
            diag = (
                {}
                if TEC
                else base.measure(
                    agent, replay, base.fixed_batch, probe, gradients=u in (130, 520)
                )
            )
            check(
                all(np.isfinite(v) for v in diag.get("loss", {}).values()),
                "探针非有限值",
            )
            diag.update(
                LoRA散列=model_sha,
                优化器=fingerprint(agent.actor_train_state.opt_state),
                训练随机键=fingerprint(agent.rng),
            )
            write_json(folder / f"诊断-{u:03d}.json", diag)
            times["诊断"] += time.monotonic() - t
            t = time.monotonic()
            repeat, paired = feval.stage(
                agent, tasks[0], u, folder, SEED, ARM, model_sha, norm
            )
            if repeat is not None:
                stable = repeat
            if paired is not None:
                stress_ok = paired
            check(
                base.actor_sha(agent) == model_sha
                and fingerprint(agent.actor_train_state.opt_state) == diag["优化器"],
                "评估改变模型或优化器",
            )
            times["评估"] += time.monotonic() - t
    check(valid_sha == base.verify_replay(replay, data["split"]), "回放被改写")
    peak = {
        str(d): int((d.memory_stats() or {}).get("peak_bytes_in_use", -1))
        for d in jax.devices()
    }
    if TEC:
        final = invariants(agent)
        ok = (
            frozen == final
            and n_effective > 0
            and bool(stable)
            and model_sha != sources["初始LoRA散列"]
        )
        write_json(
            folder / "技术验收.json",
            dict(
                **common,
                passed=ok,
                更新=STOP,
                前=frozen,
                后=final,
                进程内稳定=stable,
                改动位置=n_effective,
                显存峰值=peak,
                耗时秒=times,
            ),
        )
        check(ok, "技术验收失败，禁止晋级")
    write_json(
        folder / "完成.json",
        dict(
            **common,
            passed=True,
            进程内稳定=stable,
            受扰验收=stress_ok,
            更新=len(draws),
            门控=report,
            实际候选位置=n_effective,
            全部位置=650 * len(draws),
            Q与编辑器及温度更新=counters(agent),
            耗时秒=times,
            总秒=time.monotonic() - start,
            LoRA散列=checkpoints,
            显存峰值=peak,
        ),
    )


if __name__ == "__main__":
    libero_driver.run_training = run_training
    main.app.run(main.main)
