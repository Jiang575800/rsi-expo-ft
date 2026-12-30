"""E6 至 E10 复用 fixed_bc.py 的训练与验证流程，在训练时屏蔽离线预选的动作位置。"""

import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = Path("/trisol/output/rsi-next-task5-prep-1210")
CODE = SOURCE / "baseline-code"
GROUP = os.environ["RSI_BC_GROUP"]
sys.path.insert(0, str(CODE))
os.chdir(CODE)

import jax
import jax.numpy as jnp
import numpy as np
import train_pi_robo as main
from expo_ft import libero_driver
from expo_ft.agents.alg.batch_utils import prepare_critic_batch
from expo_ft.data.replay_buffer import _critic_key_to_storage
from expo_ft.env.libero_pro_adapter import LiberoProEnv
from expo_ft.subtasks._storage import write_json
from expo_ft.utils import train_utils

BATCH_SIZE,DEMO_ROWS,ORIGINAL_STEPS=65,5399,12353
SEED=int(os.environ['TRAIN_KEY'])
STOP=int(os.environ['END_STEP'])
CHECKS=tuple(n for n in (0,32,64,130,260,520) if n<=STOP)
ARM=os.environ['ARM']
BASE=os.environ.get("MASK_BASE","E2")
from maskloss import masked_update, weights_for_run
from metrics import measure

def fixed_batch(replay, starts, agent):
    storage = replay.dataset_dict
    images, masks = {}, {}
    for camera in replay._gather_camera_keys:
        key = _critic_key_to_storage(camera)
        img = jnp.asarray(replay._gather(key, storage[key], starts))
        images[camera] = img.astype(np.float32) / 255.0 * 2.0 - 1.0 if img.dtype == np.uint8 else img
        masks[camera] = jnp.asarray(storage[key + "_mask"][starts])
    values = {key: jnp.asarray(storage[key][starts]) for key in
              ("state", "tokenized_prompt", "tokenized_prompt_mask", "token_ar_mask", "token_loss_mask") if key in storage}
    actions = jnp.asarray(storage["actions"][starts])
    values.update(image=images, image_mask=masks,
                  full_actions=actions.reshape(len(starts), agent.action_horizon, agent.actor.model_config.action_dim)
                  [..., :agent.action_dim].reshape(len(starts), -1))
    jax.block_until_ready(values)
    return replay.apply_data_sharding(values, agent.data_sharding)

def check_batch_path(replay, agent):
    # 与原采样器在同一批起点上核对送进 VLA 的全部张量。
    replay.rng = jax.random.PRNGKey(42)
    key, _ = jax.random.split(replay.rng)
    candidate = np.flatnonzero(replay.dataset_dict["is_success"][:len(replay) - replay._replan_steps])
    starts = candidate[np.asarray(jax.random.randint(key, (BATCH_SIZE,), 0, len(candidate)))]
    raw = replay.sample_jax(BATCH_SIZE, success_only=True)
    native = replay.apply_data_sharding(replay._convert_to_openpi_format(raw), agent.data_sharding)
    native = prepare_critic_batch(native, agent.actor.model_config.action_dim, agent.action_dim,
                                  agent.state_dim, agent.action_horizon, agent.replan_steps, agent.critic_camera_keys)
    expected = agent.actor.prepare_batch_for_actor(native)
    actual = agent.actor.prepare_batch_for_actor(fixed_batch(replay, starts, agent))
    for left, right in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
    print("固定起点的图像、掩码、指令、本体及动作与原 BC 路径逐张量一致", flush=True)

def evaluate_stage(agent, task, update, folder):
    rows = []

    class StageEnv(LiberoProEnv):
        def reset(self, init_id=None):
            observation = super().reset(init_id)
            goals = self._sim.env.parsed_problem["goal_state"]
            self.trial_goals = {goal[0].lower(): goal for goal in goals}
            if set(self.trial_goals) != {"in", "close"}:
                raise ValueError("任务 5 评估谓词异常")
            self.trial_row = {"初态": int(init_id), "入屉": None, "关屉": None, "步": 0}
            rows.append(self.trial_row)
            self.record_stages()
            return observation

        def record_stages(self):
            for key, name in (("in", "入屉"), ("close", "关屉")):
                if self.trial_row[name] is None and self._sim.env._eval_predicate(self.trial_goals[key]):
                    self.trial_row[name] = self.trial_row["步"]

        def step(self, action):
            result = super().step(action)
            self.trial_row["步"] += 1
            self.record_stages()
            return result

    metric = libero_driver.evaluate(
        agent.cache_infer_params(), [task], 30, 42, 5, "test", sft_only=True, env_factory=StageEnv
    )
    trials = metric["tasks"][task.id]["trials"]
    if [r["init_id"] for r in trials] != list(range(20,50)) or metric["teacher_calls"] != 0:
        raise ValueError("评估初态或教师调用异常")
    if [(r["init_id"],r["steps"]) for r in trials] != [(r["初态"],r["步"]) for r in rows]:
        raise ValueError("评估阶段与整局记录不一致")
    for row, completed in zip(rows, trials, strict=True):
        row["整任务成功"] = completed["success"]
    result = {"组": GROUP, "更新": update, "局数":len(rows), "曾入屉":sum(r["入屉"] is not None for r in rows),
              "曾关屉":sum(r["关屉"] is not None for r in rows), "整任务成功":sum(r["整任务成功"] for r in rows),
              "逐局":rows, "评估":metric}
    write_json(folder / f"评估-{update:03d}.json", result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"逐局","评估"}},ensure_ascii=False), flush=True)

def run_training(flags, tasks, agent, processor, manager, save_checkpoint, log_dir, start_step):
    folder = Path(log_dir)
    assert len(tasks) == 1 and tasks[0].id == "libero90_task_5"
    assert (start_step, flags.seed, flags.batch_size) == (0,42,BATCH_SIZE)
    assert not (flags.decision_enabled or flags.hindsight_enabled)
    manifest = ROOT/'plan.json'
    data=json.loads(manifest.read_text())
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==os.environ["PLAN_SHA"]
    draws=np.asarray(data['draws'][BASE][:STOP],dtype=np.int32)
    assert draws.shape==(STOP,65) and draws.min()>=0 and draws.max()<DEMO_ROWS+ORIGINAL_STEPS-5
    for lo,hi in data['split']['val_ranges']:
        assert not ((draws>=lo)&(draws<hi)).any()
    probe=data["probe"]
    assert all(set(probe[v]).isdisjoint(draws.ravel().tolist()) for v in ['val_demo','val_online','val_seen_online'])
    if SEED!=42:
        rng=np.random.default_rng(SEED)
        for k in range(0,len(draws),130):
            rng.shuffle(draws[k:k+130],axis=0)
    directory = ROOT / ("lowmotion" if ARM in ("E8", "E9") else "action")
    factors, mask_report = weights_for_run(draws,data["split"],directory,BASE,ARM)
    # 同种子、同进度核对专家与在线每个批次位置。短组与 E2 长组按前缀比较。
    peer = next(p.parent for t in (520, 260, 130) if t >= STOP for p in sorted(
        (ROOT / "runs").glob(f"E2_{SEED}_{t}*/完成.json")) if json.loads(p.read_text())["更新"] == t)
    peer_info = json.loads((peer / "预检.json").read_text())
    ref = np.asarray(data["draws"][BASE][:int(peer.name.split("_")[2])], dtype=np.int32)
    if SEED != 42:
        check_rng = np.random.default_rng(SEED)
        for i in range(0, len(ref), 130):
            check_rng.shuffle(ref[i:i+130], axis=0)
    np.testing.assert_array_equal(draws, ref[:STOP])
    assert peer_info["行号摘要"] == hashlib.sha256(ref.tobytes()).hexdigest()
    assert peer_info["清单散列"] == os.environ["PLAN_SHA"]
    mask_report["对应原样组"] = peer.name
    assert np.isfinite(factors).all() and (factors >= 0).all()
    if ARM != "E10":
        record = json.loads((ROOT / "mask_manifest.json").read_text())[ARM]
        assert record["屏蔽清单散列"] == mask_report["屏蔽清单散列"]
        assert record["逐位置分数散列"] == mask_report["逐位置分数散列"]
    print("屏蔽预检", mask_report, flush=True)
    print("索引检查通过",GROUP,SEED,STOP,time.ctime(),flush=True)
    replay = processor.replay_buffer
    if len(replay) != DEMO_ROWS:
        raise ValueError(f"原回放示范有 {len(replay)} 步，期望 {DEMO_ROWS} 步")
    if len(replay)==DEMO_ROWS:
        original = SOURCE / "baseline-180/runs/baseline/checkpoints"
        processor.restore(original, up_to_step=ORIGINAL_STEPS)
        if len(replay) != DEMO_ROWS + ORIGINAL_STEPS:
            raise ValueError("原始在线回放长度不匹配")
    if not replay.dataset_dict["is_success"][draws].all():
        raise ValueError("固定清单包含未成功的轨迹行")
    check_batch_path(replay, agent)
    write_json(folder / "预检.json", {
        "组":GROUP,"屏蔽":mask_report, "回放行数":len(replay), "清单散列":hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "评估初态":list(range(20,50)), "训练种子":SEED, "评估种子":42, "训练批量":BATCH_SIZE,
        "行号摘要":hashlib.sha256(draws.tobytes()).hexdigest(),"更新点":list(CHECKS), "基座":flags.config.pi05_weight_loader_path,
    })
    def diagnostic(model,n):
        stats=measure(model,replay,fixed_batch,probe,gradients=(n in (0,130,520)))
        assert int(model.actor_train_state.step)==n
        assert all(np.isfinite(v) for v in stats['loss'].values())
        write_json(folder/f"诊断-{n:03d}.json",stats)
        print("探针",n,stats["loss"],stats["seconds"],flush=True)
    if os.environ.get('BASELINE')=='1':
        diagnostic(agent,0)
        evaluate_stage(agent,tasks[0],0,folder)
    else:
        assert (ROOT/'base.json').is_file()
    counters = lambda policy: tuple(int(sub.step) for sub in (policy.critic, policy.filter_critic, policy.edit_actor, policy.temp))
    untouched = counters(agent)
    assert int(agent.actor_train_state.step) == 0
    for update, starts in enumerate(draws,1):
        begin = time.monotonic()
        batch = fixed_batch(replay, starts, agent)
        key = jax.random.fold_in(jax.random.PRNGKey(SEED), update)
        key, augmentation = jax.random.split(key)
        batch["image"] = agent.data_augmentation_fn(augmentation, batch["image"])
        weights = factors[update-1]
        agent, info = masked_update(agent.replace(rng=jax.device_put(key,agent.actor.replicated_sharding)), batch, weights)
        loss, lr, grad = map(float,jax.device_get((info["actor_loss"],info["actor_lr"],info["actor_grad_norm"])))
        expected_lr = 5e-5
        if not np.isfinite([loss,grad]).all() or not np.isclose(lr,expected_lr,rtol=1e-4):
            raise ValueError(f"第 {update} 次更新损失、梯度或学习率异常")
        assert int(agent.actor_train_state.step) == update and counters(agent) == untouched
        with (folder/"更新.jsonl").open("a") as log:
            log.write(json.dumps({"更新":update,"屏蔽曝光":int((weights==0).sum()),"有效位置最大权重":float(weights.max()),"损失":loss,"梯度范数":grad,"学习率":lr,
                                  "训练秒":time.monotonic()-begin},ensure_ascii=False)+"\n")
        if update == 1 or update % 8 == 0:
            print(f"{GROUP} 第 {update} 次 LoRA 更新，loss={loss:.5f}，lr={lr:.6g}",flush=True)
        if update in CHECKS:
            if update in (130,260,520):
                save_checkpoint(manager, agent, update)
                manager.wait_until_finished()
            diagnostic(agent,update)
            evaluate_stage(agent, tasks[0], update, folder)
    write_json(folder / "完成.json", {"组":GROUP, "更新":len(draws), "屏蔽":mask_report, "Q与编辑器及温度更新":list(untouched)})

libero_driver.run_training = run_training
main.app.run(main.main)
