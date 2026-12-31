"""固定池 Q 分层监督对照，训练与闭环评估均在同一进程内完成。"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
ROOT=OUT.parent/'rsi-task5-q72-1217'
assert OUT==Path('/trisol/output/rsi-c3-v-1230')
assert sys.flags.optimize==0 and not any(x.startswith(('--overwrite','--resume')) for x in sys.argv)
sys.path.insert(0,str(HERE))
import c3v
sys.dont_write_bytecode=True
os.environ['XLA_FLAGS']=(os.environ.get('XLA_FLAGS','')+' --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true').strip()
F=ROOT.parent/'rsi-task5-force-1218'
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(F))
D=F/'cover49'
sys.path.insert(0,str(D))
import bank49 as bankload,fcandidate,floss50 as floss
from qbranch37 import verify
verify()
assert hashlib.sha256((D/'floss50.py').read_bytes()).hexdigest()==json.loads((D/'patch50.json').read_bytes())['loss']
from qmask import supervision_map
assert F.resolve()==F and os.environ["RSI_BC_GROUP"]=="c3_"+os.environ["ARM"]+"_"+os.environ["TRAIN_KEY"]+"_"+os.environ["C3_TRIAL"]
assert sys.argv.count(f"--output_dir={ROOT}/runs")==1
sys.argv[sys.argv.index(f"--output_dir={ROOT}/runs")]=f"--output_dir={OUT}/runs"
os.environ['RSI_RENDER_REPORT']=str(OUT/('egl-'+os.environ['RSI_BC_GROUP']+'.json'))
def guard36():
    if time.time()>=1798689600 or any((r/k).exists() for r in [ROOT,F,OUT] for k in ('STOP','PAUSE')):
        raise RuntimeError('blocked')
guard36()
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
from expo_ft.env.libero_pro_adapter import LiberoProEnv, episode_step_limit
from expo_ft.subtasks._storage import write_json

BATCH_SIZE, DEMO_ROWS, ORIGINAL_STEPS = 65, 5399, 12353
SEED = int(os.environ["TRAIN_KEY"])
STOP = int(os.environ["END_STEP"])
CHECKS = tuple(n for n in (64, 130, 260, 520) if n <= STOP)
ARM = os.environ["ARM"]
from metrics import measure

from qmask import PLAN_SHA, fixed_draws, masked_update, sha, weights_for_run


def fixed_batch(replay, starts, agent):
    storage = replay.dataset_dict
    images, masks = {}, {}
    for camera in replay._gather_camera_keys:
        key = _critic_key_to_storage(camera)
        img = jnp.asarray(replay._gather(key, storage[key], starts))
        images[camera] = (
            img.astype(np.float32) / 255.0 * 2.0 - 1.0 if img.dtype == np.uint8 else img
        )
        masks[camera] = jnp.asarray(storage[key + "_mask"][starts])
    values = {
        key: jnp.asarray(storage[key][starts])
        for key in (
            "state",
            "tokenized_prompt",
            "tokenized_prompt_mask",
            "token_ar_mask",
            "token_loss_mask",
        )
        if key in storage
    }
    actions = jnp.asarray(storage["actions"][starts])
    values.update(
        image=images,
        image_mask=masks,
        full_actions=actions.reshape(
            len(starts), agent.action_horizon, agent.actor.model_config.action_dim
        )[..., : agent.action_dim].reshape(len(starts), -1),
    )
    jax.block_until_ready(values)
    return replay.apply_data_sharding(values, agent.data_sharding)


def check_batch_path(replay, agent):
    # 与原采样器在同一批起点上核对送进 VLA 的全部张量。
    replay.rng = jax.random.PRNGKey(42)
    key, _ = jax.random.split(replay.rng)
    candidate = np.flatnonzero(
        replay.dataset_dict["is_success"][: len(replay) - replay._replan_steps]
    )
    starts = candidate[
        np.asarray(jax.random.randint(key, (BATCH_SIZE,), 0, len(candidate)))
    ]
    raw = replay.sample_jax(BATCH_SIZE, success_only=True)
    native = replay.apply_data_sharding(
        replay._convert_to_openpi_format(raw), agent.data_sharding
    )
    native = prepare_critic_batch(
        native,
        agent.actor.model_config.action_dim,
        agent.action_dim,
        agent.state_dim,
        agent.action_horizon,
        agent.replan_steps,
        agent.critic_camera_keys,
    )
    expected = agent.actor.prepare_batch_for_actor(native)
    actual = agent.actor.prepare_batch_for_actor(fixed_batch(replay, starts, agent))
    for left, right in zip(
        jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
    print("固定起点的图像、掩码、指令、本体及动作与原 BC 路径逐张量一致", flush=True)


def evaluate_stage(agent, task, update, folder, count=30):
    begin = time.monotonic()
    if episode_step_limit(task.config, "test") != 200:
        raise ValueError("测试时限有变")
    rows = []

    from qcheck_eval import fingerprint,require
    class TraceAgent:
        def __init__(self, model):
            self.model = model

        def replace(self, **kwargs):
            return TraceAgent(self.model.replace(**kwargs))

        def sample_actions(self, obs, **kwargs):
            row=rows[-1]
            plan, model, info=self.model.sample_actions(obs, **kwargs)
            if row['步']==0:
                row['随机键']=np.asarray(jax.random.key_data(self.model.rng)).tolist()
                row['下一键']=np.asarray(jax.random.key_data(model.rng)).tolist()
                row['首块']=np.asarray(plan).tolist()
                require(np.shape(plan)==(10,7) and kwargs['only_base_actions'], '非预期采样')
                key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(42),0),row['初态'])
                np.testing.assert_array_equal(row['随机键'],np.asarray(key))
            return plan, TraceAgent(model), info

    class StageEnv(LiberoProEnv):
        def reset(self, init_id=None):
            observation = super().reset(init_id)
            goals = self._sim.env.parsed_problem["goal_state"]
            self.trial_goals = {goal[0].lower(): goal for goal in goals}
            if set(self.trial_goals) != {"in", "close"}:
                raise ValueError("任务 5 评估谓词异常")
            self.trial_row = {"初态": int(init_id), "入屉": None, "关屉": None, "步": 0}
            guard36()
            self.trial_row.update(物理=fingerprint(self._sim.sim.get_state().flatten()),初始观测={k:fingerprint(observation[k]) for k in ('image','wrist_image','state')},动作=[])
            rows.append(self.trial_row)
            self.record_stages()
            return observation

        def record_stages(self):
            for key, name in (("in", "入屉"), ("close", "关屉")):
                if self.trial_row[name] is None and self._sim.env._eval_predicate(
                    self.trial_goals[key]
                ):
                    self.trial_row[name] = self.trial_row["步"]

        def step(self, action):
            self.trial_row['动作'].append(fingerprint(action))
            result = super().step(action)
            self.trial_row["步"] += 1
            self.record_stages()
            return result

    metric = libero_driver.evaluate(
        TraceAgent(agent.cache_infer_params()),
        [task],
        count,
        42,
        5,
        "test",
        sft_only=True,
        env_factory=StageEnv,
    )
    trials = metric["tasks"][task.id]["trials"]
    if [r["init_id"] for r in trials] != list(range(20, 20+count)) or metric[
        "teacher_calls"
    ] != 0:
        raise ValueError("评估初态或教师调用异常")
    if [(r["init_id"], r["steps"]) for r in trials] != [
        (r["初态"], r["步"]) for r in rows
    ]:
        raise ValueError("评估阶段与整局记录不一致")
    for row, completed in zip(rows, trials, strict=True):
        row["整任务成功"] = completed["success"]
        row["超时"] = row["步"] == 200 and not row["整任务成功"]
        row["入屉后至结束"] = (
            row["步"] - row["入屉"] if row["入屉"] is not None else None
        )
        if row["步"] > 200 or (row["整任务成功"] and row["入屉"] is None):
            raise ValueError("闭环成功与逐步事件不一致")
    result = {
        "组": GROUP,
        "训练种子": SEED,
        "评估种子": 42,
        "评估秒": time.monotonic() - begin,
        "未入屉": sum(r["入屉"] is None for r in rows),
        "入屉后未完成": sum(
            r["入屉"] is not None and not r["整任务成功"] for r in rows
        ),
        "超时": sum(r["超时"] for r in rows),
        "更新": update,
        "局数": len(rows),
        "曾入屉": sum(r["入屉"] is not None for r in rows),
        "曾关屉": sum(r["关屉"] is not None for r in rows),
        "整任务成功": sum(r["整任务成功"] for r in rows),
        "逐局": rows,
        "评估": metric,
    }
    if count==10:return rows
    write_json(folder / f"评估-{update:03d}.json", result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"逐局", "评估"}},
            ensure_ascii=False,
        ),
        flush=True,
    )

    return result["评估秒"]


def actor_sha(agent, full=False):
    """起点取完整 VLA 指纹，其后仅取可训练参数指纹。"""
    params = agent.actor_train_state.params
    if not full:
        params = params.filter(agent.actor.train_config.trainable_filter)
    h = hashlib.sha256()
    leaves = jax.tree.leaves(params)
    if not leaves:
        raise ValueError("没有可用的演员参数")
    for i, x in enumerate(leaves):
        arr = np.asarray(jax.device_get(x))
        if arr.dtype.hasobject:
            raise ValueError("参数指纹不可复现")
        h.update(str((i, arr.shape, str(arr.dtype))).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def verify_replay(replay, split):
    """回放每个十步窗口应由真实执行行构成，尾端只复制本局最后一步。"""
    storage = replay.dataset_dict
    actions = storage["actions"]
    h = hashlib.sha256()
    for lo, hi in split["ranges"]["train_online"]:
        if (
            not storage["dones"][lo - 1]
            or not storage["dones"][hi - 1]
            or storage["dones"][lo : hi - 1].any()
            or not storage["is_success"][lo:hi].all()
        ):
            raise ValueError("成功回放与登记的单局边界不一致")
        expected = np.minimum(np.arange(lo, hi)[:, None] + np.arange(10), hi - 1)
        actual = np.asarray(actions[lo:hi])
        np.testing.assert_array_equal(actual, actions[expected, 0])
        h.update(actual.tobytes())
    return h.hexdigest()


def run_training(
    flags, tasks, agent, processor, manager, save_checkpoint, log_dir, start_step
):
    started = time.monotonic()
    folder = Path(log_dir)
    if (
        folder.resolve() != (OUT / "runs" / GROUP)
        or (folder / "更新.jsonl").exists()
        or (folder / "完成.json").exists()
    ):
        raise ValueError("训练目录不属于当前组或已有记录")
    if (
        len(tasks) != 1
        or tasks[0].id != "libero90_task_5"
        or (
            start_step,
            flags.seed,
            flags.batch_size,
            agent.action_horizon,
            agent.replan_steps,
        )
        != (0, 42, BATCH_SIZE, 10, 5)
        or flags.decision_enabled
        or flags.hindsight_enabled
        or flags.resume
    ):
        raise ValueError("任务5固定池的基线配置不一致")
    manifest = ROOT / "plan.json"
    if sha(manifest) != PLAN_SHA or PLAN_SHA != os.environ["PLAN_SHA"]:
        raise ValueError("固定池清单散列不一致")
    data = json.loads(manifest.read_bytes())
    draws = fixed_draws(data, SEED, STOP)
    probe = data["probe"]
    for key in ("val_demo", "val_online", "val_seen_online"):
        if not set(probe[key]).isdisjoint(draws.ravel()):
            raise ValueError("验证探针与训练集起点重合")
    assert SEED in (842,942) and STOP==260 and ARM in ('B','M','U','D','T','E10','V')
    m=json.loads((D/'manifest.json').read_bytes())
    assert sha(D/'manifest.json')==json.loads((D/'pins.json').read_bytes())['manifest']
    assert hashlib.sha256(draws[:130].tobytes()).hexdigest()==m['draw_sha'][str(SEED)]
    bank=bankload.load_candidates()
    floss.verify_bank(bank,m,draws,data['split'])
    positions=supervision_map(draws,data['split'])
    hist=F/'runs'/f'260_cross67_D_{SEED}'
    oldpre=json.loads((hist/'预检.json').read_bytes())
    schedule,mask_report=floss.schedule(draws,positions,bank,SEED,'D' if ARM=='V' else ARM)
    if ARM=='V':
        assert mask_report==oldpre['屏蔽']
        d_plans=schedule
        oldlog=[json.loads(line) for line in (hist/'更新.jsonl').read_bytes().splitlines()]
        assert all(w[4]==rec['曝光'] for w,rec in zip(d_plans,oldlog,strict=True))
        schedule=c3v.convert(d_plans,bank,SEED)
        mask_report=dict(mask_report,臂='V',V组核验=c3v.summary(schedule,SEED))
    assert sum(t[4]['专家行数'] for t in schedule)==12596
    assert draws.shape==(260,65) and draws.dtype.str=='<i4'
    full_sha=hashlib.sha256(draws.tobytes()).hexdigest()
    assert len(schedule)==260
    assert mask_report['每轮门控次数']==1036 and mask_report['每轮不同命中起点']==673
    assert sum(x[4]['候选行数'] for x in schedule)==(2072 if ARM in ('U','D','T','V') else 0)
    if ARM=='E10':
        e10,_=weights_for_run(data,draws,'E10',SEED)
        np.testing.assert_array_equal(np.stack([x[0] for x in schedule]),e10)

    print(
        "屏蔽预检",
        {k: v for k, v in mask_report.items() if k != "归一化倍数"},
        flush=True,
    )
    replay = processor.replay_buffer
    if len(replay) != DEMO_ROWS:
        raise ValueError(f"原回放示范有 {len(replay)} 步，期望 {DEMO_ROWS} 步")
    original = SOURCE / "baseline-180/runs/baseline/checkpoints"
    processor.restore(original, up_to_step=ORIGINAL_STEPS)
    if (
        len(replay) != DEMO_ROWS + ORIGINAL_STEPS
        or not replay.dataset_dict["is_success"][draws].all()
    ):
        raise ValueError("固定回放长度或成功标记异常")
    valid_sha = verify_replay(replay, data["split"])
    check_batch_path(replay, agent)
    floss.verify_replay(bank,replay)
    cfg = flags.config
    code = [
        Path(__file__), HERE/'c3v.py', HERE/'relabel_check.py', ROOT/'qfit67.py', D/'floss50.py',F/'fcandidate.py',D/'manifest.json',D/'all.npz',D/'bank49.py',
        ROOT / "qmask.py",
        ROOT / "metrics.py",
        CODE / "train_pi_robo.py",
        CODE / "expo_ft/libero_driver.py",
        CODE / "expo_ft/data/replay_buffer.py",
        CODE / "expo_ft/agents/alg/expo_ft.py",
    ]
    write_json(
        folder / "预检.json",
        {
            "组": GROUP,
            "屏蔽": mask_report,
            "回放行数": len(replay),
            "清单散列": PLAN_SHA,
            "评估初态": list(range(20, 50)),
            "训练种子": SEED,
            "评估种子": 42,
            "训练批量": BATCH_SIZE,
            "完整130摘要":m["draw_sha"][str(SEED)],"完整260摘要":full_sha,"实际步数":len(draws),
            "行号摘要": hashlib.sha256(draws.tobytes()).hexdigest(),
            "更新点": [] if ARM=="CHECK" else list(CHECKS),
            "基座": cfg.pi05_weight_loader_path,
            "代码散列": {p.name: sha(p) for p in code},
            "训练在线动作散列": valid_sha,
            "归一化散列": sha(
                Path(cfg.pi05_assets_dir) / cfg.pi05_asset_id / "norm_stats.json"
            ),
            "初始演员散列": actor_sha(agent, full=True),
            "初始LoRA散列": actor_sha(agent),
            "设备": [str(d) for d in jax.devices()],
            "JAX": jax.__version__,
            "NumPy": np.__version__,
        },
    )

    current=json.loads((folder/'预检.json').read_bytes())
    for k in ('设备','JAX','NumPy','基座','训练批量','训练种子','回放行数','完整260摘要','初始演员散列','初始LoRA散列','归一化散列','训练在线动作散列','清单散列','评估种子','评估初态'):
        assert current[k]==oldpre[k],k
    assert all(current['代码散列'][k]==v for k,v in oldpre['代码散列'].items())
    assert len(current['设备'])==3
    print('原三卡配置、数据、初始模型逐项一致',flush=True)

    def diagnostic(model, n):
        stats = measure(model, replay, fixed_batch, probe, gradients=n in (130, 520))
        if int(model.actor_train_state.step) != n or not all(
            np.isfinite(v) for v in stats["loss"].values()
        ):
            raise ValueError("训练步或验证损失异常")
        stats["LoRA散列"] = actor_sha(model)
        write_json(folder / f"诊断-{n:03d}.json", stats)
        print("探针", n, stats["loss"], stats["seconds"], flush=True)
        return stats["LoRA散列"]

    def counters(policy):
        return tuple(
            int(sub.step)
            for sub in (
                policy.critic,
                policy.filter_critic,
                policy.edit_actor,
                policy.temp,
            )
        )

    if int(agent.actor_train_state.step) != 0 or counters(agent) != (0, 0, 0, 0):
        raise ValueError("必须从公共初始模型开始")
    if ARM=='V':
        # 验证用副本只多返回不可约简的逐项损失、梯度及更新，正式路径仍用原版 floss50。
        import trace_pair
        j=0
        assert d_plans[j][3].sum()>0
        def gettrace(label):
            x=fixed_batch(replay,draws[j],agent)
            key,aug=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(SEED),j+1))
            x['image']=agent.data_augmentation_fn(aug,x['image'])
            base=agent.replace(rng=jax.device_put(key,agent.actor.replicated_sharding))
            nxt,stats=trace_pair.apply(base,x,label,'pair')
            assert int(nxt.actor_train_state.step)==1 and int(agent.actor_train_state.step)==0
            hashes={}
            for name in ('items','gradients','updates','params','actor_loss','actor_grad_norm'):
                h=hashlib.sha256()
                for leaf in jax.tree.leaves(stats[name]):
                    v=np.asarray(leaf)
                    assert np.isfinite(v.astype(np.float32)).all()
                    h.update(str((v.shape,v.dtype)).encode())
                    h.update(v.tobytes())
                hashes[name]=h.hexdigest()
            return hashes,float(stats['actor_loss']),float(stats['actor_grad_norm'])
        original=gettrace(d_plans[j])
        guard36()
        replayed=gettrace(c3v.as_d(schedule[j],bank))
        report=dict(原D与同标签V一致=original==replayed,更新前步数=int(agent.actor_train_state.step),D=original,同标V=replayed,
                    历史D损失=oldlog[j]['损失'],历史D梯度范数=oldlog[j]['梯度范数'])
        write_json(folder/'同标校验.json',report)
        print('同标比对',original==replayed,'本次与历史',original[1:],oldlog[j]['损失'],oldlog[j]['梯度范数'],flush=True)
        assert original==replayed and actor_sha(agent)==current['初始LoRA散列']
        assert np.allclose(original[1:],[oldlog[j]['损失'],oldlog[j]['梯度范数']],rtol=1e-4,atol=1e-7)
        trace_pair.compile_step.cache_clear()
        jax.clear_caches()
    if ARM=='CHECK':
        j=next(i for i,t in enumerate(schedule[:8]) if t[4]['候选行数'])
        x=fixed_batch(replay,draws[j],agent)
        key,aug=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(SEED),j+1))
        x['image']=agent.data_augmentation_fn(aug,x['image'])
        base=agent.replace(rng=jax.device_put(key,agent.actor.replicated_sharding))
        b=floss.schedule(fixed_draws(data,SEED,STOP),positions,bank,SEED,'B')[0][j]
        w,slot,_,mask,_=schedule[j]
        identity=(w,slot,np.asarray(x['full_actions']).reshape(65,10,7)[slot],mask)
        def trace(policy,mode):
            _,stats=floss.apply(base,x,policy,mode)
            return {k:[np.asarray(v,dtype=np.float32) for v in jax.tree.leaves(stats[k])] for k in ('items','gradients','updates','params')}
        native=trace(b,'native')
        report={}
        for tag,policy in [('B',b),('identity',identity)]:
            guard36()
            obs=trace(policy,'trace')
            report[tag]={}
            for k,vs in native.items():
                assert vs
                err=ref=peak=0.
                for u,v in zip(vs,obs[k],strict=True):
                    assert u.shape==v.shape and np.isfinite(u).all() and np.isfinite(v).all()
                    d=u-v
                    err+=float(np.sum(d*d,dtype=np.float64))
                    ref+=float(np.sum(u*u,dtype=np.float64))
                    peak=max(peak,float(np.max(np.abs(d))))
                rel=(err/max(ref,1e-24))**.5
                report[tag][k]=dict(relative=rel,peak=peak)
            del obs
        write_json(folder/'identity.json',report)
        for tag,row in report.items():
            for k,z in row.items():
                assert z['relative']<=1e-4 or z['peak']<=1e-7,(tag,k,z)
        del native,base,x
        jax.clear_caches()
    times = {
        "预检": time.monotonic() - started,
        "训练": 0.0,
        "评估": 0.0,
        "保存": 0.0,
        "诊断": 0.0,
    }
    checkpoints = {}
    with (folder / "更新.jsonl").open("x") as log:
        for update, starts in enumerate(draws, 1):
            begin = time.monotonic()
            batch = fixed_batch(replay, starts, agent)
            key = jax.random.fold_in(jax.random.PRNGKey(SEED), update)
            key, augmentation = jax.random.split(key)
            batch["image"] = agent.data_augmentation_fn(augmentation, batch["image"])
            guard36()
            item=schedule[update-1]
            weights=item[0]
            agent, info = floss.apply(
                agent.replace(rng=jax.device_put(key, agent.actor.replicated_sharding)),
                batch,
                item,
            )
            loss, lr, grad = map(
                float,
                jax.device_get(
                    (info["actor_loss"], info["actor_lr"], info["actor_grad_norm"])
                ),
            )
            if not np.isfinite([loss, grad]).all() or not np.isclose(
                lr, 5e-5, rtol=1e-4
            ):
                raise ValueError(f"第 {update} 次更新损失、梯度或学习率异常")
            if int(agent.actor_train_state.step) != update or counters(agent) != (
                0,
                0,
                0,
                0,
            ):
                raise ValueError("固定池更新了非预期网络")
            elapsed = time.monotonic() - begin
            times["训练"] += elapsed
            log.write(
                json.dumps(
                    {
                        "更新": update,
                        "屏蔽曝光": int((weights == 0).sum()),
                        "有效位置最大权重": float(weights.max()),
                        "在线权重和": float(
                            weights[starts >= DEMO_ROWS].sum(dtype=np.float64)
                        ),
                        "曝光": item[4],
                        "损失": loss,
                        "梯度范数": grad,
                        "学习率": lr,
                        "训练秒": elapsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            log.flush()
            if update == 1 or update % 8 == 0:
                print(
                    f"{GROUP} 第 {update} 次 LoRA 更新，loss={loss:.5f}，lr={lr:.6g}",
                    flush=True,
                )
            if update in CHECKS:
                guard36()
                if update in (130, 260, 520):
                    begin = time.monotonic()
                    save_checkpoint(manager, agent, update)
                    manager.wait_until_finished()
                    times["保存"] += time.monotonic() - begin
                begin = time.monotonic()
                checkpoints[str(update)] = diagnostic(agent, update)
                times["诊断"] += time.monotonic() - begin
                before=np.array(jax.random.key_data(agent.rng))
                times["评估"] += evaluate_stage(agent, tasks[0], update, folder)
                np.testing.assert_array_equal(before,jax.random.key_data(agent.rng))
    if ARM=='CHECK':
        before=np.array(jax.random.key_data(agent.rng))
        runs=[evaluate_stage(agent,tasks[0],8,folder,10) for _ in range(2)]
        np.testing.assert_array_equal(before,jax.random.key_data(agent.rng))
        diff=[]
        for a,b in zip(*runs,strict=True):
            if a!=b:
                first=next((i for i,(u,v) in enumerate(zip(a['动作'],b['动作'])) if u!=v),None)
                diff.append(dict(layout=a['初态'],first=first,fields=[k for k in a if a[k]!=b[k]]))
        write_json(folder/'repeat.json',dict(runs=runs,diff=diff,model=actor_sha(agent)))
        assert not diff,'in-process divergence'
    guard36()
    write_json(
        folder / "完成.json",
        {
            "组": GROUP,
            "训练种子": SEED,
            "更新": len(draws),
            "屏蔽": mask_report,
            "Q与编辑器及温度更新": list(counters(agent)),
            "耗时秒": times,
            "总秒": time.monotonic() - started,
            "LoRA散列": checkpoints,
        },
    )


libero_driver.run_training = run_training
main.app.run(main.main)
