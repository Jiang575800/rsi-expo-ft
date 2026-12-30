"""任务 5 冻结评分。单卡独立推理。只读历史数据，不载入历史 actor。
默认先写 32 块审计，再写训练集打分，最后调用旧分支审计。
"""
import ast
import collections
import fcntl
import hashlib
import itertools
import json
import os
import pickletools
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = Path("/trisol/output/rsi-next-task5-prep-1210")
CODE = SOURCE / "baseline-code"
PLAN = SOURCE.parent / "rsi-task5-fixed-1216/plan.json"
PLAN_SHA = "75985fed62e641a9ecc85218fc65a79ba1d894c217562d6ef767edba9db430d0"
BRANCH = SOURCE.parent / "rsi-task5-branches-1216"
BRANCH_SHA = "91cc3397ad38b53da72578d0e6a75898c514c519be9d208643bbc5847ecf169a"
RUN = SOURCE / "baseline-180/runs/baseline"
ALT = SOURCE / "baseline-frozen-vla-180/runs/baseline"
SNAPS = {"main": (ALT, 30551), "early": (ALT, 12272), "seen": (RUN, 31515)}
SEED = 20261217
EPS = 1e-6
sys.path.insert(0, str(CODE))


def check(ok, err):
    if not ok:
        raise ValueError(err)


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else np.ascontiguousarray(x).tobytes()).hexdigest()


def stable(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def write(path, obj):
    data = stable(obj)
    if path.exists():
        check(path.read_bytes() == data, f"已有结果不同，保护原件 {path}")
        return
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def manifest(path, digest):
    b = path.read_bytes()
    check(sha(b) == digest, f"清单已变 {path}")
    return json.loads(b)


def logs(run):
    return {i: json.loads(x) for i, x in enumerate((run / "episodes.jsonl").read_text().splitlines(), 1)}


def read_step(run, i, full=True):
    """只取 numpy 序列化的原始字节，不执行 pickle 中的代码。"""
    path = run / "checkpoints/buffers" / f"{i:012d}.pkl"
    with path.open("rb") as f:
        if full:
            b = f.read()
        else:
            f.seek(-512, 2)
            b = f.read()
            b = b[b.index(b"\x8c\x05state"):]
    ops = list(pickletools.genops(b))
    aa = [v for op, v, _ in ops if op.name == "BYTEARRAY8"]
    check(list(map(len, aa)) == ([196608, 196608, 32, 28] if full else [32, 28]), path)
    st, action = [np.frombuffer(a, "<f4") for a in aa[-2:]]
    check(np.isfinite(st).all() and np.isfinite(action).all() and np.abs(action).max() <= 1, path)
    fields = {v: n for n, (op, v, _) in enumerate(ops) if op.name == "SHORT_BINUNICODE"}
    done = ops[fields["dones"] + 2][0].name
    check(done in ("NEWTRUE", "NEWFALSE"), path)
    obs = dict(state=st)
    if full:
        obs.update(image=np.frombuffer(aa[0], "u1").reshape(256, 256, 3),
                   wrist_image=np.frombuffer(aa[1], "u1").reshape(256, 256, 3),
                   prompt=ops[fields["prompt"] + 2][1])
    return obs, action, ops[fields["rewards"] + 2][1], done == "NEWTRUE"


def episode(run, e):
    low = e["step"] - e["steps"] + 1
    rows = [read_step(run, k, False) for k in range(low, e["step"] + 1)]
    states, acts, rewards, dones = zip(*rows)
    check(e["success"] and not any(dones[:-1]) and dones[-1] and not any(rewards[:-1]) and rewards[-1] == 1, e["episode"])
    return np.stack([x["state"] for x in states]), np.stack(acts)


def train_plan(split, log):
    rows = []
    used = split["train_online"]
    for j, (lo, hi) in zip(used, split["ranges"]["train_online"], strict=True):
        e = log[j]
        n = e["steps"]
        check((lo, hi) == (5399 + e["step"] - n, 5399 + e["step"]), j)
        check(e["success"] and j not in split["val_online"] + split["val_seen_online"], j)
        check(all(a >= hi or b <= lo for a, b in split["val_ranges"]), j)
        for t in range(0, n - 4, 5):
            phase = int(np.searchsorted(split["online_edges"][str(j)], t, side="right"))
            rows.append(dict(episode=j, start=t, length=5, phase=phase, valid=True, row=lo+t,
                             init=e["init_id"], remaining=n-t, budget_left=200-t, relative=t/n))
    check(len(used) == 13 and len({r["row"] for r in rows}) == len(rows), "训练集异常")
    # 每阶段 2 个不同轨迹，每层随机取 4 块，可比较层内排序。先验固定，不读取分支结果。
    rng = np.random.default_rng(SEED)
    pilot = []
    for stage in range(4):
        groups = [[r for r in rows if r["episode"] == j and r["phase"] == stage] for j in used]
        groups = [g for g in groups if len(g) >= 4]
        for ix in rng.choice(len(groups), 2, replace=False):
            g = groups[ix]
            pilot.extend(g[i] for i in rng.choice(len(g), 4, replace=False))
    check(len(set(r["row"] for r in pilot)) == 32, "抽检数不符")
    return pilot, rows


def load_tree(path, prefix, template, sharding):
    """按原 Flax 参数树校验每个叶子，TensorStore 只读两个子树。"""
    import flax
    import jax
    import tensorstore as ts
    meta = json.loads((path / "_METADATA").read_text())
    keys = [ast.literal_eval(k) for k in meta["tree_metadata"]]
    names = {k[len(prefix):] for k in keys if k[:len(prefix)] == prefix}
    expected = flax.traverse_util.flatten_dict(flax.serialization.to_state_dict(template))
    check(names == set(expected), (path, names ^ set(expected)))
    kv = dict(driver="ocdbt", base=path.as_uri() + "/")
    store = {}
    for name in sorted(names):
        spec = dict(driver="zarr3" if meta["use_zarr3"] else "zarr", kvstore=kv, path=".".join(prefix+name))
        store[name] = ts.open(spec, open=True, read=True)
    reads = {key: value.result().read() for key, value in store.items()}
    h = hashlib.sha256()
    restored = {}
    for key, future in reads.items():
        arr = np.asarray(future.result())
        ref = expected[key]
        check(arr.shape == ref.shape and arr.dtype == ref.dtype and np.isfinite(arr).all(), (path, key))
        h.update(stable([key, arr.shape, str(arr.dtype)]))
        h.update(arr.tobytes())
        restored[key] = jax.device_put(arr, sharding)
    state = flax.serialization.from_state_dict(template, flax.traverse_util.unflatten_dict(restored))
    return state, h.hexdigest()


def rank(x):
    u, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count + 1) / 2)[inverse]


def rho(x, y):
    a, b = rank(x), rank(y)
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else None


def audit(rows):
    adv = np.array([x["adv"] for x in rows])
    groups = collections.defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["episode"], row["phase"]].append(i)
    pairs = list(itertools.chain.from_iterable(itertools.combinations(ids, 2) for ids in groups.values()))
    i, j = np.array(pairs).T
    diff = adv[i] - adv[j]
    ok = np.abs(diff) > EPS
    result = dict(n=len(rows), episodes=len({x["episode"] for x in rows}), strata=len(groups),
                  strata_ranging=sum(float(np.ptp(adv[ids])) > EPS for ids in groups.values()),
                  pairs=len(diff), near_tie_fraction=float(np.mean(~ok)),
                  phase_counts=dict(collections.Counter(x["phase"] for x in rows)))
    for k in ("q", "adv", "adv_early", "adv_seen", "adv_ensemble", "adv_preclip", "disagreement",
              "relative", "remaining", "start"):
        values = np.array([x[k] for x in rows])
        z = values[i] - values[j]
        keep = ok & (np.abs(z) > EPS)
        bygroup = [rho(adv[g], values[g]) for g in groups.values() if len(g) >= 3]
        bygroup = [v for v in bygroup if v is not None]
        result[k] = dict(quantiles=np.quantile(values, [0, .1, .5, .9, 1]).tolist(), rho=rho(adv, values),
                         within_mean_rho=float(np.mean(bygroup)) if bygroup else None,
                         within_sign_agreement=float(np.mean(diff[keep]*z[keep] > 0)) if keep.any() else None)
    check(result["strata_ranging"] > 0 and ok.any(), "Q 未提供有效排序，停止")
    return result


def single_gpu():
    # 调度器的训练默认值是三卡，只在独立评分进程里收窄至可见首卡。
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    check(gpu.isdigit(), "需指定一张可见 GPU")
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, EXPO_FSDP_DEVICES="1", MUJOCO_EGL_DEVICE_ID=gpu)
    os.environ.setdefault("RSI_RENDER_REPORT", str(ROOT / f"qscore_egl_{gpu}.json"))


def initialize():
    import jax
    import openpi.training.sharding as sh
    from configs.model.expo_ft_libero_v4_config import get_config
    from expo_ft.agents.vla.pi05 import build_pi05
    from expo_ft.agents.alg.expo_ft import load_agent
    from expo_ft.data.replay_buffer import create_replay_buffer
    devices = jax.devices()
    check(len(devices) == 1 and devices[0].platform == "gpu", "评分仅需单张 GPU")
    config = get_config()
    config.pi05_weight_loader_path = str(SOURCE / "mixed-sft/checkpoints/pi05_libero/task5-mixed/999/params")
    config.pi05_assets_dir = "/trisol/output/rsi-task2-sol-1209/assets/official/assets"
    config.pi05_asset_id = "physical-intelligence/libero"
    config.pi05_actor_warmup_steps = 0
    cfg = json.loads((SOURCE / "baseline-180/启动配置.json").read_text())
    prompt = json.loads((SOURCE / "baseline-180/task.json").read_text())["tasks"][0]["main_command"]
    for run, _ in SNAPS.values():
        meta = json.loads((run.parent.parent / "启动配置.json").read_text())
        check("--replan_steps=5" in meta["命令"] and meta["SFT权重摘要"] == cfg["SFT权重摘要"]
              and f"--config.pi05_weight_loader_path={config.pi05_weight_loader_path}" in meta["命令"], run)
    mesh = sh.make_mesh(1)
    data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sh.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    actor, state, target, kw, info = build_pi05(config, 42, mesh, data, replicated, False, prompt)
    check(int(state.step) == 0 and actor.data_config.norm_stats is not None, "冻结初始 SFT 异常")
    actor.action_dim, actor.state_dim = 7, 32
    replay = create_replay_buffer(config, np.zeros(7, np.float32), 8, prompt, 5, 42)
    kw.update(critic_task_count=0, defer_initial_infer_cache=True, critic_camera_keys=("base_0_rgb", "left_wrist_0_rgb"))
    agent = load_agent(42, np.zeros((224,224,6), np.uint8), np.zeros((10,7), np.float32),
                       np.zeros(32, np.float32), actor, state, target, kw, info, mesh, data, replicated,
                       False, 5, prompt, False)
    check((agent.discount, agent.num_qs, agent.num_min_qs, agent.replan_steps, agent.full_action_dim,
           agent.action_horizon, agent.state_dim, agent.resize_size) == (.99, 10, 2, 5, 35, 10, 32, 224), "EXPO 实际配置异常")
    trees = {}
    records = {}
    for name, (run, step) in SNAPS.items():
        path = run / "checkpoints" / str(step)
        enc, eh = load_tree(path / "params", ("batch_encoder_params",), agent.batch_encoder.params, actor.infer_sharding)
        q, qh = load_tree(path / "agent", ("target_critic", "params"), agent.target_critic.params, actor.infer_sharding)
        trees[name] = (enc, q)
        records[name] = dict(path=str(path), encoder_sha=eh, critic_sha=qh)
        print("已恢复", name, records[name], flush=True)
    check(len({x["critic_sha"] for x in records.values()}) == len(records), "快照相同")
    return agent, replay, trees, records, prompt, cfg["SFT权重摘要"]


class Scorer:
    def __init__(self):
        single_gpu()
        import jax
        from expo_ft.networks.ensemble import subsample_image_ensemble
        agent, self.replay, self.trees, records, self.prompt, sft = initialize()
        self.agent = agent
        self.actor = agent.actor
        self.state = self.actor.inference_state(agent.actor_train_state)
        self.log = logs(RUN)
        self.key = jax.random.PRNGKey(SEED)
        # 固定同一组头，避免样本间随机子集差异污染排序。另算所有 45 种两头组合的平均。
        head_key = jax.random.fold_in(self.key, 0)
        self.idx = np.asarray(jax.random.choice(head_key, jax.numpy.arange(10), shape=(2,), replace=False))
        self.sub = {k: subsample_image_ensemble(head_key, p[1], 2, 10) for k, p in self.trees.items()}
        self.all_heads = jax.jit(lambda p, o, a, s: agent.target_critic.apply_fn(
            {"params":p}, o, a, p=s, sample_num=10))
        contract = dict(seed=SEED, heads=self.idx.tolist(), aggregation="min", primary="main",
                        reference="4组同状态初始SFT，按环境裁剪再经回放归一化；另保留裁剪前候选排序",
                        sources=records, plan=PLAN_SHA, sft_declared_sha=sft, gamma=.99,
                        action_shape=[5, 7], state_dim=32, image_shape=[224,224,6],
                        camera_keys=list(agent.critic_camera_keys), tie_eps=EPS,
                        caveat="主Q来自冻结VLA实验，共享SFT、任务和初态。seen为原采集源样本内对照。所有快照仅供离线检验。",
                        code={str(p.relative_to(CODE)):sha(p.read_bytes()) for p in [
                            CODE / "expo_ft/agents/alg/expo_ft.py", CODE / "expo_ft/data/replay_buffer.py",
                            CODE / "expo_ft/agents/vla/pi05.py", CODE / "expo_ft/networks/ensemble.py"]},
                        scorer_sha=sha(Path(__file__).read_bytes()))
        write(ROOT / "qscore_contract.json", contract)
        self.contract = sha(stable(contract))
        self.cache = ROOT / "qscore_cache"
        self.cache.mkdir(exist_ok=True)

    def context(self, j, t):
        from expo_ft.agents.alg.batch_utils import extract_critic_fields
        e = self.log[j]
        check(t % 5 == 0 and t+5 <= e["steps"] and e["success"], (j,t))
        i = e["step"] - e["steps"] + t + 1
        obs, a, _, _ = read_step(RUN, i)
        check(obs["prompt"] == self.prompt, (j,t,obs["prompt"]))
        block = np.stack([a]+[read_step(RUN, k, False)[1] for k in range(i+1, i+5)])
        x = self.actor.process_raw_inputs(dict(obs), 7, 224)
        x = extract_critic_fields(x, 32, 32, self.agent.critic_camera_keys)
        check(x["critic_obs"].shape == (1,224,224,6) and x["critic_states"].shape == (1,32), "输入形状")
        return obs, block, x

    def normalize(self, obs, blocks, x=None):
        raw = np.asarray(blocks, dtype=np.float32)
        check(raw.shape[1:] == (5,7) and np.isfinite(raw).all() and np.max(np.abs(raw)) <= 1, "动作块")
        # 直接使用实际回放的预处理函数。5 步已完整，拒绝补零。
        sample = self.replay._preprocess_single_transition(dict(obs, actions=raw.reshape(-1, 7),
                     rewards=0., masks=1., dones=False))
        actions = sample["actions"][..., :7].astype(np.float32).reshape(raw.shape)
        if x is not None:
            images = np.concatenate([sample[k] for k in ("base_image", "left_wrist_image")], -1)
            np.testing.assert_allclose(np.asarray(x["critic_obs"])[0], images.astype(np.float32)/255*2-1, atol=2e-6)
            np.testing.assert_allclose(np.asarray(x["critic_states"])[0], sample["state"], atol=2e-6)
            # 确认按每步独立写回与块处理一致。
            for k in range(5):
                row = self.replay._preprocess_single_transition(dict(obs, actions=np.tile(raw[0,k], (10,1)),
                    rewards=0., masks=1., dones=False))
                np.testing.assert_allclose(actions[0,k], row["actions"][0,:7], atol=2e-6)
        return actions

    def evaluate(self, x, actions, snap="main"):
        import jax.numpy as jnp
        from expo_ft.agents.alg.expo_ft import batch_encode, compute_q
        enc, q = self.trees[snap]
        n = len(actions)
        y = batch_encode(self.agent.batch_encoder.apply_fn, enc, x["critic_obs"][:1], stop_gradient=True)
        obs = y.repeat(n, axis=0)
        state = x["critic_states"].repeat(n, axis=0)
        a = jnp.asarray(actions, dtype=jnp.float32).reshape(n, 35)
        primary = np.asarray(compute_q(self.agent.target_critic.apply_fn, self.sub[snap], obs, a, state, 2)).reshape(n)
        heads = np.asarray(self.all_heads(q, obs, a, state)).reshape(10,n)
        check(np.isfinite(heads).all() and np.isfinite(primary).all(), "Q 非有限")
        np.testing.assert_allclose(primary, heads[self.idx].min(axis=0), atol=2e-5, rtol=2e-5)
        return primary.astype(float), heads.astype(float)

    def score(self, row, pilot):
        import jax
        j, t = row["episode"], row["start"]
        path = self.cache / f"{j:03d}-{t:03d}.json"
        if path.exists():
            rec = json.loads(path.read_bytes())
            check(rec["contract"] == self.contract and rec["row"]["row"] == row["row"], path)
            return rec["row"]
        obs, block, x = self.context(j, t)
        key = jax.random.fold_in(jax.random.fold_in(self.key, j), t)
        candidates, _ = self.actor.sample_actions(x, self.state, key, train=False, num_samples=4)
        check(candidates.shape == (4,10,7), "SFT 形状不符")
        raw = self.actor.process_transformed_outputs(candidates).reshape(4,10,7)[:, :5].astype(np.float32)
        clipped = np.clip(raw, -1, 1)
        normalized = self.normalize(obs, np.concatenate((block[None], clipped)), x if pilot else None)
        values = np.concatenate((normalized, np.asarray(candidates[:, :5])))
        results = {s: self.evaluate(x, values, s) for s in SNAPS}
        def adv(q):
            return float(q[0] - q[1:5].mean())
        q, heads = results["main"]
        expected = np.average(np.sort(heads, axis=0)[:9], axis=0, weights=np.arange(9,0,-1))
        out = dict(row, q=float(q[0]), heads=heads[:,0].tolist(), adv=adv(q), adv_seen=adv(results["seen"][0]),
                   adv_early=adv(results["early"][0]), adv_ensemble=adv(expected), adv_preclip=float(q[0]-q[5:].mean()),
                   disagreement=float(np.std(heads[:,0])), adv_disagreement=float(np.std(heads[:,0]-heads[:,1:5].mean(1))),
                   ref_q=q[1:5].tolist(), clipped=int(np.sum(raw != clipped)), action_sha=sha(block))
        write(path, dict(row=out, contract=self.contract, key=np.asarray(key).tolist(), raw=block.tolist(),
                         obs_sha=sha(np.asarray(x["critic_obs"])), state_sha=sha(np.asarray(x["critic_states"])),
                         sft_raw=raw.tolist(), normalized=values.tolist(),
                         scores={s:dict(q=p.tolist(), heads=a.tolist()) for s,(p,a) in results.items()}))
        return out


def main():
    t0 = time.monotonic()
    split = manifest(PLAN, PLAN_SHA)["split"]
    pilot, rows = train_plan(split, logs(RUN))
    print("预检", len(pilot), "训练块", len(rows), time.ctime(), flush=True)
    s = Scorer()
    sample = [s.score(r, True) for r in pilot]
    fast = audit(sample)
    write(ROOT/"qscore32.json", dict(audit=fast, rows=sample, contract=s.contract))
    print("32 块快检完成", fast, time.monotonic()-t0, flush=True)
    if os.environ.get("QSCORE_MODE") == "pilot":
        return
    out = []
    for i, row in enumerate(rows, 1):
        out.append(s.score(row, False))
        if i % 32 == 0:
            print(f"已评分 {i}/{len(rows)}", time.monotonic()-t0, flush=True)
    stats = audit(out)
    stats.update(contract=s.contract, blocks_sha=sha(stable(out)), eligible_steps=len(rows)*5,
                 online_steps=sum(s.log[j]["steps"] for j in split["train_online"]))
    write(ROOT/"qscore_audit.json", stats)
    write(ROOT/"qscore.json", out)
    print("训练集完成", stats, time.monotonic()-t0, flush=True)
    if os.environ.get("QSCORE_MODE", "all") == "all":
        from qscore_branch import run
        run(s)
        print("分支完成", time.monotonic()-t0, flush=True)


if __name__ == "__main__":
    with open(ROOT / ".qscore.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
