"""用归档源码和小型合成回放在 CPU 核查分组、RNG 和抽样。无需训练权重或模拟器。"""
import ast
import collections
from contextlib import nullcontext
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

import learner_patch as p

RAW = Path(__file__).resolve().parents[4] / "raw/data"
BASE = RAW / "RSI任务5双关审计2026-12-14/rsi-next-task5-prep-1210"
ROOTS = {
    p.ALG: BASE / "baseline-frozen-vla-180/code",
    p.PROC: BASE / "baseline-code",
    p.BUF: RAW / "RSI长程基座2026-12-12/任务5/训练源码",
}
SRC = {name: (root / name).read_bytes() for name, root in ROOTS.items()}
NEW = {name: p.transform(name, src) for name, src in SRC.items()}


def methods(src, names):
    """保留实际方法体，跳过大模型依赖和无关类初始化。"""
    selected = [node for node in ast.walk(ast.parse(src))
                if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(selected) == len(names)
    tree = ast.Module(body=selected, type_ignores=[])
    scope = dict(np=np, jax=jax, jnp=jnp, os=os, collections=collections,
                 ALL_CAMERA_KEYS=(), _GATHER_MIN_ROWS=256,
                 _sharding=SimpleNamespace(set_mesh=lambda mesh: nullcontext()),
                 optax=SimpleNamespace(incremental_update=lambda new, old, tau: old + tau * (new-old)),
                 prepare_critic_batch=lambda b, *args: b)
    import __future__
    exec(compile(tree, "被测方法", "exec", flags=__future__.annotations.compiler_flag), scope)
    return {name: scope[name] for name in names}


def processor(src, queue_size=1):
    replay = type("Replay", (), methods(src[p.BUF], {
        "__len__", "sample_jax", "_audit_v4_draw", "_gather", "get_iterator",
        "enable_v4_audit", "restore_success_marks", "_find_episode_boundaries_from_dones",
    }))()
    replay._capacity = 33
    replay._size = 16
    replay._insert_index = 16
    replay._delay = replay._critic_task_count = 0
    replay._seed = 13
    replay._replan_steps = 2
    replay._action_horizon = 5
    replay._valids_keep_terminal_windows = False
    replay._gather_storage = ()
    replay._discount = 0.99
    replay._convert_to_openpi_format = lambda b: b
    replay.apply_data_sharding = lambda b, sharding: b
    replay.enable_v4_audit()
    # 0、1 为示范，2 为在线成功，3 为在线失败。恢复后重新标记成功区间。
    replay._size = replay._insert_index = 32
    rows = np.arange(32)
    done = rows % 8 == 7
    replay.dataset_dict = dict(
        state=rows, actions=rows, tokenized_prompt=rows, tokenized_prompt_mask=rows,
        dones=done, masks=(~done).astype(np.float32),
        rewards=(done & (rows < 24)).astype(np.float32), is_success=np.zeros_like(done),
    )
    replay.restore_success_marks()
    cls = type("Processor", (), methods(src[p.PROC], {
        "__init__", "next_batch", "_sample_buffer", "_sample_success_actor_batch",
    }))
    return cls(replay, None, None, 32, 2, 0, True, False, queue_size=queue_size)


class Learner(unittest.TestCase):
    def test_pinned(self):
        for name, result in NEW.items():
            self.assertEqual(p.transform(name, result), result)
            for version in (SRC[name], result):
                with self.assertRaises(ValueError):
                    p.transform(name, version + b"\n")

    def test_batches(self):
        sequences = {}
        for arm in ("original", "F", "E", "M"):
            with patch.dict(os.environ, RSI_ARM=arm):
                proc = processor(SRC if arm == "original" else NEW)
                replay = proc.replay_buffer
                rng = jax.random.PRNGKey(17)
                seq = []
                for _ in range(3):
                    q, bc, rng = proc.next_batch(rng)
                    rows = np.asarray(bc["state"])
                    seq.append((q["state"].tolist(), rows.tolist(), rng.tolist(), replay.rng.tolist()))
                    if arm == "original":
                        continue
                    trace = json.loads(json.dumps(replay.rsi_bc_trace))
                    self.assertEqual(trace["indices"], rows.tolist())
                    self.assertEqual(trace["episodes"], (rows // 8).tolist())
                    self.assertEqual(trace["padded_slots"], np.maximum(0, rows % 8 - 3).tolist())
                    self.assertEqual(trace["demo_episodes"], 2)
                    self.assertEqual(trace["applied"], arm != "F")
                    self.assertTrue((rows < 24).all())
                    self.assertEqual(bool((rows >= 16).any()), arm != "E")
                    counts = replay.v4_draw_counts
                    for source, n in (("demo", (rows < 16).sum()), ("online", (rows >= 16).sum())):
                        self.assertEqual(counts[source + "_bc_draws"], n)
                        self.assertEqual(counts[source + "_bc_used"], 0 if arm == "F" else n)
                sequences[arm] = seq
        self.assertEqual(sequences["original"], sequences["M"])
        self.assertEqual(sequences["F"], sequences["M"])
        for expert, mixed in zip(sequences["E"], sequences["M"]):
            self.assertEqual(expert[0], mixed[0])
            self.assertEqual(expert[2:], mixed[2:])

    def test_reject_invalid_state(self):
        for arm in ("", "W", "other"):
            with patch.dict(os.environ, RSI_ARM=arm), self.assertRaises(ValueError):
                processor(NEW).next_batch(None)
        with patch.dict(os.environ, RSI_ARM="E"):
            with self.assertRaises(ValueError):
                processor(NEW, queue_size=2).next_batch(None)
            for cut in (None, 0, 15):
                proc = processor(NEW)
                proc.replay_buffer._v4_demo_count = cut
                with self.assertRaises(ValueError):
                    proc.next_batch(None)
            proc = processor(NEW)
            proc.replay_buffer._capacity = 32
            with self.assertRaises(ValueError):
                proc.next_batch(None)

    def test_actor_rng_and_temperature(self):
        cls = type("Agent", (), methods(NEW[p.ALG], {"update", "_update_policy_heads", "update_actor"}))
        keys = []
        for arm in ("F", "E", "M"):
            agent = cls()
            agent.rng = jax.random.PRNGKey(1)
            agent.n_edit_samples = 2
            agent.actor_success_only = True
            agent.actor = SimpleNamespace(
                model_config=SimpleNamespace(action_dim=7), mesh=None, prepare_batch_for_actor=lambda b: b,
                train_step=lambda key, state, batch: (state + 1, {}), get_params=lambda s: s)
            agent.actor_train_state = agent.target_actor_params = 0
            agent.actor_tau = 0.5
            agent.action_dim = agent.state_dim = agent.action_horizon = agent.replan_steps = 1
            agent.critic_camera_keys = ()
            agent.replace = lambda **updates: (vars(agent).update(updates), agent)[1]
            agent.data_augmentation_fn = lambda key, image: image
            agent.update_edit_actor = lambda b: (agent, {"entropy": 3})
            agent.update_temperature = lambda entropy: (agent, {"temperature": entropy + 1})
            with patch.dict(os.environ, RSI_ARM=arm):
                with self.assertRaises(ValueError):
                    agent.update(agent, {}, 1, {}, freeze_vla=arm != "F")
                with self.assertRaises(ValueError):
                    agent.update(agent, {}, 1, {}, freeze_vla=arm == "F", lambda_sub=1.)
                result, info = agent._update_policy_heads({}, {"image": 2}, None, 0, arm == "F")
            self.assertEqual(info["temperature"], 4)
            self.assertEqual(result.actor_train_state, int(arm != "F"))
            self.assertEqual(result.target_actor_params, 0.5 * int(arm != "F"))
            keys.append(result.rng.tolist())
        self.assertEqual(keys[1:], [keys[0], keys[0]])


class Swap(unittest.TestCase):
    def test_replace_lora(self):
        import swap5
        from collections import namedtuple
        from flax import nnx
        params = nnx.State({
            "w": nnx.Param(jnp.ones(3)).to_state(),
            "lora": {"v": nnx.Param(jnp.zeros((2, 3))).to_state()},
        })
        actor = namedtuple("Actor", "params")(params)
        cache = dict(actor_train_state=actor, edit_actor_params=object(),
                     target_critic_params=object(), batch_encoder_params=object())
        agent = SimpleNamespace(_infer_cache=cache, actor=SimpleNamespace(infer_sharding=jax.devices()[0]),
                                replace=lambda **kw: SimpleNamespace(**kw))
        sft = {"w": np.ones(3), "lora": {"v": np.ones((2, 3))}}
        replaced, audit = swap5.swap_cache(agent, sft)
        self.assertEqual(audit, dict(verified_tensors=2, replaced_lora_tensors=1))
        for key in ("edit_actor_params", "target_critic_params", "batch_encoder_params"):
            self.assertIs(replaced._infer_cache[key], cache[key])
        np.testing.assert_array_equal(actor.params.to_pure_dict()["lora"]["v"], np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            swap5.swap_cache(agent, {**sft, "w": np.zeros(3)})

    def test_eval_args(self):
        import swap5
        args = ["--run_name=baseline", "--libero_manifest=5S.json", "--libero_eval_episodes=30"]
        evaluation = swap5.eval_args(args, "5L.json")
        self.assertEqual(evaluation, ["--run_name=baseline", "--libero_eval_only", "--resume",
                                      "--libero_eval_episodes=30", "--libero_manifest=5L.json"])
        self.assertEqual(swap5.EVAL_SEED, 7042)
        with self.assertRaises(ValueError):
            swap5.eval_args(args + ["--overwrite"], "5L.json")


if __name__ == "__main__":
    unittest.main()
