import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

if importlib.util.find_spec("jax") is None:
    raise unittest.SkipTest("需要 EXPO-FT 的 JAX 训练环境")

import flax.nnx as nnx
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi import transforms
from openpi.training.utils import TrainState

from expo_ft.agents.alg.expo_ft import EXPOLearner
from expo_ft.agents.vla.pi05 import Pi05Agent, _jitted_infer


class ToyPolicy(nnx.Module):
    def __init__(self):
        self.weight = nnx.Param(jnp.zeros((1, 1)))

    def compute_loss(self, rng, observation, actions, train):
        # Include the prompt so the expected gradient also checks relabeling.
        target = actions[..., 0] + observation.tokenized_prompt[:, :1]
        return (self.weight.value - target) ** 2

    def sample_actions(self, rng, observation, *, train=False, num_samples=1, num_steps=10, noise=None):
        shape = (observation.state.shape[0] * num_samples, 3, 2)
        samples = jax.random.normal(rng, shape) if noise is None else noise.reshape(shape)
        return samples + self.weight.value


def actor_batch(count, action, prompt):
    return {
        "state": jnp.zeros((count, 2)),
        "image": {"base_0_rgb": jnp.zeros((count, 2, 2, 3))},
        "image_mask": {"base_0_rgb": jnp.ones(count, dtype=bool)},
        "tokenized_prompt": jnp.full((count, 1), prompt, dtype=jnp.int32),
        "tokenized_prompt_mask": jnp.ones((count, 1), dtype=bool),
        "full_actions": jnp.full((count, 3, 1), action, dtype=jnp.float32),
    }


class ActorHarness(struct.PyTreeNode):
    actor: Pi05Agent = struct.field(pytree_node=False)
    actor_train_state: TrainState
    target_actor_params: nnx.State
    data_sharding: jax.sharding.NamedSharding = struct.field(pytree_node=False)
    rng: jax.Array
    actor_tau: float = 0.5
    critic_updates: int = 0
    _infer_cache: dict | None = struct.field(pytree_node=False, default=None)
    action_horizon = 3
    action_dim = 1
    state_dim = 2
    replan_steps = 1
    n_edit_samples = 1
    actor_success_only = True
    critic_camera_keys = ("base_0_rgb",)
    update_actor = EXPOLearner.update_actor
    _update_jit = EXPOLearner._update_jit

    def update_critic(self, batch):
        label = batch["actions"].mean()
        return self.replace(critic_updates=self.critic_updates + 1), {"critic_label": label, "critic_loss": label**2}

    def update_edit_actor(self, batch):
        return self, {"edit_label": batch["actions"].mean(), "entropy": 0.}

    def update_temperature(self, entropy):
        return self, {}

    def cache_infer_params(self):
        return self

    def data_augmentation_fn(self, key, images):
        return images


def learner(device_count=1):
    from openpi.training.sharding import DATA_AXIS

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:device_count]).reshape(device_count, 1), DATA_AXIS)
    data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    group = transforms.Group()
    pipeline = SimpleNamespace(repack_transforms=group, data_transforms=group, model_transforms=group,
                               norm_stats={}, use_quantile_norm=False)
    config = SimpleNamespace(
        data=SimpleNamespace(create=lambda *_: pipeline), assets_dirs=[],
        model=SimpleNamespace(action_horizon=3, action_dim=2),
        trainable_filter=nnx.Param,
        lr_schedule=SimpleNamespace(create=lambda: optax.constant_schedule(0.1)),
    )
    actor = Pi05Agent(train_config=config, mesh=mesh, train_state_sharding=replicated, data_sharding=data,
                      replicated_sharding=replicated, default_prompt="main", action_dim=1, state_dim=2)
    graph, params = nnx.split(ToyPolicy())
    tx = optax.sgd(0.1)
    state = TrainState(step=0, params=params, model_def=graph, opt_state=tx.init(params), tx=tx, ema_decay=None)
    target = jax.tree.map(jnp.zeros_like, params)
    return ActorHarness(actor, state, target, data, jax.random.PRNGKey(17))


class ActorUpdateTests(unittest.TestCase):
    def test_online_warmup_counts_actor_updates_and_leaves_other_rates_alone(self):
        from configs.model.expo_ft_libero_config import get_config
        from expo_ft.utils.train_utils import build_pi05_config

        cfg = get_config()
        for override, expected in ((-1, 10000), (20, 20), (0, 0)):
            cfg.pi05_actor_warmup_steps = override
            args, train, _, _ = build_pi05_config(cfg)
            self.assertNotIn("pi05_actor_warmup_steps", args)
            self.assertEqual(train.lr_schedule.warmup_steps, expected)
            self.assertEqual(args["critic_lr"], cfg.critic_lr)
            self.assertEqual(args["actor_lr"], cfg.actor_lr)
            rate = train.lr_schedule.create()
            np.testing.assert_allclose(rate(0), 5e-5 / (expected + 1), rtol=1e-3)
            np.testing.assert_allclose(rate(expected), 5e-5, rtol=1e-6)

    def test_inference_cache_keeps_only_live_weights_and_reproduces_draws(self):
        agent = learner()
        original = agent.actor_train_state
        adam = optax.adam(0.1)
        state = original.replace(tx=adam, opt_state=adam.init(original.params), ema_decay=.999,
                                 ema_params=jax.tree.map(lambda x: x + 100., original.params))
        network = SimpleNamespace(params={"x": jnp.zeros(1)})
        runner = Mock(actor=agent.actor, actor_train_state=state, batch_encoder=network, edit_actor=network,
                      target_critic=network)
        runner.replace.side_effect = lambda **values: SimpleNamespace(**values)
        cached = EXPOLearner.cache_infer_params(runner)._infer_cache["actor_train_state"]
        self.assertEqual(len(jax.tree.leaves(cached)), len(jax.tree.leaves(state.params)))
        self.assertLess(len(jax.tree.leaves(cached)), len(jax.tree.leaves(state)))
        inputs = actor_batch(2, 0, 2)
        key = jax.random.PRNGKey(18)
        reference = _jitted_infer(inputs, state, key, {}, False, 8)["actions"]
        actual = _jitted_infer(inputs, cached, key, {}, False, 8)["actions"]
        self.assertEqual(actual.shape, (16, 3, 2))
        np.testing.assert_array_equal(actual, reference)

    def test_compiled_learner_routes_labels_and_preserves_utd(self):
        def replay_batch(count, action):
            batch = actor_batch(count, action, 0)
            batch["actions"] = jnp.pad(batch.pop("full_actions"), ((0, 0), (0, 0), (0, 1)))
            batch["next_state"] = batch["state"]
            batch["next_image"] = batch["image"]
            return batch

        agent = learner()
        critic = replay_batch(4, 6)
        critic["actions"] = critic["actions"].at[:2, :, 0].set(2)
        updated, info = EXPOLearner.update(
            agent, agent, critic, 2, replay_batch(2, 1),
            sub_actor_batch=actor_batch(1, 2, 1), lambda_sub=0.25,
        )
        self.assertEqual(int(updated.critic_updates), 2)
        self.assertEqual(int(updated.actor_train_state.step), 1)
        self.assertAlmostEqual(float(info["critic_label"]), 6.)
        self.assertAlmostEqual(float(info["critic_loss"]), 36.)
        self.assertAlmostEqual(float(info["mean_critic_loss"]), 20.)
        self.assertAlmostEqual(float(info["edit_label"]), 6.)
        self.assertAlmostEqual(float(info["actor_loss"]), 3.25)

    def test_unequal_batches_share_one_optimizer_and_target_update(self):
        # Main target 1, auxiliary target 3. Group means give grad -2 + 0.25*(-6).
        updated, info = EXPOLearner.update_actor(
            learner(), actor_batch(3, 1, 0), actor_batch(1, 2, 1), 0.25,
        )
        self.assertEqual(int(updated.actor_train_state.step), 1)
        self.assertAlmostEqual(float(info["actor_main_loss"]), 1.)
        self.assertAlmostEqual(float(info["actor_sub_loss"]), 9.)
        self.assertAlmostEqual(float(info["actor_loss"]), 3.25)
        np.testing.assert_allclose(updated.actor_train_state.params["weight"].value, 0.35)
        np.testing.assert_allclose(updated.target_actor_params["weight"].value, 0.175)

    def test_main_only_update(self):
        updated, info = EXPOLearner.update_actor(learner(), actor_batch(3, 1, 0))
        self.assertEqual(int(updated.actor_train_state.step), 1)
        self.assertNotIn("actor_sub_loss", info)
        self.assertAlmostEqual(float(info["actor_loss"]), 1.)
        np.testing.assert_allclose(updated.actor_train_state.params["weight"].value, 0.2)

    def test_disabled_or_empty_auxiliary_batch_uses_main_only(self):
        agent = Mock(action_horizon=3, action_dim=1)
        agent.replace.return_value = agent
        agent._update_jit.return_value = agent, {}
        for sub, weight in (({}, 0.), (None, 1.), (actor_batch(0, 0, 0), 1.)):
            EXPOLearner.update(agent, agent, {}, 1, {}, sub_actor_batch=sub, lambda_sub=weight)
            self.assertIsNone(agent._update_jit.call_args.args[-2])

    def test_rejects_partial_windows_and_invalid_weights(self):
        agent = Mock(action_horizon=3, action_dim=1)
        for weight in [-0.1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                EXPOLearner.update(agent, agent, {}, 1, {}, lambda_sub=weight)
        with self.assertRaises(ValueError):
            EXPOLearner.update(agent, agent, {}, 1, {}, sub_actor_batch={"full_actions": jnp.zeros((2, 2, 1))},
                               lambda_sub=1.)
