"""Training-only seed filtering, including the compiled synchronous update."""
import importlib.util
import tempfile
import unittest
from types import SimpleNamespace

if importlib.util.find_spec("jax") is None:
    raise unittest.SkipTest("需要 EXPO-FT 的 JAX 训练环境")

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from expo_ft.agents.alg.agent import initialize_checkpoint_dir
from expo_ft.agents.alg.expo_ft import EXPOLearner, _update_filter, restore_checkpoint, save_checkpoint
from test_rsi_actor import actor_batch, learner


def score(params, obs, actions, training=False, *, p, sample_num=None, rngs=None):
    value = actions[:, 0] * params['params']['slope']
    return jnp.stack((value, -0.5 * value))


class SeedFilterTests(unittest.TestCase):
    def test_selected_noise_reaches_actor_and_label_uses_unedited_action(self):
        def sample(*, transformed_inputs, train_state, rng, train, num_samples, noise):
            self.assertEqual(num_samples, 1)
            return noise[:, 0], None

        def edit(key, params, obs, states, bases):
            return bases + 10, jnp.full_like(bases, 10), key

        filter_net = SimpleNamespace(apply_fn=score, params={'slope': jnp.array(1.)})
        harness = SimpleNamespace(filter_critic=filter_net, filter_N=8, filter_n_edit=8,
                                  critic_task_count=0, rng=jax.random.PRNGKey(12), freeze_encoder=True,
                                  N=8, n_edit_samples=8, action_horizon=3, replan_steps=1,
                                  full_action_dim=1, actor_train_state=None, data_sharding=None,
                                  actor=SimpleNamespace(model_config=SimpleNamespace(action_dim=1), sample_training_actions=sample),
                                  _encode_observations=lambda obs, **kw: jnp.ones((len(obs), 2)),
                                  _sample_edit=edit, edit_actor=SimpleNamespace(params={}),
                                  _compute_q_split=lambda fn, ps, o, a, s: a[:, 0],
                                  target_critic=SimpleNamespace(apply_fn=None, params={}), num_min_qs=None, num_qs=2)
        for size in (1, 4):
            batch = {k: jnp.ones((size, 1)) for k in ('next_states', 'next_critic_states', 'next_tokenized_prompt', 'next_tokenized_prompt_mask')}
            batch.update(next_image={}, next_image_mask={}, next_observations=jnp.ones((size, 2, 2, 3)))
            # min(x, -x/2) chooses the 0.25 element, not the largest raw value.
            pool = jnp.broadcast_to(jnp.array([-2., 3., .25, 5., 6., 1., -1., 7.])[None, :, None, None], (size, 8, 3, 1))
            selected, info, _ = jax.jit(lambda pool: EXPOLearner.sample_batch_actions(harness, batch, noise_pool=pool))(pool)
            np.testing.assert_equal(selected.shape, (size, 1))
            np.testing.assert_allclose(selected, 10.25)
            np.testing.assert_allclose(info['_filter_batch']['q_target'], .25)
            np.testing.assert_allclose(info['_filter_batch']['noise_flat'], .25)
            self.assertEqual(int(info['td_denoised_trajectories']), size)

    def test_invalid_successors_never_update_filter_or_adam_moments(self):
        net = TrainState.create(apply_fn=score, params={'slope': jnp.array(1.)}, tx=optax.adam(.1))
        batch = dict(encoded_obs=jnp.ones((3, 2)), states=jnp.ones((3, 1)), noise_flat=jnp.ones((3, 1)),
                     q_target=jnp.array([3., jnp.nan, jnp.inf]))
        run = jax.jit(lambda state, mask: _update_filter(state, batch, mask, jax.random.PRNGKey(11)))
        trained, info = run(net, jnp.array([True, False, False]))
        self.assertAlmostEqual(float(info['filter_critic_loss']), (4 + 12.25) / 2)
        self.assertEqual(int(trained.step), 1)
        skipped, info = run(trained, jnp.zeros(3, dtype=bool))
        for a, b in zip(jax.tree.leaves(skipped), jax.tree.leaves(trained), strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(int(info['filter_skipped_updates']), 1)

    def test_compiled_utd_counts_cache_and_checkpoint(self):
        devices = min(4, len(jax.devices()))
        base = learner(devices)
        actor = base.actor
        actor.train_config.policy_metadata = {}
        replicated = actor.replicated_sharding
        actor_state = jax.device_put(base.actor_train_state, replicated)
        target_params = jax.device_put(base.target_actor_params, replicated)

        def build(mode):
            agent = EXPOLearner.create(
                42, np.ones((2, 2, 6), np.float32), np.zeros((3, 1), np.float32), np.zeros(2, np.float32),
                actor=actor, actor_train_state=actor_state, target_actor_params=target_params,
                action_horizon=3, replan_steps=1, mesh=actor.mesh, data_sharding=base.data_sharding,
                replicated_sharding=replicated, freeze_encoder=True, N=8, n_edit_samples=8,
                actor_success_only=True, td_candidate_mode=mode, filter_N=8, filter_n_edit=8,
                num_qs=2, num_min_qs=2, encoder_stage_sizes=(1,), encoder_num_filters=4,
                latent_dim_image=4, latent_dim_state=4, hidden_dims=(4,), use_full_augmentation=False,
            )
            return agent.replace(rng=jax.device_put(agent.rng, replicated))

        def replay(count):
            batch = actor_batch(count, .4, 0)
            batch['image']['left_wrist_0_rgb'] = batch['image']['base_0_rgb']
            batch['image_mask']['left_wrist_0_rgb'] = batch['image_mask']['base_0_rgb']
            batch['actions'] = jnp.pad(batch.pop('full_actions'), ((0, 0), (0, 0), (0, 1)))
            for name in ('state', 'image', 'image_mask', 'tokenized_prompt', 'tokenized_prompt_mask'):
                batch['next_' + name] = batch[name]
            batch.update(valids=jnp.ones(count), masks=jnp.ones(count).at[:64].set(0.), rewards=jnp.zeros(count))
            return jax.device_put(batch, base.data_sharding)

        filtered, full = build('filtered_seed'), build('full')
        for name in ('rng', 'critic', 'target_critic', 'edit_actor', 'batch_encoder', 'temp'):
            for a, b in zip(jax.tree.leaves(getattr(filtered, name)), jax.tree.leaves(getattr(full, name)), strict=True):
                np.testing.assert_array_equal(a, b)
        batch, main = replay(1280), replay(64)
        updated, info = filtered.update(filtered, batch, 20, main, refresh_infer_cache=False)
        self.assertIsNone(updated._infer_cache)
        self.assertEqual(int(updated.filter_critic.step), 19)
        self.assertEqual(int(info['filter_skipped_updates']), 1)
        self.assertEqual(int(info['filter_valid_rows']), 1216)
        self.assertEqual(int(info['td_denoised_trajectories']), 1280)
        self.assertTrue(np.isfinite(info['filter_critic_loss']))
        self.assertEqual(int(updated.critic.step), 20)
        self.assertEqual(int(updated.actor_train_state.step), 1)
        self.assertEqual(int(updated.edit_actor.step), 1)
        self.assertEqual(int(updated.temp.step), 1)
        self.assertNotIn('filter_critic', updated.cache_infer_params()._infer_cache)
        full, full_info = full.update(full, batch, 20, main)
        self.assertEqual(int(full_info['td_denoised_trajectories']), 10240)
        self.assertIsNotNone(full._infer_cache)
        with tempfile.TemporaryDirectory() as root:
            manager, _ = initialize_checkpoint_dir(root + '/ckpt', keep_period=None, overwrite=False, resume=False)
            try:
                save_checkpoint(manager, updated, 1)
                manager.wait_until_finished()
                restored = restore_checkpoint(manager, filtered, 1)
                self.assertEqual(int(restored.filter_critic.step), 19)
                self.assertIsNone(restored._infer_cache)
                for a, b in zip(jax.tree.leaves(updated), jax.tree.leaves(restored), strict=True):
                    np.testing.assert_array_equal(a, b)
            finally:
                manager.close()

        from scripts.libero_v4.benchmark_td import run_benchmark
        samples = replay(8)
        samples['masks'] = jax.device_put(jnp.ones(8), base.data_sharding)
        report = run_benchmark(updated, lambda: (samples, main), seed=25, pairs=1, utd_ratio=2)
        self.assertEqual(report['base_action_ranking']['random_seed']['rows'], 4)
        for mode in ('filtered_seed', 'random_seed'):
            self.assertLess(report['base_action_ranking'][mode]['max_single_vs_oracle_abs'], 1e-5)
            self.assertGreaterEqual(report['base_action_ranking'][mode]['mean_regret'], 0.)
            for scope in ('outer', 'critic', 'candidates'):
                self.assertGreater(report['timing'][scope][mode]['p50_s'], 0.)
        self.assertEqual(int(updated.critic.step), 20)
