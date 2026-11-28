import importlib.util
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if importlib.util.find_spec("jax") is None:
    raise unittest.SkipTest("需要 EXPO-FT 的 JAX 环境")

import jax
import jax.numpy as jnp
import numpy as np

from expo_ft.agents.alg.batch_utils import prepare_actor_sampling_batch, prepare_critic_batch
from expo_ft.agents.alg import expo_ft
from expo_ft.data.replay_buffer import PiReplayBuffer, restore_replay_buffer, save_replay_buffer_transition


CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def make_buffer(task_count=40, capacity=22):
    model = SimpleNamespace(action_dim=32, action_horizon=4, max_token_len=2)
    config = SimpleNamespace(model=model, assets_dirs=(), data=SimpleNamespace(create=lambda *args: None))

    def train_transform(raw):
        assert "rsi_task_id" not in raw
        return dict(state=np.pad(raw["state"], (0, 24)), actions=np.pad(raw["actions"], ((0,0),(0,25))),
                    image={k: np.full((2,2,3), 3, np.uint8) for k in CAMERAS},
                    image_mask={k: True for k in CAMERAS},
                    tokenized_prompt=raw["prompt_tokens"], tokenized_prompt_mask=np.ones(2, bool))

    with patch.object(PiReplayBuffer, "_build_transform_pipeline", return_value=(train_transform, lambda x:x)):
        return PiReplayBuffer(np.zeros(7), capacity, config, resize_size=2, replan_steps=2,
                              critic_task_count=task_count)


def transition(step, count):
    task = 2 if (step // 5) % 2 == 0 else 37
    obs = {"state": np.full(8, step), "prompt_tokens": np.array([step, 1])}
    if count:
        obs["rsi_task_id"] = task
    return dict(observations=obs, actions=np.full(7, -1.), rewards=0., dones=step%5 == 4,
                masks=float(step%5 != 4))


def draw(buffer, size):
    raw = buffer.sample_jax(size)
    return prepare_critic_batch(buffer._convert_to_openpi_format(raw), 32, 7, 8, 4, 2)


class TaskContextTests(unittest.TestCase):
    def test_real_ring_replay_coordinate_and_vla_separation(self):
        replay = make_buffer()
        for t in range(46):  # Wrap the real ring twice.
            replay.insert(transition(t, 40))
        batch = draw(replay, 64)
        states = np.asarray(batch["states"])[:, 0].astype(int)
        following = np.asarray(batch["next_states"])[:, 0].astype(int)
        np.testing.assert_array_equal(following, states + 2)
        for times, key in ((states, "critic_states"), (following, "next_critic_states")):
            values = np.asarray(batch[key])
            self.assertEqual(values.shape, (64,48))
            np.testing.assert_array_equal(values[:,0], times)
            np.testing.assert_array_equal(np.argmax(values[:,8:], axis=1), np.where((times//5)%2,37,2))
            np.testing.assert_array_equal(values[:,8:].sum(axis=1), 1)
        vla = prepare_actor_sampling_batch(batch)
        self.assertEqual(vla["state"].shape, (64,8))
        np.testing.assert_array_equal(vla["tokenized_prompt"][:,0], following)

    def test_default_state_and_foreign_or_missing_ids(self):
        legacy = make_buffer(task_count=0)
        for t in range(12):
            legacy.insert(transition(t, 0))
        sample = draw(legacy, 2)
        self.assertNotIn("task_context", sample)
        np.testing.assert_equal(sample["critic_states"].shape, (2,8))
        replay = make_buffer()
        for invalid in (None, 40, -1, 1.2, True, [2]):
            row = transition(0, 40)
            row["observations"]["rsi_task_id"] = invalid
            with self.assertRaises(ValueError):
                replay.insert(row)
        replay.insert(transition(0,40))
        with self.assertRaisesRegex(ValueError, "unfinished episode"):
            replay.insert(transition(5,40))

    def test_restore_preserves_real_all_negative_action_and_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            for t in range(8):
                save_replay_buffer_transition(directory, transition(t,40), step=t)
            replay = restore_replay_buffer(directory, make_buffer())
            self.assertEqual(len(replay), 8)
            np.testing.assert_array_equal(replay.dataset_dict["rsi_task_id"][:8], [2]*5+[37]*3)
            np.testing.assert_array_equal(replay.dataset_dict["actions"][:8,0,:7], -1.)

    def test_bootstrap_editor_and_candidate_ranking_get_task_only_in_rl_state(self):
        replay = make_buffer()
        for t in range(20):
            replay.insert(transition(t, 40))
        batch = draw(replay, 6)
        expected = np.asarray(batch["next_critic_states"])
        mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("batch",))
        data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch"))

        def sample_actor(*, transformed_inputs, **kwargs):
            self.assertEqual(transformed_inputs["state"].shape, (6,8))
            self.assertNotIn("task_context", transformed_inputs)
            return jnp.zeros((12,4,7)), None

        def edit(key, params, obs, states, proposals):
            np.testing.assert_array_equal(states, np.repeat(expected, 2, axis=0))
            return proposals, proposals, key

        def score(fn, params, obs, actions, states):
            np.testing.assert_array_equal(states, np.repeat(expected, 4, axis=0))
            return jnp.zeros(len(actions))

        learner = SimpleNamespace(
            critic_task_count=40, rng=jax.random.key(0), freeze_encoder=True, N=2, n_edit_samples=2,
            replan_steps=2, full_action_dim=14, actor_train_state=None, data_sharding=data,
            actor=SimpleNamespace(sample_training_actions=sample_actor),
            _encode_observations=lambda obs, **kwargs: jnp.zeros((len(obs),3)),
            _sample_edit=edit, _compute_q_split=score, edit_actor=SimpleNamespace(params={}),
            target_critic=SimpleNamespace(params={}, apply_fn=None), num_min_qs=2, num_qs=2)
        with patch.object(expo_ft, "subsample_image_ensemble", return_value={}):
            selected, _, _ = expo_ft.EXPOLearner.sample_batch_actions(learner, batch)
        self.assertEqual(selected.shape, (6,14))

    def test_live_ranking_changes_with_main_id_while_the_vla_input_stays_fixed(self):
        device = jax.sharding.SingleDeviceSharding(jax.devices()[0])
        image = {cam: jnp.zeros((1,2,2,3)) for cam in CAMERAS}
        source = {"state": np.zeros(8), "prompt": "same subcommand"}

        def preprocess(raw, *_):
            self.assertEqual(set(raw), {"state", "prompt"})
            self.assertEqual(raw["prompt"], "same subcommand")
            return dict(state=jnp.zeros((1,32)), image=image)

        def proposals(transformed, **kwargs):
            self.assertEqual(transformed["state"].shape[-1], 32)
            self.assertEqual(transformed["critic_states"].shape[-1], 8)
            return jnp.zeros((2,4,7)), 0.

        def edit(key, params, obs, states, actions):
            self.assertEqual(states.shape, (2,48))
            return actions+1, actions+1, key

        def score(fn, params, obs, actions, states, num_qs):
            self.assertEqual(states.shape, (4,48))
            np.testing.assert_array_equal(states[:,:8], 0)
            np.testing.assert_array_equal(states[:,8:].sum(axis=1), 1)
            return actions[:,0] * (2*states[:,8+37] - 1)

        actor = SimpleNamespace(infer_sharding=device, model_config=SimpleNamespace(action_dim=32),
                                process_raw_inputs=preprocess, sample_actions=proposals,
                                process_transformed_outputs=lambda acts: acts)
        learner = SimpleNamespace(rng=jax.random.key(0), _infer_cache=None, actor_train_state=None,
                                  batch_encoder=SimpleNamespace(params={}, apply_fn=None),
                                  edit_actor=SimpleNamespace(params={}), target_critic=SimpleNamespace(params={},apply_fn=None),
                                  actor=actor, critic_task_count=40, state_dim=8, action_dim=7, resize_size=2,
                                  critic_camera_keys=CAMERAS[:2], N=2, n_edit_samples=2, action_horizon=4,
                                  full_action_dim=14, replan_steps=2, freeze_encoder=False, num_min_qs=2,
                                  num_qs=2, _sample_edit=edit, replace=lambda **_: None)
        with (patch.object(expo_ft, "batch_encode", return_value=jnp.ones((1,3))),
              patch.object(expo_ft, "compute_q", side_effect=score),
              patch.object(expo_ft, "subsample_image_ensemble", return_value={})):
            for task, winning in ((2,0.), (37,1.)):
                observation = dict(source, rsi_task_id=task)
                selected, _, _ = expo_ft.EXPOLearner.sample_actions(learner, observation)
                np.testing.assert_array_equal(selected[:2], winning)
                self.assertEqual(observation["rsi_task_id"], task)

    def test_editor_gradient_uses_same_task_as_the_critic(self):
        from flax.training.train_state import TrainState
        import optax

        replay = make_buffer()
        for t in range(20):
            replay.insert(transition(t, 40))
        batch = draw(replay, 6)
        expected = batch["critic_states"]
        mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("batch",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch"))

        def editor(params, obs, *, actions, p, **_):
            np.testing.assert_array_equal(p, expected)
            w = params["params"]["weight"]
            return SimpleNamespace(sample=lambda **_: jnp.full_like(actions,w),
                                   log_prob=lambda a: jnp.zeros(a.shape[0]))

        def critic(params, obs, actions, train, *, p, **_):
            np.testing.assert_array_equal(p, expected)
            return actions[:,0][None,:]

        edit_state = TrainState.create(apply_fn=editor, params={"weight": jnp.array(0.)},tx=optax.sgd(.1))
        learner = SimpleNamespace(rng=jax.random.key(0), batch_encoder=SimpleNamespace(params={},apply_fn=None),
                                  data_sharding=sharding, edit_actor=edit_state,
                                  critic=SimpleNamespace(params={},apply_fn=critic),
                                  temp=SimpleNamespace(params={},apply_fn=lambda _:1.),
                                  entropy_scale=1., edit_scale=1., _apply_edit_xyzg_mask=lambda a:a,
                                  replace=lambda **changes: SimpleNamespace(**changes))
        with patch.object(expo_ft, "batch_encode", return_value=jnp.ones((6,3))):
            updated, _ = expo_ft.EXPOLearner.update_edit_actor(learner,batch)
        self.assertAlmostEqual(float(updated.edit_actor.params["weight"]), .1)


if __name__ == "__main__":
    unittest.main()
