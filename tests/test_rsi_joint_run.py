"""Run the synchronous LIBERO host, replay, annotation and compiled actor on CPU."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if importlib.util.find_spec("jax") is None:
    raise unittest.SkipTest("需要 EXPO-FT 的 JAX 训练环境")

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
from openpi import transforms

from expo_ft.agents.alg.agent import initialize_checkpoint_dir
from expo_ft.agents.alg.expo_ft import EXPOLearner, restore_checkpoint, save_checkpoint
from expo_ft.data.batch_processor import BatchProcessor
from expo_ft.data.replay_buffer import PiReplayBuffer
from expo_ft.libero_driver import collect_episode, read_tasks, run_training
from expo_ft.subtasks import Teacher
from test_rsi_actor import ActorHarness, learner


COMMANDS = ("move cup", "move pot")


class TableEnv:
    def __init__(self, task, *, split, seed):
        self.main_command = task.main_command
        self.end = task.max_episode_steps

    def reset(self, init_id=None):
        self.initial = -1 if init_id is None else init_id
        self.t = 0
        return self.obs()

    def obs(self):
        frame = np.full((2, 2, 3), 128 + self.t, np.uint8)
        state = np.full(8, self.t, np.float32)
        state[1] = self.initial
        return {"image": frame, "wrist_image": frame.copy(), "state": state}

    def step(self, action):
        assert action.shape == (7,) and np.isfinite(action).all()
        self.t += 1
        done = self.t == self.end
        return self.obs(), float(done), done, False

    def close(self):
        pass


class TinyNetwork(struct.PyTreeNode):
    params: dict
    step: int = 0


class JointHarness(ActorHarness):
    action_dim = 7
    state_dim = 8
    update = EXPOLearner.update
    critic: TinyNetwork | None = None
    edit_actor: TinyNetwork | None = None
    batch_encoder: TinyNetwork | None = None
    temp: TinyNetwork | None = None
    expected_critic_batch: int | None = struct.field(pytree_node=False, default=None)

    def update_critic(self, batch):
        if self.expected_critic_batch is not None:
            assert batch["actions"].shape[0] == self.expected_critic_batch
        agent, info = super().update_critic(batch)
        return agent.replace(critic=self.critic.replace(step=self.critic.step + 1)), info

    def update_edit_actor(self, batch):
        agent, info = super().update_edit_actor(batch)
        return agent.replace(edit_actor=self.edit_actor.replace(step=self.edit_actor.step + 1)), info

    def update_temperature(self, entropy):
        agent, info = super().update_temperature(entropy)
        return agent.replace(temp=self.temp.replace(step=self.temp.step + 1)), info

    def sample_actions(self, obs, *, only_base_actions=False):
        step = int(self.actor_train_state.step)
        self.actor.calls.append((obs["rsi_task_id"], obs["prompt"], int(obs["state"][1]), step))
        value = float(self.actor_train_state.params["weight"].value[0, 0])
        # Match the production sampler: its RNG leaves shared training and comes back on device 0.
        infer_rng = jax.device_put(self.rng, self.actor.infer_sharding)
        return np.full((3, 7), np.tanh(value) + 0.01, np.float32), self.replace(rng=infer_rng), {}


def encode(row):
    command = str(row["prompt"])
    cameras = {"base_0_rgb": row["image"], "left_wrist_0_rgb": row["wrist_image"],
               "right_wrist_0_rgb": np.zeros_like(row["image"])}
    return {"image": cameras, "image_mask": {k: k != "right_wrist_0_rgb" for k in cameras},
            "actions": np.pad(row["actions"], ((0, 0), (0, 1))), "state": row["state"],
            "tokenized_prompt": np.array([1 if command in COMMANDS else 3], np.int32),
            "tokenized_prompt_mask": np.ones(1, bool)}


def components(device_count, *, batch_size=None, utd_ratio=2, critic_task_count=2, queue_size=3):
    base = learner(device_count)
    actor = base.actor
    actor.calls = []
    actor.action_dim = 7
    actor.model_config.action_dim = 8
    actor.model_config.max_token_len = 1
    cfg = actor.train_config
    pipeline = cfg.data.create([], cfg.model)
    pipeline.data_transforms = transforms.Group(inputs=(encode,))
    actor.input_transforms, actor.input_model_transforms = actor._build_input_transform_pipeline()
    replicated = actor.replicated_sharding
    network = TinyNetwork({"w": jax.device_put(jnp.zeros(1), replicated)})
    shared = JointHarness(actor, base.actor_train_state, base.target_actor_params, base.data_sharding, base.rng,
                          critic=network, edit_actor=network, batch_encoder=network, temp=network)
    replay = PiReplayBuffer(np.zeros(7), 256, cfg, resize_size=2, replan_steps=1, critic_task_count=critic_task_count)
    replay.seed(27)
    shared = shared.replace(actor_train_state=jax.device_put(shared.actor_train_state, replicated),
                            target_actor_params=jax.device_put(shared.target_actor_params, replicated))
    processor = BatchProcessor(replay, None, base.data_sharding, batch_size or max(4, 2 * device_count),
                               utd_ratio, 0., True, False, queue_size=queue_size)
    return shared, processor


def read(path):
    return json.loads(path.read_text())


class JointRunTests(unittest.TestCase):
    def test_v3_trains_twenty_critic_minibatches_per_outer_update(self):
        self.run_v3_case(1)

    def run_v3_case(self, device_count):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "task.json"
            manifest.write_text(json.dumps({"tasks": [
                {"id": "cup", "main_command": COMMANDS[0], "demo_path": "unused.h5"},
            ]}))
            tasks = read_tasks(manifest, {"max_episode_steps": 45, "train_init_ids": [2], "test_init_ids": [7]})
            flags = SimpleNamespace(
                libero_experiment_v3=True, libero_manifest=manifest, seed=7,
                config=SimpleNamespace(pi05_weight_loader_path="toy", pi05_config_name="toy", pi05_lora=True),
                replan_steps=1, decision_enabled=False, hindsight_enabled=True, lambda_sub=1.0,
                batch_size=64, utd_ratio=20, sub_batch_size=16, num_batch=1, update_type="episode",
                num_updates=4, step_interval=1, libero_eval_only=False, libero_eval_episodes=1,
                max_steps=80, checkpoint_buffer=False, checkpoint_model=True, checkpoint_interval=0,
            )
            agent, processor = components(device_count, batch_size=64, utd_ratio=20, critic_task_count=0, queue_size=1)
            agent = agent.replace(expected_critic_batch=64)
            demo = TableEnv(tasks[0].config, split="train", seed=7)
            demo.end = 6
            rows = []
            collect_episode(demo, lambda _: np.zeros((3, 7)), 1, 6, "demo", rows.append)
            processor.replay_buffer.insert_dataset(rows)
            teacher = SimpleNamespace(
                model="fixture", build_menu=lambda main: {"MAIN": main, "PART": "grasp the object"},
                annotate=lambda *args: {"events": [{"subtask_id": "PART", "start_frame": 0, "evidence_frame": 1}]},
            )
            manager = SimpleNamespace(wait_until_finished=lambda: None)
            snapshots = {}
            replay = processor.replay_buffer
            draws = []
            sample_replay = replay.sample_jax

            def sample(batch_size, **kwargs):
                draws.append((len(replay), bool(replay.dataset_dict["is_success"][50]), batch_size))
                return sample_replay(batch_size, **kwargs)

            with (patch("expo_ft.env.libero_pro_adapter.LiberoProEnv", TableEnv),
                  patch("expo_ft.subtasks.Teacher", return_value=teacher),
                  patch.object(replay, "sample_jax", side_effect=sample)):
                run_training(flags, tasks, agent, processor, manager,
                             lambda _, learner, step: snapshots.update({step: learner}), root, 0)
                flags.num_updates = 5
                with self.assertRaisesRegex(ValueError, "checkpoint and run configuration disagree"):
                    run_training(flags, tasks, snapshots[80], processor, manager, lambda *a: None, root, 80)
                flags.num_updates = 4
                run_training(flags, tasks, snapshots[80], processor, manager, lambda *a: None, root, 80)
            summary = read(root / "training-summary.json")
            self.assertEqual(summary["completed_episodes"], 1)
            self.assertEqual(summary["updates"], 4)
            self.assertEqual(summary["optimizer_updates"], {"critic": 80, "actor": 4, "editor": 4, "temperature": 4})
            self.assertEqual(summary["used_critic_samples"], 5120)
            self.assertEqual(summary["used_main_windows"], 256)
            self.assertEqual(summary["used_aux_windows"], 64)
            self.assertEqual(draws, [(51, True, 1280), (51, True, 64)] * 4)
            self.assertEqual(int(snapshots[80].critic_updates), 80)
            self.assertEqual(int(snapshots[80].actor_train_state.step), 4)
            self.assertIn("actor_sub_loss", summary["last_losses"])

    def test_one_inference_device_to_four_training_devices(self):
        # Device count is fixed at JAX startup. Run the same production host path in a fresh process.
        probe = (
            "import json,sys,tempfile;sys.path[:]=json.loads(sys.argv[1]);"
            "from pathlib import Path;from test_rsi_joint_run import JointRunTests,jax;"
            "assert len(jax.devices('cpu')) == 4;"
            "d=tempfile.TemporaryDirectory();case=JointRunTests();case.run_case(Path(d.name),True,True,4);"
            "case.run_v3_case(4);"
            "case.check_restored_target(Path(d.name)/'target');d.cleanup()"
        )
        child_env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=4"}
        result = subprocess.run([sys.executable, "-c", probe, json.dumps(sys.path)],
                                env=child_env, capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def check_restored_target(self, checkpoint_dir):
        # Exercise the real critic initialization and the exact Orbax restore template.
        tiny, _ = components(4)
        def init():
            return EXPOLearner.create(
                2, np.ones((16, 16, 6), np.float32), np.zeros((3, 7), np.float32), np.zeros(8, np.float32),
                actor=tiny.actor, actor_train_state=tiny.actor_train_state, target_actor_params=tiny.target_actor_params,
                action_horizon=3, mesh=tiny.actor.mesh, data_sharding=tiny.data_sharding,
                replicated_sharding=tiny.actor.replicated_sharding, replan_steps=1, critic_task_count=2,
                num_qs=2, num_min_qs=2, encoder_stage_sizes=(1,), encoder_num_filters=32,
                latent_dim_image=8, latent_dim_state=8, hidden_dims=(8,), resume=True,
            )

        manager, _ = initialize_checkpoint_dir(checkpoint_dir, keep_period=None, overwrite=False, resume=False)
        try:
            save_checkpoint(manager, init(), 1)
            manager.wait_until_finished()
            restored = restore_checkpoint(manager, init(), step=1)
            target = restored.target_critic.params
            real = restored.critic.params
            self.assertTrue(all(len(x.devices()) == 4 for x in jax.tree.leaves(target)))
            comparisons = jax.jit(lambda p, t: jax.tree.map(jnp.array_equal, p, t))(real, target)
            self.assertTrue(all(bool(x) for x in jax.tree.leaves(comparisons)))
        finally:
            manager.close()

    def test_shared_learner_replay_switches_and_resume(self):
        for decision, hindsight in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(decision=decision, hindsight=hindsight), tempfile.TemporaryDirectory() as tmp:
                self.run_case(Path(tmp), decision, hindsight)

    def run_case(self, root, decision, hindsight, device_count=1):
        manifest = root / "tasks.json"
        manifest.write_text(json.dumps({"tasks": [
            {"id": name.split()[1], "main_command": name, "demo_path": "unused.h5"} for name in COMMANDS
        ]}))
        tasks = read_tasks(manifest, {"max_episode_steps": 6, "train_init_ids": [2], "test_init_ids": [7]})
        flags = SimpleNamespace(
            libero_manifest=manifest, seed=7, config=SimpleNamespace(pi05_weight_loader_path="toy", pi05_config_name="toy"),
            replan_steps=1, decision_enabled=decision, hindsight_enabled=hindsight, lambda_sub=.25,
            batch_size=max(4, 2 * device_count), utd_ratio=2, sub_batch_size=max(2, device_count), num_batch=2, update_type="episode",
            num_updates=1, step_interval=1, libero_eval_only=False, libero_eval_episodes=1,
            max_steps=72, checkpoint_buffer=True, checkpoint_model=True, checkpoint_interval=0,
        )
        requests = []

        def request(operation, content, schema):
            requests.append(operation)
            if operation == "menu":
                return {"subtasks": [{"subtask_id": "PART", "instruction": "grasp the object"}]}
            if operation == "decision":
                return {"subtask_id": "PART"}
            self.assertEqual(operation, "annotate")
            return {"events": [{"subtask_id": "PART", "start_frame": 0, "evidence_frame": 1}]}

        def teacher(root):
            return Teacher(root, model="fixture", request=request)

        snapshots = {}
        persistent = decision and hindsight
        manager = SimpleNamespace(wait_until_finished=lambda: None)
        if persistent:
            manager, _ = initialize_checkpoint_dir(root / "checkpoints", keep_period=None,
                                                   overwrite=False, resume=False)

        def checkpoint(manager, shared, step):
            snapshots[step] = shared
            if persistent:
                save_checkpoint(manager, shared, step)

        with patch("expo_ft.env.libero_pro_adapter.LiberoProEnv", TableEnv), patch("expo_ft.subtasks.Teacher", teacher):
            agent, processor = components(device_count)
            run_training(flags, tasks, agent, processor, manager, checkpoint, root, start_step=0)
            summary = read(root / "training-summary.json")
            route = {"api": "/v1/decisions", "model": "gpt-6-luna", "after_step": 0}
            if decision:
                self.assertEqual(summary["settings"]["decision_route"], route)
                self.assertEqual(read(root / "host-72.json")["settings"]["decision_route"], route)
            else:
                self.assertNotIn("decision_route", summary["settings"])
            self.assertEqual((summary["step"], summary["episode"], summary["updates"]), (72, 12, 2))
            self.assertEqual(summary["used_aux_windows"], 2 * flags.sub_batch_size if hindsight else 0)
            self.assertEqual(requests.count("menu"), 2 if decision or hindsight else 0)
            self.assertEqual(requests.count("decision"), 12 if decision else 0)
            self.assertEqual(requests.count("annotate"), 12 if hindsight else 0)
            self.assertEqual(int(snapshots[72].actor_train_state.step), 2)
            self.assertEqual(int(snapshots[72].critic_updates), 4)
            rows = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
            self.assertEqual([r["task_index"] for r in rows], [0, 1] * 6)
            # The other task sees the optimizer step taken after training episode 10.
            self.assertIn((1, COMMANDS[1], -1, 1), agent.actor.calls)
            self.assertEqual(any(cmd == "grasp the object" for _, cmd, _, _ in agent.actor.calls), decision)
            self.assertEqual([r for r in agent.actor.calls if r[2] == 7 and r[1] != COMMANDS[r[0]]], [])
            evaluation = read(root / "evaluation.json")
            self.assertEqual(evaluation["teacher_calls"], 0)
            self.assertEqual(list(evaluation["tasks"]), ["cup", "pot"])
            self.assertEqual(evaluation["tasks"]["cup"]["trials"][0]["init_id"], 7)
            self.assertTrue(read(root / "sft-baseline.json")["sft_only"])
            # Even agent-guided actions keep their original main prompt in real critic replay.
            replay = processor.replay_buffer
            np.testing.assert_equal(replay.dataset_dict["tokenized_prompt"][:72, 0], 1)
            np.testing.assert_equal(replay.dataset_dict["rsi_task_id"][:72], np.repeat([0, 1] * 6, 6))

            if persistent:
                manager.close()
                manager, resuming = initialize_checkpoint_dir(root / "checkpoints", keep_period=None,
                                                              overwrite=False, resume=True)
                self.assertTrue(resuming)
                resumed, resumed_processor = components(device_count)
                resumed = restore_checkpoint(manager, resumed, step=72)
                self.assertEqual(int(resumed.actor_train_state.step), 2)
                np.testing.assert_allclose(resumed.actor_train_state.params["weight"].value,
                                           snapshots[72].actor_train_state.params["weight"].value)
                resumed_processor.restore(root / "checkpoints", up_to_step=72)
                # Emulate a checkpoint from the earlier Responses teacher.
                host_path = root / "host-72.json"
                host = read(host_path)
                del host["settings"]["decision_route"]
                host_path.write_text(json.dumps(host))
                decisions_dir = root / "teacher" / "decisions"
                old_paths = list(decisions_dir.glob("*.json"))
                for path in old_paths:
                    receipt = read(path)
                    receipt.pop("api", None)
                    receipt["model"] = "gpt-6-astra"
                    path.write_text(json.dumps(receipt))
                # A copy from the other route cannot double-count a committed decision.
                duplicate = dict(read(old_paths[0]), api="/v1/decisions", model="gpt-6-luna", failure="wrong-route")
                (decisions_dir / "duplicate.json").write_text(json.dumps(duplicate))
                # Evaluation can restore a mixed training run with both teachers off.
                flags.libero_eval_only = True
                flags.decision_enabled = flags.hindsight_enabled = False
                before = len(requests)
                run_training(flags, tasks, resumed, None, manager, checkpoint, root, start_step=72)
                self.assertEqual(len(requests), before)
                self.assertEqual(read(root / "evaluation.json")["teacher_calls"], 0)
                flags.libero_eval_only = False
                flags.decision_enabled = flags.hindsight_enabled = True
                # Records from an interrupted attempt beyond the saved checkpoint must
                # neither duplicate accepted rows nor conflict with immutable teacher receipts.
                with (root / "episodes.jsonl").open("a") as log:
                    log.write(json.dumps({"step": 78, "episode": "abandoned"}) + "\n")
                flags.max_steps += 12
                run_training(flags, tasks, resumed, resumed_processor, manager, checkpoint, root, start_step=72)
                summary = read(root / "training-summary.json")
                migrated = dict(route, after_step=72)
                self.assertEqual(summary["settings"]["decision_route"], migrated)
                self.assertEqual(read(root / "host-84.json")["settings"]["decision_route"], migrated)
                self.assertEqual(summary["decisions"], {"total": 14, "subcommand": 14, "fallback": {}})
                self.assertEqual((summary["step"], summary["episode"], summary["updates"]), (84, 14, 4))
                self.assertEqual(summary["used_aux_windows"], 4 * flags.sub_batch_size)
                self.assertEqual(requests.count("annotate"), 14)
                self.assertEqual(requests.count("menu"), 2)
                self.assertEqual(int(snapshots[84].actor_train_state.step), 4)
                run_training(flags, tasks, snapshots[84], resumed_processor, manager, checkpoint, root, start_step=84)
                self.assertEqual(read(root / "training-summary.json")["settings"]["decision_route"], migrated)
                manager.close()
