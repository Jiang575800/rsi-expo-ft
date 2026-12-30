"""用归档代码、合成回合和真实 CPU Orbax 验证训练预算、分支恢复与评估隔离。"""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import etils.epath as epath
import jax
import numpy as np

import driver_patch as p

SOURCE = (Path(__file__).resolve().parents[4] / "raw/data/RSI任务5双关审计2026-12-14"
          "/rsi-next-task5-prep-1210/baseline-frozen-vla-180/code")
RAW = {name: (SOURCE / name).read_bytes() for name in p.HASHES}
PATCHED = {name: p.patched(name, raw) for name, raw in RAW.items()}


def read(path):
    return json.loads(path.read_text())


class Sim:
    parsed_problem = {"goal_state": [
        ["in", "chocolate_pudding_1", "wooden_cabinet_1_top_region"],
        ["close", "wooden_cabinet_1_top_region"],
    ]}

    def _eval_predicate(self, goal):
        return self.t >= (7 if goal[0] == "in" else 9)


class Env:
    def __init__(self, cfg, *, split, seed):
        self._sim = NS(env=Sim())
        self.main_command = cfg.main_command
        self.last_init_id = seed % 14
        self.max_episode_steps = 191
        self.split = split

    def reset(self, init_id=None):
        self._sim.env.t = 0
        return dict(state=np.arange(8), image=np.zeros((4, 4, 3)), wrist_image=np.zeros((4, 4, 3)))

    def step(self, action):
        self._sim.env.t += 1
        done = self._sim.env.t == (7 if os.environ["RSI_GOAL"] == "5S" else 9)
        return dict(state=np.arange(8) + self._sim.env.t), float(done), done, False

    def close(self):
        pass


class Agent:
    keys = []

    def __init__(self, steps):
        self.actor = NS(replicated_sharding=None)
        self.critic = NS(step=steps["critic"])
        self.filter_critic = NS(step=steps.get("filter", 0))
        self.actor_train_state = NS(step=steps["actor"])
        self.edit_actor = NS(step=steps["editor"])
        self.temp = NS(step=steps["temperature"])
        self.rng = jax.random.PRNGKey(101)
        self._infer_cache = None

    def replace(self, **kwargs):
        import copy
        agent = copy.copy(self)
        vars(agent).update(kwargs)
        return agent

    def cache_infer_params(self):
        return self.replace(_infer_cache={"actor": self.actor_train_state.step})

    def sample_actions(self, obs, only_base_actions):
        self.keys.append((only_base_actions, tuple(np.asarray(self.rng).tolist())))
        return np.zeros((10, 7)), self.replace(rng=self.rng + 1 + int(only_base_actions)), {}

    def update(self, agent, batch, utd, main, *, refresh_infer_cache, freeze_vla=False):
        assert agent._infer_cache is None and not refresh_infer_cache
        assert freeze_vla == (os.environ["RSI_ARM"] == "F")
        agent.critic.step += utd
        agent.filter_critic.step += utd - 1
        agent.actor_train_state.step += int(not freeze_vla)
        agent.edit_actor.step += 1
        agent.temp.step += 1
        return agent, dict(td_denoised_trajectories=1, loss=0.25, filter_skipped_updates=1,
                           filter_valid_rows=500, filter_critic_loss=0.33, filter_critic_grad_norm=0.02)


class Processor:
    def __init__(self):
        self.replay_buffer = NS(rng=jax.random.PRNGKey(3), v4_draw_counts={"demo_bc_draws": 65},
                                v4_pool_counts=lambda: {}, rsi_bc_trace={"indices": list(range(65))})

    def next_batch(self, rng):
        return {"actions": range(1300)}, {"actions": range(65)}, rng

    def insert_transition(self, row):
        pass

    def on_episode_start(self):
        pass

    def on_episode_done(self, success):
        pass


def save_row(path, row, *, step):
    # 只需模拟预热回放的文件复制。在线分支的样本不进入本测试的模型恢复。
    if os.environ["RSI_ARM"] == "W":
        (path / "buffers").mkdir(exist_ok=True)
        (path / "buffers" / f"{step:012d}.pkl").write_bytes(b"row")


def save_model(manager, agent, step):
    value = np.array([agent.critic.step, agent.actor_train_state.step,
                      agent.edit_actor.step, agent.temp.step, agent.filter_critic.step], dtype=np.int32)
    manager.save(step, {"agent": {"steps": value}, "params": {"weights": value}})


class Driver(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "task.json"
        self.manifest.write_text("{}")
        self.m = ModuleType("pilot_test_driver")
        exec(PATCHED[p.DRIVER], vars(self.m))
        self.m.verify_source_actor = lambda *_: 1
        self.m.frozen_parameter_receipt = lambda a: {"VLA": a.actor_train_state.step}
        modules = {
            "expo_ft.env.libero_pro_adapter": NS(LiberoProEnv=Env, ORIGINAL_LIBERO_SUITES={"libero_90"},
                                                 episode_step_limit=lambda *_: 200),
            "expo_ft.subtasks": NS(EpisodeArchive=None, Teacher=None),
            "expo_ft.subtasks.teacher": NS(DECISION_API=None, DECISION_MODEL=None, require_v4_menu_approval=None),
            "expo_ft.data.replay_buffer": NS(save_replay_buffer_transition=save_row),
        }
        mock = patch.dict(sys.modules, modules)
        mock.start()
        self.addCleanup(mock.stop)
        cfg = NS(train_init_ids=list(range(14)), test_init_ids=list(range(20, 50)),
                 train_suite="libero_90", test_suite="libero_90", main_command="任务 5")
        self.task = self.m.TaskSpec("libero90_task_5", cfg.main_command, self.root, cfg)
        collect = self.m.collect_episode

        def episodes(env, sample, replan, budget, episode, record, **kw):
            if env.split == "test":
                return collect(env, sample, replan, budget, episode, record, **kw)
            n = 11 if os.environ["RSI_ARM"] == "W" else self.length
            assert budget >= n
            for _ in range(n):
                record({"observations": {}})
            return dict(complete=True, steps=n, success=True, episode=episode)

        self.m.collect_episode = episodes
        scope = {"epath": epath}
        exec(p.MANAGER, scope)
        self.manager = scope["initialize_checkpoint_dir"]

    def train(self, arm, target, length=191, goal="5S"):
        self.length = length
        config = NS(pi05_weight_loader_path="sft", pi05_config_name="lora", pi05_lora=True,
                    td_candidate_mode="filtered_seed", filter_N=8, filter_num_qs=2, filter_n_edit=8,
                    filter_temperature=0.)
        flags = NS(config=config, output_dir=self.root, run_name=arm, libero_manifest=self.manifest,
                   seed=101, replan_steps=5, libero_experiment_v4=True, libero_freeze_vla=arm == "F",
                   libero_eval_only=False, libero_sft_only=False, libero_eval_episodes=30,
                   libero_episode_budget=0, libero_update_budget=0, max_steps=13000,
                   warmup_complete_episodes=10, timeout_target="terminal_zero", fsdp_devices=2,
                   checkpoint_buffer=True, checkpoint_model=True, checkpoint_interval=2600, overwrite=False,
                   decision_enabled=False, hindsight_enabled=False, lambda_sub=0, step_interval=40,
                   batch_size=65, sub_batch_size=15, utd_ratio=20, num_batch=1, num_updates=0,
                   update_type="episode")
        out = self.root / arm
        with patch.dict(os.environ, RSI_ARM=arm, RSI_TARGET_UPDATES=str(target),
                        RSI_GOAL=goal, RSI_WARMUP_DIR=str(self.root / "W")):
            self.m.pilot_setup(flags, [self.task])
            manager, resume = self.manager(out / "checkpoints", keep_period=None,
                                           resume=flags.resume, overwrite=False)
            try:
                step = manager.latest_step() or 0
                self.assertEqual(bool(step), resume)
                steps = dict(critic=0, actor=0, editor=0, temperature=0, filter=0)
                if step:
                    restored = manager.restore(step)
                    steps.update(zip(steps, map(int, restored["agent"]["steps"])))
                    self.assertEqual(steps, read(out / f"host-{step}.json")["optimizer_updates"])
                self.m.run_training(flags, [self.task], Agent(steps), Processor(), manager, save_model, out, step)
                self.assertEqual(len(manager.all_steps()), 1)
            finally:
                manager.close()
        return read(out / "training-summary.json")

    def test_idempotence(self):
        for name, product in PATCHED.items():
            self.assertEqual(product, p.patched(name, product))
            with self.assertRaises(ValueError):
                p.patched(name, b"# edited\n" + product)
        with self.assertRaises(ValueError):
            p.install(SOURCE)
        old_body = p.driver(RAW[p.DRIVER].decode()).rstrip() + "\n"
        old = (old_body + "# RSI 双卡先导补丁 SHA256=" + p.hashlib.sha256(old_body.encode()).hexdigest() + "\n").encode()
        self.assertEqual(p.patched(p.DRIVER, old), PATCHED[p.DRIVER])

    def test_eval_pairing(self):
        with patch.dict(os.environ, RSI_GOAL="5L"):
            agent = Agent(dict(critic=0, actor=0, editor=0, temperature=0))
            agent.keys.clear()
            for base in (True, False):
                result = self.m.evaluate(agent, [self.task], 2, 101, 5, "test",
                                         sft_only=base, record_drawer_stages=True)
                self.assertEqual(result["tasks"][self.task.id]["trials"][0]["first_stage_steps"],
                                 {"in": 7, "close": 9})
            keys = [k for _, k in agent.keys]
            self.assertEqual(keys[:4], keys[4:])
            self.assertEqual(len(set(keys[:4])), 4)

    def test_interrupted_warmup(self):
        # 预热已提交、评估发生异常，重试必须从原预热模型开始并保留全部在线数据。
        with patch.object(self.m, "evaluate", side_effect=RuntimeError("中断")):
            with self.assertRaisesRegex(RuntimeError, "中断"):
                self.train("W", 260, goal="5L")
        warm = self.root / "W"
        self.assertFalse((warm / "warmup.complete.json").exists())
        snapshot = (warm / "episodes.jsonl").read_bytes()
        end = self.train("W", 260, goal="5L")
        self.assertEqual(end["completed_episodes"], 10)
        self.assertEqual(snapshot, (warm / "episodes.jsonl").read_bytes())
        self.assertTrue(read(warm / "p-repeat-check.json")["all_identical"])
        with (warm / "episodes.jsonl").open("a") as f:
            f.write("{}\n")
        with self.assertRaisesRegex(ValueError, "预热快照"):
            self.train("F", 260, goal="5L")

    def test_branch_and_resume(self):
        self.assertEqual(self.train("W", 130)["updates"], 0)
        warm = self.root / "W"
        snapshot = (warm / "episodes.jsonl").read_bytes()
        self.assertTrue((warm / "warmup.complete.json").exists())
        repeat = read(warm / "p-repeat-check.json")
        self.assertTrue(repeat["all_identical"])
        self.assertEqual([x["init_id"] for x in repeat["trials"]], list(range(14, 19)))
        self.assertEqual(repeat["seed"], 7042)
        for name in ("evaluation.json", "sft-evaluation.json"):
            trial = read(warm / name)["tasks"][self.task.id]["trials"][0]
            self.assertEqual(trial["first_stage_steps"], {"in": 7, "close": None})
        with self.assertRaises(ValueError):
            self.train("E", 130, goal="5L")
        for arm in ("F", "E", "M"):
            out = self.root / arm
            length = 200 if arm == "M" else 191
            if arm != "M":
                partial = self.train(arm, 130)
                self.assertEqual(partial["updates"], 130)
                self.assertGreater(partial["rsi_pending"], 0)
                self.assertFalse((out / "evaluation.json").exists())
                self.assertTrue((out / "u130.complete.json").exists())
            end = self.train(arm, 260, length)
            self.assertEqual(end["optimizer_updates"], dict(critic=5200, actor=0 if arm == "F" else 260,
                                                            editor=260, temperature=260, filter=4940))
            self.assertTrue((out / "u260.complete.json").exists())
            self.assertEqual(read(out / "evaluation.json")["updates"], 260)
            self.assertTrue(read(out / "vla-evaluation.json")["first_candidate_only"])
            self.assertEqual(read(out / "equal-budget.json")["eligible_steps"], 10400 // length * length)
            for k in (65, 130):
                result = read(out / f"dev-{k}.json")
                self.assertEqual(result["updates"], k)
                self.assertEqual(result["seed"], 7042)
                trials = result["tasks"][self.task.id]["trials"]
                self.assertEqual([x["init_id"] for x in trials], list(range(14, 20)))
            rows = list(map(json.loads, (out / "episodes.jsonl").read_text().splitlines()))
            self.assertEqual([x["update"] for row in rows for x in row["outer_updates"]], list(range(1, 261)))
            self.assertEqual(snapshot, (warm / "episodes.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()
