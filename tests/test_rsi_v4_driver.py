from types import SimpleNamespace

import numpy as np
import pytest

from expo_ft.env.libero_pro_adapter import episode_step_limit
from expo_ft.libero_driver import collect_episode, settle_v4_episode


def test_teacher_training_rejects_direct_entry_without_menu_approval(tmp_path, monkeypatch):
    import sys
    from expo_ft import libero_driver as driver

    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace())
    monkeypatch.delenv("RSI_V4_MENU_APPROVAL", raising=False)
    flags = SimpleNamespace(libero_experiment_v4=True, libero_eval_only=False, checkpoint_buffer=False,
                            config=SimpleNamespace(td_candidate_mode="filtered_seed"),
                            decision_enabled=True, hindsight_enabled=True)
    task = SimpleNamespace(main_command="close the top drawer of the cabinet")
    with pytest.raises(ValueError, match="确认"):
        driver.run_training(flags, [task], None, None, None, None, tmp_path, 0)
    assert not list(tmp_path.iterdir())


def test_six_gpu_v4_requires_the_both_arm_and_its_batch_sizes():
    from expo_ft.libero_driver import validate_v4_run

    task = SimpleNamespace(config=SimpleNamespace(
        train_suite="libero_90", test_suite="libero_90", train_init_ids=list(range(14)),
        test_init_ids=list(range(20, 50)), demo_ids=list(range(30)), fsdp_devices=6,
        train_max_episode_steps=60, eval_max_episode_steps=60,
    ))
    flags = SimpleNamespace(
        fsdp_devices=6, decision_enabled=True, hindsight_enabled=True, libero_sft_only=False,
        libero_eval_only=False, libero_eval_episodes=30, batch_size=66, sub_batch_size=18, utd_ratio=20,
        num_data=30, lambda_sub=1.0, max_steps=10000, update_type="episode", num_updates=0,
        num_batch=1, step_interval=40, libero_update_budget=0, warmup_complete_episodes=10,
        timeout_target="terminal_zero",
        config=SimpleNamespace(pi05_lora=True, pi05_actor_warmup_steps=0, n_edit_samples=8),
    )
    validate_v4_run(flags, [task])
    flags.batch_size = 65
    with pytest.raises(ValueError, match="66"):
        validate_v4_run(flags, [task])
    flags.batch_size = 66
    flags.hindsight_enabled = False
    with pytest.raises(ValueError, match="双开"):
        validate_v4_run(flags, [task])


def test_split_time_limits_and_legacy_fallback():
    task = SimpleNamespace(train_max_episode_steps=60, eval_max_episode_steps=400)
    assert episode_step_limit(task, "train") == 60
    assert episode_step_limit(task, "test") == 400
    assert episode_step_limit(SimpleNamespace(max_episode_steps=520), "test") == 520
    with pytest.raises(ValueError):
        episode_step_limit(SimpleNamespace(train_max_episode_steps=0), "train")


@pytest.mark.parametrize("success,limit,budget,cause,mask,complete", [
    (False, 5, 5, "task_timeout", 0, True),
    (True, 5, 5, "success", 0, True),
    (False, 6, 5, "budget_cut", 1, False),
])
def test_terminal_zero_and_global_budget(success, limit, budget, cause, mask, complete):
    class Env:
        main_command = "turn on the stove"

        def reset(self):
            self.t = 0
            return {}

        def step(self, action):
            self.t += 1
            ended = self.t == limit
            return {}, float(ended and success), ended and success, ended and not success

    rows = []
    info = collect_episode(Env(), lambda _: np.ones((5, 7)), 5, budget, "ep", rows.append,
                           timeout_target="terminal_zero")
    assert info["end_reason"] == cause and info["complete"] == complete
    assert rows[-1]["masks"] == mask and rows[-1]["dones"]
    assert rows[-1]["rewards"] == int(success)
    assert rows[-1]["end_reason"] == cause
    assert (rows[-1]["terminated"], rows[-1]["truncated"]) == (cause == "success", cause == "task_timeout")
    assert all(not row["dones"] and row["masks"] == 1 for row in rows[:-1])


@pytest.mark.parametrize("terminal_step,budget,call_steps", [
    (60, 60, [10, 20, 30, 40, 50]),
    (10, 60, []),
    (60, 20, [10]),
])
def test_short_rollout_teacher_runs_every_two_blocks_before_episode_end(terminal_step, budget, call_steps):
    class Env:
        main_command = "close drawer"

        def reset(self):
            self.step_count = 0
            return {}

        def step(self, action):
            self.step_count += 1
            return {}, 0.0, False, self.step_count == terminal_step

    calls = []

    def decide(obs, main, previous, menu, *, episode_id, step):
        calls.append(step)
        return "MAIN"

    info = collect_episode(Env(), lambda _: np.zeros((5, 7)), 5, budget, "ep", lambda _: None,
                           decide=decide, decision_interval_blocks=2)
    assert calls == call_steps
    assert [decision["step"] for decision in info["decisions"]] == call_steps


def test_settlement_survives_resume_and_does_not_charge_warmup_or_partial():
    import json

    state = dict(completed_episodes=0, warmup_steps=0, online_successes=0,
                 eligible_steps=0, update_remainder=0, budget_cut_steps=0)
    for i in range(10):
        assert settle_v4_episode(state, dict(complete=True, steps=60, success=i==0), 10, 40) == 0
    state = json.loads(json.dumps(state))
    assert settle_v4_episode(state, dict(complete=True, steps=39, success=True), 10, 40) == 0
    assert settle_v4_episode(state, dict(complete=True, steps=1, success=False), 10, 40) == 1
    assert settle_v4_episode(state, dict(complete=True, steps=203, success=False), 10, 40) == 5
    assert settle_v4_episode(state, dict(complete=True, steps=180, success=False), 10, 40) == 4
    assert settle_v4_episode(state, dict(complete=False, steps=38, success=False), 10, 40) == 0
    assert state == dict(completed_episodes=14, warmup_steps=600, online_successes=2,
                         eligible_steps=423, update_remainder=23, budget_cut_steps=38)


def test_sft_only_driver_uses_train_split_only_for_v4(monkeypatch, tmp_path):
    import sys
    from expo_ft import libero_driver as driver

    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace())
    observed = []

    def evaluate(agent, tasks, episodes, seed, replan, split, *, sft_only):
        assert sft_only is True
        observed.append((episodes, split))
        return {}

    monkeypatch.setattr(driver, "evaluate", evaluate)
    agent = SimpleNamespace(_infer_cache={})
    for version, episodes in ((3, 30), (4, 10)):
        flags = SimpleNamespace(libero_experiment_v4=version == 4, libero_sft_only=True,
                                checkpoint_buffer=False, config=SimpleNamespace(td_candidate_mode="filtered_seed"),
                                libero_eval_episodes=episodes, seed=42, replan_steps=5)
        driver.run_training(flags, [], agent, None, None, None, tmp_path, 0)
    assert observed == [(30, "test"), (10, "train")]


def test_guided_sft_pairs_ten_frozen_rollouts_and_records_every_prompt(tmp_path, monkeypatch):
    import json

    from expo_ft import libero_driver, subtasks
    from expo_ft.env import libero_pro_adapter

    pytest.importorskip("jax")
    flags = SimpleNamespace(libero_experiment_v4=True, libero_sft_only=True, checkpoint_buffer=False,
                            config=SimpleNamespace(td_candidate_mode="filtered_seed"),
                            libero_eval_episodes=10, seed=42, replan_steps=5)
    first = "close the top drawer of the cabinet"
    second = "put the black bowl on top of the cabinet"
    task = SimpleNamespace(id="drawer", main_command=first + " and put the black bowl on top of it", config=SimpleNamespace(
        train_suite="libero_90", train_init_ids=list(range(14)), train_max_episode_steps=50))
    events, prompts, keys = [], [], []

    class Env:
        main_command = task.main_command

        def __init__(self, config, *, seed, split):
            assert (seed, split) == (42, "train")

        def reset(self, init_id):
            self.t = 0
            self.init_id = init_id
            return self.observe()

        def observe(self):
            image = np.full((2, 2, 3), self.t, np.uint8)
            return {"image": image, "wrist_image": image, "state": np.full(8, self.init_id)}

        def step(self, action):
            self.t += 1
            return self.observe(), 0., False, self.t == 50

        def close(self):
            pass

    class Agent:
        _infer_cache = {}

        def replace(self, *, rng):
            keys.append(rng.tolist())
            return self

        def sample_actions(self, obs, *, only_base_actions):
            assert only_base_actions
            prompts.append(obs["prompt"])
            return np.zeros((10, 7)), self, {}

    def respond(operation, content, schema):
        assert operation == "guide"
        events.append(json.loads(content[1]["text"])["step"])
        return {"instruction": first if events[-1] < 25 else second}

    teacher = subtasks.Teacher(tmp_path, request=respond)
    monkeypatch.setattr(subtasks, "Teacher", lambda **kwargs: teacher)
    monkeypatch.setattr(libero_pro_adapter, "LiberoProEnv", Env)
    for enabled in (False, True):
        flags.libero_sft_guided = enabled
        out = tmp_path / str(enabled)
        libero_driver.run_training(flags, [task], Agent(), None, None, None, out, 0)
        data = json.loads((out / "sft-evaluation.json").read_text())
        assert data["teacher_calls"] == (100 if enabled else 0)
        assert [t["init_id"] for t in data["tasks"]["drawer"]["trials"]] == list(range(10))
    assert keys[:10] == keys[10:]
    assert events == list(range(0, 50, 5)) * 10
    assert prompts == [task.main_command] * 100 + ([first] * 5 + [second] * 5) * 10
    assert [b["instruction"] for t in data["tasks"]["drawer"]["trials"] for b in t["block_prompts"]] == prompts[100:]


@pytest.mark.parametrize("tail_steps", [0, 14], ids=["evaluate-next", "rollout-next"])
def test_real_host_loop_warmup_cache_optimizer_and_committed_recovery(tmp_path, monkeypatch, tail_steps):
    """运行宿主入口，以确定性控制器和模型替身检查实际结算与检查点。"""
    import json

    jax = pytest.importorskip("jax")
    import expo_ft.libero_driver as driver
    from expo_ft.env import libero_pro_adapter

    task = SimpleNamespace(id="drawer", main_command="close drawer", config=SimpleNamespace())
    manifest = tmp_path / "task.json"
    manifest.write_text("{}")
    flags = SimpleNamespace(
        libero_experiment_v4=True, libero_manifest=manifest, seed=42,
        config=SimpleNamespace(td_candidate_mode="filtered_seed", pi05_lora=True,
                               pi05_weight_loader_path="lora", pi05_config_name="test"),
        warmup_complete_episodes=10, timeout_target="terminal_zero", replan_steps=5,
        decision_enabled=False, hindsight_enabled=False, lambda_sub=1.0, batch_size=65,
        utd_ratio=20, sub_batch_size=15, num_batch=1, update_type="episode", num_updates=0,
        step_interval=40, libero_eval_only=False, libero_eval_episodes=30, max_steps=213 + tail_steps,
        checkpoint_buffer=False, checkpoint_model=True, checkpoint_interval=5200,
    )
    manager = SimpleNamespace(wait_until_finished=lambda: None)

    class Env:
        main_command = task.main_command
        last_init_id = 0

        def __init__(self, config, *, seed, split):
            self.length = 5 if seed < flags.seed + 10 else 163
            self.success = seed == flags.seed
            self.t = 0

        def reset(self):
            return {}

        def step(self, action):
            self.t += 1
            done = self.t == self.length
            return {}, float(done and self.success), done and self.success, done and not self.success

        def close(self):
            pass

    class Agent:
        rng = jax.random.PRNGKey(42)
        actor = SimpleNamespace(replicated_sharding=None)

        def __init__(self):
            self.refreshes = 0
            self._infer_cache = None
            for name in ("critic", "actor_train_state", "edit_actor", "temp", "filter_critic"):
                setattr(self, name, SimpleNamespace(step=0))

        def replace(self, **changes):
            import copy
            result = copy.copy(self)
            for k, v in changes.items():
                setattr(result, k, v)
            return result

        def cache_infer_params(self):
            return self.replace(_infer_cache=np.asarray([self.critic.step], np.int32), refreshes=self.refreshes + 1)

        def sample_actions(self, obs):
            assert self._infer_cache == self.critic.step
            return np.zeros((5, 7)), self, {}

        def update(self, agent, batch, utd, main, *, refresh_infer_cache):
            assert self._infer_cache is None and not refresh_infer_cache
            assert len(main['actions']) == 65
            self.critic.step += utd
            self.filter_critic.step += utd - 1
            self.actor_train_state.step += 1
            self.temp.step += 1
            self.edit_actor.step += 1
            return self, dict(td_denoised_trajectories=1300, filter_skipped_updates=1, filter_valid_rows=1120,
                              filter_critic_loss=0.1, filter_critic_grad_norm=0.2)

    def evaluate(agent, *args, **kwargs):
        assert agent._infer_cache == agent.critic.step
        return dict(refreshes=agent.refreshes, final_q_steps=agent.critic.step)

    processor = SimpleNamespace(on_episode_start=lambda: None, on_episode_done=lambda _: None,
        insert_transition=lambda _: None, next_batch=lambda rng: (
            {"actions": np.zeros((1300, 7))}, {"actions": np.ones((65, 10, 7))}, rng))
    processor.replay_buffer = SimpleNamespace(
        v4_draw_counts=dict(online_positive_q_draws=21),
        v4_pool_counts=lambda: dict(demo_bc_eligible_starts=1000, online_bc_eligible_starts=5))
    monkeypatch.setattr(driver, "evaluate", evaluate)
    monkeypatch.setattr(libero_pro_adapter, "LiberoProEnv", Env)
    saved = {}

    def save(_, agent, step):
        import copy
        assert agent._infer_cache is None
        saved[step] = copy.deepcopy(agent)

    driver.run_training(flags, [task], Agent(), processor, manager, save, tmp_path, 0)
    summary = json.loads((tmp_path / "training-summary.json").read_text())
    rows = [json.loads(s) for s in (tmp_path / "episodes.jsonl").read_text().splitlines()]
    assert [r["updates"] for r in rows] == [0] * 10 + [4] + ([4] if tail_steps else [])
    assert [r["end_reason"] for r in rows] == ["success"] + ["task_timeout"] * 10 + (["budget_cut"] if tail_steps else [])
    assert (summary["update_remainder"], summary["warmup_steps"], summary["budget_cut_steps"]) == (3, 50, tail_steps)
    assert summary["optimizer_updates"] == dict(critic=80, actor=4, editor=4, temperature=4, filter=76)
    assert summary["filter_skipped_updates"] == 4 and summary["td_denoised_trajectories"] == 5200
    assert [r["performance"]["infer_cache_refreshes"] for r in rows] == [1] + [0] * 10 + ([1] if tail_steps else [])
    assert json.loads((tmp_path / "evaluation.json").read_text()) == {"refreshes": 2, "final_q_steps": 80}

    driver.run_training(flags, [task], saved[50], processor, manager, save, tmp_path, 50)
    resumed = json.loads((tmp_path / "training-summary.json").read_text())
    perf = summary.pop("performance")
    resumed_perf = resumed.pop("performance")
    assert resumed == summary
    assert perf["infer_cache_refreshes"] == 2 and perf["infer_cache_logical_bytes"] == 8
    assert resumed_perf["infer_cache_refreshes"] == 3  # 恢复的参数需要一次额外的首次刷新
    assert perf["outer_update_seconds"] >= 0
    assert rows[10]["outer_updates"][0]["filter_grad_norm"] == 0.2
    assert summary["draw_counts"] == {"online_positive_q_draws": 84}

    # 模拟首个已提交模型之前中断：保留已付费回执和旧尝试数据，以原 SFT 重建。
    flags.resume = True
    buffers = tmp_path / "checkpoints" / "buffers"
    buffers.mkdir(parents=True)
    (buffers / "000000000001.pkl").write_bytes(b"uncommitted rollout")
    teacher = tmp_path / "teacher" / "receipt.json"
    teacher.parent.mkdir(exist_ok=True)
    teacher.write_text('{"paid":true}')
    driver.run_training(flags, [task], Agent(), processor, manager, save, tmp_path, 0)
    fresh = json.loads((tmp_path / "training-summary.json").read_text())
    fresh.pop("performance")
    assert fresh == summary
    assert teacher.read_text() == '{"paid":true}'
    assert list((tmp_path / "uncommitted").glob("*/buffers/000000000001.pkl"))
    fresh_rows = [json.loads(s) for s in (tmp_path / "episodes.jsonl").read_text().splitlines()]
    assert len(fresh_rows) == len(rows) and fresh_rows[0]["episode"] != rows[0]["episode"]
    assert not buffers.exists()  # 该测试的处理器关闭回放落盘


def test_pi05_rollout_reuses_preplaced_inference_weights(monkeypatch):
    jax = pytest.importorskip("jax")
    pytest.importorskip("openpi")
    from test_rsi_actor import actor_batch, learner

    agent = learner(min(4, len(jax.devices())))
    actor = agent.actor
    actor.train_config.policy_metadata = {}
    train_state = jax.device_put(agent.actor_train_state, actor.replicated_sharding)
    cached = actor.inference_state(train_state)
    assert all(weight.devices() == {jax.devices()[0]} for weight in jax.tree.leaves(cached.params))
    inputs = actor_batch(1, 0., 2)
    rng = jax.random.PRNGKey(18)
    expected, _ = actor.sample_actions(inputs, train_state, rng)
    device_put = jax.device_put

    def put(value, *args, **kwargs):
        assert value is not cached.params, "Rollout submitted the cached actor weights for placement again"
        return device_put(value, *args, **kwargs)

    monkeypatch.setattr(jax, "device_put", put)
    for _ in range(2):
        actual, _ = actor.sample_actions(inputs, cached, rng)
        np.testing.assert_array_equal(actual, expected)


def test_sampled_terminal_targets_eligible_windows_and_sampling_counts(monkeypatch):
    """调用实际样本打包代码，用固定抽样索引检查五步边界与来源计数。"""
    pytest.importorskip("jax")
    pytest.importorskip("openpi")
    import jax
    import expo_ft.agents  # 与 train_pi_robo 的初始化顺序一致
    from expo_ft.data.replay_buffer import PiReplayBuffer

    cameras = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    cfg = SimpleNamespace(model=SimpleNamespace(action_dim=7, action_horizon=10, max_token_len=2),
                          data=SimpleNamespace(create=lambda *args: None), assets_dirs=())

    def transform(raw):
        return dict(state=raw["state"], actions=raw["actions"],
                    image={c: np.full((2, 2, 3), 3, np.uint8) for c in cameras},
                    image_mask={c: True for c in cameras}, tokenized_prompt=np.zeros(2),
                    tokenized_prompt_mask=np.ones(2, bool))

    monkeypatch.setattr(PiReplayBuffer, "_build_transform_pipeline",
                        lambda self: (transform, lambda x: x))
    buf = PiReplayBuffer(np.zeros(7), 40, cfg, resize_size=2, replan_steps=5)
    for i in range(26):
        if i == 5:
            buf.enable_v4_audit()
        buf.insert(dict(observations={"state": np.zeros(7)},
                        actions=np.zeros(7), masks=float(i not in (4, 9, 14)),
                        rewards=float(i in (4, 14)), dones=i in (4, 9, 14, 19),
                        is_success=i < 5 or 10 <= i < 15))
    assert buf.v4_pool_counts() == dict(demo_bc_eligible_starts=5, online_bc_eligible_starts=5)
    indices = np.array([0, 1, 5, 6, 10, 11, 15, 16, 20])
    monkeypatch.setattr(jax.random, "randint", lambda *a, **k: indices)
    batch = buf.sample_jax(len(indices))
    np.testing.assert_array_equal(batch["valids"], [1, 0, 1, 0, 1, 0, 0, 0, 1])
    targets = np.asarray(batch["rewards"]) + 1000 * np.asarray(batch["masks"])
    assert targets[2] == 0 and targets[4] > 0 and targets[0] > 0 and targets[-1] == 1000
    assert buf.v4_draw_counts == dict(demo_positive_q_draws=1, online_positive_q_draws=1,
                                      online_zero_terminal_q_draws=1)
