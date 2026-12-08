import numpy as np
import pytest

from expo_ft.libero_driver import collect_episode, encode_aux_batch


class TableEnv:
    main_command = "move both cups"

    def __init__(self, end):
        self.end = end
        self.t = 0

    def observation(self):
        return {
            "state": np.full(8, self.t),
            "image": np.ones((2, 2, 3), dtype=np.uint8),
            "wrist_image": np.ones((2, 2, 3), dtype=np.uint8),
        }

    def reset(self):
        return self.observation()

    def step(self, action):
        assert self.t < self.end
        assert np.max(action) == 1
        self.t += 1
        return self.observation(), float(self.t == self.end), self.t == self.end, False


@pytest.mark.parametrize(
    "decision,hindsight", [(False, False), (True, False), (False, True), (True, True)]
)
def test_switches_preserve_main_replay_and_terminal_observation(decision, hindsight):
    env = TableEnv(53)
    prompts, decisions, rows, archived = [], [], [], []

    def sample(obs):
        prompts.append(obs.pop("prompt"))
        obs["actions"] = "inference placeholder"
        return np.full((10, 7), 2.0)

    def select(obs, main, previous, menu, **kw):
        decisions.append((int(obs["state"][0]), previous))
        return "CUP" if len(decisions) == 1 else "MAIN"

    class Recording:
        def begin(self, ident, initial):
            assert initial["state"][0] == 0
            return self

        def append(self, action, obs, reward, done, mask, active_id, block_id):
            archived.append((active_id, obs["state"][0], action.copy()))

        def seal(self):
            assert archived[-1][1] == 53

        def save_partial(self):
            pytest.fail("unexpected partial")

    result = collect_episode(
        env,
        sample,
        5,
        80,
        "ep0",
        rows.append,
        menu={"MAIN": env.main_command, "CUP": "place cup"},
        decide=select if decision else None,
        archive=Recording() if hindsight else None,
    )
    assert result["success"] and result["steps"] == 53
    assert decisions == ([(25, "MAIN"), (50, "CUP")] if decision else [])
    assert prompts == [env.main_command] * 5 + (
        ["place cup"] if decision else [env.main_command]
    ) * 5 + [env.main_command]
    assert all(
        row["observations"]["prompt"] == env.main_command and "actions" not in row["observations"]
        for row in rows
    )
    assert len(rows) == 53 and rows[-1]["masks"] == 0 and rows[-1]["rewards"] == 1
    assert len(archived) == (53 if hindsight else 0)


def test_guidance_uses_only_observed_blocks_and_resets_history_each_episode():
    prompts, calls, rows = [], [], []

    def guide(obs, main, *, episode_id, step, history):
        calls.append((episode_id, step, int(obs["state"][0]),
                      [(int(row["observation"]["state"][0]), row["instruction"]) for row in history]))
        return "reach for the cup" if step == 0 else "lift the cup"

    def sample(obs):
        prompts.append(obs["prompt"])
        return np.ones((5, 7))

    for episode, end in (("a", 8), ("b", 5)):
        result = collect_episode(TableEnv(end), sample, 5, 10, episode, rows.append, guide=guide)
        assert result["success"]
        assert [b["instruction"] for b in result["block_prompts"]] == prompts[-len(result["block_prompts"]):]
    assert calls == [("a", 0, 0, []), ("a", 5, 5, [(0, "reach for the cup")]), ("b", 0, 0, [])]
    assert prompts == ["reach for the cup", "lift the cup", "reach for the cup"]
    assert all(row["observations"]["prompt"] == "move both cups" for row in rows)


@pytest.mark.parametrize("interval", [1, 2, 5])
def test_first_block_selection_is_held_until_refresh_and_can_return_to_main(interval):
    prompts, calls = [], []

    def decide(obs, main, previous, menu, *, step, episode_id):
        calls.append((step, previous))
        return "CUP" if not step else "MAIN"

    def sample(obs):
        prompts.append(obs["prompt"])
        return np.ones((5, 7))

    env = TableEnv(5 * interval + 1)
    result = collect_episode(env, sample, 5, 100, "ep", lambda _: None,
                             menu={"MAIN": env.main_command, "CUP": "lift cup"}, decide=decide,
                             decision_interval_blocks=interval, decide_on_reset=True)
    assert calls == [(0, "MAIN"), (interval * 5, "CUP")]
    assert prompts == ["lift cup"] * interval + [env.main_command]
    assert [block["instruction"] for block in result["block_prompts"]] == prompts
    assert [block["queried"] for block in result["block_prompts"]] == [True] + [False] * (interval - 1) + [True]


def test_sub_batch_keeps_actual_actions_and_uses_training_transforms_once():
    real = np.arange(70, dtype="float32").reshape(10, 7)
    s = {
        "state": np.zeros(8),
        "prompt": "place cup",
        "actions": real,
        "image": np.ones((4, 4, 3), dtype=np.uint8),
    }
    calls = []

    def inputs(sample):
        calls.append(sample["prompt"])
        return {
            **sample,
            "actions": sample["actions"] * 2,
            "image": {"base_0_rgb": sample["image"]},
            "image_mask": {"base_0_rgb": True},
            "tokenized_prompt": np.array([2]),
            "tokenized_prompt_mask": np.array([True]),
        }

    batch = encode_aux_batch([s], inputs, lambda data: data, 7)
    assert calls == ["place cup"]
    np.testing.assert_array_equal(batch["full_actions"][0], 2 * real)
    assert batch["image"]["base_0_rgb"].dtype == np.float32


def test_manifest_joins_tasks_and_rejects_ambiguous_task_identity(tmp_path):
    import json
    from expo_ft.libero_driver import read_tasks

    common = {"train_suite": "x", "test_suite": "y", "test_init_ids": [2, 3]}
    rows = [
        {"id": "first", "task_id": 0, "main_command": "move cup", "demo_path": "cup.h5"},
        {"id": "second", "task_id": 1, "main_command": "move pot", "demo_path": "pot.h5"},
    ]
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"tasks": rows}))
    tasks = read_tasks(path, common)
    assert [t.id for t in tasks] == ["first", "second"]
    assert tasks[1].demo_path == tmp_path / "pot.h5" and tasks[1].config.train_suite == "x"
    path.write_text(json.dumps({"tasks": rows + rows[:1]}))
    with pytest.raises(ValueError, match="Duplicate"):
        read_tasks(path, common)


@pytest.mark.parametrize("override,error", [
    ({}, None),
    ({"sub_batch_size": 12}, "16"),
    ({"lambda_sub": 0}, "辅助损失"),
    ({"lambda_sub": float("nan")}, "辅助损失"),
    ({"hindsight_enabled": False, "lambda_sub": 0}, None),
])
def test_v3_direct_training_entrypoint_validates_auxiliary_supervision(override, error):
    from types import SimpleNamespace

    from expo_ft.libero_driver import validate_v3_run

    values = dict(libero_eval_episodes=30, libero_sft_only=False, libero_eval_only=False,
                  num_data=30, update_type="episode", num_updates=4, num_batch=1,
                  libero_update_budget=0, batch_size=64, utd_ratio=20, sub_batch_size=16,
                  hindsight_enabled=True, lambda_sub=1, max_steps=10000,
                  config=SimpleNamespace(pi05_lora=True, pi05_actor_warmup_steps=0, n_edit_samples=8))
    flags = SimpleNamespace(**(values | override))
    task = SimpleNamespace(config=SimpleNamespace(train_init_ids=[0], test_init_ids=list(range(20, 50)),
                                                  train_suite="libero_90", test_suite="libero_90",
                                                  demo_ids=list(range(30))))
    if error:
        with pytest.raises(ValueError, match=error):
            validate_v3_run(flags, [task])
    else:
        validate_v3_run(flags, [task])


def test_v3_updates_after_each_complete_episode_and_keeps_full_main_batch(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import expo_ft.libero_driver as driver
    from expo_ft.env import libero_pro_adapter
    import expo_ft.subtasks as subtasks

    jax = pytest.importorskip("jax")
    pytest.importorskip("openpi")
    pytest.importorskip("expo_ft.agents")
    manifest = tmp_path / "task.json"
    manifest.write_text('{}')
    task = SimpleNamespace(id="cups", main_command=TableEnv.main_command, config=None)
    flags = SimpleNamespace(
        libero_experiment_v3=True, libero_manifest=manifest, seed=42,
        config=SimpleNamespace(pi05_weight_loader_path="test-lora", pi05_config_name="test"),
        replan_steps=5, decision_enabled=False, hindsight_enabled=True, lambda_sub=1.0,
        batch_size=64, utd_ratio=20, sub_batch_size=16, num_batch=1, update_type="episode",
        num_updates=4, step_interval=1, libero_eval_only=False, libero_eval_episodes=30,
        max_steps=120, checkpoint_buffer=False, checkpoint_model=False,
    )
    rows, observed, evaluations, callbacks = [], [], [], []
    critic = {"actions": np.zeros((20 * 64, 7))}
    main = {"actions": np.ones((64, 10, 7))}
    expected_sub = {"full_actions": np.ones((16, 10, 7))}

    class Env(TableEnv):
        def __init__(self, config, **kwargs):
            super().__init__(55)
            self.time_limit = kwargs["seed"] == flags.seed + 1

        def step(self, action):
            obs, reward, terminated, truncated = super().step(action)
            if self.time_limit and terminated:
                return obs, 0.0, False, True
            return obs, reward, terminated, truncated

        def close(self):
            pass

    class Archive:
        window_count = 0

        def __init__(self, *args, **kwargs):
            pass

        def begin(self, *args):
            return SimpleNamespace(append=lambda *a: None, seal=lambda: None, save_partial=lambda: None)

        def publish(self, teacher, completed):
            callbacks.append(("publish", len(rows)))
            self.window_count = 10 if len(completed) > 1 else 0
            return {"version": str(len(completed))}

        def sample(self, count, rng):
            return [None] * count

    class Agent:
        rng = jax.random.PRNGKey(42)
        actor = SimpleNamespace(replicated_sharding=None, input_transforms=None, input_model_transforms=None)
        action_dim = 7
        action_horizon = 10

        def __init__(self):
            self.critic = SimpleNamespace(step=0)
            self.actor_train_state = SimpleNamespace(step=0)
            self.edit_actor = SimpleNamespace(step=0)
            self.temp = SimpleNamespace(step=0)

        def replace(self, **changes):
            return self

        def sample_actions(self, obs):
            return np.ones((10, 7)), self, {}

        def update(self, agent, batch, utd, actor_batch, *, sub_actor_batch=None, lambda_sub=0.0):
            assert batch is critic and utd == 20 and actor_batch is main
            assert sub_actor_batch is None or sub_actor_batch is expected_sub
            assert callbacks[-2:] == [("terminal", len(rows), len(rows) == 55), ("publish", len(rows))]
            observed.append((len(rows), lambda_sub, sub_actor_batch is not None))
            self.critic.step += utd
            self.actor_train_state.step += 1
            self.edit_actor.step += 1
            self.temp.step += 1
            return self, {"actor_loss": 0.0}

    monkeypatch.setattr(libero_pro_adapter, "LiberoProEnv", Env)
    monkeypatch.setattr(subtasks, "EpisodeArchive", Archive)
    monkeypatch.setattr(subtasks, "Teacher", lambda **kw: SimpleNamespace(
        build_menu=lambda command: {"MAIN": command, "CUP": "move cup"},
    ))
    def evaluate(agent, tasks, count, seed, replan_steps, split, **kwargs):
        evaluations.append((count, split))
        return {}

    monkeypatch.setattr(driver, "evaluate", evaluate)
    monkeypatch.setattr(driver, "encode_aux_batch", lambda raw, *a: expected_sub if len(raw) == 16 else None)
    processor = SimpleNamespace(on_episode_start=lambda: None, insert_transition=rows.append,
                                on_episode_done=lambda success: callbacks.append(("terminal", len(rows), success)),
                                next_batch=lambda rng: (critic, main, rng))
    driver.run_training(flags, [task], Agent(), processor, None, None, tmp_path, 0)
    assert observed == [(55, 0.0, False)] * 4 + [(110, 1.0, True)] * 4
    assert callbacks[-1] == ("terminal", 120, False)
    episodes = [json.loads(line) for line in (tmp_path / "episodes.jsonl").read_text().splitlines()]
    assert [(ep["complete"], ep["success"], ep["updates"]) for ep in episodes] == [
        (True, True, 4), (True, False, 8), (False, False, 8),
    ]
    assert evaluations == [(30, "test")]
    assert {row["observations"]["prompt"] for row in rows} == {task.main_command}
    summary = json.loads((tmp_path / "training-summary.json").read_text())
    assert (summary["completed_episodes"], summary["updates"]) == (2, 8)
    assert summary["env_steps_per_outer_update"] == 120 / 8
    assert summary["optimizer_updates"] == {"critic": 160, "actor": 8, "editor": 8, "temperature": 8}
    assert (summary["used_critic_samples"], summary["used_main_windows"], summary["used_aux_windows"]) == (10240, 512, 64)


def test_v3_archive_retries_invalid_slices_and_uses_actions_before_evidence(tmp_path):
    from types import SimpleNamespace

    from expo_ft.subtasks import EpisodeArchive

    main = TableEnv.main_command
    archive = EpisodeArchive(tmp_path, main, {"MAIN": main, "CUP": "move cup"},
                             horizon=10, frame_stride=5, require_trainable=True)
    env = TableEnv(20)
    writer = archive.begin(1, env.observation())
    for step in range(20):
        obs, reward, done, truncated = env.step(np.ones(7))
        writer.append(np.full(7, step / 20), obs, reward, done, not done, "MAIN", step // 5)
    writer.seal()
    event = {"subtask_id": "CUP", "start_frame": -1, "evidence_frame": 3}
    teacher = SimpleNamespace(model="fixture", annotate=lambda *a: {"events": [event]})
    assert archive.publish(teacher, [1])["pending"] == [1]
    event["start_frame"] = 2  # Only five actions before the evidence observation.
    assert archive.publish(teacher, [1])["pending"] == [1]
    event["start_frame"] = 1  # Controls 5 through 14 are the complete 10-action window.
    assert archive.publish(teacher, [1])["windows"] == 1
    sample, = archive.sample(1, np.random.default_rng(42))
    assert sample["state"][0] == 5 and sample["prompt"] == "move cup"
    np.testing.assert_allclose(sample["actions"][:, 0], np.arange(5, 15) / 20)


def test_v3_archive_propagates_transport_failure(tmp_path):
    from types import SimpleNamespace

    from expo_ft.subtasks import EpisodeArchive

    main = TableEnv.main_command
    archive = EpisodeArchive(tmp_path, main, {"MAIN": main, "CUP": "move cup"},
                             horizon=10, frame_stride=5, require_trainable=True)
    env = TableEnv(10)
    writer = archive.begin(1, env.observation())
    for step in range(10):
        obs, reward, done, _ = env.step(np.ones(7))
        writer.append(np.ones(7), obs, reward, done, not done, "MAIN", step // 5)
    writer.seal()

    def lost_link(*args):
        raise ConnectionError("teacher link lost")

    with pytest.raises(ConnectionError, match="teacher link lost"):
        archive.publish(SimpleNamespace(model="fixture", annotate=lost_link), [1])


@pytest.mark.parametrize("suite,expected", [("libero_90", [0, 0]), ("libero_90_swap", [0, 1])])
@pytest.mark.parametrize("sft_only", [False, True])
def test_evaluation_environment_reset_history(suite, expected, sft_only):
    from types import SimpleNamespace
    from expo_ft.libero_driver import evaluate

    pytest.importorskip("jax")
    seen, closed = [], []

    class HistoryEnv:
        main_command = "put the black bowl on the plate"

        def __init__(self, config, **kwargs):
            self.resets = 0

        def reset(self, init_id):
            # LIBERO-90 的重复 reset 能改变相机背景，即使机器人处在同一初态。
            image = np.full((2, 2, 3), self.resets, np.uint8)
            self.resets += 1
            return {"image": image, "wrist_image": image, "state": np.zeros(8)}

        def step(self, action):
            return {}, 1., True, False

        def close(self):
            closed.append(self.resets)

    class Agent:
        def replace(self, **values):
            return self

        def sample_actions(self, obs, *, only_base_actions):
            seen.append(int(obs["image"][0, 0, 0]))
            return np.zeros((1, 7)), self, {}

    cfg = SimpleNamespace(test_suite=suite, test_init_ids=[14, 15], max_episode_steps=1)
    task = SimpleNamespace(id="bowl", main_command=HistoryEnv.main_command, config=cfg)
    result = evaluate(Agent(), [task], 2, 42, 1, "test", sft_only=sft_only, env_factory=HistoryEnv)
    assert seen == expected
    assert closed == ([1, 1] if suite == "libero_90" else [2])
    assert [r["init_id"] for r in result["tasks"]["bowl"]["trials"]] == [14, 15]
