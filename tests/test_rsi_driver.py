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


def test_heldout_seeds_keep_paired_layout_ids(monkeypatch):
    from types import SimpleNamespace
    from expo_ft import libero_driver

    def evaluate(agent, tasks, n, seed, replan, split, *, sft_only):
        assert n == 2 and split == "test" and sft_only
        return {"tasks": {"bowl": {"trials": [
            {"init_id": layout, "success": (layout == 41)} for layout in (40, 41)
        ]}}}

    flags = SimpleNamespace(libero_eval_seeds=["142", "242"], libero_eval_episodes=2, replan_steps=5)
    tasks = [SimpleNamespace(id="bowl")]
    monkeypatch.setattr(libero_driver, "evaluate", evaluate)
    data = libero_driver.evaluate_heldout(None, tasks, flags, sft_only=True)
    results = data["tasks"]["bowl"]
    assert results["episodes"] == 4 and results["initial_states"] == 2 and results["successes"] == 2
    assert {(r["eval_seed"], r["init_id"]) for r in results["trials"]} == {
        (s, i) for s in (142, 242) for i in (40, 41)}
    flags.libero_eval_seeds = ["142", "142"]
    with pytest.raises(ValueError):
        libero_driver.evaluate_heldout(None, tasks, flags)
