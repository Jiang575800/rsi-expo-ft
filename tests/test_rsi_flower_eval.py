"""检查 Flower 的双相机、每块指令以及严格配对。"""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.libero_v4.flower_eval import menu_candidate, rollout, summarize


class Env:
    main_command = "close the drawer"
    max_episode_steps = 60

    def reset(self, init_id):
        self.actions = []
        self.image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        return {
            "image": self.image,
            "wrist_image": self.image + 20,
            "state": np.zeros(8),
        }

    def step(self, action):
        self.actions.append(float(action[0]))
        return {}, 1, True, False


def test_student_sees_raw_cameras_and_teacher_sees_upright_frames():
    env = Env()
    calls = []

    def guide(obs, main, *, episode_id, step, history):
        assert obs["image"][0, 0, 0] == 0 and main == env.main_command
        assert step == 0 and not history
        return "push the drawer"

    def predict(front, wrist, prompt):
        calls.append((front[0, 0, 0], wrist[0, 0, 0], prompt))
        return np.ones((10, 7))

    policy = SimpleNamespace(reset=lambda seed: calls.append(seed), predict=predict)
    trial = rollout(env, policy, 3, 42, guide)
    assert calls == [45, (9, 29, "push the drawer")]
    assert trial["success"] and trial["steps"] == 1
    assert trial["block_prompts"][0]["instruction"] == "push the drawer"


def test_main_replans_after_five_controls_even_with_ten_predictions():
    env = Env()
    obs = env.reset(0)

    def step(action):
        env.actions.append(round(float(action[0]), 1))
        return obs, 0, False, len(env.actions) == 7

    env.step = step
    policy = SimpleNamespace(
        reset=lambda seed: None,
        predict=lambda *_: np.tile(np.arange(10)[:, None] / 10, (1, 7)),
    )
    trial = rollout(env, policy, 0, 42, None)
    assert env.actions == [0.0, 0.1, 0.2, 0.3, 0.4, 0.0, 0.1]
    assert [b["step"] for b in trial["block_prompts"]] == [0, 5]
    assert all(
        not b["queried"] and b["instruction"] == env.main_command
        for b in trial["block_prompts"]
    )


def test_different_initial_observation_stops_before_teacher():
    def unavailable(*args, **kwargs):
        pytest.fail("初始画面不一致时不能请求教师")

    policy = SimpleNamespace(reset=lambda seed: None, predict=unavailable)
    with pytest.raises(ValueError, match="初态"):
        rollout(Env(), policy, 0, 42, unavailable, expected_initial="different")


def test_summary_checks_prompt_coverage_and_initial_states():
    def trial(i, guided):
        return {
            "init_id": i,
            "seed": 42 + i,
            "initial_hash": str(i),
            "steps": 1,
            "success": i < (4 if guided else 6),
            "command": "close drawer",
            "block_prompts": [
                {
                    "step": 0,
                    "queried": guided,
                    "instruction": "push" if guided else "close drawer",
                }
            ],
        }

    main = [trial(i, False) for i in range(10)]
    guided = [trial(i, True) for i in range(10)]
    result = summarize(main, guided)
    assert "main_blocks" not in result
    assert result["main_only"] == [4, 5] and result["guided_only"] == []
    assert result["repeats"] == 9 and result["teacher_calls"] == 10
    guided[0]["initial_hash"] = "changed"
    with pytest.raises(ValueError):
        summarize(main, guided)
    guided[0] = trial(0, True)
    guided[3]["block_prompts"] = []
    with pytest.raises(ValueError):
        summarize(main, guided)


def test_guided_main_counts_as_a_query_but_is_filtered_from_candidates():
    policy = SimpleNamespace(
        reset=lambda seed: None, predict=lambda *_: np.ones((5, 7))
    )
    main = [rollout(Env(), policy, i, 42, None) for i in range(10)]

    def guide(obs, command, *, episode_id, **kwargs):
        return "push the drawer" if episode_id.endswith("-9") else command

    guided = [rollout(Env(), policy, i, 42, guide) for i in range(10)]
    result = summarize(main, guided)
    assert (
        result["teacher_calls"],
        result["main_blocks"],
        result["unique"],
        result["repeats"],
    ) == (10, 9, 2, 8)
    assert menu_candidate(result, Env.main_command) == {
        "subtasks": [{"subtask_id": "STEP_001", "instruction": "push the drawer"}]
    }
    prompt = guided[0]["block_prompts"][0]
    prompt["queried"] = False
    with pytest.raises(ValueError):
        summarize(main, guided)
    prompt.update(queried=True, instruction="MAIN")
    with pytest.raises(ValueError):
        summarize(main, guided)
