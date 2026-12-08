"""动态教师的视觉上下文、单条指令和付费回执。"""

import json

import numpy as np
import pytest

from expo_ft.subtasks.budget import Budget
from expo_ft.subtasks.teacher import ASTRA_62_MODEL, Teacher, _panel


MAIN = "close the top drawer of the cabinet"
MOVE = "move the gripper to the top drawer handle"


def observation(step):
    return {"image": np.full((2, 2, 3), step, np.uint8),
            "wrist_image": np.full((2, 2, 3), step + 1, np.uint8),
            "state": np.full(8, step, np.float32)}


def test_guide_sends_full_timeline_and_bounded_ordered_visual_history(tmp_path):
    times = [0, 5, 10, 15, 20]
    history = [dict(step=s, observation=observation(s), instruction=MOVE) for s in times]

    def respond(operation, content, schema):
        assert operation == "guide"
        assert schema["required"] == ["instruction"] and schema["additionalProperties"] is False
        context = json.loads(content[1]["text"])
        assert context["main"] == MAIN and context["step"] == 25 and context["episode_id"] == "trial"
        assert context["history"] == [{"step": s, "instruction": MOVE} for s in times]
        frames = [json.loads(item["text"]) for item in content[2::2]]
        assert [f["step"] for f in frames] == [0, 15, 20, 25]
        assert [f["robot_state"] for f in frames] == [[s] * 8 for s in [0, 15, 20, 25]]
        assert content[3::2] == [_panel(observation(s)) for s in [0, 15, 20, 25]]
        return {"instruction": "  push the top drawer closed  "}

    teacher = Teacher(tmp_path, request=respond)
    assert teacher.guide(observation(25), MAIN, episode_id="trial", step=25, history=history) == (
        "push the top drawer closed"
    )


@pytest.mark.parametrize("answer", [
    {}, None, {"instruction": None}, {"instruction": "   "}, {"instruction": 7},
    {"instruction": MAIN, "reason": "extra"}, {"instruction": "MAIN"},
    {"instruction": MOVE}, {"instruction": "align with the handle"},
    {"instruction": "push the gripper against the drawer"},
    {"instruction": "put the end-effector above the handle"},
    {"instruction": "close the drawer and put the bowl on the cabinet"},
    {"instruction": "put both the butter and the milk in the basket"},
    {"instruction": "open the microwave then close it"},
    {"instruction": "push the drawer until it is flush"},
    {"instruction": "移动夹爪"}, {"instruction": "....."}, {"instruction": "move\nclose"},
    {"instruction": "move the gripper. push the drawer."}, {"instruction": "move " * 50},
])
def test_guide_rejects_invalid_generation_instead_of_falling_back_to_main(tmp_path, answer):
    teacher = Teacher(tmp_path, request=lambda *_: answer)
    with pytest.raises(ValueError):
        teacher.guide(observation(0), MAIN, episode_id="trial", step=0, history=[])


@pytest.mark.parametrize("times", [[0, 5, 5], [0, 10, 5], [0, 15], [5]])
def test_guide_rejects_misordered_or_future_observations_before_submission(tmp_path, times):
    teacher = Teacher(tmp_path, request=lambda *_: pytest.fail("历史无效时不应发出请求"))
    history = [dict(step=s, observation=observation(s), instruction=MOVE) for s in times]
    with pytest.raises(ValueError):
        teacher.guide(observation(15), MAIN, episode_id="trial", step=15, history=history)


def test_guide_rejects_invalid_state_before_submission(tmp_path):
    teacher = Teacher(tmp_path, request=lambda *_: pytest.fail("不应发出请求"))
    obs = observation(0)
    obs["state"][2] = np.nan
    with pytest.raises(ValueError):
        teacher.guide(obs, MAIN, episode_id="trial", step=0, history=[])


@pytest.mark.parametrize(("main", "skill"), [
    (MAIN, MAIN),
    (MAIN + " and put the black bowl on top of it", MAIN),
    (MAIN + " and put the black bowl on top of it", "put the black bowl on top of the cabinet"),
    ("put the yellow and white mug in the microwave and close it", "put the yellow and white mug in the microwave"),
    ("turn on the stove and put the frying pan on it", "turn on the stove"),
    ("pick up the black bowl between the plate and the ramekin and place it on the plate",) * 2,
])
def test_guide_keeps_one_libero_skill_and_its_identifying_words(tmp_path, main, skill):
    calls = []

    def respond(operation, content, schema):
        calls.append(content[0]["text"])
        return {"instruction": "  " + skill.upper().replace(" ", "  ") + ".  "}

    teacher = Teacher(tmp_path, request=respond)
    history = [dict(step=0, observation=observation(0), instruction=skill)]
    assert teacher.guide(observation(5), main, episode_id="trial", step=5, history=history) == skill
    assert len(calls) == 1
    assert "LIBERO" in calls[0] and "沿用" in calls[0] and "不要复述主命令" not in calls[0]


def test_guide_corrects_a_gripper_instruction_once_and_accepts_atomic_main(tmp_path):
    calls = []

    def respond(operation, content, schema):
        calls.append(json.dumps(content))
        return {"instruction": MOVE if len(calls) == 1 else MAIN}

    teacher = Teacher(tmp_path, request=respond)
    assert teacher.guide(observation(0), MAIN, episode_id="trial", step=0, history=[]) == MAIN
    assert len(calls) == 2 and calls[0] != calls[1]


def test_guide_reuses_proxy_journal_without_sharing_across_episodes(tmp_path, monkeypatch):
    budget = Budget.initialize(tmp_path / "budget.jsonl")
    monkeypatch.setenv("RSI_TEACHER_MODEL", ASTRA_62_MODEL)
    monkeypatch.setenv("RSI_TEACHER_PROXY", "http://127.0.0.1:12345")
    monkeypatch.setenv("RSI_TEACHER_BUDGET", str(budget.path))
    posts = []

    def post(endpoint, key, payload):
        posts.append(endpoint)
        if endpoint.endswith("/input_tokens"):
            return {"object": "response.input_tokens", "input_tokens": 100}
        assert payload["text"]["format"]["name"] == "guide"
        assert len([part for part in payload["input"][0]["content"] if part["type"] == "input_image"]) == 1
        return {"model": ASTRA_62_MODEL, "service_tier": "default", "status": "completed",
                "usage": {"input_tokens": 100, "output_tokens": 10},
                "output": [{"type": "message", "content": [{"type": "output_text",
                                                            "text": json.dumps({"instruction": MAIN})}]}]}

    for episode in ("episode-1", "episode-1", "episode-2"):
        teacher = Teacher(tmp_path, model=ASTRA_62_MODEL, transport="platform_proxy", api_key="fixture")
        monkeypatch.setattr(teacher._proxy, "prepare", lambda: None)
        monkeypatch.setattr(teacher._proxy, "post_json", post)
        assert teacher.guide(observation(0), MAIN, episode_id=episode, step=0, history=[]) == MAIN
        teacher.close()
    url = "https://api.openai.com/v1/responses"
    assert posts == [url + "/input_tokens", url] * 2
    assert budget.status()["settled"] == 2
    assert len(list((tmp_path / "budget.jsonl.requests").glob("*.result.json"))) == 2
