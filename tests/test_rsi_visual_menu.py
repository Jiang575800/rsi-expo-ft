"""视觉菜单经审核、落盘与恢复后，只将短动作传给学生。"""
import copy
import json

import numpy as np
import pytest

from expo_ft.libero_driver import collect_episode
from expo_ft.subtasks._storage import read_json, write_json
from expo_ft.subtasks.budget import Budget
from expo_ft.subtasks.teacher import ASTRA_62_MODEL, Teacher, _panel, require_v4_menu_approval, v4_menu_review

MAIN = "close the top drawer and put the bowl on the cabinet"
COMMANDS = {"Z_CLOSE": "close the top drawer", "A_PUT": "put the bowl on the cabinet"}
CONDITIONS = {"Z_CLOSE": "固定视角抽屉正面齐平，腕部能看见把手贴近柜体。",
              "A_PUT": "固定视角碗落在柜顶，腕部可见夹爪已松开。"}
FIXED = {"subtasks": [dict(subtask_id=k, instruction=v) for k, v in COMMANDS.items()]}
ANSWER = dict(task_description="先关抽屉，再把碗放在柜顶。", observation_guide="左图看柜体，右图结合手指读数看释放。",
              subtasks=[dict(row, completion_condition=CONDITIONS[row["subtask_id"]]) for row in FIXED["subtasks"]])
AUDIT = dict(complete=True, reason="阶段可辨", checks=[
    dict(subtask_id=k, preserved=True, reason="已核对") for k in COMMANDS])


def obs(step=0):
    return dict(image=np.full((3, 4, 3), step, np.uint8), wrist_image=np.full((3, 4, 3), 100 + step, np.uint8),
                state=np.array([step, 0, 1, 3, 0, 0, .04, -.04], np.float32), prompt=MAIN)


def teacher_at(root, replies, sent):
    replies = iter(replies)

    def request(operation, content, schema):
        sent.append((operation, content, schema))
        return next(replies)

    return Teacher(root, model=ASTRA_62_MODEL, v4_menu=True, menu_dir=root / "menus", request=request)


def test_visual_menu_is_reviewed_and_bound_to_its_input(tmp_path):
    sent = []
    teacher = teacher_at(tmp_path, [ANSWER, AUDIT], sent)
    menu = teacher.build_menu(MAIN, observation=obs())
    assert list(menu.items()) == [("MAIN", MAIN), *COMMANDS.items()]
    assert len(sent) == 2
    for op, content, _ in sent:
        assert op == "menu" and content[1] == _panel(obs())
        text = content[0]["text"]
        assert MAIN in text and "robot_state" in text and "轴角" in text and "夹爪" in text
        assert json.dumps(obs()["state"].tolist()) in text
    assert "completion_condition" in sent[0][2]["properties"]["subtasks"]["items"]["required"]
    assert all(v in sent[1][1][0]["text"] for v in CONDITIONS.values())
    review = v4_menu_review(tmp_path, MAIN)
    assert review["subtasks"] == FIXED["subtasks"]
    assert review["guidance"] == dict(task_description=ANSWER["task_description"],
                                     observation_guide=ANSWER["observation_guide"], completion_conditions=CONDITIONS)
    assert teacher.build_menu(MAIN, observation=obs()).guidance == review["guidance"]
    assert len(sent) == 2
    with pytest.raises(ValueError):
        teacher.build_menu(MAIN, observation=obs(5))
    write_json(tmp_path / "menu-review.json", review)
    archive, = (tmp_path / "menus").glob("*.json")
    cached = read_json(archive)
    cached["guidance"]["completion_conditions"]["Z_CLOSE"] = "物体消失"
    write_json(archive, cached)
    with pytest.raises(ValueError):
        require_v4_menu_approval(tmp_path, MAIN, review["approval"])


def test_restored_menu_goes_to_luna_each_block_but_never_changes_annotation(tmp_path, monkeypatch):
    teacher = teacher_at(tmp_path, [ANSWER, AUDIT], [])
    teacher.build_menu(MAIN, observation=obs(), fixed_candidate=FIXED)
    review = v4_menu_review(tmp_path, MAIN)
    write_json(tmp_path / "menu-review.json", review)
    menu = require_v4_menu_approval(tmp_path, MAIN, review["approval"])
    monkeypatch.setenv("RSI_TEACHER_BUDGET", str(Budget.initialize(tmp_path / "budget").path))
    monkeypatch.delenv("RSI_TEACHER_QUEUE", raising=False)
    online = Teacher(tmp_path, model=ASTRA_62_MODEL, v4_menu=True, api_key="test-only")
    requests, prompts = [], []

    def post(endpoint, key, payload):
        assert endpoint.endswith("/decisions") and payload["model"] == "gpt-6-luna"
        q, = payload["questions"]
        assert [e["value"] for e in q["choices"]] == list(COMMANDS)
        assert "轴角" in q["instructions"] and "夹爪" in q["instructions"]
        text, image = payload["input"][0]["content"]
        ctx = json.loads(text["text"])
        if ctx["step"] == 5:
            assert CONDITIONS["Z_CLOSE"] in q["instructions"]
            assert "A_PUT" in q["instructions"] and "Z_CLOSE" in q["instructions"]
        else:
            assert CONDITIONS["Z_CLOSE"] not in q["instructions"]
        assert ctx["main"] == MAIN and ctx["subtasks"] == FIXED["subtasks"]
        assert ctx["completion_conditions"] == CONDITIONS
        assert all(ctx[k] == ANSWER[k] for k in ("task_description", "observation_guide"))
        assert ctx["robot_state"] == obs(ctx["step"])["state"].tolist()
        assert image == _panel(obs(ctx["step"]))
        requests.append((ctx["step"], ctx["previous_id"], ctx["previous_instruction"]))
        choice = "Z_CLOSE" if ctx["step"] == 0 else "A_PUT"
        return dict(model="gpt-6-luna", usage=dict(input_tokens=50, output_tokens=0),
                    answers=[dict(type="choice", name="subtask_id", choice=choice)])

    monkeypatch.setattr(online, "_post_json", post)

    class Env:
        main_command = MAIN

        def reset(self):
            self.step_id = 0
            return obs()

        def step(self, action):
            self.step_id += 1
            return obs(self.step_id), 0, False, self.step_id == 11

    def sample(o):
        prompts.append(o["prompt"])
        return np.zeros((5, 7))

    collect_episode(Env(), sample, 5, 11, "ep", lambda _: None, menu=menu, decide=online.decision,
                    decision_interval_blocks=1, decide_on_reset=True)
    assert requests == [(0, None, None), (5, "Z_CLOSE", COMMANDS["Z_CLOSE"]), (10, "A_PUT", COMMANDS["A_PUT"])]
    assert prompts == [COMMANDS["Z_CLOSE"], COMMANDS["A_PUT"], COMMANDS["A_PUT"]]
    annotated = []
    labeler = teacher_at(tmp_path, [{"events": []}, {"events": []}], annotated)
    for selected in (menu, dict(menu)):
        labeler.annotate([(0, 0, obs()), (1, 5, obs(5))], MAIN, selected)
    assert annotated[0] == annotated[1] and annotated[0][0] == "annotate"


def test_revision_keeps_observation_and_replaces_conditions(tmp_path):
    rejected = dict(AUDIT, complete=False, reason="缺少可见证据")
    first = copy.deepcopy(ANSWER)
    first["subtasks"][0]["completion_condition"] = "接近把手"
    calls = []
    menu = teacher_at(tmp_path, [first, rejected, ANSWER, AUDIT], calls).build_menu(MAIN, observation=obs())
    assert len(calls) == 4 and all(c[1][1] == _panel(obs()) for c in calls)
    assert menu.guidance["completion_conditions"] == CONDITIONS
    assert "接近把手" in calls[2][1][0]["text"]


@pytest.mark.parametrize("invalid", ["blank", "missing", "changed", "order", "wrong_state", "wrong_task"])
def test_invalid_visual_menu_never_becomes_an_approved_menu(tmp_path, invalid):
    answer = copy.deepcopy(ANSWER)
    view = obs()
    if invalid == "blank":
        answer["observation_guide"] = " "
    if invalid == "missing":
        del answer["subtasks"][1]["completion_condition"]
    if invalid == "changed":
        answer["subtasks"][1]["instruction"] = "put the bowl in the drawer"
    if invalid == "order":
        answer["subtasks"].reverse()
    if invalid == "wrong_state":
        view["state"][0] = np.nan
    if invalid == "wrong_task":
        view["prompt"] = "open the drawer"
    calls = []
    with pytest.raises(ValueError):
        teacher_at(tmp_path, [answer, AUDIT], calls).build_menu(MAIN, observation=view, fixed_candidate=FIXED)
    assert not list((tmp_path / "menus").glob("*.json"))
    if invalid.startswith("wrong"):
        assert not calls


def test_expert_examples_follow_previous_choice_and_isolate_receipts(tmp_path):
    from expo_ft.subtasks import teacher as module

    sent = []
    t = teacher_at(tmp_path, [ANSWER, AUDIT] + [{"subtask_id": "A_PUT"}] * 4, sent)
    menu = t.build_menu(MAIN, observation=obs())
    pairs = {"Z_CLOSE": (obs(10), obs(11)), "A_PUT": (obs(20), obs(21))}
    examples = module.DecisionExamples(menu, pairs)
    for step, prev, start in [(0, None, 10), (5, "Z_CLOSE", 10), (10, "A_PUT", 20)]:
        args = (obs(step), MAIN, prev, menu)
        kwargs = dict(episode_id="ep", step=step, examples=examples)
        assert t.decision(*args, **kwargs) == "A_PUT"
        assert t.decision(*args, **kwargs) == "A_PUT"
        op, content, choices = sent[-1]
        assert op == "decision" and choices == COMMANDS
        ctx = json.loads(content[0]["text"])
        assert ctx["example_id"] == (prev or "Z_CLOSE")
        assert ctx["robot_state"] == obs(step)["state"].tolist()
        assert "示例" in t._decision_instructions(ctx)
        assert [c for c in content if c["type"] == "input_image"] == [
            _panel(obs(start)), _panel(obs(start + 1)), _panel(obs(step))]
        assert "未完成" in content[1]["text"] and "已完成" in content[3]["text"]
        assert "当前" in content[-2]["text"]
    assert len(sent) == 5
    pairs["A_PUT"] = (obs(20), obs(22))
    t.decision(*args, **dict(kwargs, examples=module.DecisionExamples(menu, pairs)))
    assert len(sent) == 6 and sent[-1][1][4] == _panel(obs(22))
    with pytest.raises(ValueError):
        module.DecisionExamples(menu, {"Z_CLOSE": pairs["Z_CLOSE"]})
    with pytest.raises(ValueError):
        module.DecisionExamples(menu, dict(pairs, A_PUT=(obs(1), obs(1))))
    other = module.VisualMenu(menu, dict(menu.guidance, task_description="不同任务"))
    with pytest.raises(ValueError):
        t.decision(obs(), MAIN, None, other, episode_id="x", step=0, examples=examples)
