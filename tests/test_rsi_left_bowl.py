"""原版第 60 号任务的菜单、逐步证据与所有在线回放入口。"""
import json
from types import SimpleNamespace
from unittest.mock import patch
from expo_ft.subtasks.teacher import REFERENCE_PROTOCOL, initial_reference, mark_initial_target

import numpy as np
import pytest

from expo_ft.libero_driver import collect_episode
from expo_ft.subtasks import EpisodeArchive, Teacher, left_bowl as lb
from expo_ft.subtasks._storage import digest


MENU = {"MAIN": lb.MAIN, **lb.COMMANDS}


def test_menu_drops_v1_cache_and_rejects_swapped_or_ambiguous_instruction(tmp_path):
    rows = [{"subtask_id": key, "instruction": command} for key, command in lb.COMMANDS.items()]
    called = []

    def request(op, content, schema):
        called.append((op, content[0]["text"], schema))
        return {"subtasks": rows}

    teacher = Teacher(tmp_path, request=request)
    teacher.menu_dir.mkdir(parents=True)
    old = {"MAIN": lb.MAIN, "PLACE_BOWL_IN_TRAY": "Place the black bowl in the tray."}
    (teacher.menu_dir / (digest(lb.MAIN) + ".json")).write_text(json.dumps({"version": digest(old), "menu": old}))
    rows[1]["instruction"] = old["PLACE_BOWL_IN_TRAY"]
    with pytest.raises(ValueError):
        teacher.build_menu(lb.MAIN)
    rows[1]["instruction"] = lb.COMMANDS[lb.PICK]
    with pytest.raises(ValueError):
        teacher.build_menu(lb.MAIN)
    rows[1]["instruction"] = lb.COMMANDS[lb.PLACE]
    assert teacher.build_menu(lb.MAIN) == MENU
    assert teacher.build_menu(lb.MAIN) == MENU
    assert len(called) == 3 and all("初始左碗" in prompt for _, prompt, _ in called)
    assert teacher.build_menu(lb.MAIN, semantic_guard=None) == old


class SimFixture:
    suite, task_id, main_command = "libero_90", 60, lb.MAIN

    def __init__(self, *, right=False, success=True):
        self.right, self.success = right, success
        self.positions = np.zeros((2, 3))
        grasp = SimpleNamespace(important_geoms={"left_finger": "left", "right_finger": "right"})
        domain = SimpleNamespace(
            robots=[SimpleNamespace(gripper=grasp)],
            parsed_problem={"goal_state": [["In", lb.TARGET, lb.TRAY]]},
            sim=SimpleNamespace(data=SimpleNamespace(body_xpos=self.positions)),
            obj_body_id={lb.TARGET: 0, lb.DISTRACTOR: 1},
            objects_dict={lb.TARGET: "target", lb.DISTRACTOR: "other"},
            check_contact=lambda fingers, obj: (10 <= self.t <= 31 if obj == "target" else self.right and self.t >= 32),
            _eval_predicate=lambda p: self.t == 32 and (self.success if p[1] == lb.TARGET else self.right),
        )
        self._sim = SimpleNamespace(env=domain)

    def obs(self):
        return dict(state=np.array([0, 0, .05] + [0] * 5), image=np.zeros((2,2,3), np.uint8),
                    wrist_image=np.zeros((2,2,3), np.uint8))

    def reset(self):
        self.t = 0
        return self.obs()

    def step(self, action):
        self.t += 1
        self.positions[0,2] = .03 if 13 <= self.t <= 31 else 0.
        self.positions[1,2] = .03 if self.right and self.t == 32 else 0.
        done = self.t == 32
        return self.obs(), float(done and self.success), done and self.success, done and not self.success


def episode(tmp, *, right=False, success=True, budget=32, ep_id="ep-000000000", empty=False):
    store = EpisodeArchive(tmp, lb.MAIN, MENU, horizon=3, semantic_guard=lb.GUARD)
    env = SimFixture(right=right, success=success)
    if empty:
        env._sim.env.check_contact = lambda fingers, obj: False
    rows, prompts = [], []

    def choose(obs, main, previous, menu, *, episode_id, step, initial_reference):
        assert initial_reference["type"] == "input_image"
        return lb.PLACE if step == 5 or step >= 20 else lb.PICK

    def record(row):
        # 右碗只在最后一步出错：中间任何时刻都不允许梯度采样器看见前缀。
        assert env.t == 32
        rows.append(row)

    def sample(obs):
        prompts.append((env.t, obs["prompt"]))
        return np.zeros((1,7))

    with patch("expo_ft.subtasks.bowl_reference.project_target", return_value=[1,1]):
        info = collect_episode(env, sample, 1, budget, ep_id, record, menu=MENU, decide=choose, archive=store,
                               semantic_guard=lb.GUARD)
    return info, rows, store, prompts


def test_reject_whole_episode_even_if_wrong_bowl_conflicts_only_at_last_control(tmp_path):
    info, rows, store, _ = episode(tmp_path, right=True)
    assert rows == [] and info["success"] and not info["semantic"]["accepted"]
    assert info["semantic"]["reasons"] == {"right_contact":32, "right_moved":32, "right_in_tray":32}
    with pytest.raises(ValueError):
        store.publish(authorizer(tmp_path), ["ep-000000000"])
    assert not store.window_count


def authorizer(tmp, replies=None):
    def request(op, content, schema):
        assert op == "annotate" and 0 < sum(p["type"] == "input_image" for p in content) <= 8
        keys = schema["properties"]["approved"]["items"]["enum"]
        return {"approved": keys if replies is None else replies}
    return Teacher(tmp, request=request)


def test_verified_windows_require_both_visual_and_physical_evidence(tmp_path):
    info, rows, store, prompts = episode(tmp_path)
    assert len(rows) == 32 and all(row["observations"]["prompt"] == lb.MAIN for row in rows)
    assert info["semantic"]["accepted"]
    assert info["decisions"][0] == {"step":5, "id":"MAIN", "proposed_id": lb.PLACE}
    assert not any(command == lb.COMMANDS[lb.PICK] for step, command in prompts if step >= 13)
    assert [x["subtask_id"] for x in info["semantic"]["intervals"]] == [lb.PICK, lb.PLACE]
    report = store.publish(authorizer(tmp_path), ["ep-000000000"])
    assert report["per_subtask"][lb.PLACE]["windows"] > 0
    restored = EpisodeArchive(tmp_path, lb.MAIN, MENU, horizon=3, semantic_guard=lb.GUARD)
    restored.restore(report["version"])
    assert restored.publish(authorizer(tmp_path), ["ep-000000000"]) == report
    assert {row["prompt"] for row in restored.sample(128, np.random.default_rng(2))} == set(lb.COMMANDS.values())


def test_clean_failure_for_critic_and_physical_pick_only(tmp_path):
    info, rows, store, _ = episode(tmp_path, success=False)
    assert len(rows) == 32 and not info["success"] and info["semantic"]["accepted"]
    assert rows[-1]["rewards"] == 0 and rows[-1]["masks"] == 1 and rows[-1]["dones"]
    assert set(store.publish(authorizer(tmp_path), ["ep-000000000"])["per_subtask"]) == {lb.PICK}


def test_partial_episode_cannot_enter_any_replay(tmp_path):
    info, rows, store, _ = episode(tmp_path, budget=16)
    assert rows == [] and not info["complete"] and not info["semantic"]["accepted"] and store.window_count == 0


def test_held_target_dropped_far_before_goal_excludes_place(tmp_path):
    info, _, store, _ = episode(tmp_path)
    record_path = next(store.root.glob("episodes/*/record.json"))
    record = json.loads(record_path.read_text())
    for frame in record["semantic"]["frames"][20:]:
        frame["held"] = False
    assert [evt["subtask_id"] for evt in lb.physical_intervals(record["semantic"]["frames"])] == [lb.PICK]
    record_path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        store.publish(authorizer(tmp_path), ["ep-000000000"])


def test_visual_veto_and_nonreview_round_never_generate_auxiliary_windows(tmp_path):
    _, rows, store, _ = episode(tmp_path)
    assert rows and store.publish(authorizer(tmp_path, ["C0"]), ["ep-000000000"])["per_subtask"].keys() == {lb.PICK}
    _, rows, store, _ = episode(tmp_path / "veto", ep_id="ep-000000001")
    report = store.publish(authorizer(tmp_path, []), ["ep-000000001"])
    assert rows and report["reviewed_episodes"] == 1 and report["windows"] == 0


def test_production_decision_raises_and_replays_failed_receipt_without_new_request(tmp_path):
    calls = []
    def down(*args):
        calls.append(1)
        raise TimeoutError
    teacher = Teacher(tmp_path, request=down)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="TimeoutError"):
            teacher.decision(SimFixture().obs(), lb.MAIN, "MAIN", MENU, episode_id=0, step=25,
                             initial_reference=initial_reference(SimFixture().obs()["image"], [1,1]))
    assert calls == [1]

def test_v1_episode_numbers_review_first_eligible_and_resume_without_recount(tmp_path):
    # V1 仅 002、009、027 有足长物理窗口。038 和 043 模拟随后第 4、5 个合格回合。
    ids = [f"ep-{key:09d}" for key in (2, 9, 27, 38, 43)]
    for identity in ids:
        _, _, archive, _ = episode(tmp_path, ep_id=identity)
    # 旧 028 合法但没有物理候选，应进入主回放、占用零个复核序号。
    empty = "ep-000000028"
    info, rows, archive, _ = episode(tmp_path, ep_id=empty, success=False, empty=True)
    assert rows and info["semantic"]["intervals"] == []
    published = [*ids[:3], empty, *ids[3:]]
    calls = []
    teacher = authorizer(tmp_path)
    review = teacher.review_candidates
    def count(reader, candidates, menu):
        calls.append(reader.record["episode_id"])
        return review(reader, candidates, menu)
    teacher.review_candidates = count
    first = archive.publish(teacher, ids[:1])
    assert first["windows"] > 0 and calls == ids[:1]
    second = archive.publish(teacher, ids[:3])
    assert second["candidate_episodes"] == 3 and second["windows"] == first["windows"]
    assert archive.publish(teacher, ids[:3] + ids[:1]) == second
    fresh = EpisodeArchive(tmp_path, lb.MAIN, MENU, horizon=3, semantic_guard=lb.GUARD)
    fresh.restore(second["version"])
    last = fresh.publish(teacher, published)
    assert last["candidate_episodes"] == 5 and last["reviewed_episodes"] == 2
    index = json.loads((fresh.root / "indexes" / (last["version"] + ".json")).read_text())
    assert index["reviewed_episodes"] == calls == [ids[0], ids[4]]
    # 回到较早的已提交边界，既有回执使同一轨迹免于第二次 API 调用。
    fresh.restore(first["version"])
    assert fresh.publish(teacher, published) == last and len(calls) == 2

def test_outline_preserves_policy_pixels_current_views_and_target_center(tmp_path):
    from expo_ft.subtasks.teacher import _panel
    original = np.zeros((128,128,3), dtype=np.uint8)
    target = [83,60]
    marked = mark_initial_target(original, target)
    assert np.any(marked) and not np.any(original) and not marked[target[1],target[0]].any()
    for wrong in ([-1, 99], [83, 128], [False, 7], None):
        with pytest.raises(ValueError):
            mark_initial_target(original, wrong)
    ref = initial_reference(original, target)
    obs = dict(image=original, wrist_image=original.copy(), state=np.zeros(8))
    calls = []
    def request(op, content, menu):
        calls.append(content)
        return {"subtask_id":"MAIN"}
    teacher = Teacher(tmp_path, request=request)
    teacher.decision(obs, lb.MAIN, "MAIN", MENU, episode_id="one", step=25, initial_reference=ref)
    assert calls[0][1:] == [ref, _panel(obs)]
    saved = json.loads(next(teacher.root.glob("decisions/*.json")).read_text())
    assert saved["reference_protocol"] == REFERENCE_PROTOCOL
    with pytest.raises(ValueError, match="Conflicting replay"):
        teacher.decision(obs, lb.MAIN, "MAIN", MENU, episode_id="one", step=25,
                         initial_reference=initial_reference(original,[30,60]))
    with pytest.raises(ValueError, match="缺少初始目标参照"):
        teacher.decision(obs, lb.MAIN, "MAIN", MENU, episode_id="two", step=25)
