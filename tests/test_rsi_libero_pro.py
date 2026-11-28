import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from expo_ft.env.libero_pro_adapter import LiberoProEnv, _camera, iter_demo_episodes


@pytest.fixture
def images():
    return np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)


def make_demo(path, images, *, original, success=True, command="move mug"):
    with h5py.File(path, "w") as h5:
        data = h5.create_group("data")
        if original:
            data.attrs["problem_info"] = json.dumps({"language_instruction": command})
            data.attrs["macros_image_convention"] = "opengl"
        ep = data.create_group("demo_2")
        obs = ep.create_group("obs")
        for camera in ("agentview_rgb", "eye_in_hand_rgb"):
            obs[camera] = np.stack([images + t for t in range(4)])
        obs["ee_states"] = np.arange(24).reshape(4, 6)
        obs["gripper_states"] = np.arange(8).reshape(4, 2)
        ep["actions"] = np.tile(np.arange(4)[:, None], (1, 7)) / 3.
        ep["rewards"] = [0, 0, 0, int(success)]
        ep["dones"] = [0, 0, 0, 1]


@pytest.mark.parametrize("original", [False, True])
def test_pre_action_alignment_and_success(tmp_path, images, original):
    path = tmp_path / "LIVING_ROOM_SCENE6_move_mug_demo.hdf5"
    make_demo(path, images, original=original)
    rows, = iter_demo_episodes(path, "move mug")
    assert len(rows) == 4 - int(original)
    first = rows[0]
    np.testing.assert_allclose(first["actions"], np.full(7, int(original) / 3))
    np.testing.assert_array_equal(first["observations"]["image"], images[::-1, ::-1])
    np.testing.assert_array_equal(first["observations"]["state"], [0, 1, 2, 3, 4, 5, 0, 1])
    assert first["observations"]["state"].dtype == np.float32
    assert all(row["is_success"] and row["observations"]["prompt"] == "move mug" for row in rows)
    assert [row["rewards"] for row in rows] == [0] * (len(rows) - 1) + [1]
    assert rows[-1]["dones"] and rows[-1]["masks"] == 0


def test_failure_or_task_mismatch_cannot_become_positive(tmp_path, images):
    path = tmp_path / "raw.hdf5"
    make_demo(path, images, original=True, success=False)
    with pytest.raises(ValueError, match="终步成功"):
        list(iter_demo_episodes(path, "move mug"))
    with pytest.raises(ValueError, match="主命令与任务不匹配"):
        list(iter_demo_episodes(path, "cook rice"))


def test_camera_conventions_match(images):
    np.testing.assert_array_equal(_camera(images, "opengl"), _camera(images[::-1], "opencv"))


@pytest.mark.parametrize("success, expected", [(True, (1., True, False)), (False, (0., False, True))])
def test_native_success_precedes_timeout(images, success, expected):
    env = LiberoProEnv.__new__(LiberoProEnv)
    env._done, env._steps, env.max_episode_steps = False, 0, 1
    env._convention, env.main_command = "opengl", "move mug"
    obs = dict(agentview_image=images, robot0_eye_in_hand_image=images,
               robot0_eef_quat=[0, 0, 0, 1], robot0_eef_pos=[0, 0, 0], robot0_gripper_qpos=[0, 0])
    env._sim = SimpleNamespace(step=lambda action: (obs, 0., success, {}))
    with pytest.raises(ValueError, match="7"):
        env.step(np.zeros(6))
    raw, *outcome = env.step(np.zeros(7))
    assert tuple(outcome) == expected and raw["state"].shape == (8,)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(7))


def test_original_suite_does_not_require_a_pro_registry(monkeypatch, tmp_path):
    import sys

    task = SimpleNamespace(name="close_drawer", problem_folder="libero_goal",
                           bddl_file="close_drawer.bddl", init_states_file="close_drawer.pruned_init")
    registry = {"libero_goal": lambda: SimpleNamespace(n_tasks=1, get_task=lambda _: task)}
    benchmark = SimpleNamespace(get_benchmark_dict=lambda: registry)
    monkeypatch.setitem(sys.modules, "libero.libero", SimpleNamespace(
        benchmark=benchmark, get_libero_path=lambda _: str(tmp_path)))
    monkeypatch.setitem(sys.modules, "libero.libero.envs", SimpleNamespace(OffScreenRenderEnv=None))
    monkeypatch.setitem(sys.modules, "robosuite", SimpleNamespace(macros=None))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    cfg = SimpleNamespace(test_suite="libero_goal", task_id=0)
    # Reaching the requested BDDL lookup exercises the real adapter without starting a simulator.
    with pytest.raises(FileNotFoundError, match="close_drawer.bddl"):
        LiberoProEnv(cfg, split="test")
    cfg.test_suite = "unknown_suite"
    with pytest.raises(ValueError, match="unknown_suite"):
        LiberoProEnv(cfg, split="test")


@pytest.mark.parametrize("suite_name,language_source", [
    ("libero_goal", "registry"),
    ("libero_goal_lan", "bddl"),
])
def test_command_uses_official_source_for_each_suite(monkeypatch, tmp_path, suite_name, language_source):
    import sys

    commands = {"registry": "open the top drawer and put the bowl inside",
                "bddl": "Open the top layer of the drawer and put the bowl inside"}
    stem = commands["registry"].replace(" ", "_")
    task = SimpleNamespace(name=stem, language=commands["registry"], problem_folder=suite_name,
                           bddl_file=f"{stem}.bddl", init_states_file=f"{stem}.pruned_init")
    folder = tmp_path / suite_name
    folder.mkdir()
    (folder / task.bddl_file).touch()
    (folder / task.init_states_file).touch()
    registry = {suite_name: lambda: SimpleNamespace(n_tasks=1, get_task=lambda _: task)}
    monkeypatch.setitem(sys.modules, "libero.libero", SimpleNamespace(
        benchmark=SimpleNamespace(get_benchmark_dict=lambda: registry),
        get_libero_path=lambda _: str(tmp_path)))
    monkeypatch.setitem(sys.modules, "libero.libero.envs", SimpleNamespace(
        OffScreenRenderEnv=lambda **_: SimpleNamespace(language_instruction=commands["bddl"])))
    monkeypatch.setitem(sys.modules, "robosuite", SimpleNamespace(macros=SimpleNamespace(IMAGE_CONVENTION="opengl")))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=lambda path, map_location: np.zeros((2, 1))))
    cfg = SimpleNamespace(test_suite=suite_name, train_suite=suite_name, task_id=0, train_init_ids=[0],
                          test_init_ids=[1], max_episode_steps=280, settle_steps=10, image_size=256, control_hz=20)
    assert LiberoProEnv(cfg, split="test").main_command == commands[language_source]
