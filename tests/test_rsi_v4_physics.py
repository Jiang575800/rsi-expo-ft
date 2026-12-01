from types import SimpleNamespace

import numpy as np
import pytest


def test_mjx_replaces_only_substeps_and_restores_after_failure(monkeypatch):
    from expo_ft.env import libero_mjx_adapter as adapter

    class Sim:
        model = SimpleNamespace(_model=object())
        data = SimpleNamespace(_data=SimpleNamespace(ctrl=0, qpos=0))

        def step(self):
            raise AssertionError("native integration inside MJX scope")

    sim = Sim()
    def prepare(simulator, index, stats):
        assert simulator is sim and index == 1
        def step():
            sim.data._data.qpos += sim.data._data.ctrl
            stats["substeps"] += 1
        return step
    monkeypatch.setattr(adapter, "_compile_step", prepare)
    env = SimpleNamespace(_sim=SimpleNamespace(sim=sim))
    with pytest.raises(ValueError, match="end"):
        with adapter.mjx_physics(env, 1) as stats:
            for target in [2, 3]:
                sim.data._data.ctrl = target
                sim.step()
            assert stats["substeps"] == 2 and sim.data._data.qpos == 5
            raise ValueError("end")
    assert "step" not in vars(sim)
    assert sim.step.__func__ is Sim.step


def test_step_differences_locate_contact_and_success():
    from scripts.libero_v4.replay_physics import compare

    def frame(value):
        return dict(state=np.array([value]), qpos=np.array([value]), qvel=np.array([0.]),
                    xpos=np.array([[value, 0., 0.]]), bodies=("book",), contacts=(),
                    image=np.zeros((2, 2, 3), np.uint8), wrist_image=np.zeros((2, 2, 3), np.uint8))
    native = [frame(0), frame(1), frame(2)]
    gpu = [frame(0), frame(1.5)]
    gpu[1]["contacts"] = ((0, 1),)
    gpu[1]["wrist_image"].fill(4)
    result = compare(native, gpu, native_success=2, mjx_success=1, state_atol=0.001, pixel_mae=1)
    assert result["first_difference_step"] == 1
    assert not result["within_tolerances"]
    assert result["unpaired_steps"] == 1
    assert result["steps"][1]["largest_body_position_error"]["body"] == "book"
    assert result["steps"][1]["wrist_image_mae"] == 4
    assert not result["steps"][1]["contacts_equal"]
    assert compare(native, native, native_success=2, mjx_success=2,
                   state_atol=0.001, pixel_mae=1)["within_tolerances"]


def test_real_mjx_step_consumes_each_new_control_on_cpu(monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    jax = pytest.importorskip("jax")
    pytest.importorskip("mujoco.mjx")
    from expo_ft.env.libero_mjx_adapter import mjx_physics

    model = mujoco.MjModel.from_xml_string("""<mujoco><option gravity="0 0 0"/>
        <worldbody><body><joint name="slide" type="slide" axis="1 0 0"/>
        <geom type="sphere" size=".1" mass="1"/></body></worldbody>
        <actuator><motor joint="slide"/></actuator></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sim = SimpleNamespace(model=SimpleNamespace(_model=model), data=SimpleNamespace(_data=data))
    env = SimpleNamespace(_sim=SimpleNamespace(sim=sim))
    cpu = jax.local_devices(backend="cpu")[0]
    monkeypatch.setattr(jax, "local_devices", lambda backend: [cpu])
    with mjx_physics(env, 0) as stats:
        data.ctrl[0] = 1
        sim.step()
        first = data.qvel[0]
        data.ctrl[0] = -1
        sim.step()
    assert first > 0 and abs(data.qvel[0]) < first * 0.01
    assert stats["substeps"] == 2
    assert data.time == pytest.approx(2 * model.opt.timestep)
    assert not hasattr(sim, "step")


def test_reads_archived_actions_and_rejects_corrupt_or_out_of_range(tmp_path):
    import hashlib
    import json
    from scripts.libero_v4.replay_physics import read_actions

    actions = np.arange(14, dtype=np.float32).reshape(2, 7) / 16
    data = actions.tobytes()
    (tmp_path / "actions.bin").write_bytes(data)
    (tmp_path / "record.json").write_text(json.dumps({"steps": [{}, {}],
                                         "hashes": {"actions": hashlib.sha256(data).hexdigest()}}))
    np.testing.assert_array_equal(read_actions(tmp_path), actions)
    (tmp_path / "actions.bin").write_bytes(data[:-1])
    with pytest.raises(ValueError, match="封存摘要"):
        read_actions(tmp_path)
    path = tmp_path / "bad.npy"
    np.save(path, np.full((1, 7), -128, dtype=np.int8))
    with pytest.raises(ValueError, match="T×7"):
        read_actions(path)


def test_native_only_uses_selected_egl_device_without_mjx(tmp_path, monkeypatch):
    import json
    import sys
    from scripts.libero_v4 import replay_physics as script

    monkeypatch.setitem(sys.modules, "mujoco.mjx", None)
    monkeypatch.setitem(sys.modules, "configs.task.libero_pro", SimpleNamespace(get_config=lambda: {}))
    monkeypatch.setattr(script, "load_config", lambda _: {
        "task": {"id": "task"}, "gpu": {"render_gpu": 1}, "fsdp_devices": 4, "seed": 42,
        "environment_provenance": {"bddl_sha256": "a", "init_sha256": "b"}})
    choices = []
    monkeypatch.setattr(script, "configure_egl", lambda env, gpu: choices.append(gpu["render_gpu"]))
    def rollout(task, split, init_id, actions, seed):
        assert (task.render_gpu, split, init_id, seed) == (2, "train", 0, 42)
        frame = {"image": np.zeros((1, 1, 3), np.uint8), "wrist_image": np.ones((1, 1, 3), np.uint8),
                 "qpos": np.zeros(2), "qvel": np.zeros(2)}
        return [frame, frame], 1, {"control_s": .1}
    monkeypatch.setattr(script, "rollout", rollout)
    actions, out = tmp_path / "controls.npy", tmp_path / "report.json"
    np.save(actions, np.zeros((1, 7), np.float32))
    script.main(["config.json", "--native-only", "--render-gpu", "2", "--init-id", "0",
                 "--actions", str(actions), "--output", str(out)])
    report = json.loads(out.read_text())
    assert choices == [2] and report["mode"] == "native_only"
    assert report["status"] == "measured" and report["native_success_step"] == 1
    assert len(report["frames"]) == 2 and "mjx" not in report
