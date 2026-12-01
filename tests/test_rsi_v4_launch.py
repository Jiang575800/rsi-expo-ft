"""第四版平台预览、权重身份和渲染设备的回归。"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from expo_ft.env.libero_gpu import configure_egl, render_options
from scripts.libero_v4 import run


CONFIGS = run.ROOT / "configs/experiments/libero_v4"


@pytest.mark.parametrize("config,limits", [("libero90_task28", (60, 60)), ("pro_swap_task5", (240, 520))])
def test_arms_differ_only_by_teachers(config, limits, tmp_path):
    spec = run.load_config(CONFIGS / f"{config}.json")
    task = spec["task"]
    assert (task["train_max_episode_steps"], task["eval_max_episode_steps"]) == limits
    commands = run.build_commands(spec, tmp_path, Path("/weights"), Path("/official"))
    assert list(spec["arms"]) == ["baseline", "both"]
    assert set(commands["both"]) - set(commands["baseline"]) == {"--run_name=both", "--decision_enabled", "--hindsight_enabled"}
    assert set(commands["baseline"]) - set(commands["both"]) == {"--run_name=baseline"}
    assert "--libero_sft_only" in commands["sft-eval"]
    for cmd in commands.values():
        assert "--libero_experiment_v4" in cmd and "--config.pi05_weight_loader_path=/weights" in cmd
        assert "--warmup_complete_episodes=10" in cmd and "--num_updates=0" in cmd and "--step_interval=40" in cmd
        assert "--config.td_candidate_mode=filtered_seed" in cmd and "--timeout_target=terminal_zero" in cmd


def test_sft_moved_or_modified(tmp_path):
    params = tmp_path / "moved" / "params"
    params.mkdir(parents=True)
    shard = params / "shard"
    shard.write_bytes(b"weights")
    expected = run.checkpoint_sha256(params)
    receipt = tmp_path / "sft.complete.json"
    receipt.write_text(json.dumps(dict(stage="sft", artifact="/former/params", params_sha256=expected)))
    assert run.resolve_sft(receipt, params, expected) == params
    shard.write_bytes(b"changed")
    with pytest.raises(ValueError, match="文件树"):
        run.resolve_sft(receipt, params, expected)


def test_egl_mapping(monkeypatch):
    env = {"CUDA_VISIBLE_DEVICES": "2,4,6,7"}
    assert configure_egl(env, {"render_gpu": 1}) == 4
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert render_options(SimpleNamespace(render_backend="egl")) == {"render_gpu_device_id": 4}
    assert render_options(SimpleNamespace()) == {}


def test_baseline_needs_no_proxy_and_reuses_completion(tmp_path, monkeypatch):
    spec = run.load_config(CONFIGS / "libero90_task28.json")
    mock_calls = []
    def execute(command, *, env, **kwargs):
        mock_calls.append((command, env["MUJOCO_GL"]))
        (tmp_path / "runs/baseline/evaluation.json").write_text("{}")
    monkeypatch.setattr(run.subprocess, "run", execute)
    monkeypatch.delenv("RSI_TEACHER_PROXY", raising=False)
    manifest = dict(experiment=spec, openpi_root=str(tmp_path), commands={"baseline": ["train"], "both": ["train"]})
    run.run_stage("baseline", tmp_path, manifest, resume=True)
    run.run_stage("baseline", tmp_path, manifest, resume=False)
    assert mock_calls == [(["train", "--resume"], "egl")]
    (tmp_path / "runs/baseline/evaluation.json").write_text("changed")
    with pytest.raises(ValueError, match="回执"):
        run.run_stage("baseline", tmp_path, manifest, resume=False)
    with pytest.raises(ValueError, match="RSI_TEACHER_PROXY"):
        run.run_stage("both", tmp_path, manifest, resume=False)


def test_paired_result_joins_test_states_and_checks_integrity(tmp_path):
    from scripts.libero_v4.paired import record_paired_result
    task = dict(id="test", main_command="move", test_init_ids=list(range(6)))
    for arm, flags in (("baseline", [False] * 6), ("both", [True] * 5 + [False])):
        path = tmp_path / "runs" / arm / "evaluation.json"
        path.parent.mkdir(parents=True)
        trials = [dict(init_id=i, success=won, command="move") for i, won in enumerate(flags)]
        path.write_text(json.dumps(dict(tasks=dict(test=dict(trials=trials)), split="test", sft_only=False, teacher_calls=0)))
        (tmp_path / f"{arm}.complete.json").write_text(json.dumps(dict(evaluation_sha256=run.sha256(path))))
    record_paired_result(tmp_path, task)
    result = json.loads((tmp_path / "paired-evaluation.json").read_text())
    assert (result["both_only"], result["baseline_only"]) == (5, 0)
    assert result["mcnemar_exact_two_sided_p"] == 0.0625
    assert result["difference_both_minus_baseline"] == 5/6


def test_egl_attestation_rejects_software_renderer(monkeypatch, tmp_path):
    import sys
    from expo_ft.env import libero_gpu
    task = SimpleNamespace(render_backend="egl", fsdp_devices=4, render_gpu=1, infer_gpu=0)
    wrapper = SimpleNamespace(sim=SimpleNamespace(_render_context_offscreen=SimpleNamespace(
        gl_ctx=SimpleNamespace(make_current=lambda: None))))
    gl = SimpleNamespace(GL_VENDOR=1, GL_RENDERER=2, glGetString=lambda key: b"Mesa")
    monkeypatch.setitem(sys.modules, "OpenGL", SimpleNamespace(GL=gl))
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(local_devices=lambda: []))
    monkeypatch.setenv("RSI_RENDER_REPORT", str(tmp_path / "renderer.json"))
    with pytest.raises(RuntimeError, match="NVIDIA EGL"):
        libero_gpu.record_renderer(task, wrapper)
    assert not (tmp_path / "renderer.json").exists()


def test_prepare_pins_effective_task_and_arm_inputs(tmp_path, monkeypatch):
    import hashlib
    import sys
    import shutil
    root, output = tmp_path / "source", tmp_path / "output"
    config = root / "configs/experiments/libero_v4/short.json"
    config.parent.mkdir(parents=True)
    spec = run.load_config(CONFIGS / "libero90_task28.json")
    demo_root = tmp_path / "demos"
    demo_path = demo_root / spec["task"]["demo_path"]
    demo_path.parent.mkdir(parents=True)
    demo_path.write_bytes(b"demo")
    spec["task"]["demo_sha256"] = run.sha256(demo_path)
    params = tmp_path / "sft"
    params.mkdir()
    (params / "shard").write_bytes(b"weights")
    expected = run.checkpoint_sha256(params)
    spec["sft"]["params_sha256"] = expected
    config.write_text(json.dumps(spec))
    proof = tmp_path / "receipt.json"
    proof.write_text(json.dumps(dict(stage="sft", artifact=str(params), params_sha256=expected)))
    lock = "configs/experiments/libero_v3/pi05-libero-assets.json"
    target_lock = root / lock
    target_lock.parent.mkdir(parents=True)
    shutil.copyfile(run.ROOT / lock, target_lock)
    official = tmp_path / "official"
    norm = official / "assets" / spec["sft"]["asset_id"] / "norm_stats.json"
    norm.parent.mkdir(parents=True)
    norm.write_bytes(b"stats")
    monkeypatch.setattr(run, "verify_official", lambda directory, assets: None)
    monkeypatch.setattr(run, "ROOT", root)
    def git(repo, cmd, *args):
        if cmd == "status":
            return ""
        if cmd == "show":
            return config.read_text().strip()
        return "revision" if repo == root else spec["openpi_revision"]
    monkeypatch.setattr(run, "git", git)
    monkeypatch.setattr(sys, "argv", ["run", str(config), "prepare", "--output", str(output), "--demo-root", str(demo_root),
                                     "--sft-receipt", str(proof), "--official-checkpoint", str(official), "--render-gpu", "0"])
    run.main()
    manifest = json.loads((output / "run-manifest.json").read_text())
    task = json.loads((output / "task.json").read_text())["tasks"][0]
    assert task["bddl_sha256"] == spec["environment_provenance"]["bddl_sha256"]
    assert task["init_sha256"] == spec["environment_provenance"]["init_sha256"]
    assert task["render_gpu"] == 0 and task["fsdp_devices"] == 4
    assert manifest["norm_sha256"] == hashlib.sha256(b"stats").hexdigest()
    assert manifest["sft_final_params"] == str(params)
    assert not (output / "runs").exists()
