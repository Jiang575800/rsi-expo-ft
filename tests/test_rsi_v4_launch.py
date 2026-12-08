"""第四版平台预览、权重身份和渲染设备的回归。"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from expo_ft.env.libero_gpu import configure_egl, render_options, require_gpus
from scripts.libero_v4 import run


CONFIGS = run.ROOT / "configs/experiments/libero_v4"


@pytest.mark.parametrize("config,limits", [("libero90_task28", (60, 60)), ("pro_swap_task5", (240, 520))])
def test_arms_differ_only_by_teachers(config, limits, tmp_path):
    spec = run.load_config(CONFIGS / f"{config}.json")
    task = spec["task"]
    assert (task["train_max_episode_steps"], task["eval_max_episode_steps"]) == limits
    commands = run.build_commands(spec, tmp_path, Path("/weights"), Path("/official"))
    assert list(spec["arms"]) == ["baseline", "both"]
    assert "sft" in commands
    assert spec["sft"]["num_demos"] == len(task["demo_ids"]) == 30
    assert spec["sft"]["batch_size"] == 65 and spec["fsdp_devices"] == 5
    assert spec["sft_gate"] == {"episodes": 10, "min_successes": 3, "max_successes": 9}
    assert spec["gpu"]["render_gpu"] == 4
    assert spec["gpu"]["physics"] == "native" and spec["gpu"]["render_backend"] == "egl"
    assert set(commands["both"]) - set(commands["baseline"]) == {"--run_name=both", "--decision_enabled", "--hindsight_enabled"}
    assert set(commands["baseline"]) - set(commands["both"]) == {"--run_name=baseline"}
    assert "--libero_sft_only" in commands["sft-eval"]
    assert "--config.pi05_lora=False" in commands["sft-guided"]
    assert [a for a in commands["sft-guided"] if a.startswith("--config.pi05_weight_loader_path=")] == [
        "--config.pi05_weight_loader_path=/official/params"]
    assert "--config.pi05_weight_loader_path=/weights" in commands["sft-eval"]
    assert set(commands["decision"]) - set(commands["baseline"]) == {"--run_name=decision", "--decision_enabled"}
    assert set(commands["hindsight"]) - set(commands["baseline"]) == {"--run_name=hindsight", "--hindsight_enabled"}
    for stage in ("sft-eval", "baseline", "both"):
        cmd = commands[stage]
        assert f"--libero_eval_episodes={10 if stage == 'sft-eval' else 30}" in cmd
        assert {"--fsdp_devices=5", "--batch_size=65", "--sub_batch_size=15"} <= set(cmd)
        assert "--libero_experiment_v4" in cmd and "--config.pi05_weight_loader_path=/weights" in cmd
        assert "--warmup_complete_episodes=10" in cmd and "--num_updates=0" in cmd and "--step_interval=40" in cmd
        assert "--config.td_candidate_mode=filtered_seed" in cmd and "--timeout_target=terminal_zero" in cmd


def test_six_gpu_both_preserves_five_gpu_sft_and_baseline(tmp_path):
    spec = run.load_config(CONFIGS / "libero90_task28.json")
    sft = run.sft_identity(spec, "norm", "assets")
    spec["both_online"] = run.SIX_GPU_BOTH.copy()
    commands = run.build_commands(spec, tmp_path, Path("/weights"), Path("/official"))
    assert run.sft_identity(spec, "norm", "assets") == sft
    for stage in ("sft-eval", "baseline"):
        assert {"--fsdp_devices=5", "--batch_size=65", "--sub_batch_size=15"} <= set(commands[stage])
        assert f"--libero_manifest={tmp_path / 'task.json'}" in commands[stage]
    assert {"--fsdp_devices=6", "--batch_size=66", "--sub_batch_size=18"} <= set(commands["both"])
    assert f"--libero_manifest={tmp_path / 'task-both.json'}" in commands["both"]
    inventory = "2,3,4,5,6,7"
    for stage, expected, render in (("sft-eval", "2,3,4,5,6", "6"), ("both", inventory, "7")):
        env = {"CUDA_VISIBLE_DEVICES": inventory}
        run.configure_stage_gpus(env, spec, stage)
        assert env["CUDA_VISIBLE_DEVICES"] == expected
        assert env["MUJOCO_EGL_DEVICE_ID"] == render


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
    env = {"CUDA_VISIBLE_DEVICES": "2,4,6,7,8"}
    assert configure_egl(env, {"render_gpu": 4}) == 8
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert render_options(SimpleNamespace(render_backend="egl")) == {"render_gpu_device_id": 8}
    assert render_options(SimpleNamespace()) == {}


def test_require_five_gpu_devices(monkeypatch):
    cards = [SimpleNamespace(platform="gpu") for _ in range(5)]
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(local_devices=lambda: cards))
    assert require_gpus(5) == cards
    with pytest.raises(RuntimeError, match="4 张"):
        require_gpus(4)
    cards[-1].platform = "cpu"
    with pytest.raises(RuntimeError, match="5 张"):
        require_gpus(5)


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


def stub_teacher(monkeypatch, commands, *, fixed=False):
    from expo_ft.subtasks import Teacher

    candidate = {"subtasks": [dict(subtask_id=key, instruction=value) for key, value in commands.items()]}
    audit = dict(complete=True, reason="Separate stages.", checks=[
        dict(subtask_id=key, preserved=True, reason="Verified.") for key in commands
    ])
    replies = iter([audit] if fixed else [candidate, audit])
    def fake_teacher(*args, **kwargs):
        return Teacher(*args, **kwargs, request=lambda *unused: next(replies))

    monkeypatch.setattr("expo_ft.subtasks.Teacher", fake_teacher)
    return candidate


def test_both_previews_then_requires_exact_menu_approval(tmp_path, monkeypatch, capsys):
    spec = run.load_config(CONFIGS / "libero90_task28.json")
    main = spec["task"]["main_command"]
    commands = {
        "Z_ALIGN": "move the gripper in front of the top drawer of the cabinet",
        "A_PUSH": "push the top drawer of the cabinet closed",
    }
    stub_teacher(monkeypatch, commands)
    monkeypatch.setenv("RSI_TEACHER_PROXY", "http://127.0.0.1:8080")
    monkeypatch.setenv("RSI_TEACHER_BUDGET", str(tmp_path / "budget.json"))
    manifest = dict(experiment=spec, openpi_root=str(tmp_path), commands={"both": ["train"]})
    stage_dir = tmp_path / "runs/both"
    calls = []

    def train(command, *, env, **unused):
        from expo_ft.subtasks.teacher import require_v4_menu_approval

        approval = env["RSI_V4_MENU_APPROVAL"]
        assert require_v4_menu_approval(stage_dir, main, approval) == {"MAIN": main, **commands}
        with pytest.raises(ValueError, match="确认"):
            require_v4_menu_approval(stage_dir, main, None)
        calls.append(command)
        (stage_dir / "evaluation.json").write_text("{}")

    monkeypatch.setattr(run.subprocess, "run", train)
    assert run.run_stage("both", tmp_path, manifest, resume=False) is None
    review = json.loads((stage_dir / "menu-review.json").read_text())
    assert review["main_command"] == main
    assert [row["subtask_id"] for row in review["subtasks"]] == list(commands)
    preview = capsys.readouterr().out
    assert main in preview and commands["Z_ALIGN"] in preview and commands["A_PUSH"] in preview
    assert not calls and not (tmp_path / "both.complete.json").exists()

    with pytest.raises(ValueError, match="确认"):
        run.run_stage("both", tmp_path, manifest, resume=False, menu_approval="0" * 64)
    assert run.run_stage("both", tmp_path, manifest, resume=True) is None
    assert not calls

    menu_path, = (stage_dir / "menus").glob("*.json")
    original = menu_path.read_text()
    edited = json.loads(original)
    edited["subtask_order"].reverse()
    menu_path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="确认"):
        run.run_stage("both", tmp_path, manifest, resume=True, menu_approval=review["approval"])
    assert not calls

    menu_path.write_text(original)
    run.run_stage("both", tmp_path, manifest, resume=True, menu_approval=review["approval"])
    assert calls == [["train", "--resume"]]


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
    from expo_ft.env import libero_gpu
    task = SimpleNamespace(render_backend="egl", fsdp_devices=5, render_gpu=4, infer_gpu=0)
    wrapper = SimpleNamespace(sim=SimpleNamespace(_render_context_offscreen=SimpleNamespace(
        gl_ctx=SimpleNamespace(make_current=lambda: None))))
    gl = SimpleNamespace(GL_VENDOR=1, GL_RENDERER=2, glGetString=lambda key: b"Mesa")
    monkeypatch.setitem(sys.modules, "OpenGL", SimpleNamespace(GL=gl))
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(local_devices=lambda: []))
    monkeypatch.setenv("RSI_RENDER_REPORT", str(tmp_path / "renderer.json"))
    with pytest.raises(RuntimeError, match="NVIDIA EGL"):
        libero_gpu.record_renderer(task, wrapper)
    assert not (tmp_path / "renderer.json").exists()


@pytest.fixture
def launch(tmp_path, monkeypatch):
    # Stub the large platform inputs. Keep actual configs, receipts and manifest hashing.
    demo_root = tmp_path / "demos"
    official = tmp_path / "official"
    (official / "params").mkdir(parents=True)
    norm = official / "assets/physical-intelligence/libero/norm_stats.json"
    norm.parent.mkdir(parents=True)
    norm.write_bytes(b"stats")
    demo_hashes = {}
    for name in ("libero90_task28", "pro_swap_task5"):
        task = run.load_config(CONFIGS / f"{name}.json")["task"]
        demo = demo_root / task["demo_path"]
        demo.parent.mkdir(parents=True, exist_ok=True)
        demo.write_bytes(task["main_command"].encode())
        demo_hashes[demo] = task["demo_sha256"]
    real_sha256 = run.sha256
    monkeypatch.setattr(run, "sha256", lambda path: demo_hashes[path] if path in demo_hashes else real_sha256(path))
    monkeypatch.setattr(run, "verify_official", lambda directory, assets: None)
    revision = run.load_config(CONFIGS / "pro_swap_task5.json")["openpi_revision"]

    def git(repo, cmd, *args):
        if cmd == "status":
            return ""
        if cmd == "show":
            return (repo / args[0].split(":", 1)[1]).read_text().strip()
        return "revision" if repo == run.ROOT else revision

    monkeypatch.setattr(run, "git", git)
    monkeypatch.setenv("RSI_TEACHER_PROXY", "http://127.0.0.1:8080")
    monkeypatch.setenv("RSI_TEACHER_BUDGET", str(tmp_path / "budget.json"))

    def invoke(name, stage, output, *options):
        monkeypatch.setattr(sys, "argv", ["run", str(CONFIGS / f"{name}.json"), stage, "--output", str(output),
                                          "--demo-root", str(demo_root), "--official-checkpoint", str(official),
                                          *map(str, options)])
        run.main()

    return invoke


def write_evaluation(output, task, stage, successes):
    sft_only = stage == "sft-eval"
    init_ids = task["train_init_ids"][:10] if sft_only else task["test_init_ids"]
    trials = [dict(init_id=init_id, success=index < successes, command=task["main_command"], steps=60)
              for index, init_id in enumerate(init_ids)]
    result = dict(tasks={task["id"]: dict(trials=trials, successes=successes, episodes=len(trials))},
                  split="train" if sft_only else "test", sft_only=sft_only, teacher_calls=0)
    name = "sft-evaluation.json" if sft_only else "evaluation.json"
    (output / "runs" / stage / name).write_text(json.dumps(result))


def test_guided_probe_pairs_all_ten_trials_even_when_sft_gate_fails(launch, tmp_path, monkeypatch):
    task = run.load_config(CONFIGS / "libero90_task28.json")["task"]
    output = tmp_path / "probe"
    stages = []

    def invoke(cmd, **kwargs):
        if "scripts.libero_v3.sft" in cmd:
            params = Path(json.loads(Path(cmd[-1]).read_text())["sft_final_params"])
            params.mkdir(parents=True)
            (params / "weights").write_bytes(b"sft")
            return
        stage = next(arg.split("=")[1] for arg in cmd if arg.startswith("--run_name="))
        stages.append(stage)
        assert "--libero_sft_only" in cmd
        if stage == "sft-eval":
            assert "--libero_sft_guided" not in cmd
            write_evaluation(output, task, stage, 1)
            return
        assert stage == "sft-guided" and "--libero_sft_guided" in cmd
        assert kwargs["env"]["RSI_TEACHER_TRANSPORT"] == "platform_proxy"
        trials = [dict(init_id=i, success=i in (1, 2), command=task["main_command"], steps=9,
                       block_prompts=[dict(step=0, instruction="Reach handle." if i else "reach  handle", queried=True),
                                      dict(step=5, instruction="push drawer", queried=True)])
                  for i in range(10)]
        result = dict(tasks={task["id"]: dict(trials=trials, successes=2, episodes=10)},
                      split="train", sft_only=True, teacher_calls=20, policy="official_pi05_libero")
        (output / "runs/sft-guided/sft-evaluation.json").write_text(json.dumps(result))

    monkeypatch.setattr(run.subprocess, "run", invoke)
    source = tmp_path / "original-sft"
    launch("libero90_task28", "sft", source)
    original_git = run.git

    def working_copy(repo, cmd, *args):
        if repo == run.ROOT and cmd == "status":
            return "M expo_ft/subtasks/teacher.py"
        if repo == run.ROOT and cmd == "diff":
            return "teacher patch"
        return original_git(repo, cmd, *args)

    monkeypatch.setattr(run, "git", working_copy)
    receipt = source / "sft.complete.json"
    for _ in range(2):
        launch("libero90_task28", "sft-guided", output, "--sft-receipt", receipt)
    assert json.loads((output / "run-manifest.json").read_text())["probe_diff_sha256"]
    proof = json.loads((output / "sft-guided.complete.json").read_text())
    assert proof["policy"] == "official_pi05_libero"
    assert "sft_params_sha256" not in proof
    with pytest.raises(ValueError, match="已提交"):
        launch("libero90_task28", "baseline", output, "--sft-receipt", receipt)
    assert stages == ["sft-eval", "sft-guided"]
    directory = output / "runs/sft-guided"
    summary = json.loads((directory / "guidance-summary.json").read_text())
    assert (summary["guided_only"], summary["baseline_only"], summary["success_rate_delta"]) == (2, 1, 0.1)
    assert (summary["total"], summary["unique"], summary["repeats"]) == (20, 2, 18)
    assert [(s["count"], s["episodes"], s["successful_episodes"]) for s in summary["commands"]] == [
        (10, 10, 2), (10, 10, 2)]
    candidate = json.loads((directory / "menu-candidate.json").read_text())
    assert [row["instruction"] for row in candidate["subtasks"]] == ["reach  handle", "push drawer"]
    assert not (output / "runs/both").exists()


@pytest.mark.parametrize("name,gate_successes", [("libero90_task28", 3), ("pro_swap_task5", 9)])
def test_all_trains_each_task_from_its_own_demos_and_shares_sft_between_arms(name, gate_successes, launch, tmp_path,
                                                                       monkeypatch):
    spec = run.load_config(CONFIGS / f"{name}.json")
    expected_task = spec["task"]
    output = tmp_path / name
    stages = []

    def train(command, *, env, **kwargs):
        if "scripts.libero_v3.sft" in command:
            stages.append("sft")
            source = json.loads(Path(command[-1]).read_text())
            tasks = json.loads(Path(source["task_manifest"]).read_text())["tasks"]
            assert len(tasks) == 1
            assert tasks[0]["id"] == expected_task["id"]
            assert tasks[0]["main_command"] == expected_task["main_command"]
            assert tasks[0]["demo_ids"] == expected_task["demo_ids"] == list(range(30))
            assert Path(tasks[0]["demo_path"]) == tmp_path / "demos" / expected_task["demo_path"]
            assert Path(source["official_params"]) == tmp_path / "official/params"
            assert source["experiment"]["fsdp_devices"] == 5
            assert source["experiment"]["sft"]["batch_size"] == 65
            params = Path(source["sft_final_params"])
            params.mkdir(parents=True)
            (params / "shard").write_text(expected_task["id"])
            return
        arm = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--run_name="))
        stages.append(arm)
        receipt = json.loads((output / "sft.complete.json").read_text())
        params = Path(receipt["artifact"])
        assert receipt["params_sha256"] == run.checkpoint_sha256(params)
        assert (params / "shard").read_text() == expected_task["id"]
        assert f"--config.pi05_weight_loader_path={params}" in command
        assert env["MUJOCO_GL"] == "egl"
        write_evaluation(output, expected_task, arm, gate_successes if arm == "sft-eval" else 0)

    monkeypatch.setattr(run.subprocess, "run", train)
    candidate = stub_teacher(monkeypatch, {
        "PREP": "First action stage for the mocked menu.",
        "FINISH": "Do the rest from the intermediate state.",
    }, fixed=True)
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(json.dumps(candidate))
    launch(name, "all", output, "--render-gpu", 0, "--menu-candidate", candidate_path)
    assert stages == ["sft", "sft-eval", "baseline"]
    assert not (output / "both.complete.json").exists()
    review = json.loads((output / "runs/both/menu-review.json").read_text())
    launch(name, "both", output, "--render-gpu", 0, "--approve-menu", review["approval"])
    launch(name, "all", output, "--render-gpu", 0)
    assert stages == ["sft", "sft-eval", "baseline", "both"]
    assert (output / "paired-evaluation.json").is_file()
    manifest = json.loads((output / "run-manifest.json").read_text())
    task = json.loads((output / "task.json").read_text())["tasks"][0]
    assert task["bddl_sha256"] == spec["environment_provenance"]["bddl_sha256"]
    assert task["init_sha256"] == spec["environment_provenance"]["init_sha256"]
    assert task["render_gpu"] == 0 and task["physics"] == "native" and task["fsdp_devices"] == 5
    norm = tmp_path / "official/assets/physical-intelligence/libero/norm_stats.json"
    assert manifest["norm_sha256"] == run.sha256(norm)
    proof = json.loads((output / "sft.complete.json").read_text())
    assert manifest["sft_final_params"] == proof["artifact"]
    assert manifest["sft_identity"] == proof["sft_identity"]
    assert manifest["sft_params_sha256"] == proof["params_sha256"]
    gate = json.loads((output / "sft-eval.complete.json").read_text())
    assert gate["sft_params_sha256"] == proof["params_sha256"]
    assert (gate["passed"], gate["successes"], gate["episodes"]) == (True, gate_successes, 10)
    assert (gate["min_successes"], gate["max_successes"]) == (3, 9)


@pytest.mark.parametrize("successes", [2, 10])
def test_failed_sft_gate_blocks_online_stages_including_resume(successes, launch, tmp_path, monkeypatch):
    name = "libero90_task28"
    task = run.load_config(CONFIGS / f"{name}.json")["task"]
    output = tmp_path / name
    stages = []

    def execute(command, **kwargs):
        if "scripts.libero_v3.sft" in command:
            stages.append("sft")
            source = json.loads(Path(command[-1]).read_text())
            params = Path(source["sft_final_params"])
            params.mkdir(parents=True)
            (params / "shard").write_text("SFT parameters")
        else:
            assert "--run_name=sft-eval" in command
            stages.append("sft-eval")
            write_evaluation(output, task, "sft-eval", successes)

    monkeypatch.setattr(run.subprocess, "run", execute)
    with pytest.raises(SystemExit, match=f"{successes}/10"):
        launch(name, "all", output)
    launch(name, "sft-eval", output)
    for stage in ("baseline", "both"):
        with pytest.raises(SystemExit, match=f"{successes}/10"):
            launch(name, stage, output, "--resume")
    assert stages == ["sft", "sft-eval"]
    gate = json.loads((output / "sft-eval.complete.json").read_text())
    assert (gate["passed"], gate["successes"], gate["episodes"]) == (False, successes, 10)
    assert not (output / "baseline.complete.json").exists()
    assert not (output / "both.complete.json").exists()

    # Even a matching result-file digest cannot move a completion to different SFT weights.
    gate["sft_params_sha256"] = "a" * 64
    (output / "sft-eval.complete.json").write_text(json.dumps(gate))
    with pytest.raises(ValueError, match="回执"):
        launch(name, "baseline", output)


def test_legacy_book_sft_reuse_only_for_book_task_including_resume(launch, tmp_path, monkeypatch):
    # These are the original fields in the V3 receipt. The mounted path can differ.
    digest = "acb885508bb7ece546ea790691e1ba2cc75e158c3c2d2b834fc8fac0936a9e40"
    receipt = tmp_path / "v3-book.complete.json"
    original = "/trisol/output/rsi-pro-book-v3-r1-seed42/sft/pi05_libero/libero-pro-10-swap-task5-v3-r1-seed42/999/params"
    receipt.write_text(json.dumps(dict(stage="sft", artifact=original, params_sha256=digest)))
    moved = tmp_path / "mounted-book/params"
    moved.mkdir(parents=True)
    (moved / "shard").write_bytes(b"stand-in for the archived book weights")
    actual_tree = run.checkpoint_sha256
    monkeypatch.setattr(run, "checkpoint_sha256", lambda path: digest if path == moved else actual_tree(path))
    monkeypatch.setattr(run.subprocess, "run", lambda *args, **kwargs: pytest.fail("unexpected training launch"))
    options = ("--sft-receipt", receipt, "--sft-params", moved)
    book = tmp_path / "book-run"
    launch("pro_swap_task5", "prepare", book, *options)
    manifest = json.loads((book / "run-manifest.json").read_text())
    assert manifest["sft_final_params"] == str(moved)
    assert manifest["experiment"]["fsdp_devices"] == 5
    assert manifest["sft_identity"]["fsdp_devices"] == 4
    assert manifest["sft_identity"]["sft"]["batch_size"] == 64
    assert not (book / "runs").exists()
    normalized = book / "sft.complete.json"
    launch("pro_swap_task5", "prepare", book)
    drawer_spec = run.load_config(CONFIGS / "libero90_task28.json")
    norm = tmp_path / "official/assets/physical-intelligence/libero/norm_stats.json"
    assets_lock = run.ROOT / "configs/experiments/libero_v3/pi05-libero-assets.json"
    drawer_identity = run.sft_identity(drawer_spec, run.sha256(norm), run.sha256(assets_lock))
    drawer_params = tmp_path / "drawer-weights"
    drawer_params.mkdir()
    (drawer_params / "shard").write_bytes(b"drawer weights")
    drawer_receipt = tmp_path / "drawer.complete.json"
    drawer_receipt.write_text(json.dumps(dict(stage="sft", artifact=str(drawer_params),
                                              params_sha256=actual_tree(drawer_params), sft_identity=drawer_identity)))
    drawer = tmp_path / "drawer-run"
    launch("libero90_task28", "prepare", drawer, "--sft-receipt", drawer_receipt)
    for proof in (receipt, normalized):
        with pytest.raises(ValueError, match="SFT|任务|身份|权重|回执"):
            launch("libero90_task28", "baseline", drawer, "--resume", "--sft-receipt", proof, "--sft-params", moved)
        assert not (drawer / "baseline.complete.json").exists()
