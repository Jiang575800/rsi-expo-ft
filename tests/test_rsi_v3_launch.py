import json
from pathlib import Path
import unittest

from scripts.libero_v3 import run


CONFIG = Path(__file__).resolve().parents[1] / "configs/experiments/libero_v3/task60.json"


class ExperimentLaunchTest(unittest.TestCase):
    def test_fixed_single_task_and_matched_commands(self):
        spec = run.load_config(CONFIG)
        commands = run.build_commands(spec, Path("/tmp/rsi-v3-review"))
        self.assertEqual(len(spec["task"]["demo_ids"]), 30)
        self.assertEqual(len(spec["task"]["test_init_ids"]), 30)
        self.assertEqual(spec["sft"]["batch_size"], 64)
        self.assertEqual(spec["teacher"]["menu_audit_retries"], 1)
        for arm in ("sft-eval", "baseline", "both"):
            with self.subTest(arm=arm):
                self.assertIn("--config.pi05_weight_loader_path=/tmp/rsi-v3-review/sft/pi05_libero/libero90-task60-v3-r1-seed42/999/params", commands[arm])
                self.assertIn("--libero_eval_episodes=30", commands[arm])
                self.assertIn("--libero_experiment_v3", commands[arm])
        self.assertIn("--libero_sft_only", commands["sft-eval"])
        self.assertNotIn("--decision_enabled", commands["baseline"])
        self.assertIn("--decision_enabled", commands["both"])
        self.assertIn("--hindsight_enabled", commands["both"])
        for arm in ("baseline", "both"):
            for flag in ("--update_type=episode", "--num_updates=4", "--num_batch=1",
                         "--utd_ratio=20", "--batch_size=64", "--sub_batch_size=16"):
                self.assertIn(flag, commands[arm])
            self.assertFalse(any(arg.startswith("--step_interval=") for arg in commands[arm]))

    def test_updates_per_episode_follow_the_task_manifest(self):
        spec = run.load_config(CONFIG)
        spec["online"]["updates_per_episode"] = 3
        run.validate_config(spec)
        self.assertIn("--num_updates=3", run.build_commands(spec, Path("/tmp/other-task"))["both"])
        spec["online"]["updates_per_episode"] = 0
        with self.assertRaises(ValueError):
            run.validate_config(spec)

    def test_rejects_duplicate_demos_and_overlapping_eval(self):
        spec = json.loads(CONFIG.read_text())
        spec["task"]["demo_ids"][-1] = spec["task"]["demo_ids"][0]
        with self.assertRaisesRegex(ValueError, "示范"):
            run.validate_config(spec)
        spec = json.loads(CONFIG.read_text())
        spec["task"]["test_init_ids"][-1] = spec["task"]["train_init_ids"][0]
        with self.assertRaisesRegex(ValueError, "初态"):
            run.validate_config(spec)


def test_asset_lock_detects_same_size_corruption(tmp_path):
    import pytest

    pytest.importorskip("google_crc32c")
    official = tmp_path / "official"
    official.mkdir()
    params = official / "manifest.ocdbt"
    params.write_bytes(b"123456789")
    lock = {"objects": {"manifest.ocdbt": {"bytes": 9, "crc32c": "4waSgw=="}}}
    run.verify_official(official, lock)
    initial = run.checkpoint_sha256(official)
    params.write_bytes(b"123456780")
    assert run.checkpoint_sha256(official) != initial
    with pytest.raises(ValueError, match="CRC32C"):
        run.verify_official(official, lock)


def test_offline_and_online_pi05_keep_the_same_adapters(monkeypatch):
    import pytest

    pytest.importorskip("openpi.training.config")
    from flax import nnx
    import jax.numpy as jnp

    from configs.model.expo_ft_libero_v3_config import get_config
    from expo_ft.utils import train_utils
    from scripts.libero_v3.sft import make_sft_config

    spec = run.load_config(CONFIG)
    output = Path("/tmp/rsi-v3-test")
    official = output / "official"
    manifest = {"experiment": spec, "official_params": str(official / "params"),
                "official_assets": str(official / "assets"), "sft_checkpoint_root": str(output / "sft")}
    offline = make_sft_config(manifest, "rsi-v3/test")
    online_settings = get_config()
    online_settings.pi05_weight_loader_path = str(run.final_sft_params(spec, output))
    online_settings.pi05_assets_dir = manifest["official_assets"]
    online_settings.pi05_asset_id = spec["sft"]["asset_id"]
    _, online, _, _ = train_utils.build_pi05_config(online_settings)
    assert offline.model == online.model
    assert offline.model.paligemma_variant == "gemma_2b_lora"
    assert offline.model.action_expert_variant == "gemma_300m_lora"
    assert offline.ema_decay is online.ema_decay is None
    assert offline.num_train_steps == 1000 and offline.batch_size == 64
    assert offline.weight_loader.params_path == manifest["official_params"]
    assert online.weight_loader.require_complete
    assert offline.data.assets == online.data.assets

    state = nnx.State({"lora_a": nnx.Param(jnp.zeros(1)), "kernel": nnx.Param(jnp.zeros(1))})
    assert set(state.filter(offline.trainable_filter)) == {"lora_a"}
    assert set(state.filter(online.trainable_filter)) == {"lora_a"}
    monkeypatch.setattr(train_utils, "_restore_pi05_params", lambda _: {"kernel": jnp.zeros(1)})
    assert set(online.weight_loader.load({"kernel": jnp.zeros(1), "lora_a": jnp.zeros(1)})) == {"kernel"}
