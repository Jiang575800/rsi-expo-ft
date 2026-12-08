"""用微型 Orbax 权重验证第四版官方策略加载及首个候选的执行路径。"""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("openpi.training.config")
from flax import nnx
import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
from openpi.models import pi0_config, tokenizer
from openpi.shared import normalize

from configs.model.expo_ft_libero_v4_config import get_config
from expo_ft.agents.alg.expo_ft import EXPOLearner
from expo_ft.agents.vla.pi05 import build_pi05


class TinyPolicy(nnx.Module):
    def __init__(self):
        self.weight = nnx.Param(jnp.zeros(1))

    def sample_actions(self, rng, observation, *, train, num_samples):
        values = self.weight.value + jnp.arange(num_samples)
        return jnp.broadcast_to(values[:, None, None], (num_samples, 10, 32))


@pytest.fixture
def official(tmp_path, monkeypatch):
    cfg = get_config()
    cfg.pi05_lora = False
    cfg.pi05_weight_loader_path = str(tmp_path / "params")
    cfg.pi05_assets_dir = str(tmp_path / "assets")
    cfg.pi05_asset_id = "physical-intelligence/libero"
    ones = np.ones(7)
    normalize.save(tmp_path / "assets" / cfg.pi05_asset_id, {
        "actions": normalize.NormStats(mean=np.zeros(7), std=ones, q01=-ones, q99=ones)
    })
    monkeypatch.setattr(pi0_config.Pi0Config, "create", lambda self, rng: TinyPolicy())
    # 测试不下载分词器，保持其余 LIBERO 输入输出流程不变。
    tokens = SimpleNamespace(tokenize=lambda *args: (np.ones(2, np.int32), np.ones(2, bool)))
    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", lambda *args, **kwargs: tokens)
    return cfg


def build(cfg, **params):
    with ocp.PyTreeCheckpointer() as writer:
        writer.save(cfg.pi05_weight_loader_path, {"params": params})
    return build_pi05(cfg, 42, None, None, None, False, "close drawer", official_libero=True)


def test_official_pi05_uses_restored_first_candidate(official):
    actor, state, _, kwargs, metadata = build(official, weight=np.array([0.25], np.float32))
    assert actor.model_config.paligemma_variant == "gemma_2b"
    assert actor.model_config.action_expert_variant == "gemma_300m"
    actor.action_dim = 7
    frame = np.full((224, 224, 3), 127, np.uint8)
    runner = SimpleNamespace(
        actor=actor, rng=jax.random.PRNGKey(42), action_dim=7, state_dim=8, critic_task_count=0,
        resize_size=224, action_horizon=metadata["action_horizon"], N=kwargs["N"],
        critic_camera_keys=("base_0_rgb", "left_wrist_0_rgb"), replace=SimpleNamespace,
        _infer_cache=dict(actor_train_state=actor.inference_state(state), batch_encoder_params={"x": 1},
                          edit_actor_params={"x": 1}, target_critic_params={"x": 1}),
    )
    actions, _, _ = EXPOLearner.sample_actions(
        runner, dict(image=frame, wrist_image=frame, state=np.zeros(8), prompt="push drawer"),
        only_base_actions=True,
    )
    np.testing.assert_allclose(actions, np.full((10, 7), 0.25), atol=1e-5)


def test_official_pi05_rejects_lora_checkpoint_even_if_base_weights_match(official):
    with pytest.raises(ValueError, match="lora"):
        build(official, weight=np.ones(1), lora_a=np.zeros(1))


@pytest.mark.parametrize("field,value", [
    ("pi05_lora", True),
    ("pi05_config_name", "pi05_base"),
    ("pi05_asset_id", "other"),
    ("pi05_assets_dir", "/wrong/assets"),
])
def test_official_pi05_rejects_incompatible_settings(official, field, value):
    setattr(official, field, value)
    with pytest.raises(ValueError, match="pi05_libero"):
        build(official, weight=np.ones(1))
