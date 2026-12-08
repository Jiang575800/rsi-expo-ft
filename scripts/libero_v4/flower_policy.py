"""任务 28 的 FlowerVLA 推理适配器。输入为 LIBERO 原始 OpenGL 方向的双路 RGB。"""

import os
import sys
from pathlib import Path

ROOT = Path(os.environ["FLOWER_RUNTIME"]).resolve()
sys.path[:0] = [
    str(ROOT / "torch5090"),
    str(ROOT / "site"),
    str(ROOT / "flower_vla_calvin-main"),
]
os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / "hfcache/modules"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from flower.models.flower import FLOWERVLA
from omegaconf import OmegaConf
from safetensors.torch import load_file
from torchvision.transforms import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor
from transformers.modeling_utils import no_init_weights


class _Flower(FLOWERVLA):
    def _setup_vlm(self, vlm_path, freeze_vision_tower, freeze_florence):
        # 发布包包含视觉塔和语言编码器全部参数，不必再下载 Florence 的原始权重。
        local = {"local_files_only": True, "trust_remote_code": True}
        self.processor = AutoProcessor.from_pretrained(vlm_path, **local)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.add_special_tokens({"additional_special_tokens": ["<Flow>"]})
        self.flow_id = self.tokenizer.convert_tokens_to_ids("<Flow>")
        if self.flow_id != 51289 or len(self.tokenizer) != 51290:
            raise ValueError("Florence <Flow> 词表与检查点不符")
        cfg = AutoConfig.from_pretrained(vlm_path, **local)
        cfg.text_config.vocab_size = cfg.vocab_size = len(self.tokenizer)
        self.vlm = AutoModelForCausalLM.from_config(
            cfg,
            trust_remote_code=True,
            attn_implementation="eager",
            torch_dtype=torch.float32,
        )
        del self.vlm.language_model.model.decoder
        del self.vlm.language_model.lm_head
        self.vlm_token_dropout = torch.nn.Dropout(self.token_dropout)


def _construct(weights_dir):
    cfg = OmegaConf.load(Path(weights_dir) / "config.json")
    kwargs = {k: cfg.model[k] for k in cfg.model if not k.startswith("_")}
    kwargs.update(
        load_pretrained=False,
        pretrained_model_path=None,
        vlm_path=str(ROOT / "florence"),
    )
    if (
        cfg.libero_benchmark != "libero_90"
        or kwargs["act_window_size"] != 10
        or kwargs["action_dim"] != 7
    ):
        raise ValueError("需要 FlowerVLA LIBERO-90 的十步七维检查点")
    with no_init_weights():
        model = _Flower(**kwargs)
    return model, cfg.datamodule.transforms.val


def _key(name):
    return (
        name.replace("vlm.language_encoder.", "vlm.language_model.model.encoder.")
        .replace("vlm.language_shared.", "vlm.language_model.model.shared.")
        .replace(
            "vlm.language_final_logits_bias", "vlm.language_model.final_logits_bias"
        )
        .replace(".mlp.c_fc1.", ".mlp.fc1.")
        .replace(".mlp.c_fc2.", ".mlp.fc2.")
        .replace(".mlp.c_proj.", ".mlp.proj.")
    )


class FlowerPolicy:
    def __init__(self, weights_dir):
        self.model, self.transforms = _construct(weights_dir)
        original = load_file(str(Path(weights_dir) / "model.safetensors"), device="cpu")
        state = {_key(k): v for k, v in original.items()}
        if len(state) != len(original):
            raise ValueError("检查点名称映射发生冲突")
        self.model.load_state_dict(state, strict=True, assign=True)
        self.model.eval().requires_grad_(False).to("cuda")
        # 官方类的 <Flow> 张量不在 state_dict 中，需在加载后从已训练词表恢复。
        embedding = self.model.vlm.get_input_embeddings().weight
        self.model.prompt_embeds = (
            embedding[self.model.flow_id].detach().reshape(1, 1, -1)
        )

    def reset(self, seed):
        self.model.reset()
        torch.manual_seed(int(seed))

    def _image(self, image, name):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("需要 HWC uint8 RGB 图像")
        resize, _scale, norm = self.transforms[name]
        x = (
            torch.from_numpy(np.array(image, order="C", copy=True))
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        x = F.resize(x, resize.size, antialias=resize.antialias)
        x = F.normalize(x.float().div(255), list(norm.mean), list(norm.std))
        return x.unsqueeze(0).to("cuda")

    @torch.inference_mode()
    def predict(self, front, wrist, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("需要非空英文指令")
        rgb = {
            "rgb_static": self._image(front, "rgb_static"),
            "rgb_gripper": self._image(wrist, "rgb_gripper"),
        }
        # 直接调用 forward 更新语言和噪声，绕过默认十步的 step 缓存。由调用方截取前五步。
        actions = (
            self.model({"rgb_obs": rgb}, {"lang_text": prompt})[0].float().cpu().numpy()
        )
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise ValueError("FlowerVLA 输出维度或数值异常")
        return actions
