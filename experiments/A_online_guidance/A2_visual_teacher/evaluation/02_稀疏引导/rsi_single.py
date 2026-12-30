"""任务 1 的单卡冻结推理。权重、原始清单及历史 A/A 输入均只读。"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

ROOT = Path("/trisol/output")
BASE = ROOT / "rsi-task2-sol-1209"
CODE = ROOT / "rsi-next-task5-prep-1210/mixed-sft-holdout-30/code"
HOLDOUT = ROOT / "rsi-holdout-1212"
PARAMS = HOLDOUT / "task1-transfer/params"
ORIGINAL = ROOT / "rsi-task1-zero-api-1213"
ENGINE = ORIGINAL / "后续阶段"
ASSETS = BASE / "assets/official/assets"
ASSET_ID = "physical-intelligence/libero"
WEIGHTS = "654daa75ecf87cefef88bac3cc14864d66e8771a9357c8dc736cd5cbdfef8775"
MANIFEST = "fe0914989b5e1304428e310dffece57b55c37d012d48cd663a91b25147210406"
NORM = "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84"
SOURCES = {
    "expo_ft/agents/vla/pi05.py": "70230e1129768799efe9c90aff8961c782c3a04085a5064c694c8e213ef2105f",
    "expo_ft/agents/alg/expo_ft.py": "016d771c8e969ad2cb4f47371b63bbcb72027ed1e7e4b4b760140b9edbf2b2e5",
    "expo_ft/agents/alg/batch_utils.py": "0951649c4d70a084ccb47d269106e102c868da2b2a166ee61b0ce3a325045235",
    "expo_ft/env/libero_gpu.py": "5ece6235aa84be3c0191307336bcf032e35e4db7d5daecddb5e3179f978feb29",
    "expo_ft/env/libero_pro_adapter.py": "05b383b7f534cc761ed7bc31e737ef454ac4eb9386a01973f3688f864d5f155d",
    "expo_ft/utils/train_utils.py": "f1c3ac5e55c7eb7ff17ba48a8c2ac36b1f7a8b262b69910ef5e2fc0e9565fa7b",
    "configs/model/expo_ft_libero_v4_config.py": "8f736e0078dbf0d56ee4c9f95557f0d289e4a41740284a714eaf42d975cca2ba",
    "configs/model/expo_ft_libero_v3_config.py": "9f2e24c4a1e25aca7d46f33c15909f33c1a0085f4a909c6ad5196be6584a68d1",
    "configs/model/expo_ft_libero_config.py": "4f72f01b8bf82d2ff88bd11528482c5fd29e1ba0816b4714924bc1c8afb5ddc1",
    "configs/model/expo_ft_pi_config.py": "889bbae2cde16618d3069b27db557b9973965f1cc1c18feb4a1a9c43d004eb9a",
    "scripts/libero_v3/run.py": "9d4fe8612050022790319a4a5abfe8e3a1d562afe64d017dcf3691e82bafe175",
    "scripts/libero_v4/run.py": "f0bb5feec40d5b67d1b1d9c468aadc9c3e2e80bdfcb61ac32838680463aea5d3",
}
MODULES = {
    "task1_zero_api.py": "04a9258fb9b7e92cc4b8f6dc3dbe74bb2e11989f2ca8439344513f1c236103de",
    "task1_zero_api_core.py": "9eb21ea18eb7767048bbd02ee60402ac32e66cd52bf15282aea21319d14cbf59",
    "task1_zero_api_metrics.py": "bd2564fe59c56870ac91f0a67cf658f8b9951ac73451a1cf85400f12da4abc9c",
}
CASES = {
    "36-42-100": "9c583862bef1359ce8041d6831bf0af8ab4c36865808b781df465aab1e4d5868",
    "48-42-095": "4cdb7729ec0e7640f4f1dbe4645c110b5ab64b4bd905050ce3b81f49c5cc2252",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"摘要不符 {path}")
    return data


def task_config(path):
    task, = json.loads(checked(path, MANIFEST))["tasks"]
    require(task["id"] == "libero90_task_1" and task["physics"] == "native"
            and task["render_backend"] == "egl" and task["settle_steps"] == 10
            and task["train_max_episode_steps"] == task["eval_max_episode_steps"] == 250
            and task["train_init_ids"] == list(range(14))
            and task["test_init_ids"] == list(range(20, 50)), "清单初态或仿真配置异常")
    task.update(fsdp_devices=1, render_gpu=0, infer_gpu=0, image_size=256, control_hz=20)
    return SimpleNamespace(**task)


def configure():
    """启动器须在进入 Python 前设置好 EGL 的 LD_LIBRARY_PATH。"""
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    require(gpu.isdecimal() and os.getenv("MUJOCO_EGL_DEVICE_ID", gpu) == gpu,
            "单卡需要一个数字 CUDA_VISIBLE_DEVICES，EGL 须同卡")
    require(os.getenv("EXPO_FSDP_DEVICES", "1") == "1", "需要单卡 FSDP")
    os.environ.update(
        CUDA_VISIBLE_DEVICES=gpu, EXPO_FSDP_DEVICES="1", CUDA_DEVICE_ORDER="PCI_BUS_ID",
        MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=gpu, PYOPENGL_PLATFORM="egl",
        JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_ENABLE_COMPILATION_CACHE="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        PYNPUT_BACKEND="dummy", MPLBACKEND="Agg", WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false", OPENPI_DATA_HOME=str(BASE / "assets/openpi-cache"),
        LIBERO_CONFIG_PATH=str(BASE / "runtime/libero-config"),
    )
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(BASE / "runtime/nvidia-user/10_nvidia.json"))
    os.environ.setdefault("RSI_RENDER_REPORT", str(Path(os.getenv("GUIDE_OUTPUT", ".")) / "渲染回执.json"))
    sys.path[:0] = list(map(str, (
        ENGINE, BASE / "runtime/cv2-headless", CODE, BASE / "assets/libero",
        BASE / "assets/openpi/src", BASE / "assets/openpi/packages/openpi-client/src",
        BASE / "assets/lerobot",
    )))


@dataclass(frozen=True)
class Factory:
    config: object
    split: str = "test"

    def for_split(self, split):
        require(split in ("test", "train"), "需明确选择训练或测试初态")
        return replace(self, split=split)

    def __call__(self):
        from expo_ft.env.libero_pro_adapter import LiberoProEnv
        # 原适配器核对 BDDL、初态文件、NVIDIA EGL 回执与 JAX 卡数。
        env = LiberoProEnv(self.config, split=self.split, seed=42)
        if env.main_command != self.config.main_command or env.max_episode_steps != 250:
            env.close()
            raise ValueError("仿真主令或时限不符")
        return env


@dataclass(frozen=True)
class FrozenAgent:
    actor: object
    state: object
    rng: object
    action_dim = 7
    resize_size = 224
    N = 8

    def replace(self, **changes):
        return replace(self, **changes)

    def sample_actions(self, observations, only_base_actions=False):
        """逐项对齐原 EXPOLearner.sample_actions 的 only_base_actions 分支。"""
        import jax
        from expo_ft.agents.alg.batch_utils import extract_critic_fields

        require(only_base_actions and observations["rsi_task_id"] == 0, "只支持任务 1 冻结推理")
        rng = jax.device_put(self.rng, self.actor.infer_sharding)
        inputs = self.actor.process_raw_inputs(observations.copy(), self.action_dim, self.resize_size)
        inputs = extract_critic_fields(inputs, self.actor.model_config.action_dim, 8,
                                      ("base_0_rgb", "left_wrist_0_rgb"))
        key, rng = jax.random.split(rng)
        actions, elapsed = self.actor.sample_actions(
            inputs, train_state=self.state, rng=key, train=False, num_samples=self.N,
        )
        raw = self.actor.process_transformed_outputs(actions)
        require(len(raw) == self.N, "采样候选数量不符")
        choice = jax.numpy.array(raw[0].reshape(10, self.action_dim))
        return choice, self.replace(rng=rng), {"sample_time": elapsed, "selected_action_type": "main"}


def check_lora(params):
    from flax.traverse_util import flatten_dict
    items = flatten_dict(params.to_pure_dict(), sep="/")
    layers = [v for k, v in items.items() if "lora" in k]
    require(len(layers) == 20 and sum(x.size for x in layers) == 49987584
            and all(str(x.dtype) == "float32" for x in layers), "LoRA 数量、维度或精度不符")
    require(all(str(v.dtype) == "bfloat16" for k, v in items.items() if "lora" not in k),
            "冻结主干应为 BF16")


def build(split="test"):
    """构建一次；factory.for_split('train') 可切换初态并共用同一模型。"""
    task = task_config(HOLDOUT / "task1.json")
    factory = Factory(task).for_split("test" if split == "all" else split)
    for root, files in ((CODE, SOURCES), (ENGINE, MODULES)):
        for name, digest in files.items():
            checked(root / name, digest)
    checked(ASSETS / ASSET_ID / "norm_stats.json", NORM)
    configure()
    import task1_zero_api as base
    from scripts.libero_v4.run import checkpoint_sha256

    require(base.MAIN == task.main_command and base.LIMIT == 250, "原始任务定义变化")
    print("正在校验混合 SFT 检查点", flush=True)
    require(checkpoint_sha256(PARAMS) == base.WEIGHTS == WEIGHTS, "冻结权重摘要不符")
    import jax
    import openpi.training.sharding as sh
    from configs.model.expo_ft_libero_v4_config import get_config
    from expo_ft.agents.vla.pi05 import Pi05Agent
    from expo_ft.utils.train_utils import build_pi05_config

    devices = jax.devices()
    require(len(devices) == 1 and devices[0].platform == "gpu", "JAX 未独占一个可见 GPU")
    cfg = get_config()
    require(cfg.pi05_lora and cfg.freeze_pi05_encoder and cfg.N == 8
            and cfg.pi05_config_name == "pi05_libero", "模型或采样设置变化")
    cfg.pi05_weight_loader_path = str(PARAMS)
    cfg.pi05_assets_dir = str(ASSETS)
    cfg.pi05_asset_id = ASSET_ID
    cfg.pi05_actor_warmup_steps = 0
    _, tc, size, _ = build_pi05_config(cfg)
    require(tc.weight_loader.require_complete and size == 224 and tc.model.action_horizon == 10
            and tc.model.paligemma_variant == "gemma_2b_lora"
            and tc.model.action_expert_variant == "gemma_300m_lora", "LoRA 配置不符")
    mesh = sh.make_mesh(1)

    def shard(*axes):
        return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*axes))

    init_key, rng = jax.random.split(jax.random.PRNGKey(42))
    actor, state, _ = Pi05Agent.initialize(
        tc, mesh, init_key, resume=False, data_sharding=shard(sh.DATA_AXIS),
        replicated_sharding=shard(), default_prompt=task.main_command,
        freeze_pi05_encoder=True, infer_device=devices[0],
    )
    actor.action_dim, actor.state_dim = 7, 8
    require(actor.data_config.norm_stats is not None, "归一化资产未加载")
    check_lora(state.params)
    agent = FrozenAgent(actor, actor.inference_state(state), rng)
    print("单卡冻结权重、LoRA 与归一化已核验", devices[0].device_kind, WEIGHTS, flush=True)
    return base, agent, factory


def compare(run, historical):
    old = historical["A"]
    snap = historical["snapshot"]
    blocks = run["blocks"]
    require(blocks[0]["step"] == snap["step"] and blocks[0]["tokens"] == old["tokens"],
            "历史快照起点或主令编码不符")
    common = min(len(old["keys"]), len(blocks))
    require(common and [b["key"] for b in blocks[:common]] == old["keys"][:common],
            "与原策略的共同随机键不符")
    delta = max(abs(x-y) for new, prev in zip(run["rows"][:5], old["trajectory"][:5])
                for x, y in zip(new["action"], prev["action"]))
    return {"初态": run["init"], "切点": snap["step"], "终止步": run["step"],
            "成功": run["success"], "共同随机键数": common, "历史首块最大动作差": delta,
            "历史后续轨迹相同": run["rows"] == old["trajectory"], "同卡复演相同": True}


def smoke(base, agent, factory, out):
    """仅复演主令，不创建教师。跨硬件的后续动作差异单独报告。"""
    from guidance import rollout
    import jax

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"权重": WEIGHTS, "清单": MANIFEST, "归一化": NORM, "教师调用": 0, "更新": 0, "复演": []}
    require(not (out / "单卡验收.json").exists(), "已有单卡验收结果")
    for name, digest in CASES.items():
        record = json.loads(checked(ORIGINAL / "证据/分支结果" / f"{name}.json", digest))
        snap = record["snapshot"]
        require(record["weights"] == WEIGHTS and snap["policy_seed"] == 42, "原始证据不符")
        init = snap["init_id"]
        runs = []
        for n in (1, 2):
            path = out / f"A-{init}-{n}.json"
            require(not path.exists(), "禁止覆盖复演记录")
            run = rollout(base, agent, factory, init, 42, "A", snapshot=snap)
            require(not run["decisions"] and run["cut"] is None, "A 误触教师")
            base.write(path, run)
            runs.append(run)
        require(runs[0] == runs[1], f"初态 {init} 单卡 A/A 不一致")
        result["复演"].append(compare(runs[0], record))
        print(result["复演"][-1], flush=True)
    result["JAX峰值字节"] = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use")
    result["渲染"] = json.loads(Path(os.environ["RSI_RENDER_REPORT"]).read_bytes())
    base.write(out / "单卡验收.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="任务 1 初态 36、48 单卡冻结 A/A 验收，无教师")
    parser.add_argument("--output", type=Path, default=os.getenv("GUIDE_OUTPUT"))
    options = parser.parse_args()
    if not options.output:
        parser.error("需通过 --output 或 GUIDE_OUTPUT 指定输出目录")
    os.environ.setdefault("RSI_RENDER_REPORT", str(options.output / "渲染回执.json"))
    smoke(*build(), options.output)
