"""单卡入口的 CPU 契约测试。不导入训练环境，不连接教师。"""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import rsi_single as r

DATA = Path(__file__).resolve().parents[4] / "raw/data"
HISTORY = DATA / "RSI在线引导2026-12-19/零API/分支结果"
MANIFEST = DATA / "RSI长程基座2026-12-12/任务1/任务清单.json"


class SingleCard(unittest.TestCase):
    @unittest.skipUnless(MANIFEST.is_file(), "本地原始证据未挂载")
    def test_manifest_and_split(self):
        task = r.task_config(MANIFEST)
        self.assertEqual((task.fsdp_devices, task.render_gpu, task.infer_gpu), (1, 0, 0))
        self.assertEqual((task.image_size, task.control_hz, task.settle_steps), (256, 20, 10))
        self.assertEqual(json.loads(MANIFEST.read_bytes())["tasks"][0]["fsdp_devices"], 3)
        factory = r.Factory(task)
        train = factory.for_split("train")
        self.assertEqual((train.split, factory.split), ("train", "test"))
        self.assertIs(train.config, factory.config)
        with self.assertRaises(ValueError):
            factory.for_split("all")
        with self.assertRaises(ValueError):
            r.checked(MANIFEST, "0" * 64)

    def test_device_guard(self):
        for env in ({"CUDA_VISIBLE_DEVICES": "0,1"},
                    {"CUDA_VISIBLE_DEVICES": "0", "MUJOCO_EGL_DEVICE_ID": "1"},
                    {"EXPO_FSDP_DEVICES": "3"}):
            with patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
                r.configure()
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}, clear=True), patch.object(sys, "path", []):
            r.configure()
            self.assertEqual(os.environ["MUJOCO_EGL_DEVICE_ID"], "2")
            self.assertEqual(os.environ["EXPO_FSDP_DEVICES"], "1")

    def test_frozen_sample(self):
        actor = Mock(infer_sharding="gpu0", model_config=NS(action_dim=32))
        actor.process_raw_inputs.return_value = "编码"
        actor.sample_actions.return_value = ("原始动作", 3)
        samples = [Mock() for _ in range(8)]
        samples[0].reshape.return_value = "候选零"
        actor.process_transformed_outputs.return_value = samples
        jax = NS(device_put=Mock(return_value="已放置"),
                 random=NS(split=Mock(return_value=("动作键", "下轮键"))),
                 numpy=NS(array=lambda x: x))
        fields = Mock(return_value="模型输入")
        agent = r.FrozenAgent(actor, "冻结参数", "初始键")
        obs = {"rsi_task_id": 0, "prompt": "子令"}
        with patch.dict(sys.modules, {"jax": jax,
                "expo_ft.agents.alg.batch_utils": NS(extract_critic_fields=fields)}):
            action, nxt, info = agent.replace(rng="快照键").sample_actions(obs, only_base_actions=True)
            with self.assertRaises(ValueError):
                agent.sample_actions(obs)
            with self.assertRaises(ValueError):
                agent.sample_actions({**obs, "rsi_task_id": 1}, only_base_actions=True)
        jax.device_put.assert_called_once_with("快照键", "gpu0")
        jax.random.split.assert_called_once_with("已放置")
        actor.process_raw_inputs.assert_called_once_with(obs, 7, 224)
        fields.assert_called_once_with("编码", 32, 8, ("base_0_rgb", "left_wrist_0_rgb"))
        actor.sample_actions.assert_called_once_with(
            "模型输入", train_state="冻结参数", rng="动作键", train=False, num_samples=8)
        samples[0].reshape.assert_called_once_with(10, 7)
        self.assertEqual((action, nxt.rng, agent.rng), ("候选零", "下轮键", "初始键"))
        self.assertEqual(info["selected_action_type"], "main")

    def test_lora_precision(self):
        layers = {f"lora/{i}": NS(size=1, dtype="float32") for i in range(20)}
        layers["lora/0"].size = 49987584 - 19
        layers["backbone"] = NS(dtype="bfloat16")
        with patch.dict(sys.modules, {"flax.traverse_util": NS(flatten_dict=lambda x, sep: x)}):
            params = NS(to_pure_dict=lambda: layers)
            r.check_lora(params)
            layers["lora/0"].dtype = "bfloat16"
            with self.assertRaises(ValueError):
                r.check_lora(params)

    @unittest.skipUnless(HISTORY.is_dir(), "本地原始证据未挂载")
    def test_history(self):
        for name, digest in r.CASES.items():
            record = json.loads(r.checked(HISTORY / f"{name}.json", digest))
            snap, old = record["snapshot"], record["A"]
            blocks = [dict(step=snap["step"] + 5*i, tokens=old["tokens"], key=key)
                      for i, key in enumerate(old["keys"])]
            run = dict(init=snap["init_id"], step=old["step"], success=old["success"],
                       blocks=blocks, rows=old["trajectory"])
            result = r.compare(run, record)
            self.assertEqual(result["历史首块最大动作差"], 0)
            self.assertEqual(result["共同随机键数"], len(old["keys"]))
            blocks[-1]["key"] = [0, 0]
            with self.assertRaises(ValueError):
                r.compare(run, record)


if __name__ == "__main__":
    unittest.main()
