"""单卡 π0.5 LoRA 混合微调。主任务与重标注分别取完整动作窗口。"""
import argparse
from collections import Counter
import dataclasses
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from expo_ft.subtasks import EpisodeArchive
from expo_ft.subtasks._storage import digest, read_json, write_json
from expo_ft.subtasks.episodes import _key
from scripts.libero_v3.run import checkpoint_sha256, sha256, verify_official


TAGS = ("MAIN", "CLOSE", "PUT")


def make_pools(lengths, intervals, horizon):
    pools = {tag: [] for tag in TAGS}
    for episode, size in lengths.items():
        if size < horizon:
            raise ValueError("主任务长度不足一个动作窗口")
        pools["MAIN"].extend((episode, i) for i in range(size - horizon + 1))
    for event in intervals:
        episode, tag = event["episode_id"], event["subtask_id"]
        a, b = event["start"], event["end"]
        if tag not in TAGS[1:] or episode not in lengths or not 0 <= a <= b - horizon <= lengths[episode] - horizon:
            raise ValueError(f"无效子任务区间 {event}")
        pools[tag].extend((episode, i) for i in range(a, b - horizon + 1))
    return pools


def make_plan(pools, counts, steps, seed):
    """每一类按窗口无放回洗牌，耗尽后重新洗牌。批内打乱三种命令。"""
    rng = np.random.default_rng(seed)
    if len(counts) != len(TAGS) or min(counts) < 1 or steps < 1:
        raise ValueError("需要正数的训练步和三类样本数")
    batches = [[] for _ in range(steps)]
    for tag, count in zip(TAGS, counts, strict=True):
        pool = pools[tag]
        if not pool:
            raise ValueError(f"缺少 {tag} 窗口")
        for begin in range(0, steps * count, len(pool)):
            for offset, i in enumerate(rng.permutation(len(pool))[:steps * count - begin]):
                batches[(begin + offset) // count].append((tag, *pool[i]))
    for batch in batches:
        rng.shuffle(batch)
    return [row for batch in batches for row in batch]


def read_window(arrays, start, horizon, prompt):
    # 归档里的 actions[0] 已对应原始 HDF5 的 actions[1]，不能再次偏移。
    actions = arrays["actions"][start:start+horizon]
    if start < 0 or len(actions) != horizon:
        raise ValueError("窗口超出轨迹")
    row = dict(prompt=prompt, actions=actions.copy(), state=arrays["state"][start].copy())
    for key in ("image", "wrist_image"):
        row[key] = np.asarray(Image.fromarray(arrays[key][start]).resize((256, 256), Image.Resampling.BILINEAR))
    return row


class MixedWindows:
    def __init__(self, root, counts, steps, seed):
        proof = read_json(root / "verification.json")
        self.menu = proof["menu"]
        self.horizon = proof["horizon"]
        version = proof["stats"]["version"]
        store = EpisodeArchive(root, self.menu["MAIN"], self.menu, horizon=self.horizon,
                               frame_stride=proof["frame_stride"], require_trainable=True)
        store.restore(version)
        index = read_json(store.root / "indexes" / (version + ".json"))
        if index["pending"] or len(index["episodes"]) != proof["episodes"] or store.window_count != proof["verified_windows"]:
            raise ValueError("归档核验记录与实际索引不一致")
        lengths = {}
        self.arrays = {}
        for episode in index["episodes"]:
            reader = store._reader(_key(episode))
            record = reader.record
            if (record["episode_id"] != episode or record["partial"] or record["menu_version"] != store.menu_version
                    or record["hash"] != digest({k: v for k, v in record.items() if k != "hash"})):
                raise ValueError(f"回合记录不匹配 {episode}")
            for name, arr in reader.arrays.items():
                if hashlib.sha256(arr).hexdigest() != record["hashes"][name]:
                    raise ValueError(f"归档损坏 {episode} {name}")
            lengths[episode] = len(record["steps"])
            self.arrays[episode] = reader.arrays
        pools = make_pools(lengths, index["intervals"], self.horizon)
        self.plan = make_plan(pools, counts, steps, seed)
        self.summary = dict(version=version, menu=self.menu, episodes=len(lengths), intervals=len(index["intervals"]),
                            available={k: len(v) for k, v in pools.items()}, draws=Counter(t for t, _, _ in self.plan),
                            episodes_seen={t: len({e for tag, e, _ in self.plan if tag == t}) for t in TAGS},
                            plan_sha256=digest(self.plan), source_sha256=proof["source"]["sha256"])

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, index):
        tag, episode, step = self.plan[index]
        return read_window(self.arrays[episode], step, self.horizon, self.menu[tag])


def make_loader(config, dataset, output, *, sharding, shuffle):
    from openpi.training import data_loader as dl

    dc = config.data.create(config.assets_dirs, config.model)
    if (config.model.action_horizon != dataset.horizon or not dc.use_quantile_norm
            or config.data.extra_delta_transform or config.model.discrete_state_input):
        raise ValueError("模型预处理与 π0.5 LIBERO 归档不匹配")
    transformed = dl.transform_dataset(dataset, dc)
    # 用实际 tokenizer 反解每类指令，检查输入张量和归一化后的动作。
    tokenizer = next(t.tokenizer for t in dc.model_transforms.inputs if hasattr(t, "tokenizer"))
    decoded = {}
    for i in range(config.batch_size):
        tag = dataset.plan[i][0]
        row = transformed[i]
        tokens = row["tokenized_prompt"][row["tokenized_prompt_mask"]]
        prompt = tokenizer._tokenizer.decode(tokens.tolist()).strip()
        if prompt != dataset.menu[tag]:
            raise ValueError(f"指令未正确传入 {tag} {prompt!r}")
        if row["actions"].shape != (dataset.horizon, 32) or row["state"].shape != (32,):
            raise ValueError("模型输入维度不符")
        norm = dc.norm_stats["actions"]
        target = 2 * (dataset[i]["actions"] - norm.q01[:7]) / (norm.q99[:7] - norm.q01[:7] + 1e-6) - 1
        np.testing.assert_allclose(row["actions"][:, :7], target, atol=1e-5)
        np.testing.assert_array_equal(row["actions"][:, 7:], 0)
        decoded[tag] = dict(prompt=prompt, tokens=len(tokens))
    if set(decoded) != set(TAGS):
        raise ValueError("首批丢失语言类别")
    write_json(output / "input-check.json", decoded)
    # 计划已经按步混合并洗牌，不能让框架再次全局打乱。迭代结束后框架会预读下一批。
    batches = dl.TorchDataLoader(transformed, local_batch_size=config.batch_size, sharding=sharding,
                                 shuffle=False, num_workers=0, seed=config.seed)
    return dl.DataLoaderImpl(dc, batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "official", "openpi", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs=3, default=(4, 2, 2), metavar=TAGS)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    lock = Path(__file__).resolve().parents[2] / "configs/experiments/libero_v3/pi05-libero-assets.json"
    verify_official(args.official, read_json(lock))
    dataset = MixedWindows(args.archive, args.counts, args.steps, args.seed)
    print("混合窗口", dataset.summary, flush=True)
    write_json(out / "windows.json", dataset.plan)
    from scripts.libero_v3.sft import make_sft_config

    settings = dict(base_config="pi05_libero", asset_id="physical-intelligence/libero", steps=args.steps,
                    batch_size=sum(args.counts), warmup_steps=min(100, args.steps - 1), peak_lr=5e-5, decay_lr=5e-6,
                    save_interval=500, num_workers=0)
    manifest = dict(experiment=dict(sft=settings, experiment_id="task1-mixed", seed=args.seed, fsdp_devices=1),
                    official_assets=str(args.official / "assets"), official_params=str(args.official / "params"),
                    sft_checkpoint_root=str(out / "checkpoints"), archive=str(args.archive), data=dataset.summary,
                    batch_counts=dict(zip(TAGS, args.counts)), official_lock_sha256=sha256(lock),
                    script_sha256=sha256(Path(__file__)), trainer_sha256=sha256(args.openpi / "scripts/train.py"))
    config = dataclasses.replace(make_sft_config(manifest, "rsi/task1-mixed"), log_interval=10)
    write_json(out / "manifest.json", manifest)
    spec = importlib.util.spec_from_file_location("rsi_mixed_trainer", args.openpi / "scripts/train.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    devices = trainer.jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError(f"期望单张 GPU，实际设备为 {devices}")
    print("训练设备", devices, devices[0].device_kind, flush=True)
    # 只替换本次导入的训练脚本的数据入口，沿用 OpenPI 原生优化、损失与检查点。
    def loader(cfg, **kwargs):
        return make_loader(cfg, dataset, out, **kwargs)
    trainer._data_loader = SimpleNamespace(create_data_loader=loader)
    trainer.main(config)
    params = Path(str(config.checkpoint_dir)) / str(args.steps-1) / "params"
    if not (params / "_METADATA").is_file() or not (params.parent / "train_state").is_dir():
        raise RuntimeError("最终检查点不完整")
    receipt = dict(steps=args.steps, params=str(params), sha256=checkpoint_sha256(params),
                   manifest_sha256=sha256(out / "manifest.json"))
    write_json(out / "complete.json", receipt)
    print("已完成混合微调", receipt, flush=True)


if __name__ == "__main__":
    main()
