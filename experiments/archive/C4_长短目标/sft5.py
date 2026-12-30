"""任务 5 的单个共享 LoRA。每个 batch 独立抽 4 个入屉窗口和 4 个入屉并关屉窗口。"""
import argparse
from collections import Counter
import dataclasses
import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from expo_ft.env.libero_pro_adapter import iter_demo_episodes
from expo_ft.subtasks._storage import digest, read_json, write_json
from scripts.libero_v3 import run, sft
from scripts.libero_v4 import mixed_sft as mix
from prepare5 import EXPECTED, IDS, MENU, sha

ASSETS = Path("/trisol/output/rsi-task2-sol-1209/assets")
TAGS = tuple(MENU)
STEPS = 1000
SEED = 42
COUNTS = (4, 4)


class PairedWindows:
    def __init__(self, data):
        proof = read_json(data / "receipt.json")
        if (proof["source_sha256"] != EXPECTED or proof["menu"] != MENU or proof["demo_ids"] != IDS
                or proof["horizon"] != 10 or [r["demo_id"] for r in proof["records"]] != IDS):
            raise ValueError("源示范、命令或示范编号不匹配")
        self.menu = MENU
        self.horizon = proof["horizon"]
        self.arrays = {}
        pools = {k: [] for k in TAGS}
        for tag in TAGS:
            path = data / f"{tag}.hdf5"
            if sha(path) != proof["files"][path.name]:
                raise ValueError(f"派生示范校验失败 {path}")
            episodes = iter_demo_episodes(path, MENU[tag], demo_ids=IDS)
            for j, rows in zip(IDS, episodes, strict=True):
                n = len(rows)
                if n != proof["records"][j]["steps"][tag] or n < self.horizon:
                    raise ValueError(f"{tag} 示范长度不符 {j}")
                arrays = {k: np.stack([r["observations"][k] for r in rows])
                          for k in ("image", "wrist_image", "state")}
                arrays["actions"] = np.stack([r["actions"] for r in rows])
                if tag == "5L":
                    for key, short in self.arrays[("5S", j)].items():
                        if not np.array_equal(short, arrays[key][:len(short)]):
                            raise ValueError(f"长短示范前缀不一致 {j} {key}")
                self.arrays[(tag, j)] = arrays
                pools[tag].extend((j, t) for t in range(n - self.horizon + 1))
        # 复用历史版无放回洗牌、窗口变换和 tokenizer 验收，仅在此进程切换语言类别。
        mix.TAGS = TAGS
        self.plan = mix.make_plan(pools, COUNTS, STEPS, SEED)
        for i in range(0, len(self.plan), sum(COUNTS)):
            if Counter(row[0] for row in self.plan[i:i+sum(COUNTS)]) != dict(zip(TAGS, COUNTS)):
                raise ValueError(f"第 {i // sum(COUNTS)} 批命令数异常")
        self.summary = dict(menu=MENU, episodes=len(IDS), horizon=self.horizon,
                            available={k: len(v) for k, v in pools.items()},
                            draws=Counter(t for t, _, _ in self.plan),
                            episodes_seen={k: len({e for t, e, _ in self.plan if t == k}) for k in TAGS},
                            plan_sha256=digest(self.plan), source_sha256=EXPECTED,
                            receipt_sha256=sha(data / "receipt.json"))

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, index):
        tag, j, start = self.plan[index]
        return mix.read_window(self.arrays[(tag, j)], start, self.horizon, self.menu[tag])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--openpi", type=Path, default=ASSETS / "openpi")
    parser.add_argument("--official", type=Path, default=ASSETS / "official")
    args = parser.parse_args()
    logging.basicConfig()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = Path(run.__file__).resolve().parents[2] / "configs/experiments/libero_v3/pi05-libero-assets.json"
    trainer_path = args.openpi / "scripts/train.py"
    dataset = PairedWindows(args.data.resolve())
    print("混合窗口核验完成", dataset.summary, flush=True)
    settings = dict(base_config="pi05_libero", asset_id="physical-intelligence/libero", steps=STEPS,
                    batch_size=sum(COUNTS), warmup_steps=100, peak_lr=5e-5, decay_lr=5e-6,
                    save_interval=500, num_workers=0)
    manifest = dict(experiment=dict(sft=settings, experiment_id="expo5-paired", seed=SEED, fsdp_devices=2),
                    official_assets=str(args.official / "assets"), official_params=str(args.official / "params"),
                    sft_checkpoint_root=str(out / "checkpoints"), data=dataset.summary,
                    batch_counts=dict(zip(TAGS, COUNTS)), official_lock_sha256=sha(lock),
                    script_sha256=sha(__file__), mixed_sft_sha256=sha(mix.__file__),
                    trainer_sha256=sha(trainer_path))
    run.json_once(out / "manifest.json", manifest)
    if (out / "complete.json").is_file():
        done = read_json(out / "complete.json")
        if (done["manifest_sha256"] != sha(out / "manifest.json")
                or done["sha256"] != run.checkpoint_sha256(Path(done["params"]))):
            raise ValueError("已完成的检查点与运行记录不符")
        print("沿用已核验的共享 SFT", done, flush=True)
        return
    write_json(out / "windows.json", dataset.plan)
    print("核验官方参数", flush=True)
    run.verify_official(args.official, read_json(lock))
    config = dataclasses.replace(sft.make_sft_config(manifest, "rsi/expo5-paired"), log_interval=10)
    spec = importlib.util.spec_from_file_location("rsi_expo5_trainer", trainer_path)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    devices = trainer.jax.devices()
    if len(devices) != 2 or any(d.platform != "gpu" for d in devices):
        raise RuntimeError(f"期望两张 GPU，实际设备为 {devices}")
    print("训练设备", devices, [d.device_kind for d in devices], flush=True)

    def loader(cfg, **kwargs):
        return mix.make_loader(cfg, dataset, out, **kwargs)

    trainer._data_loader = SimpleNamespace(create_data_loader=loader)
    trainer.main(config)
    params = Path(str(config.checkpoint_dir)) / str(STEPS - 1) / "params"
    if not (params / "_METADATA").is_file() or not (params.parent / "train_state").is_dir():
        raise RuntimeError("最终检查点不完整")
    receipt = dict(steps=STEPS, params=str(params), sha256=run.checkpoint_sha256(params),
                   manifest_sha256=sha(out / "manifest.json"))
    write_json(out / "complete.json", receipt)
    print("共享微调已完成", receipt, flush=True)


if __name__ == "__main__":
    main()
