"""用本次单任务的 30 条示范和官方 LIBERO 权重训练 LoRA。"""
import argparse
import dataclasses
import importlib.util
import json
import logging
from pathlib import Path


def make_sft_config(manifest, repo_id):
    from openpi.training import config, weight_loaders

    from expo_ft.utils.train_utils import with_pi05_libero_lora

    experiment = manifest["experiment"]
    settings = experiment["sft"]
    base = with_pi05_libero_lora(config.get_config(settings["base_config"]))
    assets = config.AssetsConfig(assets_dir=manifest["official_assets"], asset_id=settings["asset_id"])
    schedule = dataclasses.replace(base.lr_schedule, warmup_steps=settings["warmup_steps"],
                                   peak_lr=settings["peak_lr"], decay_steps=settings["steps"],
                                   decay_lr=settings["decay_lr"])
    return dataclasses.replace(
        base, exp_name=experiment["experiment_id"], seed=experiment["seed"],
        batch_size=settings["batch_size"], fsdp_devices=experiment["fsdp_devices"],
        num_train_steps=settings["steps"], num_workers=settings["num_workers"],
        save_interval=settings["save_interval"], wandb_enabled=False,
        checkpoint_base_dir=manifest["sft_checkpoint_root"], lr_schedule=schedule,
        data=dataclasses.replace(base.data, repo_id=repo_id, assets=assets),
        weight_loader=weight_loaders.CheckpointWeightLoader(manifest["official_params"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_manifest", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.run_manifest.read_text(encoding="utf-8"))
    experiment = manifest["experiment"]
    if experiment.get("schema_version") == 4:
        from expo_ft.env.libero_gpu import require_gpus

        if experiment["fsdp_devices"] != 5:
            raise ValueError("第四版 SFT 使用五卡运行清单")
        require_gpus(experiment["fsdp_devices"])
    trainer_path = Path(manifest["openpi_root"]) / "scripts/train.py"
    trainer_spec = importlib.util.spec_from_file_location("rsi_openpi_train", trainer_path)
    trainer = importlib.util.module_from_spec(trainer_spec)
    trainer_spec.loader.exec_module(trainer)

    from scripts.libero_pro.prepare_sft import convert

    repo_id = f"rsi-v3/{manifest['experiment']['experiment_id']}-{manifest['config_sha256'][:12]}"
    repo_id = manifest.get("sft_repo_id", repo_id)
    config = make_sft_config(manifest, repo_id)
    if manifest.get("sft_resume_if_interrupted"):
        config = dataclasses.replace(config, resume=True, overwrite=False)
    convert(manifest["task_manifest"], repo_id)
    logging.basicConfig()
    trainer.main(config)


if __name__ == "__main__":
    main()
