"""把清单中每个主任务的成功 HDF5 示范写入同一份纯主命令 LeRobot 数据集。"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from expo_ft.env.libero_pro_adapter import iter_demo_episodes


def convert(manifest, repo_id):
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    manifest = Path(manifest).resolve()
    tasks = json.loads(manifest.read_text(encoding="utf-8"))["tasks"]
    if not tasks or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("训练清单须包含至少一项任务，且各项 ID 互异")
    repo = Path(repo_id)
    if repo.is_absolute() or ".." in repo.parts or not repo.parts:
        raise ValueError(f"无效的本地 LeRobot repo_id {repo_id!r}")
    dest = Path(HF_LEROBOT_HOME) / repo
    # 重试时只复用同一批源示范的完整转换。用户已有的数据集始终保留。
    provenance = []
    for task in tasks:
        path = (manifest.parent / task["demo_path"]).resolve()
        stat = path.stat()
        provenance.append({"id": task["id"], "main_command": task["main_command"], "path": str(path),
                           "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                           "demo_ids": task.get("demo_ids")})
    receipt = {"format": 1, "tasks": provenance}
    if dest.exists():
        saved = dest / "meta/rsi_source.json"
        if saved.is_file() and json.loads(saved.read_text(encoding="utf-8")) == receipt:
            return dest
        raise FileExistsError(f"已有训练数据目录与此次示范清单无法匹配：{dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    image = {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]}
    features = {
        "image": image, "wrist_image": image.copy(),
        "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
    }
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        staging = Path(work) / "data"
        dataset = LeRobotDataset.create(repo_id=repo_id, root=staging, fps=20, robot_type="panda",
                                        features=features, use_videos=False, image_writer_threads=4)
        try:
            for task in tasks:
                demo = manifest.parent / task["demo_path"]
                episodes = iter_demo_episodes(demo, task["main_command"],
                                              demo_ids=task.get("demo_ids"))
                for rows in episodes:
                    for row in rows:
                        obs = row["observations"]
                        images = {k: np.asarray(Image.fromarray(obs[k]).resize(
                            (256, 256), Image.Resampling.BILINEAR)) for k in ("image", "wrist_image")}
                        dataset.add_frame({**images, "state": obs["state"], "actions": row["actions"],
                                           "task": obs["prompt"]})
                    dataset.save_episode()
        finally:
            dataset.stop_image_writer()
        (staging / "meta/rsi_source.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
        staging.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--repo-id", required=True)
    args = parser.parse_args()
    print(convert(args.manifest, args.repo_id))


if __name__ == "__main__":
    main()
