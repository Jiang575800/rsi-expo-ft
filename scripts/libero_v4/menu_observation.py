"""单独渲染第四版菜单的首个训练初态，与训练进程隔离。"""
import sys
from contextlib import closing

import numpy as np

from expo_ft.env.libero_pro_adapter import LiberoProEnv
from expo_ft.libero_driver import read_tasks


def capture(task, seed):
    init_id = task.config.train_init_ids[0]
    with closing(LiberoProEnv(task.config, split="train", seed=seed)) as env:
        if env.main_command != task.main_command:
            raise ValueError("菜单主命令与训练环境不符")
        obs = env.reset(init_id=init_id)
        if env.last_init_id != init_id:
            raise ValueError("菜单观测未使用指定的训练初态")
        return obs


def main(manifest, seed, dest):
    from configs.task.libero_pro import get_config

    task, = read_tasks(manifest, get_config().to_dict())
    # 只暴露实际渲染卡，避免为取首帧初始化训练所需的多卡上下文。
    config = task.config
    config.fsdp_devices, config.render_gpu, config.infer_gpu = 1, 0, 0
    obs = capture(task, int(seed))
    np.savez(dest, image=obs["image"], wrist_image=obs["wrist_image"], state=obs["state"],
             init_id=config.train_init_ids[0], task_id=config.task_id, main_command=task.main_command)


if __name__ == "__main__":
    main(*sys.argv[1:])
