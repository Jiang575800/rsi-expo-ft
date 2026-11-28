"""LIBERO-PRO v1 白杯与布丁。任务清单可覆盖套件和任务序号。"""
import ml_collections


def get_config():
    return ml_collections.ConfigDict({
        "env_type": "libero_pro",
        "train_suite": "libero_10_swap",
        "test_suite": "libero_10_swap",
        "task_id": 6,
        "train_init_ids": tuple(range(30)),
        "test_init_ids": tuple(range(40, 50)),
        "image_size": 256,
        "control_hz": 20,
        "max_episode_steps": 520,
        "settle_steps": 10,
        "edit_action_xyzg": False,
        "critic_camera_keys": ("base_0_rgb", "left_wrist_0_rgb"),
    })
