"""单任务第三版使用保留 LoRA 适配器的 π₀.₅。"""
from configs.model import expo_ft_libero_config


def get_config():
    config = expo_ft_libero_config.get_config()
    config.pi05_lora = True
    return config
