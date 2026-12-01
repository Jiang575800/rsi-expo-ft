"""第四版沿用 LIBERO LoRA 与同步采集，只在 TD 目标中筛选噪声。"""
from configs.model import expo_ft_libero_v3_config


def get_config():
    config = expo_ft_libero_v3_config.get_config()
    config.td_candidate_mode = 'filtered_seed'
    config.filter_N = 8
    config.filter_num_qs = 2
    config.filter_temperature = 0.0
    config.filter_n_edit = 8
    config.filter_add_delayed_obs = False
    return config
