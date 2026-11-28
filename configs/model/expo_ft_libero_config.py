"""Standard EXPO-FT with the LIBERO checkpoint's 10-step pi0.5 configuration."""
from configs.model import expo_ft_pi_config


def get_config():
    config = expo_ft_pi_config.get_config()
    config.pi05_config_name = "pi05_libero"
    # -1 inherits the OpenPI checkpoint configuration; a nonnegative value counts online actor updates.
    config.pi05_actor_warmup_steps = -1
    return config
