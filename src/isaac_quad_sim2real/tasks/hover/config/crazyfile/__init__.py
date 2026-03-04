"""Crazyflie hovering task configuration."""

import gymnasium as gym

from . import hover_env

##
# Register Gym environment
##

gym.register(
    id="Isaac-Hover-Crazyflie-v0",
    entry_point=hover_env.QuadcopterEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": hover_env.QuadcopterEnvCfg,
    },
)

