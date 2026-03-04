"""Crazyflie tracking task configuration."""

import gymnasium as gym

from . import track_env

##
# Register Gym environment
##

gym.register(
    id="Isaac-Track-Crazyflie-v0",
    entry_point=track_env.TrackEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": track_env.TrackEnvCfg,
    },
)

