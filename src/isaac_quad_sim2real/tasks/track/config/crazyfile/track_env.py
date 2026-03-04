# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import numpy as np
import pickle
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.visualization_markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, matrix_from_quat
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim.spawners.materials import PreviewSurfaceCfg
from dataclasses import dataclass

##
# Pre-defined configs
##
from isaaclab_assets.robots import CRAZYFLIE_CFG  # isort: skip

# Import MLP from utils
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../../..'))
from isaac_quad_sim2real.utils.mlp import MLP

D2R = np.pi / 180.0
R2D = 180.0 / np.pi


TARGET_MARKER_CFG = VisualizationMarkersCfg(
    markers={
        "sphere": sim_utils.SphereCfg(
            radius=0.05,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
        ),
    }
)


def create_drone_config(prim_path: str, color: tuple):
    """Create a drone configuration with specified path and color.

    Args:
        prim_path: The prim path for the drone
        color: RGB color tuple for the drone (e.g., (1.0, 0.0, 0.0) for red)
    """
    return CRAZYFLIE_CFG.replace(
        prim_path=prim_path,
        collision_group=0,
        spawn=sim_utils.UsdFileCfg(
            usd_path=CRAZYFLIE_CFG.spawn.usd_path,
            activate_contact_sensors=True,
            visual_material=PreviewSurfaceCfg(
                diffuse_color=color,
                metallic=0.2,
                roughness=0.5
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            )
        )
    )


# Config for the tracking drone (red)
CRAZYFLIE_CFG_COLORED = create_drone_config("/World/envs/env_.*/Robot", (1.0, 0.0, 0.0))


class TrackEnvWindow(BaseEnvWindow):
    """Window manager for the Track environment."""

    def __init__(self, env: TrackEnv, window_name: str = "IsaacLab"):
        """Initialize the window.
        Args:
            env: The environment object.
            window_name: The name of the window. Defaults to "IsaacLab".
        """
        super().__init__(env, window_name)
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    self._create_debug_vis_ui_element("targets", self.env)


@configclass
class TrackEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 12.0  # 600 steps at 50Hz
    action_space = 4
    observation_space = 39  # velocity(3) + gravity(3) + target_vel_body(3) + buffer(30)
    debug_vis = True
    
    # Tracking task parameters (matching trackVer16)
    target_height = 2.0  # m (target height above ground)
    target_init_distance_min = 0.5  # m (initial distance min)
    target_init_distance_max = 1.5  # m (initial distance max)
    target_speed_max = 2.0  # m/s (target max speed)
    target_acceleration_max = 3.0  # m/s² (target max acceleration)
    reset_distance = 100.0  # m (reset distance threshold)
    max_speed = 20.0  # m/s (max drone speed)
    max_tilt_angle = np.pi / 6  # ±30° for roll and pitch
    
    # Action repeat and buffer
    action_repeat = 2  # Actions repeated for 2 steps (50Hz effective)
    buffer_size = 50  # Action-obs buffer size
    
    # Policy model path
    policy_model_path = "/home/carlson/wangzimo/trackVer16_policyVer5.pkl"

    sim_rate_hz = 100  # Isaac Sim rate
    policy_rate_hz = 50  # Policy inference rate
    pid_loop_rate_hz = 100
    decimation = sim_rate_hz // policy_rate_hz
    pid_loop_decimation = sim_rate_hz // pid_loop_rate_hz

    ui_window_class_type = TrackEnvWindow

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / sim_rate_hz,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    
    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=True)

    # robot
    robot: ArticulationCfg = CRAZYFLIE_CFG_COLORED
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/body",
        update_period=0.0,
        history_length=6,
        debug_vis=False,
        force_threshold=0.0,
    )

    # Initialize variables
    beta = 1.0  # 1.0 for no smoothing

    # Reset variables
    min_altitude = 0.1
    max_altitude = 3.0
    max_time_on_ground = 1.0

    # motor dynamics
    arm_length = 0.043
    k_eta = 2.3e-8
    k_m = 7.8e-10
    tau_m = 0.005
    motor_speed_min = 0.0
    motor_speed_max = 2500.0

    # PID Parameters
    kp_omega_rp = 250.0
    ki_omega_rp = 500.0
    kd_omega_rp = 2.5
    i_limit_rp = 33.3
    
    kp_omega_y = 120.0
    ki_omega_y = 16.70
    kd_omega_y = 0.0
    i_limit_y = 166.7
    body_rate_scale_xy = 100 * D2R
    body_rate_scale_z = 200 * D2R

    k_aero_xy = 9.1785e-7
    k_aero_z = 10.311e-7
    
    thrust_to_weight = 3.15

    rewards = {}


class TrackEnv(DirectRLEnv):
    cfg: TrackEnvCfg

    def __init__(self, cfg: TrackEnvCfg, render_mode: str | None = None, **kwargs):
        print(f">> TrackEnv (Tracking Task) class path: {__file__}")

        super().__init__(cfg, render_mode, **kwargs)
        
        # Initialize tensors
        self._init_tensors()
        self._init_motor_dynamics()
        self._init_body_properties()
        self._init_randomization_ranges()
        
        # Initialize target state
        self._init_target_state()
        
        # Load policy model
        self._load_policy_model()

        self.set_debug_vis(self.cfg.debug_vis)
        
        print(f"✅ Track Environment Initialized:")
        print(f"   Observation space: {self.cfg.observation_space}")
        print(f"   Action space: {self.cfg.action_space}")
        print(f"   Buffer size: {self.cfg.buffer_size}")
        print(f"   Action repeat: {self.cfg.action_repeat}")
        print(f"   Policy model: {self.cfg.policy_model_path}")
        
    def _init_tensors(self):
        """Initialize environment-specific tensors."""
        # Actions
        self._actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)
        
        # Motor states
        self._motor_speeds = torch.zeros(self.num_envs, 4, device=self.device)
        self._motor_speeds_des = torch.zeros(self.num_envs, 4, device=self.device)
        
        # Control tensors
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._wrench_des = torch.zeros(self.num_envs, 4, device=self.device)
        
        # PID control states
        self._previous_omega_meas = torch.zeros(self.num_envs, 3, device=self.device)
        self._previous_omega_err = torch.zeros(self.num_envs, 3, device=self.device)
        self._omega_err_integral = torch.zeros(self.num_envs, 3, device=self.device)
        
        # Control parameters
        self._K_aero = torch.zeros(self.num_envs, 3, device=self.device)
        self._kp_omega = torch.zeros(self.num_envs, 3, device=self.device)
        self._ki_omega = torch.zeros(self.num_envs, 3, device=self.device)
        self._kd_omega = torch.zeros(self.num_envs, 3, device=self.device)
        self._thrust_to_weight = torch.zeros(self.num_envs, device=self.device)
        
        # PID loop counter
        self.pid_loop_counter = 0
        
        # Action-observation buffer for history
        # Buffer stores: [action(4), obs(3+3+3=9)] = 13 elements per timestep
        # Total: buffer_size * 13
        self._action_obs_buffer = torch.zeros(
            self.num_envs, 
            self.cfg.buffer_size, 
            self.cfg.action_space + 9,  # action(4) + vel(3) + gravity(3) + target_vel_body(3)
            device=self.device
        )
        
        # Action repeat counter
        self._action_repeat_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._current_policy_action = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        
    def _init_motor_dynamics(self):
        """Initialize motor dynamics parameters."""
        r2o2 = np.sqrt(2.0) / 2.0
        self._rotor_positions = torch.cat(
            [
                self.cfg.arm_length * torch.FloatTensor([[ r2o2,  r2o2, 0]]),
                self.cfg.arm_length * torch.FloatTensor([[ r2o2, -r2o2, 0]]),
                self.cfg.arm_length * torch.FloatTensor([[-r2o2, -r2o2, 0]]),
                self.cfg.arm_length * torch.FloatTensor([[-r2o2,  r2o2, 0]]),
            ],
            dim=0).to(self.device)
        self._rotor_directions = torch.tensor([1, -1, 1, -1], device=self.device)
        self.k = self.cfg.k_m / self.cfg.k_eta

        self.f_to_TM = torch.cat(
            [
                torch.tensor([[1, 1, 1, 1]], device=self.device),
                torch.cat(
                    [
                        torch.linalg.cross(self._rotor_positions[i], torch.tensor([0.0, 0.0, 1.0], device=self.device)).view(-1, 1)[0:2] for i in range(4)
                    ],
                    dim=1,
                ).to(self.device),
                self.k * self._rotor_directions.view(1, -1),
            ],
            dim=0
        )
        self.TM_to_f = torch.linalg.inv(self.f_to_TM)
        
    def _init_body_properties(self):
        """Initialize body properties and physics parameters."""
        self._body_id = self._robot.find_bodies("body")[0]
        self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum()
        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._gravity_magnitude).item()
        self.inertia_tensor = self._robot.root_physx_view.get_inertias()[0, self._body_id, :].view(-1, 3, 3).tile(self.num_envs, 1, 1).to(self.device)
        
        print(f"   Robot mass: {self._robot_mass:.4f} kg")
        print(f"   Robot weight: {self._robot_weight:.4f} N")

    def _init_randomization_ranges(self):
        """Initialize randomization ranges."""
        self._twr_min = self._twr_max = self.cfg.thrust_to_weight
        self._k_aero_xy_min = self._k_aero_xy_max = self.cfg.k_aero_xy
        self._k_aero_z_min = self._k_aero_z_max = self.cfg.k_aero_z
        self._kp_omega_rp_min = self._kp_omega_rp_max = self.cfg.kp_omega_rp
        self._ki_omega_rp_min = self._ki_omega_rp_max = self.cfg.ki_omega_rp
        self._kd_omega_rp_min = self._kd_omega_rp_max = self.cfg.kd_omega_rp
        self._kp_omega_y_min = self._kp_omega_y_max = self.cfg.kp_omega_y
        self._ki_omega_y_min = self._ki_omega_y_max = self.cfg.ki_omega_y
        self._kd_omega_y_min = self._kd_omega_y_max = self.cfg.kd_omega_y

    def _init_target_state(self):
        """Initialize target tracking state."""
        # Target position and velocity (world frame)
        self._target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_vel_w = torch.zeros(self.num_envs, 3, device=self.device)
        
        # Target trajectory parameters
        self._target_speed = torch.zeros(self.num_envs, device=self.device)
        self._target_accel = torch.zeros(self.num_envs, device=self.device)
        self._trajectory_time = torch.zeros(self.num_envs, device=self.device)
        
    def _load_policy_model(self):
        """Load the trained policy model from pickle file."""
        print(f"Loading policy model from: {self.cfg.policy_model_path}")
        
        if not os.path.exists(self.cfg.policy_model_path):
            raise FileNotFoundError(f"Policy model not found: {self.cfg.policy_model_path}")
        
        with open(self.cfg.policy_model_path, 'rb') as f:
            data = pickle.load(f)
        
        if isinstance(data, dict):
            self._policy_params = data['params']
            self._policy_config = data.get('env_config', {})
            print(f"   Policy loaded successfully")
            print(f"   Training epochs: {data.get('num_epochs', 'Unknown')}")
            print(f"   Final loss: {data.get('final_loss', 'Unknown')}")
        else:
            self._policy_params = data
            self._policy_config = {}
            print(f"   Policy loaded (legacy format)")
        
        # Create policy network (matching train_trackVer16.py)
        buffer_size = self.cfg.buffer_size
        action_dim = self.cfg.action_space
        obs_dim = 9  # vel(3) + gravity(3) + target_vel_body(3)
        input_dim = buffer_size * (obs_dim + action_dim)
        output_dim = action_dim + 3  # action(4) + aux_output(3)
        
        # Import JAX for policy inference
        import jax
        import jax.numpy as jnp
        
        self._policy_network = MLP([input_dim, 128, 128, output_dim], initial_scale=0.2)
        self._jax_policy_apply = jax.jit(lambda params, x: self._policy_network.apply(params, x))
        
        print(f"   Policy network created: {input_dim} -> 128 -> 128 -> {output_dim}")

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Create and toggle visualization markers."""
        if debug_vis:
            if not hasattr(self, "_target_markers"):
                self._target_markers = VisualizationMarkers(TARGET_MARKER_CFG.replace(prim_path="/Visuals/TargetMarker"))
            self._target_markers.set_visibility(True)
        else:
            if hasattr(self, "_target_markers"):
                self._target_markers.set_visibility(False)

    def _debug_vis_callback(self, event):
        """Update visualization markers."""
        if hasattr(self, "_target_markers"):
            target_pos_with_origin = self._target_pos_w + self._terrain.env_origins
            self._target_markers.visualize(target_pos_with_origin)

    def _setup_scene(self):
        """Setup the scene with robot and terrain."""
        self._robot = Articulation(CRAZYFLIE_CFG_COLORED)
        self.scene.articulations["robot"] = self._robot
        
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor
        
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        
        self.scene.clone_environments(copy_from_source=False)
        
        # Add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)
        
    def _compute_motor_speeds(self, wrench_des):
        """Compute motor speeds from desired wrench."""
        f_des = torch.matmul(wrench_des, self.TM_to_f.t())
        motor_speed_squared = f_des / self.cfg.k_eta
        motor_speeds_des = torch.sign(motor_speed_squared) * torch.sqrt(torch.abs(motor_speed_squared))
        motor_speeds_des = motor_speeds_des.clamp(self.cfg.motor_speed_min, self.cfg.motor_speed_max)
        return motor_speeds_des

    def _get_moment_from_ctbr(self, actions):
        """Get moment commands from CTBR."""
        omega_des = torch.zeros(self.num_envs, 3, device=self.device)
        omega_des[:, :2] = self.cfg.body_rate_scale_xy * actions[:, 1:3]
        omega_des[:, 2] = self.cfg.body_rate_scale_z * actions[:, 3]

        omega_meas = self._robot.data.root_ang_vel_b
        omega_err = omega_des - omega_meas

        self._omega_err_integral += omega_err / self.cfg.pid_loop_rate_hz
        if self.cfg.i_limit_rp > 0 or self.cfg.i_limit_y > 0:
            limits = torch.tensor(
                [self.cfg.i_limit_rp, self.cfg.i_limit_rp, self.cfg.i_limit_y],
                device=self._omega_err_integral.device
            )
            self._omega_err_integral = torch.clamp(
                self._omega_err_integral,
                min=-limits,
                max=limits
            )

        omega_int = self._omega_err_integral

        self._previous_omega_meas = torch.where(
            torch.abs(self._previous_omega_meas) < 0.0001,
            omega_meas,
            self._previous_omega_meas
        )
        omega_meas_dot = (omega_meas - self._previous_omega_meas) * self.cfg.pid_loop_rate_hz

        omega_dot = (
            self._kp_omega * omega_err +
            self._ki_omega * omega_int -
            self._kd_omega * omega_meas_dot
        )

        self._previous_omega_meas = omega_meas.clone()

        cmd_moment = torch.bmm(self.inertia_tensor, omega_dot.unsqueeze(2)).squeeze(2)
        return cmd_moment

    def _update_target_trajectory(self, dt):
        """Update target trajectory (simple circular motion)."""
        self._trajectory_time += dt
        
        # Circular motion parameters
        angular_freq = self._target_speed / 2.0  # radius = 2.0m
        
        # Update target position (circular motion in x-y plane)
        self._target_pos_w[:, 0] = 2.0 * torch.cos(angular_freq * self._trajectory_time)
        self._target_pos_w[:, 1] = 2.0 * torch.sin(angular_freq * self._trajectory_time)
        self._target_pos_w[:, 2] = self.cfg.target_height
        
        # Update target velocity
        self._target_vel_w[:, 0] = -2.0 * angular_freq * torch.sin(angular_freq * self._trajectory_time)
        self._target_vel_w[:, 1] = 2.0 * angular_freq * torch.cos(angular_freq * self._trajectory_time)
        self._target_vel_w[:, 2] = 0.0

    ##########################################################
    ### Functions called in direct_rl_env.py in this order ###
    ##########################################################

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Process actions before physics step with action repeat."""
        # Update action repeat counter
        self._action_repeat_counter += 1
        
        # Only get new policy action when counter reaches action_repeat
        need_new_action = self._action_repeat_counter >= self.cfg.action_repeat
        
        if need_new_action.any():
            # Store new policy action for environments that need it
            self._current_policy_action[need_new_action] = actions[need_new_action].clone().clamp(-1.0, 1.0)
            self._action_repeat_counter[need_new_action] = 0
        
        # Use current policy action (either new or repeated)
        self._actions = self._current_policy_action.clone()
        self._actions = self.cfg.beta * self._actions + (1 - self.cfg.beta) * self._previous_actions
        self._wrench_des[:, 0] = ((self._actions[:, 0] + 1.0) / 2.0) * self._robot_weight * self._thrust_to_weight
        self.pid_loop_counter = 0

    def _apply_action(self):
        """Apply action to robot."""
        if self.pid_loop_counter % self.cfg.pid_loop_decimation == 0:
            self._wrench_des[:, 1:] = self._get_moment_from_ctbr(self._actions)
            self._motor_speeds_des = self._compute_motor_speeds(self._wrench_des)

        self.pid_loop_counter += 1

        motor_accel = (self._motor_speeds_des - self._motor_speeds) / self.cfg.tau_m
        self._motor_speeds += motor_accel * self.physics_dt
        self._motor_speeds = self._motor_speeds.clamp(self.cfg.motor_speed_min, self.cfg.motor_speed_max)
        motor_forces = self.cfg.k_eta * self._motor_speeds ** 2
        wrench = torch.matmul(motor_forces, self.f_to_TM.t())
        
        # Compute drag
        lin_vel_b = self._robot.data.root_com_lin_vel_b
        theta_dot = torch.sum(self._motor_speeds, dim=1, keepdim=True)
        drag = -theta_dot * self._K_aero.unsqueeze(0) * lin_vel_b

        self._thrust[:, 0, :] = drag
        self._thrust[:, 0, 2] += wrench[:, 0]
        self._moment[:, 0, :] = wrench[:, 1:]

        self._robot.set_external_force_and_torque(self._thrust, self._moment, body_ids=self._body_id)
        
        # Update target trajectory
        self._update_target_trajectory(self.physics_dt)
    
    def _reset_idx(self, env_ids: torch.Tensor | None):
        """Reset environments."""
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        n_reset = len(env_ids)

        # Reset action and motor states
        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._motor_speeds[env_ids] = 0.0
        self._motor_speeds_des[env_ids] = 0.0
        self._previous_omega_meas[env_ids] = 0.0
        self._previous_omega_err[env_ids] = 0.0
        self._omega_err_integral[env_ids] = 0.0
        self.pid_loop_counter = 0
        
        # Reset action-obs buffer
        self._action_obs_buffer[env_ids] = 0.0
        self._action_repeat_counter[env_ids] = 0
        self._current_policy_action[env_ids] = 0.0

        # Reset robot state
        default_root_state = self._robot.data.default_root_state[env_ids]

        # Random initial position near target
        init_distance = torch.rand(n_reset, device=self.device) * (
            self.cfg.target_init_distance_max - self.cfg.target_init_distance_min
        ) + self.cfg.target_init_distance_min
        
        init_angle = torch.rand(n_reset, device=self.device) * 2 * np.pi
        
        default_root_state[:, 0] = init_distance * torch.cos(init_angle)
        default_root_state[:, 1] = init_distance * torch.sin(init_angle)
        default_root_state[:, 2] = self.cfg.target_height + torch.randn(n_reset, device=self.device) * 0.2
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]

        # Zero velocity
        default_root_state[:, 7:10] = 0.0

        # No rotation
        quat = quat_from_euler_xyz(
            torch.zeros(n_reset, device=self.device),
            torch.zeros(n_reset, device=self.device),
            torch.zeros(n_reset, device=self.device)
        )
        default_root_state[:, 3:7] = quat
        default_root_state[:, 10:13] = 0.0

        self._robot.write_root_link_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_com_velocity_to_sim(default_root_state[:, 7:], env_ids)

        # Reset control parameters
        self._K_aero[env_ids, :2] = self.cfg.k_aero_xy
        self._K_aero[env_ids, 2] = self.cfg.k_aero_z

        kp_omega_rp = torch.full((n_reset,), self.cfg.kp_omega_rp, device=self.device)
        ki_omega_rp = torch.full((n_reset,), self.cfg.ki_omega_rp, device=self.device)
        kd_omega_rp = torch.full((n_reset,), self.cfg.kd_omega_rp, device=self.device)

        kp_omega_y = torch.full((n_reset,), self.cfg.kp_omega_y, device=self.device)
        ki_omega_y = torch.full((n_reset,), self.cfg.ki_omega_y, device=self.device)
        kd_omega_y = torch.full((n_reset,), self.cfg.kd_omega_y, device=self.device)

        self._kp_omega[env_ids] = torch.stack([kp_omega_rp, kp_omega_rp, kp_omega_y], dim=1)
        self._ki_omega[env_ids] = torch.stack([ki_omega_rp, ki_omega_rp, ki_omega_y], dim=1)
        self._kd_omega[env_ids] = torch.stack([kd_omega_rp, kd_omega_rp, kd_omega_y], dim=1)

        self._thrust_to_weight[env_ids] = self.cfg.thrust_to_weight
        
        # Reset target trajectory
        self._target_speed[env_ids] = torch.rand(n_reset, device=self.device) * self.cfg.target_speed_max
        self._target_accel[env_ids] = torch.rand(n_reset, device=self.device) * self.cfg.target_acceleration_max
        self._trajectory_time[env_ids] = 0.0
        
        # Initialize target position
        self._target_pos_w[env_ids, 0] = 2.0
        self._target_pos_w[env_ids, 1] = 0.0
        self._target_pos_w[env_ids, 2] = self.cfg.target_height
        self._target_vel_w[env_ids] = 0.0


    def _get_observations(self) -> dict:
        """Get observations for tracking task.
        
        Observation (39D):
        - Body frame velocity (3): [vx, vy, vz]
        - Body frame gravity direction (3): [gx, gy, gz]
        - Body frame target velocity (3): [tvx, tvy, tvz]
        - Action-obs buffer (30): flattened buffer of last 50 timesteps
        """
        # Get robot state
        robot_pos_w = self._robot.data.root_link_pos_w
        robot_vel_b = self._robot.data.root_com_lin_vel_b
        robot_quat_w = self._robot.data.root_quat_w
        
        # Compute rotation matrix
        R = matrix_from_quat(robot_quat_w)
        R_transpose = R.transpose(1, 2)
        
        # 1. Body frame velocity
        v_body = robot_vel_b
        
        # 2. Body frame gravity direction
        g_world = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
        g_body = torch.bmm(R_transpose, g_world.unsqueeze(2)).squeeze(2)
        
        # 3. Body frame target velocity
        target_vel_body = torch.bmm(R_transpose, self._target_vel_w.unsqueeze(2)).squeeze(2)
        
        # Update action-obs buffer (roll buffer and add new entry)
        current_entry = torch.cat([
            self._actions,  # action (4)
            v_body,  # velocity (3)
            g_body,  # gravity (3)
            target_vel_body  # target velocity (3)
        ], dim=-1)
        
        # Roll buffer: shift left and add new entry at the end
        self._action_obs_buffer = torch.roll(self._action_obs_buffer, shifts=-1, dims=1)
        self._action_obs_buffer[:, -1, :] = current_entry
        
        # Flatten buffer for policy input (take only partial buffer for observation)
        # Full buffer: 50 * 13 = 650, but obs is only 39D
        # So we take last 30 elements from flattened buffer
        buffer_flat = self._action_obs_buffer.reshape(self.num_envs, -1)
        buffer_obs = buffer_flat[:, -30:]  # Last 30 elements
        
        # Combine observations
        obs = torch.cat([v_body, g_body, target_vel_body, buffer_obs], dim=-1)
        
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        """Compute rewards (distance-based)."""
        robot_pos_w = self._robot.data.root_link_pos_w
        distance_to_target = torch.norm(self._target_pos_w - robot_pos_w, dim=-1)
        reward = -distance_to_target
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Check termination conditions."""
        robot_pos_w = self._robot.data.root_link_pos_w
        distance_to_target = torch.norm(self._target_pos_w - robot_pos_w, dim=-1)
        
        # Terminate if too far from target
        terminated = distance_to_target > self.cfg.reset_distance
        
        # Terminate if too close to ground
        terminated |= robot_pos_w[:, 2] < 0.1
        
        # Terminate if speed too high
        robot_speed = torch.norm(self._robot.data.root_com_lin_vel_b, dim=-1)
        terminated |= robot_speed > self.cfg.max_speed
        
        # Timeout
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        
        return terminated, truncated


