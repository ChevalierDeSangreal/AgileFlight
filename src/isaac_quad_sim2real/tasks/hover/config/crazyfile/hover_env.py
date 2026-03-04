# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.visualization_markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms, quat_from_euler_xyz, euler_xyz_from_quat, wrap_to_pi, matrix_from_quat
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from pxr import Gf, UsdGeom, Sdf, UsdPhysics
from isaacsim.core.utils.stage import get_current_stage
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaaclab.sim.spawners.materials import PreviewSurfaceCfg
from dataclasses import dataclass, field
from scipy.spatial.transform import Rotation as R

##
# Pre-defined configs
##
from isaaclab_assets.robots import CRAZYFLIE_CFG  # isort: skip

D2R = np.pi / 180.0
R2D = 180.0 / np.pi


GOAL_MARKER_CFG = VisualizationMarkersCfg(
    markers={
        "sphere": sim_utils.SphereCfg(
            radius=0.05,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
    }
)

# Adversary waypoint marker config (blue)
ADV_GOAL_MARKER_CFG = VisualizationMarkersCfg(
    markers={
        "sphere": sim_utils.SphereCfg(
            radius=0.05,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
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

# config for the ego drone's color (red)
CRAZYFLIE_CFG_COLORED = create_drone_config("/World/envs/env_.*/Robot", (1.0, 0.0, 0.0))

# config for the adversary drone's color (blue)
CRAZYFLIE_CFG_ADV_COLORED = create_drone_config("/World/envs/env_.*/Adversary", (0.0, 0.0, 1.0))



class QuadcopterEnvWindow(BaseEnvWindow):
    """Window manager for the Quadcopter environment."""

    def __init__(self, env: QuadcopterEnv, window_name: str = "IsaacLab"):
        """Initialize the window.
        Args:
            env: The environment object.
            window_name: The name of the window. Defaults to "IsaacLab".
        """
        # initialize base window
        super().__init__(env, window_name)
        # add custom UI elements
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    # add command manager visualization
                    self._create_debug_vis_ui_element("targets", self.env)

@dataclass
class GateModelCfg:
    usd_path: str = "./usd/gate.usda"
    prim_name: str = "gate"
    gate_side: float = 1.0
    scale = [1.0, gate_side, gate_side]

@configclass
class QuadcopterEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 30.0             # episode_length = episode_length_s / dt / decimation
    action_space = 4
    observation_space = 9  # velocity(3) + gravity_direction(3) + relative_position(3)
    debug_vis = True
    
    # Hovering task parameters (matching hoverVer2.py)
    hover_height = 2.0  # m (hover height above ground)
    init_pos_range = 0.5  # m (initial position randomization range)
    max_distance = 10.0  # m (maximum distance from target before reset)
    max_tilt_angle = np.pi / 6  # ±30° for roll and pitch

    sim_rate_hz = 500
    policy_rate_hz = 50
    pid_loop_rate_hz = 500
    decimation = sim_rate_hz // policy_rate_hz
    pid_loop_decimation = sim_rate_hz // pid_loop_rate_hz

    ui_window_class_type = QuadcopterEnvWindow

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / sim_rate_hz,
        render_interval=decimation,
        # disable_contact_processing=True,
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
    beta = 1.0         # 1.0 for no smoothing, 0.0 for no update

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
    # Roll/Pitch rate gains
    kp_omega_rp = 250.0
    ki_omega_rp = 500.0
    kd_omega_rp = 2.5
    i_limit_rp = 33.3
    
    # Yaw rate gains
    kp_omega_y = 120.0
    ki_omega_y = 16.70
    kd_omega_y = 0.0
    i_limit_y = 166.7
    body_rate_scale_xy = 100 * D2R
    body_rate_scale_z = 200 * D2R

    # Parameters from train.py or play.py
    is_train = None
    proximity_threshold = 0.05

    k_aero_xy = 9.1785e-7
    k_aero_z = 10.311e-7

    rewards = {}

class QuadcopterEnv(DirectRLEnv):
    cfg: QuadcopterEnvCfg

    def __init__(self, cfg: QuadcopterEnvCfg, render_mode: str | None = None, **kwargs):
        print(f">> QuadcopterEnv (Hover Task) class path: {__file__}")

        super().__init__(cfg, render_mode, **kwargs)
        
        # Initialize tensors for single drone
        self._init_tensors()

        # Initialize motor dynamics and control parameters
        self._init_motor_dynamics()
        self._init_body_properties()
        self._init_randomization_ranges()

        # Set hover target (ENU coordinates: x=0, y=0, z=hover_height)
        self._hover_target = torch.zeros(self.num_envs, 3, device=self.device)
        self._hover_target[:, 2] = self.cfg.hover_height

        self.set_debug_vis(self.cfg.debug_vis)
        
        print(f"✅ Hover Environment Initialized:")
        print(f"   Observation space: {self.cfg.observation_space}")
        print(f"   Action space: {self.cfg.action_space}")
        print(f"   Hover target height: {self.cfg.hover_height}m")
        print(f"   Max distance: {self.cfg.max_distance}m")
        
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
        
    def _init_motor_dynamics(self):
        """Initialize motor dynamics parameters."""
        # Motor dynamics
        self.cfg.thrust_to_weight = 3.15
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
        # Get specific body index
        self._body_id = self._robot.find_bodies("body")[0]
        self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum()
        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._gravity_magnitude).item()
        self.inertia_tensor = self._robot.root_physx_view.get_inertias()[0, self._body_id, :].view(-1, 3, 3).tile(self.num_envs, 1, 1).to(self.device)
        
        print(f"   Robot mass: {self._robot_mass:.4f} kg")
        print(f"   Robot weight: {self._robot_weight:.4f} N")

    def _init_randomization_ranges(self):
        """Initialize randomization ranges (no randomization for evaluation)."""
        # Fixed parameters for evaluation
        self._twr_min = self._twr_max = self.cfg.thrust_to_weight
        self._k_aero_xy_min = self._k_aero_xy_max = self.cfg.k_aero_xy
        self._k_aero_z_min = self._k_aero_z_max = self.cfg.k_aero_z
        self._kp_omega_rp_min = self._kp_omega_rp_max = self.cfg.kp_omega_rp
        self._ki_omega_rp_min = self._ki_omega_rp_max = self.cfg.ki_omega_rp
        self._kd_omega_rp_min = self._kd_omega_rp_max = self.cfg.kd_omega_rp
        self._kp_omega_y_min = self._kp_omega_y_max = self.cfg.kp_omega_y
        self._ki_omega_y_min = self._ki_omega_y_max = self.cfg.ki_omega_y
        self._kd_omega_y_min = self._kd_omega_y_max = self.cfg.kd_omega_y

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Create and toggle visualization markers."""
        # Goal marker visualization removed
        pass

    def _debug_vis_callback(self, event):
        """Update visualization markers."""
        # Goal marker visualization removed
        pass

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
        """Compute motor speeds from desired wrench (matching ma_quadcopter_env.py)."""
        f_des = torch.matmul(wrench_des, self.TM_to_f.t())
        motor_speed_squared = f_des / self.cfg.k_eta
        motor_speeds_des = torch.sign(motor_speed_squared) * torch.sqrt(torch.abs(motor_speed_squared))
        motor_speeds_des = motor_speeds_des.clamp(self.cfg.motor_speed_min, self.cfg.motor_speed_max)

        return motor_speeds_des

    def _get_moment_from_ctbr(self, actions):
        """Get moment commands from CTBR (matching ma_quadcopter_env.py dynamics)."""
        omega_des = torch.zeros(self.num_envs, 3, device=self.device)
        omega_des[:, :2] = self.cfg.body_rate_scale_xy * actions[:, 1:3]
        omega_des[:, 2] = self.cfg.body_rate_scale_z * actions[:, 3]

        omega_meas = self._robot.data.root_ang_vel_b
        omega_err = omega_des - omega_meas

        self._omega_err_integral += omega_err / self.cfg.pid_loop_rate_hz
        # Apply separate I-limits for roll/pitch and yaw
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

    ##########################################################
    ### Functions called in direct_rl_env.py in this order ###
    ##########################################################

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Process actions before physics step (matching ma_quadcopter_env.py dynamics)."""
        self._actions = actions.clone().clamp(-1.0, 1.0)
        self._actions = self.cfg.beta * self._actions + (1 - self.cfg.beta) * self._previous_actions
        self._wrench_des[:, 0] = ((self._actions[:, 0] + 1.0) / 2.0) * self._robot_weight * self._thrust_to_weight
        self.pid_loop_counter = 0

    def _apply_action(self):
        """Apply action to robot (matching ma_quadcopter_env.py dynamics)."""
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
    
    def _reset_idx(self, env_ids: torch.Tensor | None):
        """Reset environments (matching hoverVer2.py initialization)."""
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

        # Reset robot state: position at target, zero velocity, no rotation
        default_root_state = self._robot.data.default_root_state[env_ids]

        # Position at hover target (distance = 0m)
        default_root_state[:, :3] = self._hover_target[env_ids] + self._terrain.env_origins[env_ids]

        # Zero velocity
        default_root_state[:, 7:10] = 0.0

        # No rotation (roll=pitch=yaw=0, identity quaternion)
        quat = quat_from_euler_xyz(
            torch.zeros(n_reset, device=self.device),  # roll = 0
            torch.zeros(n_reset, device=self.device),  # pitch = 0
            torch.zeros(n_reset, device=self.device)   # yaw = 0
        )
        default_root_state[:, 3:7] = quat

        # Zero angular velocity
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


    def _get_observations(self) -> dict:
        """Get observations for hovering task (matching hoverVer2.py).
        
        Observation (9D):
        - Body frame velocity (3): [vx, vy, vz]
        - Body frame gravity direction (3): [gx, gy, gz]
        - Body frame relative position to target (3): [px, py, pz]
        """
        # Get robot state
        robot_pos_w = self._robot.data.root_link_pos_w
        robot_vel_b = self._robot.data.root_com_lin_vel_b
        robot_quat_w = self._robot.data.root_quat_w
        
        # Compute rotation matrix
        R = matrix_from_quat(robot_quat_w)
        R_transpose = R.transpose(1, 2)
        
        # 1. Body frame velocity (already in body frame)
        v_body = robot_vel_b
        
        # 2. Body frame gravity direction (ENU: Z-up, so gravity is -Z)
        g_world = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
        g_body = torch.bmm(R_transpose, g_world.unsqueeze(2)).squeeze(2)
        
        # 3. Body frame relative position to hover target
        relative_pos_world = self._hover_target - robot_pos_w
        relative_pos_body = torch.bmm(R_transpose, relative_pos_world.unsqueeze(2)).squeeze(2)
        
        # Combine observations
        obs = torch.cat([v_body, g_body, relative_pos_body], dim=-1)
        
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        """Compute rewards (simple distance-based reward for evaluation)."""
        robot_pos_w = self._robot.data.root_link_pos_w
        distance_to_target = torch.norm(self._hover_target - robot_pos_w, dim=-1)
        reward = -distance_to_target
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Check termination conditions."""
        robot_pos_w = self._robot.data.root_link_pos_w
        distance_to_target = torch.norm(self._hover_target - robot_pos_w, dim=-1)
        
        # Terminate if too far from target
        terminated = distance_to_target > self.cfg.max_distance
        
        # Terminate if too close to ground
        terminated |= robot_pos_w[:, 2] < 0.1
        
        # Timeout
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        
        return terminated, truncated



