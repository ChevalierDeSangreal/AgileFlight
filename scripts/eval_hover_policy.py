#!/usr/bin/env python3
"""
Evaluation script for testing HoverVer2 policy in AgileFlight Hover simulator.

This script loads a trained HoverVer2 policy (JAX/Flax) and evaluates it in the 
AgileFlight Isaac Lab hover environment with matching observation space.
"""

import argparse

from isaaclab.app import AppLauncher

# Parse arguments
parser = argparse.ArgumentParser(description="Evaluate HoverVer2 policy in AgileFlight Hover Environment")
parser.add_argument("--num_envs", type=int, default=64, help="Number of parallel environments")
parser.add_argument("--policy_path", type=str, 
                   default="/home/carlson/wangzimo/hoverVer2_policy.pkl",
                   help="Path to HoverVer2 policy checkpoint")
parser.add_argument("--video", action="store_true", default=False, 
                   help="Record video")
parser.add_argument("--video_length", type=int, default=500, 
                   help="Length of recorded video (steps)")
parser.add_argument("--max_steps", type=int, default=2000,
                   help="Maximum number of steps per episode")
parser.add_argument("--real_time", action="store_true", default=False,
                   help="Run in real-time if possible")
parser.add_argument("--task", type=str, 
                   default="Isaac-Hover-Crazyflie-v0",
                   help="Task name (default: Isaac-Hover-Crazyflie-v0)")

# Append AppLauncher args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Enable cameras if recording video
if args_cli.video:
    args_cli.enable_cameras = True

# Launch Isaac Sim
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows after Isaac Sim launch."""

import gymnasium as gym
import numpy as np
import os
import sys
import time
import pickle
import torch
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

# Add project root directory to Python path to enable src module import
# Note: This script is in scripts/ directory, so we use ".." to get to project root
# (unlike ma_play_race.py which is in scripts/skrl/ and uses "../..")
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from isaaclab.envs import DirectRLEnv
from isaaclab_tasks.utils import parse_env_cfg

# Import AgileFlight tasks (including hover)
import src.isaac_quad_sim2real.tasks

# Import local MLP implementation (adapted from Aquila)
from src.isaac_quad_sim2real.utils.mlp import MLP


def load_hover_policy(checkpoint_path):
    """Load trained HoverVer2 policy parameters."""
    print(f"Loading HoverVer2 policy from: {checkpoint_path}")
    
    # Handle NumPy 2.0+ compatibility issue with older pickle files
    import sys
    
    # Create a compatibility layer for numpy._core -> numpy.core
    class NumpyCompatUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            # Remap numpy._core to numpy.core for backward compatibility
            if module == 'numpy._core.multiarray':
                module = 'numpy.core.multiarray'
            elif module.startswith('numpy._core'):
                module = module.replace('numpy._core', 'numpy.core')
            return super().find_class(module, name)
    
    with open(checkpoint_path, 'rb') as f:
        data = NumpyCompatUnpickler(f).load()
    
    if isinstance(data, dict):
        params = data['params']
        env_config = data.get('env_config', {})
        final_loss = data.get('final_loss', 'Unknown')
        training_epochs = data.get('training_epochs', 'Unknown')
        action_repeat = data.get('action_repeat', 2)
        buffer_size = data.get('action_obs_buffer_size', 50)
    else:
        params = data
        env_config = {}
        final_loss = 'Unknown'
        training_epochs = 'Unknown'
        action_repeat = 2
        buffer_size = 50
    
    print("✅ Policy loaded successfully!")
    print(f"   Final loss: {final_loss}")
    print(f"   Training epochs: {training_epochs}")
    print(f"   Action repeat: {action_repeat}")
    print(f"   Buffer size: {buffer_size}")
    
    return params, env_config, action_repeat, buffer_size


def convert_enu_to_ned_observation(obs_torch):
    """
    Convert observation from ENU (Isaac Sim) to NED (training) coordinate system.
    
    Isaac Sim uses ENU: X=East, Y=North, Z=Up
    Training uses NED: X=North, Y=East, Z=Down
    
    Observation structure (9D):
        - Body frame velocity (3): [vx, vy, vz]
        - Body frame gravity direction (3): [gx, gy, gz]
        - Body frame relative position (3): [px, py, pz]
    
    For vectors in body frame, the conversion is:
        NED_X = ENU_Y (North = North)
        NED_Y = ENU_X (East = East)
        NED_Z = -ENU_Z (Down = -Up)
    
    Args:
        obs_torch: Observation tensor (num_envs, 9) in ENU body frame
        
    Returns:
        Observation tensor (num_envs, 9) in NED body frame
    """
    obs_np = obs_torch.cpu().numpy()
    
    # Convert each component (velocity, gravity, relative position)
    # Each is 3D, so we process them in groups of 3
    obs_ned = obs_np.copy()
    
    # Process velocity (indices 0-2)
    obs_ned[:, 0] = obs_np[:, 1]   # NED_X = ENU_Y
    obs_ned[:, 1] = obs_np[:, 0]   # NED_Y = ENU_X
    obs_ned[:, 2] = -obs_np[:, 2]  # NED_Z = -ENU_Z
    
    # Process gravity direction (indices 3-5)
    obs_ned[:, 3] = obs_np[:, 4]   # NED_X = ENU_Y
    obs_ned[:, 4] = obs_np[:, 3]   # NED_Y = ENU_X
    obs_ned[:, 5] = -obs_np[:, 5]  # NED_Z = -ENU_Z
    
    # Process relative position (indices 6-8)
    obs_ned[:, 6] = obs_np[:, 7]   # NED_X = ENU_Y
    obs_ned[:, 7] = obs_np[:, 6]   # NED_Y = ENU_X
    obs_ned[:, 8] = -obs_np[:, 8]  # NED_Z = -ENU_Z
    
    return torch.from_numpy(obs_ned).to(obs_torch.device)


def normalize_observation(obs_torch, obs_min, obs_max):
    """
    Normalize observation to [-1, 1] range (same as MinMaxObservationWrapper).
    
    Args:
        obs_torch: Observation tensor (num_envs, obs_dim)
        obs_min: Minimum observation bounds
        obs_max: Maximum observation bounds
        
    Returns:
        Normalized observation as JAX array
    """
    obs_np = obs_torch.cpu().numpy()
    obs_jax = jnp.array(obs_np)
    obs_normalized = 2.0 * (obs_jax - obs_min) / (obs_max - obs_min) - 1.0
    return obs_normalized


def convert_ned_to_enu_action(action_ned):
    """
    Convert action from NED (training) to ENU (Isaac Sim) coordinate system.
    
    Network outputs actions in NED body frame: [thrust, wx_ned, wy_ned, wz_ned]
    Isaac Sim expects actions in ENU body frame: [thrust, wx_enu, wy_enu, wz_enu]
    
    For body frame angular velocities:
    - NED: wx_ned = roll (around North axis), wy_ned = pitch (around East axis), wz_ned = yaw (around Down axis)
    - ENU: wx_enu = roll (around East axis), wy_enu = pitch (around North axis), wz_enu = yaw (around Up axis)
    
    Conversion:
    - thrust: unchanged (scalar)
    - wx_enu = wy_ned (ENU roll = NED pitch)
    - wy_enu = wx_ned (ENU pitch = NED roll)
    - wz_enu = -wz_ned (ENU yaw = -NED yaw, since Up = -Down)
    
    Args:
        action_ned: Action array in NED body frame [thrust, wx_ned, wy_ned, wz_ned]
                   Can be JAX array or numpy array, shape (num_envs, 4) or (4,)
        
    Returns:
        Action array in ENU body frame [thrust, wx_enu, wy_enu, wz_enu]
        Same type and shape as input
    """
    # Handle both JAX and numpy arrays
    is_jax = isinstance(action_ned, jnp.ndarray)
    
    if is_jax:
        # Use JAX's immutable array operations
        # Build new array directly: [thrust, wy_ned, wx_ned, -wz_ned]
        action_enu = jnp.stack([
            action_ned[..., 0],      # thrust unchanged
            action_ned[..., 2],      # wx_enu = wy_ned (ENU roll = NED pitch)
            action_ned[..., 1],      # wy_enu = wx_ned (ENU pitch = NED roll)
            -action_ned[..., 3]       # wz_enu = -wz_ned (ENU yaw = -NED yaw)
        ], axis=-1)
    else:
        # For numpy arrays, can use direct assignment
        action_enu = np.zeros_like(action_ned)
        action_enu[..., 0] = action_ned[..., 0]      # thrust unchanged
        action_enu[..., 1] = action_ned[..., 2]      # wx_enu = wy_ned
        action_enu[..., 2] = action_ned[..., 1]      # wy_enu = wx_ned
        action_enu[..., 3] = -action_ned[..., 3]     # wz_enu = -wz_ned
    
    return action_enu


def normalize_hovering_action_jax(hovering_action_raw, thrust_min, thrust_max, omega_max):
    """
    Normalize hovering action from physical units to [-1, 1] range.
    
    Args:
        hovering_action_raw: jnp.array [thrust, wx, wy, wz] in physical units
        thrust_min: minimum thrust (N)
        thrust_max: maximum thrust (N)
        omega_max: maximum angular velocity (rad/s)
    
    Returns:
        normalized action in [-1, 1]
    """
    # Normalize thrust: physical -> [-1, 1]
    action_low_thrust = thrust_min * 4
    action_high_thrust = thrust_max * 4
    hovering_thrust_normalized = 2.0 * (hovering_action_raw[0] - action_low_thrust) / \
                                 (action_high_thrust - action_low_thrust) - 1.0
    
    # Normalize angular velocities (already 0)
    hovering_omega_normalized = jnp.zeros(3)
    
    return jnp.concatenate([jnp.array([hovering_thrust_normalized]), hovering_omega_normalized])


def plot_trajectory_data(time_steps, actions_history, positions_history, observations_history, 
                         output_dir, dt):
    """
    Plot and save trajectory data including actions, positions, and observations.
    
    Args:
        time_steps: Array of time values
        actions_history: List of actions [thrust, wx, wy, wz]
        positions_history: List of positions [x, y, z]
        observations_history: List of observations [vx, vy, vz, gx, gy, gz, px, py, pz]
        output_dir: Directory to save plots
        dt: Time step size
    """
    print(f"\n{'='*80}")
    print("Creating Visualization Plots")
    print(f"{'='*80}")
    
    # Create output directory for plots
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Convert lists to numpy arrays
    actions = np.array(actions_history)  # (T, 4)
    positions = np.array(positions_history)  # (T, 3)
    observations = np.array(observations_history)  # (T, 9)
    
    # ==================== Plot 1: Actions over Time ====================
    fig1, axes1 = plt.subplots(2, 2, figsize=(14, 10))
    fig1.suptitle('Drone Actions over Time', fontsize=16, fontweight='bold')
    
    # Thrust
    axes1[0, 0].plot(time_steps, actions[:, 0], 'b-', linewidth=1.5)
    axes1[0, 0].set_xlabel('Time (s)', fontsize=12)
    axes1[0, 0].set_ylabel('Thrust (normalized)', fontsize=12)
    axes1[0, 0].set_title('Thrust Command', fontsize=13, fontweight='bold')
    axes1[0, 0].grid(True, alpha=0.3)
    
    # Angular velocity X
    axes1[0, 1].plot(time_steps, actions[:, 1], 'r-', linewidth=1.5)
    axes1[0, 1].set_xlabel('Time (s)', fontsize=12)
    axes1[0, 1].set_ylabel('ωx (normalized)', fontsize=12)
    axes1[0, 1].set_title('Angular Velocity X', fontsize=13, fontweight='bold')
    axes1[0, 1].grid(True, alpha=0.3)
    
    # Angular velocity Y
    axes1[1, 0].plot(time_steps, actions[:, 2], 'g-', linewidth=1.5)
    axes1[1, 0].set_xlabel('Time (s)', fontsize=12)
    axes1[1, 0].set_ylabel('ωy (normalized)', fontsize=12)
    axes1[1, 0].set_title('Angular Velocity Y', fontsize=13, fontweight='bold')
    axes1[1, 0].grid(True, alpha=0.3)
    
    # Angular velocity Z
    axes1[1, 1].plot(time_steps, actions[:, 3], 'm-', linewidth=1.5)
    axes1[1, 1].set_xlabel('Time (s)', fontsize=12)
    axes1[1, 1].set_ylabel('ωz (normalized)', fontsize=12)
    axes1[1, 1].set_title('Angular Velocity Z', fontsize=13, fontweight='bold')
    axes1[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    actions_file = os.path.join(plots_dir, "actions.png")
    plt.savefig(actions_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved actions plot: {actions_file}")
    plt.close(fig1)
    
    # ==================== Plot 2: Position over Time ====================
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
    fig2.suptitle('Drone Position over Time', fontsize=16, fontweight='bold')
    
    # X position
    axes2[0, 0].plot(time_steps, positions[:, 0], 'b-', linewidth=1.5)
    axes2[0, 0].set_xlabel('Time (s)', fontsize=12)
    axes2[0, 0].set_ylabel('X Position (m)', fontsize=12)
    axes2[0, 0].set_title('X Position', fontsize=13, fontweight='bold')
    axes2[0, 0].grid(True, alpha=0.3)
    
    # Y position
    axes2[0, 1].plot(time_steps, positions[:, 1], 'r-', linewidth=1.5)
    axes2[0, 1].set_xlabel('Time (s)', fontsize=12)
    axes2[0, 1].set_ylabel('Y Position (m)', fontsize=12)
    axes2[0, 1].set_title('Y Position', fontsize=13, fontweight='bold')
    axes2[0, 1].grid(True, alpha=0.3)
    
    # Z position
    axes2[1, 0].plot(time_steps, positions[:, 2], 'g-', linewidth=1.5)
    axes2[1, 0].set_xlabel('Time (s)', fontsize=12)
    axes2[1, 0].set_ylabel('Z Position (m)', fontsize=12)
    axes2[1, 0].set_title('Z Position', fontsize=13, fontweight='bold')
    axes2[1, 0].grid(True, alpha=0.3)
    
    # 3D trajectory
    ax_3d = fig2.add_subplot(2, 2, 4, projection='3d')
    ax_3d.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=1.5, alpha=0.7)
    ax_3d.scatter(positions[0, 0], positions[0, 1], positions[0, 2], c='g', marker='o', s=100, label='Start')
    ax_3d.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], c='r', marker='x', s=100, label='End')
    ax_3d.set_xlabel('X (m)', fontsize=10)
    ax_3d.set_ylabel('Y (m)', fontsize=10)
    ax_3d.set_zlabel('Z (m)', fontsize=10)
    ax_3d.set_title('3D Trajectory', fontsize=13, fontweight='bold')
    ax_3d.legend()
    ax_3d.grid(True, alpha=0.3)
    
    plt.tight_layout()
    positions_file = os.path.join(plots_dir, "positions.png")
    plt.savefig(positions_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved positions plot: {positions_file}")
    plt.close(fig2)
    
    # ==================== Plot 3: Observations (Velocities) ====================
    fig3, axes3 = plt.subplots(3, 1, figsize=(14, 10))
    fig3.suptitle('Drone Velocity Observations over Time', fontsize=16, fontweight='bold')
    
    # Velocity X
    axes3[0].plot(time_steps, observations[:, 0], 'b-', linewidth=1.5)
    axes3[0].set_xlabel('Time (s)', fontsize=12)
    axes3[0].set_ylabel('Vx (m/s)', fontsize=12)
    axes3[0].set_title('Velocity X', fontsize=13, fontweight='bold')
    axes3[0].grid(True, alpha=0.3)
    
    # Velocity Y
    axes3[1].plot(time_steps, observations[:, 1], 'r-', linewidth=1.5)
    axes3[1].set_xlabel('Time (s)', fontsize=12)
    axes3[1].set_ylabel('Vy (m/s)', fontsize=12)
    axes3[1].set_title('Velocity Y', fontsize=13, fontweight='bold')
    axes3[1].grid(True, alpha=0.3)
    
    # Velocity Z
    axes3[2].plot(time_steps, observations[:, 2], 'g-', linewidth=1.5)
    axes3[2].set_xlabel('Time (s)', fontsize=12)
    axes3[2].set_ylabel('Vz (m/s)', fontsize=12)
    axes3[2].set_title('Velocity Z', fontsize=13, fontweight='bold')
    axes3[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    velocities_file = os.path.join(plots_dir, "velocities.png")
    plt.savefig(velocities_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved velocities plot: {velocities_file}")
    plt.close(fig3)
    
    # ==================== Plot 4: Relative Position from Observations ====================
    fig4, axes4 = plt.subplots(2, 2, figsize=(14, 10))
    fig4.suptitle('Relative Position (from Observations) over Time', fontsize=16, fontweight='bold')
    
    # Relative X
    axes4[0, 0].plot(time_steps, observations[:, 6], 'b-', linewidth=1.5)
    axes4[0, 0].set_xlabel('Time (s)', fontsize=12)
    axes4[0, 0].set_ylabel('Relative X (m)', fontsize=12)
    axes4[0, 0].set_title('Relative Position X', fontsize=13, fontweight='bold')
    axes4[0, 0].grid(True, alpha=0.3)
    
    # Relative Y
    axes4[0, 1].plot(time_steps, observations[:, 7], 'r-', linewidth=1.5)
    axes4[0, 1].set_xlabel('Time (s)', fontsize=12)
    axes4[0, 1].set_ylabel('Relative Y (m)', fontsize=12)
    axes4[0, 1].set_title('Relative Position Y', fontsize=13, fontweight='bold')
    axes4[0, 1].grid(True, alpha=0.3)
    
    # Relative Z
    axes4[1, 0].plot(time_steps, observations[:, 8], 'g-', linewidth=1.5)
    axes4[1, 0].set_xlabel('Time (s)', fontsize=12)
    axes4[1, 0].set_ylabel('Relative Z (m)', fontsize=12)
    axes4[1, 0].set_title('Relative Position Z', fontsize=13, fontweight='bold')
    axes4[1, 0].grid(True, alpha=0.3)
    
    # Distance to target
    distances = np.sqrt(observations[:, 6]**2 + observations[:, 7]**2 + observations[:, 8]**2)
    axes4[1, 1].plot(time_steps, distances, 'purple', linewidth=2)
    axes4[1, 1].set_xlabel('Time (s)', fontsize=12)
    axes4[1, 1].set_ylabel('Distance (m)', fontsize=12)
    axes4[1, 1].set_title('Distance to Target', fontsize=13, fontweight='bold')
    axes4[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    relative_pos_file = os.path.join(plots_dir, "relative_position.png")
    plt.savefig(relative_pos_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved relative position plot: {relative_pos_file}")
    plt.close(fig4)
    
    # ==================== Plot 5: Gravity Direction ====================
    fig5, axes5 = plt.subplots(3, 1, figsize=(14, 8))
    fig5.suptitle('Gravity Direction (from Observations) over Time', fontsize=16, fontweight='bold')
    
    axes5[0].plot(time_steps, observations[:, 3], 'b-', linewidth=1.5)
    axes5[0].set_xlabel('Time (s)', fontsize=12)
    axes5[0].set_ylabel('Gravity X', fontsize=12)
    axes5[0].set_title('Gravity Direction X', fontsize=13, fontweight='bold')
    axes5[0].grid(True, alpha=0.3)
    
    axes5[1].plot(time_steps, observations[:, 4], 'r-', linewidth=1.5)
    axes5[1].set_xlabel('Time (s)', fontsize=12)
    axes5[1].set_ylabel('Gravity Y', fontsize=12)
    axes5[1].set_title('Gravity Direction Y', fontsize=13, fontweight='bold')
    axes5[1].grid(True, alpha=0.3)
    
    axes5[2].plot(time_steps, observations[:, 5], 'g-', linewidth=1.5)
    axes5[2].set_xlabel('Time (s)', fontsize=12)
    axes5[2].set_ylabel('Gravity Z', fontsize=12)
    axes5[2].set_title('Gravity Direction Z', fontsize=13, fontweight='bold')
    axes5[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    gravity_file = os.path.join(plots_dir, "gravity.png")
    plt.savefig(gravity_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved gravity direction plot: {gravity_file}")
    plt.close(fig5)
    
    print(f"\n{'='*80}")
    print(f"All plots saved to: {plots_dir}")
    print(f"{'='*80}\n")


def main():
    """Main evaluation loop."""
    print("="*80)
    print("HoverVer2 Policy Evaluation in AgileFlight Hover Simulator")
    print("="*80)
    
    # ==================== Load HoverVer2 Policy ====================
    policy_path = os.path.join(os.path.dirname(__file__), "..", "..", args_cli.policy_path)
    params, env_config, action_repeat_loaded, buffer_size = load_hover_policy(policy_path)
    
    # Force action_repeat to 1 for 50Hz policy update rate (matching environment step rate)
    action_repeat = 1
    print(f"\n⚠️  Overriding action_repeat: {action_repeat_loaded} -> {action_repeat} (for 50Hz policy update rate)")
    
    # Create HoverVer2 policy network
    obs_dim = 9  # HoverVer2 observation dimension
    action_dim = 4  # Action dimension
    input_dim = buffer_size * (obs_dim + action_dim)
    
    policy = MLP([input_dim, 128, 128, action_dim], initial_scale=0.2)
    print(f"\n✅ Policy network created:")
    print(f"   Input dimension: {input_dim}")
    print(f"   Hidden layers: [128, 128]")
    print(f"   Output dimension: {action_dim}")
    print(f"   Action repeat: {action_repeat} (manually set for 50Hz)")
    print(f"   Buffer size: {buffer_size}")
    
    # ==================== Setup AgileFlight Hover Environment ====================
    print(f"\n{'='*80}")
    print("Setting up AgileFlight Hover Environment")
    print(f"{'='*80}")
    
    # Parse environment configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=True
    )
    
    # Create environment
    render_mode = "rgb_array" if args_cli.video else None
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)
    
    print(f"✅ Environment created:")
    print(f"   Task: {args_cli.task}")
    print(f"   Num envs: {args_cli.num_envs}")
    print(f"   Observation space: {env.observation_space}")
    print(f"   Action space: {env.action_space}")
    
    # Get environment dt
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt
    print(f"   Step dt: {dt:.4f}s")
    
    # Wrap for video recording if requested
    if args_cli.video:
        output_dir = os.path.join(os.path.dirname(__file__), "..", "output")
        os.makedirs(output_dir, exist_ok=True)
        video_kwargs = {
            "video_folder": os.path.join(output_dir, "videos"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print(f"\n📹 Recording video to: {video_kwargs['video_folder']}")
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    
    # ==================== Setup Observation Normalization ====================
    # HoverVer2 observation space bounds (from hoverVer2.py)
    obs_min = jnp.array([
        -20.0, -20.0, -20.0,  # velocity min
        -1.0, -1.0, -1.0,     # gravity direction min
        -100.0, -100.0, -100.0,  # relative position min
    ])
    obs_max = jnp.array([
        20.0, 20.0, 20.0,     # velocity max
        1.0, 1.0, 1.0,        # gravity direction max
        100.0, 100.0, 100.0,  # relative position max
    ])
    
    # ==================== Initialize Episode ====================
    print(f"\n{'='*80}")
    print("Starting Evaluation Episode")
    print(f"{'='*80}\n")
    
    # Reset environment
    obs_dict, info_dict = env.reset()
    
    # Get observation (hover env returns dict with "policy" key)
    if isinstance(obs_dict, dict):
        obs_torch = obs_dict["policy"]
    else:
        obs_torch = obs_dict
    
    num_envs = obs_torch.shape[0]
    print(f"Number of parallel environments: {num_envs}")
    print(f"Observation shape: {obs_torch.shape}")
    
    # Convert observation from ENU (Isaac Sim) to NED (training) coordinate system
    obs_torch_ned = convert_enu_to_ned_observation(obs_torch)
    
    # Normalize observation
    obs_normalized_jax = normalize_observation(obs_torch_ned, obs_min, obs_max)
    
    # Initialize action-observation buffer
    # Use normalized action directly: [thrust, wx, wy, wz] in [-1, 1] range
    hovering_action_normalized = jnp.array([0.0, 0.0, 0.0, 0.0])  # Normalized thrust -0.4
    
    # Initialize buffer for all environments
    zero_obs = jnp.zeros(obs_dim)
    action_obs_combined_zero = jnp.concatenate([hovering_action_normalized, zero_obs])
    action_obs_buffer = jnp.tile(action_obs_combined_zero[None, :], (num_envs, buffer_size, 1))
    
    # Get initial actions for all environments
    current_actions_jax = []
    for env_idx in range(num_envs):
        buffer_flat = action_obs_buffer[env_idx].reshape(-1)
        action = policy.apply(params, buffer_flat)
        current_actions_jax.append(action)
    current_actions_jax = jnp.stack(current_actions_jax, axis=0)  # (num_envs, 4)
    
    # Initialize action counter
    action_counter = 0
    
    # Statistics tracking
    episode_rewards = []
    episode_steps = 0
    env_terminated = np.zeros(num_envs, dtype=bool)
    
    # Data collection for visualization (track first environment only)
    actions_history = []
    positions_history = []
    observations_history = []
    time_history = []
    
    print(f"Initial observation (env 0, ENU): {obs_torch[0].cpu().numpy()}")
    print(f"Initial observation (env 0, NED converted): {obs_torch_ned[0].cpu().numpy()}")
    print(f"Initial observation (env 0, normalized): {obs_normalized_jax[0]}")
    print(f"Initial action (env 0, NED - network output): {current_actions_jax[0]}")
    # Convert initial action for display
    initial_action_enu = convert_ned_to_enu_action(current_actions_jax[0])
    print(f"Initial action (env 0, ENU - for simulator): {initial_action_enu}")
    print(f"\nRunning evaluation for max {args_cli.max_steps} steps...")
    print(f"Action repeat: {action_repeat} (effective policy rate: {1.0/(dt*action_repeat):.1f}Hz)")
    print(f"⚠️  Actions are converted from NED (network) to ENU (simulator) before applying to environment")
    
    # Collect initial data point for visualization (use NED converted observation)
    actions_history.append(np.array(current_actions_jax[0]))
    observations_history.append(obs_torch_ned[0].cpu().numpy())
    try:
        if hasattr(env, 'unwrapped'):
            base_env = env.unwrapped
        else:
            base_env = env
        if hasattr(base_env, 'scene') and hasattr(base_env.scene, 'articulations'):
            robot = base_env.scene.articulations['robot']
            pos = robot.data.root_pos_w[0].cpu().numpy()
            positions_history.append(pos)
        else:
            positions_history.append(np.zeros(3))
    except Exception:
        positions_history.append(np.zeros(3))
    time_history.append(0.0)
    
    # ==================== Main Evaluation Loop ====================
    for step in range(args_cli.max_steps):
        start_time = time.time()
        
        # Check if we need new actions
        need_new_action = (action_counter % action_repeat) == 0
        
        if need_new_action:
            # Get new actions for all environments
            new_actions = []
            for env_idx in range(num_envs):
                # Roll buffer
                buffer_for_input = jnp.roll(action_obs_buffer[env_idx], shift=-1, axis=0)
                
                # Add empty action + current obs
                empty_action = jnp.zeros(action_dim)
                action_obs_combined = jnp.concatenate([empty_action, obs_normalized_jax[env_idx]])
                buffer_for_input = buffer_for_input.at[-1, :].set(action_obs_combined)
                
                # Get new action
                buffer_flat = buffer_for_input.reshape(-1)
                new_action = policy.apply(params, buffer_flat)
                new_actions.append(new_action)
                
                # Update buffer with new action + current obs
                action_obs_buffer = action_obs_buffer.at[env_idx].set(
                    jnp.roll(action_obs_buffer[env_idx], shift=-1, axis=0)
                )
                action_obs_combined_new = jnp.concatenate([new_action, obs_normalized_jax[env_idx]])
                action_obs_buffer = action_obs_buffer.at[env_idx, -1, :].set(action_obs_combined_new)
            
            current_actions_jax = jnp.stack(new_actions, axis=0)
            action_counter = 1
        else:
            action_counter += 1
        
        # Convert actions from NED (training) to ENU (Isaac Sim) coordinate system
        current_actions_jax_enu = convert_ned_to_enu_action(current_actions_jax)
        
        # Convert actions from JAX to PyTorch
        current_actions_torch = torch.from_numpy(np.array(current_actions_jax_enu)).float()
        current_actions_torch = current_actions_torch.to(obs_torch.device)
        
        # Debug: Print action values for first few steps
        if episode_steps < 5:
            print(f"\nStep {episode_steps + 1} - Action (NED - network output, normalized [-1, 1]):")
            print(f"  {current_actions_jax[0]}")
            print(f"Step {episode_steps + 1} - Action (ENU - for simulator, normalized [-1, 1]):")
            print(f"  {current_actions_torch[0].cpu().numpy()}")
            # Calculate denormalized thrust (matching training env formula)
            thrust_norm = current_actions_torch[0, 0].item()
            thrust_min = 0.0
            thrust_max = 9.0
            thrust_denorm = 0.5 * (thrust_norm + 1.0) * (thrust_max * 4 - thrust_min * 4) + (thrust_min * 4)
            omega_norm = current_actions_torch[0, 1:].cpu().numpy()
            omega_max = 1.5
            omega_denorm = omega_norm * omega_max
            print(f"Step {episode_steps + 1} - Action (ENU, denormalized):")
            print(f"  Thrust: {thrust_denorm:.4f} N (from normalized {thrust_norm:.4f})")
            print(f"  Omega: {omega_denorm} rad/s (from normalized {omega_norm})")
        
        # Step environment
        obs_dict, reward, terminated, truncated, info = env.step(current_actions_torch)
        
        # Get observation
        if isinstance(obs_dict, dict):
            obs_torch = obs_dict["policy"]
        else:
            obs_torch = obs_dict
        
        # Convert observation from ENU (Isaac Sim) to NED (training) coordinate system
        obs_torch_ned = convert_enu_to_ned_observation(obs_torch)
        
        # Normalize observation
        obs_normalized_jax = normalize_observation(obs_torch_ned, obs_min, obs_max)
        
        # Print normalized observation for first 5 steps
        if episode_steps < 5:
            print(f"\nStep {episode_steps + 1} - obs (ENU original):")
            print(f"  {obs_torch[0].cpu().numpy()}")
            print(f"Step {episode_steps + 1} - obs (NED converted):")
            print(f"  {obs_torch_ned[0].cpu().numpy()}")
            print(f"Step {episode_steps + 1} - obs (normalized):")
            print(f"  {np.array(obs_normalized_jax[0])}")
        
        # Track rewards (mean across active environments)
        reward_np = reward.cpu().numpy()
        active_mask = ~env_terminated
        if active_mask.any():
            mean_reward = reward_np[active_mask].mean()
            episode_rewards.append(float(mean_reward))
        
        episode_steps += 1
        
        # Collect data for visualization (first environment only)
        if not env_terminated[0]:
            # Store action
            actions_history.append(np.array(current_actions_jax[0]))
            
            # Store observation (denormalized, in NED coordinate system)
            obs_denorm = obs_torch_ned[0].cpu().numpy()
            observations_history.append(obs_denorm)
            
            # Try to get position from environment
            try:
                # Access the underlying DirectRLEnv
                if hasattr(env, 'unwrapped'):
                    base_env = env.unwrapped
                else:
                    base_env = env
                
                # Get robot position from scene
                if hasattr(base_env, 'scene') and hasattr(base_env.scene, 'articulations'):
                    robot = base_env.scene.articulations['robot']
                    pos = robot.data.root_pos_w[0].cpu().numpy()
                    positions_history.append(pos)
                else:
                    # Fallback: store zeros if position not accessible
                    positions_history.append(np.zeros(3))
            except Exception as e:
                # Fallback: store zeros if position retrieval fails
                positions_history.append(np.zeros(3))
            
            # Store time
            time_history.append(episode_steps * dt)
        
        # Update termination status
        if isinstance(terminated, torch.Tensor):
            env_terminated |= terminated.cpu().numpy()
        if isinstance(truncated, torch.Tensor):
            env_terminated |= truncated.cpu().numpy()
        
        # Print progress every 100 steps
        if (step + 1) % 100 == 0:
            if len(episode_rewards) >= 100:
                mean_reward_100 = np.mean(episode_rewards[-100:])
            else:
                mean_reward_100 = np.mean(episode_rewards)
            active_envs = np.sum(~env_terminated)
            print(f"Step {step+1:4d} | Active envs: {active_envs:3d}/{num_envs} | "
                  f"Mean reward (last 100): {mean_reward_100:8.4f}")
        
        # Check if all environments terminated
        if env_terminated.all():
            print(f"\n⚠️  All environments terminated at step {step+1}")
            break
        
        # Real-time delay
        if args_cli.real_time:
            elapsed = time.time() - start_time
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    # ==================== Print Results ====================
    print(f"\n{'='*80}")
    print("Evaluation Complete")
    print(f"{'='*80}")
    print(f"Total steps: {episode_steps}")
    if len(episode_rewards) > 0:
        print(f"Mean reward: {np.mean(episode_rewards):.4f}")
        print(f"Std reward: {np.std(episode_rewards):.4f}")
        print(f"Min reward: {np.min(episode_rewards):.4f}")
        print(f"Max reward: {np.max(episode_rewards):.4f}")
        print(f"Total reward: {np.sum(episode_rewards):.4f}")
    print(f"Environments terminated: {np.sum(env_terminated)}/{num_envs}")
    print(f"{'='*80}\n")
    
    # ==================== Create Visualizations ====================
    if len(actions_history) > 0:
        output_dir = os.path.join(os.path.dirname(__file__), "..", "output")
        plot_trajectory_data(
            time_steps=np.array(time_history),
            actions_history=actions_history,
            positions_history=positions_history,
            observations_history=observations_history,
            output_dir=output_dir,
            dt=dt
        )
    else:
        print("⚠️  No trajectory data collected for visualization")
    
    # Close environment
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Close simulation app
        simulation_app.close()
