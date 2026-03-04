#!/usr/bin/env python3
"""
Evaluation script for testing TrackVer16 policy in AgileFlight Track simulator.

This script loads a trained TrackVer16 policy (JAX/Flax) and evaluates it in the 
AgileFlight Isaac Lab track environment with matching observation space.
"""

import argparse

from isaaclab.app import AppLauncher

# Parse arguments
parser = argparse.ArgumentParser(description="Evaluate TrackVer16 policy in AgileFlight Track Environment")
parser.add_argument("--num_envs", type=int, default=64, help="Number of parallel environments")
parser.add_argument("--policy_path", type=str, 
                   default="/home/carlson/wangzimo/trackVer16_policyVer5.pkl",
                   help="Path to TrackVer16 policy checkpoint")
parser.add_argument("--video", action="store_true", default=False, 
                   help="Record video")
parser.add_argument("--video_length", type=int, default=500, 
                   help="Length of recorded video (steps)")
parser.add_argument("--max_steps", type=int, default=600,
                   help="Maximum number of steps per episode")
parser.add_argument("--real_time", action="store_true", default=False,
                   help="Run in real-time if possible")
parser.add_argument("--task", type=str, 
                   default="Isaac-Track-Crazyflie-v0",
                   help="Task name (default: Isaac-Track-Crazyflie-v0)")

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
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from isaaclab.envs import DirectRLEnv
from isaaclab_tasks.utils import parse_env_cfg

# Import AgileFlight tasks (including track)
import src.isaac_quad_sim2real.tasks

# Import local MLP implementation (adapted from Aquila)
from src.isaac_quad_sim2real.utils.mlp import MLP


def load_track_policy(checkpoint_path):
    """Load trained TrackVer16 policy parameters."""
    print(f"Loading TrackVer16 policy from: {checkpoint_path}")
    
    # Handle NumPy 2.0+ compatibility issue with older pickle files
    import sys
    
    # Create a compatibility layer for numpy._core -> numpy.core
    class NumpyCompatUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'numpy._core.multiarray':
                module = 'numpy.core.multiarray'
            elif module == 'numpy._core.umath':
                module = 'numpy.core.umath'
            return super().find_class(module, name)
    
    # Try loading with custom unpickler first
    try:
        with open(checkpoint_path, 'rb') as f:
            data = NumpyCompatUnpickler(f).load()
    except (ModuleNotFoundError, AttributeError):
        # Fallback to standard pickle if compatibility fix not needed
        with open(checkpoint_path, 'rb') as f:
            data = pickle.load(f)
    
    if isinstance(data, dict):
        params = data['params']
        env_config = data.get('env_config', {})
        final_loss = data.get('final_loss', 'Unknown')
        training_epochs = data.get('num_epochs', data.get('training_epochs', 'Unknown'))
        action_repeat = data.get('action_repeat', 2)
        buffer_size = data.get('action_obs_buffer_size', 50)
    else:
        # Legacy format
        params = data
        env_config = {}
        final_loss = 'Unknown'
        training_epochs = 'Unknown'
        action_repeat = 2
        buffer_size = 50
    
    print("✅ TrackVer16 policy parameters loaded successfully!")
    print(f"   Final loss: {final_loss}")
    print(f"   Training epochs: {training_epochs}")
    print(f"   Action repeat: {action_repeat}")
    print(f"   Buffer size: {buffer_size}")
    
    return params, env_config


def create_policy_network(buffer_size=50, action_dim=4, obs_dim=9):
    """Create TrackVer16 policy network.
    
    Network structure (matching train_trackVer16.py):
    - Input: buffer_size * (obs_dim + action_dim) = 50 * 13 = 650
    - Hidden: 128 -> 128
    - Output: action_dim + 3 = 7 (action + aux_output)
    """
    input_dim = buffer_size * (obs_dim + action_dim)
    output_dim = action_dim + 3
    
    policy = MLP([input_dim, 128, 128, output_dim], initial_scale=0.2)
    
    print(f"✅ Policy network created:")
    print(f"   Input dimension: {input_dim}")
    print(f"   Hidden layers: 128 -> 128")
    print(f"   Output dimension: {output_dim} (action {action_dim} + aux 3)")
    
    return policy


def compute_policy_action(policy, params, obs_tensor, buffer_size=50):
    """Compute policy action from observation.
    
    Args:
        policy: MLP policy network
        params: Policy parameters
        obs_tensor: Observation tensor (batch_size, obs_dim)
        buffer_size: Action-obs buffer size
        
    Returns:
        action_tensor: Action tensor (batch_size, 4)
    """
    # Convert to numpy for JAX
    obs_np = obs_tensor.cpu().numpy()
    
    # Apply policy (JAX)
    output_jax = policy.apply(params, obs_np)  # (batch_size, 7)
    
    # Take only action part (first 4 dimensions)
    action_jax = output_jax[:, :4]
    
    # Convert back to torch
    action_tensor = torch.from_numpy(np.array(action_jax)).to(obs_tensor.device).float()
    
    return action_tensor


def run_evaluation(env: DirectRLEnv, policy, params, max_steps: int = 600, 
                   real_time: bool = False):
    """Run policy evaluation in the environment.
    
    Args:
        env: Isaac Lab environment
        policy: Policy network
        params: Policy parameters
        max_steps: Maximum steps per episode
        real_time: Whether to run in real-time
    """
    print("\n" + "="*80)
    print("Starting TrackVer16 Policy Evaluation")
    print("="*80)
    
    # Get buffer size from env config
    buffer_size = env.unwrapped.cfg.buffer_size
    action_repeat = env.unwrapped.cfg.action_repeat
    
    print(f"Environment info:")
    print(f"  - Number of environments: {env.unwrapped.num_envs}")
    print(f"  - Observation space: {env.observation_space.shape}")
    print(f"  - Action space: {env.action_space.shape}")
    print(f"  - Buffer size: {buffer_size}")
    print(f"  - Action repeat: {action_repeat}")
    print(f"  - Max steps per episode: {max_steps}")
    print(f"  - Policy rate: {env.unwrapped.cfg.policy_rate_hz} Hz")
    print(f"  - Sim rate: {env.unwrapped.cfg.sim_rate_hz} Hz")
    
    # Statistics
    episode_rewards = []
    episode_lengths = []
    tracking_errors = []
    
    # Reset environment
    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    
    print(f"\n{'='*80}")
    print(f"Running evaluation for {max_steps} steps...")
    print(f"{'='*80}\n")
    
    episode_reward = torch.zeros(env.unwrapped.num_envs, device=env.device)
    episode_length = torch.zeros(env.unwrapped.num_envs, device=env.device)
    
    start_time = time.time()
    
    for step in range(max_steps):
        # Compute action from policy
        with torch.no_grad():
            action = compute_policy_action(policy, params, obs, buffer_size)
        
        # Step environment
        obs_dict, reward, terminated, truncated, info = env.step(action)
        obs = obs_dict["policy"]
        
        # Accumulate statistics
        episode_reward += reward
        episode_length += 1
        
        # Track distance to target (negative reward is distance)
        distance_to_target = -reward
        tracking_errors.append(distance_to_target.mean().item())
        
        # Handle episode termination
        done = terminated | truncated
        if done.any():
            # Record completed episodes
            for idx in range(env.unwrapped.num_envs):
                if done[idx]:
                    episode_rewards.append(episode_reward[idx].item())
                    episode_lengths.append(episode_length[idx].item())
                    episode_reward[idx] = 0.0
                    episode_length[idx] = 0.0
        
        # Print progress
        if step % 50 == 0:
            elapsed = time.time() - start_time
            avg_distance = np.mean(tracking_errors[-50:]) if tracking_errors else 0.0
            num_done = done.sum().item()
            fps = (step + 1) / elapsed if elapsed > 0 else 0
            
            print(f"Step {step:4d}/{max_steps}: "
                  f"Avg distance: {avg_distance:6.3f}m, "
                  f"Done: {num_done:4d}/{env.unwrapped.num_envs}, "
                  f"FPS: {fps:.1f}")
        
        # Real-time mode
        if real_time:
            time.sleep(env.unwrapped.cfg.decimation * env.unwrapped.physics_dt)
    
    elapsed_time = time.time() - start_time
    
    # Print final statistics
    print(f"\n{'='*80}")
    print("Evaluation completed!")
    print(f"{'='*80}")
    print(f"Total time: {elapsed_time:.2f}s ({elapsed_time/60:.2f} min)")
    print(f"Average FPS: {max_steps/elapsed_time:.1f}")
    print(f"\nTracking Performance:")
    print(f"  - Average tracking error: {np.mean(tracking_errors):.3f} ± {np.std(tracking_errors):.3f} m")
    print(f"  - Median tracking error: {np.median(tracking_errors):.3f} m")
    print(f"  - Min tracking error: {np.min(tracking_errors):.3f} m")
    print(f"  - Max tracking error: {np.max(tracking_errors):.3f} m")
    
    if episode_rewards:
        print(f"\nEpisode Statistics ({len(episode_rewards)} completed episodes):")
        print(f"  - Average episode reward: {np.mean(episode_rewards):.3f} ± {np.std(episode_rewards):.3f}")
        print(f"  - Average episode length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    
    print(f"{'='*80}\n")
    
    return tracking_errors, episode_rewards, episode_lengths


def plot_results(tracking_errors, episode_rewards, episode_lengths):
    """Plot evaluation results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Plot 1: Tracking error over time
    axes[0, 0].plot(tracking_errors)
    axes[0, 0].set_xlabel('Step')
    axes[0, 0].set_ylabel('Tracking Error (m)')
    axes[0, 0].set_title('Tracking Error Over Time')
    axes[0, 0].grid(True)
    
    # Plot 2: Tracking error distribution
    axes[0, 1].hist(tracking_errors, bins=50, edgecolor='black')
    axes[0, 1].set_xlabel('Tracking Error (m)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Tracking Error Distribution')
    axes[0, 1].grid(True)
    
    # Plot 3: Episode rewards
    if episode_rewards:
        axes[1, 0].plot(episode_rewards, marker='o')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Reward')
        axes[1, 0].set_title('Episode Rewards')
        axes[1, 0].grid(True)
    else:
        axes[1, 0].text(0.5, 0.5, 'No completed episodes', 
                       ha='center', va='center', transform=axes[1, 0].transAxes)
    
    # Plot 4: Episode lengths
    if episode_lengths:
        axes[1, 1].plot(episode_lengths, marker='o')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Length (steps)')
        axes[1, 1].set_title('Episode Lengths')
        axes[1, 1].grid(True)
    else:
        axes[1, 1].text(0.5, 0.5, 'No completed episodes', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
    
    plt.tight_layout()
    
    # Save plot
    output_path = '/tmp/track_eval_results.png'
    plt.savefig(output_path, dpi=150)
    print(f"Results plot saved to: {output_path}")
    
    plt.show()


def main():
    """Main evaluation function."""
    
    # Create environment
    print(f"\n{'='*80}")
    print(f"Creating {args_cli.task} environment with {args_cli.num_envs} parallel environments")
    print(f"{'='*80}\n")
    
    env_cfg = parse_env_cfg(
        args_cli.task, 
        device=args_cli.device, 
        num_envs=args_cli.num_envs
    )
    env = gym.make(args_cli.task, cfg=env_cfg)
    
    # Load policy
    policy_params, env_config = load_track_policy(args_cli.policy_path)
    
    # Create policy network
    buffer_size = env.unwrapped.cfg.buffer_size
    policy = create_policy_network(buffer_size=buffer_size, action_dim=4, obs_dim=9)
    
    # Run evaluation
    tracking_errors, episode_rewards, episode_lengths = run_evaluation(
        env, 
        policy, 
        policy_params,
        max_steps=args_cli.max_steps,
        real_time=args_cli.real_time
    )
    
    # Plot results
    print("Generating plots...")
    plot_results(tracking_errors, episode_rewards, episode_lengths)
    
    # Close environment
    env.close()
    
    # Close simulation
    simulation_app.close()


if __name__ == "__main__":
    main()
