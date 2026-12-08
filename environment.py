"""CartPole-v1 environment helpers (DRL Stage 1, Task 1.1)."""
import gymnasium as gym
from config import Config

STATE_NAMES = [
    "Cart position",
    "Cart velocity",
    "Pole angle",
    "Pole angular velocity",
]

def make_env(config: Config, render_mode=None):
    """Create a fresh CartPole environment."""
    return gym.make(config.env_name, render_mode=render_mode)

def inspect_environment(env, seed: int = 42):
    """Print the required environment and MDP information."""
    observation, info = env.reset(seed=seed)
    env.action_space.seed(seed)
    print("\n========== ENVIRONMENT INSPECTION ==========")
    print(f"Environment: {env.spec.id}")
    print(f"State space shape: {env.observation_space.shape}")
    print(f"State space: {env.observation_space}")
    print(f"Action space size: {env.action_space.n}")
    print(f"Action space: {env.action_space}")
    print(f"Initial observation: {observation}")
    print(f"Maximum episode steps: {env.spec.max_episode_steps}")
    print("\nObservation meaning:")
    for i, name in enumerate(STATE_NAMES):
        print(f"  {i}: {name}")
    print("Actions: 0 = push cart left, 1 = push cart right")
    print("Reward: +1 for each timestep the pole remains balanced.")
    print("============================================\n")
    return observation
