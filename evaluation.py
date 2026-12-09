
"""Greedy evaluation and checkpoint save/load helpers."""
from pathlib import Path
import numpy as np
import torch
from networks import DQN


def validate_agent(env, q_network, episodes=5, render=False, seed=10_000):
    """Evaluate without exploration or gradient updates (epsilon=0)."""
    total_rewards = []
    was_training = q_network.training
    q_network.eval()

    try:
        for episode in range(episodes):
            state, _ = env.reset(seed=seed + episode)
            episode_reward = 0.0
            terminated = truncated = False

            while not (terminated or truncated):
                action = q_network.act(state, epsilon=0.0)
                state, reward, terminated, truncated, _ = env.step(action)
                episode_reward += float(reward)

                if render and episode == 0:
                    env.render()

            total_rewards.append(episode_reward)

    finally:
        q_network.train(was_training)

    return float(np.mean(total_rewards)), total_rewards


def save_model(path, q_network, training_rewards, validation_rewards, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state_dict": q_network.state_dict(),
        "training_rewards": training_rewards,
        "validation_rewards": validation_rewards,
        "state_dim": 4,
        "action_dim": 2,
        "hidden_sizes": q_network.hidden_sizes,
        "config": vars(config),
    }, path)

    print(f"Model saved to: {path}")


def load_model(path, state_dim=4, action_dim=2,
               hidden_dim=128, map_location="cpu"):

    checkpoint = torch.load(
        path,
        map_location=map_location,
        weights_only=False
    )

    hidden_sizes = checkpoint.get("hidden_sizes")

    if hidden_sizes is None:
        hidden_sizes = checkpoint.get(
            "config", {}
        ).get("hidden_sizes", (hidden_dim, hidden_dim))

    q_network = DQN(
        state_dim,
        action_dim,
        tuple(hidden_sizes)
    )

    q_network.load_state_dict(checkpoint["model_state_dict"])
    q_network.eval()

    return q_network, checkpoint
