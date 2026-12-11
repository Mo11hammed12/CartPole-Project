"""Reproducible Vanilla DQN / Double DQN training for CartPole."""
import math
import numpy as np
import torch
from torch import nn, optim

from config import Config
from environment import make_env
from networks import DQN
from replay_buffer import ReplayBuffer
from evaluation import validate_agent


def train_batch(q_network, target_network, optimizer, replay_buffer,
                batch_size=64, gamma=0.99, device="cpu",
                algorithm="vanilla"):
    """Perform one DQN update. Truncation is NOT treated as termination."""
    if algorithm not in {"vanilla", "double"}:
        raise ValueError("algorithm must be 'vanilla' or 'double'")

    states, actions, rewards, next_states, terminated = replay_buffer.sample(batch_size)
    states = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions = torch.as_tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
    rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    next_states = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    terminated = torch.as_tensor(terminated, dtype=torch.float32, device=device)

    current_q_values = q_network(states).gather(1, actions).squeeze(1)
    with torch.no_grad():
        if algorithm == "double":
            # Online network selects the action; target network evaluates it.
            next_actions = q_network(next_states).argmax(dim=1, keepdim=True)
            next_q_values = target_network(next_states).gather(1, next_actions).squeeze(1)
        else:
            # Vanilla DQN selects and evaluates using the target network.
            next_q_values = target_network(next_states).max(dim=1).values

        targets = rewards + gamma * next_q_values * (1.0 - terminated)

    loss = nn.MSELoss()(current_q_values, targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=1.0)
    optimizer.step()
    return float(loss.item())


def train_episode(env, q_network, target_network, optimizer, replay_buffer,
                  batch_size=64, gamma=0.99, epsilon=1.0, device="cpu",
                  algorithm="vanilla", reset_seed=None):
    """Run one episode; both flags end the episode, only terminated masks bootstrap."""
    state, _ = env.reset(seed=reset_seed)
    episode_reward = 0.0
    episode_losses = []
    terminated = truncated = False

    while not (terminated or truncated):
        action = q_network.act(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)

        # Important: a time-limit truncation ends the rollout but still bootstraps.
        replay_buffer.push(state, action, reward, next_state, terminated)

        if len(replay_buffer) >= batch_size:
            episode_losses.append(train_batch(
                q_network, target_network, optimizer, replay_buffer,
                batch_size=batch_size, gamma=gamma, device=device,
                algorithm=algorithm,
            ))

        state = next_state
        episode_reward += float(reward)

    mean_loss = float(np.mean(episode_losses)) if episode_losses else float("nan")
    return episode_reward, mean_loss


def train_dqn(env, config: Config, algorithm=None):
    """Train the requested algorithm and validate in an independent fixed-seed env."""
    algorithm = algorithm or getattr(config, "algorithm", "vanilla")
    if algorithm not in {"vanilla", "double"}:
        raise ValueError("algorithm must be 'vanilla' or 'double'")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    q_network = DQN(state_dim, action_dim, config.hidden_sizes).to(device)
    target_network = DQN(state_dim, action_dim, config.hidden_sizes).to(device)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()

    optimizer = optim.Adam(q_network.parameters(), lr=config.learning_rate)
    replay_buffer = ReplayBuffer(config.buffer_capacity)
    validation_env = make_env(config)

    training_rewards, validation_rewards, losses, epsilon_history = [], [], [], []
    try:
        for episode in range(config.episodes):
            epsilon = config.epsilon_end + (
                config.epsilon_start - config.epsilon_end
            ) * math.exp(-episode / config.epsilon_decay)
            epsilon_history.append(epsilon)

            # Same initial training seed for each algorithm; subsequent resets
            # advance the environment RNG normally.
            reset_seed = config.seed if episode == 0 else None
            episode_reward, episode_loss = train_episode(
                env, q_network, target_network, optimizer, replay_buffer,
                batch_size=config.batch_size, gamma=config.gamma,
                epsilon=epsilon, device=device, algorithm=algorithm,
                reset_seed=reset_seed,
            )
            training_rewards.append(episode_reward)
            losses.append(episode_loss)

            if (episode + 1) % config.target_update_freq == 0:
                target_network.load_state_dict(q_network.state_dict())

            if ((episode + 1) % config.validation_frequency == 0
                    or episode == 0):
                val_mean, val_episode_rewards = validate_agent(
                    validation_env, q_network,
                    episodes=config.validation_episodes,
                    render=False,
                    seed=config.seed + 50_000,
                )
                validation_rewards.append({
                    "episode": episode + 1,
                    "average_reward": val_mean,
                    "episode_rewards": val_episode_rewards,
                })
                print(
                    f"[{algorithm.upper()}] Episode {episode + 1:4d}/{config.episodes} | "
                    f"Train: {episode_reward:6.1f} | Validation: {val_mean:6.1f} | "
                    f"Epsilon: {epsilon:.3f} | Loss: {episode_loss:.5f}"
                )
    finally:
        validation_env.close()

    metrics = {
        "algorithm": algorithm,
        "training_rewards": training_rewards,
        "validation_rewards": validation_rewards,
        "losses": losses,
        "epsilon_history": epsilon_history,
    }
    return q_network, metrics
