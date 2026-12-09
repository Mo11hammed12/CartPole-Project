"""DQN training pipeline (DRL Stage 2 + Stage 3 / Role 1 + Role 2)."""
import math
import numpy as np
import torch
from torch import nn, optim
from config import Config
from networks import DQN
from replay_buffer import ReplayBuffer
from evaluation import validate_agent

def train_batch(q_network, target_network, optimizer, replay_buffer,
                batch_size=64, gamma=0.99, device="cpu"):
    """One Double-network-free vanilla DQN Bellman update."""
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    states = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions = torch.as_tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
    rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    next_states = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    dones = torch.as_tensor(dones, dtype=torch.float32, device=device)

    current_q_values = q_network(states).gather(1, actions).squeeze(1)
    with torch.no_grad():
        max_next_q_values = target_network(next_states).max(dim=1).values
        target_q_values = rewards + gamma * max_next_q_values * (1.0 - dones)

    loss = nn.MSELoss()(current_q_values, target_q_values)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=1.0)
    optimizer.step()
    return float(loss.item())

def train_episode(env, q_network, target_network, optimizer, replay_buffer,
                  batch_size=64, gamma=0.99, epsilon=1.0, device="cpu"):
    """Run one training episode and update from replay when enough data exists."""
    state, _ = env.reset()
    episode_reward = 0.0
    episode_losses = []
    terminated = truncated = False

    while not (terminated or truncated):
        action = q_network.act(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        replay_buffer.push(state, action, reward, next_state, done)

        if len(replay_buffer) >= batch_size:
            episode_losses.append(train_batch(
                q_network, target_network, optimizer, replay_buffer,
                batch_size, gamma, device
            ))

        state = next_state
        episode_reward += float(reward)

    mean_loss = float(np.mean(episode_losses)) if episode_losses else float("nan")
    return episode_reward, mean_loss

def train_dqn(env, config: Config):
    """Train vanilla DQN and periodically validate greedily."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    q_network = DQN(state_dim, action_dim, config.hidden_sizes).to(device)
    target_network = DQN(state_dim, action_dim, config.hidden_sizes).to(device)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()

    optimizer = optim.Adam(q_network.parameters(), lr=config.learning_rate)
    replay_buffer = ReplayBuffer(config.buffer_capacity)

    training_rewards = []
    validation_rewards = []
    losses = []
    epsilon_history = []

    for episode in range(config.episodes):
        epsilon = config.epsilon_end + (
            config.epsilon_start - config.epsilon_end
        ) * math.exp(-episode / config.epsilon_decay)
        epsilon_history.append(epsilon)

        # Keep the training reset sequence reproducible.
        # Gymnasium seeds the environment on the first reset; later resets continue its RNG.
        if episode == 0:
            env.reset(seed=config.seed)

        episode_reward, episode_loss = train_episode(
            env, q_network, target_network, optimizer, replay_buffer,
            batch_size=config.batch_size, gamma=config.gamma,
            epsilon=epsilon, device=device
        )
        training_rewards.append(episode_reward)
        losses.append(episode_loss)

        # Match the project brief: periodic target-network hard update by episodes.
        if (episode + 1) % config.target_update_freq == 0:
            target_network.load_state_dict(q_network.state_dict())

        if (episode + 1) % config.validation_frequency == 0 or episode == 0:
            val_mean, val_episode_rewards = validate_agent(
                env, q_network, episodes=config.validation_episodes,
                render=False, seed=config.seed + 50_000 + episode * 100
            )
            validation_rewards.append({
                "episode": episode + 1,
                "average_reward": val_mean,
                "episode_rewards": val_episode_rewards,
            })
            print(
                f"Episode {episode + 1:4d}/{config.episodes} | "
                f"Train reward: {episode_reward:6.1f} | "
                f"Validation avg: {val_mean:6.1f} | "
                f"Epsilon: {epsilon:.3f} | "
                f"Loss: {episode_loss:.5f}"
            )

    metrics = {
        "training_rewards": training_rewards,
        "validation_rewards": validation_rewards,
        "losses": losses,
        "epsilon_history": epsilon_history,
    }
    return q_network, metrics
