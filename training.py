"""Stable Vanilla DQN / Double DQN training for CartPole-v1."""
import copy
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
                batch_size=128, gamma=0.99, device="cpu",
                algorithm="double"):
    """One DQN update using the Huber loss and clipped gradients."""
    if algorithm not in {"vanilla", "double"}:
        raise ValueError("algorithm must be 'vanilla' or 'double'")

    states, actions, rewards, next_states, terminated = replay_buffer.sample(batch_size)
    states = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions = torch.as_tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
    rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    next_states = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    terminated = torch.as_tensor(terminated, dtype=torch.float32, device=device)

    current_q = q_network(states).gather(1, actions).squeeze(1)
    with torch.no_grad():
        if algorithm == "double":
            next_actions = q_network(next_states).argmax(dim=1, keepdim=True)
            next_q = target_network(next_states).gather(1, next_actions).squeeze(1)
        else:
            next_q = target_network(next_states).max(dim=1).values
        targets = rewards + gamma * next_q * (1.0 - terminated)

    loss = nn.functional.smooth_l1_loss(current_q, targets, beta=1.0)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=5.0)
    optimizer.step()
    return float(loss.item())


def _soft_update(target_network, q_network, tau):
    with torch.no_grad():
        for target_param, online_param in zip(target_network.parameters(), q_network.parameters()):
            target_param.lerp_(online_param, tau)


def _epsilon_by_step(step, config):
    fraction = min(1.0, step / max(1, config.epsilon_decay_steps))
    return config.epsilon_start + fraction * (config.epsilon_end - config.epsilon_start)


def train_dqn(env, config: Config, algorithm=None):
    """Train DQN, retain the best validation checkpoint, and return that policy."""
    algorithm = algorithm or config.algorithm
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
    optimizer_updates = 0
    global_step = 0
    best_validation = -float("inf")
    best_state = copy.deepcopy(q_network.state_dict())
    validations_without_improvement = 0

    try:
        for episode in range(config.episodes):
            state, _ = env.reset(seed=config.seed if episode == 0 else None)
            episode_reward = 0.0
            episode_losses = []
            terminated = truncated = False
            epsilon_history.append(_epsilon_by_step(global_step, config))

            while not (terminated or truncated):
                epsilon = _epsilon_by_step(global_step, config)
                action = q_network.act(state, epsilon=epsilon)
                next_state, reward, terminated, truncated, _ = env.step(action)

                # Bootstrap through time-limit truncation; mask only true termination.
                replay_buffer.push(state, action, reward, next_state, terminated)
                state = next_state
                episode_reward += float(reward)
                global_step += 1

                if (len(replay_buffer) >= max(config.batch_size, config.learning_starts)
                        and global_step % config.train_frequency == 0):
                    loss = train_batch(
                        q_network, target_network, optimizer, replay_buffer,
                        batch_size=config.batch_size, gamma=config.gamma,
                        device=device, algorithm=algorithm,
                    )
                    episode_losses.append(loss)
                    optimizer_updates += 1
                    _soft_update(target_network, q_network, config.target_tau)

            training_rewards.append(episode_reward)
            losses.append(float(np.mean(episode_losses)) if episode_losses else float("nan"))

            if ((episode + 1) % config.validation_frequency == 0
                    or episode == 0):
                val_mean, val_scores = validate_agent(
                    validation_env, q_network,
                    episodes=config.validation_episodes,
                    render=False,
                    seed=config.seed + 50_000,
                )
                validation_rewards.append({
                    "episode": episode + 1,
                    "average_reward": val_mean,
                    "std_reward": float(np.std(val_scores)),
                    "episode_rewards": val_scores,
                })

                improved = val_mean > best_validation
                if improved:
                    best_validation = val_mean
                    best_state = copy.deepcopy(q_network.state_dict())
                    validations_without_improvement = 0
                else:
                    validations_without_improvement += 1

                recent = np.mean(training_rewards[-20:])
                print(
                    f"[{algorithm.upper()}] Episode {episode + 1:4d}/{config.episodes} | "
                    f"Train MA20: {recent:6.1f} | Validation: {val_mean:6.1f} "
                    f"(+/- {np.std(val_scores):.1f}) | Best: {best_validation:.1f} | "
                    f"Epsilon: {_epsilon_by_step(global_step, config):.3f} | "
                    f"Loss: {losses[-1]:.4f}"
                )

                if (best_validation >= config.success_reward
                        and validations_without_improvement >= config.early_stopping_patience):
                    print("Early stopping: strong validation score has plateaued.")
                    break
    finally:
        validation_env.close()

    # Return the best validated policy rather than the final, possibly degraded one.
    q_network.load_state_dict(best_state)
    q_network.eval()
    metrics = {
        "algorithm": algorithm,
        "training_rewards": training_rewards,
        "validation_rewards": validation_rewards,
        "losses": losses,
        "epsilon_history": epsilon_history,
        "best_validation_reward": best_validation,
        "environment_steps": global_step,
        "optimizer_updates": optimizer_updates,
    }
    return q_network, metrics
