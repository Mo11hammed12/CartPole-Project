"""Random-agent baseline (DRL Stage 1, Task 1.2)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from environment import STATE_NAMES

def run_random_agent(env, episodes=10, seed=42):
    """Run random actions and return episode rewards and observed states."""
    rewards = []
    observed_states = []

    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        episode_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            observed_states.append(state.copy())
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += float(reward)
            state = next_state

        rewards.append(episode_reward)
        print(f"Random episode {episode + 1:02d}/{episodes}: reward={episode_reward:.1f}")

    rewards = np.asarray(rewards, dtype=np.float32)
    states = np.asarray(observed_states, dtype=np.float32)

    print("\n========== RANDOM AGENT BASELINE ==========")
    print(f"Episodes: {episodes}")
    print(f"Average reward: {rewards.mean():.2f}")
    print(f"Minimum reward: {rewards.min():.2f}")
    print(f"Maximum reward: {rewards.max():.2f}")
    print("\nObserved state ranges:")
    for i, name in enumerate(STATE_NAMES):
        print(f"{name}: min={states[:, i].min():.4f}, max={states[:, i].max():.4f}")
    print("===========================================\n")
    return rewards, states

def save_baseline_outputs(rewards, states, results_dir="results"):
    """Save histogram and state-range CSV."""
    import pandas as pd
    from pathlib import Path
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.hist(rewards, bins=min(10, len(rewards)), edgecolor="black")
    plt.title("CartPole Random Agent Reward Distribution")
    plt.xlabel("Episode reward")
    plt.ylabel("Number of episodes")
    plt.tight_layout()
    plt.savefig(out / "random_baseline_histogram.png", dpi=160)
    plt.close()

    rows = []
    for i, name in enumerate(STATE_NAMES):
        rows.append({
            "state_variable": name,
            "minimum_observed": float(states[:, i].min()),
            "maximum_observed": float(states[:, i].max()),
            "mean_observed": float(states[:, i].mean()),
        })
    pd.DataFrame(rows).to_csv(out / "random_baseline_state_ranges.csv", index=False)
    pd.DataFrame({"episode": range(1, len(rewards) + 1), "reward": rewards}).to_csv(
        out / "random_baseline_rewards.csv", index=False
    )
    print(f"Baseline files saved in: {out.resolve()}")
