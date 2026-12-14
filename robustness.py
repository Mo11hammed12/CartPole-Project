from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import Config
from environment import make_env
from evaluation import load_model, validate_agent


MODEL_PATH = "models/shallow_model.pth"
NOISE_STD = 0.05
EPISODES = 20
EVALUATION_SEED = 10000
NOISE_SEED = 42


class GaussianNoiseWrapper(gym.ObservationWrapper):

    def __init__(self, env, noise_std, seed):
        super().__init__(env)

        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=env.observation_space.shape,
            dtype=np.float32
        )

    def observation(self, observation):

        noise = self.rng.normal(
            0,
            self.noise_std,
            size=observation.shape
        )

        return (observation + noise).astype(np.float32)


def main():

    config = Config()

    q_network, checkpoint = load_model(MODEL_PATH)
    q_network.eval()

    print("Model loaded successfully!")
    print("Architecture:", checkpoint["hidden_sizes"])
    print("Noise level:", NOISE_STD)
    print("Number of episodes:", EPISODES)

    clean_env = make_env(config)

    noisy_env = GaussianNoiseWrapper(
        make_env(config),
        noise_std=NOISE_STD,
        seed=NOISE_SEED
    )

    try:

        print("\nTesting clean environment...")

        clean_mean, clean_rewards = validate_agent(
            clean_env,
            q_network,
            episodes=EPISODES,
            seed=EVALUATION_SEED
        )

        print("\nTesting noisy environment...")

        noisy_mean, noisy_rewards = validate_agent(
            noisy_env,
            q_network,
            episodes=EPISODES,
            seed=EVALUATION_SEED
        )

        performance_drop = clean_mean - noisy_mean

        print("\n========== ROBUSTNESS RESULTS ==========")

        print(f"Clean Average Reward: {clean_mean:.2f}")
        print(f"Noisy Average Reward: {noisy_mean:.2f}")
        print(f"Performance Difference: {performance_drop:.2f}")

        if clean_mean > 0:
            drop_percentage = (
                performance_drop / clean_mean
            ) * 100

            print(f"Performance Drop: {drop_percentage:.2f}%")

        results = pd.DataFrame({
            "Episode": range(1, EPISODES + 1),
            "Clean Reward": clean_rewards,
            "Noisy Reward": noisy_rewards
        })

        output_dir = Path("results/robustness")
        output_dir.mkdir(parents=True, exist_ok=True)

        results.to_csv(
            output_dir / "robustness_results.csv",
            index=False
        )

        plt.figure(figsize=(8, 5))

        plt.bar(
            ["Clean", "Noisy"],
            [clean_mean, noisy_mean]
        )

        plt.ylabel("Average Reward")
        plt.title("DQN Robustness Testing")

        plt.savefig(
            output_dir / "robustness_comparison.png"
        )

        plt.close()

        print("\nResults saved successfully!")

    finally:
        clean_env.close()
        noisy_env.close()


if __name__ == "__main__":
    main()