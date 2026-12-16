from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import Config
from environment import make_env
from evaluation import load_model, validate_agent


MODEL_PATHS = {
    "Shallow": "models/shallow_double_model.pth",
    "Deep": "models/deep_double_model.pth",
    "Wide": "models/wide_double_model.pth"
}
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

    all_results = []
    summary_results = []

    RANDOM_BASELINE = 21.6

    for model_name, model_path in MODEL_PATHS.items():

        print(f"\n========== Testing {model_name} Model ==========")

        q_network, checkpoint = load_model(model_path)
        q_network.eval()

        print("Model loaded successfully!")
        print("Architecture:", checkpoint["hidden_sizes"])

        clean_env = make_env(config)

        noisy_env = GaussianNoiseWrapper(
            make_env(config),
            noise_std=NOISE_STD,
            seed=NOISE_SEED
        )

        try:

            print("Testing clean environment...")

            clean_mean, clean_rewards = validate_agent(
                clean_env,
                q_network,
                episodes=EPISODES,
                seed=EVALUATION_SEED
            )

            print("Testing noisy environment...")

            noisy_mean, noisy_rewards = validate_agent(
                noisy_env,
                q_network,
                episodes=EPISODES,
                seed=EVALUATION_SEED
            )

            difference = clean_mean - noisy_mean

            drop_percentage = (
                difference / clean_mean * 100
                if clean_mean > 0 else 0
            )

            print(f"\nClean Average Reward: {clean_mean:.2f}")
            print(f"Noisy Average Reward: {noisy_mean:.2f}")
            print(f"Performance Difference: {difference:.2f}")
            print(f"Performance Drop: {drop_percentage:.2f}%")
            print(f"Random Baseline: {RANDOM_BASELINE:.2f}")

            summary_results.append({
                "Model": model_name,
                "Clean Average": clean_mean,
                "Noisy Average": noisy_mean,
                "Performance Difference": difference,
                "Performance Drop (%)": drop_percentage,
                "Random Baseline": RANDOM_BASELINE
            })

            for episode in range(EPISODES):

                all_results.append({
                    "Model": model_name,
                    "Episode": episode + 1,
                    "Clean Reward": clean_rewards[episode],
                    "Noisy Reward": noisy_rewards[episode]
                })

        finally:
            clean_env.close()
            noisy_env.close()

    output_dir = Path("results/robustness")
    output_dir.mkdir(parents=True, exist_ok=True)

    detailed_results = pd.DataFrame(all_results)
    summary = pd.DataFrame(summary_results)

    detailed_results.to_csv(
        output_dir / "robustness_results.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "robustness_summary.csv",
        index=False
    )

    print("\n========== FINAL COMPARISON ==========")
    print(summary.to_string(index=False))

    plt.figure(figsize=(9, 5))

    x = np.arange(len(summary))
    width = 0.35

    plt.bar(
        x - width / 2,
        summary["Clean Average"],
        width,
        label="Clean"
    )

    plt.bar(
        x + width / 2,
        summary["Noisy Average"],
        width,
        label="Noisy"
    )

    plt.axhline(
        y=RANDOM_BASELINE,
        linestyle="--",
        label="Random Baseline"
    )

    plt.xticks(x, summary["Model"])
    plt.ylabel("Average Reward (Steps)")
    plt.title("Robustness Comparison of DQN Models")
    plt.legend()

    plt.savefig(
        output_dir / "robustness_comparison.png"
    )

    plt.close()

    print("\nAll results saved successfully!")


if __name__ == "__main__":
    main()