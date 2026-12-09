
"""CartPole DQN - Architecture Comparison."""
import argparse
import time
import pandas as pd

from config import Config, set_seed
from environment import make_env
from training import train_dqn
from evaluation import save_model
from visualization import (
    save_training_plots,
    plot_architecture_comparison
)


ARCHITECTURES = {
    "shallow": (128, 128),
    "deep": (256, 128, 64),
    "wide": (512,),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--architecture",
        choices=["all", "shallow", "deep", "wide"],
        default="all"
    )
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()

    selected = (
        ARCHITECTURES.items()
        if args.architecture == "all"
        else [(args.architecture, ARCHITECTURES[args.architecture])]
    )

    comparison_results = []

    for name, hidden_sizes in selected:
        print(f"\n========== {name.upper()} ARCHITECTURE ==========")

        config = Config()
        config.hidden_sizes = hidden_sizes

        if args.episodes is not None:
            config.episodes = args.episodes

        # Same random seed and training settings for every architecture.
        set_seed(config.seed)

        config.results_path.mkdir(parents=True, exist_ok=True)
        config.models_path.mkdir(parents=True, exist_ok=True)

        env = make_env(config)

        try:
            start_time = time.time()

            q_network, metrics = train_dqn(env, config)

            training_time = time.time() - start_time

            architecture_results = config.results_path / name
            architecture_results.mkdir(parents=True, exist_ok=True)

            save_training_plots(
                metrics,
                str(architecture_results),
                config.moving_average_window
            )

            save_model(
                config.models_path / f"{name}_model.pth",
                q_network,
                metrics["training_rewards"],
                metrics["validation_rewards"],
                config
            )

            validation = metrics["validation_rewards"]

            best_reward = max(
                item["average_reward"] for item in validation
            )

            convergence = next(
                (
                    item["episode"]
                    for item in validation
                    if item["average_reward"] >= 195
                ),
                None
            )

            parameter_count = sum(
                parameter.numel()
                for parameter in q_network.parameters()
            )

            comparison_results.append({
                "Architecture": name,
                "Hidden Layers": str(hidden_sizes),
                "Best Reward": best_reward,
                "Convergence Episode": convergence,
                "Parameter Count": parameter_count,
                "Training Time (seconds)": round(training_time, 2)
            })

            print("\nArchitecture Results:")
            print(f"Best validation reward: {best_reward:.2f}")
            print(f"Convergence episode: {convergence}")
            print(f"Parameter count: {parameter_count}")
            print(f"Training time: {training_time:.2f} seconds")

        finally:
            env.close()

    # Save the comparison table after all selected architectures finish.
    if comparison_results:
        comparison_df = pd.DataFrame(comparison_results)

        comparison_file = (
            config.results_path / "architecture_comparison.csv"
        )

        comparison_df.to_csv(comparison_file, index=False)

        print("\n========== FINAL COMPARISON ==========")
        print(comparison_df.to_string(index=False))
        print(f"\nComparison table saved to: {comparison_file.resolve()}")

    # Create the combined learning curve when all three results exist.
    if args.architecture == "all":
        plot_architecture_comparison(config.results_dir)


if __name__ == "__main__":
    main()
