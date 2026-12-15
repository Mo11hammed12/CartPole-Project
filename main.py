
"""CartPole DQN - Architecture Comparison + Automatic Best Model GIF."""

import argparse
import time
import pandas as pd

from config import Config, set_seed
from environment import make_env
from training import train_dqn
from evaluation import (
    save_model,
    load_model,
    validate_agent
)
from visualization import (
    save_training_plots,
    plot_architecture_comparison
)

from policy_evaluation import create_agent_gif, save_policy_grid

ARCHITECTURES = {
    "shallow": (128, 128),
    "deep": (256, 128, 64),
    "wide": (512,),
}


def evaluate_models(args):
    """Evaluate saved models without training."""

    config = Config()

    selected_names = (
        list(ARCHITECTURES.keys())
        if args.architecture == "all"
        else [args.architecture]
    )

    for name in selected_names:
        model_path = config.models_path / f"{name}_{args.algorithm}_model.pth"

        if not model_path.exists():
            print(f"\nModel not found: {model_path}")
            continue

        print(f"\n========== {name.upper()} EVALUATION ==========")

        q_network, checkpoint = load_model(model_path)
        env = make_env(config)

        try:
            avg, rewards = validate_agent(
                env,
                q_network,
                episodes=args.eval_episodes,
                seed=config.seed + 100000
            )

            for i, reward in enumerate(rewards, 1):
                print(f"Episode {i:03d}: {int(reward)} steps")

            if not rewards:
                continue

            success = sum(r >= config.success_reward for r in rewards)

            print("\nEvaluation Summary:")
            import numpy as np
            print(f"Average steps: {avg:.2f}")
            print(f"Std deviation: {np.std(rewards):.2f}")
            print(f"Best: {max(rewards):.0f}")
            print(f"Worst: {min(rewards):.0f}")
            print(f"Success rate: {success / len(rewards) * 100:.1f}%")

        finally:
            env.close()


def generate_best_model_gif(args):
    """
    Evaluate all saved architectures,
    automatically select the best one,
    and generate its GIF.
    """

    config = Config()

    print("\n" + "=" * 50)
    print("AUTOMATIC BEST MODEL SELECTION")
    print("=" * 50)

    results = []

    for name in ARCHITECTURES:

        model_path = config.models_path / f"{name}_{args.algorithm}_model.pth"

        if not model_path.exists():
            print(f"\n[SKIPPED] {name}: checkpoint not found")
            continue

        print(f"\nEvaluating {name.upper()}...")

        q_network, _ = load_model(model_path)
        env = make_env(config)

        try:
            average_reward, rewards = validate_agent(
                env,
                q_network,
                episodes=args.eval_episodes,
                seed=config.seed + 100000
            )

            if not rewards:
                print("No evaluation results. Skipping.")
                continue

            success_rate = (
                sum(r >= config.success_reward for r in rewards) / len(rewards)
            ) * 100

            results.append({
                "name": name,
                "path": model_path,
                "average": float(average_reward),
                "success_rate": success_rate,
                "best": max(rewards),
            })

            print(f"Average reward: {average_reward:.2f}")
            print(f"Success rate: {success_rate:.1f}%")
            print(f"Best episode: {max(rewards):.0f}")

        finally:
            env.close()

    if not results:
        raise RuntimeError(
            "No trained model checkpoints were found."
        )

    # Select model with the highest average reward.
    best_model = max(
        results,
        key=lambda item: item["average"]
    )

    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)

    for result in sorted(
        results,
        key=lambda item: item["average"],
        reverse=True
    ):
        marker = " <-- WINNER" if result["name"] == best_model["name"] else ""

        print(
            f"{result['name'].upper():10} | "
            f"Average: {result['average']:.2f} | "
            f"Success: {result['success_rate']:.1f}%"
            f"{marker}"
        )

    print("\n" + "=" * 50)
    print(f"WINNER: {best_model['name'].upper()}")
    print(f"Average reward: {best_model['average']:.2f}")
    print(f"Checkpoint: {best_model['path']}")
    print("=" * 50)

    # Load the actual winning checkpoint.
    q_network, _ = load_model(best_model["path"])

    # Generate GIF using the selected model.
    print("\nGenerating GIF...")

    gif_path = create_agent_gif(
        q_network=q_network,
        model_name=best_model["name"],
        results_dir=str(config.results_path),
        seed=config.seed + 200000,
        max_steps=500,
        fps=30,
        frame_skip=1,
    )

    print("\n" + "=" * 50)
    print("AUTOMATIC GIF GENERATION COMPLETED")
    print(f"Best model: {best_model['name'].upper()}")
    print(f"GIF: {gif_path.resolve()}")
    print("=" * 50)


def main():

    parser = argparse.ArgumentParser(
        description="CartPole Vanilla / Double DQN Architecture Comparison"
    )

    parser.add_argument(
        "--algorithm",
        choices=["vanilla", "double"],
        default="double",
        help="DQN update rule: vanilla or double",
    )

    parser.add_argument(
        "--architecture",
        choices=["all", "shallow", "deep", "wide"],
        default="wide"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=None
    )

    parser.add_argument(
        "--evaluate",
        action="store_true"
    )

    parser.add_argument(
        "--gif",
        action="store_true",
        help="Automatically select the best model and generate GIF"
    )

    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=100
    )

    args = parser.parse_args()

    if args.eval_episodes <= 0:
        parser.error("--eval-episodes must be greater than zero")

    # GIF mode: evaluate all models, select winner, generate GIF.
    if args.gif:
        generate_best_model_gif(args)
        return

    # Normal evaluation mode.
    if args.evaluate:
        evaluate_models(args)
        return

    # Training mode.
    selected = (
        ARCHITECTURES.items()
        if args.architecture == "all"
        else [
            (
                args.architecture,
                ARCHITECTURES[args.architecture]
            )
        ]
    )

    comparison_results = []

    for name, hidden_sizes in selected:

        print(f"\n========== {name.upper()} ARCHITECTURE ==========")

        config = Config()
        config.hidden_sizes = hidden_sizes
        config.algorithm = args.algorithm

        if args.episodes is not None:
            config.episodes = args.episodes

        set_seed(config.seed)

        config.results_path.mkdir(parents=True, exist_ok=True)
        config.models_path.mkdir(parents=True, exist_ok=True)

        env = make_env(config)

        try:
            start_time = time.time()

            q_network, metrics = train_dqn(env, config, algorithm=args.algorithm)

            training_time = time.time() - start_time

            architecture_results = config.results_path / name
            architecture_results.mkdir(parents=True, exist_ok=True)

            save_training_plots(
                metrics,
                str(architecture_results),
                config.moving_average_window
            )

            # train_dqn returns the best validation checkpoint, not the last episode.
            save_model(
                config.models_path / f"{name}_{args.algorithm}_model.pth",
                q_network,
                metrics["training_rewards"],
                metrics["validation_rewards"],
                config
            )
            save_model(
                config.models_path / f"{name}_{args.algorithm}_best_model.pth",
                q_network,
                metrics["training_rewards"],
                metrics["validation_rewards"],
                config
            )
            
            save_policy_grid(
                q_network,
                str(architecture_results)
            )

            validation = metrics["validation_rewards"]

            best_reward = metrics["best_validation_reward"]

            convergence = next(
                (
                    item["episode"]
                    for item in validation
                    if item["average_reward"] >= config.success_reward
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
                "Environment Steps": metrics["environment_steps"],
                "Convergence Episode": convergence,
                "Parameter Count": parameter_count,
                "Training Time (seconds)": round(training_time, 2)
            })

            print(f"Best validation reward: {best_reward:.2f}")
            print(f"Convergence episode: {convergence}")
            print(f"Parameter count: {parameter_count}")
            print(f"Training time: {training_time:.2f} seconds")

        finally:
            env.close()

    if comparison_results:

        comparison_df = pd.DataFrame(comparison_results)

        comparison_file = (
            config.results_path / "architecture_comparison.csv"
        )

        comparison_df.to_csv(comparison_file, index=False)

        print("\n========== FINAL COMPARISON ==========")
        print(comparison_df.to_string(index=False))
        print(f"\nSaved: {comparison_file.resolve()}")

    if args.architecture == "all":
        plot_architecture_comparison(config.results_dir)


if __name__ == "__main__":
    main()

