"""Run project prerequisites, Role 1, Role 2, and Policy Evaluation."""
import argparse
from pathlib import Path
from config import Config, set_seed
from environment import make_env, inspect_environment
from baseline import run_random_agent, save_baseline_outputs
from training import train_dqn
from evaluation import save_model, validate_agent
from visualization import save_training_plots

def parse_args():
    parser = argparse.ArgumentParser(description="CartPole DQN — Policy Evaluation and Visualization")
    parser.add_argument("--stage", choices=["all", "baseline", "train", "evaluate", "role3"],
                        default="all", help="Which project stage to run")
    parser.add_argument("--episodes", type=int, default=None,
                        help="Override DQN training episodes")
    parser.add_argument("--render", action="store_true",
                        help="Render a greedy evaluation episode")
    return parser.parse_args()

def main():
    args = parse_args()
    config = Config()
    if args.episodes is not None:
        config.episodes = args.episodes

    config.results_path.mkdir(parents=True, exist_ok=True)
    config.models_path.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed)

    if args.stage in ("all", "baseline"):
        env = make_env(config)
        try:
            inspect_environment(env, config.seed)
            rewards, states = run_random_agent(
                env, episodes=config.random_baseline_episodes, seed=config.seed
            )
            save_baseline_outputs(rewards, states, config.results_dir)
        finally:
            env.close()

    if args.stage in ("all", "train"):
        env = make_env(config)
        try:
            q_network, metrics = train_dqn(env, config)
            save_training_plots(
                metrics, config.results_dir, config.moving_average_window
            )
            save_model(
                config.models_path / config.checkpoint_name,
                q_network, metrics["training_rewards"],
                metrics["validation_rewards"], config
            )
        finally:
            env.close()

    if args.stage == "role3":
        from evaluation import load_model
        from policy_evaluation import save_policy_grid, verify_save_load, create_agent_gif

        model_path = config.models_path / config.checkpoint_name
        if not model_path.exists():
            raise FileNotFoundError(
                f"No checkpoint found at {model_path}. Run: python main.py --stage train"
            )

        q_network, checkpoint = load_model(model_path, hidden_dim=config.hidden_dim)
        q_network, checkpoint = verify_save_load(
            q_network, model_path, hidden_dim=config.hidden_dim
        )
        save_policy_grid(q_network, config.results_dir)
        create_agent_gif(q_network, config.env_name, config.results_dir, config.seed)

    if args.stage == "evaluate":
        from evaluation import load_model
        model_path = config.models_path / config.checkpoint_name
        if not model_path.exists():
            raise FileNotFoundError(
                f"No checkpoint found at {model_path}. Run: python main.py --stage train"
            )
        q_network, checkpoint = load_model(
            model_path, hidden_dim=config.hidden_dim
        )
        env = make_env(config, render_mode="human" if args.render else None)
        try:
            avg, rewards = validate_agent(
                env, q_network, episodes=10, render=args.render,
                seed=config.seed + 90_000
            )
            print(f"Greedy evaluation rewards: {rewards}")
            print(f"Average evaluation reward: {avg:.2f}")
            print("Success threshold from project brief: average reward >= 195")
        finally:
            env.close()

if __name__ == "__main__":
    main()
