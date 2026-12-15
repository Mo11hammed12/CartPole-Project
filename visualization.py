
"""Training and baseline plots."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_training_plots(metrics, results_dir="results", window=20):
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    rewards = np.asarray(metrics["training_rewards"], dtype=float)
    losses = np.asarray(metrics["losses"], dtype=float)
    eps = np.asarray(metrics["epsilon_history"], dtype=float)

    moving = pd.Series(rewards).rolling(window, min_periods=1).mean()

    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.35, label="Episode reward")
    plt.plot(moving, linewidth=2, label=f"Moving average ({window})")
    plt.axhline(195, linestyle="--", label="Solved reference (195)")
    plt.axhline(475, linestyle=":", label="Strict project target (475)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("DQN Training Rewards")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "training_rewards.png", dpi=160)
    plt.close()

    val = metrics["validation_rewards"]

    if val:
        xs = [x["episode"] for x in val]
        ys = [x["average_reward"] for x in val]

        plt.figure(figsize=(10, 5))
        plt.plot(xs, ys, marker="o", label="Greedy validation average")
        plt.axhline(195, linestyle="--", label="Solved reference (195)")
        plt.axhline(475, linestyle=":", label="Strict project target (475)")
        plt.xlabel("Training episode")
        plt.ylabel("Average validation reward")
        plt.title("DQN Validation Rewards (epsilon = 0)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / "validation_rewards.png", dpi=160)
        plt.close()

    # Replay-buffer warm-up intentionally delays gradient updates. Ignore NaNs
    # from episodes without updates and plot the actual mean Huber loss.
    valid = np.isfinite(losses)
    plt.figure(figsize=(10, 5))
    if valid.any():
        loss_episodes = np.arange(1, len(losses) + 1)[valid]
        valid_losses = losses[valid]
        plt.plot(loss_episodes, valid_losses, alpha=0.35, label="Episode mean Huber loss")
        loss_smooth = pd.Series(valid_losses).rolling(20, min_periods=1).mean()
        plt.plot(loss_episodes, loss_smooth, linewidth=2, label="20-episode trend")
        plt.legend()
    else:
        plt.text(0.5, 0.5, "No optimizer updates were performed",
                 ha="center", va="center", transform=plt.gca().transAxes)
    plt.xlabel("Episode")
    plt.ylabel("Smooth L1 (Huber) loss")
    plt.title("DQN Training Loss (finite updates only)")
    plt.tight_layout()
    plt.savefig(out / "training_loss.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(eps)
    plt.xlabel("Episode")
    plt.ylabel("Epsilon")
    plt.title("Epsilon Decay")
    plt.tight_layout()
    plt.savefig(out / "epsilon_decay.png", dpi=160)
    plt.close()

    pd.DataFrame({
        "episode": np.arange(1, len(rewards) + 1),
        "training_reward": rewards,
        "mean_loss": losses,
        "epsilon": eps,
        "moving_average": moving.to_numpy(),
    }).to_csv(out / "training_metrics.csv", index=False)

    pd.DataFrame([{
        "episode": x["episode"],
        "validation_average_reward": x["average_reward"],
    } for x in val]).to_csv(out / "validation_metrics.csv", index=False)

    print(f"Training plots and CSV metrics saved in: {out.resolve()}")


def plot_architecture_comparison(results_dir="results"):
    results_path = Path(results_dir)

    architectures = {
        "Shallow (128-128)": "shallow",
        "Deep (256-128-64)": "deep",
        "Wide (512)": "wide",
    }

    plt.figure(figsize=(10, 5))

    for label, folder in architectures.items():
        file_path = results_path / folder / "validation_metrics.csv"

        if not file_path.exists():
            print(f"Missing results for {label}: {file_path}")
            continue

        data = pd.read_csv(file_path)

        if not data.empty:
            plt.plot(
                data["episode"],
                data["validation_average_reward"],
                marker="o",
                label=label
            )

    plt.axhline(
        195,
        linestyle="--",
        label="Solved reference (195)"
    )
    plt.axhline(475, linestyle=":", label="Strict project target (475)")

    plt.xlabel("Training Episode")
    plt.ylabel("Average Validation Reward")
    plt.title("Architecture Comparison - Learning Curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_file = results_path / "architecture_comparison.png"
    plt.savefig(output_file, dpi=160)
    plt.close()

    print(f"Architecture comparison plot saved to: {output_file.resolve()}")
