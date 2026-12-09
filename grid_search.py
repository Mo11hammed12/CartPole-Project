import csv
import json
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from config import Config, set_seed
from environment import make_env
from training import train_dqn


LEARNING_RATES = [1e-4, 1e-3, 1e-2]
HIDDEN_DIMS = [64, 128, 256]


def moving_average(values, window=20):
    arr = np.asarray(values, dtype=float)
    if len(arr) < window or window <= 1:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def run_grid_search(episodes: int = 300, seed: int = 42, output_dir: str = "results"):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    all_histories = {}

    total_runs = len(LEARNING_RATES) * len(HIDDEN_DIMS)
    run_idx = 0

    for lr in LEARNING_RATES:
        for hidden_dim in HIDDEN_DIMS:
            run_idx += 1
            cfg = Config()
            cfg.learning_rate = lr
            cfg.hidden_sizes = (hidden_dim, hidden_dim)
            cfg.episodes = episodes
            cfg.seed = seed

            set_seed(cfg.seed)
            env = make_env(cfg)
            t0 = time.perf_counter()
            try:
                _, metrics = train_dqn(env, cfg)
            finally:
                env.close()

            elapsed_sec = time.perf_counter() - t0
            train_rewards = metrics.get("training_rewards", [])
            val_records = metrics.get("validation_rewards", [])
            val_means = [r["average_reward"] for r in val_records if "average_reward" in r]

            last_20_mean = float(np.mean(train_rewards[-20:])) if train_rewards else float("nan")
            max_train_reward = float(np.max(train_rewards)) if train_rewards else float("nan")
            final_val_mean = float(val_means[-1]) if val_means else float("nan")
            overall_val_mean = float(np.mean(val_means)) if val_means else float("nan")

            row = {
                "run": run_idx,
                "learning_rate": lr,
                "hidden_dim": hidden_dim,
                "episodes": episodes,
                "last_20_train_mean": round(last_20_mean, 2),
                "max_train_reward": round(max_train_reward, 2),
                "final_val_mean": round(final_val_mean, 2),
                "overall_val_mean": round(overall_val_mean, 2),
                "elapsed_sec": round(elapsed_sec, 2),
            }
            summary_rows.append(row)

            key = f"lr={lr:.0e}_h={hidden_dim}"
            all_histories[key] = {
                "learning_rate": lr,
                "hidden_dim": hidden_dim,
                "training_rewards": train_rewards,
                "validation_rewards": val_records,
            }

            print(
                f"[{run_idx}/{total_runs}] lr={lr:.0e}, hidden_dim={hidden_dim} | "
                f"Final Val: {final_val_mean:6.2f} | Last-20 Train: {last_20_mean:6.2f} | "
                f"Time: {elapsed_sec:5.1f}s"
            )

    # Save summary CSV
    csv_path = out_path / "grid_search_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Save full histories JSON
    json_path = out_path / "grid_search_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_histories, f, indent=2)

    # Plot 3x3 heatmap of final validation mean reward
    matrix = np.zeros((len(LEARNING_RATES), len(HIDDEN_DIMS)), dtype=float)
    for i, lr in enumerate(LEARNING_RATES):
        for j, h in enumerate(HIDDEN_DIMS):
            match = next(
                r for r in summary_rows
                if r["learning_rate"] == lr and r["hidden_dim"] == h
            )
            matrix[i, j] = match["final_val_mean"]

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(matrix, cmap="YlGnBu")
    ax.set_xticks(range(len(HIDDEN_DIMS)))
    ax.set_xticklabels([str(h) for h in HIDDEN_DIMS])
    ax.set_yticks(range(len(LEARNING_RATES)))
    ax.set_yticklabels([f"{lr:.0e}" for lr in LEARNING_RATES])
    ax.set_xlabel("Hidden Dimension")
    ax.set_ylabel("Learning Rate")
    ax.set_title("CartPole DQN Grid Search — Final Validation Mean Reward")

    for i in range(len(LEARNING_RATES)):
        for j in range(len(HIDDEN_DIMS)):
            ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax, label="Mean Reward")
    fig.tight_layout()
    fig.savefig(out_path / "grid_search_heatmap.png", dpi=150)
    plt.close(fig)

    # Plot moving-average training curves across all 9 runs
    fig, ax = plt.subplots(figsize=(10, 6))
    for key, hist in all_histories.items():
        ma = moving_average(hist["training_rewards"], window=20)
        ax.plot(ma, label=key)
    ax.set_xlabel("Episode (Moving Average Window = 20)")
    ax.set_ylabel("Training Reward")
    ax.set_title("CartPole DQN Grid Search — Training Curves (3x3)")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path / "grid_search_curves.png", dpi=150)
    plt.close(fig)

    best = max(
        summary_rows,
        key=lambda r: (r["final_val_mean"], r["last_20_train_mean"]),
    )
    print("\n=== BEST CONFIGURATION ===")
    print(best)
    print(f"Saved summary to: {csv_path}")


if __name__ == "__main__":
    run_grid_search(episodes=300, seed=42, output_dir="results")
