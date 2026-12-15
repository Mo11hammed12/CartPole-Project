"""Systematic 3-factor hyperparameter sweep for CartPole DQN.

Professor's requested factors:
  learning rate: 1e-2, 1e-3, 1e-4
  hidden dimension: 64, 128, 256 (two hidden layers: h x h)
  replay-buffer capacity: 1,000, 10,000, 50,000

Run from the project root:
  python grid_search.py --episodes 200 --seed 42

The sweep runs 27 configurations. It writes raw results and plots; it does not
claim a best setting until the experiment has actually been executed.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import Config, set_seed
from environment import make_env
from training import train_dqn

LEARNING_RATES = [1e-2, 1e-3, 1e-4]
HIDDEN_DIMS = [64, 128, 256]
BUFFER_SIZES = [1_000, 10_000, 50_000]


def run_grid_search(episodes: int = 200, seed: int = 42,
                    output_dir: str = "results/hyperparameter_sweep") -> pd.DataFrame:
    if episodes <= 0:
        raise ValueError("episodes must be a positive integer")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    histories: dict[str, dict] = {}

    total_runs = len(LEARNING_RATES) * len(HIDDEN_DIMS) * len(BUFFER_SIZES)
    run_idx = 0

    for buffer_size in BUFFER_SIZES:
        for lr in LEARNING_RATES:
            for hidden_dim in HIDDEN_DIMS:
                run_idx += 1
                cfg = Config()
                cfg.algorithm = "double"
                cfg.episodes = episodes
                cfg.seed = seed
                cfg.learning_rate = lr
                # The assignment's hidden_dim experiment uses a two-layer MLP.
                cfg.hidden_sizes = (hidden_dim, hidden_dim)
                cfg.buffer_capacity = buffer_size
                cfg.validation_frequency = 50
                cfg.validation_episodes = 5
                # Keep all configurations on the same episode budget.
                # CartPole's maximum reward is 500, so 501 disables success-based stopping.
                cfg.success_reward = 501
                cfg.early_stopping_patience = episodes + 1

                set_seed(seed)
                env = make_env(cfg)
                started = time.perf_counter()
                try:
                    q_network, metrics = train_dqn(env, cfg, algorithm="double")
                finally:
                    env.close()
                elapsed = time.perf_counter() - started

                train_rewards = metrics["training_rewards"]
                val_records = metrics["validation_rewards"]
                val_means = [float(r["average_reward"]) for r in val_records]
                best_val = max(val_means) if val_means else float("nan")
                final_val = val_means[-1] if val_means else float("nan")
                last20 = float(np.mean(train_rewards[-20:])) if train_rewards else float("nan")
                params = sum(p.numel() for p in q_network.parameters())

                row = {
                    "run": run_idx,
                    "algorithm": "double",
                    "learning_rate": lr,
                    "hidden_dim_per_layer": hidden_dim,
                    "hidden_sizes": str((hidden_dim, hidden_dim)),
                    "buffer_capacity": buffer_size,
                    "episodes_requested": episodes,
                    "episodes_completed": len(train_rewards),
                    "best_validation_reward": round(best_val, 3),
                    "final_validation_reward": round(final_val, 3),
                    "last_20_training_mean": round(last20, 3),
                    "environment_steps": int(metrics["environment_steps"]),
                    "optimizer_updates": int(metrics["optimizer_updates"]),
                    "parameter_count": int(params),
                    "training_time_seconds": round(elapsed, 2),
                }
                summary_rows.append(row)

                key = f"buf={buffer_size}_lr={lr:.0e}_hidden={hidden_dim}"
                histories[key] = {
                    "config": {
                        "learning_rate": lr,
                        "hidden_dim_per_layer": hidden_dim,
                        "buffer_capacity": buffer_size,
                        "seed": seed,
                    },
                    "training_rewards": [float(x) for x in train_rewards],
                    "validation_rewards": val_records,
                    "losses": [None if not np.isfinite(x) else float(x) for x in metrics["losses"]],
                }

                print(
                    f"[{run_idx}/{total_runs}] buffer={buffer_size} lr={lr:.0e} "
                    f"hidden={hidden_dim} | best val={best_val:.1f} "
                    f"final val={final_val:.1f} | {elapsed:.1f}s"
                )

    df = pd.DataFrame(summary_rows)
    csv_path = out_path / "hyperparameter_sweep_summary.csv"
    df.to_csv(csv_path, index=False)
    json_path = out_path / "hyperparameter_sweep_histories.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2)

    # One heatmap per replay-buffer capacity: rows=learning rates, columns=hidden dims.
    fig, axes = plt.subplots(1, len(BUFFER_SIZES), figsize=(15, 4.8), constrained_layout=True)
    for ax, buffer_size in zip(axes, BUFFER_SIZES):
        subset = df[df["buffer_capacity"] == buffer_size]
        matrix = np.zeros((len(LEARNING_RATES), len(HIDDEN_DIMS)), dtype=float)
        for i, lr in enumerate(LEARNING_RATES):
            for j, hidden_dim in enumerate(HIDDEN_DIMS):
                match = subset[(subset.learning_rate == lr) &
                               (subset.hidden_dim_per_layer == hidden_dim)]
                matrix[i, j] = float(match.iloc[0]["best_validation_reward"])
        im = ax.imshow(matrix, vmin=0, vmax=500, aspect="auto")
        ax.set_xticks(range(len(HIDDEN_DIMS)), labels=[str(x) for x in HIDDEN_DIMS])
        ax.set_yticks(range(len(LEARNING_RATES)), labels=[f"{x:.0e}" for x in LEARNING_RATES])
        ax.set_xlabel("Hidden units per layer")
        ax.set_ylabel("Learning rate")
        ax.set_title(f"Replay buffer = {buffer_size:,}")
        for i in range(len(LEARNING_RATES)):
            for j in range(len(HIDDEN_DIMS)):
                value = matrix[i, j]
                ax.text(j, i, f"{value:.0f}" if np.isfinite(value) else "n/a",
                        ha="center", va="center")
    fig.colorbar(im, ax=axes, label="Best validation reward", shrink=0.85)
    fig.suptitle("Double DQN hyperparameter sweep (200 episodes per run)")
    fig.savefig(out_path / "hyperparameter_sweep_heatmaps.png", dpi=160)
    plt.close(fig)

    # Plot final validation scores for every configuration, grouped by buffer size.
    fig, ax = plt.subplots(figsize=(12, 6))
    for buffer_size in BUFFER_SIZES:
        subset = df[df.buffer_capacity == buffer_size]
        labels = [f"{lr:.0e}/h{hd}" for lr, hd in
                  zip(subset.learning_rate, subset.hidden_dim_per_layer)]
        ax.plot(labels, subset.best_validation_reward, marker="o", label=f"Buffer {buffer_size:,}")
    ax.set_xlabel("Learning rate / hidden units per layer")
    ax.set_ylabel("Best validation reward")
    ax.set_ylim(0, 520)
    ax.set_title("Hyperparameter sweep — best validation reward")
    ax.tick_params(axis="x", rotation=55)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path / "hyperparameter_sweep_comparison.png", dpi=160)
    plt.close(fig)

    best = df.sort_values(
        ["best_validation_reward", "final_validation_reward", "last_20_training_mean"],
        ascending=False,
    ).iloc[0]
    print("\n=== BEST OBSERVED CONFIGURATION (from this sweep only) ===")
    print(best.to_string())
    print(f"\nSaved summary: {csv_path.resolve()}")
    print(f"Saved histories: {json_path.resolve()}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CartPole Double DQN 3-factor hyperparameter sweep")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/hyperparameter_sweep")
    args = parser.parse_args()
    run_grid_search(episodes=args.episodes, seed=args.seed, output_dir=args.output_dir)
