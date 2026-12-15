"""Central configuration for the CartPole DQN project."""
from dataclasses import dataclass
from pathlib import Path
import random
import numpy as np
import torch


@dataclass
class Config:
    env_name: str = "CartPole-v1"
    seed: int = 42

    # Stable DQN defaults for CartPole-v1
    algorithm: str = "double"  # vanilla or double
    episodes: int = 500
    learning_rate: float = 3e-4
    gamma: float = 0.99
    hidden_sizes: tuple = (512,)
    buffer_capacity: int = 50_000
    batch_size: int = 128
    learning_starts: int = 500
    train_frequency: int = 1
    target_tau: float = 0.005

    # Epsilon is scheduled by environment steps, not episode count.
    epsilon_start: float = 1.0
    epsilon_end: float = 0.02
    epsilon_decay_steps: int = 15_000

    # Validation/checkpointing
    validation_frequency: int = 50
    validation_episodes: int = 20
    success_reward: int = 475
    early_stopping_patience: int = 8

    # Outputs
    random_baseline_episodes: int = 10
    moving_average_window: int = 20
    results_dir: str = "results"
    models_dir: str = "models"
    checkpoint_name: str = "cartpole_dqn.pth"

    @property
    def results_path(self) -> Path:
        return Path(self.results_dir)

    @property
    def models_path(self) -> Path:
        return Path(self.models_dir)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
