"""Central configuration shared by Role 1 and Role 2."""
from dataclasses import dataclass
from pathlib import Path
import random
import numpy as np
import torch

@dataclass
class Config:
    env_name: str = "CartPole-v1"
    seed: int = 42

    # Role 2 / DQN training
    algorithm: str = "vanilla"  # vanilla or double
    episodes: int = 500
    learning_rate: float = 1e-3
    gamma: float = 0.99
    hidden_sizes: tuple = (128, 128)
    buffer_capacity: int = 10_000
    batch_size: int = 64
    target_update_freq: int = 10
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 200.0

    # Validation
    validation_frequency: int = 50
    validation_episodes: int = 5

    # Reproducibility / outputs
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
    # Reproducibility where supported; CPU is used by default for this project.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
