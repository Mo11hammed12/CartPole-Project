"""DQN neural network (DRL Stage 2)."""
import random
import numpy as np
import torch
from torch import nn

class DQN(nn.Module):
    """Two-hidden-layer Q-network: state -> 128 -> 128 -> action Q-values."""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state):
        return self.network(state)

    def act(self, state, epsilon: float = 0.0):
        """Epsilon-greedy action selection."""
        if random.random() < epsilon:
            return random.randrange(self.network[-1].out_features)
        with torch.no_grad():
            device = next(self.parameters()).device
            state_tensor = torch.as_tensor(
                np.asarray(state, dtype=np.float32), dtype=torch.float32,
                device=device
            ).unsqueeze(0)
            return int(self.forward(state_tensor).argmax(dim=1).item())
