"""Configurable DQN neural network."""
import random
import numpy as np
import torch
from torch import nn


class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_sizes=(128, 128)):
        super().__init__()

        if isinstance(hidden_sizes, int):
            hidden_sizes = (hidden_sizes,)
        layers = []
        input_size = state_dim

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size

        layers.append(nn.Linear(input_size, action_dim))

        self.network = nn.Sequential(*layers)
        self.hidden_sizes = tuple(hidden_sizes)

    def forward(self, state):
        return self.network(state)

    def act(self, state, epsilon=0.0):
        if random.random() < epsilon:
            return random.randrange(self.network[-1].out_features)

        with torch.no_grad():
            device = next(self.parameters()).device
            state_tensor = torch.as_tensor(
                np.asarray(state, dtype=np.float32),
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)

            return int(self.forward(state_tensor).argmax(dim=1).item())

