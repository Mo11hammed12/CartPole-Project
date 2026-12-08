"""Small smoke tests for the core components. Run: python -m pytest -q"""
import numpy as np
import torch
from replay_buffer import ReplayBuffer
from networks import DQN
from training import train_batch

def test_replay_buffer_shapes():
    buffer = ReplayBuffer(20)
    for i in range(10):
        buffer.push(np.zeros(4), i % 2, 1.0, np.ones(4), False)
    states, actions, rewards, next_states, dones = buffer.sample(4)
    assert states.shape == (4, 4)
    assert actions.shape == (4,)
    assert rewards.shape == (4,)
    assert next_states.shape == (4, 4)
    assert dones.shape == (4,)

def test_dqn_output_shape():
    model = DQN(4, 2, 128)
    output = model(torch.zeros(3, 4))
    assert output.shape == (3, 2)

def test_train_batch_returns_finite_loss():
    online = DQN(4, 2)
    target = DQN(4, 2)
    target.load_state_dict(online.state_dict())
    buffer = ReplayBuffer(100)
    for _ in range(80):
        buffer.push(np.random.randn(4), 0, 1.0, np.random.randn(4), False)
    optimizer = torch.optim.Adam(online.parameters(), lr=1e-3)
    loss = train_batch(online, target, optimizer, buffer, batch_size=16)
    assert np.isfinite(loss)
