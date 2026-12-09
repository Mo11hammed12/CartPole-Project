# CartPole DQN --- Complete Role 1 + Role 2 + Role 3

This repository implements the prerequisites and the first three roles
from `CartPole-7-roles-0f4e2806.pdf`, following the relevant Stage 1,
Stage 2 and Stage 3 material in `DRL_Project_Fall2026.pdf`.

## Included scope

### Prerequisites / DRL Stage 1

-   CartPole-v1 environment initialization and inspection.
-   State/action space, initial observation, and episode limit.
-   Random-action baseline.
-   Episode reward statistics.
-   Observed ranges of the four state variables.
-   Reward histogram and CSV outputs.

### Role 1 / DRL Stage 2 foundation

-   ReplayBuffer with fixed capacity and random mini-batch sampling.
-   PyTorch DQN with 4 inputs, two 128-unit ReLU hidden layers, and 2
    outputs.
-   Epsilon-greedy `act()`.
-   Episode interaction loop, transition storage, and replay-based
    updates.

### Role 2 / DRL Stage 3

-   Vanilla DQN Bellman target using the target network.
-   MSE loss, backpropagation, gradient clipping, optimizer step.
-   Target network synchronization every configured number of episodes.
-   Exponential epsilon decay.
-   Greedy validation (epsilon = 0, no gradient updates).
-   Shared configuration and random seeds.
-   Training rewards, moving average, validation rewards, loss and
    epsilon plots.
-   Model checkpoint save/load.

### Role 3 / Policy Evaluation

-   Policy evaluation and visualization for the trained CartPole DQN
    agent.
-   Policy grid visualization showing the agent's selected actions
    across states.
-   Model save/load verification.
-   Agent gameplay visualization saved as a GIF.
-   Integration of the Role 3 stage into `main.py`.

Roles 4--7 are not implemented yet.

## Requirements

Recommended: Python 3.10 or 3.11. Python 3.12 should also work with
recent PyTorch and Gymnasium builds.

### Windows PowerShell setup

``` powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks script activation, use Command Prompt:

``` bat
.venv\Scripts\activate.bat
```

## Run commands

Run all prerequisites + baseline + DQN training:

``` powershell
python main.py
```

Run only Stage 1 environment inspection and random baseline:

``` powershell
python main.py --stage baseline
```

Run DQN training only:

``` powershell
python main.py --stage train
```

Quick smoke training (e.g. 20 episodes; not enough to claim the task is
solved):

``` powershell
python main.py --stage train --episodes 20
```

Evaluate a saved model without exploration:

``` powershell
python main.py --stage evaluate
```

Watch the agent during greedy evaluation:

``` powershell
python main.py --stage evaluate --render
```

Run Role 3 policy evaluation and generate its visualizations:

``` powershell
python main.py --stage role3
```

Run component tests (optional):

``` powershell
pip install pytest
python -m pytest -q
```

## Expected outputs

After baseline: - `results/random_baseline_histogram.png` -
`results/random_baseline_rewards.csv` -
`results/random_baseline_state_ranges.csv`

After training: - `results/training_rewards.png` -
`results/validation_rewards.png` - `results/training_loss.png` -
`results/epsilon_decay.png` - `results/training_metrics.csv` -
`results/validation_metrics.csv` - `models/cartpole_dqn.pth`

After Role 3: - `results/policy_grid.png` - `results/agent_playing.gif`

Role 3 uses a trained model checkpoint. Run the training stage first if
the expected checkpoint is not available.

The exact rewards vary by library version, seed, and hardware. Do not
copy invented example numbers into the report.

## Important implementation notes

-   CartPole observation order: cart position, cart velocity, pole
    angle, pole angular velocity.
-   Actions: 0 = left, 1 = right.
-   CartPole-v1 has a 500-step episode limit.
-   The project brief identifies average reward 195 as the success
    threshold.
-   This implementation stores `terminated or truncated` as `done` in
    replay, consistent with the project handout's shown
    transition-storage example.
-   Validation uses `epsilon=0` and does not update network weights.
-   Target-network hard updates happen every `target_update_freq`
    episodes.
-   Training uses CPU if CUDA is unavailable; GPU is selected
    automatically.
-   The project is vanilla DQN, not Double DQN.
-   Role 3 is run separately with `--stage role3`.

## Requirement-to-file checklist

  Requirement                             Implementation
  --------------------------------------- ----------------------------
  Environment setup / inspection          `environment.py`
  Random agent baseline                   `baseline.py`
  Shared settings and seeds               `config.py`
  ReplayBuffer                            `replay_buffer.py`
  DQN architecture and action selection   `networks.py`
  Training loop skeleton                  `training.py`
  Bellman update / loss / optimizer       `training.py`
  Target network                          `training.py`
  Epsilon decay                           `training.py`
  Greedy validation                       `evaluation.py`
  Save/load model                         `evaluation.py`
  Plots and CSV metrics                   `visualization.py`
  Policy evaluation and visualizations    `policy_evaluation.py`
  Role 3 run orchestration                `main.py`
  Smoke tests                             `tests/test_components.py`

## Before submitting

1.  Run the project on your own machine.
2.  Keep the generated CSVs and plots from your actual run.
3.  Record the Python and package versions used.
4.  Confirm your final training and validation results; do not claim
    success unless the measured average reward reaches the stated
    threshold.
5.  Keep later-role work separate so your teammates can integrate it
    cleanly.
