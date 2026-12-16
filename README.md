# CartPole DQN Project

This project trains and evaluates Vanilla DQN or Double DQN on Gymnasium's
`CartPole-v1`. It includes three network architectures, reproducible
validation, best-checkpoint selection, plots/CSV files, policy visualization,
and GIF generation.

## What was improved in this version

- Double DQN is the default training algorithm.
- Training runs for up to 500 episodes by default; validation-based early stopping can finish earlier.
- Epsilon decays by environment steps rather than episode number.
- Replay warm-up prevents updates before a useful batch is available.
- Huber loss and gradient clipping reduce the impact of large TD errors.
- The target network is updated gradually (soft update) after optimizer steps.
- Time-limit truncation ends an episode but still allows value bootstrapping.
- Validation is greedy (`epsilon=0`) over 20 fixed seeds by default.
- The best validation checkpoint is restored and saved, rather than blindly
  saving the final training weights.
- Evaluation reports mean, standard deviation, best/worst reward, and success
  rate over 100 episodes by default.
- The GIF uses the actual cart position and pole angle from the environment.

These changes are intended to improve stability; they do not guarantee a
particular score. Use the generated evaluation results as the evidence.

## Install

Recommended Python 3.10 or 3.11:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

## Run

Train the recommended Wide Double DQN model (the strongest architecture in the included evaluation results):

```powershell
python main.py
```

Train all three architectures for comparison:

```powershell
python main.py --architecture all --algorithm double
```

Train Vanilla DQN for comparison:

```powershell
python main.py --architecture all --algorithm vanilla
```

Run a shorter smoke test (not enough to claim the task is solved):

```powershell
python main.py --episodes 30 --architecture wide
```

Evaluate saved checkpoints over 100 episodes:

```powershell
python main.py --evaluate --architecture all --algorithm double --eval-episodes 100
```

Generate a GIF from the best evaluated saved model:

```powershell
python main.py --gif --algorithm double --eval-episodes 100
```

Run component tests:

```powershell
pip install pytest
python -m pytest -q
```

## Outputs

- `models/<architecture>_<algorithm>_model.pth`: selected best-validation model.
- `models/<architecture>_<algorithm>_best_model.pth`: explicit best-checkpoint copy.
- `results/<architecture>/training_rewards.png`
- `results/<architecture>/validation_rewards.png`
- `results/<architecture>/training_loss.png` (Huber loss; replay warm-up episodes without updates are omitted)
- `results/<architecture>/epsilon_decay.png`
- `results/<architecture>/training_metrics.csv`
- `results/<architecture>/validation_metrics.csv`
- `results/architecture_comparison.csv` and `.png` when all architectures are trained.
- `results/best_<architecture>_agent.gif` after GIF generation.

## Important notes

- CartPole-v1 has four observation values, two actions, and a 500-step cap.
- Reward is +1 per surviving timestep; maximum episode reward is 500.
- A success threshold of 475 is used only for optional early stopping. It is
  not a claim that the model achieved that score.
- Results vary with package versions, random seeds, and hardware. Do not put
  expected or illustrative numbers in a report; use your own CSV and console
  output.

## Comprehensive analysis and required hyperparameter sweep

- Open `CartPole_Comprehensive_Analysis.ipynb` from the project root for the five-stage assignment analysis.
- The notebook includes environment inspection, random baseline histogram, replay-buffer/network checks, current architecture/evaluation summaries, learning-curve loading, policy-grid display, checkpoint round-trip verification, GIF display, and cognitive-science discussion.
- Run the professor-required 3-factor sweep (27 configurations) with:

```powershell
python grid_search.py --episodes 200 --seed 42
```

The sweep covers learning rates `[1e-2, 1e-3, 1e-4]`, hidden dimensions `[64, 128, 256]` in a two-layer MLP, and replay-buffer capacities `[1000, 10000, 50000]`. It writes a summary CSV, JSON histories, and plots to `results/hyperparameter_sweep/`. The sweep has been run for all 27 configurations at 200 episodes each, and the committed results are analysed in the report. Note that at 200 episodes the 10,000 and 50,000 replay buffers never fill, so those two conditions are identical by construction and the buffer axis has only two effective levels.

The committed 500-episode run is the source of truth. Per-architecture metrics, plots and policy grids are in `results/<architecture>/`, the cross-architecture summary is `results/architecture_comparison.csv`, the 100-episode greedy evaluation is captured in `results/evaluation_summary.txt`, robustness results are in `results/robustness_summary.csv`, and the hyperparameter sweep is in `results/hyperparameter_sweep/`. Saved checkpoints are in `models/`.
