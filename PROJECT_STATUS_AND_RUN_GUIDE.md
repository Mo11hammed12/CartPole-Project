# Project status and run guide

## Latest results supplied by the project team (2026-12-15)

The latest 500-episode architecture comparison and independent 100-episode evaluation are stored in `results/latest_run/`. These summary CSVs were transcribed from the terminal output supplied in the conversation.

- Wide Double DQN: best validation reward 500; convergence threshold first reached at validation episode 100; 3,586 parameters.
- Independent evaluation: 100 episodes, mean 500.00, standard deviation 0.00, best/worst 500, success rate 100% using the 475-point threshold.
- Shallow: evaluation mean 269.77, success rate 0%.
- Deep: evaluation mean 302.81, success rate 1%.

## Important artifact note

The original ZIP contained older per-episode CSV/plot files from a 1200-episode Shallow/Deep run and a 600-episode Wide run. Those files have been moved to `results/archive_pre_500_episode_run/` so they are not mistaken for the latest 500-episode training run. The exact per-episode reward/loss history from the new terminal run was not supplied, so it has not been fabricated. Regenerate those curves on the project machine with `python main.py --architecture all --algorithm double`.

## Recommended commands

```powershell
pip install -r requirements.txt
python main.py
python main.py --architecture all --algorithm double
python main.py --evaluate --architecture all --algorithm double --eval-episodes 100
python main.py --gif --algorithm double --eval-episodes 100
python grid_search.py --episodes 200 --seed 42
python -m pytest -q
```

`python main.py` trains the default Wide Double DQN for up to 500 episodes. Validation is configured every 50 episodes. The hyperparameter sweep contains 27 runs and may take noticeably longer than one training run.
