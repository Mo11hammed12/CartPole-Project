# Role 7 multiseed: vanilla DQN vs Double DQN

Ten CartPole-v1 runs: five seeds (42-46) on vanilla DQN and the same five seeds on Double DQN,
at commit `a05dd0b` (branch `ta3delat`) of `github.com/Mo11hammed12/CartPole-Project`.

## Files

| File | What it is |
| --- | --- |
| `analyse.py` | Reproduces Tables 2, 3 and 4 of the report from `summary_runs.csv`: means and sample sds, paired mean differences, pooled and paired sds, paired t-tests (df = 4) and two-sided p-values, and the per-run table. Standard library only, no torch or numpy. |
| `summary_runs.csv` | One row per run: peak validation mean and the episode it occurred at, final validation mean, final-100 training mean, mean validation over all 11 checkpoints, total environment steps, wall-clock seconds, exit code. |
| `summary_by_algorithm.csv` | Mean and sample sd per algorithm for each summary metric. |
| `validation_curves.csv` | Greedy validation mean at each of the 11 checkpoints, one row per run per checkpoint. |
| `per_run/` | The three CSVs each run wrote, unedited: `training_metrics.csv` (per-episode reward, loss, epsilon, moving average), `validation_metrics.csv` (the 11 checkpoints), `architecture_comparison.csv` (best reward, convergence episode, parameter count, training time). Ten runs x three files. |
| `validation_curves_by_seed.png` | Figure 2 of the report: validation mean against episode, one line per seed, with the five-seed mean and a +-1 sd band. |
| `peak_and_final_by_seed.png` | Figure 3 of the report: peak and final validation per seed, vanilla against Double DQN. |

## Running the analysis

```
cd results/role7_multiseed
python3 analyse.py
```

It reads `summary_runs.csv` from its own directory, or a path you pass as the first argument, and
prints Tables 2, 3 and 4. Differences are taken as vanilla minus Double DQN, paired by seed.

## Environment the runs used

Python 3.10.12, PyTorch 2.14.1+cpu, Gymnasium 1.4.0, NumPy 2.2.6, CPU only.

## Notes

The repository has no `--seed` flag: the seed was set in `config.py` before each run, with every
other setting at the repository default. Because the repository writes to fixed output paths, each
run's files were copied out into `per_run/` before the next run started.

No model checkpoints are included. The CSVs above are everything needed to reproduce the tables.
