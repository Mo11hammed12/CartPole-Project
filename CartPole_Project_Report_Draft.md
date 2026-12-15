# The Curious CartPole — Project Report Draft

**Course:** Computational Cognitive Science — Fall 2026  
**Environment:** Gymnasium `CartPole-v1`  
**Algorithm:** Double DQN  

> **Report status:** This draft includes the latest 500-episode training summary and independent 100-episode evaluation supplied in the terminal output. The assignment also requires an empirical 27-configuration hyperparameter sweep. The corrected sweep script is included, but its results must be generated before final submission; no unrun results are fabricated.

## 1. Introduction and Problem Statement

The objective is to train a Deep Reinforcement Learning agent to balance a pole mounted on a moving cart in Gymnasium's `CartPole-v1`. The MDP state has four continuous variables: cart position, cart velocity, pole angle, and pole angular velocity. The action space has two actions (0 = left, 1 = right). The environment gives +1 reward per surviving time step and caps each episode at 500 steps.

## 2. Methodology

### 2.1 Double DQN

The online network selects the next action and the target network evaluates it, reducing overestimation compared with using a single network for both operations. The target is `r + gamma * (1 - terminated) * Q_target(next_state, argmax_a Q_online(next_state, a))`. The project uses Huber/Smooth L1 loss and gradient clipping.

### 2.2 Architectures

- Shallow: `(128, 128)`
- Deep: `(256, 128, 64)`
- Wide: `(512,)`

### 2.3 Training configuration

| Setting | Value |
|---|---|
| Algorithm | Double DQN |
| Episodes | 500 maximum |
| Learning rate | 3e-4 |
| Gamma | 0.99 |
| Replay capacity | 50,000 |
| Batch size | 128 |
| Replay warm-up | 500 transitions |
| Target update | Soft update, tau=0.005 |
| Epsilon | 1.0 to 0.02 over 15,000 environment steps |
| Validation | Every 50 episodes, 20 episodes per checkpoint |
| Early-stop threshold | 475 |
| Loss | Huber / Smooth L1 |
| Gradient clipping | max norm 5.0 |

## 3. Results

### 3.1 Architecture comparison

| Architecture | Hidden layers | Best validation | Environment steps | First validation >=475 | Parameters | Training time (s) |
|---|---|---:|---:|---:|---:|---:|
| Shallow | (128,128) | 273.7 | 41,917 | Not reached | 17,410 | 153.33 |
| Deep | (256,128,64) | 327.9 | 29,522 | Not reached | 42,562 | 139.31 |
| Wide | (512,) | 500.0 | 58,110 | 100 | 3,586 | 208.91 |

### 3.2 Independent greedy evaluation (100 episodes)

The assignment sample marks 195 as the solved reference. The reported success rate below uses the project’s stricter 475-point threshold.

| Architecture | Mean | Std. dev. | Best | Worst | Successful episodes | Success rate |
|---|---:|---:|---:|---:|---:|---:|
| Shallow | 269.77 | 83.69 | 443 | 129 | 0/100 | 0% |
| Deep | 302.81 | 78.32 | 500 | 183 | 1/100 | 1% |
| Wide | **500.00** | **0.00** | 500 | 500 | 100/100 | **100%** |

Wide is the strongest observed architecture for this seed and evaluation protocol. The result does not establish performance across all random seeds.

### 3.3 Learning curves, loss, and policy visualization

The project generates reward, moving-average, validation, Huber-loss, and epsilon plots. The policy grid varies cart position and pole angle while fixing both velocities to zero; it is a 2D slice of the full 4D state space. The trained GIF is generated using `python main.py --gif --algorithm double --eval-episodes 100`. The supplied Wide log showed Huber loss around 0.8140 at episode 300, 0.6403 at episode 400, and 0.2065 at episode 500. Loss magnitude alone is not a measure of policy success; independent evaluation is more informative.

## 4. Analysis

Wide achieved the strongest validation and evaluation results with 3,586 parameters, fewer than either alternative. Deep had the largest parameter count but did not perform best. Epsilon-greedy exploration starts at 1.0 and decays toward 0.02, shifting from random exploration to greedy exploitation as training progresses.

### 4.1 Hyperparameter sweep — results pending

The assignment requests learning rates `[1e-2, 1e-3, 1e-4]`, hidden dimensions `[64, 128, 256]`, and buffer capacities `[1000, 10000, 50000]`. The corrected `grid_search.py` runs all 27 combinations, with two equal-width hidden layers, Double DQN, a common seed, and 200 episodes per configuration. Run:

```powershell
python grid_search.py --episodes 200 --seed 42
```

Insert the measured best configuration and observed effects from `results/hyperparameter_sweep/hyperparameter_sweep_summary.csv` after the run completes.

## 5. Discussion

### 5.1 Challenges

Replay warm-up creates missing loss values before the first optimizer update. Huber loss and gradient clipping reduce the influence of large TD errors. Soft target updates stabilize bootstrapped targets. The implementation distinguishes true termination from time-limit truncation and restores the best validation checkpoint before saving.

### 5.2 Cognitive-science parallels

- **Dopamine and TD error:** TD error resembles a reward-prediction-error signal discussed in dopamine research; this is an analogy, not a literal biological model.
- **Experience replay and memory consolidation:** replaying transitions resembles reactivation of prior experiences during consolidation.
- **Exploration vs. exploitation:** random exploration is conceptually related to curiosity; greedy selection resembles learned habits.
- **Value-based decision making:** Q-values estimate expected return for each action.
- **Model-free vs. model-based:** DQN learns action values without an explicit transition model, unlike planning-based approaches.

### 5.3 Limitations

The architecture comparison uses one seed. Multiple independent training seeds are needed for stronger generalization. The policy grid fixes two state variables at zero. The hyperparameter sweep remains to be executed.

## 6. Conclusion

Wide Double DQN is the strongest model in the supplied 500-episode run. It achieved an average reward of 500.00, standard deviation 0.00, and 100% success across 100 greedy evaluation episodes using the 475-point threshold. The report should be finalized after inserting actual hyperparameter-sweep results.

## Appendix — Commands

```powershell
pip install -r requirements.txt
python main.py
python main.py --architecture all --algorithm double
python main.py --evaluate --architecture all --algorithm double --eval-episodes 100
python main.py --gif --algorithm double --eval-episodes 100
python grid_search.py --episodes 200 --seed 42
python -m pytest -q
```
