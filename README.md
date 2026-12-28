# Bounded AI Training Manager for Randomized Reacher PPO

Anjali Rao and Nikhil Kamalkumar Advani

Code for the paper [AI Training Manager: Bounded Closed-Loop Control of Adaptive
Training Recipes](https://arxiv.org/abs/2606.29871) (arXiv:2606.29871).

The AI Training Manager adapts Proximal Policy Optimization (PPO) as a
two-link robotic arm learns to reach targets without hitting obstacles.
Every 20 PPO updates, it reviews training metrics and previous interventions,
then recommends whether to change the training recipe, continue unchanged,
restore a checkpoint or stop. A deterministic verifier checks each proposal.

[Quick start](#quick-start) · [Sample outputs](examples/README.md) · [Exact prompts](#exact-prompts) · [Control bounds](#action-surface-and-bounds) · [Paper PDF](https://arxiv.org/pdf/2606.29871)

## Results

**Safe success** is the fraction of episodes in which the arm reaches the
target without a collision. The [paper](https://arxiv.org/pdf/2606.29871#page=7)
reports the following results on held-out scenes using deterministic actions
(mean ± SD across three seeds).

| Starting recipe | Fixed PPO | PPO + Manager | Change in mean |
|:---|---:|---:|---:|
| Conservative | 41.3% ± 3.6% | **70.5% ± 2.1%** | +29.2 percentage points |
| Aggressive | 12.1% ± 1.9% | **76.4% ± 3.7%** | +64.3 percentage points |

The fixed baseline achieved **69.5% ± 3.7%** safe success.

[![Figure 4: Deterministic safe success, collision rate and final distance to goal for the baseline and both stress recipes with and without the manager.](docs/figures/rl-results.png)](https://arxiv.org/pdf/2606.29871#page=7)

*Figure 4. Training diagnostics across three seeds. Lines show means and
shaded bands show ±1 SD.*

The conservative arm rarely collided but often failed to finish. The
aggressive arm collided in most episodes. Given the same instructions and
controls, the manager raised the actor learning rate in the conservative
runs and lowered it in the aggressive runs.

## How it works

[![Figure 2: Training telemetry and decision history inform Stage 1. Stage 2 formats the proposal, and a deterministic verifier gates updates to the training recipe.](docs/figures/architecture.png)](https://arxiv.org/pdf/2606.29871#page=3)

*Figure 2. The feedback loop.* Stage 1 recommends an action and predicts what
should happen next. Stage 2 translates that recommendation into JSON. The
trainer checks it against the [allowed actions](#action-surface-and-bounds)
and records the outcome for later decisions.

## Quick start

Python 3.11 or newer is recommended. No dataset download, GPU or API key is
needed for verification, plotting the samples or running fixed PPO.

```bash
git clone https://github.com/NikAdvani16/AI-Training-Manager.git
cd AI-Training-Manager
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python verify_release.py
```

The verifier runs the unit tests. To explore the [sample outputs](examples/README.md)
and preview a managed run offline:

```bash
python plot.py --run_dir examples/aggressive_manager
python run_experiment.py --condition aggressive --seed 40 --manager --device auto --dry-run
```

Open `examples/aggressive_manager/plots/baseline_metrics.png` for the curves
or `task_geometry_samples.png` in that folder for sampled scenes. The plotter
uses the same filenames for every condition.

`--device auto` uses Apple MPS when available and otherwise uses CPU. To require
MPS, pass `--device mps`; the trainer fails immediately if MPS is unavailable.
The [seed-40 baseline](examples/baseline/metrics.csv) reached update 500 in
about 18 minutes on Apple MPS, before held-out evaluation.

## Reproducing Runs

Run **five conditions per seed** using seeds `40`, `41` and `42` for the paper
comparison. The examples use seed `40`. The launcher accepts any non-negative
integer seed. Add `--dry-run` to inspect the resolved command offline.

### Fixed PPO controls

```bash
python run_experiment.py --condition baseline --seed 40 --device auto
python run_experiment.py --condition conservative --seed 40 --device auto
python run_experiment.py --condition aggressive --seed 40 --device auto
```

### Manager-controlled PPO

Use `--manager` with the [same starting recipe](#released-recipes) and seed
as each fixed run. Managed runs use paid OpenAI API calls. Set
`OPENAI_API_KEY` in your environment before launching:

```bash
python run_experiment.py --condition conservative --seed 40 --manager --device auto
python run_experiment.py --condition aggressive --seed 40 --manager --device auto
```

A full run schedules 25 requests. Each uses one Stage 1 call and up to
two Stage 2 calls, including a formatting retry.

## Task

The environment is a two-link planar arm with two continuous joint-velocity
actions. Every episode independently samples:

- the initial joint configuration;
- the target position;
- the circular obstacle position; and
- the obstacle radius.

An episode is successful only when the end effector reaches the target without
collision. A collision terminates the episode. Training scenes are sampled from
a mixture of easy, medium, and hard geometries; evaluation reports each split
separately.

The observation has 14 values: sine and cosine of both joint angles, target
position, obstacle position and radius, end-effector position, target vector,
and obstacle clearance. Actions are clipped to `[-1, 1]` before application.

### Scene Sampling

The start angles are sampled uniformly from `[-0.9, 0.9]` and `[-1.1, 1.1]`.
Targets use a radius in `[0.40, 0.95]` and polar angle in `[0.25, 2.65]`, with
the initial end-effector-to-target distance restricted to `[0.25, 0.95]`.
Obstacles are placed 35%-70% of the way along the start-to-target line, on a
random side of that line.

Training episodes use this mixture:

| Mixture weight | Direct-path clearance | Obstacle radius |
|---:|---:|---:|
| 45% | `[-0.025, 0.06]` | `[0.075, 0.115]` |
| 35% | `[0.04, 0.14]` | `[0.06, 0.10]` |
| 20% | `[0.14, 0.28]` | `[0.045, 0.075]` |

The fixed diagnostic and held-out splits use:

| Split | Direct-path clearance | Obstacle radius |
|---|---:|---:|
| easy | `[0.12, 0.28]` | `[0.04, 0.07]` |
| medium | `[0.02, 0.13]` | `[0.06, 0.10]` |
| hard | `[-0.03, 0.06]` | `[0.075, 0.12]` |

Invalid scenes are rejected when the arm begins too close to the obstacle, the
target is insufficiently clear of it, or the sampled geometry lies outside the
workspace constraints in `env.py`.

### Reward

The per-step reward is:

```text
progress_scale * (previous_distance - current_distance)
+ success_bonus * safe_success
- collision_penalty * collision
- 0.01 * ||action||^2
- 0.05 * normalized_clearance_shortfall
```

The manager may tune the first three named weights, but it cannot change the
definition of collision, safe success, termination, or the scene distribution.

## Repository Contents

- `env.py`: randomized Gymnasium environment and reward calculation.
- `train_ppo.py`: PyTorch PPO trainer, telemetry, evaluation, checkpointing,
  asynchronous manager integration, and held-out final evaluation.
- `manager.py`: action surface, prompt construction, two-stage OpenAI calls,
  strict JSON/action verification, and recipe updates.
- `configs/`: exact common protocol and baseline, conservative, and aggressive
  recipes.
- `run_experiment.py`: resolves a released config into a trainer command.
- `export_prompts.py`: renders both exact prompt stages without an API call.
- `prompts/`: checked-in rendered prompt examples.
- `tests/test_manager.py`: prompt, verifier, action-surface, checkpoint, and
  rollback tests.
- `verify_release.py`: one-command release/configuration verification.
- `plot.py`: per-run diagnostic plots and sampled task geometry.
- `LICENSE`: MIT license.
- `examples/`: sample metrics, held-out results and controller records.

## Released Recipes

**Start:** Conservative PPO takes smaller policy updates and penalizes
collisions heavily. Aggressive PPO takes larger updates, encourages more
exploration and rewards progress more strongly. Each fixed run keeps its
starting recipe. Its managed counterpart starts identically.

**After intervention:** The ranges show settings observed across managed
runs, as reported in [Table 2](https://arxiv.org/pdf/2606.29871#page=8).

| Control | Baseline | Conservative start | Conservative after intervention | Aggressive start | Aggressive after intervention |
|---|---:|---:|---:|---:|---:|
| Actor learning rate | 3e-4 | 3e-5 | 2.15e-4 to 9.35e-4 | 3e-3 | 1.88e-4 to 9.49e-4 |
| Critic learning rate | 1e-3 | 1e-3 | 1e-3 to 1.5e-3 | 3e-3 | 3e-3 |
| Entropy coefficient | 0.01 | 0.001 | 0.00025 to 0.001 | 0.08 | 0.00141 to 0.005 |
| PPO clip coefficient | 0.20 | 0.10 | 0.10 to 0.12 | 0.30 | 0.25 to 0.30 |
| PPO update epochs | 6 | 3 | 3 | 8 | 8 |
| Target KL | 0.03 | 0.01 | 0.02 to 0.05 | 0.10 | 0.05 to 0.10 |
| Collision penalty | 5 | 25 | 25 to 35 | 1 | 10 |
| Safe-success bonus | 5 | 2.5 | 3 to 5 | 10 | 10 |
| Progress scale | 3 | 1.5 | 1.5 | 5 | 5 |

All policies start with actor log standard deviation `-0.7`. PPO learns
this parameter; the manager cannot set it.

**End:** Both regimes have the same 500-update budget. Fixed runs use the
full budget. Managed runs can stop early only if the manager selects
`stop_training` and the trainer verifies two consecutive evaluations with
at least 85% safe success and at most 15% collisions in **each** difficulty
and evaluation mode.
After training, the trainer [evaluates the frozen policies on held-out scenes](#evaluation-protocol-and-seeds).

Shared settings are `16` environments, `128` steps per PPO update, minibatches
of `256`, `120` maximum episode steps, `500` PPO updates (1,024,000 environment
steps), success radius `0.09`, and `80` diagnostic episodes per difficulty and
evaluation mode. Fixed runs evaluate every 10 updates. Manager runs use a
20-update intervention interval.

Other fixed PPO settings are discount factor `0.99`, GAE lambda `0.95`, value
loss coefficient `0.5`, gradient-norm clipping at `0.5`, and no learning-rate
annealing. Fixed environment terms are action penalty `0.01`, clearance penalty
`0.05`, and clearance margin `0.08`; link lengths are `0.65` and `0.55`, and the
simulation time step is `0.08`.

`run_experiment.py` loads the starting recipes and shared settings from `configs/`.

## Evaluation Protocol and Seeds

The manager and checkpoint selector use deterministic and stochastic
evaluations on a fixed set of diagnostic scenes.

For training seed `S`, the diagnostic seed base is:

```text
S * 1,000,000 + 100,000
```

After training, the frozen final policy and selected best checkpoint are
evaluated on a separate held-out scene set that was never shown to the manager.
For training seed `S`, its seed base is:

```text
S * 10,000,000 + 9,000,000
```

The held-out evaluation uses 240 episodes per difficulty in each deterministic
and stochastic mode. Its outputs are `final_heldout_eval.json` and
`final_heldout_eval_by_difficulty.csv`.

## Manager Protocol

1. **Stage 1: Decide** (`gpt-5.4`, temperature `0.6`). The manager reviews
   the task, current recipe, telemetry, outcomes of previous actions and
   available controls. It recommends an action in plain English.
2. **Stage 2: Format** (`gpt-5.4-mini`, temperature `0.1`). The formatter
   converts the recommendation into JSON using the available controls and
   output schema.

**Asynchronous execution.** PPO continues training while the manager runs.
Requests use snapshots from updates `15, 35, 55, ...`. Starting five updates
after each request, the trainer checks for a response at each update boundary
and verifies it against the current state. If the response is still pending
after ten updates, the trainer logs `ASYNC_MANAGER_STALE` and keeps the recipe
unchanged. The first 24 requests can affect subsequent training; the last
targets update 500.

Every successful manager decision record stores the exact Stage 1 prompt, Stage 1 output,
each Stage 2 prompt and raw response, validation errors, selected action, and
recipe after application in `controller_decisions.jsonl`.

### Exact Prompts

The functions `build_analysis_prompt` and `build_prompt` in `manager.py`
render the prompts for each decision. Generate examples offline:

```bash
python export_prompts.py --condition aggressive --seed 40
```

View the rendered examples: [Stage 1](prompts/stage1_example.txt) and
[Stage 2](prompts/stage2_example.txt).

## Action Surface and Bounds

The manager can change only the controls below. Choices that would have no
effect after clipping are removed before the action surface is shown.

| Control | Permitted values per intervention | Absolute bound |
|---|---|---|
| actor LR | multiply by `0.25, 0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2, 3, 5` | `[1e-5, 3e-3]` |
| critic LR | multiply by `0.25, 0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2, 3` | `[1e-5, 3e-3]` |
| entropy coefficient | multiply by `0.25, 0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2, 3, 5` | `[0, 0.1]` |
| clip coefficient | set to `0.03, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30` | `[0.03, 0.30]` |
| PPO epochs | set to `1, 2, 3, 4, 6, 8` | `[1, 8]` |
| target KL | set to `0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08` | `[0.003, 0.10]` |
| collision penalty | set to `1, 2, 5, 10, 20, 35, 50` | `[1, 50]` |
| safe-success bonus | set to `2.5, 3, 5, 8, 10` | `[2.5, 10]` |
| progress scale | set to `1, 2, 3, 5` | `[1, 5]` |

The structural actions are `no_action`, `rollback_to_best`,
`rollback_and_consolidate`, `stop_training`, and `combined_policy`.
`combined_policy` must contain exactly two or three available controls.
`rollback_and_consolidate` restores a checkpoint and applies exactly one
available conservative change.

Environment geometry, collision termination, success criteria and radius,
model architecture, optimizer type and evaluation protocol remain fixed.

## Verifier and Rollback Gate

`manager.py::validate_response` checks each Stage 2 proposal against the following requirements:

- required JSON fields and types;
- that the selected action is available on the current call;
- exact control names and permitted values;
- combined-action cardinality;
- rollback and stopping eligibility; and
- that the bounded update changes the recipe.

The formatter receives one retry with only the mechanical validation error. If
it still fails, the action becomes `no_action` and the failure is logged.

The best checkpoint is selected using both deterministic and stochastic
evaluation across easy, medium, and hard scenes. Its robust score is the worst
safe-success cell minus the worst collision cell. Rollback becomes available
only after the current robust score falls at least `0.10` below the best score
for two consecutive evaluations and the two-interval (40-update) cooldown has elapsed.
Rollback restores policy and optimizer state while retaining the active manager
recipe. See [stopping conditions](#released-recipes).

## Outputs

Each run directory contains:

- `run_config.json`: fully resolved command-line configuration;
- `metrics.csv`: evaluation and PPO-health metrics;
- `updates.jsonl`: one PPO-health record for every update;
- `telemetry.jsonl`: full structured telemetry;
- `controller_decisions.jsonl`: manager requests, prompts, outputs, actions,
  and outcomes for manager runs;
- `best.pt` and `final.pt`: PyTorch checkpoints;
- `final_heldout_eval.json` and `final_heldout_eval_by_difficulty.csv`.

Generate per-run plots with:

```bash
python plot.py --run_dir runs/aggressive_manager_seed40
```

## Citation

If you use this code, please cite:

```bibtex
@misc{rao2026aitrainingmanagerbounded,
      title={AI Training Manager: Bounded Closed-Loop Control of Adaptive Training Recipes},
      author={Anjali Rao and Nikhil Kamalkumar Advani},
      year={2026},
      eprint={2606.29871},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2606.29871},
}
```

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE).
