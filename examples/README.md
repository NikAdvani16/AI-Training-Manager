# Inspect a run without training

These are historical seed-40 runs on Apple MPS. Each started with the
corresponding [released recipe](../configs/). These files illustrate the
outputs, not the complete three-seed data behind the [paper](https://arxiv.org/pdf/2606.29871#page=7).
In particular, these two managed runs **waited** for outstanding responses
after five updates. The [public trainer](../README.md#manager-protocol)
instead discards unfinished requests at ten updates without pausing PPO.

| Run | Training curve data | Held-out evaluation | First five decisions |
|---|---|---|---|
| Baseline | [Metrics](baseline/metrics.csv) | [Results](baseline/final_heldout_eval_by_difficulty.csv) | Fixed |
| Conservative | [Metrics](conservative/metrics.csv) | [Results](conservative/final_heldout_eval_by_difficulty.csv) | Fixed |
| Conservative + Manager | [Metrics](conservative_manager/metrics.csv) | [Results](conservative_manager/final_heldout_eval_by_difficulty.csv) | [JSONL](conservative_manager/controller_decisions.jsonl) |
| Aggressive | [Metrics](aggressive/metrics.csv) | [Results](aggressive/final_heldout_eval_by_difficulty.csv) | Fixed |
| Aggressive + Manager | [Metrics](aggressive_manager/metrics.csv) | [Results](aggressive_manager/final_heldout_eval_by_difficulty.csv) | [JSONL](aggressive_manager/controller_decisions.jsonl) |

From the repository root, after [installation](../README.md#quick-start):

```bash
python plot.py --run_dir examples/conservative_manager
```

The plots appear in `examples/conservative_manager/plots/`. The task diagram
shows newly sampled scenes, not recorded trajectories.

## Reading the files

- **Metrics:** selected columns from every diagnostic row through update 500.
  Use `global_step` (environment interactions) for the x-axis. Compare
  `eval_safe_success_mean` (mean actions) with `stochastic_eval_safe_success_mean`
  (sampled actions). Rates are fractions. These are not held-out results.
- **Held-out evaluation:** original split-level CSV. Compare like policies
  (`final_policy` or `best_checkpoint_policy`) and evaluation modes. Each
  difficulty has 240 episodes per mode and policy.
- **Decisions:** selected fields from consecutive completed records, excluding
  prompts, raw responses and infrastructure events. For example, at update 20
  the conservative run raised the success bonus from 2.5 to 5, while the
  aggressive run halved the entropy coefficient. Both used telemetry from
  update 15. Read `expected_outcome` as a prediction, not a measured effect.
  Compare it with subsequent rows, not the diagnostic that triggered it.
