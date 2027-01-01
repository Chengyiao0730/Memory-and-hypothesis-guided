# Experiment data

The UTF-8 CSV files contain trajectories for 16 online experiments, results for three baselines on four transfer tasks and four offline Actor evaluations. Each group has 20 seeds numbered 0–19. Use `run` and `seed` for per-seed records, with `step` for rounds or `index` for offline draws.

[English guide](../README.md#experiment-data) · [中文指南](../README.zh-CN.md#实验原始数据)

## Online experiments

| File | Rows | Contents |
|---|---:|---|
| [initial.csv](initial.csv) | 3,800 | Initial scores in observation order, including the initial scores copied into E13 runs |
| [trajectory.csv](trajectory.csv) | 30,000 | Selected score, probe flag, preference pair count, pool scores and cumulative metrics by round |
| [per_seed.csv](per_seed.csv) | 320 | Final metrics for each online run and seed |
| [summary.csv](summary.csv) | 16 | Means and sample standard deviations across seeds |

`BSF` includes initialization. `Mean` and `Top10` use only new selections. `Top10` starts at round 10. `BSF_AUC` averages BSF over the online rounds. `pool_this_round` includes every candidate in the round and `actor_pool` excludes dedicated hypothesis tests. `PoolMean` and `ActorPoolMean` average those round scores. Columns ending in `_sd` use the sample standard deviation across seeds.

## Hypothesis records

The [hypotheses directory](../hypotheses/) contains 3,000 records across all ten configurations: [B1_cat_E2](../hypotheses/B1_cat_E2/), [B1_cat_E3](../hypotheses/B1_cat_E3/), [B1_cat_E4](../hypotheses/B1_cat_E4/), [B2_cat_E4](../hypotheses/B2_cat_E4/), [drd2_E3](../hypotheses/drd2_E3/), [pep_E3_all](../hypotheses/pep_E3_all/), [svm_E3](../hypotheses/svm_E3/) and [xgboost_E3](../hypotheses/xgboost_E3/) (17 records per seed), plus [hplc_E3](../hypotheses/hplc_E3/) and [suzuki_E3](../hypotheses/suzuki_E3/) (7 records per seed). Seed numbers run from `000` to `019`. [hypotheses.csv](hypotheses.csv) merges all 3,000 records into a single UTF-8 table.

Use `step` for the round when the Planner proposed a hypothesis and `observed_step` for the round of the corresponding observation in [trajectory.csv](trajectory.csv). The `status` field takes the values `supported`, `refuted` or `inconclusive`.

## Transfer tasks

The four methods share the same per-seed, summary and mean curve tables. Filter by `run` using the task and method, for example `hplc_E3`, `hplc_Random`, `hplc_RF-UCB` or `hplc_GP-EI`. The summary and curve tables also provide separate `task` and `method` columns.

| Task | E3 source folders | Initial points | Rounds per seed |
|---|---|---:|---:|
| `hplc` | `hplc_v2` | 10 | 50 |
| `suzuki` | `suzuki_v2` | 10 | 50 |
| `xgboost` | `xgboost_v3_g0`, `xgboost_v3_g1` | 5 | 100 |
| `svm` | `svm_v4_g0`, `svm_v4_g1` | 5 | 100 |

| File | Rows | Contents |
|---|---:|---|
| [transfer_per_seed.csv](transfer_per_seed.csv) | 320 | Final metrics per task, method and seed |
| [transfer_summary.csv](transfer_summary.csv) | 16 | Means and sample standard deviations across 20 seeds for each task and method |
| [transfer_curves.csv](transfer_curves.csv) | 1,200 | Mean `BSF`, mean `Regret` and the standard error of mean regret (`Regret_se`) by `run` and `step` |
| [transfer_observations.csv](transfer_observations.csv) | 6,600 | E3 initial points at step 0 and one selected point per subsequent step, with objective `y` and cumulative metrics |
| [transfer_pools.csv](transfer_pools.csv) | 6,000 | E3 candidate IDs `x0` through `x15`, branch codes and the zero-based selected index |
| [transfer_paired_tests_24.csv](transfer_paired_tests_24.csv) | 24 | Paired differences, win/tie/loss counts and two-sided Wilcoxon `p` values for `RegretAUC` and `Top5Rate` across all four tasks and three baselines ([transfer_paired_stats.json](transfer_paired_stats.json) gives full JSON statistics) |

The pool columns and `point_id` use the zero-based domain indices in [tasks/table.py](../tasks/table.py). Position `i` in `origins` corresponds to `xi`. The codes are `F` for free exploration, `G` for guided generation and `T` for a hypothesis test.

`Regret` is the difference between the table maximum and BSF divided by the table range. `RegretAUC` averages regret across online rounds. `Top5Rate` is the fraction of online scores at or above the table's 95th percentile. `RawBest` gives the best score on the original HPO-B scale. Fields unavailable for a task or method are empty. The scales and shard membership are in [manifest.json](manifest.json).

## Offline Actor evaluation

| File | Rows | Contents |
|---|---:|---|
| [actor_samples.csv](actor_samples.csv) | 20,480 | Scores and flags for 256 draws per seed, indexed 0–255 |
| [actor_per_seed.csv](actor_per_seed.csv) | 80 | Offline metrics per seed |
| [actor_summary.csv](actor_summary.csv) | 4 | Offline means and sample standard deviations |
| [checkpoints.csv](checkpoints.csv) | 80 | Training checkpoint metadata and evaluation seeds |

`ActorMean`, `ActorTop10` and `ActorBest` include repeated draws. `UniqueRate` counts first occurrences. `NovelRate` counts draws absent from training observations. `BeatTrainingBestRate` counts scores strictly above the training best. All three rates use 256 draws as the denominator.

## Usage

From the repository root, generate the figures from the included CSVs.

```bash
python plot_results.py
```

To rebuild the tables from the source records, choose an unused destination. The script uses Python 3.10 or later.

```bash
python tools/export_results.py /path/to/A-Result ./results-rebuilt \
  --transfer /path/to/runs/runs \
  --baselines /path/to/transfer_baselines.json
```

`A-Result` supplies the Catechol, Peptide, DRD2 and E13 records. The four transfer tasks use the E3 folders listed above and `transfer_baselines.json` for Random, RF-UCB and GP-EI. [source_files.csv](source_files.csv) lists the relative source paths.
