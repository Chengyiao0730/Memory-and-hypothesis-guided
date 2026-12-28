# Numerical experiment records

These records come from the archived `A-Result` directories. The `run` column preserves each directory name. Join seed-level records on `(run, seed)`. Each group contains seeds 0–19. Offline evaluations reuse training runs and do not count as additional optimization runs.

| Task | Online groups | Offline evaluations |
| --- | --- | --- |
| Catechol | `B1_cat_E0` through `B1_cat_E4`, `B2_cat_E0`, `B2_cat_E3`, `B2_cat_E4` | `cat_E13_E0` through `cat_E13_E3` |
| DRD2 | `drd2_E0`, `drd2_E3` | — |
| Peptide | `pep_E0_all`, `pep_E3_all` | — |

The archive contained no separate EBase, HPLC, Suzuki, SVM or XGBoost results. This release contains numerical observations and diagnostic flags. It omits candidate identities, text, model weights, API logs and machine-specific configuration.

## Reproduce and verify

From the project root, run the following with Python 3.10 or later. No model, GPU or additional packages are needed.

```bash
python tools/export_results.py --verify results
```

The verifier checks the hashes and row counts in [manifest.json](manifest.json), recomputes the metrics from the numeric records and checks each group mean and sample standard deviation. The exporter additionally compares the reconstructed metrics against the archived `metrics.json` and `comparison.csv` files. CSVs use UTF-8 and LF line endings.

To rebuild the data from a private copy of the original archive, supply its root and a new destination directory.

```bash
python tools/export_results.py /path/to/A-Result ./results-rebuilt
```

## Files and metrics

| File | Rows | Contents |
| --- | ---: | --- |
| [initial.csv](initial.csv) | 3,200 | Ten starting scores `y` per seed per group, in order by `id`. Offline groups repeat their starting scores. |
| [trajectory.csv](trajectory.csv) | 24,000 | One row per online step, numbered 1–100. `score` is the selected observation, `probe` indicates a hypothesis test and `pairs` counts preference pairs. |
| [per_seed.csv](per_seed.csv) | 240 | Final online metrics for individual seeds. |
| [summary.csv](summary.csv) | 12 | Online group means and sample standard deviations. |
| [actor_samples.csv](actor_samples.csv) | 20,480 | Offline draws with scores `y` and binary flags, indexed 0–255 for each seed. |
| [actor_per_seed.csv](actor_per_seed.csv) | 80 | Offline metrics for individual seeds. |
| [actor_summary.csv](actor_summary.csv) | 4 | Offline group means and sample standard deviations. |
| [checkpoints.csv](checkpoints.csv) | 80 | Evaluation seed, training best, source hash and corresponding archived training run. |
| [source_files.csv](source_files.csv) | 1,192 | Archive-relative names and SHA-256 digests of the source files used for the export. Checkpoints were hashed as bytes. |

**Online metrics.** `BSF` includes the ten initial observations and all selections so far. `Mean` and `Top10` use only online selections. `Top10` stays blank until ten selections exist. `BSF_AUC` averages BSF over steps 1–100. `pool_this_round` is the recorded mean score of the full candidate pool. `actor_pool` excludes dedicated test candidates. `PoolMean` and `ActorPoolMean` average those round-level values over time.

**Offline metrics.** `ActorMean`, `ActorTop10` and `ActorBest` summarize all 256 scores, including duplicates. `UniqueRate` is the fraction marked as a first occurrence (`first`). `NovelRate` is the fraction absent from the training observations (`novel`). `BeatTrainingBestRate` is the fraction scoring strictly above the archived training best. The numeric data retain the original identity-based flags and pool means. Rechecking identities or rescoring candidates would require the private source records.

**Aggregation.** Each seed contributes equally. Columns ending in `_sd` use the sample standard deviation across 20 seeds, with divisor 19.

## Provenance checks

- All 240 online trajectories include 100 steps. The archive lacks per-round JSON for `B2_cat_E0` and `B2_cat_E3`, so the export uses the complete trajectory CSVs for all groups.
- `B2_cat_E4` records a Qwen 2 family model path in its protocol. The other two B2 protocols record Qwen 3. The manifest records the protocol family separately from each directory label.
- For `cat_E13_E2`, all 20 archived checkpoint hashes match the corresponding seeds under `B2_cat_E4`. None match `B1_cat_E2`. The other three E13 groups match all 20 corresponding B1 checkpoints. See [checkpoints.csv](checkpoints.csv) before attributing these measurements to a particular model or training method.
