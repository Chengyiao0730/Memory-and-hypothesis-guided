# Memory- and hypothesis-guided optimization

**English** · [简体中文](README.zh-CN.md)

All seven benchmarks share [run.py](run.py) and [config.py](config.py). Choose a benchmark with `TASK` and a method with `EXPERIMENT`. The Actor proposes candidates, the Critic scores them, and the full method (E3) uses past observations and a Planner to propose and test hypotheses.

[Quick start](#quick-start) · [Experiment data](#experiment-data) · [Experiments](#experiments) · [Models](#models) · [Training](#training) · [Results](#results)

## Quick start

Use Bash on Linux or WSL2 with Python 3.12. The CPU example runs offline. For full Qwen runs, install a CUDA build of PyTorch compatible with your driver and use an NVIDIA GPU that supports BF16.

```bash
git clone https://github.com/Chengyiao0730/Memory-and-hypothesis-guided.git GnmiCode
cd GnmiCode
conda create -n gnmi python=3.12 -y
conda activate gnmi
python -m pip install "torch>=2.6"
python -m pip install -r requirements.txt
```

The repository includes benchmark data, the DRD2 scorer and tokenizer files for the two domain models. See [data sources](data/SOURCES.md) and [tested dependency versions](requirements-tested.txt). Download model weights separately.

### CPU example

Preview the full Peptide schedule, then run a 12-round Catechol comparison. The example uses randomly initialized models and a mock Planner.

```bash
TASK=peptide EXPERIMENT=E3 PRESET=paper WARMUP_ROUNDS=15 ACTION=plan python run.py
TASK=catechol EXPERIMENT=E0,E3 PRESET=smoke RUN_NAME=demo CPU_THREADS=2 python run.py
ls runs/demo/summary.csv runs/demo/figures/four_metrics.png
```

Edit [config.py](config.py) for persistent settings. Environment variables override the corresponding values for a run. Run all commands from the repository root.

| Setting | Behavior |
|---|---|
| `ACTION=plan` | Print the selected task, methods, seeds, evaluation budget and paths without loading a model. |
| `ACTION=train` | Train or resume a run. This is the default action. |
| `ACTION=compare` or `ACTION=plot` | Recompute summaries or regenerate figures for an existing `RUN_NAME`. |
| `PRESET=smoke` | CPU example with warm-up disabled by default. |
| `PRESET=pilot` | Short run with the actual model and seed 0. |
| `PRESET=paper` | Full task budget with seeds 0–19 by default. |

## Experiment data

[results/](results/README.md) contains 16 online experiments across seven tasks and four offline Actor evaluations. Each experiment has seeds 0–19. The online runs contain 30,000 rounds in total. E13 adds 20,480 offline samples.

| Task | Experiments in the archive | Initial observations per seed | Online rounds per seed |
|---|---|---:|---:|
| Catechol | B1 E0–E4, B2 E0, E3 and E4 | 10 | 100 |
| Peptide and DRD2 | E0 and E3 for each task | 10 | 100 |
| HPLC and Suzuki | E3 for each task | 10 | 50 |
| XGBoost and SVM | E3 for each task | 5 | 100 |
| Catechol, offline | E13 with source labels E0–E3 | 10 | 0 |

- **Online results** include [initial scores](results/initial.csv), [rounds](results/trajectory.csv), [per-seed metrics](results/per_seed.csv) and [summaries](results/summary.csv).
- **Transfer tasks** also include [observations](results/transfer_observations.csv), [candidate pools](results/transfer_pools.csv), [per-seed metrics](results/transfer_per_seed.csv) and [summaries](results/transfer_summary.csv) with `Regret`, `RegretAUC` and `Top5Rate`.
- **Offline E13** includes [individual draws](results/actor_samples.csv), [per-seed metrics](results/actor_per_seed.csv) and [summaries](results/actor_summary.csv).

Join tables on `run` and `seed`. Use `step` for individual rounds. Columns ending in `_sd` give the sample standard deviation across seeds. The [data guide](results/README.md) describes the fields and export command.

### Plot the included results

Run this command from the repository root with NumPy and Matplotlib installed. It works offline without a GPU, model weights or Planner.

```bash
python plot_results.py
```

The script writes PNG and PDF files under `reports/archive/`. Each task has a `four_metrics` plot. Catechol uses separate `B1/` and `B2/` folders. The `figures/` folder contains `transfer` for the four tabular tasks and `actor_only` for E13.

## Experiments

The table shows the `paper` budget **per seed**. Online evaluations count only new observations after initialization. E13 evaluates a saved checkpoint separately.

| `TASK` | Benchmark | `EXPERIMENT` | Initial observations | Online evaluations |
|---|---|---|---:|---:|
| `catechol` | Reaction conditions | E0–E9, E13 | 10 | 100 |
| `peptide` | Peptide-AMP | E0–E9, EBase | 10 | 100 |
| `drd2` | SMILES-DRD2 | E0–E9, EBase | 10 | 100 |
| `hplc` | Chromatography conditions | E0–E3 | 10 | 50 |
| `suzuki` | Suzuki–Miyaura reaction | E0–E3 | 10 | 50 |
| `xgboost` | HPO-B 6767/31 | E0–E3 | 5 | 100 |
| `svm` | HPO-B 5891/9889 | E0–E3 | 5 | 100 |

HPLC and Suzuki sample initial observations without replacement from records at or below the median score. XGBoost and SVM use the five official HPO-B starting sets. Each set contains five configurations and is assigned by `seed % 5`. Paired analyses group the 20 trajectories by starting set. The repository includes the evaluation tables for both classifiers.

On the four tabular tasks, E0 and E3 share task-specific candidate coverage and within-pool scoring. E3 also guides the neighborhood search. E1 and E2 use the basic sampling and selection policies. On DRD2, `IPO_GUARD`, `UCB_TOP` and `STRUCT_PRIORITY` each default to 1.

### Experiment IDs

| ID | Method | Planner |
|---|---|---|
| EBase | Domain-model baseline using PeptideGPT or GPT2-ZINC | No |
| E0 | Qwen baseline without memory, hypothesis guidance or warm-up | No |
| E1 | Memory only | No |
| E2 | Hypothesis guidance without a separate best-observation record for the Actor | Yes |
| E3 | Memory, hypothesis guidance, free exploration and active testing | Yes |
| E4 | Alternative Planner | Yes |
| E5 | Closed-source Planner | Yes |
| E6 | Random local tests | No |
| E7 | Raw observation history | No |
| E8 | Fixed split between free and guided candidates | Yes |
| E9 | Guided branch only when a hypothesis is active | Yes |
| E13 | Offline Actor evaluation without memory or hypothesis context | No |

Run EBase and E13 separately. Other methods can be listed together, for example `EXPERIMENT=E0,E3`. For matched comparisons, keep the model, seed set and task settings fixed unless you are testing one of those factors.

## Models

### Qwen

Set `MODEL_DIR` to the directory containing `config.json`, the tokenizer and all weight shards. If you already have the model, skip the download. B1 and B2 are run labels for Qwen2.5-7B Base and Qwen3-8B-Base. Use Qwen2.5 for Peptide and DRD2.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-7B", local_dir="models/Qwen2.5-7B")'
export MODEL_DIR="$PWD/models/Qwen2.5-7B"
```

For the optional B2 experiment on Catechol, also download the following checkpoint.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B-Base", local_dir="models/Qwen3-8B-Base")'
```

### Remote Planner

Use an OpenAI-compatible Chat Completions endpoint. Replace the placeholders with the base URL ending in `/v1` and the served model ID. The remote service receives task prompts and selected observations. Keep credentials in environment variables.

```bash
export PLANNER_BASE_URL="http://YOUR-PLANNER-HOST:8000/v1"
export PLANNER_MODEL="YOUR-SERVED-MODEL"
TASK=catechol EXPERIMENT=E3 PRESET=paper SEEDS=0 ACTION=plan python run.py
```

- For a service that requires authentication, set `PLANNER_API_KEY` or `VLLM_SMALL_KEY`.
- E4 requires `E4_MODEL`. Set `E4_BASE_URL` and `VLLM_LARGE_KEY` if the endpoint or credentials differ.
- E5 requires `E5_BASE_URL`, `E5_MODEL` and `CLOSED_PLANNER_API_KEY`.

### Local Planner for the four tabular tasks

For HPLC, Suzuki, XGBoost and SVM, a standalone `E3` run with `PRESET=paper` can load a frozen Qwen3-4B Planner in the same process. Allow extra GPU and host memory. The following example runs HPLC with one seed.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-4B", local_dir="models/Qwen3-4B")'
PLANNER_MODE=local LOCAL_PLANNER_DIR="$PWD/models/Qwen3-4B" \
TASK=hplc EXPERIMENT=E3 PRESET=paper SEEDS=0 RUN_NAME=hplc_local_s0 python run.py
```

### EBase checkpoints

The downloader uses the model entries in [ebase.json](models/ebase.json). Use `TASK=all` for both models, or `TASK=peptide` or `TASK=drd2` for one. Set `EBASE_MODEL_DIR` to override the directory for a single model.

```bash
TASK=all python download_models.py
TASK=peptide EXPERIMENT=EBase SEEDS=0 ACTION=plan python run.py
TASK=drd2 EXPERIMENT=EBase SEEDS=0 ACTION=plan python run.py
```

## Training

### Single GPU

Choose one example at a time. Give each experiment a unique `RUN_NAME`. The first command runs the four Catechol methods sequentially. The second requires an E4 Planner.

```bash
TASK=catechol EXPERIMENT=E0,E1,E2,E3 PRESET=paper SEEDS=0-19 \
RUN_NAME=cat_B1_ablation python -u run.py

TASK=catechol EXPERIMENT=E4 PRESET=paper SEEDS=0-19 \
RUN_NAME=cat_B1_E4 python -u run.py

TASK=catechol EXPERIMENT=E3 MODEL_DIR="$PWD/models/Qwen3-8B-Base" \
RUN_NAME=cat_B2_E3 PRESET=paper SEEDS=0-19 python -u run.py

TASK=peptide EXPERIMENT=E3 PRESET=paper SEEDS=0-19 FREE_CONTEXT=0 WARMUP_ROUNDS=15 \
RUN_NAME=peptide_E3_w15 python -u run.py

TASK=svm EXPERIMENT=E3 PRESET=paper SEEDS=0-19 RUN_NAME=svm_E3 python -u run.py
```

With `WARMUP_ROUNDS=15` and `FREE_CONTEXT=0`, E3 starts with 15 rounds of free exploration. The first planning opportunity is round 16, and the first scheduled hypothesis test is round 20. A test uses one of the 16 candidate slots and the same single online evaluation for that round.

### Parallel runs across GPUs

Each process uses one GPU and a separate set of seeds. The example distributes seeds 0–19 across eight GPUs. Change `TASK` and `EXP` to select a different experiment. If PyTorch lacks MAGMA support, replace `python -u -c "..."` with `python -u run.py`.

```bash
TASK="catechol"
EXP="E3"
FREE_CTX=0
WARMUP=15
PREFIX="${TASK}_${EXP//,/_}_B1_w${WARMUP}"
export MODEL_DIR="$PWD/models/Qwen2.5-7B"
mkdir -p logs
SHARDS=("0-2" "3-5" "6-8" "9-11" "12-13" "14-15" "16-17" "18-19")

for i in "${!SHARDS[@]}"; do
  tag="${PREFIX}_g${i}"
  NO_PROXY="*" CUDA_VISIBLE_DEVICES="$i" DEVICE=cuda:0 \
  TASK="$TASK" EXPERIMENT="$EXP" PRESET=paper \
  RUN_NAME="$tag" SEEDS="${SHARDS[$i]}" FREE_CONTEXT="$FREE_CTX" WARMUP_ROUNDS="$WARMUP" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONWARNINGS="ignore::FutureWarning" \
  nohup python -u -c "import torch; torch.backends.cuda.preferred_linalg_library('magma'); import run; run.main()" \
    >> "logs/${tag}.log" 2>&1 < /dev/null &
  sleep 2
done
```

For fewer GPUs, replace only the `SHARDS` array. Use `EMBED_BS` and `ACTOR_BS` for microbatch sizes and `CPU_THREADS` for CPU threads per process.

| GPUs | `SHARDS` |
|---:|---|
| 4 | `SHARDS=("0-4" "5-9" "10-14" "15-19")` |
| 6 | `SHARDS=("0-3" "4-7" "8-10" "11-13" "14-16" "17-19")` |

**Resume an interrupted run.** After the previous process exits, rerun the same command with the original code, settings, name and seed range. Completed seeds are skipped. An unfinished seed resumes from its latest available `last.pt`. Keep the original shards and avoid concurrent writes to the same directory.

### Offline Actor evaluation (E13)

Point `SOURCE_RUN` to a completed Catechol training shard that still contains `last.pt` for each requested seed. Match the original model and preset. The example evaluates the first shard above, drawing 256 samples per seed. Use a new output name for each shard.

```bash
TASK=catechol EXPERIMENT=E13 SOURCE_EXPERIMENT=E3 \
SOURCE_RUN="runs/catechol_E3_B1_w15_g0" E13_DRAWS=256 \
PRESET=paper SEEDS=0-2 RUN_NAME=cat_B1_E13_E3_g0 python -u run.py
```

## Results

### Merge shards

Wait until every requested seed has a `metrics.json` file. Choose a new destination name. Within a method, shard seed sets must be disjoint. Across methods, the combined seed sets must match. Keep the original shards for resuming training and running E13.

```bash
PREFIX="catechol_E3_B1_w15"
python merge_shards.py "${PREFIX}_all" runs/"${PREFIX}"_g[0-7]
RUN_NAME="${PREFIX}_all" ACTION=plot python run.py
```

If you ran E0 and E3 separately under the same protocol, merge their raw shards together to generate paired results.

```bash
python merge_shards.py cat_B1_pair \
  runs/catechol_E0_B1_w15_g[0-7] runs/catechol_E3_B1_w15_g[0-7]
```

### Compare experiments

Use the commands below independently, replacing input directories with your completed runs. The first compares Catechol backbones, the second compares EBase with Qwen, and the third summarizes the four tabular tasks.

```bash
python compare_cat.py reports/cat_bases B1=runs/cat_B1_pair B2=runs/cat_B2_pair
python compare.py pep_three runs/pep_EBase_all runs/pep_E0_all runs/pep_E3_all
python transfer_report.py reports/four runs/hplc_all runs/suzuki_all runs/svm_all runs/xgboost_all
```

The full EBase merge and the four-task report require seeds 0–19 for `PRESET=paper`. The four-task report writes `transfer.csv` and `macro.csv`. It also writes `transfer_paired.csv` when matched methods are present. With E3 alone, E0 contrasts remain blank.

### Output files and metrics

Look under `runs/<RUN_NAME>/` for the following files.

| File | Contents |
|---|---|
| `protocol.json`, `<method>/arm.json` | Effective settings for the run and method |
| `summary.csv`, `comparison.csv` | Means and sample standard deviations (`*_sd`) across seeds |
| `per_seed.csv` | Metrics for individual seeds |
| `<method>/seed_000/trajectory.csv` | Round-by-round scores for one seed |
| `figures/four_metrics.png`, `figures/four_metrics.pdf` | Four optimization curves |
| `E13/seed_000/samples.csv`, `figures/actor_only.png` | Offline Actor samples and summary figure |

| Metric | Definition |
|---|---|
| BSF | Best observed score, including initialization |
| Mean | Mean score of newly evaluated candidates |
| Top10 | Mean of the ten highest new evaluation scores |
| PoolMean | Average of the per-round candidate pool means, calculated offline |
| Regret | Gap between the table optimum and BSF, divided by the table score range |
| RegretAUC | Mean normalized regret across rounds. Lower is better. |
| Top5Rate | Fraction of new evaluations at or above the table's 95th percentile |
| OnlineCalls | Number of new observations returned to the optimizer |

The pool curve shows each round separately. EBase averages valid entries and retains duplicates. The four tabular tasks additionally report the last four metrics. Each round returns one new score to the optimizer. Generation attempts, surrogate predictions and offline pool scoring do not consume this feedback budget.
