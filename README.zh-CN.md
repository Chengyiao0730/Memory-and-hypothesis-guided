# 记忆与假设引导的优化

[English](README.md) · **简体中文**

七个优化任务共用 [run.py](run.py) 和 [config.py](config.py)。用 `TASK` 选择任务，用 `EXPERIMENT` 选择实验。Actor 生成候选，Critic 预测得分。完整方法（E3）还会利用已有实验记录，由 Planner 提出假设，并在后续轮次中验证。

[快速开始](#快速开始) · [实验原始数据](#实验原始数据) · [实验设置](#实验设置) · [模型配置](#模型配置) · [训练与评估](#训练与评估) · [结果与绘图](#结果与绘图)

## 快速开始

建议使用 Linux 或 WSL2、Bash 和 Python 3.12。下面的 CPU 示例无需下载模型或连接 API。正式运行 Qwen 时，需要支持 BF16 的 NVIDIA GPU，请安装与驱动匹配的 CUDA 版 PyTorch。

```bash
git clone https://github.com/Chengyiao0730/Memory-and-hypothesis-guided.git GnmiCode
cd GnmiCode
conda create -n gnmi python=3.12 -y
conda activate gnmi
python -m pip install "torch>=2.6"
python -m pip install -r requirements.txt
python check_data.py
```

仓库包含基准数据、DRD2 评分器和两个领域模型的分词器文件。详见[数据来源与校验说明](data/SOURCES.md)和[已测试的依赖版本](requirements-tested.txt)。模型权重需单独下载。

### 运行 CPU 自检

先预览 Peptide 的正式实验计划，再运行 12 轮 Catechol 对照实验。自检使用随机初始化的小模型和模拟 Planner，得分仅用于检查流程。

```bash
TASK=peptide EXPERIMENT=E3 PRESET=paper WARMUP_ROUNDS=15 ACTION=plan python run.py
TASK=catechol EXPERIMENT=E0,E3 PRESET=smoke RUN_NAME=demo CPU_THREADS=2 python run.py
ls runs/demo/summary.csv runs/demo/figures/four_metrics.png
```

长期使用的参数可写在根目录的 [config.py](config.py) 中，运行时同名环境变量优先。以下命令均在仓库根目录执行。

| 参数 | 用途 |
|---|---|
| `ACTION=plan` | 预览任务、实验、种子、评估预算和路径，无需加载模型。 |
| `ACTION=check` | 检查本地文件和配置，不训练，也不向远程 Planner 发请求。 |
| `ACTION=train` | 启动或恢复训练，默认执行此操作。 |
| `ACTION=compare` 或 `ACTION=plot` | 为指定的 `RUN_NAME` 重新汇总结果或绘图。 |
| `PRESET=smoke` | CPU 自检，默认关闭预热。 |
| `PRESET=pilot` | 使用正式模型和种子 0 进行短程试跑。 |
| `PRESET=paper` | 使用正式评估预算，默认运行种子 0–19。 |

## 实验原始数据

[results 目录](results/README.md)收录了从服务器 `A-Result` 导出的数值记录。每组覆盖种子 0–19。12 组在线实验共 24,000 轮，另有 4 组 E13 离线评估，共 20,480 条采样记录。离线评估复用训练检查点。

| 任务 | 在线实验 | 离线评估 |
|---|---|---|
| Catechol | B1 的 E0–E4，B2 的 E0、E3、E4 | E13 的 E0–E3 |
| Peptide、DRD2 | 每个任务各有 E0 和 E3 | — |

复核在线结果时，用 `run` 和 `seed` 关联[冷启动得分](results/initial.csv)与[逐轮轨迹](results/trajectory.csv)，再按 `step` 排序。[各种子指标](results/per_seed.csv)按种子等权汇总到[在线汇总表](results/summary.csv)，`*_sd` 表示 20 个种子之间的样本标准差。E13 提供[逐次采样](results/actor_samples.csv)、[各种子指标](results/actor_per_seed.csv)和[离线汇总表](results/actor_summary.csv)。

**比较基座或训练方法前，请先核对两组来源。** 导出保留了存档目录名。`B2_cat_E4` 的运行协议记录了 Qwen 2 系列模型路径。`cat_E13_E2` 的 20 个检查点哈希全部匹配 `B2_cat_E4`，与 `B1_cat_E2` 匹配的有 0 个。详见[检查点对照表](results/checkpoints.csv)和[文件清单](results/manifest.json)。重绘的图中用星号标注了这两组记录。

在仓库根目录执行以下命令。第一条仅用 Python 标准库校验文件并复算汇总值，第二条使用 NumPy 和 Matplotlib 将图片重绘到 `reports/archive/`。两条命令均可离线运行，无需训练、模型权重或 Planner。

```bash
python tools/export_results.py --verify results
python plot_results.py
```

持有 `A-Result` 原目录时，可按[导出说明](results/README.md#reproduce-and-verify)重新生成 CSV。该目录未包含 EBase、HPLC、Suzuki、XGBoost 或 SVM 的运行结果。仓库发布的数值数据保留得分和诊断标记，省略候选内容、提示词、凭据及模型检查点。基准输入存放在 `data/`，新实验的输出和断点默认写入 `runs/`。

## 实验设置

下表列出 `PRESET=paper` 下**每个种子**的正式预算。新增评估次数不含冷启动观测。E13 单独对保存的检查点做离线评估。

| `TASK` | 基准任务 | `EXPERIMENT` | 初始观测 | 新增评估 |
|---|---|---|---:|---:|
| `catechol` | 反应条件优化 | E0–E9、E13 | 10 | 100 |
| `peptide` | Peptide-AMP | E0–E9、EBase | 10 | 100 |
| `drd2` | SMILES-DRD2 | E0–E9、EBase | 10 | 100 |
| `hplc` | 色谱条件优化 | E0–E3 | 10 | 50 |
| `suzuki` | Suzuki–Miyaura 反应 | E0–E3 | 10 | 50 |
| `xgboost` | HPO-B 6767/31 | E0–E3 | 5 | 100 |
| `svm` | HPO-B 5891/9889 | E0–E3 | 5 | 100 |

HPLC 和 Suzuki 从得分不高于中位数的记录中无放回抽取初始观测。XGBoost 和 SVM 使用 HPO-B 官方的五组起点，每组包含五个配置，按 `seed % 5` 分配。配对分析按起点对 20 条轨迹分组。仓库已包含两个分类器的评估表。

四个表格任务的 E0 和 E3 共用针对任务的候选覆盖和池内评分策略，E3 还会引导搜索邻域。E1、E2 使用基础采样和选点策略。比较时请把这个差别纳入解释。DRD2 的 `IPO_GUARD`、`UCB_TOP`、`STRUCT_PRIORITY` 默认均为 1。

### 实验编号

| 编号 | 实验内容 | 使用 Planner |
|---|---|---|
| EBase | PeptideGPT 或 GPT2-ZINC 领域模型基线 | 否 |
| E0 | Qwen 基线，不使用实验记忆、假设引导或预热 | 否 |
| E1 | 仅记忆引导 | 否 |
| E2 | 仅假设引导，Actor 不额外接收单独的最佳实验记录 | 是 |
| E3 | 实验记忆、假设引导、自由探索和主动验证 | 是 |
| E4 | 更换 Planner | 是 |
| E5 | 闭源 Planner | 是 |
| E6 | 随机局部验证 | 否 |
| E7 | 原始实验历史 | 否 |
| E8 | 固定自由与引导分支的候选比例 | 是 |
| E9 | 假设生效时仅使用引导分支 | 是 |
| E13 | 移除记忆与假设上下文，离线评估已训练的 Actor | 否 |

EBase 和 E13 需分别单独运行。其他实验可以组合，例如 `EXPERIMENT=E0,E3`。做配对比较时，除待考察因素外，请保持基座、种子和任务配置一致。

## 模型配置

### Qwen

将 `MODEL_DIR` 指向包含 `config.json`、分词器和全部权重分片的目录。已有模型时可跳过下载。B1 和 B2 是运行标签，分别代表 Qwen2.5-7B Base 和 Qwen3-8B-Base。Peptide 和 DRD2 请使用 Qwen2.5。

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-7B", local_dir="models/Qwen2.5-7B")'
export MODEL_DIR="$PWD/models/Qwen2.5-7B"
```

如需在 Catechol 上运行 B2 实验，请额外下载以下基座。

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B-Base", local_dir="models/Qwen3-8B-Base")'
```

### 远程 Planner

使用兼容 OpenAI Chat Completions 的服务。将以下占位值替换为以 `/v1` 结尾的服务地址和实际部署的模型 ID。远程服务会收到任务提示词及选取的历史观测。密钥仅通过环境变量提供。

```bash
export PLANNER_BASE_URL="http://YOUR-PLANNER-HOST:8000/v1"
export PLANNER_MODEL="YOUR-SERVED-MODEL"
TASK=catechol EXPERIMENT=E3 PRESET=paper SEEDS=0 ACTION=check python run.py
```

- 服务要求鉴权时，设置 `PLANNER_API_KEY` 或 `VLLM_SMALL_KEY`。
- E4 需要设置 `E4_MODEL`。若地址或密钥不同，再设置 `E4_BASE_URL` 和 `VLLM_LARGE_KEY`。
- E5 需要设置 `E5_BASE_URL`、`E5_MODEL` 和 `CLOSED_PLANNER_API_KEY`。

### 四个表格任务的本地 Planner

HPLC、Suzuki、XGBoost 和 SVM 在 `PRESET=paper` 下单独运行 `E3` 时，可在同一进程内加载冻结的 Qwen3-4B Planner。请预留额外的显存和内存。以下示例使用一个种子运行 HPLC。

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-4B", local_dir="models/Qwen3-4B")'
PLANNER_MODE=local LOCAL_PLANNER_DIR="$PWD/models/Qwen3-4B" \
TASK=hplc EXPERIMENT=E3 PRESET=paper SEEDS=0 RUN_NAME=hplc_local_s0 python run.py
```

### EBase 领域模型

下载器按照 [ebase.json](models/ebase.json) 中指定的版本和 SHA256 校验文件。`TASK=all` 下载两个模型，也可用 `TASK=peptide` 或 `TASK=drd2` 单独下载。单模型自定义路径使用 `EBASE_MODEL_DIR`。

```bash
TASK=all python download_models.py
TASK=peptide EXPERIMENT=EBase SEEDS=0 ACTION=check python run.py
TASK=drd2 EXPERIMENT=EBase SEEDS=0 ACTION=check python run.py
```

## 训练与评估

### 单卡运行

以下示例可独立运行。每组实验使用唯一的 `RUN_NAME`。第一条命令依次运行 Catechol 的四种方法，第二条命令需要先配置 E4 的 Planner。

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

当 `WARMUP_ROUNDS=15`、`FREE_CONTEXT=0` 时，E3 前 15 轮进行自由探索。第 16 轮首次进入规划环节，第 20 轮首次安排假设验证。验证候选占用 16 个候选名额中的一个，并使用该轮唯一一次在线评估机会。

### 多卡分片运行

每个进程使用一张 GPU，负责一组独立的种子。下例将种子 0–19 分配到八张卡上。修改 `TASK` 和 `EXP` 即可切换实验。若当前 PyTorch 不支持 MAGMA，可将 `python -u -c "..."` 替换为 `python -u run.py`。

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

使用更少的 GPU 时，只需替换 `SHARDS` 数组。`EMBED_BS` 和 `ACTOR_BS` 控制微批大小，`CPU_THREADS` 设置每个进程的 CPU 线程数。

| GPUs | `SHARDS` |
|---:|---|
| 4 | `SHARDS=("0-4" "5-9" "10-14" "15-19")` |
| 6 | `SHARDS=("0-3" "4-7" "8-10" "11-13" "14-16" "17-19")` |

**断点续跑**。确认原进程已退出，保留原始分片，用相同代码、配置、运行名称和种子范围重新执行原命令。程序会跳过已完成的种子，未完成的种子从可用的 `last.pt` 恢复。避免多个进程同时写入同一目录。

### Actor 离线评估（E13）

将 `SOURCE_RUN` 指向已完成的 Catechol 训练分片，确保所选种子的 `last.pt` 仍在目录中。基座和预设需与训练时一致。下例评估上面八卡示例中的第一个分片，每个种子抽样 256 次。其他分片分别使用新的输出名称。

```bash
TASK=catechol EXPERIMENT=E13 SOURCE_EXPERIMENT=E3 \
SOURCE_RUN="runs/catechol_E3_B1_w15_g0" E13_DRAWS=256 \
PRESET=paper SEEDS=0-2 RUN_NAME=cat_B1_E13_E3_g0 python -u run.py
```

## 结果与绘图

### 合并分片

等每个指定种子都生成 `metrics.json` 后，选择新名称合并。同一方法的分片之间不可重复种子，不同方法合并后的种子集合需一致。请保留原始分片，供续跑和 E13 评估使用。

```bash
PREFIX="catechol_E3_B1_w15"
python merge_shards.py "${PREFIX}_all" runs/"${PREFIX}"_g[0-7]
RUN_NAME="${PREFIX}_all" ACTION=plot python run.py
```

如果已在同一协议下分别完成 E0 和 E3，可将两组原始分片一起合并，生成配对结果。

```bash
python merge_shards.py cat_B1_pair \
  runs/catechol_E0_B1_w15_g[0-7] runs/catechol_E3_B1_w15_g[0-7]
```

### 对比实验

以下命令按需单独执行，将输入目录替换为实际完成的实验目录。三条命令依次用于对比 Catechol 基座、对比 EBase 与 Qwen、汇总四个表格任务。

```bash
python compare_cat.py reports/cat_bases B1=runs/cat_B1_pair B2=runs/cat_B2_pair
python compare.py pep_three runs/pep_EBase_all runs/pep_E0_all runs/pep_E3_all
python transfer_report.py reports/four runs/hplc_all runs/suzuki_all runs/svm_all runs/xgboost_all
```

在 `PRESET=paper` 下，EBase 合并和四任务汇总均要求种子 0–19 齐全。四任务报告生成 `transfer.csv` 和 `macro.csv`。有匹配的方法时，还会生成 `transfer_paired.csv`。仅运行 E3 时，涉及 E0 的差值留空。

### 输出文件与指标

以下文件位于 `runs/<RUN_NAME>/` 目录中。

| 文件 | 内容 |
|---|---|
| `protocol.json`、`<method>/arm.json` | 实际运行配置与方法设置 |
| `summary.csv`、`comparison.csv` | 各种子结果的均值和样本标准差（`*_sd`） |
| `per_seed.csv` | 逐种子指标 |
| `<method>/seed_000/trajectory.csv` | 单个种子的逐轮得分 |
| `figures/four_metrics.png`、`figures/four_metrics.pdf` | 四项优化指标曲线 |
| `E13/seed_000/samples.csv`、`figures/actor_only.png` | Actor 离线样本与汇总图 |

| 指标 | 定义 |
|---|---|
| BSF | 包含冷启动观测在内的历史最高分 |
| Mean | 新增送评候选的平均得分 |
| Top10 | 新增送评结果中最高十次的平均分 |
| PoolMean | 离线计算各轮候选池均值后再对轮次取平均 |
| Regret | 表中最优值与 BSF 之差除以全表得分极差 |
| RegretAUC | 各轮归一化遗憾值的均值，越低越好 |
| Top5Rate | 新增评估中得分达到全表第 95 百分位的比例 |
| OnlineCalls | 返回给优化器的新增观测次数 |

候选池曲线展示每一轮的均值。EBase 计算时只取有效项并保留重复项。四个表格任务额外报告表中最后四项指标。每轮仅向优化器反馈一个新得分，候选生成尝试、代理模型预测及事后候选池评分均不计入这一反馈预算。

## 测试

建议在新终端中激活环境，先不设置实验参数，再运行离线测试。

```bash
python -m unittest discover -s tests -v
python tools/export_results.py --verify results
```
