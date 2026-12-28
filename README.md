# GnmiCode

一个 Linux 入口运行七个离线优化任务。已有实验通过 `TASK`、`EXPERIMENT` 和 `RUN_NAME` 区分。可直接编辑根目录的 [config.py](config.py)，同名环境变量优先。进入项目根目录执行以下命令。

**Start here.** Run `python check_data.py` after installation. Preview a schedule with `ACTION=plan`, test with `PRESET=smoke`, then set local model paths and a Planner endpoint for formal E3 runs. The commands below use Bash. CPU smoke scores have no scientific interpretation.

## 1. 安装与离线自检

推荐 Linux 或 WSL2、Python 3.12。正式 Qwen 训练需要支持 BF16 的 NVIDIA GPU。一张卡负责一个进程，分片并行运行不同种子。按显卡驱动选择 PyTorch 的 CUDA 构建版本。下例使用 pip 默认源，已有合适的 PyTorch 环境可跳过第一条安装命令。

```bash
cd /path/to/GnmiCode
conda create -n gnmi python=3.12 -y
conda activate gnmi
python -m pip install "torch>=2.6"
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())'
python check_data.py
```

[requirements-tested.txt](requirements-tested.txt) 列出了 Linux 离线测试环境的直接依赖版本。需要对齐版本时用它替换 `requirements.txt`。数据、分词器和 DRD2 评分器已包含，来源和校验说明见 [data/SOURCES.md](data/SOURCES.md)。不包含训练权重、历史 runs、API 密钥或远程服务地址。

先看计划，再跑 12 轮 CPU 自检。这两步都不下载大模型，也不请求远程 Planner。

```bash
TASK=peptide EXPERIMENT=E3 PRESET=paper WARMUP_ROUNDS=15 ACTION=plan python run.py
TASK=catechol EXPERIMENT=E0,E3 PRESET=smoke RUN_NAME=demo CPU_THREADS=2 python run.py
ls runs/demo/summary.csv runs/demo/figures/four_metrics.png
```

- `ACTION=plan` 只解析预设、任务、种子、预算和路径。预热数是配置值，实际是否应用取决于实验方法。
- `ACTION=check` 加载模型与任务，检查本地配置，不训练，不向远端发请求。不能据此判断远端服务是否在线。
- `ACTION=train` 为默认行为。`ACTION=compare` 或 `ACTION=plot` 可针对已有 `RUN_NAME` 重新汇总或画图。
- `PRESET=smoke` 使用随机小模型，默认关闭预热，Planner 使用离线模拟。`pilot` 使用正式模型、默认种子 0，core 跑 20 轮，Simple 和 EBase 跑 12 轮。检查 Peptide 的第 16 轮切换请用 `paper` 或下方的策略测试。
- 完整的离线回归测试可用以下命令。建议在未导出训练参数的新终端中执行。

```bash
python -m unittest discover -s tests -v
for b in core simple ebase transfer_v3; do
  (cd "backends/$b" && python -m unittest discover -s tests -v) || break
done
```

## 2. 任务与正式预算

默认 `BACKEND=auto`。`PRESET=paper` 默认运行种子 0–19。表内轮数指每个种子的新增在线观测数，不含冷启动。E13 是离线评估，另计。

| TASK | 任务 | 默认实现 | 可选 EXPERIMENT | 初始观测 | 新增观测 |
|---|---|---|---|---:|---:|
| `catechol` | 反应条件优化 | core | E0–E4、E13 | 10 | 100 |
| `peptide` | Peptide-AMP | simple | E0–E9、EBase | 10 | 100 |
| `drd2` | SMILES-DRD2 | simple | E0–E9、EBase | 10 | 100 |
| `hplc` | 色谱条件 | core | E0–E3 | 10 | 50 |
| `suzuki` | Suzuki–Miyaura 反应 | core | E0–E3 | 10 | 50 |
| `xgboost` | HPO-B 6767/31 | core | E0–E3 | 5 | 100 |
| `svm` | HPO-B 5891/9889 | core | E0–E3 | 5 | 100 |

HPLC 和 Suzuki 从不高于中位数的记录中无放回冷启动。两项 HPO-B 任务使用官方五组起点，每组五个初始配置，通过 `seed % 5` 分配。20 条轨迹共享五组起点，配对统计按起点聚合。四张表都已在本地提供，无需重新训练 XGBoost 或 SVM 分类器。

| 实验 | 含义 |
|---|---|
| EBase | PeptideGPT 或 GPT2-ZINC 领域小模型基线。单独运行，无 Planner。 |
| E0 | 对应 Qwen 后端的基线，无记忆、Planner 或主动验证。E0 不使用预热机制。 |
| E1 | 记忆消融，无 Planner。core 使用 Top-1 记忆和自由、引导双路。 |
| E2 | 假设消融。Planner 可读取历史证据，Actor 不额外接收单独的最佳实验记忆。 |
| E3 | 记忆、假设引导、自由探索和主动验证。任务间的记忆、解码及排序实现各有差异。 |
| E4 | 备选 Planner。默认 Catechol 路径复用 E3 的记忆与提示词，仅切换服务配置。 |
| E5–E9 | Simple 专用。依次为闭源 Planner、随机局部验证、原始历史、固定双路、单路引导。 |
| E13 | Catechol 离线评估已训练 Actor，去掉额外上下文，默认每个种子抽样 256 次。 |

**不同版本的边界**

- Catechol 默认用 Transfer 的 Top-1 记忆策略与支持两种检查点结构的 E13。B1 和 B2 是基座标签，由 `MODEL_DIR` 和 `RUN_NAME` 区分。B1 使用 Qwen2.5-7B Base，B2 使用 Qwen3-8B-Base。
- Simple 保留 Peptide 和 DRD2 的专用记忆及采样逻辑，只支持 Qwen2.5 系列。E3 在 `WARMUP_ROUNDS=15 FREE_CONTEXT=0` 时，1–15 轮保持自由探索，仍训练 Critic 和 Actor。第 16 轮有有效选项时首次请求 Planner，第 20 轮首次安排验证。验证点占用当轮池内名额，仍仅反馈一个观测。Simple 的 Peptide、DRD2 E1 使用历史记忆规则，不套用 Catechol E1 的预热和固定双路。
- DRD2 保留 `IPO_GUARD`、`UCB_TOP`、`STRUCT_PRIORITY`，默认均为 `1`。做 E0/E3 对照时保持一致。EBase 保留原始生成顺序、重复与无效项的处理，采样耗尽会记录失败并停止。
- 如需旧版 Catechol 的 E0–E9 或扩展消融，明确指定 `BACKEND=simple`。Simple 还接受 `P0`、`P1`、`CORE`、`BRANCH`、`P2`、`PLAN_FREQ`、`PROBE_FREQ`、`MEM_SIZE`。分组与覆盖参数见 [experiments.py](backends/simple/engine/experiments.py)。旧版与 core 的 E4 等策略有差异，使用独立实验名和匹配的对照。
- 四个跨任务默认启用 `HPLC_MODE=design FEATURE_MODE=design SVM_MODE=design`。HPLC 使用覆盖采样与数值代理，Suzuki、XGBoost、SVM 使用各自的特征编码和代理排序。E0 和 E3 共享对应任务的设计适配，E1、E2 沿用早期策略。可将对应模式设为 `legacy` 复查早期流程。HPLC 还可用 `HPLC_MODE=local`。这些模式与 `PLANNER_MODE` 无关。
- 按最终任务适配统一四个任务，保留早期化学 v2、XGBoost v3、SVM v4 的相应分支。部分策略对全域公开输入做预测和筛选，使用已观测反馈拟合辅助代理。每轮最终池为 16 个位置，原始生成尝试和代理预测数量可超过 16。基准表的离线预处理、冷启动和事后统计需要标签，与每轮向优化器反馈一次分开计算。任务适配和 Planner 的贡献应分别看待。
- 如需另外的服务器 Transfer-v3 残差 Critic 方案，指定 `BACKEND=transfer_v3`，仅四个表格任务，支持 E0–E3。它保留自身 5 轮预热默认值，可显式传 `WARMUP_ROUNDS=15`。`RESIDUAL_CRITIC`、`IPO_GUARD`、`UCB_TOP` 默认开启。该实现独立于上面的 design 分支。

## 3. 模型和 Planner

**Qwen 基座**。使用完整的 Hugging Face 本地模型目录，包括配置、分词器、权重索引及所有 safetensors 分片。新下载时仅执行需要的行。已有文件可直接设置 `MODEL_DIR`，指向含 `config.json` 的目录。

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-7B", local_dir="models/Qwen2.5-7B")'
# B2 only
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-8B-Base", local_dir="models/Qwen3-8B-Base")'
export MODEL_DIR="$PWD/models/Qwen2.5-7B"
```

**远程 Planner**。默认调用 OpenAI 兼容的 Chat Completions。地址写到 `/v1`，模型名必须等于服务端公布的 ID。可在根目录 `config.py` 设置地址和模型名，密钥仅通过环境变量提供。E0、E1、E6、E7、EBase、E13 无需 Planner。

```bash
export PLANNER_BASE_URL="http://YOUR-PLANNER-HOST:8000/v1"
export PLANNER_MODEL="YOUR-SERVED-MODEL"
# 有鉴权时从环境注入 PLANNER_API_KEY 或 VLLM_SMALL_KEY
# E4 使用 E4_MODEL，可选 E4_BASE_URL 和 VLLM_LARGE_KEY
# Simple E5 使用 E5_BASE_URL、E5_MODEL 和 CLOSED_PLANNER_API_KEY
TASK=catechol EXPERIMENT=E3 PRESET=paper SEEDS=0 ACTION=check python run.py
```

旧版 Simple 的 PLANNER_SMALL_BASE_URL、PLANNER_SMALL_MODEL 等分组名称也可用。建议只使用一组命名，以免环境变量互相覆盖。

使用外部服务时，Planner 会收到所选历史实验和任务提示，运行前请确认服务和数据使用权限。模型名称、推理框架、采样和硬件均可能影响结果。不要将含凭据的地址写进配置。

**四任务本地 Planner**。仅适用于默认 core 的四个跨任务、单独 `E3`、`PRESET=paper`。设置 `PLANNER_MODE=local` 和 `LOCAL_PLANNER_DIR` 可在同进程使用冻结的 Qwen3-4B BF16，无需启动远程服务。它会增加显存与内存占用。其他实验使用默认远程模式。

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-4B", local_dir="models/Qwen3-4B")'
PLANNER_MODE=local LOCAL_PLANNER_DIR="$PWD/models/Qwen3-4B" \
TASK=hplc EXPERIMENT=E3 PRESET=paper SEEDS=0 RUN_NAME=hplc_local_s0 python run.py
```

**原始领域模型**。仅运行 EBase 时下载。下载器按 [models.json](backends/ebase/models.json) 中的固定 revision 和 SHA256 校验。可分别设置 `TASK=peptide` 或 `TASK=drd2`。使用 `TASK=all` 会将两套文件放在 `models/` 下。单任务自定义路径用 `EBASE_MODEL_DIR`。

```bash
TASK=all python download_models.py
unset MODEL_DIR
TASK=peptide EXPERIMENT=EBase SEEDS=0 ACTION=check python run.py
TASK=drd2 EXPERIMENT=EBase SEEDS=0 ACTION=check python run.py
```

## 4. 启动与断点

**单卡**。为每种模型、实验和配置分配新的 `RUN_NAME`。下面是独立示例。先完成对应模型和服务配置，再选择需要的示例运行。

```bash
TASK=peptide EXPERIMENT=E3 PRESET=paper SEEDS=0-19 FREE_CONTEXT=0 WARMUP_ROUNDS=15 \
RUN_NAME=peptide_E3_w15 python -u run.py

TASK=catechol EXPERIMENT=E0,E1,E2,E3,E4 PRESET=paper SEEDS=0-19 \
RUN_NAME=cat_B1_ablation python -u run.py

TASK=catechol EXPERIMENT=E3 MODEL_DIR="$PWD/models/Qwen3-8B-Base" \
RUN_NAME=cat_B2_E3 PRESET=paper SEEDS=0-19 python -u run.py

TASK=svm EXPERIMENT=E3 PRESET=paper SEEDS=0-19 RUN_NAME=svm_E3_design python -u run.py
```

**八卡分片**。一进程一卡，按种子拆分。修改前几行即可复用。`EXPERIMENT=E0,E3` 表示各进程内部依次运行两个方法。需要等全部 E0 结束再开始 E3 时，分两次提交。下面保留了已有的 MAGMA 设置。若当前 PyTorch 不支持 MAGMA，可把 `python -u -c "..."` 换成 `python -u run.py`。分配器设置和 MAGMA 由启动命令显式传入。

```bash
TASK="catechol"                # peptide / drd2 / hplc / suzuki / xgboost / svm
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

4 卡可以用 `SHARDS=("0-4" "5-9" "10-14" "15-19")`，6 卡可以用 `SHARDS=("0-3" "4-7" "8-10" "11-13" "14-16" "17-19")`。使用 `EMBED_BS`、`ACTOR_BS` 和 `CPU_THREADS` 调整微批与 CPU 线程。正式比较时记录并固定设置。

意外中断后，确认旧进程已经结束，保留原始分片并用相同配置、同一代码和同名分片重新启动。已完成的种子跳过，未完成的从可用的 `last.pt` 恢复。协议冲突时使用新名称。请勿同时写同一目录。旧工程分片不能保证与整合版续跑兼容。

**E13**。`SOURCE_RUN` 指向已完成训练且尚有 `last.pt` 的原始分片，`SOURCE_EXPERIMENT` 可为 E0–E4。保持相同的模型、预设和种子，结果写到新目录。以八卡示例中第一片为例，其他分片按原种子范围分别提交。

```bash
TASK=catechol EXPERIMENT=E13 SOURCE_EXPERIMENT=E3 \
SOURCE_RUN="runs/catechol_E3_B1_w15_g0" E13_DRAWS=256 \
PRESET=paper SEEDS=0-2 RUN_NAME=cat_B1_E13_E3_g0 python -u run.py
```

## 5. 合并、对比和绘图

每个分片完成后自动生成表格和图片。合并前确认所有种子的 `metrics.json` 已存在。合并目录必须是新名称。使用不同模型、任务、后端或协议的分片请分别合并。合并输出不包含训练检查点，请保存原始分片。

```bash
# 同一终端，沿用上面的 PREFIX。只匹配分片，避免意外包含上一次的合并结果。
python merge_shards.py "${PREFIX}_all" runs/"${PREFIX}"_g[0-7]
RUN_NAME="${PREFIX}_all" ACTION=plot python run.py

# 已分开跑完同一协议的 E0、E3 时也可一起合并
python merge_shards.py cat_B1_pair runs/catechol_E0_B1_w15_g[0-7] runs/catechol_E3_B1_w15_g[0-7]

# 在已分别合并后的目录上比较基座、领域模型，或整理四任务结果
python backends/core/compare_cat.py reports/cat_bases B1=runs/cat_B1_pair B2=runs/cat_B2_pair
python compare.py pep_three runs/pep_EBase_all runs/pep_E0_all runs/pep_E3_all
python transfer_report.py reports/four runs/hplc_all runs/suzuki_all runs/svm_all runs/xgboost_all
```

- `runs/<RUN_NAME>/protocol.json` 和各实验 `arm.json` 保存实际配置。原始分片的 `<实验>/seed_000/` 等目录包含初始数据、逐轮记录、训练断点、`trajectory.csv`、`metrics.json`。E13 另有 `samples.csv` 和来源信息。
- `summary.csv`、`comparison.csv`、`per_seed.csv` 分别用于汇总和逐种子分析。列名因后端保留历史格式，`*_sd` 为种子间样本标准差。`figures/four_metrics.png` 和 PDF 展示四项指标。E13 使用 `actor_only` 图。
- BSF 包含冷启动在内的历史最高分。Mean 和 Top10 分别是新增送评得分均值与其中最高十次的均值。PoolMean 为事后计算的候选池均值。EBase 的 PoolMean 仅对每批有效项计算，保留重复项，跨实现比较时请标明该差异。图中的 Pool mean 曲线展示每轮均值，汇总表对各轮取平均。
- 四任务另有 Regret、RegretAUC、Top5Rate、OnlineCalls。RegretAUC 是各轮归一化简单遗憾的平均值，越低越好。Top5Rate 统计达到全表第 95 百分位的送评占比。四任务汇总写出 `transfer.csv`、`macro.csv`，有匹配实验时另写 `transfer_paired.csv`。只跑 E3 时没有 E0 差值。
- 同一任务、同一方法必须有完整且互不重叠的种子。Qwen 子集可用于调试，正式结果核对 20 个种子。EBase 正式合并和四任务正式汇总要求 0–19。`python backends/core/assess_four.py reports/hplc_audit runs/hplc_E3_g[0-7]` 可对默认 15 轮预热的正式 design E3 原始分片逐种子复核。其内置目标是开发阶段参考值。
- 历史结果、环境、模型权重与 Planner 版本需另外保留。此包提供可运行实现和输入数据，不能保证跨环境逐位重现旧分数。
