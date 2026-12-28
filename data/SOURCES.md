# 数据和模型来源

所有训练所需的小数据文件均在包内。数据由原作者或分发方提供，使用和再分发时请核对各自授权。项目根目录的 licenses 目录保留仓库授权说明，HPO-B 的代码许可不代替第三方数据许可。

- Catechol 复用现有工程中含 1,227 行测量的 catechol_full_data_yields.csv，SHA256 固定在 tasks/catechol/benchmark.py。沿用温度、时间、溶剂等旧配置和旧提示词。历史提示词描述停留时间上限为 15，原解码和评估器实际接受至 16，此处保留这项历史差异。初始条件按旧协议从低于或等于中位数的集合采样。查不到时由本地固定 RF 预测，不需要下载新的 RF 权重。
- HPLC 和 Suzuki–Miyaura 来自 [GOLLuM 数据仓库](https://github.com/schwallergroup/gollum/tree/c418d7ed3c17e5995f503f6df7c26e9f7c58d09f/data)。CSV 已按 Git blob 检验。原文件为 [HPLC](https://github.com/schwallergroup/gollum/blob/c418d7ed3c17e5995f503f6df7c26e9f7c58d09f/data/hplc/hplc_data.csv) 和 [Suzuki](https://github.com/schwallergroup/gollum/blob/c418d7ed3c17e5995f503f6df7c26e9f7c58d09f/data/suzuki-miyaura/suzuki_miyaura_data.csv)。仅把前六个条件字段用作候选输入。按 objective 最大化。HPLC 的 1,386 条记录按六字段合并成 1,007 个点，每点用重复测量的均值。Suzuki 为 5,760 个唯一组合。冷启动从不高于中位数的唯一条件随机无放回抽取十个。参考 [GOLLuM 论文](https://doi.org/10.1038/s42256-026-01283-z)，采用本项目的固定初始化和统计定义。
- 机器学习任务使用 [HPO-B](https://github.com/machinelearningnuremberg/HPO-B) 的离散 meta-test，参见[原论文](https://arxiv.org/abs/2106.06257)。原表和初始化来自 [hpob-data](https://huggingface.co/datasets/Sebastianpinar/hpob-data/tree/main) 的 meta-test-dataset.json、bo-initializations.json，字段顺序来自 [meta-dataset-descriptors.json](https://github.com/machinelearningnuremberg/HPO-B/blob/f16c0c52c27ba4e928dd3ad648231726cb06a9ab/hpob-data/meta-dataset-descriptors.json)。只打包两个指定实例的 X、原始 y、字段、test0 至 test4 的初始行号和任务 ID。保留官方行序，按每个实例的全表最小最大值归一化 y，与离散 handler 一致。相同起点在种子 s、s+5、s+10、s+15 复用，主表 20 次运行，五组不同起点。到达最优后仍跑完固定预算以便比较 Mean、Top10 等，BSF 与到达最优后补齐最佳值一致。任务使用真实历史超参评估表，不需要下载 SVM、XGBoost 模型或原始分类数据。
- tools/prepare.py 可选，从本地五个原文件构建子集。按顺序将化学文件命名为 hplc.csv 和 suzuki.csv，把描述文件命名为 desc，另外两个 JSON 名字不变。执行 python tools/prepare.py 原文件夹 新输出目录。校验值内置在脚本中。日常训练不用重建。data/manifest.json 记录四个跨任务数据文件的 SHA256。


## 其余输入

- Catechol 数据来自原反应优化基准，文件 catechol_full_data_yields.csv 包含 1,227 条记录。评测实现参见 backends/core/tasks/catechol/benchmark.py。
- Peptide 和 DRD2 分别读取 peptide_reference.csv 和 drd2_reference.csv。二者与 EBase 使用同一份原始数据文件，各自的有效性过滤和冷启动规则以实现为准。
- 评分器包括 peptides 包和随项目提供的历史 TDC DRD2 SVM。DRD2 的 drd2_current.pkl 是 Python 序列化模型，仅使用受信且校验通过的原始文件。EBase 额外对照 drd2_reference_checks.json。不要将未知来源的 pickle 或训练检查点放入项目。
- backends/ebase/models.json 记录了两个领域模型的上游仓库、固定版本、文件大小及 SHA256。models/ 下随附小型配置和分词器文件。下载和使用模型时请遵守对应模型许可。
- checksums.json 记录九个数据及参考校验文件。复核请在项目根目录运行 python check_data.py。
