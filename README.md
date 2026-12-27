# Fashion-MNIST 类别不平衡实验

《人工智能与神经网络》课程大作业，方向 B：神经网络可靠性实验研究；研究问题为**类别不平衡**。本项目使用真实 Fashion-MNIST 数据，对比 MLP 与轻量 CNN 在不同类别不平衡程度和不同训练策略下的分类表现。

项目包含 **72 组训练实验**：MLP 36 组、CNN 36 组。每组训练 8 个 Epoch。每个训练模型分别在两种测试口径下评价，因此 MLP 和 CNN 各有 72 行测试评分，合并后有 144 行评分记录。

> 本仓库包含实验代码、原始数据文件、冻结的数据划分、已完成实验结果及核验文件。仓库中的结果文件是已保存的实验产物；重新运行训练命令时，程序会根据已有记录检查是否可以跳过已完成的实验。

## 1. 实验设计

### 1.1 数据集与数据划分

- 数据集：Fashion-MNIST，图像为 28×28 灰度图，共 10 个类别。
- 原始数据：官方训练集 60,000 张、测试集 10,000 张。
- 官方数据文件以 gzip 格式保存在 `data/fashion/`，无需手动解压。
- 官方数据来源：[Fashion-MNIST 官方 GitHub 仓库](https://github.com/zalandoresearch/fashion-mnist)。
- `data/fashion/LICENSE` 随数据文件一并提供。
- 数据划分索引保存在 `results/split_indices.npz`；划分摘要及数据校验信息保存在 `results/verification.json`。
- 训练、验证和测试数据按冻结索引使用。测试集不参与训练和模型选择。

类别不平衡设置如下。类别编号采用 Fashion-MNIST 官方标签编号：

| 设置 | 多数类（每类） | 少数类（每类） | 训练样本总数 |
|---|---:|---:|---:|
| IR1 | 660 | 660 | 6,600 |
| IR5 | 1,100 | 220 | 6,600 |
| IR10 | 1,200 | 120 | 6,600 |

多数类编号为 `1、4、5、7、9`，少数类编号为 `0、2、3、6、8`。每个条件的训练样本总数均为 6,600。验证集为每类 200 张，共 2,000 张。

### 1.2 训练策略与随机种子

每种网络架构均使用以下实验组合：

- 不平衡条件：`IR1`、`IR5`、`IR10`。
- 训练策略：`baseline_ce`（普通交叉熵）、`oversampling`（过采样）、`weighted_ce`（类别加权交叉熵）、`focal_loss`（Focal Loss）。
- 随机种子：`42`、`123`、`2026`。
- 训练轮数：每组 8 个 Epoch。
- 优化器：Adam；学习率：0.001；Batch Size：128。
- 模型选择：依据验证集 Macro-F1 选择最佳轮次。
- 训练设备：CPU。

以上组合为 3 × 4 × 3 = 36 组/架构，两种架构合计 72 组。具体执行配置记录在 `run_plan.csv`，实验参数记录在 `config.json`。

### 1.3 网络架构

**MLP：**

`Flatten(784) → Linear(784,64) → ReLU → Linear(64,32) → ReLU → Linear(32,10)`

可训练参数量为 52,650。

**CNN：**

`1×28×28 → Conv(1,16,3×3) → ReLU → MaxPool → Conv(16,32,3×3) → ReLU → MaxPool → Flatten(1568) → Linear(1568,64) → ReLU → Linear(64,10)`

可训练参数量为 105,866。

CNN 使用 PyTorch 实现，MLP 使用 NumPy 实现。

两种架构使用相同的数据划分、训练条件、策略、随机种子、优化器、学习率、Batch Size、Epoch 数和验证集选模指标。由于两种网络的参数量不同，本实验是相同训练协议下的架构对照，不应解释为参数量完全匹配的纯架构因果比较。

### 1.4 两种测试口径

每个训练模型分别在以下测试数据上评价：

1. `test_full`：Fashion-MNIST 官方完整测试集，共 10,000 张，每类 1,000 张。
2. `test_IR5_aux`：按 IR5 类别比例构造的固定辅助测试子集，共 3,000 张；多数类每类 500 张，少数类每类 100 张。

两种测试口径分别报告，不应将它们混为训练集或验证集。评价指标包括 Accuracy、Macro-F1、Balanced Accuracy、多数类平均召回率、少数类平均召回率及各类别召回率。

## 2. 运行环境与依赖

随包 `results/environment_used.txt` 记录的实验运行环境为 **Python 3.13.5、NumPy 2.3.5、Matplotlib 3.10.8、PyTorch 2.10.0+cpu，CPU 设备**。建议优先使用相同版本复现实验；也可使用兼容的 Python 3.12+ 环境，但不同软件版本可能带来数值差异。项目不要求 NVIDIA GPU 或 CUDA。

依赖版本见 `requirements.txt`：

- NumPy：`2.3.5`
- Matplotlib：`3.10.8`
- PyTorch：`>=2.2`
- ReportLab：`>=4.0`
- Pillow：`>=10.0`

其中，NumPy 和 Matplotlib 用于 MLP、数据处理和绘图；PyTorch 用于 CNN；ReportLab 和 Pillow 不参与模型训练，主要供报告相关扩展用途使用。

### 2.1 Windows PowerShell 安装

先将项目压缩包解压，在解压后的 `FashionMNIST_imbalance实验` 项目根目录打开 PowerShell。以下命令创建虚拟环境并安装 CPU 版 PyTorch：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy==2.3.5 matplotlib==3.10.8 reportlab pillow
```

也可以使用 `requirements.txt` 安装全部依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果已安装兼容版本的依赖，也可以直接使用当前 Python 解释器运行后续命令。建议始终在项目根目录执行命令，以保证相对路径正确。

### 2.2 macOS / Linux

建议使用 Python 3.12 创建虚拟环境。安装 CPU 版 PyTorch 时，可参考 PyTorch 官方安装页面选择与系统匹配的安装命令；然后安装其余依赖：

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install numpy==2.3.5 matplotlib==3.10.8 reportlab pillow
```

## 3. 项目文件说明

### 3.1 根目录文件

| 文件 | 用途 |
|---|---|
| `README.md` | 项目说明、实验设计和运行指南 |
| `requirements.txt` | Python 依赖及版本要求 |
| `config.json` | 数据划分、实验条件、训练参数和随机种子配置 |
| `run_plan.csv` | 36 组训练任务的执行清单；MLP 与 CNN 分别使用该清单 |
| `check_env.py` | 检查当前 Python 环境中的主要依赖和运行环境 |
| `prepare_data.py` | 读取并校验 Fashion-MNIST 官方 IDX 数据文件，生成冻结的数据划分及类别分布文件 |
| `model.py` | NumPy 实现的 MLP、Adam 优化器及损失函数相关计算 |
| `train.py` | MLP 训练、验证集选模和训练产物保存 |
| `evaluate.py` | MLP 测试集预测、指标计算和评分文件生成 |
| `plot_results.py` | 汇总 MLP 评分并生成结果图表 |
| `cnn_model.py` | PyTorch 实现的轻量 CNN 网络 |
| `train_cnn.py` | CNN 训练、验证集选模和训练产物保存 |
| `evaluate_cnn.py` | CNN 测试集预测、指标计算和评分文件生成 |
| `make_cnn_figures.py` | 根据 CNN 预测生成混淆矩阵、误分类清单和误分类示例图 |
| `font_config.py` | 检测并配置 Matplotlib 中文字体，供绘图脚本使用 |
| `compare_architectures.py` | 汇总 MLP 与 CNN 评分，计算均值、标准差和逐种子配对差值，并生成架构对照图 |
| `verify_MLP.py` | 检查 MLP 检查点、训练历史、元数据及预测评分的一致性 |
| `verify_cnn.py` | 检查 CNN 训练产物和预测评分的一致性 |
| `verify_architecture_comparison.py` | 检查 MLP/CNN 合并评分、汇总统计和配对比较结果 |
| `个人贡献说明.md` | 个人贡献说明模板，请按实际情况填写 |
| `结果摘要.md` | 已完成实验的主要结果摘要 |

### 3.2 数据与结果目录

| 路径 | 内容 |
|---|---|
| `data/fashion/` | Fashion-MNIST 官方 gzip 数据文件及其许可证文件 |
| `results/split_indices.npz` | 冻结的数据划分索引 |
| `results/class_counts.csv` | 各数据划分的类别样本数 |
| `results/class_distribution.png` | 类别分布图 |
| `results/verification.json` | 官方数据文件 MD5、数据划分数量及划分校验信息 |
| `results/environment_used.txt` | 生成随包实验结果时记录的软件和运行环境 |
| `results/MLP/` | 已完成的 MLP 实验结果 |
| `results/cnn/` | 已完成的 CNN 实验结果 |
| `results/architecture_comparison/` | MLP 与 CNN 的架构对照结果 |

**MLP 结果 `results/MLP/` 主要包含：**

- `checkpoints/`：36 个 MLP 模型检查点（`.npz`）。
- `history/`：36 份逐轮训练历史。
- `metadata/`：36 份训练元数据。
- `scores.csv`：72 行测试评分记录（36 个模型 × 2 种测试口径）。
- `summary.csv`：24 组汇总统计（两种测试口径 × 3 个不平衡条件 × 4 种训练策略）。
- `paired_deltas_vs_baseline.csv`：处理策略相对于普通交叉熵基线的汇总差值。
- `predictions.npz`：模型在官方测试集上的预测结果。
- `confusion_matrices.npz`：混淆矩阵数据。
- `error_cases.csv`：误分类样本清单。
- `figures/`：MLP 实验结果图表。
- `verification_report.json`：MLP 结果核验记录。

**CNN 结果 `results/cnn/` 主要包含：**

- `checkpoints/`：36 个 CNN 模型检查点（`.pt`）。
- `history/`：36 份逐轮训练历史。
- `metadata/`：36 份训练元数据。
- `scores.csv`：72 行测试评分记录。
- `predictions.npz`：模型在官方测试集上的预测结果。
- `confusion_matrices.npz`：混淆矩阵数据。
- `error_cases_IR10_baseline_s42.csv`：代表性 CNN 模型的误分类样本清单。
- `confusion_IR10_baseline_s42.png`：代表性 CNN 模型的混淆矩阵图。
- `error_examples_IR10_baseline_s42.png`：代表性 CNN 模型的误分类示例图。
- `training_console.log`：CNN 训练过程控制台日志。
- `verification_report.json`：CNN 结果核验记录。

**架构对照结果 `results/architecture_comparison/` 主要包含：**

- `all_scores.csv`：MLP 与 CNN 合并后的 144 行评分记录。
- `summary_mean_sd.csv`：48 组均值与样本标准差汇总。
- `paired_CNN_minus_MLP.csv`：72 行逐种子配对差值。
- `macro_f1_by_IR.png`：不同 IR 条件下的 Macro-F1 对照图。
- `minority_recall_by_IR.png`：不同 IR 条件下的少数类平均召回率对照图。
- `architecture_macro_f1_delta_heatmap.png`：CNN−MLP Macro-F1 配对差值热力图。
- `comparison_readme.txt`：架构对照结果口径说明。
- `verification_report.json`：架构对照结果核验记录。

## 4. 运行步骤

所有命令均应在项目根目录执行。下面的示例使用 Windows PowerShell 中虚拟环境的 Python 解释器；如果你使用其他系统，请替换为对应的 Python 路径。

### 4.1 检查环境

```powershell
.\.venv\Scripts\python.exe check_env.py
```

### 4.2 数据检查与划分（可选）

压缩包已经包含官方数据文件和冻结的数据划分。若需要重新检查官方数据并生成划分文件，运行：

```powershell
.\.venv\Scripts\python.exe prepare_data.py
```

该脚本会检查官方数据文件的 MD5 和 IDX 数据格式，并生成或更新 `results/split_indices.npz`、`results/class_counts.csv`、`results/class_distribution.png` 及相关校验记录。重新生成划分前，应确认后续训练结果与新的划分保持一致；不要将不同划分下的结果混合比较。

### 4.3 MLP 训练、评价与绘图

当前压缩包中的 MLP 正式结果目录是 **`results/MLP/`**。

```powershell
.\.venv\Scripts\python.exe train.py --out results/MLP
.\.venv\Scripts\python.exe evaluate.py --out results/MLP
.\.venv\Scripts\python.exe plot_results.py --out results/MLP
.\.venv\Scripts\python.exe verify_MLP.py --out results/MLP --archive results/formal
```

说明：

- `train.py` 按 `run_plan.csv` 执行 36 组 MLP 训练。
- `evaluate.py` 使用训练完成的检查点生成两种测试口径的预测和评分。
- `plot_results.py` 根据评分结果生成汇总表和图表。
- `verify_reproduction.py` 检查 MLP 检查点、训练历史、元数据和预测评分。注意：`results/formal/` 是过去MLP的实验结果，为防止结果混乱和混用比较，当前压缩包已删除 `results/formal/` 历史归档目录，因此上述核验命令不会进行旧归档结果对比；它主要用于 MLP 结果内部一致性检查。

如果只想运行一组 MLP 任务，可以指定 `run_id`，例如：

```powershell
.\.venv\Scripts\python.exe train.py --run-id IR1_baseline_ce_s42 --out results/MLP
```

### 4.4 CNN 训练、评价与绘图

```powershell
.\.venv\Scripts\python.exe train_cnn.py --out results/cnn
.\.venv\Scripts\python.exe evaluate_cnn.py --out results/cnn
.\.venv\Scripts\python.exe verify_cnn.py --out results/cnn
.\.venv\Scripts\python.exe make_cnn_figures.py --out results/cnn
```

如果只想进行轻量试跑，可分别运行：

```powershell
.\.venv\Scripts\python.exe train.py --smoke
.\.venv\Scripts\python.exe train_cnn.py --smoke
```

`--smoke` 仅用于检查训练流程是否能够启动，不代表完整实验，也不会生成可替代正式结果的完整训练记录。CNN 的 `--smoke` 只进行第一组的一轮试跑；MLP 的 `--smoke` 也只进行基线的一轮试跑。

如果只想运行一组 CNN 任务，可以指定 `run_id`，例如：

```powershell
.\.venv\Scripts\python.exe train_cnn.py --run-id IR1_baseline_ce_s42 --out results/cnn
```

### 4.5 MLP 与 CNN 架构对照

当前 MLP 结果目录为 `results/MLP/`，CNN 结果目录为 `results/cnn/`。运行架构对照时，必须显式指定 MLP 路径：

```powershell
.\.venv\Scripts\python.exe compare_architectures.py --mlp results/MLP --cnn results/cnn --out results/architecture_comparison
.\.venv\Scripts\python.exe verify_architecture_comparison.py --mlp results/MLP --cnn results/cnn --out results/architecture_comparison
```

架构对照脚本会生成合并评分、均值与样本标准差、逐种子配对差值及对照图。核验脚本检查结果行数、分组数量和汇总统计是否一致。

### 4.6 断点续跑与结果保护

训练脚本会检查已有训练记录中的代码、配置、数据划分摘要及相关环境信息。对于符合当前版本的已完成任务，脚本会跳过重复训练；如果发现已有记录与当前代码或配置不匹配，会提示相应问题。

建议：

- 保留随包提供的 `results/MLP/`、`results/cnn/` 和 `results/architecture_comparison/`，不要直接删除。
- 若修改网络、训练参数或实验设计，应使用新的输出目录保存新实验，避免覆盖原有结果。
- 不要把不同代码版本、不同数据划分或不同实验设置产生的结果混合到同一汇总表中。
- 正式分析应使用同一版本下完整训练、评价、绘图和核验得到的结果。

## 5. 中文图表字体

所有绘图脚本通过 `font_config.py` 检测和配置中文字体。脚本会尝试使用系统中可用的中文字体；如果当前系统没有可用中文字体，绘图时可能会报错或无法正常显示中文。

建议安装以下字体之一：

- Windows：Microsoft YaHei 或 SimHei。
- macOS：PingFang SC。
- Linux：Noto Sans CJK 或文泉驿字体。

安装字体后重新运行相应绘图脚本。

## 6. 结果解释与复现注意事项

- CSV 中的分类指标使用 0 到 1 的比例表示；若报告以百分比展示，应乘以 100。
- `test_full` 是官方完整测试集；`test_IR5_aux` 是固定的 IR5 辅助测试子集。二者是不同的测试口径，应分别解释。
- 汇总表中的标准差是三个随机种子结果的样本标准差。
- `paired_CNN_minus_MLP.csv` 按相同训练条件、随机种子和测试口径进行配对，差值定义为 CNN 指标减去 MLP 指标。
- 复现实验时，软件版本、操作系统、CPU/数值库实现等因素可能造成轻微数值差异。应保留实际运行环境、日志和核验结果，不应为了与已有数字一致而手动修改实验结果。
- 本项目报告应以实际运行并核验的结果为依据；不要将 `--smoke` 试跑结果当作正式实验结果。

## 7. 许可与引用

Fashion-MNIST 原始数据来自 [zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)，数据许可文件随包保存在 `data/fashion/LICENSE`。使用或再分发数据时，请遵循其许可要求，并在课程报告中注明数据来源。
