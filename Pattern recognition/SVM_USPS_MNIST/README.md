# 模式识别大作业：USPS 与 MNIST 手写数字的 SVM 分类

本项目对应模式识别课程第三次作业，使用支持向量机（Support Vector Machine，SVM）对 USPS 和 MNIST 两个手写数字图像数据集进行分类实验。实验分别比较线性核（Linear）、径向基函数核（RBF）和三次多项式核（Polynomial），并通过验证集选择模型参数，利用独立测试集评价分类性能。

## 数据集与实验任务

本项目使用两个公开手写数字数据集：

- **USPS**：OpenML 数据集 ID 41082。共 9,298 个样本，包含数字 0–9 共 10 类；每幅图像为 16×16 灰度图，展开后为 256 维特征。实验使用下载得到的全部样本。
- **MNIST**：OpenML 数据集 ID 554。原始数据集包含 70,000 个样本，包含数字 0–9 共 10 类；每幅图像为 28×28 灰度图，展开后为 784 维特征。本实验通过分层随机抽样选取 12,000 个样本参与实验，并非使用完整的 70,000 个样本。

两个数据集分别训练和测试，不进行跨数据集训练或测试。

## 方法与处理流程

实验采用以下处理流程：

1. 从 OpenML 加载数据，并检查特征维数、数值有效性及类别标签。
2. 将图像像素展开为特征向量；对 USPS 中可能出现的数字标签 `10` 统一映射为 `0`。
3. 对 MNIST 进行分层随机抽样，默认使用 12,000 个样本。
4. 使用分层随机抽样将数据划分为训练集、验证集和测试集。
5. 在训练数据上拟合 `StandardScaler`，完成特征标准化。
6. 使用 PCA 将标准化后的特征降至 100 维。
7. 分别训练 Linear、RBF 和 Polynomial 三种 SVM 模型，并在验证集上选择超参数。
8. 将训练集与验证集合并，重新拟合预处理流程和分类模型，最后在独立测试集上评价。

标准化和 PCA 均封装在 Scikit-learn `Pipeline` 中，只使用当前模型的训练数据拟合，避免验证集或测试集信息泄漏。多类别分类由 `sklearn.svm.SVC` 完成，采用其默认的一对一（One-vs-One）多分类策略。

## 默认实验配置

| 项目 | 设置 |
|---|---|
| 随机种子 | 42 |
| 训练集 / 验证集 / 测试集 | 70% / 15% / 15% |
| USPS 使用样本数 | 9,298 |
| MNIST 使用样本数 | 12,000（分层抽样子集） |
| PCA 主成分数 | 100 |
| SVM 核函数 | `linear`、`rbf`、`poly` |
| 惩罚参数 `C` | 0.1、1、10 |
| 非线性核参数 `gamma` | `scale`、`auto` |
| 多项式核次数 | 3 |
| 参数选择依据 | 验证集 OA 优先，其次 AA，再优先较小的 C |

最终数据划分数量如下：

| 数据集 | 总样本数 | 训练集 | 验证集 | 测试集 |
|---|---:|---:|---:|---:|
| USPS | 9,298 | 6,508 | 1,395 | 1,395 |
| MNIST | 12,000 | 8,399 | 1,801 | 1,800 |

参数选择仅使用验证集。测试集不参与超参数选择，每种核函数在确定参数并使用训练集与验证集重新训练后，在测试集上进行最终评价。

## 评价指标

实验输出以下定量评价指标：

- **OA（Overall Accuracy）**：测试集中预测正确的样本数占总样本数的比例。
- **AA（Average Accuracy）**：各类别召回率的算术平均，也称宏平均召回率。
- **Kappa（Cohen's Kappa）**：扣除随机一致性影响后，衡量预测标签与真实标签一致程度的指标。
- **Macro Precision**：各类别 Precision 的算术平均。
- **Macro F1**：各类别 F1 值的算术平均。

同时生成混淆矩阵、逐类别 Precision/Recall/F1、预测样例和主要误判类别组合，用于定性分析。

## 项目结构

```text
SVM_USPS_MNIST/
├── README.md
├── SOURCES.md
├── code/
│   ├── run_experiment.py       # 实验主程序
│   ├── plotting.py             # 实验结果绘图
│   ├── requirements.txt        # Python依赖
│   └── run_all.ps1             # Windows一键运行脚本
├── data/
│   └── README.md               # 数据缓存说明
└── results/
    ├── run_config.json         # 本次实验配置及软件版本
    ├── usps/
    │   ├── figures/            # USPS实验图像
    │   └── tables/             # USPS实验表格
    └── mnist/
        ├── figures/            # MNIST实验图像
        └── tables/             # MNIST实验表格
```

`data/openml_cache/` 为程序首次运行时自动生成的数据缓存目录。缓存文件不属于源码，通常无需提交到 GitHub；如本地已存在该目录，可通过 `.gitignore` 将其排除。

## 运行环境与依赖

实验代码基于 Python 和 Scikit-learn 实现。当前结果记录的主要环境版本为：

- Python 3.13.5
- NumPy 2.3.5
- Scikit-learn 1.8.0

其余依赖见 `code/requirements.txt`。

## 运行方法

### Windows PowerShell

在项目根目录下执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r .\code\requirements.txt
.\code\run_all.ps1
```

也可以直接运行主程序：

```powershell
python .\code\run_experiment.py --project-root .
```

### 指定数据集

只运行 USPS：

```powershell
python .\code\run_experiment.py --datasets usps --project-root .
```

只运行 MNIST：

```powershell
python .\code\run_experiment.py --datasets mnist --project-root .
```

调整 MNIST 抽样数量：

```powershell
python .\code\run_experiment.py --mnist-max-samples 12000 --project-root .
```

如需额外生成不同训练规模下的分类性能曲线，可添加 `--learning-curve` 参数。该选项会增加模型训练次数和运行时间：

```powershell
python .\code\run_experiment.py --learning-curve --project-root .
```

首次运行需要联网从 OpenML 获取数据，程序会将数据缓存到 `data/openml_cache/`；后续运行可复用缓存。

## 实验结果文件

程序运行后，USPS 和 MNIST 的结果分别保存在 `results/usps/` 和 `results/mnist/` 中。

主要表格文件包括：

- `tables/dataset_info.json`：数据集规模、图像尺寸和数据划分信息。
- `tables/split_manifest.csv`：每个样本对应的原始索引、类别和数据子集。
- `tables/split_class_counts.csv`：训练集、验证集和测试集的类别数量。
- `tables/validation_grid.csv`：不同核函数及参数组合在验证集上的评价结果。
- `tables/selection.json`：验证集参数选择记录。
- `tables/test_metrics.csv`：测试集 OA、AA、Kappa、Macro Precision 和 Macro F1。
- `tables/per_class_metrics.csv`：逐类别分类指标。
- `tables/confusion_*.csv`：各核函数的混淆矩阵。
- `tables/predictions_*.csv`：测试样本真实标签、预测标签及是否分类正确。
- `tables/mistake_pairs_*.csv`：主要错分类别组合。
- `tables/support_vectors.csv`：各类别支持向量数量。

主要图片包括：

- `figures/dataset_examples.png`：各类别手写数字样例。
- `figures/class_distribution.png`：类别分布。
- `figures/pca_2d_train.png`：训练集 PCA 二维投影。
- `figures/validation_grid.png`：验证集参数比较结果。
- `figures/test_metric_comparison.png`：三种核函数的测试指标对比。
- `figures/confusion_*_counts.png`：混淆矩阵计数图。
- `figures/confusion_*_normalized.png`：归一化混淆矩阵。
- `figures/predictions_*.png`：测试集预测样例。
- `figures/mistake_pairs_*.png`：主要错分类别组合。
- `figures/per_class_recall.png`：逐类别召回率。
- `figures/support_vectors.png`：支持向量数量。

本仓库同时保留了本次运行生成的实验结果。结果数值以 `results/` 下的实际输出文件为准；重新运行实验时，程序会根据当前代码、数据版本和参数重新生成结果。

## 数据来源

数据集的具体来源、OpenML 数据集编号及下载方式见 [SOURCES.md](SOURCES.md)。
