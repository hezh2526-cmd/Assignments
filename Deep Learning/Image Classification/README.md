# 深度学习实验一：图像分类

本项目依据课程 PPT 的“卷积神经网络实验一”编写：在 MNIST、Fashion-MNIST、HWDB1 十类汉字数据集上比较多层感知机、LeNet、AlexNet、GoogLeNet、ResNet，并研究网络深度、参数量与 batch size 的影响。模型为适配 28×28 或 64×64 灰度图的课程实验实现，不调用 ImageNet 预训练权重。所有模型从零训练。

## 文件

```text
实验一_图像分类/
├── README.md
├── code/
│   ├── data.py              # 三种数据格式、划分与检查
│   ├── models.py            # 五种模型与 ResNet 深度/宽度变体
│   ├── figures.py           # 数据、训练、评价与消融图
│   ├── prepare_hwdb.py      # 官方 GNT 下载与 10 类子集生成
│   ├── run.py               # 训练、验证、测试和结果保存
│   └── requirements.txt
├── data/                    # 把数据文件放在这里
└── results/                 # 运行后生成 CSV、JSON、PNG、模型权重
```

## 数据准备

- MNIST、Fashion-MNIST：由 `torchvision.datasets` 在首次运行时下载并缓存到 `data/`。后续运行复用缓存；使用 `--offline` 可禁止联网。
- HWDB1：运行 `prepare_hwdb.py` 即会自动下载缺失文件。脚本使用[中科院自动化所官方页面](https://nlpr.ia.ac.cn/databases/handwriting/Download.html)给出的 HWDB1.0 的 3 个训练 ZIP 和 1 个测试 ZIP（约 3.6 GB），解析 `.gnt` 并生成 `data/HWDB1/train.txt`、`test.txt` 和 PNG 图像。若已手动放好四个 ZIP，脚本会直接复用；`--offline` 可禁止联网。

若官网在 Python 中出现 SSL 连接错误，可在浏览器手动下载官方四个压缩包，**不要解压**，原名放入 `data/hwdb_archives/`：

- [Gnt1.0TrainPart1.zip](https://nlpr.ia.ac.cn/databases/Download/Offline/CharData/Gnt1.0TrainPart1.zip)
- [Gnt1.0TrainPart2.zip](https://nlpr.ia.ac.cn/databases/Download/Offline/CharData/Gnt1.0TrainPart2.zip)
- [Gnt1.0TrainPart3.zip](https://nlpr.ia.ac.cn/databases/Download/Offline/CharData/Gnt1.0TrainPart3.zip)
- [Gnt1.0Test.zip](https://nlpr.ia.ac.cn/databases/Download/Offline/CharData/Gnt1.0Test.zip)

全部放好后运行 `python .\code\prepare_hwdb.py --offline`。脚本会检查 ZIP 格式，并在读取数据时检查记录，再生成课程用的十类子集。

**子集说明**：PPT 只给出 10 类、2382 训练/601 测试，未列出具体汉字或样本编号。本脚本按 Unicode 排序选择同时具备足够训练、测试样本的前 10 个汉字，再以种子 42 分层随机选出 2382/601。`subset_metadata.json`、`train_source.csv`、`test_source.csv` 会记录类别和来源。这是可复现的 HWDB1.0 子集，不能声称与教师未公开的子集逐样本相同。若之后拿到教师的十类子集，按同样的 `train.txt`、`test.txt` 格式放入 `data/HWDB1/` 即可。

三套数据分别独立训练和测试。原始训练集分层划出 10% 验证集；原始测试集仅用于固定模型的最终评价。消融只比较验证集，不使用测试集选参数。

## 运行

在 PowerShell 中进入本目录后：

```powershell
python -m pip install -r .\code\requirements.txt
python .\code\prepare_hwdb.py
python .\code\run.py --datasets mnist fashion hwdb --epochs 20 --device auto
```

先检查某一种数据与输出布局，可用 `--datasets mnist --epochs 1 --skip-ablations`。这条命令会训练；本次交付并未执行。使用 `--help` 查看参数。若显存不足，可减小 `--batch-size`。

默认主实验每数据集训练 5 种模型，消融以 ResNet 为对象：深度 1/2/3 个残差块每组、宽度 16/24/32、batch size 32/64/128。每个配置单独从零训练，固定随机种子。早停根据验证集 loss 保存最佳 epoch。模型对比记录 OA、AA、Kappa、macro precision/recall/F1、参数量、训练秒数、推理秒数；逐类指标和混淆矩阵另存 CSV。`results/<dataset>/figures/` 包含样例、类别分布、学习曲线、混淆矩阵、逐类召回、预测样例、误分类样例和消融图。`results/summary/` 汇总跨数据集对比。CSV/JSON 是报告数字的依据。

随机划分索引、实验配置、环境版本和原始尺寸统计写入结果文件。默认数据增强关闭，以便公平比较不同网络；所有模型使用相同的训练/验证/测试划分、AdamW 与交叉熵。缺失文件或格式不符时程序会报错说明原因，不会伪造数据或跳过指定数据集。
