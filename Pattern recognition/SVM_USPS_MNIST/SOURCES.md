# 数据来源

本项目使用 USPS 和 MNIST 两个公开手写数字图像数据集。数据通过 OpenML 接口获取，程序运行时会自动下载并缓存数据。

## USPS

- **数据集名称**：USPS
- **平台**：OpenML
- **OpenML 数据集 ID**：41082
- **数据集页面**：https://www.openml.org/d/41082
- **代码调用方式**：

  ```python
  from sklearn.datasets import fetch_openml

  X, y = fetch_openml(
      data_id=41082,
      as_frame=False,
      return_X_y=True
  )
  ```

- **原始数据规模**：9,298 个样本。
- **特征维数**：256。
- **图像尺寸**：16×16 灰度图像。
- **类别**：数字 0–9，共 10 类。
- **本实验使用方式**：使用下载得到的全部 9,298 个样本，并按照分层随机抽样划分训练集、验证集和测试集。
- **标签处理**：程序对数据标签进行数值与类别检查；当 USPS 标签集合采用 1–10 编码时，将标签 `10` 映射为数字 `0`，统一为 0–9 的类别表示。

## MNIST

- **数据集名称**：MNIST
- **平台**：OpenML
- **OpenML 数据集 ID**：554
- **数据集页面**：https://www.openml.org/d/554
- **代码调用方式**：

  ```python
  from sklearn.datasets import fetch_openml

  X, y = fetch_openml(
      data_id=554,
      as_frame=False,
      return_X_y=True
  )
  ```

- **原始数据规模**：70,000 个样本。
- **特征维数**：784。
- **图像尺寸**：28×28 灰度图像。
- **类别**：数字 0–9，共 10 类。
- **本实验使用方式**：默认通过分层随机抽样选取 12,000 个样本参与实验，再将所选样本划分为训练集、验证集和测试集。因此，本实验结果对应 MNIST 的 12,000 个样本子集，不代表在完整 70,000 个样本上训练和测试所得的结果。

## 数据划分与缓存说明

两个数据集均采用分层随机抽样，默认随机种子为 42，按照 70% 训练集、15% 验证集和 15% 测试集的比例划分。

- USPS：训练集 6,508 个，验证集 1,395 个，测试集 1,395 个。
- MNIST：训练集 8,399 个，验证集 1,801 个，测试集 1,800 个。

程序通过 `sklearn.datasets.fetch_openml` 下载数据，并将缓存保存在项目目录下的 `data/openml_cache/` 中。首次运行需要网络连接；后续运行可使用已有缓存。

程序会检查数据的特征维数、像素数值有效性和类别标签集合。如数据结构与代码预期不一致，将抛出异常，避免在不符合预期的数据上继续生成实验结果。

## 相关工具与文献

- OpenML：https://www.openml.org/
- Scikit-learn `fetch_openml` 文档：https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_openml.html
- USPS OpenML 页面：https://www.openml.org/d/41082
- MNIST OpenML 页面：https://www.openml.org/d/554
