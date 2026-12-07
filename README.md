# Iris Classifier Visualization

基于 scikit-learn 和 Matplotlib 的 Iris 分类器可视化项目。程序训练逻辑回归与随机森林，生成二维分类区域、类别概率图、三维决策平面、三维概率场和验证集混淆矩阵。

## 功能

- 使用相同的分层训练集和验证集比较逻辑回归与随机森林
- 绘制 setosa、versicolor 和 virginica 的二维分类区域与类别概率
- 绘制 versicolor 与 virginica 二分类逻辑回归的三维决策平面
- 使用三维探测网格展示 `P(virginica)` 的空间变化
- 使用验证集混淆矩阵显示两个模型的错误类别和错误方向
- 支持无图形界面运行，并将全部图像保存到指定目录

## 项目结构

```text
python_class_project2-iris_classifier_visualization/
├── main.py                 # 数据准备、模型训练、验证评估和绘图调度
├── tasks.py                # 二维与三维可视化函数
├── data/
│   └── iris.csv            # 仓库内固定保存的 Iris 原始数据
├── requirements.txt        # Python 依赖版本范围
├── README.md               # 项目说明
├── .gitignore              # Git 忽略规则
└── outputs/                # 生成的实验结果图片
    ├── logistic_regions.png
    ├── logistic_probabilities.png
    ├── forest_regions.png
    ├── forest_probabilities.png
    ├── boundary_3d.png
    ├── probability_3d.png
    └── validation_confusion_matrices.png
```

### `main.py`

`main.py` 是运行入口，执行以下流程：

1. 从仓库内的 `data/iris.csv` 加载 Iris 数据集。
2. 对三分类数据执行分层训练集和验证集划分。
3. 使用训练集估计标准化参数。
4. 训练逻辑回归和随机森林并计算验证准确率。
5. 构造二维探测网格并计算预测类别与类别概率。
6. 使用非 setosa 样本训练三维二分类逻辑回归。
7. 调用 `tasks.py` 中的绘图函数并保存 7 张图片。

程序使用 Matplotlib 的 `Agg` 后端，可以在服务器和其他无桌面环境中运行。

### `tasks.py`

| 函数 | 功能 |
| --- | --- |
| `plot_regions(...)` | 绘制二维预测区域并叠加真实样本 |
| `plot_probabilities(...)` | 分别绘制三个类别的预测概率 |
| `plot_boundary_3d(...)` | 绘制真实样本和 `P(virginica) = 0.5` 决策平面 |
| `plot_probability_3d(...)` | 绘制三维探测点的 virginica 预测概率 |
| `plot_validation_confusion_matrices(...)` | 绘制两个模型的验证集混淆矩阵 |

绘图函数只负责可视化。数据划分、标准化、模型训练和预测由 `main.py` 完成。

## 数据

项目将 scikit-learn 发布的 Iris 数据副本保存在 `data/iris.csv`，主程序直接读取该文件，因此克隆仓库后无需额外下载数据。文件首行记录样本数、特征数和类别名称，随后 150 行依次保存 4 个厘米制数值特征与整数类别标签。三个标签 `0`、`1`、`2` 分别对应 setosa、versicolor 和 virginica，每类包含 50 个样本。

将数据文件纳入仓库可以固定实验输入，避免运行环境中的数据包差异影响复现。该文件来源于 scikit-learn 的 `datasets/data/iris.csv`，数值内容与 `sklearn.datasets.load_iris()` 一致。

| 实验 | 样本 | 特征 | 单位 |
| --- | --- | --- | --- |
| 二维三分类 | 全部 150 个样本 | petal length、petal width | cm |
| 三维二分类 | 100 个非 setosa 样本 | sepal width、petal length、petal width | cm |

## 环境与依赖

推荐使用 Python 3.10 或更高版本，并在独立虚拟环境中安装依赖。

| 依赖 | 版本范围 | 用途 |
| --- | --- | --- |
| NumPy | `>=1.26,<3` | 数组、网格和数值计算 |
| Matplotlib | `>=3.6,<4` | 二维与三维绘图 |
| scikit-learn | `>=1.3,<2` | Iris 数据、预处理和分类器 |
| Pillow | `>=10,<13` | 图像处理支持 |

## 安装

克隆仓库并进入项目目录：

```bash
git clone https://github.com/cyb-9/python_class_project2-iris_classifier_visualization.git
cd python_class_project2-iris_classifier_visualization
```

创建虚拟环境。

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS 或 Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

安装依赖：

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 运行

从项目根目录执行：

```bash
python main.py --completed
```

成功运行后，终端将输出两个模型的验证准确率、7 条 `SAVED` 记录以及：

```text
Unfinished plotting calls: 0
```

图片默认保存到 `outputs/`。使用 `--out` 可以指定其他输出目录：

```bash
python main.py --completed --out path/to/output
```

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--out PATH` | `outputs` | 设置图片输出目录，目录不存在时自动创建 |
| `--completed` | 关闭 | 检查绘图调用是否完整，存在 `NotImplementedError` 时返回非零状态 |

## 实验配置

### 二维三分类

| 配置项 | 设置 |
| --- | --- |
| 输入特征 | petal length、petal width |
| 训练集/验证集 | 105 / 45 |
| 数据划分 | `test_size=0.3`、`stratify=y`、`random_state=42` |
| 标准化 | `StandardScaler`，只在训练集上拟合 |
| 逻辑回归 | `LogisticRegression(max_iter=500)` |
| 随机森林 | `RandomForestClassifier(n_estimators=100, random_state=42)` |
| 探测网格 | `160 × 120 = 19200` 个位置 |

### 三维二分类

| 配置项 | 设置 |
| --- | --- |
| 类别 | versicolor、virginica |
| 样本数 | 100 |
| 输入特征 | sepal width、petal length、petal width |
| 特征处理 | 原始厘米数值 |
| 模型 | `LogisticRegression(max_iter=1000)` |
| 决策平面网格 | `35 × 35` |
| 概率探测网格 | `10 × 10 × 10 = 1000` 个位置 |

## 输出

| 文件 | 内容 |
| --- | --- |
| `outputs/logistic_regions.png` | 逻辑回归二维分类区域 |
| `outputs/logistic_probabilities.png` | 逻辑回归三类别概率图 |
| `outputs/forest_regions.png` | 随机森林二维分类区域 |
| `outputs/forest_probabilities.png` | 随机森林三类别概率图 |
| `outputs/boundary_3d.png` | 二分类逻辑回归三维决策平面 |
| `outputs/probability_3d.png` | virginica 三维预测概率场 |
| `outputs/validation_confusion_matrices.png` | 两个模型的验证集混淆矩阵 |

## 结果

固定实验配置下的验证结果为：

| 模型 | 验证准确率 | 正确样本数 |
| --- | ---: | ---: |
| 逻辑回归 | 0.9111 | 41 / 45 |
| 随机森林 | 0.9556 | 43 / 45 |

### 二维分类区域

| 逻辑回归 | 随机森林 |
| --- | --- |
| ![Logistic regression decision regions](outputs/logistic_regions.png) | ![Random forest decision regions](outputs/forest_regions.png) |

### 三维模型可视化

| 决策平面 | 概率场 |
| --- | --- |
| ![3D logistic-regression decision boundary](outputs/boundary_3d.png) | ![Predicted virginica probability in feature space](outputs/probability_3d.png) |

