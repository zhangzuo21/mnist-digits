# MNIST 手写数字识别：MLP 与 CNN 对比实验

本项目使用 PyTorch 在 MNIST 手写数字数据集上实现并比较三类模型：

- 逻辑回归（softmax 线性分类器，额外 baseline）
- 多层感知机（MLP）
- 卷积神经网络（CNN，LeNet 风格的现代实现）

实验覆盖数据加载、预处理、模型构建、训练与验证、早停、测试评估、
结果可视化、超参数对比和鲁棒性测试，并附完整实验报告（LaTeX/PDF）。

## 目录结构

```
mnist-digits/
├── data/                     # 数据（不纳入 Git）
├── scripts/
│   ├── prepare_data.py       # 解压/检查 MNIST 数据
│   ├── train.py              # 训练单个模型
│   ├── run_experiments.py    # 批量超参数实验
│   ├── run_final.py          # 训练最终对比模型
│   ├── run_robustness.py     # 扰动与外部数据鲁棒性评估
│   ├── make_figures.py       # 生成报告图表
│   ├── make_tables.py        # 生成 LaTeX 表格
│   └── run_all.sh            # 一键复现全部流程
├── src/mnist_digits/
│   ├── data.py               # 数据读取、划分、归一化、数据增强
│   ├── models.py             # 模型定义与权重初始化
│   ├── train.py              # 训练循环、早停、检查点
│   ├── evaluate.py           # Accuracy / Precision / Recall / F1
│   ├── experiment.py         # 单次实验封装
│   ├── visualize.py          # 绘图工具
│   ├── robustness.py         # 扰动生成与评估
│   └── external_data.py      # UCI digits 与字体渲染数字
├── results/
│   ├── runs/                 # 每次实验的检查点、历史与指标
│   ├── summary/runs.csv      # 全部实验结果汇总
│   ├── figures/              # 报告图表（PDF/PNG）
│   ├── tables/               # 报告表格（LaTeX）
│   └── robustness/           # 鲁棒性评估结果
├── tests/test_smoke.py       # 冒烟测试
├── report/
│   ├── report.tex            # 实验报告源码
│   └── report.pdf            # 编译后的报告
├── pyproject.toml
└── requirements.txt
```

## 环境配置

需要 Python 3.10+。以 [uv](https://github.com/astral-sh/uv) 为例：

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e .
```

也可以使用 pip：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## 数据准备

将课程提供的 `mnist.zip` 放到 `data/` 下，然后运行：

```bash
python scripts/prepare_data.py --zip data/mnist.zip
```

脚本会解压出 `data/raw/mnist/` 下的四个 IDX 文件，并做完整性检查。
数据不纳入版本控制。

## 复现实验

```bash
# 1. 冒烟测试（检查数据、模型与指标）
python tests/test_smoke.py

# 2. 超参数对比实验（约 30–40 分钟，CPU）
python scripts/run_experiments.py --group all --device cpu

# 3. 训练最终对比模型（逻辑回归 / MLP / CNN）
python scripts/run_final.py --device cpu

# 4. 鲁棒性评估
python scripts/run_robustness.py --device cpu \
    --models final_mlp final_cnn_noaug final_cnn \
    --labels "MLP（BN+增强）" "CNN（无增强）" "CNN（增强）"

# 5. 生成图表与表格
python scripts/make_figures.py
python scripts/make_tables.py
```

所有实验固定随机种子（默认 42），训练/验证/测试划分固定，结果可重复。
训练曲线、检查点和指标保存在 `results/runs/<实验名>/`。

## 主要结果

| 模型 | 参数量 | 测试准确率 | 宏平均 F1 |
|---|---|---|---|
| 逻辑回归（基线） | 7,850 | 92.34% | 92.22% |
| MLP（BN + Dropout + 数据增强） | 537,354 | 98.76% | 98.75% |
| CNN（BN + Dropout + 数据增强） | 421,738 | 99.43% | 99.43% |

完整结果见 `results/summary/runs.csv`，实验报告见 `report/report.pdf`。

## 报告编译

```bash
cd report
xelatex report.tex
xelatex report.tex   # 生成目录与交叉引用
```

需要安装 TeX Live（含 ctex）与中文字体。

## 许可

本项目仅用于课程实验与学习。
