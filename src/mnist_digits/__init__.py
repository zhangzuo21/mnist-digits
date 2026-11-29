"""MNIST 手写数字识别实验代码包。

模块划分：
- data:            数据读取、划分、预处理与 DataLoader 构建
- models:          Linear / MLP / CNN 模型与参数初始化
- train:           通用训练循环（含验证、早停、检查点保存）
- evaluate:        Accuracy、Precision、Recall、F-score 等指标
- visualize:       训练曲线、混淆矩阵、样本展示等绘图工具
- external_data:   UCI digits、字体渲染数字等外部鲁棒性测试数据
- robustness:      图像扰动生成与鲁棒性评估
"""

__version__ = "1.0.0"
