"""模型定义：线性基线、全连接网络（MLP）与卷积网络（CNN）。"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .data import NUM_CLASSES, NUM_PIXELS


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "tanh":
        return nn.Tanh()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"不支持的激活函数: {name}")


class MLP(nn.Module):
    """多层感知机。

    结构：Flatten(784) -> [Linear -> (BatchNorm) -> 激活 -> Dropout] × L -> Linear(10)

    参数
    ----
    hidden_dims: 各隐藏层宽度，例如 (512, 256)
    dropout:     每个隐藏层后的 Dropout 概率，0 表示不使用
    activation:  激活函数名称
    use_bn:      是否在隐藏层使用 BatchNorm1d
    """

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (512, 256),
        dropout: float = 0.2,
        activation: str = "relu",
        use_bn: bool = False,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = NUM_PIXELS
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, NUM_CLASSES))
        self.net = nn.Sequential(*layers)
        self.hidden_dims = tuple(hidden_dims)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(1))


class CNN(nn.Module):
    """小型卷积网络（LeNet 风格的现代实现）。

    结构（width=32）：
        输入 1×28×28
        Block1: Conv3×3(1→32) -> BN -> ReLU -> MaxPool2×2    => 32×14×14
        Block2: Conv3×3(32→64) -> BN -> ReLU -> MaxPool2×2   => 64×7×7
        Flatten(3136) -> Linear(128) -> ReLU -> Dropout -> Linear(10)

    参数
    ----
    width:    第一层卷积通道数，第二层为其 2 倍
    dropout:  全连接层前的 Dropout 概率
    use_bn:   是否使用 BatchNorm
    """

    def __init__(
        self,
        width: int = 32,
        dropout: float = 0.25,
        use_bn: bool = True,
    ):
        super().__init__()

        def conv_block(in_channels: int, out_channels: int) -> list[nn.Module]:
            block: list[nn.Module] = [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    bias=not use_bn,
                )
            ]
            if use_bn:
                block.append(nn.BatchNorm2d(out_channels))
            block.extend([nn.ReLU(inplace=True), nn.MaxPool2d(kernel_size=2, stride=2)])
            return block

        self.features = nn.Sequential(
            *conv_block(1, width),
            *conv_block(width, width * 2),
        )
        feature_dim = width * 2 * 7 * 7
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, NUM_CLASSES),
        )
        self.width = width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class LinearClassifier(nn.Module):
    """softmax 线性分类器，作为额外 baseline（逻辑回归）。"""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(NUM_PIXELS, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))


def build_model(name: str, **kwargs) -> nn.Module:
    """按名称创建模型。"""
    name = name.lower()
    if name == "linear":
        return LinearClassifier()
    if name == "mlp":
        return MLP(
            hidden_dims=tuple(kwargs.get("hidden_dims", (512, 256))),
            dropout=float(kwargs.get("dropout", 0.2)),
            activation=str(kwargs.get("activation", "relu")),
            use_bn=bool(kwargs.get("use_bn", False)),
        )
    if name == "cnn":
        return CNN(
            width=int(kwargs.get("width", 32)),
            dropout=float(kwargs.get("dropout", 0.25)),
            use_bn=bool(kwargs.get("use_bn", True)),
        )
    raise ValueError(f"未知模型: {name}")


def count_parameters(model: nn.Module) -> int:
    """统计可训练参数数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def init_weights(model: nn.Module, method: str = "default") -> None:
    """按指定方法重新初始化 Linear / Conv2d 的权重。

    支持：
    - default:          PyTorch 默认初始化（Linear/Conv 为 Kaiming uniform）
    - xavier_uniform:   Xavier/Glorot 均匀分布，适合 tanh/sigmoid
    - xavier_normal:    Xavier/Glorot 正态分布
    - kaiming_normal:   He 正态分布，适合 ReLU
    - kaiming_uniform:  He 均匀分布
    - orthogonal:       正交初始化
    - gaussian:         零均值高斯分布 N(0, 0.01²)
    - zeros:            全零初始化（用于对比实验）
    """
    method = method.lower()
    if method == "default":
        return
    for module in model.modules():
        if not isinstance(module, (nn.Linear, nn.Conv2d)):
            continue
        if method == "xavier_uniform":
            nn.init.xavier_uniform_(module.weight)
        elif method == "xavier_normal":
            nn.init.xavier_normal_(module.weight)
        elif method == "kaiming_normal":
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif method == "kaiming_uniform":
            nn.init.kaiming_uniform_(module.weight, mode="fan_out", nonlinearity="relu")
        elif method == "orthogonal":
            nn.init.orthogonal_(module.weight)
        elif method == "gaussian":
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
        elif method == "zeros":
            nn.init.zeros_(module.weight)
        else:
            raise ValueError(f"未知初始化方法: {method}")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
