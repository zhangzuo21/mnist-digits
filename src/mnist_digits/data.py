"""MNIST 数据读取、训练/验证划分与预处理。

数据使用 MNIST 官方 IDX 格式（gzip 压缩），不依赖联网下载。
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

NUM_CLASSES = 10
IMAGE_SIZE = 28
NUM_PIXELS = IMAGE_SIZE * IMAGE_SIZE


def read_idx(path: str | Path) -> np.ndarray:
    """读取 IDX 格式文件，返回 uint8 数组。

    IDX 文件头：magic number（4 字节），其中低 8 位为维度数，
    随后依次是各维度大小（每个 4 字节，大端序）。
    """
    path = Path(path)
    with gzip.open(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(dims)


def load_mnist(root: str | Path = "data/raw/mnist"):
    """加载 MNIST 原始数据，返回 (训练集, 测试集)。

    每个集合为 (images, labels)：
        images: uint8 ndarray, shape (N, 28, 28), 取值 0–255
        labels: uint8 ndarray, shape (N,), 取值 0–9
    """
    root = Path(root)
    train_images = read_idx(root / "train-images-idx3-ubyte.gz")
    train_labels = read_idx(root / "train-labels-idx1-ubyte.gz")
    test_images = read_idx(root / "t10k-images-idx3-ubyte.gz")
    test_labels = read_idx(root / "t10k-labels-idx1-ubyte.gz")
    return (train_images, train_labels), (test_images, test_labels)


class ArrayDataset(Dataset):
    """把 uint8 图像数组包装成 PyTorch Dataset。

    返回的图像保持 uint8、形状 (1, 28, 28)，归一化与数据增强
    在训练循环中按 batch 进行，避免逐样本 Python 开销。
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray):
        if images.ndim == 3:
            images = images[:, None, :, :]
        self.images = torch.from_numpy(np.array(images, copy=True))
        self.labels = torch.from_numpy(np.array(labels, copy=True)).long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.images[index], self.labels[index]


@dataclass
class DataBundle:
    """一次实验所需的全部数据对象与元信息。"""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_tensors: tuple[torch.Tensor, torch.Tensor]
    val_tensors: tuple[torch.Tensor, torch.Tensor]
    test_tensors: tuple[torch.Tensor, torch.Tensor]
    mean: float
    std: float
    train_size: int
    val_size: int
    test_size: int


def build_dataloaders(
    root: str | Path = "data/raw/mnist",
    batch_size: int = 128,
    val_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 0,
) -> DataBundle:
    """构建训练 / 验证 / 测试 DataLoader。

    从官方 60,000 张训练集中分层抽取 10% 作为验证集，
    官方 10,000 张测试集完全留作最终评估，不参与任何调参。
    """
    (train_images, train_labels), (test_images, test_labels) = load_mnist(root)

    indices = np.arange(len(train_labels))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_ratio,
        stratify=train_labels,
        random_state=seed,
    )

    x_train, y_train = train_images[train_idx], train_labels[train_idx]
    x_val, y_val = train_images[val_idx], train_labels[val_idx]

    # 用训练集统计量做归一化，避免验证/测试信息泄漏
    mean = float(x_train.mean() / 255.0)
    std = float(x_train.std() / 255.0)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        ArrayDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        ArrayDataset(x_val, y_val),
        batch_size=512,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        ArrayDataset(test_images, test_labels),
        batch_size=512,
        shuffle=False,
        num_workers=num_workers,
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_tensors=(torch.from_numpy(np.array(x_train, copy=True)), torch.from_numpy(np.array(y_train, copy=True)).long()),
        val_tensors=(torch.from_numpy(np.array(x_val, copy=True)), torch.from_numpy(np.array(y_val, copy=True)).long()),
        test_tensors=(torch.from_numpy(np.array(test_images, copy=True)), torch.from_numpy(np.array(test_labels, copy=True)).long()),
        mean=mean,
        std=std,
        train_size=len(train_idx),
        val_size=len(val_idx),
        test_size=len(test_labels),
    )


def normalize_images(images: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """uint8 图像 -> 标准化后的 float32 张量。

    输入形状 (N, 1, 28, 28) 或 (N, 28, 28)，输出同形状。
    """
    if images.ndim == 3:
        images = images.unsqueeze(1)
    return (images.float() / 255.0 - mean) / std


def build_augmenter(
    degrees: float = 10.0,
    translate: float = 0.08,
    scale: tuple[float, float] = (0.9, 1.1),
):
    """训练期数据增强：随机旋转、平移、缩放（保持 28×28 画布）。"""
    from torchvision.transforms import v2

    return v2.Compose(
        [
            v2.RandomAffine(
                degrees=degrees,
                translate=(translate, translate),
                scale=scale,
                fill=0,
            )
        ]
    )
