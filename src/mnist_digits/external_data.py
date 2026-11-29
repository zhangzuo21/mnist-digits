"""外部鲁棒性测试数据：UCI 手写数字与字体渲染数字。

说明：MNIST 测试集与训练集同分布。为了检验模型在分布外数据上的
表现，这里额外构造两类数据：
1. UCI Optical Recognition of Handwritten Digits（8×8，不同采集人群）；
2. 用 macOS 自带的多种手写风格字体渲染 0–9，并加入随机旋转、平移。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def _center_of_mass(image: np.ndarray) -> tuple[float, float]:
    """计算灰度图质心 (y, x)。"""
    total = image.sum(dtype=np.float64)
    if total <= 0:
        return image.shape[0] / 2.0, image.shape[1] / 2.0
    ys, xs = np.indices(image.shape)
    return float((ys * image).sum() / total), float((xs * image).sum() / total)


def _place_on_canvas(patch: np.ndarray, top: int, left: int, size: int = 28) -> np.ndarray:
    """把 patch 放到 size×size 黑色画布的 (top, left)，越界部分裁剪。"""
    canvas = np.zeros((size, size), dtype=np.uint8)
    h, w = patch.shape
    src_top = max(0, -top)
    src_left = max(0, -left)
    dst_top = max(0, top)
    dst_left = max(0, left)
    copy_h = min(h - src_top, size - dst_top)
    copy_w = min(w - src_left, size - dst_left)
    if copy_h > 0 and copy_w > 0:
        canvas[dst_top : dst_top + copy_h, dst_left : dst_left + copy_w] = patch[
            src_top : src_top + copy_h, src_left : src_left + copy_w
        ]
    return canvas


def load_uci_digits() -> tuple[torch.Tensor, torch.Tensor]:
    """加载 sklearn 内置的 UCI 手写数字，并转为 28×28 MNIST 风格。

    原始图像为 8×8、灰度 0–16。先双三次插值放大到 20×20，
    再按质心对齐放到 28×28 画布中央（MNIST 数字通常约占 20×20）。
    """
    from sklearn.datasets import load_digits

    dataset = load_digits()
    images: list[np.ndarray] = []
    for raw in dataset.images:
        small = np.clip(raw / 16.0 * 255.0, 0, 255).astype(np.uint8)
        upscaled = np.array(
            Image.fromarray(small).resize((20, 20), resample=Image.BICUBIC)
        )
        com_y, com_x = _center_of_mass(upscaled)
        # 放大图放在 (4,4)，再平移使质心落在画布中心 (14,14)
        top = int(round(4 + (14 - (com_y + 4))))
        left = int(round(4 + (14 - (com_x + 4))))
        images.append(_place_on_canvas(upscaled, top, left))

    return (
        torch.from_numpy(np.stack(images)),
        torch.from_numpy(dataset.target).long(),
    )


@lru_cache(maxsize=1)
def find_handwriting_fonts() -> tuple[tuple[str, str], ...]:
    """查找系统中可用的手写风格中文字体（不存在则返回空）。"""
    roots = [
        Path("/System/Library/AssetsV2/com_apple_MobileAsset_Font7"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/Library/Fonts"),
        Path.home() / "Library/Fonts",
    ]
    candidates = {
        "Hannotate": "手札体",
        "Hanzipen": "翩翩体",
        "BiauKai": "标楷体",
        "Xingkai": "行楷",
        "Kaiti": "楷体",
        "WeibeiSC": "魏碑",
    }
    found: dict[str, str] = {}
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.suffix.lower() not in {".ttf", ".ttc", ".otf"}:
                continue
            for key, label in candidates.items():
                if label in found:
                    continue
                if key.lower() in path.name.lower():
                    found[label] = str(path)
    return tuple(sorted(found.items()))


def generate_font_digits(
    variants: int = 8,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """用手写风格字体渲染 0–9，生成 28×28 灰度测试集。

    每个字体、每个数字渲染 `variants` 个样本，随机改变字号、
    位置与旋转角度，以模拟书写风格的轻微差异。
    """
    fonts = find_handwriting_fonts()
    if not fonts:
        empty = torch.empty(0, 28, 28, dtype=torch.uint8)
        return empty, torch.empty(0, dtype=torch.long), []

    rng = np.random.default_rng(seed)
    images: list[np.ndarray] = []
    labels: list[int] = []
    font_names: list[str] = []

    for font_name, font_path in fonts:
        for digit in range(10):
            for _ in range(variants):
                size = int(rng.integers(22, 29))
                canvas = Image.new("L", (28, 28), color=0)
                draw = ImageDraw.Draw(canvas)
                font = ImageFont.truetype(font_path, size=size)
                dx = float(rng.uniform(-1.8, 1.8))
                dy = float(rng.uniform(-1.8, 1.8))
                draw.text(
                    (14 + dx, 14 + dy),
                    str(digit),
                    fill=255,
                    font=font,
                    anchor="mm",
                )
                angle = float(rng.uniform(-8, 8))
                canvas = canvas.rotate(
                    angle,
                    resample=Image.BICUBIC,
                    center=(14, 14),
                    fillcolor=0,
                )
                images.append(np.array(canvas))
                labels.append(digit)
                font_names.append(font_name)

    return (
        torch.from_numpy(np.stack(images)),
        torch.tensor(labels, dtype=torch.long),
        font_names,
    )
