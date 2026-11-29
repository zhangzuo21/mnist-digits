"""鲁棒性测试：对测试集施加可控扰动并评估模型表现。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torchvision.transforms.v2 import functional as tvf

from .evaluate import classification_metrics, predict_tensors


def _affine(
    images: torch.Tensor,
    angle: float = 0.0,
    translate: tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
) -> torch.Tensor:
    """对 uint8 图像做仿射变换，返回 uint8。"""
    x = images.float()
    x = tvf.affine(
        x,
        angle=angle,
        translate=[translate[0], translate[1]],
        scale=scale,
        shear=[0.0, 0.0],
        fill=0.0,
    )
    return x.clamp(0, 255).round().to(torch.uint8)


def rotate(images: torch.Tensor, angle: float) -> torch.Tensor:
    return _affine(images, angle=angle)


def scale(images: torch.Tensor, factor: float) -> torch.Tensor:
    return _affine(images, scale=factor)


def translate(images: torch.Tensor, pixels: float) -> torch.Tensor:
    return _affine(images, translate=(pixels, pixels))


def gaussian_noise(images: torch.Tensor, sigma: float, seed: int = 0) -> torch.Tensor:
    x = images.float() / 255.0
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype)
    x = (x + noise * sigma).clamp(0, 1)
    return (x * 255).round().to(torch.uint8)


def gaussian_blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    x = images.float()
    x = tvf.gaussian_blur(x, kernel_size=[5, 5], sigma=[sigma, sigma])
    return x.clamp(0, 255).round().to(torch.uint8)


def thicken(images: torch.Tensor, radius: int = 1) -> torch.Tensor:
    """膨胀操作，使笔画变粗。"""
    x = images.float()
    x = F.max_pool2d(x, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return x.clamp(0, 255).to(torch.uint8)


def thin(images: torch.Tensor, radius: int = 1) -> torch.Tensor:
    """腐蚀操作，使笔画变细。"""
    x = images.float()
    x = -F.max_pool2d(-x, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return x.clamp(0, 255).to(torch.uint8)


@dataclass
class Perturbation:
    name: str
    group: str
    severity: float
    fn: Callable[[torch.Tensor], torch.Tensor]


def build_perturbation_suite() -> list[Perturbation]:
    """构造报告所需的扰动集合。

    每个扰动包含若干强度等级；severity 的含义随扰动类型变化：
    旋转为角度，缩放为比例，平移为像素，噪声/模糊为标准差。
    """
    suite: list[Perturbation] = []

    for angle in (10, 20, 30):
        suite.append(
            Perturbation("旋转", "几何变换", float(angle), lambda x, a=angle: rotate(x, a))
        )
    for factor in (0.9, 0.8, 0.7):
        suite.append(
            Perturbation("缩放", "几何变换", float(factor), lambda x, f=factor: scale(x, f))
        )
    for pixels in (1, 2, 4):
        suite.append(
            Perturbation(
                "平移", "几何变换", float(pixels), lambda x, p=pixels: translate(x, p)
            )
        )
    for sigma in (0.1, 0.2, 0.3):
        suite.append(
            Perturbation(
                "高斯噪声", "像素扰动", float(sigma), lambda x, s=sigma: gaussian_noise(x, s)
            )
        )
    for sigma in (0.5, 1.0, 1.5):
        suite.append(
            Perturbation(
                "高斯模糊", "像素扰动", float(sigma), lambda x, s=sigma: gaussian_blur(x, s)
            )
        )
    for radius in (1, 2):
        suite.append(
            Perturbation(
                "笔画变粗", "笔画形态", float(radius), lambda x, r=radius: thicken(x, r)
            )
        )
        suite.append(
            Perturbation(
                "笔画变细", "笔画形态", float(radius), lambda x, r=radius: thin(x, r)
            )
        )

    suite.append(
        Perturbation(
            "旋转+噪声",
            "组合扰动",
            1.0,
            lambda x: gaussian_noise(rotate(x, 15), 0.2),
        )
    )
    return suite


def evaluate_perturbations(
    models: dict[str, torch.nn.Module],
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    mean: float,
    std: float,
    suite: list[Perturbation] | None = None,
) -> list[dict]:
    """在全部扰动条件下评估各模型，返回逐条记录。"""
    suite = suite or build_perturbation_suite()
    rows: list[dict] = []

    for perturbation in suite:
        perturbed = perturbation.fn(images)
        for model_name, model in models.items():
            result = predict_tensors(model, perturbed, labels, device, mean, std)
            metrics = classification_metrics(result["labels"], result["probs"].argmax(dim=1))
            rows.append(
                {
                    "model": model_name,
                    "perturbation": perturbation.name,
                    "group": perturbation.group,
                    "severity": perturbation.severity,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                }
            )
            print(
                f"{model_name:>16s} | {perturbation.name:<8s} "
                f"{perturbation.severity:>4.1f} | acc {metrics['accuracy']:.4f}",
                flush=True,
            )
    return rows
