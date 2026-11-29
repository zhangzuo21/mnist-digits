#!/usr/bin/env python3
"""冒烟测试：检查数据、模型与指标的基本正确性。

运行：
    python tests/test_smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mnist_digits.data import build_augmenter, build_dataloaders, normalize_images
from mnist_digits.evaluate import classification_metrics
from mnist_digits.models import build_model, count_parameters


def main() -> None:
    bundle = build_dataloaders(batch_size=64)
    assert bundle.train_size == 54_000
    assert bundle.val_size == 6_000
    assert bundle.test_size == 10_000
    assert 0.1 < bundle.mean < 0.2
    assert 0.25 < bundle.std < 0.35

    images, labels = next(iter(bundle.train_loader))
    assert images.shape == (64, 1, 28, 28)
    assert images.dtype == torch.uint8
    assert labels.shape == (64,)

    normalized = normalize_images(images, bundle.mean, bundle.std)
    assert normalized.shape == (64, 1, 28, 28)
    assert normalized.dtype == torch.float32

    augmented = build_augmenter()(images)
    assert augmented.shape == images.shape
    assert augmented.dtype == torch.uint8

    expected_params = {
        "linear": 7_850,
        "mlp": 535_818,
        "cnn": 421_738,
    }
    for name, expected in expected_params.items():
        model = build_model(name)
        assert count_parameters(model) == expected, (name, count_parameters(model))
        logits = model(normalized)
        assert logits.shape == (64, 10)

    y_true = torch.arange(10)
    y_pred = y_true.clone()
    y_pred[0] = 1
    metrics = classification_metrics(y_true, y_pred)
    assert abs(metrics["accuracy"] - 0.9) < 1e-8
    assert len(metrics["per_class"]) == 10
    assert metrics["macro_f1"] > 0.85

    print("冒烟测试通过。")
    print(f"数据划分: {bundle.train_size}/{bundle.val_size}/{bundle.test_size}")
    print(f"归一化: mean={bundle.mean:.4f}, std={bundle.std:.4f}")
    print(f"模型参数量: {expected_params}")


if __name__ == "__main__":
    main()
