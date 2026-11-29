"""指标计算与模型评估工具。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, TensorDataset

from .data import NUM_CLASSES, normalize_images


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mean: float,
    std: float,
) -> dict:
    """在 DataLoader 上计算平均损失、准确率以及全部预测结果。"""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    total = 0
    all_probs: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for images, labels in loader:
        images = normalize_images(images, mean, std).to(device)
        labels = labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item()
        probs = logits.softmax(dim=1)
        pred = probs.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.numel()
        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "probs": torch.cat(all_probs),
        "labels": torch.cat(all_labels),
    }


@torch.no_grad()
def predict_tensors(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    mean: float,
    std: float,
    batch_size: int = 512,
) -> dict:
    """直接对 uint8 图像张量做预测（用于鲁棒性测试）。"""
    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size,
        shuffle=False,
    )
    return evaluate_loader(model, loader, device, mean, std)


def classification_metrics(
    y_true: np.ndarray | torch.Tensor,
    y_pred: np.ndarray | torch.Tensor,
    num_classes: int = NUM_CLASSES,
) -> dict:
    """计算 Accuracy、宏平均/加权 F1 以及逐类 Precision/Recall/F1。"""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.numpy()

    labels = list(range(num_classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = []
    for c in range(num_classes):
        per_class.append(
            {
                "class": c,
                "precision": float(precision[c]),
                "recall": float(recall[c]),
                "f1": float(f1[c]),
                "support": int(support[c]),
            }
        )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def save_json(data: dict, path: str | Path) -> None:
    """保存 JSON（自动创建父目录，兼容 numpy 类型）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        raise TypeError(f"无法序列化类型: {type(obj)}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=convert)


def load_checkpoint_model(path: str | Path, device: torch.device):
    """从检查点恢复模型与元信息。"""
    from .models import build_model

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(checkpoint["model_name"], **checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
