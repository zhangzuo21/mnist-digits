"""通用训练循环：训练、验证、早停与检查点保存。"""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data import DataBundle, build_augmenter, normalize_images
from .evaluate import evaluate_loader


@dataclass
class TrainConfig:
    """一次训练的全部超参数。"""

    epochs: int = 15
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adam"          # adam / adamw / sgd
    momentum: float = 0.9            # 仅 SGD 使用
    scheduler: str = "none"          # none / cosine
    patience: int = 4                # 早停耐心值；>= epochs 等价于不早停
    min_delta: float = 1e-4          # 验证损失改善阈值
    restore_best: bool = True        # 结束后是否恢复验证损失最低的权重
    seed: int = 42
    augment: bool = False
    augment_degrees: float = 10.0
    augment_translate: float = 0.08
    augment_scale_min: float = 0.9
    augment_scale_max: float = 1.1
    num_threads: int = 0             # 0 表示不修改 PyTorch 默认线程数


@dataclass
class TrainResult:
    """训练结束后的摘要信息。"""

    history: list[dict] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    best_val_accuracy: float = 0.0
    epochs_run: int = 0
    train_time_sec: float = 0.0


def set_seed(seed: int) -> None:
    """固定随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    name = config.optimizer.lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    raise ValueError(f"未知优化器: {config.optimizer}")


def train_model(
    model: nn.Module,
    bundle: DataBundle,
    config: TrainConfig,
    device: torch.device,
    run_dir: str | Path,
    model_name: str,
    model_kwargs: dict,
    verbose: bool = True,
) -> TrainResult:
    """训练模型并保存最佳检查点。

    默认监控验证集交叉熵损失：验证损失连续 `patience` 个 epoch
    没有改善（超过 `min_delta`）时停止，并恢复验证损失最低的参数。
    当 `restore_best=False` 时保留最后一轮参数，用于“固定迭代次数”
    与早停策略的对照实验。
    """
    if config.num_threads > 0:
        torch.set_num_threads(config.num_threads)

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed)

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(model, config)
    scheduler = None
    if config.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    augmenter = None
    if config.augment:
        augmenter = build_augmenter(
            degrees=config.augment_degrees,
            translate=config.augment_translate,
            scale=(config.augment_scale_min, config.augment_scale_max),
        )

    result = TrainResult()
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    best_epoch = 0
    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_without_improvement = 0
    start_time = time.time()

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in bundle.train_loader:
            if augmenter is not None:
                images = augmenter(images)
            images = normalize_images(images, bundle.mean, bundle.std).to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * labels.numel()
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_total += labels.numel()

        if scheduler is not None:
            scheduler.step()

        val_result = evaluate_loader(model, bundle.val_loader, device, bundle.mean, bundle.std)
        epoch_time = time.time() - epoch_start

        record = {
            "epoch": epoch,
            "train_loss": train_loss_sum / train_total,
            "train_accuracy": train_correct / train_total,
            "val_loss": val_result["loss"],
            "val_accuracy": val_result["accuracy"],
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_time_sec": epoch_time,
        }
        result.history.append(record)

        improved = val_result["loss"] < best_val_loss - config.min_delta
        if improved:
            best_val_loss = val_result["loss"]
            best_val_acc = val_result["accuracy"]
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
            )
        else:
            epochs_without_improvement += 1

        if verbose:
            marker = " *" if improved else ""
            print(
                f"Epoch {epoch:02d}/{config.epochs:02d} | "
                f"train loss {record['train_loss']:.4f} acc {record['train_accuracy']:.4f} | "
                f"val loss {record['val_loss']:.4f} acc {record['val_accuracy']:.4f} | "
                f"{epoch_time:.1f}s{marker}",
                flush=True,
            )

        if epochs_without_improvement >= config.patience:
            if verbose:
                print(f"验证损失连续 {config.patience} 个 epoch 未改善，提前停止。", flush=True)
            break

    result.epochs_run = len(result.history)
    result.train_time_sec = time.time() - start_time

    if config.restore_best:
        # 恢复验证集上最优的参数
        model.load_state_dict(best_state)
        result.best_epoch = best_epoch
        result.best_val_loss = best_val_loss
        result.best_val_accuracy = best_val_acc
    else:
        # 固定迭代次数模式：保留最后一轮参数，用于与早停策略对比
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        result.best_epoch = len(result.history)
        result.best_val_loss = result.history[-1]["val_loss"]
        result.best_val_accuracy = result.history[-1]["val_accuracy"]

    model.to(device)

    checkpoint = {
        "state_dict": best_state,
        "model_name": model_name,
        "model_kwargs": model_kwargs,
        "config": asdict(config),
        "mean": bundle.mean,
        "std": bundle.std,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_acc,
        "history": result.history,
    }
    torch.save(checkpoint, run_dir / "checkpoint.pt")
    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(result.history, f, ensure_ascii=False, indent=2)
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": model_name,
                "model_kwargs": model_kwargs,
                "train_config": asdict(config),
                "data": {
                    "train_size": bundle.train_size,
                    "val_size": bundle.val_size,
                    "test_size": bundle.test_size,
                    "mean": bundle.mean,
                    "std": bundle.std,
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    if verbose:
        print(
            f"训练完成：最佳 epoch {result.best_epoch}，验证损失 {result.best_val_loss:.4f}，"
            f"验证准确率 {result.best_val_accuracy:.4f}，总耗时 {result.train_time_sec:.1f}s",
            flush=True,
        )
    return result
