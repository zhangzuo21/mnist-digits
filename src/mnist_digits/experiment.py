"""单次实验的完整封装：建数据、建模型、训练、测试、保存结果。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .data import build_dataloaders
from .evaluate import classification_metrics, evaluate_loader, save_json
from .models import build_model, count_parameters, init_weights
from .train import TrainConfig, set_seed, train_model


@dataclass
class ExperimentSpec:
    """描述一次实验：模型、超参数与初始化方式。"""

    name: str
    group: str = "custom"
    model: str = "mlp"
    model_kwargs: dict = field(default_factory=dict)
    train_kwargs: dict = field(default_factory=dict)
    init: str = "default"


def select_device(name: str = "auto") -> torch.device:
    """选择计算设备。

    auto 优先 CUDA，其次 CPU。MPS 需显式指定 --device mps：
    部分 PyTorch/macOS 组合下 MPS 的 linear 算子存在兼容性问题，
    为保证实验可复现，默认不在 Apple Silicon 上自动启用。
    """
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _flatten_metrics(
    spec: ExperimentSpec,
    params: int,
    train_result,
    test_metrics: dict,
    data_info: dict,
) -> dict:
    """把实验信息整理成一行，便于写入 CSV 汇总。"""
    train_cfg = TrainConfig(**spec.train_kwargs)
    model_kwargs = dict(spec.model_kwargs)
    return {
        "name": spec.name,
        "group": spec.group,
        "model": spec.model,
        "params": params,
        "hidden_dims": str(model_kwargs.get("hidden_dims", "")),
        "width": model_kwargs.get("width", ""),
        "dropout": model_kwargs.get("dropout", ""),
        "activation": model_kwargs.get("activation", ""),
        "use_bn": model_kwargs.get("use_bn", ""),
        "init": spec.init,
        "optimizer": train_cfg.optimizer,
        "lr": train_cfg.lr,
        "batch_size": train_cfg.batch_size,
        "weight_decay": train_cfg.weight_decay,
        "augment": train_cfg.augment,
        "epochs_config": train_cfg.epochs,
        "patience": train_cfg.patience,
        "restore_best": train_cfg.restore_best,
        "epochs_run": train_result.epochs_run,
        "best_epoch": train_result.best_epoch,
        "train_time_sec": train_result.train_time_sec,
        "best_val_loss": train_result.best_val_loss,
        "best_val_accuracy": train_result.best_val_accuracy,
        "test_loss": test_metrics.get("loss", float("nan")),
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"],
        "train_size": data_info["train_size"],
        "val_size": data_info["val_size"],
        "test_size": data_info["test_size"],
    }


def run_experiment(
    spec: ExperimentSpec,
    data_root: str | Path = "data/raw/mnist",
    runs_dir: str | Path = "results/runs",
    device: torch.device | None = None,
    seed: int | None = None,
    verbose: bool = True,
    overwrite: bool = False,
) -> dict:
    """运行一次完整实验；若结果已存在且未指定 overwrite，则直接读取。"""
    runs_dir = Path(runs_dir)
    run_dir = runs_dir / spec.name
    metrics_path = run_dir / "metrics.json"

    if metrics_path.exists() and not overwrite:
        if verbose:
            print(f"[跳过] {spec.name} 已有结果：{metrics_path}", flush=True)
        with open(metrics_path, encoding="utf-8") as f:
            return json.load(f)["summary"]

    device = device or select_device()
    train_kwargs = dict(spec.train_kwargs)
    if seed is not None:
        train_kwargs["seed"] = seed
    config = TrainConfig(**train_kwargs)

    if verbose:
        print(f"\n=== 实验 {spec.name} | 模型 {spec.model} | 设备 {device} ===", flush=True)
        print(f"模型参数: {spec.model_kwargs}", flush=True)
        print(f"训练参数: {train_kwargs}", flush=True)

    set_seed(config.seed)
    bundle = build_dataloaders(
        root=data_root,
        batch_size=config.batch_size,
        seed=config.seed,
        num_workers=0,
    )
    model = build_model(spec.model, **spec.model_kwargs)
    init_weights(model, spec.init)
    params = count_parameters(model)

    train_result = train_model(
        model=model,
        bundle=bundle,
        config=config,
        device=device,
        run_dir=run_dir,
        model_name=spec.model,
        model_kwargs=spec.model_kwargs,
        verbose=verbose,
    )

    test_result = evaluate_loader(model, bundle.test_loader, device, bundle.mean, bundle.std)
    test_metrics = classification_metrics(
        test_result["labels"],
        test_result["probs"].argmax(dim=1),
    )
    test_metrics["loss"] = test_result["loss"]

    data_info = {
        "train_size": bundle.train_size,
        "val_size": bundle.val_size,
        "test_size": bundle.test_size,
        "mean": bundle.mean,
        "std": bundle.std,
    }
    summary = _flatten_metrics(spec, params, train_result, test_metrics, data_info)

    payload = {
        "name": spec.name,
        "group": spec.group,
        "model": spec.model,
        "model_kwargs": spec.model_kwargs,
        "train_config": asdict(config),
        "init": spec.init,
        "params": params,
        "data": data_info,
        "best_epoch": train_result.best_epoch,
        "epochs_run": train_result.epochs_run,
        "train_time_sec": train_result.train_time_sec,
        "best_val_loss": train_result.best_val_loss,
        "best_val_accuracy": train_result.best_val_accuracy,
        "test": test_metrics,
        "history": train_result.history,
        "summary": summary,
    }
    save_json(payload, metrics_path)

    if verbose:
        print(
            f"测试结果：accuracy {test_metrics['accuracy']:.4f} | "
            f"macro-F1 {test_metrics['macro_f1']:.4f} | "
            f"weighted-F1 {test_metrics['weighted_f1']:.4f}",
            flush=True,
        )
    return summary
