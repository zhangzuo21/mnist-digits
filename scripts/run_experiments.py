#!/usr/bin/env python3
"""批量运行超参数对比实验，并增量维护汇总表。

用法：
    python scripts/run_experiments.py --group mlp
    python scripts/run_experiments.py --group cnn
    python scripts/run_experiments.py --group all --overwrite
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from mnist_digits.experiment import ExperimentSpec, run_experiment, select_device


def mlp_spec(
    name: str,
    group: str = "mlp_dims",
    hidden_dims: tuple[int, ...] = (512, 256),
    dropout: float = 0.2,
    activation: str = "relu",
    use_bn: bool = False,
    init: str = "default",
    epochs: int = 15,
    lr: float = 1e-3,
    batch_size: int = 128,
    patience: int = 4,
    weight_decay: float = 0.0,
    augment: bool = False,
    restore_best: bool = True,
) -> ExperimentSpec:
    return ExperimentSpec(
        name=name,
        group=group,
        model="mlp",
        model_kwargs={
            "hidden_dims": hidden_dims,
            "dropout": dropout,
            "activation": activation,
            "use_bn": use_bn,
        },
        train_kwargs={
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "patience": patience,
            "weight_decay": weight_decay,
            "augment": augment,
            "restore_best": restore_best,
            "seed": 42,
        },
        init=init,
    )


def cnn_spec(
    name: str,
    group: str = "cnn",
    width: int = 32,
    dropout: float = 0.25,
    use_bn: bool = True,
    epochs: int = 10,
    lr: float = 1e-3,
    batch_size: int = 128,
    patience: int = 3,
    weight_decay: float = 0.0,
    augment: bool = False,
    restore_best: bool = True,
) -> ExperimentSpec:
    return ExperimentSpec(
        name=name,
        group=group,
        model="cnn",
        model_kwargs={"width": width, "dropout": dropout, "use_bn": use_bn},
        train_kwargs={
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "patience": patience,
            "weight_decay": weight_decay,
            "augment": augment,
            "restore_best": restore_best,
            "seed": 42,
        },
        init="default",
    )


MLP_EXPERIMENTS = [
    # 隐藏层结构
    mlp_spec("mlp_h128", "mlp_dims", hidden_dims=(128,)),
    mlp_spec("mlp_h256", "mlp_dims", hidden_dims=(256,)),
    mlp_spec("mlp_h512", "mlp_dims", hidden_dims=(512,)),
    mlp_spec("mlp_h512_256", "mlp_dims", hidden_dims=(512, 256)),
    mlp_spec("mlp_h1024_512", "mlp_dims", hidden_dims=(1024, 512)),
    mlp_spec("mlp_h256_128_64", "mlp_dims", hidden_dims=(256, 128, 64)),
    # Dropout
    mlp_spec("mlp_d0", "mlp_dropout", dropout=0.0),
    mlp_spec("mlp_d05", "mlp_dropout", dropout=0.5),
    # 学习率
    mlp_spec("mlp_lr1e-4", "mlp_lr", lr=1e-4),
    mlp_spec("mlp_lr5e-4", "mlp_lr", lr=5e-4),
    mlp_spec("mlp_lr5e-3", "mlp_lr", lr=5e-3),
    # batch size
    mlp_spec("mlp_bs64", "mlp_batch", batch_size=64),
    mlp_spec("mlp_bs256", "mlp_batch", batch_size=256),
    # 激活函数
    mlp_spec("mlp_tanh", "mlp_activation", activation="tanh"),
    # BatchNorm
    mlp_spec("mlp_bn", "mlp_bn", use_bn=True),
    # 初始化方法
    mlp_spec("mlp_init_xavier", "mlp_init", init="xavier_uniform"),
    mlp_spec("mlp_init_kaiming", "mlp_init", init="kaiming_normal"),
    mlp_spec("mlp_init_orthogonal", "mlp_init", init="orthogonal"),
    mlp_spec("mlp_init_gaussian", "mlp_init", init="gaussian"),
    mlp_spec("mlp_init_zeros", "mlp_init", init="zeros"),
    # 固定迭代次数（不早停，保留最后一轮权重）
    mlp_spec("mlp_fixed20", "mlp_stopping", epochs=20, patience=20, restore_best=False),
    # 正则化
    mlp_spec("mlp_wd1e-4", "mlp_regularization", weight_decay=1e-4, epochs=20, patience=5),
    mlp_spec("mlp_aug", "mlp_regularization", augment=True, epochs=20, patience=5),
    mlp_spec("mlp_bn_aug", "mlp_regularization", use_bn=True, augment=True, epochs=20, patience=5),
]

CNN_EXPERIMENTS = [
    cnn_spec("cnn_base", use_bn=False, dropout=0.0),
    cnn_spec("cnn_bn", use_bn=True, dropout=0.0),
    cnn_spec("cnn_drop", use_bn=False, dropout=0.25),
    cnn_spec("cnn_bn_drop", use_bn=True, dropout=0.25),
    cnn_spec("cnn_w16", width=16),
    cnn_spec("cnn_w64", width=64),
    cnn_spec("cnn_lr5e-4", lr=5e-4),
    cnn_spec("cnn_lr3e-3", lr=3e-3),
    cnn_spec("cnn_aug", use_bn=True, dropout=0.25, epochs=15, patience=4, augment=True),
    cnn_spec("cnn_aug_long", use_bn=True, dropout=0.25, epochs=20, patience=6, augment=True),
    cnn_spec("cnn_fixed15", use_bn=True, dropout=0.25, epochs=15, patience=15, restore_best=False),
    cnn_spec("cnn_wd1e-4", use_bn=True, dropout=0.25, epochs=12, patience=4, weight_decay=1e-4),
]


def update_summary(row: dict, path: Path) -> None:
    """把一行结果写入汇总 CSV（同名覆盖）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        old = old[old["name"] != row["name"]]
        new_row = pd.concat([old, new_row], ignore_index=True)
    new_row.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="批量超参数实验")
    parser.add_argument("--group", choices=["mlp", "cnn", "all"], default="all")
    parser.add_argument("--only", nargs="*", default=None, help="只运行指定实验名")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mnist"))
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary/runs.csv"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--num-threads", type=int, default=8, help="PyTorch CPU 线程数")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    if args.group == "mlp":
        experiments = MLP_EXPERIMENTS
    elif args.group == "cnn":
        experiments = CNN_EXPERIMENTS
    else:
        experiments = MLP_EXPERIMENTS + CNN_EXPERIMENTS

    if args.only:
        wanted = set(args.only)
        experiments = [exp for exp in experiments if exp.name in wanted]
        missing = wanted - {exp.name for exp in experiments}
        if missing:
            raise SystemExit(f"未知实验名: {sorted(missing)}")

    if args.dry_run:
        for exp in experiments:
            print(exp.name, exp.group, exp.model_kwargs, exp.train_kwargs)
        return

    device = select_device(args.device)
    print(f"共 {len(experiments)} 组实验，设备：{device}", flush=True)

    for index, spec in enumerate(experiments, start=1):
        print(f"\n[{index}/{len(experiments)}] {spec.name}", flush=True)
        summary = run_experiment(
            spec,
            data_root=args.data_root,
            runs_dir=args.runs_dir,
            device=device,
            verbose=True,
            overwrite=args.overwrite,
        )
        update_summary(summary, args.summary)

    print(f"\n全部完成，汇总表：{args.summary}", flush=True)
    if args.summary.exists():
        table = pd.read_csv(args.summary)
        columns = ["name", "test_accuracy", "test_macro_f1", "epochs_run", "train_time_sec"]
        print(table[columns].sort_values("test_accuracy", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
