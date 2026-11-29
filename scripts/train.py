#!/usr/bin/env python3
"""训练单个模型并评估测试集。

示例：
    python scripts/train.py --model mlp --name my_mlp --hidden-dims 512 256 --dropout 0.2
    python scripts/train.py --model cnn --name my_cnn --use-bn --dropout 0.25 --augment
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mnist_digits.experiment import (
    ExperimentSpec,
    run_experiment,
    select_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 MNIST 分类模型")
    parser.add_argument("--model", choices=["linear", "mlp", "cnn"], default="mlp")
    parser.add_argument("--name", type=str, default=None, help="实验名称（默认自动生成）")

    # 模型结构
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[512, 256])
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--activation", choices=["relu", "tanh", "sigmoid", "gelu"], default="relu")
    parser.add_argument("--use-bn", action="store_true")
    parser.add_argument("--width", type=int, default=32, help="CNN 第一层通道数")
    parser.add_argument(
        "--init",
        choices=[
            "default",
            "xavier_uniform",
            "xavier_normal",
            "kaiming_normal",
            "kaiming_uniform",
            "orthogonal",
            "gaussian",
            "zeros",
        ],
        default="default",
    )

    # 训练
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default="adam")
    parser.add_argument("--scheduler", choices=["none", "cosine"], default="none")
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", help="auto / cpu / mps / cuda")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mnist"))
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.dropout is None:
        args.dropout = 0.2 if args.model == "mlp" else 0.25

    if args.model == "mlp":
        model_kwargs = {
            "hidden_dims": tuple(args.hidden_dims),
            "dropout": args.dropout,
            "activation": args.activation,
            "use_bn": args.use_bn,
        }
    elif args.model == "cnn":
        model_kwargs = {
            "width": args.width,
            "dropout": args.dropout,
            "use_bn": args.use_bn,
        }
    else:
        model_kwargs = {}

    name = args.name
    if name is None:
        name = f"{args.model}_e{args.epochs}_lr{args.lr:g}_bs{args.batch_size}"
        if args.augment:
            name += "_aug"

    spec = ExperimentSpec(
        name=name,
        group="custom",
        model=args.model,
        model_kwargs=model_kwargs,
        train_kwargs={
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "optimizer": args.optimizer,
            "scheduler": args.scheduler,
            "patience": args.patience,
            "seed": args.seed,
            "augment": args.augment,
        },
        init=args.init,
    )

    summary = run_experiment(
        spec,
        data_root=args.data_root,
        runs_dir=args.runs_dir,
        device=select_device(args.device),
        verbose=True,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"结果目录：{args.runs_dir / name}")


if __name__ == "__main__":
    main()
