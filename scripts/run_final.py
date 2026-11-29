#!/usr/bin/env python3
"""根据超参数实验结果，选择验证集最优配置并训练最终对比模型。

选择依据是验证集准确率，测试集不参与模型选择。
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import pandas as pd
import torch

from mnist_digits.experiment import ExperimentSpec, run_experiment, select_device


def parse_hidden_dims(value) -> tuple[int, ...]:
    if isinstance(value, str) and value.strip():
        parsed = ast.literal_eval(value)
        return tuple(int(v) for v in parsed)
    return (512, 256)


def spec_from_row(row: pd.Series, name: str, group: str) -> ExperimentSpec:
    model = str(row["model"])
    if model == "mlp":
        model_kwargs = {
            "hidden_dims": parse_hidden_dims(row["hidden_dims"]),
            "dropout": float(row["dropout"]),
            "activation": str(row["activation"]),
            "use_bn": str(row["use_bn"]).lower() == "true",
        }
    elif model == "cnn":
        model_kwargs = {
            "width": int(row["width"]),
            "dropout": float(row["dropout"]),
            "use_bn": str(row["use_bn"]).lower() == "true",
        }
    else:
        model_kwargs = {}

    train_kwargs = {
        "epochs": int(row["epochs_config"]),
        "batch_size": int(row["batch_size"]),
        "lr": float(row["lr"]),
        "weight_decay": float(row["weight_decay"]),
        "patience": int(row["patience"]),
        "augment": str(row["augment"]).lower() == "true",
        "restore_best": str(row["restore_best"]).lower() == "true"
        if "restore_best" in row and pd.notna(row["restore_best"])
        else True,
        "seed": 42,
    }
    return ExperimentSpec(
        name=name,
        group=group,
        model=model,
        model_kwargs=model_kwargs,
        train_kwargs=train_kwargs,
        init=str(row["init"]),
    )


def build_specs(df: pd.DataFrame) -> list[ExperimentSpec]:
    """按验证集准确率选择配置，返回最终实验列表。"""
    mlp_rows = df[df["model"] == "mlp"]
    cnn_rows = df[df["model"] == "cnn"]
    if mlp_rows.empty or cnn_rows.empty:
        raise SystemExit("汇总表中缺少 MLP 或 CNN 实验结果，请先运行 run_experiments.py")

    best_mlp = mlp_rows.loc[mlp_rows["best_val_accuracy"].idxmax()]
    best_cnn = cnn_rows.loc[cnn_rows["best_val_accuracy"].idxmax()]
    cnn_noaug = cnn_rows[cnn_rows["augment"].astype(str).str.lower() == "false"]
    if cnn_noaug.empty:
        raise SystemExit("缺少未使用数据增强的 CNN 实验")
    best_cnn_noaug = cnn_noaug.loc[cnn_noaug["best_val_accuracy"].idxmax()]

    print("按验证集准确率选择：")
    for label, row in [
        ("MLP", best_mlp),
        ("CNN", best_cnn),
        ("CNN(无增强)", best_cnn_noaug),
    ]:
        print(
            f"  {label:<10s} <- {row['name']:<18s} val={row['best_val_accuracy']:.4f} "
            f"test={row['test_accuracy']:.4f}",
            flush=True,
        )

    return [
        spec_from_row(best_mlp, "final_mlp", "final"),
        spec_from_row(best_cnn, "final_cnn", "final"),
        spec_from_row(best_cnn_noaug, "final_cnn_noaug", "final"),
        ExperimentSpec(
            name="final_linear",
            group="final",
            model="linear",
            model_kwargs={},
            train_kwargs={"epochs": 15, "batch_size": 128, "lr": 1e-3, "patience": 15, "seed": 42},
            init="default",
        ),
    ]


def update_summary(row: dict, path: Path) -> None:
    """把最终实验结果写入汇总 CSV（同名覆盖）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        old = old[old["name"] != row["name"]]
        new_row = pd.concat([old, new_row], ignore_index=True)
    new_row.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练最终对比模型")
    parser.add_argument("--summary", type=Path, default=Path("results/summary/runs.csv"))
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mnist"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    df = pd.read_csv(args.summary)
    final_specs = build_specs(df)

    device = select_device(args.device)
    for spec in final_specs:
        summary = run_experiment(
            spec,
            data_root=args.data_root,
            runs_dir=args.runs_dir,
            device=device,
            verbose=True,
            overwrite=args.overwrite,
        )
        update_summary(summary, args.summary)


if __name__ == "__main__":
    main()
