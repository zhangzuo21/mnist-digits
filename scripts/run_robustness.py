#!/usr/bin/env python3
"""评估模型在扰动数据与外部数据上的鲁棒性。

用法：
    python scripts/run_robustness.py \
        --models final_mlp final_cnn final_cnn_noaug \
        --labels MLP CNN CNN+增强
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from mnist_digits.data import build_dataloaders
from mnist_digits.evaluate import (
    classification_metrics,
    load_checkpoint_model,
    predict_tensors,
)
from mnist_digits.experiment import select_device
from mnist_digits.external_data import generate_font_digits, load_uci_digits
from mnist_digits.robustness import build_perturbation_suite, evaluate_perturbations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="鲁棒性评估")
    parser.add_argument("--models", nargs="+", default=["final_mlp", "final_cnn", "final_cnn_noaug"])
    parser.add_argument("--labels", nargs="+", default=None, help="图表中显示的模型名称")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mnist"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/robustness"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--skip-perturbations", action="store_true")
    parser.add_argument("--skip-external", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)

    if args.labels is None:
        labels = args.models
    else:
        if len(args.labels) != len(args.models):
            raise SystemExit("--labels 数量必须与 --models 一致")
        labels = args.labels

    models: dict[str, torch.nn.Module] = {}
    checkpoints: dict[str, dict] = {}
    for run_name, label in zip(args.models, labels):
        checkpoint_path = args.runs_dir / run_name / "checkpoint.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"找不到检查点：{checkpoint_path}")
        model, checkpoint = load_checkpoint_model(checkpoint_path, device)
        models[label] = model
        checkpoints[label] = checkpoint
        print(f"加载 {label} <- {checkpoint_path}", flush=True)

    bundle = build_dataloaders(root=args.data_root, batch_size=512)
    test_images, test_labels = bundle.test_tensors
    mean, std = bundle.mean, bundle.std

    if not args.skip_perturbations:
        print("\n=== 扰动鲁棒性 ===", flush=True)
        suite = build_perturbation_suite()
        rows = evaluate_perturbations(models, test_images, test_labels, device, mean, std, suite)
        pd.DataFrame(rows).to_csv(args.out_dir / "perturbations.csv", index=False)
        print(f"已保存 {args.out_dir / 'perturbations.csv'}", flush=True)

    if not args.skip_external:
        print("\n=== 外部数据 ===", flush=True)
        external_rows: list[dict] = []

        def add_rows(dataset_name: str, images: torch.Tensor, labels_tensor: torch.Tensor):
            for model_label, model in models.items():
                result = predict_tensors(model, images, labels_tensor, device, mean, std)
                metrics = classification_metrics(
                    result["labels"], result["probs"].argmax(dim=1)
                )
                external_rows.append(
                    {
                        "dataset": dataset_name,
                        "model": model_label,
                        "n_samples": int(labels_tensor.numel()),
                        "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_f1"],
                    }
                )
                print(
                    f"{dataset_name:<18s} | {model_label:<10s} | "
                    f"acc {metrics['accuracy']:.4f} | F1 {metrics['macro_f1']:.4f}",
                    flush=True,
                )

        add_rows("MNIST 测试集", test_images, test_labels)

        uci_images, uci_labels = load_uci_digits()
        add_rows("UCI 手写数字", uci_images, uci_labels)

        font_images, font_labels, font_names = generate_font_digits()
        if font_images.numel() == 0:
            print("未找到手写风格字体，跳过字体渲染数据。", flush=True)
        else:
            add_rows("手写风格字体", font_images, font_labels)

            # 逐字体统计，便于分析模型对书写风格的敏感度
            font_rows = []
            for font_name in sorted(set(font_names)):
                mask = torch.tensor([name == font_name for name in font_names])
                if mask.sum() == 0:
                    continue
                for model_label, model in models.items():
                    result = predict_tensors(
                        model, font_images[mask], font_labels[mask], device, mean, std
                    )
                    metrics = classification_metrics(
                        result["labels"], result["probs"].argmax(dim=1)
                    )
                    font_rows.append(
                        {
                            "font": font_name,
                            "model": model_label,
                            "n_samples": int(mask.sum()),
                            "accuracy": metrics["accuracy"],
                        }
                    )
            pd.DataFrame(font_rows).to_csv(args.out_dir / "font_by_style.csv", index=False)

        pd.DataFrame(external_rows).to_csv(args.out_dir / "external.csv", index=False)
        print(f"已保存 {args.out_dir / 'external.csv'}", flush=True)

    with open(args.out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "models": args.models,
                "labels": labels,
                "device": str(device),
                "checkpoints": {
                    label: checkpoints[label].get("model_kwargs", {}) for label in labels
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    main()
