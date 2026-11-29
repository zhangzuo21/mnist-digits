#!/usr/bin/env python3
"""根据实验结果生成报告所需图表。

用法：
    python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import FuncFormatter

from mnist_digits.data import build_dataloaders
from mnist_digits.evaluate import evaluate_loader, load_checkpoint_model
from mnist_digits.experiment import select_device
from mnist_digits.external_data import generate_font_digits, load_uci_digits
from mnist_digits.visualize import (
    COLORS,
    plot_confusion_matrix,
    plot_per_class_metrics,
    plot_samples,
    plot_training_curves,
    save_figure,
    setup_style,
)

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
FIG_DIR = RESULTS / "figures"
RUNS_DIR = RESULTS / "runs"


def load_summary() -> pd.DataFrame:
    path = RESULTS / "summary" / "runs.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少汇总表 {path}，请先运行实验。")
    return pd.read_csv(path)


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def row_by_name(df: pd.DataFrame, name: str) -> dict:
    match = df[df["name"] == name]
    if match.empty:
        raise KeyError(f"汇总表中找不到实验 {name}")
    return match.iloc[0].to_dict()


def _bar_panel(
    ax,
    labels: list[str],
    rows: list[dict],
    title: str,
    ylim: tuple[float, float],
    highlight: str | None = None,
) -> None:
    x = np.arange(len(labels))
    acc = [row["test_accuracy"] for row in rows]
    f1 = [row["test_macro_f1"] for row in rows]
    width = 0.36
    colors_acc = [
        COLORS["orange"] if label == highlight else COLORS["blue"] for label in labels
    ]
    ax.bar(x - width / 2, acc, width, color=colors_acc, label="准确率")
    ax.bar(x + width / 2, f1, width, color=COLORS["light_gray"], label="宏平均 F1")
    for xi, value in zip(x, acc):
        ax.text(xi - width / 2, value + 0.0015, f"{value:.4f}", ha="center", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.2)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.1f}%"))


def figure_final_curves() -> None:
    for run_name, title, output in [
        ("final_mlp", "MLP 训练过程", "fig_mlp_curves"),
        ("final_cnn", "CNN 训练过程", "fig_cnn_curves"),
    ]:
        history_path = RUNS_DIR / run_name / "history.json"
        metrics_path = RUNS_DIR / run_name / "metrics.json"
        if not history_path.exists():
            print(f"[跳过] 缺少 {history_path}")
            continue
        best_epoch = None
        if metrics_path.exists():
            best_epoch = load_json(metrics_path).get("best_epoch")
        plot_training_curves(
            load_json(history_path), FIG_DIR / output, title, best_epoch=best_epoch
        )


def figure_confusion_and_per_class() -> None:
    for run_name, title, prefix in [
        ("final_mlp", "MLP 混淆矩阵", "mlp"),
        ("final_cnn", "CNN 混淆矩阵", "cnn"),
    ]:
        metrics_path = RUNS_DIR / run_name / "metrics.json"
        if not metrics_path.exists():
            print(f"[跳过] 缺少 {metrics_path}")
            continue
        payload = load_json(metrics_path)
        test = payload["test"]
        plot_confusion_matrix(
            test["confusion_matrix"],
            FIG_DIR / f"fig_{prefix}_confusion",
            title,
        )
        plot_per_class_metrics(test, FIG_DIR / f"fig_{prefix}_per_class", f"{title}（逐类指标）")


def figure_error_samples() -> None:
    device = select_device("cpu")
    bundle = build_dataloaders(batch_size=512)
    for run_name, prefix, title in [
        ("final_mlp", "mlp", "MLP 在测试集上的错误样本"),
        ("final_cnn", "cnn", "CNN 在测试集上的错误样本"),
    ]:
        checkpoint_path = RUNS_DIR / run_name / "checkpoint.pt"
        if not checkpoint_path.exists():
            print(f"[跳过] 缺少 {checkpoint_path}")
            continue
        model, checkpoint = load_checkpoint_model(checkpoint_path, device)
        result = evaluate_loader(
            model,
            bundle.test_loader,
            device,
            checkpoint["mean"],
            checkpoint["std"],
        )
        images = bundle.test_tensors[0].numpy()
        labels = result["labels"].numpy()
        preds = result["probs"].argmax(dim=1).numpy()
        plot_samples(
            images,
            labels,
            preds,
            FIG_DIR / f"fig_{prefix}_errors",
            title,
            max_items=12,
            only_errors=True,
        )


def figure_mlp_search(df: pd.DataFrame) -> None:
    setup_style()
    baseline = "mlp_h512_256"
    panels = [
        (
            "隐藏层结构",
            ["mlp_h128", "mlp_h256", "mlp_h512", "mlp_h512_256", "mlp_h1024_512", "mlp_h256_128_64"],
            ["128", "256", "512", "512-256", "1024-512", "256-128-64"],
            "mlp_h512_256",
        ),
        (
            "Dropout 概率",
            ["mlp_d0", baseline, "mlp_d05"],
            ["0", "0.2", "0.5"],
            baseline,
        ),
        (
            "学习率（Adam）",
            ["mlp_lr1e-4", "mlp_lr5e-4", baseline, "mlp_lr5e-3"],
            ["1e-4", "5e-4", "1e-3", "5e-3"],
            baseline,
        ),
        (
            "Batch size",
            ["mlp_bs64", baseline, "mlp_bs256"],
            ["64", "128", "256"],
            baseline,
        ),
        (
            "激活函数",
            [baseline, "mlp_tanh"],
            ["ReLU", "Tanh"],
            baseline,
        ),
        (
            "初始化方法",
            [
                baseline,
                "mlp_init_xavier",
                "mlp_init_kaiming",
                "mlp_init_orthogonal",
                "mlp_init_gaussian",
            ],
            ["默认", "Xavier", "Kaiming", "正交", "高斯"],
            baseline,
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.4))
    for ax, (title, names, labels, highlight) in zip(axes.ravel(), panels):
        rows = [row_by_name(df, name) for name in names]
        values = [row["test_accuracy"] for row in rows]
        low = min(values)
        high = max(max(row["test_accuracy"], row["test_macro_f1"]) for row in rows)
        _bar_panel(ax, labels, rows, title, (max(0.9, low - 0.01), high + 0.006), highlight)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("MLP 超参数对比（测试集准确率与宏平均 F1）", y=1.00)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.15)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    save_figure(fig, FIG_DIR / "fig_mlp_search")


def figure_cnn_search(df: pd.DataFrame) -> None:
    setup_style()
    names = [
        "cnn_base",
        "cnn_bn",
        "cnn_drop",
        "cnn_bn_drop",
        "cnn_w16",
        "cnn_w64",
        "cnn_lr5e-4",
        "cnn_lr3e-3",
        "cnn_aug",
        "cnn_aug_long",
        "cnn_fixed15",
        "cnn_wd1e-4",
    ]
    labels = [
        "基础",
        "+BN",
        "+Dropout",
        "+BN+Dropout",
        "宽度16",
        "宽度64",
        "lr=5e-4",
        "lr=3e-3",
        "+数据增强",
        "+增强(20轮)",
        "固定15轮",
        "权重衰减",
    ]
    rows = [row_by_name(df, name) for name in names]
    values = [row["test_accuracy"] for row in rows]
    low = min(values)
    high = max(max(row["test_accuracy"], row["test_macro_f1"]) for row in rows)

    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    _bar_panel(
        ax,
        labels,
        rows,
        "CNN 结构与训练策略对比",
        (max(0.9, low - 0.015), high + 0.004),
        None,
    )
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    save_figure(fig, FIG_DIR / "fig_cnn_search")


def figure_model_comparison(df: pd.DataFrame) -> None:
    setup_style()
    names = ["final_linear", "final_mlp", "final_cnn"]
    labels = ["逻辑回归", "MLP", "CNN"]
    rows = [row_by_name(df, name) for name in names]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    x = np.arange(len(labels))
    width = 0.34
    ax = axes[0]
    ax.bar(x - width / 2, [r["test_accuracy"] for r in rows], width, color=COLORS["blue"], label="准确率")
    ax.bar(x + width / 2, [r["test_macro_f1"] for r in rows], width, color=COLORS["orange"], label="宏平均 F1")
    for xi, row in zip(x, rows):
        ax.text(xi - width / 2, row["test_accuracy"] + 0.004, f"{row['test_accuracy']:.4f}", ha="center", fontsize=8)
        ax.text(xi + width / 2, row["test_macro_f1"] + 0.004, f"{row['test_macro_f1']:.4f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.85, 1.01)
    ax.set_ylabel("指标值")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.set_title("测试集指标")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    ax = axes[1]
    params = [r["params"] / 1000 for r in rows]
    bars = ax.bar(x, params, color=[COLORS["gray"], COLORS["blue"], COLORS["orange"]])
    for bar, value in zip(bars, params):
        ax.text(bar.get_x() + bar.get_width() / 2, value * 1.02, f"{value:.0f}K", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("参数量（千）")
    ax.set_title("模型规模")
    ax.grid(axis="x", visible=False)

    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig_model_compare")


def figure_robustness() -> None:
    path = RESULTS / "robustness" / "perturbations.csv"
    if not path.exists():
        print(f"[跳过] 缺少 {path}")
        return
    df = pd.read_csv(path)
    setup_style()

    selected = ["旋转", "缩放", "平移", "高斯噪声", "高斯模糊"]
    models = list(dict.fromkeys(df["model"]))
    palette = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"]]
    linestyles = ["-", "--", ":"]
    markers = ["o", "s", "^"]

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.0))
    for ax, perturbation in zip(axes.ravel(), selected):
        subset = df[df["perturbation"] == perturbation]
        for i, model_name in enumerate(models):
            points = subset[subset["model"] == model_name].sort_values("severity")
            ax.plot(
                points["severity"],
                points["accuracy"],
                marker=markers[i % len(markers)],
                markersize=4,
                linestyle=linestyles[i % len(linestyles)],
                color=palette[i % len(palette)],
                label=model_name,
            )
        ax.set_title(perturbation, fontsize=10)
        ax.set_xlabel("扰动强度")
        ax.set_ylabel("测试准确率")
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))

    # 第 6 个子图：笔画形态与组合扰动（柱状图）
    ax = axes.ravel()[-1]
    extra_names = ["笔画变粗", "笔画变细", "旋转+噪声"]
    extra = df[df["perturbation"].isin(extra_names)].copy()
    extra["condition"] = extra.apply(
        lambda r: f"{r['perturbation']}\n强度{int(r['severity'])}"
        if r["perturbation"] != "旋转+噪声"
        else r["perturbation"],
        axis=1,
    )
    conditions = list(dict.fromkeys(extra["condition"]))
    x = np.arange(len(conditions))
    width = 0.8 / max(1, len(models))
    for i, model_name in enumerate(models):
        values = [
            extra[(extra["condition"] == c) & (extra["model"] == model_name)]["accuracy"].mean()
            for c in conditions
        ]
        ax.bar(
            x + (i - (len(models) - 1) / 2) * width,
            values,
            width,
            color=palette[i % len(palette)],
            label=model_name,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=7.2)
    ax.set_ylim(0, 1.02)
    ax.set_title("笔画形态与组合扰动", fontsize=10)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))

    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("不同扰动下的测试准确率", y=1.00)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig_robustness")


def figure_external() -> None:
    path = RESULTS / "robustness" / "external.csv"
    if not path.exists():
        print(f"[跳过] 缺少 {path}")
        return
    df = pd.read_csv(path)
    setup_style()
    datasets = list(dict.fromkeys(df["dataset"]))
    models = list(dict.fromkeys(df["model"]))
    palette = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"]]

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    x = np.arange(len(datasets))
    width = 0.8 / max(1, len(models))
    for i, model_name in enumerate(models):
        values = [
            df[(df["dataset"] == d) & (df["model"] == model_name)]["accuracy"].iloc[0]
            for d in datasets
        ]
        bars = ax.bar(
            x + (i - (len(models) - 1) / 2) * width,
            values,
            width,
            color=palette[i % len(palette)],
            label=model_name,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value * 100:.1f}",
                ha="center",
                fontsize=7.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("准确率")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.set_title("分布内与分布外数据上的准确率")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig_external")


def figure_external_samples() -> None:
    setup_style()

    font_images, font_labels, font_names = generate_font_digits()
    if font_images.numel() > 0:
        fonts = sorted(set(font_names))
        fig, axes = plt.subplots(len(fonts), 10, figsize=(10.5, 1.35 * len(fonts)))
        axes = np.atleast_2d(axes)
        for row, font_name in enumerate(fonts):
            for digit in range(10):
                indices = [
                    i
                    for i, (name, label) in enumerate(zip(font_names, font_labels.tolist()))
                    if name == font_name and label == digit
                ]
                index = indices[0]
                ax = axes[row, digit]
                ax.imshow(font_images[index].numpy(), cmap="gray")
                ax.set_xticks([])
                ax.set_yticks([])
                if digit == 0:
                    ax.set_ylabel(font_name, fontsize=9, rotation=0, ha="right", va="center")
        fig.suptitle("手写风格字体渲染的 0–9 样本", y=1.0)
        fig.tight_layout()
        save_figure(fig, FIG_DIR / "fig_font_samples")

    uci_images, uci_labels = load_uci_digits()
    fig, axes = plt.subplots(2, 10, figsize=(10.5, 2.8))
    for row in range(2):
        for digit in range(10):
            indices = (uci_labels == digit).nonzero(as_tuple=True)[0]
            index = indices[row % len(indices)]
            ax = axes[row, digit]
            ax.imshow(uci_images[index].numpy(), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(str(digit), fontsize=8)
    fig.suptitle("UCI 手写数字（8×8 上采样并居中）样本", y=1.0)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig_uci_samples")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_summary()
    figure_final_curves()
    figure_confusion_and_per_class()
    figure_error_samples()
    figure_mlp_search(df)
    figure_cnn_search(df)
    figure_model_comparison(df)
    figure_robustness()
    figure_external()
    figure_external_samples()
    print(f"图表已保存到 {FIG_DIR}")


if __name__ == "__main__":
    main()
