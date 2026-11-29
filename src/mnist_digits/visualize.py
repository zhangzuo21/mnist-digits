"""实验绘图工具：训练曲线、混淆矩阵、样本与对比图。

统一使用中文字体与配色，输出 PDF（矢量，供报告使用）和 PNG（预览）。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

# 报告配色：黑白灰，便于打印与保持朴素风格
COLORS = {
    "blue": "#1A1A1A",
    "orange": "#6B6B6B",
    "green": "#4D4D4D",
    "red": "#000000",
    "gray": "#8C8C8C",
    "light_gray": "#D9D9D9",
}

_FONT_READY = False


def setup_style() -> None:
    """设置全局绘图风格与中文字体。"""
    global _FONT_READY
    if _FONT_READY:
        return

    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                font_manager.fontManager.addfont(path)
            except Exception:
                pass
            break

    plt.rcParams.update(
        {
            "font.sans-serif": [
                "PingFang SC",
                "Hiragino Sans GB",
                "Heiti SC",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.6,
        }
    )
    _FONT_READY = True


def save_figure(fig, output: str | Path) -> None:
    """同时保存 PDF 与 PNG。"""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    history: list[dict],
    output: str | Path,
    title: str = "",
    best_epoch: int | None = None,
) -> None:
    """训练/验证损失与准确率曲线，标注最佳 epoch。"""
    setup_style()
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_accuracy"] for h in history]
    val_acc = [h["val_accuracy"] for h in history]

    if best_epoch is None:
        best_epoch = min(history, key=lambda h: h["val_loss"])["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    ax.plot(epochs, train_loss, color=COLORS["blue"], label="训练损失")
    ax.plot(epochs, val_loss, color=COLORS["orange"], linestyle="--", label="验证损失")
    ax.axvline(best_epoch, color=COLORS["gray"], linestyle="--", linewidth=1.0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("交叉熵损失")
    ax.set_title("损失曲线")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(epochs, train_acc, color=COLORS["blue"], label="训练准确率")
    ax.plot(epochs, val_acc, color=COLORS["orange"], linestyle="--", label="验证准确率")
    ax.axvline(best_epoch, color=COLORS["gray"], linestyle="--", linewidth=1.0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("准确率")
    ax.set_title("准确率曲线")
    lowest = min(min(train_acc), min(val_acc))
    ax.set_ylim(max(0.0, lowest - 0.02), 1.005)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False)

    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    save_figure(fig, output)


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    output: str | Path,
    title: str = "",
    class_names: list[str] | None = None,
) -> None:
    """混淆矩阵（计数）。"""
    setup_style()
    cm = np.asarray(cm)
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="Greys")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.grid(False)

    threshold = cm.max() * 0.45
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] == 0:
                continue
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[i, j] > threshold else "#1B2631",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("样本数")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output)


def plot_per_class_metrics(
    metrics: dict,
    output: str | Path,
    title: str = "",
) -> None:
    """逐类 Precision / Recall / F1 分组柱状图。"""
    setup_style()
    per_class = metrics["per_class"]
    classes = [str(item["class"]) for item in per_class]
    precision = [item["precision"] for item in per_class]
    recall = [item["recall"] for item in per_class]
    f1 = [item["f1"] for item in per_class]

    x = np.arange(len(classes))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    ax.bar(x - width, precision, width, label="Precision", color=COLORS["blue"])
    ax.bar(x, recall, width, label="Recall", color=COLORS["orange"])
    ax.bar(x + width, f1, width, label="F1-score", color=COLORS["green"])
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_xlabel("数字类别")
    ax.set_ylabel("指标值")
    ax.set_ylim(0.9, 1.002)
    ax.legend(frameon=False, ncol=3, loc="lower left")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output)


def plot_samples(
    images: np.ndarray,
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    output: str | Path,
    title: str = "",
    max_items: int = 16,
    only_errors: bool = False,
) -> None:
    """展示样本及其真实/预测标签；错误样本用深色边框与标题标注。"""
    setup_style()
    indices = np.arange(len(true_labels))
    if only_errors:
        indices = indices[true_labels != pred_labels]
    indices = indices[:max_items]
    cols = 4
    rows = max(1, int(np.ceil(len(indices) / cols)))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.55, rows * 1.65))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")

    for ax, idx in zip(axes, indices):
        ax.imshow(images[idx], cmap="gray")
        correct = true_labels[idx] == pred_labels[idx]
        color = COLORS["green"] if correct else COLORS["red"]
        ax.set_title(
            f"真:{true_labels[idx]} 预:{pred_labels[idx]}",
            fontsize=9,
            color=color,
        )
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(1.2)

    if title:
        fig.suptitle(title, y=1.01)
    fig.tight_layout()
    save_figure(fig, output)


def plot_grouped_bars(
    rows: list[dict],
    group_key: str,
    value_keys: list[str],
    value_labels: list[str],
    output: str | Path,
    title: str = "",
    ylabel: str = "",
    ylim: tuple[float, float] | None = None,
    colors: list[str] | None = None,
) -> None:
    """按某字段分组的多指标柱状图。"""
    setup_style()
    labels = [str(row[group_key]) for row in rows]
    x = np.arange(len(labels))
    n_series = len(value_keys)
    width = 0.8 / n_series
    colors = colors or [COLORS["blue"], COLORS["orange"], COLORS["green"]]

    fig, ax = plt.subplots(figsize=(max(7.2, 0.62 * len(labels) + 2.5), 3.6))
    for i, (key, label) in enumerate(zip(value_keys, value_labels)):
        values = [row[key] for row in rows]
        ax.bar(x + (i - (n_series - 1) / 2) * width, values, width, label=label, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(frameon=False, ncol=n_series, loc="lower right")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, output)


def plot_robustness_curve(
    rows: list[dict],
    output: str | Path,
    title: str = "",
) -> None:
    """鲁棒性曲线：横轴为扰动强度，颜色区分模型。

    rows 中每条记录需包含 model / perturbation / severity / accuracy。
    """
    setup_style()
    models = sorted({row["model"] for row in rows})
    perturbations = sorted({row["perturbation"] for row in rows})
    n = len(perturbations)
    cols = min(3, n)
    rows_n = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.0 * cols, 3.0 * rows_n), squeeze=False)
    palette = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"]]

    for ax, perturbation in zip(axes.ravel(), perturbations):
        for i, model_name in enumerate(models):
            points = sorted(
                [r for r in rows if r["perturbation"] == perturbation and r["model"] == model_name],
                key=lambda r: r["severity"],
            )
            if not points:
                continue
            ax.plot(
                [p["severity"] for p in points],
                [p["accuracy"] for p in points],
                marker="o",
                markersize=4,
                color=palette[i % len(palette)],
                label=model_name,
            )
        ax.set_title(perturbation, fontsize=10)
        ax.set_xlabel("扰动强度")
        ax.set_ylabel("测试准确率")
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8)

    for ax in axes.ravel()[n:]:
        ax.axis("off")
    if title:
        fig.suptitle(title, y=1.01)
    fig.tight_layout()
    save_figure(fig, output)
