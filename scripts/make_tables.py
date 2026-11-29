#!/usr/bin/env python3
"""生成 LaTeX 表格（booktabs 格式），供实验报告直接 \\input。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
TABLE_DIR = RESULTS / "tables"
RUNS_DIR = RESULTS / "runs"

MLP_LABELS = {
    "mlp_h128": "128",
    "mlp_h256": "256",
    "mlp_h512": "512",
    "mlp_h512_256": "512-256（基线）",
    "mlp_h1024_512": "1024-512",
    "mlp_h256_128_64": "256-128-64",
    "mlp_d0": "Dropout 0",
    "mlp_d05": "Dropout 0.5",
    "mlp_lr1e-4": "lr 1e-4",
    "mlp_lr5e-4": "lr 5e-4",
    "mlp_lr5e-3": "lr 5e-3",
    "mlp_bs64": "batch 64",
    "mlp_bs256": "batch 256",
    "mlp_tanh": "Tanh 激活",
    "mlp_bn": "+BatchNorm",
    "mlp_init_xavier": "Xavier 初始化",
    "mlp_init_kaiming": "Kaiming 初始化",
    "mlp_init_orthogonal": "正交初始化",
    "mlp_init_gaussian": "高斯初始化",
    "mlp_init_zeros": "全零初始化",
    "mlp_fixed20": "固定 20 轮",
    "mlp_wd1e-4": "权重衰减 1e-4",
    "mlp_aug": "数据增强",
    "mlp_bn_aug": "BN + 数据增强",
}

CNN_LABELS = {
    "cnn_base": "基础 CNN",
    "cnn_bn": "+BN",
    "cnn_drop": "+Dropout",
    "cnn_bn_drop": "+BN+Dropout（基线）",
    "cnn_w16": "宽度 16",
    "cnn_w64": "宽度 64",
    "cnn_lr5e-4": "lr 5e-4",
    "cnn_lr3e-3": "lr 3e-3",
    "cnn_aug": "+数据增强",
    "cnn_aug_long": "+增强（20 轮）",
    "cnn_fixed15": "固定 15 轮",
    "cnn_wd1e-4": "权重衰减 1e-4",
}

MODEL_LABELS = {
    "final_linear": "逻辑回归（基线）",
    "final_mlp": "MLP",
    "final_cnn": "CNN",
}


def load_summary() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "summary" / "runs.csv")


def row_by_name(df: pd.DataFrame, name: str) -> pd.Series:
    return df[df["name"] == name].iloc[0]


def fmt_pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}\\%"


def fmt_int(value) -> str:
    return f"{int(value):,}"


def write_tex(name: str, content: str) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / name
    path.write_text(content, encoding="utf-8")
    print(f"写入 {path}")


def table_final(df: pd.DataFrame) -> None:
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"模型 & 参数量 & 训练轮数 & 训练时间/s & 验证准确率 & 测试准确率 & 宏平均 F1 \\",
        r"\midrule",
    ]
    for name in ["final_linear", "final_mlp", "final_cnn"]:
        row = row_by_name(df, name)
        lines.append(
            f"{MODEL_LABELS[name]} & {fmt_int(row['params'])} & {int(row['epochs_run'])} & "
            f"{row['train_time_sec']:.1f} & {fmt_pct(row['best_val_accuracy'])} & "
            f"{fmt_pct(row['test_accuracy'])} & {fmt_pct(row['test_macro_f1'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tex("table_final.tex", "\n".join(lines))


def table_mlp(df: pd.DataFrame) -> None:
    names = [
        "mlp_h128",
        "mlp_h256",
        "mlp_h512",
        "mlp_h512_256",
        "mlp_h1024_512",
        "mlp_h256_128_64",
        "mlp_d0",
        "mlp_d05",
        "mlp_lr1e-4",
        "mlp_lr5e-4",
        "mlp_lr5e-3",
        "mlp_bs64",
        "mlp_bs256",
        "mlp_tanh",
        "mlp_bn",
        "mlp_init_xavier",
        "mlp_init_kaiming",
        "mlp_init_orthogonal",
        "mlp_init_gaussian",
        "mlp_init_zeros",
        "mlp_fixed20",
        "mlp_wd1e-4",
        "mlp_aug",
        "mlp_bn_aug",
    ]
    lines = [
        r"\begin{longtable}{lrrrrrr}",
        r"\caption{MLP 超参数对比实验结果}\label{tab:mlp-search}\\",
        r"\toprule",
        r"实验设置 & 参数量 & 实际轮数 & 最佳轮次 & 验证准确率 & 测试准确率 & 宏平均 F1 \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"实验设置 & 参数量 & 实际轮数 & 最佳轮次 & 验证准确率 & 测试准确率 & 宏平均 F1 \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for name in names:
        row = row_by_name(df, name)
        lines.append(
            f"{MLP_LABELS.get(name, name)} & {fmt_int(row['params'])} & "
            f"{int(row['epochs_run'])} & {int(row['best_epoch'])} & "
            f"{fmt_pct(row['best_val_accuracy'])} & {fmt_pct(row['test_accuracy'])} & "
            f"{fmt_pct(row['test_macro_f1'])} \\\\"
        )
    lines.append(r"\end{longtable}")
    write_tex("table_mlp_search.tex", "\n".join(lines))


def table_cnn(df: pd.DataFrame) -> None:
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
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"实验设置 & 参数量 & 实际轮数 & 最佳轮次 & 验证准确率 & 测试准确率 & 宏平均 F1 \\",
        r"\midrule",
    ]
    for name in names:
        row = row_by_name(df, name)
        lines.append(
            f"{CNN_LABELS.get(name, name)} & {fmt_int(row['params'])} & "
            f"{int(row['epochs_run'])} & {int(row['best_epoch'])} & "
            f"{fmt_pct(row['best_val_accuracy'])} & {fmt_pct(row['test_accuracy'])} & "
            f"{fmt_pct(row['test_macro_f1'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tex("table_cnn_search.tex", "\n".join(lines))


def table_per_class() -> None:
    for run_name, label, filename in [
        ("final_mlp", "MLP", "table_per_class_mlp.tex"),
        ("final_cnn", "CNN", "table_per_class_cnn.tex"),
    ]:
        path = RUNS_DIR / run_name / "metrics.json"
        if not path.exists():
            print(f"[跳过] 缺少 {path}")
            continue
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        lines = [
            r"\begin{tabular}{crrrr}",
            r"\toprule",
            r"类别 & Precision & Recall & F1-score & 样本数 \\",
            r"\midrule",
        ]
        for item in payload["test"]["per_class"]:
            lines.append(
                f"{item['class']} & {fmt_pct(item['precision'])} & "
                f"{fmt_pct(item['recall'])} & {fmt_pct(item['f1'])} & {item['support']} \\\\"
            )
        lines += [
            r"\midrule",
            f"宏平均 & {fmt_pct(payload['test']['macro_precision'])} & "
            f"{fmt_pct(payload['test']['macro_recall'])} & "
            f"{fmt_pct(payload['test']['macro_f1'])} & 10000 \\\\",
            r"\bottomrule",
            r"\end{tabular}",
        ]
        write_tex(filename, "\n".join(lines))


def table_robustness() -> None:
    path = RESULTS / "robustness" / "perturbations.csv"
    if not path.exists():
        print(f"[跳过] 缺少 {path}")
        return
    df = pd.read_csv(path)
    models = list(dict.fromkeys(df["model"]))
    df["condition"] = df.apply(
        lambda r: f"{r['perturbation']}（{r['severity']:g}）", axis=1
    )
    conditions = list(dict.fromkeys(df["condition"]))
    header = "扰动条件 & " + " & ".join(models) + r" \\"
    lines = [
        r"\begin{longtable}{l" + "r" * len(models) + "}",
        r"\caption{不同扰动下的测试准确率}\label{tab:robustness}\\",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for condition in conditions:
        subset = df[df["condition"] == condition]
        values = [
            fmt_pct(subset[subset["model"] == model]["accuracy"].iloc[0]) for model in models
        ]
        lines.append(f"{condition} & " + " & ".join(values) + r" \\")
    lines.append(r"\end{longtable}")
    write_tex("table_robustness.tex", "\n".join(lines))


def table_external() -> None:
    path = RESULTS / "robustness" / "external.csv"
    if not path.exists():
        print(f"[跳过] 缺少 {path}")
        return
    df = pd.read_csv(path)
    datasets = list(dict.fromkeys(df["dataset"]))
    models = list(dict.fromkeys(df["model"]))
    lines = [
        r"\begin{tabular}{l" + "r" * len(models) + "}",
        r"\toprule",
        "数据集 & " + " & ".join(models) + r" \\",
        r"\midrule",
    ]
    for dataset in datasets:
        subset = df[df["dataset"] == dataset]
        values = [
            fmt_pct(subset[subset["model"] == model]["accuracy"].iloc[0]) for model in models
        ]
        n = int(subset["n_samples"].iloc[0])
        lines.append(f"{dataset}（{n} 张） & " + " & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tex("table_external.tex", "\n".join(lines))


def table_font_by_style() -> None:
    path = RESULTS / "robustness" / "font_by_style.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    fonts = list(dict.fromkeys(df["font"]))
    models = list(dict.fromkeys(df["model"]))
    lines = [
        r"\begin{tabular}{l" + "r" * len(models) + "}",
        r"\toprule",
        "字体风格 & " + " & ".join(models) + r" \\",
        r"\midrule",
    ]
    for font in fonts:
        subset = df[df["font"] == font]
        values = [
            fmt_pct(subset[subset["model"] == model]["accuracy"].iloc[0]) for model in models
        ]
        lines.append(f"{font} & " + " & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tex("table_font_by_style.tex", "\n".join(lines))


def main() -> None:
    df = load_summary()
    table_final(df)
    table_mlp(df)
    table_cnn(df)
    table_per_class()
    table_robustness()
    table_external()
    table_font_by_style()


if __name__ == "__main__":
    main()
