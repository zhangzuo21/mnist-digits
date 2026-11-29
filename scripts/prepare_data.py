#!/usr/bin/env python3
"""准备 MNIST 原始数据：从 zip 解压到 data/raw/mnist。

用法：
    python scripts/prepare_data.py --zip data/mnist.zip
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

EXPECTED_FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]


def extract_mnist_zip(zip_path: Path, out_dir: Path) -> None:
    """安全解压 zip 中的 mnist/ 目录（去除顶层 mnist/，忽略 __MACOSX）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            parts = Path(member.filename).parts
            if not parts or parts[0] != "mnist" or member.is_dir():
                continue
            relative = Path(*parts[1:])
            if ".." in relative.parts:
                continue
            target = out_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="准备 MNIST 数据")
    parser.add_argument("--zip", type=Path, default=Path("data/mnist.zip"))
    parser.add_argument("--out", type=Path, default=Path("data/raw/mnist"))
    args = parser.parse_args()

    missing = [name for name in EXPECTED_FILES if not (args.out / name).exists()]
    if not missing:
        print(f"数据已就绪：{args.out}")
        return

    if not args.zip.exists():
        raise FileNotFoundError(
            f"缺少数据文件 {args.out}，且找不到压缩包 {args.zip}。\n"
            "请从课程附件下载 mnist.zip 放到 data/ 下，或修改 --zip 参数。"
        )

    print(f"从 {args.zip} 解压到 {args.out} ...")
    extract_mnist_zip(args.zip, args.out)

    missing = [name for name in EXPECTED_FILES if not (args.out / name).exists()]
    if missing:
        raise RuntimeError(f"解压后仍缺少文件: {missing}")
    print("数据准备完成。")
    for name in EXPECTED_FILES:
        size = (args.out / name).stat().st_size
        print(f"  {name}: {size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
