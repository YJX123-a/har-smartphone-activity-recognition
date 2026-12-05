"""公共工具：数据读取、特征分组与绘图风格。

数据来自 Kaggle 版本（uciml/human-activity-recognition-with-smartphones）::

    data/raw/train.csv   7352 行，561 个特征 + subject + Activity
    data/raw/test.csv    2947 行，同上

若使用 UCI 官方压缩包，可用 `load_from_uci` 读取原始目录结构。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ACTIVITY_EN = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]
ACTIVITY_CN = ["行走", "上楼", "下楼", "坐姿", "站立", "躺卧"]
LABEL_MAP = {name: i for i, name in enumerate(ACTIVITY_EN)}


def find_dataset_root(raw_dir: str | Path) -> Path:
    """定位数据目录（含 train.csv / test.csv，或 UCI 的 features.txt）。"""
    raw_dir = Path(raw_dir)
    if (raw_dir / "train.csv").exists():
        return raw_dir
    for p in raw_dir.rglob("train.csv"):
        return p.parent
    for p in raw_dir.rglob("features.txt"):
        return p.parent
    raise FileNotFoundError(f"未在 {raw_dir} 下找到 train.csv，请先下载 UCI HAR 数据集")


def load_csv(root: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """读取 Kaggle 版 CSV，返回 (X, y, subject, 特征名)。

    y 为 0~5 的整数标签。
    """
    df = pd.read_csv(root / f"{split}.csv")
    y = df["Activity"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    subject = df["subject"].to_numpy(dtype=np.int64)
    feature_cols = [c for c in df.columns if c not in ("subject", "Activity")]
    X = df[feature_cols].to_numpy(dtype=np.float32)
    assert X.shape[1] == 561, f"特征维数应为 561，实际 {X.shape[1]}"
    return X, y, subject, feature_cols


def load_from_uci(root: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """读取 UCI 官方目录结构（features.txt + X/y/subject_*.txt）。"""
    names = []
    for line in (root / "features.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            names.append(line.split(maxsplit=1)[1])
    base = root / split
    X = np.loadtxt(base / f"X_{split}.txt", dtype=np.float32)
    y = np.loadtxt(base / f"y_{split}.txt", dtype=np.int64) - 1
    subject = np.loadtxt(base / f"subject_{split}.txt", dtype=np.int64)
    return X, y, subject, names


def feature_groups(names: List[str]) -> Dict[str, List[int]]:
    """按传感器来源与域对 561 维特征分组。

    - Acc / Gyro：加速度计与陀螺仪来源（含由其派生的 Jerk、Mag 特征）
    - time / freq：时域（t 前缀）与频域（f 前缀）
    """
    acc = [i for i, n in enumerate(names) if "Acc" in n]
    gyro = [i for i, n in enumerate(names) if "Gyro" in n and "Acc" not in n]
    # 少量 angle(X/Y/Z,gravityMean) 特征不含 Acc/Gyro 关键字，归入加速度计（重力方向）
    covered = set(acc) | set(gyro)
    acc = sorted(acc + [i for i in range(len(names)) if i not in covered])
    time_domain = [i for i, n in enumerate(names) if n.strip().lower().startswith("t")]
    freq_domain = [i for i, n in enumerate(names) if n.strip().lower().startswith("f")]
    assert len(acc) + len(gyro) == len(names), "特征未被完整划分"
    return {"acc": acc, "gyro": gyro, "time": time_domain, "freq": freq_domain}


def setup_style() -> None:
    """统一绘图风格（中文字体 + 论文配色）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


COLORS = ["#2E5C8A", "#C0504D", "#4F81BD", "#9BBB59", "#8064A2", "#F79646"]
