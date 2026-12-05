"""生成论文全部插图（保存到 figures/）。

运行::

    python src/figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (  # noqa: E402
    ACTIVITY_CN,
    COLORS,
    find_dataset_root,
    load_csv,
    setup_style,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
FIG = ROOT / "figures"
RESULTS = ROOT / "results"

setup_style()
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    root = find_dataset_root(DATA_RAW)
    Xtr, ytr, _, names = load_csv(root, "train")
    Xte, yte, _, _ = load_csv(root, "test")
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))

    # 1. 类别分布
    tr_cnt = np.bincount(ytr, minlength=6)
    te_cnt = np.bincount(yte, minlength=6)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(6)
    ax.bar(x - 0.2, tr_cnt, 0.38, label="训练集", color=COLORS[0])
    ax.bar(x + 0.2, te_cnt, 0.38, label="测试集", color=COLORS[1])
    for i, (a, b) in enumerate(zip(tr_cnt, te_cnt)):
        ax.text(i - 0.2, a + 30, str(a), ha="center", fontsize=8)
        ax.text(i + 0.2, b + 30, str(b), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(ACTIVITY_CN)
    ax.set_ylabel("样本数")
    ax.set_title("六类活动的样本分布")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.savefig(FIG / "fig01_class_distribution.png")
    plt.close(fig)

    # 2. 判别力最强的 30 个特征在六类活动上的标准化响应
    from sklearn.preprocessing import StandardScaler as _SS

    f_stat_all, _ = f_classif(Xtr, ytr)
    sel30 = np.argsort(np.nan_to_num(f_stat_all))[::-1][:30]
    z = _SS().fit_transform(Xtr)
    class_means = np.vstack([z[ytr == c][:, sel30].mean(axis=0) for c in range(6)])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(class_means, aspect="auto", cmap="RdBu_r", vmin=-1.6, vmax=1.6)
    ax.set_yticks(range(6))
    ax.set_yticklabels(ACTIVITY_CN, fontsize=8)
    ax.set_xticks(range(30))
    ax.set_xticklabels([names[i][:14] for i in sel30], rotation=60,
                       ha="right", fontsize=6.5)
    ax.set_title("判别力最强的 30 个特征在六类活动上的标准化均值")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="z 分数")
    fig.subplots_adjust(bottom=0.40)
    fig.savefig(FIG / "fig02_feature_class_profile.png")
    plt.close(fig)

    # 3. 最具判别力的 6 个特征箱线图
    f_stat, _ = f_classif(Xtr, ytr)
    top6 = np.argsort(np.nan_to_num(f_stat))[::-1][:6]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5))
    for k, (ax, fi) in enumerate(zip(axes.ravel(), top6)):
        data = [Xtr[ytr == c, fi] for c in range(1, 7)]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6,
                        medianprops={"color": "black", "lw": 1})
        for patch, c in zip(bp["boxes"], COLORS):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        ax.set_xticks(range(1, 7))
        ax.set_xticklabels(ACTIVITY_CN, fontsize=7.5)
        ax.set_title(names[fi][:34], fontsize=8.5)
        ax.tick_params(labelsize=7)
    fig.suptitle("判别力最强的 6 个特征在六类活动上的分布", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "fig03_top_feature_boxplots.png")
    plt.close(fig)

    # 4. 特征相关性热力图
    corr = np.corrcoef(Xtr.T)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title("561 维特征的相关系数矩阵")
    ax.set_xlabel("特征序号")
    ax.set_ylabel("特征序号")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.savefig(FIG / "fig04_correlation_heatmap.png")
    plt.close(fig)

    # 5. PCA 累计方差
    cum = np.array(metrics["pca"]["explained_variance_ratio_cum"])
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(np.arange(1, len(cum) + 1), cum * 100, color=COLORS[0], lw=1.8)
    for frac, color in ((0.9, COLORS[1]), (0.95, COLORS[3]), (0.99, COLORS[4])):
        k = int(np.searchsorted(cum, frac) + 1)
        ax.axhline(frac * 100, color=color, ls=":", lw=1)
        ax.scatter([k], [cum[k - 1] * 100], color=color, zorder=5, s=30)
        ax.annotate(f"{int(frac*100)}% → {k} 维", (k, cum[k - 1] * 100),
                    textcoords="offset points", xytext=(8, -12), fontsize=8, color=color)
    ax.set_xlabel("主成分个数")
    ax.set_ylabel("累计解释方差 / %")
    ax.set_title("主成分分析的累计解释方差")
    ax.set_ylim(40, 102)
    fig.savefig(FIG / "fig05_pca_variance.png")
    plt.close(fig)

    # 6. t-SNE 可视化
    rng = np.random.default_rng(42)
    sub = rng.choice(len(Xtr), size=min(3000, len(Xtr)), replace=False)
    Xs = StandardScaler().fit_transform(Xtr[sub])
    Z = PCA(n_components=50, random_state=42).fit_transform(Xs)
    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(Z)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for k in range(6):
        m = ytr[sub] == k + 1
        ax.scatter(emb[m, 0], emb[m, 1], s=7, alpha=0.7,
                   color=COLORS[k], label=ACTIVITY_CN[k])
    ax.set_title("t-SNE 二维嵌入（3000 个样本）")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, markerscale=2, fontsize=8, loc="best")
    fig.savefig(FIG / "fig06_tsne.png")
    plt.close(fig)

    # 7. 模型对比
    models = [d["model"] for d in metrics["main"]]
    accs = [d["accuracy"] for d in metrics["main"]]
    f1s = [d["f1_macro"] for d in metrics["main"]]
    if "mlp" in metrics:
        models.append("多层感知机")
        accs.append(metrics["mlp"]["accuracy"])
        f1s.append(metrics["mlp"]["f1_macro"])
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(models))
    ax.bar(x - 0.2, accs, 0.38, label="准确率", color=COLORS[0])
    ax.bar(x + 0.2, f1s, 0.38, label="宏平均 F1", color=COLORS[3])
    for i, (a, b) in enumerate(zip(accs, f1s)):
        ax.text(i - 0.2, a + 0.004, f"{a*100:.2f}", ha="center", fontsize=7.5)
        ax.text(i + 0.2, b + 0.004, f"{b*100:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.5)
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("指标值")
    ax.set_title("不同模型在官方测试集上的表现")
    ax.legend(frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), fontsize=9)
    fig.savefig(FIG / "fig07_model_comparison.png")
    plt.close(fig)

    # 8. 模态消融
    mods = ["仅加速度(Acc)", "仅陀螺仪(Gyro)", "融合(Acc+Gyro)"]
    labels_mod = ["加速度", "陀螺仪", "融合"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for j, model_name in enumerate(["支持向量机", "随机森林"]):
        vals = [next(d["accuracy"] for d in metrics["modality"]
                     if d["modality"] == m and d["model"] == model_name) for m in mods]
        ax.bar(np.arange(3) + (j - 0.5) * 0.36, vals, 0.34,
               label=model_name, color=COLORS[j * 2])
        for i, v in enumerate(vals):
            ax.text(i + (j - 0.5) * 0.36, v + 0.005, f"{v*100:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels_mod)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("准确率")
    ax.set_title("不同传感器模态的识别性能")
    ax.legend(frameon=False)
    fig.savefig(FIG / "fig08_modality.png")
    plt.close(fig)

    # 9. 混淆矩阵（最优模型）
    use_mlp = "mlp" in metrics and metrics["mlp"]["accuracy"] > max(
        d["accuracy"] for d in metrics["main"])
    cm = np.array(metrics["mlp"]["confusion"] if use_mlp else metrics["confusion"], dtype=float)
    title_model = "多层感知机" if use_mlp else metrics["best_model"]
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=8.5,
                    color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(6))
    ax.set_xticklabels(ACTIVITY_CN, fontsize=8, rotation=30)
    ax.set_yticks(range(6))
    ax.set_yticklabels(ACTIVITY_CN, fontsize=8)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(f"混淆矩阵（{title_model}）")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.savefig(FIG / "fig09_confusion_matrix.png")
    plt.close(fig)

    # 10. 特征重要性
    top = metrics["top_features"][:20]
    labels = [d["name"] for d in top][::-1]
    vals = [d["importance"] for d in top][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.barh(range(len(vals)), vals, color=COLORS[0], alpha=0.85)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("基尼重要性")
    ax.set_title("随机森林特征重要性前 20 位")
    fig.savefig(FIG / "fig10_feature_importance.png")
    plt.close(fig)

    # 11. LOSO 逐受试者准确率
    ps = metrics["subjectwise"]["loso_rf"]["per_subject"]
    acc_s = np.array([d["accuracy"] for d in ps])
    order = np.argsort(acc_s)
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.bar(range(len(ps)), acc_s[order] * 100, color=COLORS[0], alpha=0.85)
    ax.axhline(acc_s.mean() * 100, color=COLORS[1], ls="--", lw=1.2,
               label=f"平均 {acc_s.mean()*100:.2f}%")
    ax.axhline(max(d["accuracy"] for d in metrics["main"]) * 100,
               color=COLORS[3], ls=":", lw=1.2, label="官方随机划分最优模型")
    ax.set_xlabel("受试者（按准确率排序）")
    ax.set_ylabel("准确率 / %")
    ax.set_ylim(60, 102)
    ax.set_title("留一受试者交叉验证中各受试者的识别准确率")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    fig.subplots_adjust(bottom=0.30)
    fig.savefig(FIG / "fig11_loso_subjects.png")
    plt.close(fig)

    # 12. 特征子集效率
    subs = metrics["subsets"]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    xs = [d["n_features"] for d in subs]
    ys = [d["accuracy"] * 100 for d in subs]
    ax.plot(xs, ys, "o-", color=COLORS[0], lw=1.6, ms=6)
    offsets = {"PCA-95%": (-8, 10), "Top-100 重要性": (8, -14),
               "Top-200 重要性": (2, 10), "全量 561 维": (-10, 12),
               "Top-50 重要性": (8, -12), "Top-20 重要性": (8, 8)}
    for d in subs:
        dx, dy = offsets.get(d["subset"], (6, 6))
        ha = "right" if dx < 0 else "left"
        ax.annotate(d["subset"], (d["n_features"], d["accuracy"] * 100),
                    textcoords="offset points", xytext=(dx, dy),
                    fontsize=7.5, ha=ha)
    ax.set_xlabel("特征维数")
    ax.set_ylabel("准确率 / %")
    ax.set_title("特征维数与识别准确率的关系（支持向量机）")
    ax.set_ylim(88, 100)
    fig.savefig(FIG / "fig12_feature_subset.png")
    plt.close(fig)

    # 13. 神经网络训练曲线
    cnn_path = RESULTS / "mlp_metrics.json"
    if cnn_path.exists():
        hist = json.loads(cnn_path.read_text(encoding="utf-8"))["history"]
        ep = [h["epoch"] for h in hist]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        axes[0].plot(ep, [h["train_loss"] for h in hist], label="训练损失", color=COLORS[0])
        axes[0].plot(ep, [h["val_loss"] for h in hist], label="验证损失", color=COLORS[1])
        axes[0].set_xlabel("迭代轮次")
        axes[0].set_ylabel("交叉熵损失")
        axes[0].set_title("损失曲线")
        axes[0].legend(frameon=False, fontsize=8)
        axes[1].plot(ep, [h["train_acc"] * 100 for h in hist], label="训练准确率", color=COLORS[0])
        axes[1].plot(ep, [h["val_acc"] * 100 for h in hist], label="验证准确率", color=COLORS[1])
        axes[1].set_xlabel("迭代轮次")
        axes[1].set_ylabel("准确率 / %")
        axes[1].set_title("准确率曲线")
        axes[1].legend(frameon=False, fontsize=8)
        fig.suptitle("多层感知机的训练过程", y=1.02)
        fig.tight_layout()
        fig.savefig(FIG / "fig13_mlp_training.png")
        plt.close(fig)

    print("[done] figures written to", FIG)


if __name__ == "__main__":
    main()
