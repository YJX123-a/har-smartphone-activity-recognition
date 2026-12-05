"""主实验脚本：模型对比、模态消融、特征子集、受试者独立评估。

运行::

    python src/experiments.py

输出::

    results/metrics.json      全部指标
    results/tables/*.csv      论文表格数据
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (  # noqa: E402
    ACTIVITY_CN,
    ACTIVITY_EN,
    feature_groups,
    find_dataset_root,
    load_csv,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
SEED = 42


def build_models() -> dict:
    """四个传统机器学习基线模型。"""
    return {
        "逻辑回归": LogisticRegression(max_iter=3000, C=1.0),
        "支持向量机": SVC(kernel="rbf", C=10.0, gamma="scale", cache_size=2000),
        "随机森林": RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED),
        "梯度提升树": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, random_state=SEED
        ),
    }


def evaluate(model, Xtr, ytr, Xte, yte) -> dict:
    """训练 + 评估，返回准确率、宏平均 P/R/F1 与耗时。"""
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    pred = model.predict(Xte)
    pred_time = time.perf_counter() - t1

    p, r, f1, _ = precision_recall_fscore_support(
        yte, pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(yte, pred)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
        "train_time_s": round(train_time, 2),
        "predict_time_s": round(pred_time, 3),
        "pred": pred,
    }


def save_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(str(v) for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    root = find_dataset_root(DATA_RAW)
    Xtr, ytr, sub_tr, names = load_csv(root, "train")
    Xte, yte, sub_te, _ = load_csv(root, "test")
    print(f"[data] train={Xtr.shape} test={Xte.shape} features={len(names)}")

    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    metrics: dict = {
        "dataset": {
            "n_train": int(Xtr.shape[0]),
            "n_test": int(Xte.shape[0]),
            "n_features": int(Xtr.shape[1]),
            "n_subjects": int(len(np.unique(np.r_[sub_tr, sub_te]))),
            "class_counts_train": np.bincount(ytr, minlength=6).tolist(),
            "class_counts_test": np.bincount(yte, minlength=6).tolist(),
            "subjects_train": sorted(np.unique(sub_tr).tolist()),
            "subjects_test": sorted(np.unique(sub_te).tolist()),
        }
    }

    # ---------- 实验 A：模型在官方随机划分上的对比 ----------
    print("[A] main comparison")
    model_rows, preds = [], {}
    for name, model in build_models().items():
        res = evaluate(model, Xtr_s, ytr, Xte_s, yte)
        preds[name] = res.pop("pred")
        model_rows.append([name] + [res[k] for k in
                                    ("accuracy", "precision_macro", "recall_macro",
                                     "f1_macro", "train_time_s", "predict_time_s")])
        print(f"    {name}: acc={res['accuracy']:.4f} f1={res['f1_macro']:.4f}")
    metrics["main"] = [
        dict(zip(["model", "accuracy", "precision_macro", "recall_macro",
                  "f1_macro", "train_time_s", "predict_time_s"], row))
        for row in model_rows
    ]
    save_csv(TABLES / "table_model_comparison.csv",
             ["模型", "准确率", "宏精确率", "宏召回率", "宏F1", "训练耗时(s)", "预测耗时(s)"],
             model_rows)

    best_name = max(metrics["main"], key=lambda d: d["f1_macro"])["model"]
    best_pred = preds[best_name]
    print(f"[A] best model = {best_name}")

    p, r, f1, sup = precision_recall_fscore_support(
        yte, best_pred, labels=range(6), zero_division=0
    )
    metrics["per_class"] = [
        {"label": ACTIVITY_EN[i], "label_cn": ACTIVITY_CN[i],
         "precision": float(p[i]), "recall": float(r[i]),
         "f1": float(f1[i]), "support": int(sup[i])}
        for i in range(6)
    ]
    cm = confusion_matrix(yte, best_pred, labels=range(6))
    metrics["confusion"] = cm.tolist()
    metrics["best_model"] = best_name
    save_csv(TABLES / "table_per_class.csv",
             ["活动类别", "精确率", "召回率", "F1", "支持样本数"],
             [[ACTIVITY_CN[i], f"{p[i]:.4f}", f"{r[i]:.4f}", f"{f1[i]:.4f}", int(sup[i])]
              for i in range(6)])

    pairs = []
    for i in range(6):
        for j in range(6):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": ACTIVITY_CN[i], "pred": ACTIVITY_CN[j],
                              "count": int(cm[i, j])})
    pairs.sort(key=lambda d: -d["count"])
    metrics["confusion_pairs"] = pairs[:8]
    metrics["n_errors"] = int(cm.sum() - np.trace(cm))

    # ---------- 实验 B：加速度 / 陀螺仪 / 融合 ----------
    print("[B] modality ablation")
    groups = feature_groups(names)
    modality_sets = {
        "仅加速度(Acc)": groups["acc"],
        "仅陀螺仪(Gyro)": groups["gyro"],
        "融合(Acc+Gyro)": list(range(len(names))),
    }
    modality_rows, modality_metrics = [], []
    for mname, idx in modality_sets.items():
        for model_name in ("支持向量机", "随机森林"):
            model = build_models()[model_name]
            res = evaluate(model, Xtr_s[:, idx], ytr, Xte_s[:, idx], yte)
            res.pop("pred")
            modality_metrics.append({"modality": mname, "model": model_name, **res})
            modality_rows.append([mname, model_name, f"{res['accuracy']:.4f}",
                                  f"{res['f1_macro']:.4f}", len(idx)])
            print(f"    {mname}+{model_name}: acc={res['accuracy']:.4f} dim={len(idx)}")
    metrics["modality"] = modality_metrics
    metrics["modality_dims"] = {k: len(v) for k, v in modality_sets.items()}
    save_csv(TABLES / "table_modality.csv",
             ["特征模态", "模型", "准确率", "宏F1", "特征维数"], modality_rows)

    # ---------- 实验 C：特征压缩 ----------
    print("[C] feature subsets")
    rf_full = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED)
    rf_full.fit(Xtr_s, ytr)
    imp = rf_full.feature_importances_
    order = np.argsort(imp)[::-1]

    pca = PCA(n_components=0.95, svd_solver="full", random_state=SEED).fit(Xtr_s)
    Xtr_pca, Xte_pca = pca.transform(Xtr_s), pca.transform(Xte_s)
    metrics["pca"] = {
        "n_components_95": int(pca.n_components_),
        "explained_variance_ratio_cum": pca.explained_variance_ratio_.cumsum().tolist(),
    }

    subset_metrics = []
    res = evaluate(build_models()["支持向量机"], Xtr_pca, ytr, Xte_pca, yte)
    res.pop("pred")
    subset_metrics.append({"subset": "PCA-95%", "n_features": int(pca.n_components_), **res})
    print(f"    PCA95 ({pca.n_components_} dims): acc={res['accuracy']:.4f}")

    for k in (20, 50, 100, 200):
        idx = order[:k]
        res = evaluate(build_models()["支持向量机"], Xtr_s[:, idx], ytr, Xte_s[:, idx], yte)
        res.pop("pred")
        subset_metrics.append({"subset": f"Top-{k}重要性", "n_features": k, **res})
        print(f"    Top-{k}: acc={res['accuracy']:.4f}")

    res = evaluate(build_models()["支持向量机"], Xtr_s, ytr, Xte_s, yte)
    res.pop("pred")
    subset_metrics.append({"subset": "全部561维", "n_features": 561, **res})
    metrics["subsets"] = subset_metrics
    metrics["top_features"] = [
        {"rank": i + 1, "name": names[j], "importance": float(imp[j])}
        for i, j in enumerate(order[:30])
    ]
    save_csv(TABLES / "table_feature_subset.csv",
             ["特征子集", "特征维数", "准确率", "宏F1", "训练耗时(s)"],
             [[d["subset"], d["n_features"], f"{d['accuracy']:.4f}",
               f"{d['f1_macro']:.4f}", d["train_time_s"]] for d in subset_metrics])

    # ---------- 实验 D：受试者独立评估 ----------
    print("[D] subject-wise evaluation")
    X_all = np.vstack([Xtr, Xte])
    y_all = np.r_[ytr, yte]
    s_all = np.r_[sub_tr, sub_te]
    X_all_s = StandardScaler().fit_transform(X_all)

    gkf = GroupKFold(n_splits=6)
    gkf_metrics = {}
    for model_name in build_models():
        accs, f1s = [], []
        t0 = time.perf_counter()
        for tr_idx, te_idx in gkf.split(X_all_s, y_all, groups=s_all):
            model = build_models()[model_name]
            model.fit(X_all_s[tr_idx], y_all[tr_idx])
            pred = model.predict(X_all_s[te_idx])
            accs.append(accuracy_score(y_all[te_idx], pred))
            f1s.append(precision_recall_fscore_support(
                y_all[te_idx], pred, average="macro", zero_division=0)[2])
        gkf_metrics[model_name] = {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "f1_mean": float(np.mean(f1s)),
            "time_s": round(time.perf_counter() - t0, 2),
        }
        print(f"    GroupKFold {model_name}: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")

    # 留一受试者（LOSO）：随机森林，逐受试者记录准确率
    rf_loso = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED)
    logo = LeaveOneGroupOut()
    per_subject, loso_preds = [], []
    t0 = time.perf_counter()
    for tr_idx, te_idx in logo.split(X_all_s, y_all, groups=s_all):
        subj = int(s_all[te_idx][0])
        rf_loso.fit(X_all_s[tr_idx], y_all[tr_idx])
        pred = rf_loso.predict(X_all_s[te_idx])
        per_subject.append({"subject": subj,
                            "accuracy": float(accuracy_score(y_all[te_idx], pred)),
                            "n": int(len(te_idx))})
        loso_preds.append((y_all[te_idx], pred))
    loso_time = time.perf_counter() - t0

    loso_acc = float(np.mean([d["accuracy"] for d in per_subject]))
    y_loso = np.concatenate([a for a, _ in loso_preds])
    p_loso = np.concatenate([b for _, b in loso_preds])
    loso_f1 = precision_recall_fscore_support(y_loso, p_loso, average="macro", zero_division=0)[2]

    metrics["subjectwise"] = {
        "group_kfold": gkf_metrics,
        "loso_rf": {
            "accuracy_mean": loso_acc,
            "accuracy_std": float(np.std([d["accuracy"] for d in per_subject])),
            "f1_macro": float(loso_f1),
            "time_s": round(loso_time, 2),
            "per_subject": per_subject,
        },
    }
    print(f"    LOSO-RF: {loso_acc:.4f}")

    random_acc = {d["model"]: d["accuracy"] for d in metrics["main"]}
    compare_rows = []
    for model_name in gkf_metrics:
        r_acc = random_acc[model_name]
        s_acc = gkf_metrics[model_name]["accuracy_mean"]
        compare_rows.append([model_name, f"{r_acc:.4f}", f"{s_acc:.4f}",
                             f"{r_acc - s_acc:+.4f}"])
    save_csv(TABLES / "table_subjectwise.csv",
             ["模型", "官方随机划分准确率", "受试者独立(GroupKFold-6)准确率", "差值"],
             compare_rows)
    metrics["subjectwise_compare"] = compare_rows

    (RESULTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[done] results/metrics.json written")


if __name__ == "__main__":
    main()
