"""多层感知机（MLP）神经网络基线。

在 561 维特征上训练三层全连接网络，用于与逻辑回归、SVM、随机森林、
梯度提升树等传统模型比较"浅层线性/核方法/树模型"与"神经网络"的差异。

运行::

    python src/deep_model.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import find_dataset_root, load_csv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
SEED = 42


class MLP(nn.Module):
    """561 → 512 → 256 → 6 的全连接网络。"""

    def __init__(self, in_dim: int = 561, n_classes: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    root = find_dataset_root(DATA_RAW)
    Xtr, ytr, _, _ = load_csv(root, "train")
    Xte, yte, _, _ = load_csv(root, "test")
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr).astype(np.float32), scaler.transform(Xte).astype(np.float32)
    print(f"[data] train={Xtr.shape} test={Xte.shape}")

    X_tr, X_val, y_tr, y_val = train_test_split(
        Xtr, ytr, test_size=0.15, random_state=SEED, stratify=ytr
    )

    def loader(x, y, shuffle):
        ds = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).long())
        return DataLoader(ds, batch_size=128, shuffle=shuffle)

    train_loader, val_loader = loader(X_tr, y_tr, True), loader(X_val, y_val, False)
    test_loader = loader(Xte, yte, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.3)

    def run_epoch(loader_, train: bool):
        model.train(train)
        total, correct, loss_sum = 0, 0, 0.0
        torch.set_grad_enabled(train)
        for xb, yb in loader_:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)
        torch.set_grad_enabled(True)
        return loss_sum / total, correct / total

    history, best_val, best_state, patience, bad = [], 0.0, None, 12, 0
    t0 = time.perf_counter()
    for epoch in range(1, 81):
        tr_loss, tr_acc = run_epoch(train_loader, True)
        va_loss, va_acc = run_epoch(val_loader, False)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4),
                        "train_acc": round(tr_acc, 4), "val_loss": round(va_loss, 4),
                        "val_acc": round(va_acc, 4)})
        print(f"epoch {epoch:02d} | train {tr_acc:.4f} | val {va_acc:.4f}", flush=True)
        if va_acc > best_val:
            best_val, bad = va_acc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print("[early stop]")
                break
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in test_loader:
            preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
    pred = np.concatenate(preds)

    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    result = {
        "model": "多层感知机",
        "accuracy": float(accuracy_score(yte, pred)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
        "best_val_acc": float(best_val),
        "epochs": len(history),
        "train_time_s": round(train_time, 1),
        "n_params": int(sum(p_.numel() for p_ in model.parameters())),
        "confusion": confusion_matrix(yte, pred, labels=range(6)).tolist(),
        "history": history,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "mlp_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    mpath = RESULTS / "metrics.json"
    if mpath.exists():
        metrics = json.loads(mpath.read_text(encoding="utf-8"))
        metrics["mlp"] = {k: v for k, v in result.items() if k != "history"}
        mpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[done] MLP test acc={result['accuracy']:.4f} params={result['n_params']}")


if __name__ == "__main__":
    main()
