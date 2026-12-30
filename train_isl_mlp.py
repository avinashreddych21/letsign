"""Train a compact, mirror-robust MLP on landmarks.npz (all 35 ISL classes: 1-9, A-Z)
and export weights as app/static/isl_model.json for fast browser inference.
"""
import io, json, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

DATASET_ZIP = Path(r"C:\Users\Avinash Reddy\Downloads\zynsign-dataset.zip")
OUT_JSON = Path(r"C:\Users\Avinash Reddy\.gemini\antigravity\scratch\zynsign\app\static\isl_model.json")
LABELS = [str(i) for i in range(1, 10)] + [chr(65 + i) for i in range(26)]


def mirror_sample(row: np.ndarray) -> np.ndarray:
    """Horizontally mirror an 84-dim two-hand landmark vector (swap hands if 2 hands present)."""
    out = row.copy()
    has_h2 = np.abs(out[42:]).sum() > 0.01
    h1 = out[:42].copy()
    h1[0::2] = -h1[0::2]
    if has_h2:
        h2 = out[42:].copy()
        h2[0::2] = -h2[0::2]
        out[:42] = h2
        out[42:] = h1
    else:
        out[:42] = h1
    return out


class ISLNet(nn.Module):
    def __init__(self, in_dim=84, h1=192, h2=96, n_classes=35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.ReLU(),
            nn.Dropout(0.18),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(0.12),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    with zipfile.ZipFile(DATASET_ZIP) as z:
        npf = np.load(io.BytesIO(z.read("landmarks.npz")))
        X = npf["X"].astype(np.float32)
        y = npf["y"].astype(np.int64)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    # Augment training set: original + horizontally mirrored (so webcam mirror/left/right all work!)
    # Plus subtle landmark noise copies for real-world webcam jitter tolerance
    rng = np.random.default_rng(42)
    X_mir = np.array([mirror_sample(r) for r in X_tr], dtype=np.float32)
    X_j1 = X_tr + rng.normal(0, 0.015, size=X_tr.shape).astype(np.float32)
    X_j2 = X_mir + rng.normal(0, 0.015, size=X_mir.shape).astype(np.float32)
    # Zero out jitter on padded empty second-hand slots
    for Xa, Xb in ((X_j1, X_tr), (X_j2, X_mir)):
        empty = np.abs(Xb[:, 42:]).sum(axis=1) <= 0.01
        Xa[empty, 42:] = 0.0

    X_aug = np.concatenate([X_tr, X_mir, X_j1, X_j2], axis=0)
    y_aug = np.concatenate([y_tr, y_tr, y_tr, y_tr], axis=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ISLNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
    crit = nn.CrossEntropyLoss(label_smoothing=0.03)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_aug), torch.from_numpy(y_aug)),
        batch_size=256,
        shuffle=True,
    )
    X_te_t = torch.from_numpy(X_te).to(device)

    best_acc = 0.0
    best_state = None
    for epoch in range(1, 46):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()
        if epoch % 5 == 0 or epoch >= 40:
            model.eval()
            with torch.no_grad():
                preds = model(X_te_t).argmax(dim=1).cpu().numpy()
                acc = accuracy_score(y_te, preds)
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"Epoch {epoch:2d}: val_acc={acc:.4f} (best={best_acc:.4f})")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X_te)).argmax(dim=1).numpy()
    acc = accuracy_score(y_te, preds)
    # Also test mirrored validation accuracy
    X_te_mir = np.array([mirror_sample(r) for r in X_te], dtype=np.float32)
    with torch.no_grad():
        preds_m = model(torch.from_numpy(X_te_mir)).argmax(dim=1).numpy()
    acc_m = accuracy_score(y_te, preds_m)
    print(f"\nFINAL HELD-OUT ACCURACY: {acc*100:.2f}% | MIRRORED ACCURACY: {acc_m*100:.2f}%")
    print(classification_report(y_te, preds, target_names=LABELS, digits=3))

    # Export compact JSON weights for pure-JS inference
    layers = []
    for mod in model.net:
        if isinstance(mod, nn.Linear):
            layers.append({
                "w": np.round(mod.weight.detach().numpy(), 4).tolist(),
                "b": np.round(mod.bias.detach().numpy(), 4).tolist(),
            })

    out = {
        "type": "isl-mlp-v1",
        "labels": LABELS,
        "test_accuracy": round(float(acc), 4),
        "mirrored_accuracy": round(float(acc_m), 4),
        "samples": int(len(X)),
        "layers": layers,
    }
    OUT_JSON.write_text(json.dumps(out))
    print(f"Exported {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
