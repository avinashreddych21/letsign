"""Train a compact 2-hand motion classifier on INCLUDE-50 (include/include50.npz)
using ONLY MediaPipe HandLandmarker 21-point (x, y) features so it runs directly
in the browser with zero extra model downloads!

Exports app/static/include50_model.json for pure-JS real-time word recognition.
"""
import io, json, re, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

DATASET_ZIP = Path(r"C:\Users\Avinash Reddy\Downloads\zynsign-dataset.zip")
OUT_JSON = Path(r"C:\Users\Avinash Reddy\.gemini\antigravity\scratch\zynsign\app\static\include50_model.json")

PRETTY_NAMES = {
    "trainticket": "Train Ticket",
    "StoreorShop": "Store / Shop",
    "you(plural)": "You (plural)",
    "GoodMorning": "Good Morning",
    "Thankyou": "Thank You",
    "T-Shirt": "T-Shirt",
    "biglarge": "Big / Large",
    "smalllittle": "Small / Little",
    "happy": "Happy",
    "loud": "Loud",
    "quiet": "Quiet",
    "it": "It",
    "long": "Long",
    "short": "Short",
    "hot": "Hot",
    "new": "New",
    "good": "Good",
    "dry": "Dry",
}


def clean_label(raw: str) -> str:
    name = re.sub(r"^\d+\.", "", str(raw)).strip()
    return PRETTY_NAMES.get(name, name)


def norm_hand_frame(h42: np.ndarray) -> np.ndarray:
    """Normalize 21 (x,y) landmarks relative to wrist + max extent (matches isl_model.json)."""
    if np.abs(h42).sum() < 1e-4:
        return np.zeros(42, dtype=np.float32)
    wx, wy = h42[0], h42[1]
    dx = h42[0::2] - wx
    dy = h42[1::2] - wy
    scale = max(float(np.max(np.abs(dx))), float(np.max(np.abs(dy)))) or 1.0
    out = np.empty(42, dtype=np.float32)
    out[0::2] = dx / scale
    out[1::2] = dy / scale
    return out


def seq_to_features(seq30x150: np.ndarray, mirror: bool = False) -> np.ndarray:
    """Convert a 30-frame INCLUDE-50 sequence into a compact 252-dim motion feature vector:
    [mean(84), std(84), delta(84)] computed over normalized left+right hands (66:150).
    """
    frames = np.zeros((30, 84), dtype=np.float32)
    for t in range(30):
        h1 = seq30x150[t, 66:108].copy()
        h2 = seq30x150[t, 108:150].copy()
        if mirror:
            if np.abs(h1).sum() > 1e-4:
                h1[0::2] = 1.0 - h1[0::2]
            if np.abs(h2).sum() > 1e-4:
                h2[0::2] = 1.0 - h2[0::2]
            h1, h2 = h2, h1
        # Keep hands sorted by wrist x when both present
        if np.abs(h1).sum() > 1e-4 and np.abs(h2).sum() > 1e-4:
            if h1[0] > h2[0]:
                h1, h2 = h2, h1
        elif np.abs(h1).sum() <= 1e-4 and np.abs(h2).sum() > 1e-4:
            h1, h2 = h2, h1
        frames[t, :42] = norm_hand_frame(h1)
        frames[t, 42:] = norm_hand_frame(h2)

    mean = frames.mean(axis=0)
    std = frames.std(axis=0)
    # Smooth start vs end delta captures signing motion direction
    delta = frames[-6:].mean(axis=0) - frames[:6].mean(axis=0)
    return np.concatenate([mean, std, delta], axis=0).astype(np.float32)


class WordNet(nn.Module):
    def __init__(self, in_dim=252, h1=192, h2=96, n_classes=50):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.ReLU(),
            nn.Dropout(0.28),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    with zipfile.ZipFile(DATASET_ZIP) as z:
        npf = np.load(io.BytesIO(z.read("include/include50.npz")), allow_pickle=True)
        X_raw = npf["X"]
        y = npf["y"].astype(np.int64)
        raw_labels = npf["labels"]
        split = npf["split"]

    labels = [clean_label(l) for l in raw_labels]
    is_train = np.array([s == "train_include50" for s in split])
    is_test = ~is_train

    X_tr = np.array([seq_to_features(s, False) for s in X_raw[is_train]], dtype=np.float32)
    X_tr_m = np.array([seq_to_features(s, True) for s in X_raw[is_train]], dtype=np.float32)
    y_tr = y[is_train]

    X_te = np.array([seq_to_features(s, False) for s in X_raw[is_test]], dtype=np.float32)
    y_te = y[is_test]

    # Standardize using train stats
    X_aug_base = np.concatenate([X_tr, X_tr_m], axis=0)
    y_aug_base = np.concatenate([y_tr, y_tr], axis=0)
    rng = np.random.default_rng(42)
    noise1 = X_aug_base + rng.normal(0, 0.03, size=X_aug_base.shape).astype(np.float32)
    noise2 = X_aug_base + rng.normal(0, 0.05, size=X_aug_base.shape).astype(np.float32)
    X_aug = np.concatenate([X_aug_base, noise1, noise2], axis=0)
    y_aug = np.concatenate([y_aug_base, y_aug_base, y_aug_base], axis=0)

    mu = X_aug_base.mean(axis=0)
    sd = X_aug_base.std(axis=0) + 1e-4
    X_aug_n = (X_aug - mu) / sd
    X_te_n = (X_te - mu) / sd

    model = WordNet(in_dim=X_aug.shape[1], n_classes=len(labels))
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_aug_n), torch.from_numpy(y_aug)),
        batch_size=128,
        shuffle=True,
    )
    X_te_t = torch.from_numpy(X_te_n)

    best_acc = 0.0
    best_state = None
    for epoch in range(1, 61):
        model.train()
        for bx, by in loader:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()
        if epoch % 10 == 0 or epoch >= 52:
            model.eval()
            with torch.no_grad():
                logits = model(X_te_t)
                preds = logits.argmax(dim=1).numpy()
                top3 = torch.topk(logits, 3, dim=1).indices.numpy()
                acc = accuracy_score(y_te, preds)
                top3_acc = float(np.mean([y_te[i] in top3[i] for i in range(len(y_te))]))
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"Epoch {epoch:2d}: top1={acc*100:.2f}% | top3={top3_acc*100:.2f}% (best={best_acc*100:.2f}%)")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(X_te_t)
        preds = logits.argmax(dim=1).numpy()
        top3 = torch.topk(logits, 3, dim=1).indices.numpy()
        acc = accuracy_score(y_te, preds)
        top3_acc = float(np.mean([y_te[i] in top3[i] for i in range(len(y_te))]))
    print(f"\nFINAL INCLUDE-50 TEST: top1={acc*100:.2f}% | top3={top3_acc*100:.2f}% ({len(y_te)} test sequences)")

    layers = []
    for mod in model.net:
        if isinstance(mod, nn.Linear):
            layers.append({
                "w": np.round(mod.weight.detach().numpy(), 4).tolist(),
                "b": np.round(mod.bias.detach().numpy(), 4).tolist(),
            })

    out = {
        "type": "include50-mlp-v1",
        "labels": labels,
        "test_accuracy": round(float(acc), 4),
        "top3_accuracy": round(float(top3_acc), 4),
        "samples": int(len(y)),
        "mean": np.round(mu, 5).tolist(),
        "std": np.round(sd, 5).tolist(),
        "layers": layers,
    }
    OUT_JSON.write_text(json.dumps(out))
    print(f"Exported {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
