"""Model definitions shared by training and map prediction."""
import numpy as np
import torch
from torch import nn

from .config import FEATURES

IDX = [FEATURES.index(k) for k in ("ndvi", "ndmi", "nbr", "ndre")]


def add_deltas(X: np.ndarray) -> np.ndarray:
    """Append the change of the four indices relative to the 2017 baseline: (n, T, 14) -> (n, T, 18)."""
    d = X[:, :, IDX] - X[:, :1, IDX]
    return np.concatenate([X, d], axis=2).astype("float32")


def rf_features(X: np.ndarray) -> np.ndarray:
    return add_deltas(X).reshape(len(X), -1)


class LSTMClassifier(nn.Module):
    """Bidirectional LSTM over the yearly sequence, then a small classification head."""

    def __init__(self, n_features: int, n_classes: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout, bidirectional=True)
        self.head = nn.Sequential(nn.LayerNorm(4 * hidden), nn.Dropout(dropout), nn.Linear(4 * hidden, n_classes))

    def forward(self, x):
        out, _ = self.lstm(x)                                   # (n, T, 2h)
        pooled = torch.cat([out.mean(1), out.max(1).values], 1)  # mean + max over time
        return self.head(pooled)


class Normalizer:
    def __init__(self, X=None):
        if X is not None:
            self.mu = X.reshape(-1, X.shape[-1]).mean(0)
            self.sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6

    def __call__(self, X):
        return ((X - self.mu) / self.sd).astype("float32")

    def state(self):
        return {"mu": self.mu, "sd": self.sd}

    @classmethod
    def from_state(cls, s):
        n = cls()
        n.mu, n.sd = np.asarray(s["mu"]), np.asarray(s["sd"])
        return n


def train_lstm(X, y, n_classes, epochs=15, seed=0, verbose=False):
    torch.manual_seed(seed)
    Xd = add_deltas(X)
    norm = Normalizer(Xd)
    xt, yt = torch.from_numpy(norm(Xd)), torch.from_numpy(y.astype("int64"))
    counts = np.bincount(y, minlength=n_classes).astype("float32")
    w = torch.tensor(np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0), dtype=torch.float32)
    model = LSTMClassifier(xt.shape[-1], n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * ((len(xt) + 511) // 512))
    lossf = nn.CrossEntropyLoss(weight=w)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        tot = 0.0
        for i in range(0, len(xt), 512):
            b = perm[i:i + 512]
            opt.zero_grad()
            loss = lossf(model(xt[b]), yt[b])
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        if verbose:
            print(f"  epoch {ep + 1}: loss {tot / len(xt):.3f}", flush=True)
    return model, norm


@torch.no_grad()
def predict_lstm(model, norm, X, batch=8192):
    model.eval()
    Xd = norm(add_deltas(X))
    probs = []
    for i in range(0, len(Xd), batch):
        probs.append(torch.softmax(model(torch.from_numpy(Xd[i:i + batch])), 1).numpy())
    return np.concatenate(probs)
