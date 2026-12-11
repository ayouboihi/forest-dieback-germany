"""Step 5: Random Forest vs. LSTM for mapping the year of forest loss, validated region by region.

Validation: leave-one-region-out. Each region is predicted by models trained on the other five only,
so the scores show how well the method transfers to a forest it has never seen.

Metrics on the held-out region:
  - binary F1 (loss 2018-2025 vs. no loss)
  - macro F1 over the 9 classes
  - year accuracy: share of true loss pixels whose predicted year is exact / within +-1 year
  (these three on the class-balanced sample), and on a representative random sample of the held-out
  region, after re-weighting the probabilities to the true class frequencies of the training regions:
  - pop_precision / pop_recall / pop_f1 of the loss class, pop_area_ratio (mapped / true loss area)
Final models are then trained on all regions and saved to models/.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score

from src import config as C
from src.config import CLASSES
from src.models import predict_lstm, rf_features, train_lstm

torch.set_num_threads(4)
K = len(CLASSES)


def load():
    data = {}
    for r in C.REGIONS:
        f = C.DATA / "training" / f"{r}.npz"
        if f.exists():
            d = np.load(f)
            data[r] = {k: d[k] for k in ("X", "Xpop", "counts")}
            data[r]["y"], data[r]["ypop"] = d["y"].astype("int64"), d["ypop"].astype("int64")
    return data


def priors(data, regions):
    """True class frequencies of the given regions (used to undo the balanced training)."""
    c = np.sum([data[r]["counts"] for r in regions], axis=0).astype("float64")
    return c / c.sum()


def correct(proba, prior):
    """Both models are trained class-balanced (uniform effective prior); re-weight to the true prior."""
    q = proba * prior[None]
    return q / q.sum(1, keepdims=True)


def pop_scores(y, p):
    """Loss vs. no loss on a random (representative) sample of the held-out region."""
    tl, pl = y > 0, p > 0
    tp = np.sum(tl & pl)
    prec, rec = tp / max(pl.sum(), 1), tp / max(tl.sum(), 1)
    diff = np.abs(p[tl] - y[tl])
    return {"pop_precision": prec, "pop_recall": rec, "pop_f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "pop_area_ratio": pl.mean() / max(tl.mean(), 1e-9),
            "pop_year_pm1": float(np.mean((diff <= 1) & pl[tl]))}


def scores(y, p):
    loss = y > 0
    diff = np.abs(p[loss] - y[loss])
    return {
        "binary_f1": f1_score(y > 0, p > 0),
        "macro_f1": f1_score(y, p, average="macro", labels=list(range(K))),
        "year_exact": float(np.mean((diff == 0) & (p[loss] > 0))),
        "year_pm1": float(np.mean((diff <= 1) & (p[loss] > 0))),
    }


def fit_rf(X, y):
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                n_jobs=4, random_state=0)
    return rf.fit(rf_features(X), y)


def main():
    data = load()
    regions = list(data)
    print("regions:", regions)
    if len(regions) < 2:
        raise SystemExit("need at least two regions with training data")

    rows, cms = [], {"RF": np.zeros((K, K), int), "LSTM": np.zeros((K, K), int)}
    for test in regions:
        train = [r for r in regions if r != test]
        Xtr = np.concatenate([data[r]["X"] for r in train])
        ytr = np.concatenate([data[r]["y"] for r in train])
        Xte, yte = data[test]["X"], data[test]["y"]
        Xp, yp = data[test]["Xpop"], data[test]["ypop"]
        prior = priors(data, train)
        t0 = time.time()
        rf = fit_rf(Xtr, ytr)
        p_rf = rf.predict(rf_features(Xte))
        pp_rf = correct(rf.predict_proba(rf_features(Xp)), prior).argmax(1)
        t1 = time.time()
        lstm, norm = train_lstm(Xtr, ytr, K)
        p_lstm = predict_lstm(lstm, norm, Xte).argmax(1)
        pp_lstm = correct(predict_lstm(lstm, norm, Xp), prior).argmax(1)
        t2 = time.time()
        for name, p, pp, dt in (("RF", p_rf, pp_rf, t1 - t0), ("LSTM", p_lstm, pp_lstm, t2 - t1)):
            s = {**scores(yte, p), **pop_scores(yp, pp)}
            rows.append({"held_out_region": test, "model": name, **{k: round(v, 3) for k, v in s.items()},
                         "train_s": round(dt)})
            cms[name] += confusion_matrix(yte, p, labels=list(range(K)))
            print(f"{test:17s} {name:4s} " + "  ".join(f"{k}={v:.3f}" for k, v in s.items()), flush=True)

    df = pd.DataFrame(rows)
    C.OUT.mkdir(exist_ok=True)
    df.to_csv(C.OUT / "validation_leave_one_region_out.csv", index=False)
    summary = df.groupby("model")[["binary_f1", "macro_f1", "year_exact", "year_pm1", "pop_precision",
                                   "pop_recall", "pop_f1", "pop_area_ratio", "pop_year_pm1"]].mean().round(3)
    summary.to_csv(C.OUT / "validation_summary.csv")
    print("\nMean over held-out regions:\n", summary)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), constrained_layout=True)
    for ax, (name, cm) in zip(axes, cms.items()):
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K):
                if cmn[i, j] >= 0.05:
                    ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xticks(range(K), CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(K), CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("reference (Hansen GFC)")
        ax.set_title(f"{name}: macro F1 {summary.loc[name, 'macro_f1']:.2f}, "
                     f"year ±1 {summary.loc[name, 'year_pm1']:.2f}")
    fig.suptitle("Year of forest loss, leave-one-region-out validation (row-normalised)")
    fig.savefig(C.OUT / "fig_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # final models on all regions
    X = np.concatenate([data[r]["X"] for r in regions])
    y = np.concatenate([data[r]["y"] for r in regions])
    models = C.ROOT / "models"
    models.mkdir(exist_ok=True)
    np.save(models / "class_prior.npy", priors(data, regions))
    joblib.dump(fit_rf(X, y), models / "rf.joblib", compress=3)
    lstm, norm = train_lstm(X, y, K)
    torch.save({"state": lstm.state_dict(), "norm": norm.state(), "n_features": 18, "classes": CLASSES},
               models / "lstm.pt")
    print("final models saved to", models)


if __name__ == "__main__":
    main()
