"""Step 7: what drives forest loss? Pixel-year hazard model (XGBoost) explained with SHAP.

For every region and year y (2018-2025), each forest pixel that is still standing at the start of y is one
observation; the target is "lost in year y" (Hansen GFC). Features:
  climate (DWD, region mean): summer temperature anomaly and precipitation (% of normal) in y and y-1,
                              cumulative summer precipitation deficit 2018..y-1
  neighbourhood:              share of forest within ~300 m already lost before y (bark-beetle spread)
  terrain (Copernicus DEM):   elevation, slope, northness
  stand (Sentinel-2, 2017):   NDVI, NDMI, red-edge NDRE, SWIR B11 of the healthy baseline canopy
Case-control sample per region-year (all losses up to N, plus N survivors). Validation: leave-one-region-out AUC.
Run with geoenv:  ./run.sh scripts/07_drivers.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.ndimage import uniform_filter
from sklearn.metrics import roc_auc_score

from src import config as C
from src.features import FEATURES, load_reference, load_year, masks_and_labels

N = 4000
SEED = 7
LABELS = {
    "neigh_loss_prev": "neighbourhood loss before year (300 m)",
    "tmean_anom": "summer temperature anomaly (year)",
    "tmean_anom_prev": "summer temperature anomaly (previous year)",
    "precip_pct": "summer precipitation % of normal (year)",
    "precip_pct_prev": "summer precipitation % of normal (previous year)",
    "cum_deficit": "cumulative summer rain deficit since 2018",
    "elevation": "elevation", "slope": "slope", "northness": "northness",
    "ndvi_2017": "NDVI 2017", "ndmi_2017": "NDMI 2017", "ndre_2017": "red-edge NDRE 2017", "b11_2017": "SWIR B11 2017",
}


def panel(region, clim, rng):
    ref = load_reference(region)
    forest, label = masks_and_labels(ref)
    base = load_year(region, C.YEARS[0])
    stand = {"ndvi_2017": base[FEATURES.index("ndvi")], "ndmi_2017": base[FEATURES.index("ndmi")],
             "ndre_2017": base[FEATURES.index("ndre")], "b11_2017": base[FEATURES.index("B11")]}
    cl = clim[clim.region == region].set_index("year")
    rows = []
    for k, y in enumerate(C.LOSS_YEARS, start=1):
        at_risk = forest & ((label == 0) | (label >= k)) & np.isfinite(stand["ndmi_2017"])
        lost_before = (forest & (label >= 1) & (label < k)).astype("float32")
        neigh = uniform_filter(lost_before, size=15) / np.maximum(uniform_filter(forest.astype("float32"), size=15), 1e-3)
        ev = np.flatnonzero(at_risk & (label == k))
        ne = np.flatnonzero(at_risk & (label != k))
        idx = np.concatenate([rng.choice(ev, min(N, len(ev)), replace=False),
                              rng.choice(ne, min(N, len(ne)), replace=False)])
        deficit = sum(100 - cl.loc[yy, "precip_pct_of_normal"] for yy in range(2018, y))
        d = {
            "region": region, "year": y, "event": (label.ravel()[idx] == k).astype("int8"),
            "neigh_loss_prev": neigh.ravel()[idx],
            "tmean_anom": cl.loc[y, "tmean_c_anom"], "tmean_anom_prev": cl.loc[y - 1, "tmean_c_anom"],
            "precip_pct": cl.loc[y, "precip_pct_of_normal"], "precip_pct_prev": cl.loc[y - 1, "precip_pct_of_normal"],
            "cum_deficit": deficit,
            **{k2: ref[k2].ravel()[idx] for k2 in ("elevation", "slope", "northness")},
            **{k2: v.ravel()[idx] for k2, v in stand.items()},
        }
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def model():
    return xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=4, random_state=0)


def main():
    clim = pd.read_csv(C.DATA / "climate" / "climate_jja.csv")
    rng = np.random.default_rng(SEED)
    regions = [r for r in C.REGIONS if (C.DATA / "reference" / f"{r}.tif").exists()
               and C.composite_path(r, C.YEARS[0]).exists()]
    df = pd.concat([panel(r, clim, rng) for r in regions], ignore_index=True)
    feats = list(LABELS)
    print(f"panel: {len(df):,} pixel-years, {df.event.mean() * 100:.0f}% events, regions {regions}")

    aucs = []
    if len(regions) > 1:
        for test in regions:
            tr, te = df.region != test, df.region == test
            m = model().fit(df.loc[tr, feats], df.loc[tr, "event"])
            auc = roc_auc_score(df.loc[te, "event"], m.predict_proba(df.loc[te, feats])[:, 1])
            aucs.append({"held_out_region": test, "auc": round(auc, 3)})
            print(f"  {test:17s} AUC {auc:.3f}", flush=True)
        pd.DataFrame(aucs).to_csv(C.OUT / "drivers_auc_leave_one_region_out.csv", index=False)

    m = model().fit(df[feats], df.event)
    sample = df.sample(min(20000, len(df)), random_state=0)
    sv = shap.TreeExplainer(m).shap_values(sample[feats])
    imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(C.OUT / "drivers_shap_importance.csv")
    print(imp.round(3))

    Xs = sample[feats].rename(columns=LABELS)
    plt.figure()
    shap.summary_plot(sv, Xs, show=False, max_display=13, plot_size=(10, 6.5))
    mean_auc = np.mean([a["auc"] for a in aucs]) if aucs else float("nan")
    plt.title(f"Drivers of forest loss 2018-2025 (XGBoost + SHAP, leave-one-region-out AUC {mean_auc:.2f})")
    plt.savefig(C.OUT / "fig_drivers_shap.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    top = [f for f in imp.index[:4]]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4), constrained_layout=True)
    for ax, f in zip(axes, top):
        i = feats.index(f)
        ax.scatter(sample[f], sv[:, i], s=2, alpha=0.25, c=sv[:, i], cmap="coolwarm")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel(LABELS[f])
        ax.set_ylabel("SHAP value (log-odds of loss)")
    fig.suptitle("How the four strongest drivers change the risk of forest loss")
    fig.savefig(C.OUT / "fig_drivers_dependence.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
