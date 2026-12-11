"""Step 6: wall-to-wall 20 m maps of the year of forest loss with the best validated model.

Outputs
  outputs/maps/<region>_loss_year.tif   uint8: 0 = forest without loss, 18..25 = loss year (20xx), 255 = no data / not forest
  outputs/area_per_year.csv             forest loss per region and year (Sentinel-2 model vs. Hansen GFC)
  outputs/fig_maps_all_regions.png
  outputs/fig_cumulative_loss.png
  outputs/web/<region>.png + bounds.json  coloured overlays for the web map
Run with the torchenv environment (needs torch + rasterio):  ENV=torchenv ./run.sh scripts/06_predict_maps.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
from matplotlib.colors import ListedColormap
from rasterio.warp import transform_bounds

from src import config as C
from src.features import grid_profile, load_cube, load_reference, masks_and_labels
from src.models import LSTMClassifier, Normalizer, predict_lstm, rf_features

torch.set_num_threads(4)
YEARS = C.LOSS_YEARS
COLORS = plt.cm.inferno_r(np.linspace(0.12, 0.92, len(YEARS)))
CMAP = ListedColormap(COLORS)
MAPS, WEB = C.OUT / "maps", C.OUT / "web"


def best_model():
    s = pd.read_csv(C.OUT / "validation_summary.csv", index_col=0)
    name = s["pop_f1"].idxmax()
    prior = np.load(C.ROOT / "models" / "class_prior.npy")
    fix = lambda q: (q * prior[None]).argmax(1)       # undo the class-balanced training (see 05)
    if name == "LSTM":
        ck = torch.load(C.ROOT / "models" / "lstm.pt", weights_only=False)
        m = LSTMClassifier(ck["n_features"], len(ck["classes"]))
        m.load_state_dict(ck["state"])
        norm = Normalizer.from_state(ck["norm"])
        return name, lambda X: fix(predict_lstm(m, norm, X))
    rf = joblib.load(C.ROOT / "models" / "rf.joblib")
    rf.set_params(n_jobs=4)
    return name, lambda X: np.concatenate([fix(rf.predict_proba(rf_features(X[i:i + 50000])))
                                           for i in range(0, len(X), 50000)])


def predict_region(region, predict):
    cube = load_cube(region)
    forest, label = masks_and_labels(load_reference(region))
    ok = forest & np.isfinite(cube).all(axis=(0, 1))
    r, c = np.nonzero(ok)
    X = cube[:, :, r, c].transpose(2, 0, 1)
    pred = predict(X)
    out = np.full(forest.shape, 255, "uint8")
    out[r, c] = np.where(pred > 0, pred + 17, 0)
    ref = np.full(forest.shape, 255, "uint8")
    ref[r, c] = np.where(label[r, c] > 0, label[r, c] + 17, 0)
    return out, ref


def save_tif(region, arr):
    prof = grid_profile(region)
    prof.update(count=1, dtype="uint8", nodata=255, compress="deflate")
    with rasterio.open(MAPS / f"{region}_loss_year.tif", "w", **prof) as dst:
        dst.write(arr, 1)
    return prof


def web_overlay(region, arr, prof):
    rgba = np.zeros(arr.shape + (4,), "uint8")
    for i, y in enumerate(YEARS):
        rgba[arr == y - 2000] = (np.array(COLORS[i]) * 255).astype("uint8")
    rgba[arr == 0] = (46, 125, 50, 90)          # intact forest: faint green
    plt.imsave(WEB / f"{region}.png", rgba)
    b = transform_bounds(prof["crs"], "EPSG:4326", *rasterio.transform.array_bounds(prof["height"], prof["width"], prof["transform"]))
    return [[b[1], b[0]], [b[3], b[2]]]


def main():
    MAPS.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    name, predict = best_model()
    print("best model:", name)
    rows, maps, bounds = [], {}, {}
    px_km2 = C.RES * C.RES / 1e6
    for region in C.REGIONS:
        if not C.composite_path(region, YEARS[-1]).exists():
            continue
        pred, ref = predict_region(region, predict)
        prof = save_tif(region, pred)
        bounds[region] = web_overlay(region, pred, prof)
        maps[region] = pred
        forest_px = (pred != 255).sum()
        for y in YEARS:
            rows.append({"region": region, "year": y,
                         "s2_loss_km2": round((pred == y - 2000).sum() * px_km2, 2),
                         "hansen_loss_km2": round((ref == y - 2000).sum() * px_km2, 2),
                         "forest_km2": round(forest_px * px_km2, 1)})
        agree = ((pred > 0) & (pred != 255)) == ((ref > 0) & (ref != 255))
        print(f"{region}: forest {forest_px * px_km2:.0f} km2, S2 loss 2018-25 "
              f"{((pred > 0) & (pred != 255)).sum() / forest_px * 100:.1f}%, Hansen "
              f"{((ref > 0) & (ref != 255)).sum() / forest_px * 100:.1f}%, "
              f"loss/no-loss agreement {agree[pred != 255].mean() * 100:.1f}%", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / "area_per_year.csv", index=False)
    (WEB / "bounds.json").write_text(json.dumps({"model": name, "bounds": bounds,
                                                 "names": {k: v["name"] for k, v in C.REGIONS.items()}}, indent=1))

    # map grid
    n = len(maps)
    cols = 3
    rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(5.2 * cols, 5.4 * rows_), constrained_layout=True)
    for ax, (region, arr) in zip(np.atleast_1d(axes).ravel(), maps.items()):
        ax.imshow(np.where(arr == 0, 1.0, np.nan), cmap="Greens", vmin=0, vmax=2.5, interpolation="nearest")
        im = ax.imshow(np.where((arr > 0) & (arr != 255), arr.astype("int16") + 2000, np.nan), cmap=CMAP,
                       vmin=YEARS[0] - 0.5, vmax=YEARS[-1] + 0.5, interpolation="nearest")
        ax.set_title(C.REGIONS[region]["name"])
        ax.axis("off")
    for ax in np.atleast_1d(axes).ravel()[n:]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, ticks=YEARS, shrink=0.6, label="year of forest loss")
    fig.suptitle(f"Forest loss 2018-2025 mapped from Sentinel-2 ({name}, 20 m). Green = remaining forest", fontsize=14)
    fig.savefig(C.OUT / "fig_maps_all_regions.png", dpi=140)
    plt.close(fig)

    # cumulative loss curves
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (region, g) in enumerate(df.groupby("region", sort=False)):
        col = plt.cm.tab10(i)
        ax.plot(g.year, 100 * g.s2_loss_km2.cumsum() / g.forest_km2, "-o", color=col, label=C.REGIONS[region]["name"])
        ax.plot(g.year, 100 * g.hansen_loss_km2.cumsum() / g.forest_km2, "--", color=col, alpha=0.6)
    ax.set_ylabel("cumulative forest loss since 2018 (% of 2017 forest)")
    ax.set_title("Cumulative forest loss: Sentinel-2 model (solid) vs. Hansen GFC (dashed)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(C.OUT / "fig_cumulative_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
