"""Step 2: detect forest dieback from the yearly NDMI composites.

Method (first, transparent baseline before any machine learning):
  1. Forest mask = ESA WorldCover 2020 "tree cover" (class 10), resampled to the 20 m grid.
  2. Baseline = summer 2017 NDMI (before the 2018-2020 drought years).
  3. A forest pixel counts as "damaged" in a year when its NDMI has dropped by more than
     DROP below the baseline AND stays below the healthy level (NDMI < NDMI_DAMAGED).
  4. Year of first detection = first year a pixel is damaged and stays damaged afterwards.

Outputs (outputs/):
  - dieback_area_per_year.csv   damaged forest area per year (km2, % of forest)
  - first_detection_year.tif    year a pixel was first detected as damaged (0 = never)
  - fig_ndmi_years.png          NDMI maps for every year
  - fig_first_detection.png     map of year of first detection
  - fig_area_per_year.png       damaged forest area over time
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rioxarray  # noqa: F401
import stackstac
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap

from src import config as C

DROP = 0.15          # NDMI decrease vs. 2017 that counts as damage
NDMI_DAMAGED = 0.20  # healthy conifer canopy in summer is usually well above this


def load_years():
    src = C.DATA / "composites" / C.AOI_NAME
    arrs = {}
    for y in C.YEARS:
        f = src / f"s2_summer_{y}.tif"
        if f.exists():
            arrs[y] = rioxarray.open_rasterio(f)
    if C.YEARS[0] not in arrs:
        raise SystemExit("Baseline year missing: run scripts/01_build_composites.py first")
    return arrs


def forest_mask(like: xr.DataArray) -> xr.DataArray:
    cat = pystac_client.Client.open(C.STAC_URL, modifier=planetary_computer.sign_inplace)
    items = cat.search(collections=["esa-worldcover"], bbox=C.BBOX,
                       query={"esa_worldcover:product_version": {"eq": "1.0.0"}}).item_collection()
    wc = stackstac.stack(items, assets=["map"], epsg=C.EPSG, resolution=C.RES,
                         bounds_latlon=C.BBOX, dtype="uint8", fill_value=np.uint8(0), rescale=False,
                         resampling=__import__("rasterio").enums.Resampling.mode)
    wc = wc.max("time").squeeze().compute()
    wc = wc.rio.write_crs(C.EPSG).rio.reproject_match(like)
    return wc == 10


def main():
    out = C.OUT
    out.mkdir(parents=True, exist_ok=True)
    arrs = load_years()
    years = sorted(arrs)
    ndmi = xr.concat([arrs[y].sel(band=2) for y in years], dim=pd.Index(years, name="year"))
    forest = forest_mask(ndmi.isel(year=0)).values
    base = ndmi.sel(year=years[0])

    nd = ndmi.transpose("year", "y", "x").values   # (year, y, x)
    damaged = ((base.values[None] - nd) > DROP) & (nd < NDMI_DAMAGED) & forest[None]

    # first year after which the pixel stays damaged in every later year
    first = np.zeros(damaged.shape[1:], dtype="int16")
    stays = np.ones(damaged.shape[1:], dtype=bool)
    for i in range(len(years) - 1, 0, -1):
        stays &= damaged[i]
        first[stays] = years[i]

    px_km2 = (C.RES * C.RES) / 1e6
    forest_km2 = forest.sum() * px_km2
    rows = [{"year": y, "damaged_km2": round(damaged[i].sum() * px_km2, 2),
             "damaged_pct_of_forest": round(100 * damaged[i].sum() / forest.sum(), 1)}
            for i, y in enumerate(years)]
    df = pd.DataFrame(rows)
    df.to_csv(out / "dieback_area_per_year.csv", index=False)
    print(f"Forest area: {forest_km2:.1f} km2")
    print(df.to_string(index=False))

    fd = xr.DataArray(first, coords=base.coords, dims=base.dims).rio.write_crs(C.EPSG)
    fd.rio.to_raster(out / "first_detection_year.tif", compress="deflate")

    # --- figures ---
    n = len(years)
    cols = min(5, n)
    rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(3.2 * cols, 3.4 * rows_), constrained_layout=True)
    for ax, y in zip(np.atleast_1d(axes).ravel(), years):
        im = ax.imshow(ndmi.sel(year=y), cmap="RdYlGn", vmin=-0.2, vmax=0.5)
        ax.set_title(f"NDMI summer {y}")
        ax.axis("off")
    for ax in np.atleast_1d(axes).ravel()[n:]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.6, label="NDMI")
    fig.suptitle("Harz: canopy moisture (Sentinel-2 NDMI), June-August", fontsize=13)
    fig.savefig(out / "fig_ndmi_years.png", dpi=130)
    plt.close(fig)

    det_years = years[1:]
    cmap = ListedColormap(plt.cm.inferno_r(np.linspace(0.15, 0.95, len(det_years))))
    norm = BoundaryNorm(np.arange(det_years[0] - 0.5, det_years[-1] + 1.5), cmap.N)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(np.where(forest, 1, np.nan), cmap="Greens", vmin=0, vmax=3)
    im = ax.imshow(np.where(first > 0, first, np.nan), cmap=cmap, norm=norm)
    fig.colorbar(im, ax=ax, ticks=det_years, label="year of first detection", shrink=0.8)
    ax.set_title("Harz: forest dieback by year of first detection (Sentinel-2)")
    ax.axis("off")
    fig.savefig(out / "fig_first_detection.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(df.year.astype(str), df.damaged_pct_of_forest, color="#b45309")
    ax.set_ylabel("damaged forest (% of forest area)")
    ax.set_title("Harz: share of forest with strong canopy-moisture loss vs. 2017")
    for x, v in zip(df.year.astype(str), df.damaged_pct_of_forest):
        ax.text(x, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "fig_area_per_year.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Figures written to", out)


if __name__ == "__main__":
    main()
