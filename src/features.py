"""Turn the yearly composites + reference layers of one region into per-pixel time series.

Per year (2017-2025) and pixel: 10 reflectance bands + NDVI, NDMI, NBR, NDRE = 14 features.
Label (from Hansen GFC v1.13): 0 = forest without loss 2018-2025, k = loss in year 2017 + k (k = 1..8).

Only numpy + rasterio are used here, so this module works in any environment.
"""
import numpy as np
import rasterio

from . import config as C

FEATURES, LOSS_YEARS, CLASSES = C.FEATURES, C.LOSS_YEARS, C.CLASSES
REF_LAYERS = ["lossyear", "treecover2000", "forest", "elevation", "slope", "northness"]


def _nd(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def load_year(region: str, year: int) -> np.ndarray:
    """(14, H, W) float32: reflectance 0-1 and four indices; missing = NaN."""
    with rasterio.open(C.composite_path(region, year)) as src:
        a = src.read().astype("float32")
    a[a < 0] = np.nan
    a /= 10000.0
    b = dict(zip(C.REFL_BANDS, a))
    ind = [_nd(b["B08"], b["B04"]), _nd(b["B08"], b["B11"]), _nd(b["B08"], b["B12"]), _nd(b["B8A"], b["B05"])]
    return np.concatenate([a, np.stack(ind)]).astype("float32")


def load_cube(region: str) -> np.ndarray:
    """(T, F, H, W) float32 cube for all years."""
    return np.stack([load_year(region, y) for y in C.YEARS])


def reference_path(region: str):
    return C.DATA / "reference" / f"{region}.tif"


def load_reference(region: str) -> dict:
    with rasterio.open(reference_path(region)) as src:
        arr = src.read()
    return dict(zip(REF_LAYERS, arr))


def grid_profile(region: str) -> dict:
    with rasterio.open(C.composite_path(region, C.YEARS[0])) as src:
        return src.profile.copy()


def masks_and_labels(ref: dict):
    """Baseline forest mask (forest in 2017) and the loss-year label."""
    loss = ref["lossyear"].astype("int16")
    forest = (ref["forest"] == 1) & (ref["treecover2000"] >= 30) & ((loss == 0) | (loss >= 18))
    label = np.where((loss >= 18) & (loss <= 25), loss - 17, 0).astype("int8")
    return forest, label
