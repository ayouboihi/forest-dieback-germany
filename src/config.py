"""Project settings: study regions, years, bands and paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

# Six low-mountain forest regions that cover the main German dieback hotspots and
# a range of climates, elevations and tree species. Each box is ~17 x 18 km.
# (lon_min, lat_min, lon_max, lat_max), WGS84
REGIONS = {
    "harz":             {"name": "Harz",             "bbox": (10.50, 51.72, 10.75, 51.88), "epsg": 32632},
    "sauerland":        {"name": "Sauerland (Arnsberger Wald)", "bbox": (8.05, 51.36, 8.30, 51.52), "epsg": 32632},
    "thueringer_wald":  {"name": "Thüringer Wald",   "bbox": (10.55, 50.62, 10.80, 50.78), "epsg": 32632},
    "pfaelzerwald":     {"name": "Pfälzerwald",      "bbox": (7.75, 49.28, 8.00, 49.44),   "epsg": 32632},
    "schwarzwald":      {"name": "Nordschwarzwald",  "bbox": (8.20, 48.45, 8.45, 48.61),   "epsg": 32632},
    "bayerischer_wald": {"name": "Bayerischer Wald", "bbox": (13.35, 48.88, 13.60, 49.04), "epsg": 32633},
}

RES = 20                              # metres (native resolution of the red-edge and SWIR bands)
YEARS = list(range(2017, 2026))       # 2017 = pre-drought baseline
SEASON = ("06-01", "08-31")           # peak growing season
MAX_CLOUD = 40                        # % scene cloud cover for the search

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_COLLECTION = "sentinel-2-l2a"
REFL_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
BANDS = REFL_BANDS + ["SCL"]

# Sentinel-2 Scene Classification classes kept as valid observations:
# 4 = vegetation, 5 = bare soil, 6 = water, 7 = unclassified
SCL_VALID = [4, 5, 6, 7]


def composite_path(region: str, year: int) -> Path:
    return DATA / "composites" / region / f"s2_summer_{year}.tif"

# Per-year model inputs and the loss-year classes (label from Hansen GFC: 0 = no loss, k = loss in 2017 + k)
FEATURES = REFL_BANDS + ["ndvi", "ndmi", "nbr", "ndre"]
LOSS_YEARS = YEARS[1:]
CLASSES = ["no loss"] + [str(y) for y in LOSS_YEARS]
