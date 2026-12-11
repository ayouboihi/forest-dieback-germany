"""Step 1: yearly summer Sentinel-2 composites (10 bands, 20 m) for every region, 2017-2025.

Usage (from the project root, with the geoenv environment active):
    python scripts/01_build_composites.py                 # all regions, all years
    python scripts/01_build_composites.py harz pfaelzerwald
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rioxarray  # noqa: F401  (registers the .rio accessor)

from src import config as C
from src.sentinel2 import composite


def build(region: str):
    for year in C.YEARS:
        target = C.composite_path(region, year)
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        da = composite(region, year)
        da = da.rio.write_crs(C.REGIONS[region]["epsg"]).rio.write_nodata(-1)
        da.attrs["long_name"] = tuple(C.REFL_BANDS)
        da.rio.to_raster(target, compress="deflate", predictor=2, tiled=True)
        print(f"{region} {year}: {da.attrs['n_scenes']} scenes, median obs/pixel "
              f"{da.attrs['median_obs']}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    regions = sys.argv[1:] or list(C.REGIONS)
    for r in regions:
        try:
            build(r)
        except Exception as e:  # keep going with the other regions
            print(f"{r}: FAILED -> {e}", flush=True)
