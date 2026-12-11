"""Step 2: reference labels (Hansen forest loss) and ancillary layers (forest mask, terrain) per region.

Writes data/reference/<region>.tif (float32, 6 bands, same 20 m grid as the composites):
  1 lossyear (0 = none, n = 2000 + n)  2 treecover2000 (%)  3 forest (WorldCover tree cover)
  4 elevation (m)  5 slope (deg)  6 northness (cos aspect)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import rasterio

from src import config as C
from src.features import REF_LAYERS, grid_profile, reference_path
from src.reference import build


if __name__ == "__main__":
    for region in sys.argv[1:] or list(C.REGIONS):
        target = reference_path(region)
        if target.exists():
            print(f"{region}: already done")
            continue
        if not C.composite_path(region, C.YEARS[0]).exists():
            print(f"{region}: composite missing, skipped")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        ds = build(region)
        arr = np.stack([ds[k].values.astype("float32") for k in REF_LAYERS])
        prof = grid_profile(region)
        prof.update(count=len(REF_LAYERS), dtype="float32", nodata=None, compress="deflate", predictor=3)
        with rasterio.open(target, "w", **prof) as dst:
            dst.write(arr)
            dst.descriptions = tuple(REF_LAYERS)
        f = ds.forest.values == 1
        loss = (ds.lossyear.values >= 18) & f
        print(f"{region}: forest {f.mean()*100:.0f}% of area, Hansen loss 2018-2025 on "
              f"{loss.sum()/max(f.sum(),1)*100:.1f}% of forest, elevation "
              f"{float(ds.elevation.min()):.0f}-{float(ds.elevation.max()):.0f} m", flush=True)
