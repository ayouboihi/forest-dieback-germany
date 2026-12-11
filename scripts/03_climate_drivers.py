"""Step 3: summer (JJA) climate per region from the DWD 1 km grids (Climate Data Center).

Variables: precipitation (mm), mean air temperature (0.1 degC in the files), de Martonne drought index.
For every region and year 1991-2025 the grid cells inside the region box are averaged; anomalies are
computed against the 1991-2020 normal period. Output: data/climate/climate_jja.csv
"""
import gzip
import io
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from pyproj import Transformer

from src import config as C

BASE = "https://opendata.dwd.de/climate_environment/CDC/grids_germany/seasonal"
VARS = {
    "precip_mm": ("precipitation", "precipitation", 1.0),
    "tmean_c": ("air_temperature_mean", "air_temp_mean", 0.1),
    "drought_idx": ("drought_index", "drought_index", 1.0),
}
YEARS = range(1991, C.YEARS[-1] + 1)
CACHE = C.DATA / "dwd"


def read_grid(folder: str, stem: str, year: int):
    f = CACHE / folder / f"{stem}_{year}14.asc.gz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BASE}/{folder}/14_JJA/grids_germany_seasonal_{stem}_{year}14.asc.gz"
        try:
            urllib.request.urlretrieve(url, f)
        except urllib.error.HTTPError:      # e.g. drought index only exists from 2000
            return None, None
    with gzip.open(f, "rt") as fh:
        head = [next(fh) for _ in range(6)]
        meta = {l.split()[0].upper(): float(l.split()[1]) for l in head}
        arr = np.loadtxt(io.StringIO(fh.read()), dtype="float32")
    arr[arr == meta["NODATA_VALUE"]] = np.nan
    return arr, meta


def region_window(meta, bbox):
    tr = Transformer.from_crs(4326, 31467, always_xy=True)
    xs, ys = tr.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    size, x0 = meta["CELLSIZE"], meta["XLLCORNER"]
    ytop = meta["YLLCORNER"] + meta["NROWS"] * size
    c0, c1 = int((min(xs) - x0) // size), int((max(xs) - x0) // size) + 1
    r0, r1 = int((ytop - max(ys)) // size), int((ytop - min(ys)) // size) + 1
    return slice(r0, r1), slice(c0, c1)


def main():
    rows = []
    for year in YEARS:
        vals = {}
        for key, (folder, stem, scale) in VARS.items():
            arr, meta = read_grid(folder, stem, year)
            for rid, reg in C.REGIONS.items():
                if arr is None:
                    vals.setdefault(rid, {})[key] = np.nan
                    continue
                rs, cs = region_window(meta, reg["bbox"])
                vals.setdefault(rid, {})[key] = float(np.nanmean(arr[rs, cs]) * scale)
        for rid, v in vals.items():
            rows.append({"region": rid, "year": year, **v})
        print(year, "ok", flush=True)

    df = pd.DataFrame(rows)
    normal = df[df.year.between(1991, 2020)].groupby("region")[list(VARS)].mean()
    for key in VARS:
        df[f"{key}_anom"] = df[key] - df.region.map(normal[key])
    df["precip_pct_of_normal"] = 100 * df.precip_mm / df.region.map(normal["precip_mm"])
    out = C.DATA / "climate"
    out.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(out / "climate_jja.csv", index=False)
    print(df[df.year >= 2017].pivot(index="year", columns="region", values="tmean_c_anom").round(1))


if __name__ == "__main__":
    main()
