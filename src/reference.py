"""Reference and ancillary layers on each region's 20 m Sentinel-2 grid.

- Hansen Global Forest Change v1.13: year of tree-cover loss 2001-2025 (independent labels)
- ESA WorldCover 2020: tree-cover mask (class 10)
- Copernicus DEM GLO-30: elevation, slope, northness
"""
import math

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import rioxarray  # noqa: F401
import stackstac
import xarray as xr
from rasterio.enums import Resampling

from . import config as C

HANSEN = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/Hansen_GFC-2025-v1.13_{layer}_{tile}.tif"


def hansen_tile(lon: float, lat: float) -> str:
    top = math.ceil(lat / 10) * 10
    left = math.floor(lon / 10) * 10
    return f"{abs(top):02d}{'N' if top >= 0 else 'S'}_{abs(left):03d}{'E' if left >= 0 else 'W'}"


def template(region: str) -> xr.DataArray:
    """The region grid, taken from its 2017 composite."""
    return rioxarray.open_rasterio(C.composite_path(region, C.YEARS[0])).isel(band=0)


def hansen(region: str, layer: str, like: xr.DataArray) -> xr.DataArray:
    lon0, lat0, lon1, lat1 = C.REGIONS[region]["bbox"]
    url = HANSEN.format(layer=layer, tile=hansen_tile((lon0 + lon1) / 2, (lat0 + lat1) / 2))
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        da = rioxarray.open_rasterio(f"/vsicurl/{url}").isel(band=0)
        da = da.rio.clip_box(lon0 - 0.01, lat0 - 0.01, lon1 + 0.01, lat1 + 0.01).load()
    return da.rio.reproject_match(like, resampling=Resampling.nearest)


def _pc_stack(collection, asset, region, like, dtype, resampling, query=None):
    reg = C.REGIONS[region]
    cat = pystac_client.Client.open(C.STAC_URL, modifier=planetary_computer.sign_inplace)
    kw = {"query": query} if query else {}
    items = cat.search(collections=[collection], bbox=reg["bbox"], **kw).item_collection()
    da = stackstac.stack(items, assets=[asset], epsg=reg["epsg"], resolution=C.RES,
                         bounds_latlon=reg["bbox"], dtype=dtype, rescale=False,
                         fill_value=np.dtype(dtype).type(0), resampling=resampling)
    da = da.max("time").squeeze().compute().rio.write_crs(reg["epsg"])
    return da.rio.reproject_match(like)


def worldcover_forest(region: str, like: xr.DataArray) -> xr.DataArray:
    wc = _pc_stack("esa-worldcover", "map", region, like, "uint8", Resampling.mode,
                   {"esa_worldcover:product_version": {"eq": "1.0.0"}})
    return (wc == 10).astype("uint8")


def terrain(region: str, like: xr.DataArray) -> dict:
    dem = _pc_stack("cop-dem-glo-30", "data", region, like, "float32", Resampling.bilinear).astype("float32")
    dy, dx = np.gradient(dem.values, C.RES)
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    aspect = np.arctan2(-dx, dy)              # radians, 0 = north
    northness = np.cos(aspect)
    mk = lambda a: xr.DataArray(a.astype("float32"), coords=like.coords, dims=like.dims)
    return {"elevation": dem, "slope": mk(slope), "northness": mk(northness)}


def build(region: str) -> xr.Dataset:
    like = template(region)
    like = like.drop_vars([c for c in like.coords if c not in ("x", "y", "spatial_ref")])
    layers = {
        "lossyear": hansen(region, "lossyear", like).astype("uint8"),      # 0 = no loss, n = 2000 + n
        "treecover2000": hansen(region, "treecover2000", like).astype("uint8"),
        "forest": worldcover_forest(region, like),
        **terrain(region, like),
    }
    ds = xr.Dataset({k: _clean(v, like) for k, v in layers.items()})
    return ds.rio.write_crs(C.REGIONS[region]["epsg"])


def _clean(da: xr.DataArray, like: xr.DataArray) -> xr.DataArray:
    """Drop scalar/extra coords so every layer shares exactly the template's x/y."""
    da = da.squeeze(drop=True)
    da.attrs = {}
    da = da.drop_vars([c for c in da.coords if c not in ("x", "y")])
    return da.assign_coords(x=like.x.values, y=like.y.values)
