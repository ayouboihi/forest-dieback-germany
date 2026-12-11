"""Search Sentinel-2 L2A on Microsoft Planetary Computer and build cloud-free seasonal composites."""
import numpy as np
import planetary_computer
import pystac_client
import stackstac
import xarray as xr

from . import config as C


def search(bbox, year: int):
    catalog = pystac_client.Client.open(C.STAC_URL, modifier=planetary_computer.sign_inplace)
    return catalog.search(
        collections=[C.S2_COLLECTION],
        bbox=bbox,
        datetime=f"{year}-{C.SEASON[0]}/{year}-{C.SEASON[1]}",
        query={"eo:cloud_cover": {"lt": C.MAX_CLOUD}},
    ).item_collection()


def composite(region: str, year: int) -> xr.DataArray:
    """Median summer composite of the 10 reflectance bands, int16 (reflectance x 10000).

    Band order follows config.REFL_BANDS. Cloud, shadow and snow pixels are masked with SCL.
    The +1000 offset of processing baseline >= 04.00 (from 25 Jan 2022) is removed.
    """
    reg = C.REGIONS[region]
    items = search(reg["bbox"], year)
    if len(items) == 0:
        raise RuntimeError(f"No Sentinel-2 scenes for {region} {year}")
    da = stackstac.stack(
        items, assets=C.BANDS, epsg=reg["epsg"], resolution=C.RES,
        bounds_latlon=reg["bbox"], dtype="float32", fill_value=np.float32(np.nan),
        rescale=False, chunksize=1024,
    )
    newer = da.time >= np.datetime64("2022-01-25")
    refl = da.sel(band=C.REFL_BANDS)
    refl = xr.where(newer, (refl - 1000).clip(min=0), refl)
    valid = da.sel(band="SCL").isin(C.SCL_VALID)
    med = refl.where(valid).median(dim="time", skipna=True).compute()
    n_obs = int(np.median(valid.sum("time").compute().values))
    out = med.fillna(-1).round().astype("int16")
    out.attrs.update(year=year, n_scenes=len(items), median_obs=n_obs)
    return out


def indices(stack: xr.DataArray) -> dict:
    """Spectral indices from a composite with bands in config.REFL_BANDS order (int16 x 10000)."""
    b = {name: stack.isel(band=i).astype("float32") / 10000.0 for i, name in enumerate(C.REFL_BANDS)}
    nd = lambda a, c: (a - c) / (a + c)
    return {
        "ndvi": nd(b["B08"], b["B04"]),
        "ndmi": nd(b["B08"], b["B11"]),          # canopy water: very sensitive to dying conifers
        "nbr": nd(b["B08"], b["B12"]),           # normalized burn / disturbance ratio
        "ndre": nd(b["B8A"], b["B05"]),          # red-edge: chlorophyll / early stress
    }
