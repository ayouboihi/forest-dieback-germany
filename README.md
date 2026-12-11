# Waldsterben 2.0: mapping and explaining forest loss in Germany's low mountains with Sentinel-2 and deep learning (2018-2025)

Since the drought summers of 2018-2020, Germany has lost more forest than at any time since records began, mostly
spruce killed by drought and the European spruce bark beetle (*Ips typographus*). This project maps **when** forest was
lost at 20 m resolution across six low-mountain regions and asks **why** some stands died while others survived.

**[Interactive map](https://ayouboihi.github.io/forest-dieback-germany/)** · Sentinel-2 · LSTM vs. Random Forest · XGBoost + SHAP · fully reproducible from open data

![Forest loss maps](outputs/fig_maps_all_regions.png)

## Key results

| Region | Forest 2017 (km²) | Lost 2018-2025 (km²) | Share lost |
|---|---:|---:|---:|
| Harz | 228 | 137 | **60 %** |
| Sauerland (Arnsberger Wald) | 174 | 71 | **41 %** |
| Thüringer Wald | 249 | 31 | 13 % |
| Bayerischer Wald | 201 | 16 | 8 % |
| Nordschwarzwald | 257 | 19 | 7 % |
| Pfälzerwald | 304 | 7 | 2 % |
| **All six regions** | **1,411** | **281** | **20 %** |

- **Two waves.** In the north (Harz, Sauerland) the loss came in 2019-2021, right after the 2018-2020 droughts, and
  had almost stopped by 2023 because most spruce were gone. In the Thüringer Wald, the Black Forest and the
  Bavarian Forest the main wave came later, in 2023-2024.
- **The deep-learning model maps loss areas without bias.** On regions it never saw during training, the LSTM
  reaches an F1 of 0.73 for forest loss, and the mapped loss area is 99 % of the reference area. The Random Forest
  underestimates the area by 42 %.
- **Spread from neighbours and stand type are the main drivers.** A stand is much more likely to be lost when the
  forest within 300 m was already lost the year before (bark-beetle spread), and when it is a dense conifer stand
  (low SWIR reflectance in 2017). The risk is highest at 250-700 m elevation, where spruce grows outside its
  natural range, and it drops in the high montane zone.

![Cumulative loss](outputs/fig_cumulative_loss.png)

## Data (all open)

| Data | Use | Source |
|---|---|---|
| Sentinel-2 L2A, 2017-2025 (June-August) | 10 spectral bands at 20 m, cloud-masked with the scene classification, median summer composite per year | ESA Copernicus via [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) |
| Hansen Global Forest Change v1.13 | year of tree-cover loss (training labels and reference) | [Hansen et al. 2013, UMD](https://glad.earthengine.app/view/global-forest-change) |
| ESA WorldCover 2020 | forest mask | [ESA](https://esa-worldcover.org/) |
| Copernicus DEM GLO-30 | elevation, slope, northness | ESA / Copernicus |
| DWD gridded climate (1 km) | summer temperature, precipitation and drought index; anomalies vs. 1991-2020 | [DWD Climate Data Center](https://opendata.dwd.de/climate_environment/CDC/grids_germany/seasonal/) |

The six study regions (each about 17 × 18 km) cover the main dieback hotspots and a range of climates (from
the dry Pfälzerwald to the wet Black Forest) and elevations (170-1,450 m).

## Method

```
Sentinel-2 L2A ──► cloud mask (SCL) ──► median summer composite per year (10 bands, 20 m)
                                         │  + NDVI, NDMI, NBR, red-edge NDRE
                                         ▼
                       per-pixel time series 2017-2025 (9 years × 18 features)
                                         │
       Hansen loss year (labels) ──►  LSTM / Random Forest  ──► year of forest loss, 20 m
                                         │
   DWD climate + DEM + neighbourhood ──► XGBoost hazard model ──► SHAP: what drives loss?
```

1. **Composites** ([`01`](scripts/01_build_composites.py)). For every region and summer, all Sentinel-2 scenes with
   < 40 % clouds are stacked. Clouds, shadows and snow are masked with the scene classification layer, and the
   +1000 reflectance offset of processing baseline 04.00 (from January 2022) is removed so that all years are comparable.
2. **Reference layers** ([`02`](scripts/02_reference_layers.py)). Hansen loss year, WorldCover forest and terrain
   resampled to the same 20 m grid. Pixels that were already lost before 2018 are excluded.
3. **Climate** ([`03`](scripts/03_climate_drivers.py)). DWD summer grids averaged per region, as anomalies vs. 1991-2020.
4. **Training samples** ([`04`](scripts/04_build_dataset.py)). Up to 3,000 pixels per class (no loss, loss in 2018, …,
   loss in 2025) per region, plus a random sample of 20,000 pixels per region with the true class frequencies.
5. **Models** ([`05`](scripts/05_train_models.py)).
   - A bidirectional **LSTM** over the yearly sequence ([`src/models.py`](src/models.py)), and a Random Forest
     on the same flattened features.
   - Both are trained class-balanced. Their probabilities are then re-weighted to the true class frequencies,
     otherwise rare forest loss would be strongly over-predicted.
   - **Leave-one-region-out validation:** each region is predicted by a model trained only on the other five.
6. **Maps** ([`06`](scripts/06_predict_maps.py)). Wall-to-wall prediction with the best model, as GeoTIFFs in
   [`outputs/maps/`](outputs/maps).
7. **Drivers** ([`07`](scripts/07_drivers.py)).
   - Every forest pixel still standing at the start of a year is one observation (331,607 pixel-years).
   - The target is "lost in that year". Features: climate of the year and the year before, the cumulative rain
     deficit, the share of forest lost nearby, terrain, and the 2017 canopy spectra.
   - An XGBoost model, explained with SHAP.
8. **Web map** ([`08`](scripts/08_web_map.py)). Leaflet page in [`docs/`](docs).

## Validation

Every score below is for a region the model **never saw** during training, averaged over the six regions.

| | LSTM | Random Forest |
|---|---:|---:|
| Loss F1, representative sample | **0.73** | 0.60 |
| Loss precision / recall | 0.74 / 0.72 | 0.81 / 0.49 |
| Mapped loss area / reference area | **0.99** | 0.58 |
| Loss year exact (balanced sample) | **65 %** | 62 % |
| Loss year within ±1 year (balanced sample) | **88 %** | 84 % |

The LSTM is better in all six regions. Per-region scores are in
[`outputs/validation_leave_one_region_out.csv`](outputs/validation_leave_one_region_out.csv). Scores are highest
where loss is common (Harz F1 0.92, Sauerland 0.90) and lowest where it is rare and scattered (Pfälzerwald 0.50).

![Confusion matrices](outputs/fig_confusion_matrices.png)

## What drives forest loss?

![SHAP drivers](outputs/fig_drivers_shap.png)

The hazard model predicts loss in unseen regions with a mean AUC of 0.74 (0.66-0.79).

- **Neighbourhood loss** has the largest effect. Once more than ~10 % of the forest within 300 m is gone, the risk
  rises steeply. This is the spatial signature of bark-beetle outbreaks spreading from stand to stand.
- **Stand type:** a low SWIR (B11) reflectance in 2017, typical of dense, dark conifer canopies, strongly
  increases the risk. Broadleaf stands (bright in SWIR) were rarely lost.
- **Elevation:** the risk peaks at 250-700 m, below the natural range of spruce, and falls in the high montane zone.
- **Climate needs care.** The cumulative rain deficit seems to *lower* the risk. This is not a real effect. In the
  later, drier years most susceptible spruce had already died, so fewer vulnerable trees were left (depletion).
  Climate is also only available per region (6 regions × 8 years), so its effect cannot be separated well from
  regional differences. A stand-level climate signal (e.g. soil moisture from the UFZ drought monitor) is the
  obvious next step.

![Driver dependence](outputs/fig_drivers_dependence.png)

## Limitations

- **Labels:** the labels come from Hansen GFC, a Landsat product at 30 m. The model therefore learns
  "stand-replacing loss as Hansen sees it" (mostly salvage logging after beetle attack), not standing dead trees,
  and Hansen's own errors carry over.
- **Summer composites:** one composite per year gives the year of loss, not the month. Dense time series
  (e.g. every 10 days) would allow earlier, in-season detection.
- **No species map:** tree species are only inferred from the spectra. A species map (e.g. the Thünen tree
  species map) would sharpen the driver analysis.

## Reproduce

```bash
conda env create -f environment.yml && conda activate forest-dieback
python scripts/01_build_composites.py    # ~3 h for 6 regions × 9 years, streams data from Planetary Computer
python scripts/02_reference_layers.py
python scripts/03_climate_drivers.py
python scripts/04_build_dataset.py
python scripts/05_train_models.py        # ~30 min on CPU
python scripts/06_predict_maps.py
python scripts/07_drivers.py
python scripts/08_web_map.py
pytest -q
```

No account or API key is needed: all data are streamed from public endpoints. Study regions, years and season are
set in [`src/config.py`](src/config.py), so adding a new region is one line. (`run.sh` / `run_all.sh` are
helpers for running the steps on Windows without activating conda.)

## Repository

```
src/        config, Sentinel-2 compositing, reference layers, features, models
scripts/    the eight pipeline steps
outputs/    figures, CSV results, 20 m loss-year GeoTIFFs (outputs/maps)
docs/       interactive web map (GitHub Pages)
tests/      unit tests (run in GitHub Actions)
```

## Author

**Ayoub Oihi** · M.Sc. Environmental Geomatics · remote sensing, GIS, machine learning ·
[ayouboihi.github.io/ayouboihi-site](https://ayouboihi.github.io/ayouboihi-site/)

Data credits: Copernicus Sentinel data 2017-2025 (ESA); Hansen/UMD/Google/USGS/NASA; ESA WorldCover; Deutscher Wetterdienst.
Code: MIT License.
