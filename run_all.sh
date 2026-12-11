#!/usr/bin/env bash
# Full pipeline, in order. Geo steps run in "geoenv", torch steps in "torchenv" (see README, Setup).
set -e
cd "$(dirname "$0")"
./run.sh scripts/01_build_composites.py          # Sentinel-2 summer composites, 6 regions x 9 years
./run.sh scripts/02_reference_layers.py          # Hansen loss year, WorldCover forest, Copernicus DEM
./run.sh scripts/03_climate_drivers.py           # DWD summer climate and anomalies
ENV=torchenv ./run.sh scripts/04_build_dataset.py   # stratified pixel samples
ENV=torchenv ./run.sh scripts/05_train_models.py    # RF vs. LSTM, leave-one-region-out
ENV=torchenv ./run.sh scripts/06_predict_maps.py    # 20 m loss-year maps with the best model
./run.sh scripts/07_drivers.py                   # XGBoost + SHAP driver analysis
./run.sh scripts/08_web_map.py                   # docs/ web map for GitHub Pages
