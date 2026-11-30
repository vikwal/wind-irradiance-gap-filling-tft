# Gap filling of station wind speed and irradiance with a masked TFT

Code for the paper

> V. Walter and A. Wagner, "Filling long gaps in wind and irradiance records with a global
> temporal fusion transformer," 2026.

One global temporal fusion transformer (TFT) per resource, converted from
forecasting to masked imputation, fills gaps in the ten-minute records of the
German Weather Service (DWD). The gap-free covariate is ERA5 for wind speed and
CAMS plus ERA5 for global and diffuse horizontal irradiance (GHI, DHI). The
gap-filled series are published separately:
[doi:10.5281/zenodo.22831189](https://doi.org/10.5281/zenodo.22831189).

Code comments and log messages are in German.

## Layout

| Path | Content |
|---|---|
| `solar_bc/tft_imputer.py` | TFT imputer used for both resources (bidirectional encoder, attention without causal mask, output at every step) |
| `solar_bc/vendor/tft_forecasting.py` | unchanged TFT building blocks (GLU, GRN, variable selection, attention) |
| `solar_bc/windows.py`, `wind_bc/windows.py` | window datasets: artificial gaps, masks, neighbor channels, target form |
| `solar_bc/data.py`, `wind_bc/data.py` | loading and quality control of measurements and covariates |
| `solar_bc/folds.py`, `wind_bc/folds.py` | (station, day) folds and test cells |
| `solar_bc/luecken.py` | empirical gap-length distribution and tiling of long gaps |
| `solar_bc/hpo.py`, `wind_bc/hpo.py` | hyperparameter search spaces |
| `solar_bc/gru_imputer.py` | bidirectional GRU baseline |
| `scripts/`, `wind/scripts/` | drivers for irradiance and wind (see below) |
| `auswertung/` | evaluation: per-station metrics, median skill, figures, tables |
| `config.yaml`, `wind/config.yaml` | configuration of the irradiance and wind pipelines |

## Pipeline

| Step | Irradiance | Wind speed |
|---|---|---|
| Build per-station frames, QC | `scripts/wp1_build_dataset.py` | `wind/scripts/wp1_build_dataset.py` |
| Gap-length distribution | `scripts/wp1_gap_distribution.py` | (in `wind/scripts/wp1_build_dataset.py`) |
| Hyperparameter search (Optuna) | `scripts/hpo_tft.py` | `wind/scripts/hpo_wind_tft.py` |
| Final run: folds, test model, full model | `scripts/final_solar_tft.py` | `wind/scripts/final_wind_tft.py` |
| Pointwise baselines | `scripts/baselines.py`, `scripts/baselines_solar_punktweise.py`, `scripts/zusatz/nachbar_gbm_solar.py` | `wind/scripts/wp0_baseline.py`, `wind/scripts/wp2_baseline_preds.py` |
| Bi-GRU baseline | `scripts/zusatz/dong_gru_solar.py` | `scripts/zusatz/dong_gru_wind.py` |
| Unseen stations | `scripts/lso_bewerten_solar.py` | `wind/scripts/lso_bewerten.py` |
| Neighbor dropout | `scripts/zusatz/nachbar_dropout_solar_station.py` | `wind/scripts/zusatz/nachbar_dropout_wind_station.py` |
| Block bootstrap | `scripts/zusatz/bootstrap_ki.py` | `wind/scripts/zusatz/bootstrap_ki.py` |
| Fill the real gaps | `scripts/impute_solar.py` | `wind/scripts/impute_wind.py` |
| Tables and figures | `scripts/auswertung.py`, `scripts/abb_ieee.py` | same |

The paper's runs are Optuna trial 135 (irradiance) and trial 71 with wind
direction (wind). Example:

```sh
export SOLAR_DATEN_WURZEL=/path/to/data WIND_DATEN_WURZEL=/path/to/data
export OPTUNA_STORAGE=sqlite:///results/study.db   # or a PostgreSQL URL
python scripts/final_solar_tft.py --trial best --phase trainval --fold 0 \
    --fenster-pro-station 0 --epochen-fest 3 --out-dir <dir>
python wind/scripts/final_wind_tft.py --trial best --phase alles
```

## Data

The code expects the inputs as per-station files below
`$SOLAR_DATEN_WURZEL` / `$WIND_DATEN_WURZEL` (paths in the two
`config.yaml`). They are not part of this repository and come from:

- DWD Climate Data Center, ten-minute station observations of wind and
  radiation: <https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/10_minutes/>
- ERA5 single levels (Copernicus Climate Data Store)
- CAMS solar radiation time series (Copernicus Atmosphere Monitoring Service),
  requested at the station coordinates and at the ring points
- Copernicus GLO-30 elevation model for terrain descriptors

Some helper scripts contain absolute paths of the original compute
environment (`/mnt/...`). Adjust them or pass the paths as arguments.

## Environment

Python 3.12, PyTorch 2.7 (CUDA 12.8). See `requirements.txt`.

## License

MIT, see `LICENSE`.
