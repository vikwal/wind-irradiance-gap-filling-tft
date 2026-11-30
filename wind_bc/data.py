"""Roh -> verarbeiteter Stationsframe fuer die Wind-Imputation.

Vorlage: solar_bc/data.py. Die Unterschiede stehen im Kopf jeder Funktion;
zusammengefasst sind es vier:

1. **Keine Einheitenumrechnung.** `wind_speed` liegt in m/s vor, nicht in
   J/cm2 je 10 min. Der Faktor 16.667 der Solarseite hat hier kein Analogon.

2. **`label='left'`, nicht `right`.** ERA5 u10/v10 sind Momentanwerte zur
   vollen Stunde, keine Akkumulationen ueber das vorangehende Intervall.
   Empirisch ueber 204 Stationen entschieden (wind/docs/daten.md 4), und es
   ist die Konvention des forecasting_framework, ohne die dessen OLS-Baseline
   nicht vergleichbar waere.

3. **Keine Tag-/Nachtmaske.** Wind laeuft nachts weiter. An ihre Stelle tritt
   eine Plausibilitaets-QC auf der Messung und ein Guard auf der Vorhersage.

4. **Windrichtung wird ZIRKULAER gemittelt.** Arithmetisch in Grad ist beim
   Umbruch 0/360 grob falsch - genau der Fehler, den das forecasting_framework
   an zwei Stellen gefunden und behoben hat (wind/docs/
   kontext_wind_speed_luecken.md 5.2). Die Richtung ist derzeit kein
   Modellziel (WP7), wird aber mitgefuehrt, damit sie es ohne erneuten
   Datenbau werden kann.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .config import (full_index, station_era5_met_path, station_obs_path,
                     station_processed_path)

# Rohspalten des Met-Caches, identisch zum era5_wind_cache des
# forecasting_framework (wind/docs/daten.md 1).
MET_ROH = ["u_wind_10m", "v_wind_10m", "u_wind_100m", "v_wind_100m",
           "wind_gust_10m", "friction_wind", "temp_2m", "pressure",
           "dew_point_2m"]

# Alle abgeleiteten ERA5-Merkmale, die build_station_frame schreibt. Die
# Auswahl fuer das Modell trifft wind/config.yaml (features.era5) - hier wird
# vollstaendig geschrieben, damit eine Merkmalsaenderung keinen Neubau
# erzwingt.
ERA5_ABGELEITET = ["mag10", "mag100", "ratio_100_10", "u10_norm", "v10_norm",
                   "u100_norm", "v100_norm", "dir_shear", "gust_faktor",
                   "dew_dep", "wind_gust_10m", "friction_wind", "temp_2m",
                   "pressure", "era5_dir_sin", "era5_dir_cos"]


def _zirkulaerer_mittelwert(grad: pd.Series, regel: dict) -> pd.Series:
    """Stundenmittel einer Winkelreihe ueber Sinus/Kosinus.

    Arithmetisch in Grad gemittelt ergaeben 350 und 10 Grad den Wert 180 -
    also genau die Gegenrichtung. Ueber die Einheitsvektoren gemittelt ergibt
    es 0 Grad, richtig.
    """
    r = np.deg2rad(pd.to_numeric(grad, errors="coerce"))
    s = np.sin(r).resample("1h", **regel).mean()
    c = np.cos(r).resample("1h", **regel).mean()
    aus = np.rad2deg(np.arctan2(s, c)) % 360.0
    # Bei verschwindender Resultierenden (entgegengesetzte Richtungen, die
    # sich aufheben) ist die mittlere Richtung nicht definiert. Sie hier
    # stehenzulassen waere ein zufaelliger Winkel.
    return aus.where(np.hypot(s, c) > 1e-6)


def load_obs(cfg: dict, sid: str) -> pd.DataFrame:
    """10-min-Messung -> Stundenraster.

    Rueckgabe: ws_obs (m/s), wd_obs (Grad, zirkulaer), n_sub (Zahl der
    10-min-Werte in der Stunde).

    n_sub ist die Grundlage der QC-Schwelle `observations.min_subhourly`.
    Vorgabe 1 reproduziert wind/scripts/wp0_baseline.py bitgenau - dort wurde
    ohne Schwelle gemittelt, und die WP1-Abnahme haengt daran.
    """
    o = cfg["observations"]
    regel = dict(label=o["resample_label"], closed=o["resample_closed"])
    df = pd.read_parquet(station_obs_path(cfg, sid),
                         columns=["wind_speed", "wind_direction"])
    ws = pd.to_numeric(df["wind_speed"], errors="coerce") * float(o["unit_factor"])
    idx = full_index(cfg)
    aus = pd.DataFrame(index=idx)
    aus["ws_obs"] = ws.resample("1h", **regel).mean().reindex(idx)
    aus["n_sub"] = ws.resample("1h", **regel).count().reindex(idx).fillna(0)
    aus["wd_obs"] = _zirkulaerer_mittelwert(df["wind_direction"], regel).reindex(idx)
    return aus


def load_era5_met(cfg: dict, sid: str) -> pd.DataFrame:
    """Met-Cache am Stationsgitterpunkt, auf das Zielraster ausgerichtet.

    KEINE Rasterumsetzung noetig (anders als solar_bc.auf_raster): der Cache
    ist stuendlich und das Zielraster ist stuendlich. Ein blosses reindex.
    """
    d = pd.read_parquet(station_era5_met_path(cfg, sid), columns=MET_ROH)
    return d.reindex(full_index(cfg))


def era5_merkmale(m: pd.DataFrame) -> pd.DataFrame:
    """Abgeleitete ERA5-Merkmale.

    `ratio_100_10`, `mag10`, `friction_wind`, `wind_gust_10m` sind der
    Produktivstand des forecasting_framework (utils/era5_imputation.py
    ERA5_FEATURES) und bleiben identisch definiert - inklusive des Nenners
    `max(mag10, 0.1)`, damit die Baseline nachrechenbar bleibt.

    Der Rest ist der in wind/docs/daten.md 5 nachgemessene Zugewinn:
    Richtungskomponenten als Einheitsvektor (sektorweise Regression ist in der
    MCP-Literatur Standard), Boeenfaktor, Taupunktdifferenz als
    Stabilitaets-/Feuchteproxy, Richtungsscherung zwischen 10 und 100 m als
    Grenzschicht-Stabilitaetsproxy.
    """
    d = pd.DataFrame(index=m.index)
    d["mag10"] = np.hypot(m.u_wind_10m, m.v_wind_10m)
    d["mag100"] = np.hypot(m.u_wind_100m, m.v_wind_100m)
    n10 = d.mag10.clip(lower=0.1)
    n100 = d.mag100.clip(lower=0.1)
    d["ratio_100_10"] = d.mag100 / n10
    d["u10_norm"] = m.u_wind_10m / n10
    d["v10_norm"] = m.v_wind_10m / n10
    d["u100_norm"] = m.u_wind_100m / n100
    d["v100_norm"] = m.v_wind_100m / n100
    # Kreuzprodukt der Einheitsvektoren = Sinus des Drehwinkels zwischen 10
    # und 100 m. Vorzeichenbehaftet und ohne Umbruchproblem, anders als eine
    # Winkeldifferenz in Grad.
    d["dir_shear"] = d.u10_norm * d.v100_norm - d.v10_norm * d.u100_norm
    d["gust_faktor"] = m.wind_gust_10m / n10
    d["dew_dep"] = m.temp_2m - m.dew_point_2m
    d["wind_gust_10m"] = m.wind_gust_10m
    d["friction_wind"] = m.friction_wind
    d["temp_2m"] = m.temp_2m
    d["pressure"] = m.pressure
    # meteorologische Richtung (aus welcher der Wind weht) als Sinus/Kosinus
    d["era5_dir_sin"] = -d.u10_norm
    d["era5_dir_cos"] = -d.v10_norm
    return d


def build_station_frame(cfg: dict, sid: str) -> tuple[pd.DataFrame, dict]:
    """Ein Stationsframe auf dem vollen Zeitraster.

    Spalten
    -------
    ws_obs, wd_obs, n_sub          Messung
    y_valid                        bool - Messwert vorhanden, QC bestanden,
                                   genug 10-min-Werte in der Stunde
    <ERA5_ABGELEITET>              ERA5 am Stationsgitterpunkt
    y_residual, y_faktor           die beiden reparametrisierten Zielformen,
                                   vorgerechnet und mitgeschrieben

    Die Zielformen liegen im Frame und nicht im Trainingscode, damit sie
    genau EINMAL definiert sind und die Rueckrechnung im Auswertecode gegen
    dieselbe Spalte prueft.
    """
    t = cfg["target"]
    obs = load_obs(cfg, sid)
    era = era5_merkmale(load_era5_met(cfg, sid))
    df = pd.concat([obs, era], axis=1)

    ws = df["ws_obs"]
    df["y_valid"] = (ws.notna()
                     & (ws >= float(t["qc_min"])) & (ws <= float(t["qc_max"]))
                     & (df["n_sub"] >= int(cfg["observations"]["min_subhourly"]))
                     & df["mag10"].notna())

    df["y_residual"] = ws - df["mag10"]
    lo, hi = t["factor_clip"]
    nenner = df["mag10"].where(df["mag10"] >= float(t["min_era5_mag"]))
    df["y_faktor"] = (ws / nenner).clip(lo, hi)

    bericht = _station_bericht(sid, df)
    return df, bericht


def _station_bericht(sid: str, df: pd.DataFrame) -> dict:
    """Kennzahlen je Station fuer den Qualitaetsbericht - und die Baseline des
    rohen ERA5 auf GENAU denselben Positionen wie wind/scripts/
    wp0_baseline.py. Die WP1-Abnahme vergleicht diese Zahl."""
    g = df["y_valid"].to_numpy()
    o = df["ws_obs"].to_numpy()[g]
    e = df["mag10"].to_numpy()[g]
    b = dict(station_id=sid, n_gesamt=len(df), n_gueltig=int(g.sum()),
             abdeckung=float(g.mean()),
             n_qc_verworfen=int((df["ws_obs"].notna() & ~df["y_valid"]).sum()))
    if len(o) >= 30:
        d = e - o
        b.update(obs_mittel=float(o.mean()), obs_max=float(o.max()),
                 era5_mittel=float(e.mean()),
                 era5_rmse=float(np.sqrt((d ** 2).mean())),
                 era5_mae=float(np.abs(d).mean()), era5_bias=float(d.mean()),
                 era5_r2=float(1 - (d ** 2).sum() / ((o - o.mean()) ** 2).sum()))
    return b


def has_measurements(df: pd.DataFrame) -> bool:
    return bool(df["y_valid"].any())


def compute_norm_stats(df: pd.DataFrame, cfg: dict) -> dict:
    """Mittelwert und Standardabweichung je Merkmal, PRO STATION.

    Wie bei Solar ueber den vollen Zeitraum, ohne Trainings-/Eval-Split - es
    gibt hier keinen (Imputation, kein Forecasting). Die Standardisierung im
    Datensatz laeuft trotzdem ueber GLOBALE Statistiken (wind_bc.windows), wie
    bei Solar; diese Datei ist die Diagnose, nicht der Produktivweg.
    """
    spalten = list(cfg["features"]["era5"])
    aus = {}
    for c in spalten:
        v = df[c].to_numpy(float)
        aus[c] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))}
    v = df["ws_obs"].to_numpy(float)
    aus["ws_obs"] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))}
    return aus


def save_norm_stats(stats: dict, pfad: str) -> None:
    os.makedirs(os.path.dirname(pfad), exist_ok=True)
    with open(pfad, "w") as f:
        json.dump(stats, f, indent=1)


def write_station_frame(cfg: dict, sid: str, df: pd.DataFrame) -> str:
    p = station_processed_path(cfg, sid)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    df.to_parquet(p)
    return p
