"""Config-Laden fuer das ERA5-Wind-Imputationsmodell.

Bewusst schlanker als solar_bc/config.py: es gibt nur ein Zielraster (1h,
weil ERA5 u10/v10 Stundenmomentanwerte sind und es keine sub-stuendliche
Quelle gibt), also keine Aufloesungs-Fallunterscheidung.
"""

from __future__ import annotations

import os
import re
import string

import pandas as pd
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CONFIG = os.path.join(REPO, "wind", "config.yaml")

# Platzhalter in cfg["paths"], damit dieselbe Config auf mehreren Hosts gilt.
# Anlass (2026-08-24): die HPO v2 laeuft auf drei Rechnern, und derselbe
# Datenbestand haengt dort an verschiedenen Stellen -
#
#   w-lambdablade1  /mnt/nvme1/synthetic/...          (lokal, NVMe)
#   w-lambdablade2  /mnt/lambda1/nvme1/synthetic/...  (NFS von lambdablade1)
#   w-lambda-vector /mnt/lambda1/nvme1/synthetic/...  (NFS von lambdablade1)
#
# Ohne Platzhalter braeuchte L1 entweder eine eigene Config - die dann
# auseinanderlaeuft - oder einen Symlink unter /mnt, der root verlangt.
# Die Vorgaben unten sind die Werte von L2/WS; nur auf L1 muss
# WIND_DATEN_WURZEL gesetzt werden.
_PFAD_VORGABEN = {
    "WIND_DATEN_WURZEL": "/mnt/lambda1/nvme1",
    "WIND_HOME": os.path.expanduser("~"),
    "WIND_REPO": REPO,
}

_STATION_RE = re.compile(r"Station_(\d{5})\.parquet$")


def load_config(path: str = DEFAULT_CONFIG) -> dict:
    """Laedt wind/config.yaml. period.end ist ein KALENDERTAG; das Raster
    reicht bis 23:00 dieses Tages, wie bei Solar. `_basis` ist das Verzeichnis
    der Config - relative Pfade in der Config (gaps.empirical_gap_csv) haengen
    daran, nicht am Arbeitsverzeichnis."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    per = cfg["period"]
    per["start"] = pd.Timestamp(per["start"], tz="UTC")
    per["end"] = pd.Timestamp(per["end"], tz="UTC") + pd.Timedelta(hours=23)
    cfg["_basis"] = os.path.dirname(os.path.abspath(path))
    # ${WIND_DATEN_WURZEL} & Co. aufloesen. `safe_substitute` laesst
    # unbekannte Platzhalter STEHEN statt zu werfen - ein Tippfehler wuerde
    # sonst als "Verzeichnis fehlt" auftauchen, weit weg von der Ursache.
    umgeb = {**_PFAD_VORGABEN,
             **{k: v for k, v in os.environ.items() if k.startswith("WIND_")}}
    cfg["paths"] = {k: string.Template(str(v)).safe_substitute(umgeb)
                    for k, v in cfg["paths"].items()}
    offen = [f"{k}={v}" for k, v in cfg["paths"].items() if "$" in v]
    if offen:
        raise ValueError(
            f"unaufgeloeste Platzhalter in paths: {offen}. Bekannt sind "
            f"{sorted(_PFAD_VORGABEN)}, dazu alles aus der Umgebung mit "
            "Praefix WIND_.")
    if str(cfg.get("resolution", "1h")) != "1h":
        raise ValueError(
            f"resolution {cfg['resolution']} - wind_bc kennt nur '1h'. ERA5 "
            "u10/v10 sind Stundenmomentanwerte, ein feineres Raster muesste "
            "die Zwischenstruktur erfinden (wind/config.yaml, resolution).")
    return cfg


def full_index(cfg: dict) -> pd.DatetimeIndex:
    return pd.date_range(cfg["period"]["start"], cfg["period"]["end"],
                         freq="1h", tz="UTC")


def station_obs_path(cfg: dict, sid: str) -> str:
    return os.path.join(cfg["paths"]["obs_wind"], f"Station_{sid}.parquet")


def station_era5_met_path(cfg: dict, sid: str) -> str:
    return os.path.join(cfg["paths"]["era5_met"], f"Station_{sid}.parquet")


def station_processed_path(cfg: dict, sid: str) -> str:
    return os.path.join(cfg["paths"]["processed"], f"Station_{sid}.parquet")


def _station_ids_in(dirpath: str) -> set:
    return {m.group(1) for f in os.listdir(dirpath)
            if (m := _STATION_RE.match(f))}


def candidate_station_ids(cfg: dict) -> list:
    """Stationen mit Messdatei UND Met-Cache-Datei.

    Anders als bei Solar ist das fast der volle Bestand: 204 von 205
    Messstationen haben einen Met-Cache (es fehlt nur 14138, ohne
    Koordinaten). Der Vorfilter auf tatsaechlich vorhandene MESSWERTE ist bei
    Wind praktisch wirkungslos - alle 205 Stationen messen (docs/daten.md 2).
    """
    return sorted(_station_ids_in(cfg["paths"]["obs_wind"])
                  & _station_ids_in(cfg["paths"]["era5_met"]))
