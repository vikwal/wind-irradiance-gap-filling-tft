"""Config-Laden fuer das ERA5-Solar-Imputationsmodell.

Parsen, Zeitraum-Typisierung, Pfad-Platzhalter und Stationspfad-Helfer. Kein
Trainings-/Evaluationszeitraum-Split (docs/offene_punkte.md Abschnitt 1): der
volle Zeitraum aus config.yaml gilt fuer Rohdaten UND Norm-Stats.

PFAD-PLATZHALTER, neu am 2026-08-31
-----------------------------------
Derselbe Bau wie in `wind_bc/config.py`. Der Datenbestand liegt auf jedem
Rechner woanders:

    lambdablade1    (L1)  /mnt/nvme1/synthetic/...          lokale NVMe
    w-lambdablade2  (L2)  /mnt/lambda1/nvme1/synthetic/...  NFS von L1
    w-lambda-vector (WS)  /mnt/lambda1/nvme1/synthetic/...  NFS von L1

Bis hierher standen die Pfade absolut auf dem L2/WS-Wert. Genau daran ist die
Solar-HPO bisher an L1 gescheitert - dem Rechner mit acht Karten, auf dem der
Bestand SCHNELLER erreichbar ist als anderswo, weil er dort lokal liegt.
Nachgemessen am 2026-08-31: alle 96 Dateien unter processed_30min sind auf L1
und L2 md5-gleich, ebenso Roh-, ERA5- und CAMS-Cache samt der 832
Ringparquets.

Die Vorgaben unten sind die Werte von L2/WS; nur auf L1 muss
SOLAR_DATEN_WURZEL=/mnt/nvme1 gesetzt werden. Ein Symlink unter /mnt waere
die Alternative, verlangt aber root.
"""

import os
import re
import string

import pandas as pd
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CONFIG = os.path.join(REPO, "config.yaml")

_PFAD_VORGABEN = {
    "SOLAR_DATEN_WURZEL": "/mnt/lambda1/nvme1",
    "SOLAR_HOME": os.path.expanduser("~"),
    "SOLAR_REPO": REPO,
}

_STATION_RE = re.compile(r"Station_(\d{5})\.parquet$")


def load_config(path: str = DEFAULT_CONFIG) -> dict:
    """Laedt config.yaml. period.start/end werden zu tz-UTC-Timestamps;
    period.end ist ein Kalendertag, das Raster reicht bis zum letzten
    vollstaendigen Schritt dieses Tages -- bei 1h ist das 23:00, bei 30min
    23:30. Fuer resolution 1h ist das Ergebnis identisch zum Stand vor dem
    Umbau (docs/aufloesung_30min.md)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    per = cfg["period"]
    per["start"] = pd.Timestamp(per["start"], tz="UTC")
    # Ende bei der letzten VOLLEN STUNDE, auch bei feinerem Raster. Der
    # Schritt 23:30 laege im ERA5-Stundenintervall, das auf 00:00 des
    # Folgetages lautet, und das gibt es im Cache nicht mehr -- er bliebe
    # NaN, und ein einziges NaN in den Kovariaten macht den Loss NaN
    # (solar_bc/windows.py). Der letzte modellierbare Schritt ist also 23:00.
    per["end"] = pd.Timestamp(per["end"], tz="UTC") + pd.Timedelta(hours=23)
    # ${SOLAR_DATEN_WURZEL} & Co. aufloesen. `safe_substitute` laesst
    # unbekannte Platzhalter STEHEN statt zu werfen - ein Tippfehler wuerde
    # sonst als "Verzeichnis fehlt" auftauchen, weit weg von der Ursache.
    # Deshalb die Kontrolle darunter, die ihn beim Namen nennt.
    umgeb = {**_PFAD_VORGABEN,
             **{k: v for k, v in os.environ.items() if k.startswith("SOLAR_")}}
    # REKURSIV ueber die ganze Config, nicht nur ueber `paths` (dort weicht
    # dies von wind_bc ab). Zwei Pfade stehen naemlich woanders:
    # `era5_grid.cache` und `evaluation.baseline_csv`. Blieben sie
    # unaufgeloest, oeffnete der Lauf spaeter eine Datei mit einem
    # literalen "$" im Namen - ein FileNotFoundError weit weg von der
    # Ursache.
    cfg = _platzhalter(cfg, umgeb)
    offen = _offene_platzhalter(cfg)
    if offen:
        raise ValueError(
            f"unaufgeloeste Platzhalter: {offen}. Bekannt sind "
            f"{sorted(_PFAD_VORGABEN)}, dazu alles aus der Umgebung mit "
            "Praefix SOLAR_.")
    return cfg


def _platzhalter(knoten, umgeb):
    """${...} in allen Zeichenketten der Config ersetzen."""
    if isinstance(knoten, str):
        return string.Template(knoten).safe_substitute(umgeb)
    if isinstance(knoten, dict):
        return {k: _platzhalter(v, umgeb) for k, v in knoten.items()}
    if isinstance(knoten, list):
        return [_platzhalter(v, umgeb) for v in knoten]
    return knoten


def _offene_platzhalter(knoten, pfad=""):
    """Alle Zeichenketten, in denen nach dem Ersetzen noch ein ${...} steht."""
    if isinstance(knoten, str):
        return [f"{pfad}={knoten}"] if "${" in knoten else []
    if isinstance(knoten, dict):
        return [x for k, v in knoten.items()
                for x in _offene_platzhalter(v, f"{pfad}.{k}" if pfad else k)]
    if isinstance(knoten, list):
        return [x for i, v in enumerate(knoten)
                for x in _offene_platzhalter(v, f"{pfad}[{i}]")]
    return []


def resolution(cfg: dict) -> str:
    """Zielraster des Modells. Vorgabe 1h haelt den Stand vor dem Umbau."""
    return str(cfg.get("resolution", "1h"))


def resolution_td(cfg: dict) -> pd.Timedelta:
    return pd.Timedelta(resolution(cfg))


def steps_per_hour(cfg: dict) -> int:
    n = pd.Timedelta("1h") / resolution_td(cfg)
    if n != int(n):
        raise ValueError(f"resolution {resolution(cfg)} teilt die Stunde nicht")
    return int(n)


def full_index(cfg: dict) -> pd.DatetimeIndex:
    return pd.date_range(cfg["period"]["start"], cfg["period"]["end"],
                          freq=resolution(cfg), tz="UTC")


# Altname, damit vorhandene Aufrufer nicht brechen. Liefert das Raster der
# konfigurierten Aufloesung, nicht zwingend Stunden.
full_hourly_index = full_index


def station_obs_path(cfg: dict, sid: str) -> str:
    return os.path.join(cfg["paths"]["obs_solar"], f"Station_{sid}.parquet")


def station_era5_solar_path(cfg: dict, sid: str) -> str:
    return os.path.join(cfg["paths"]["era5_solar"], f"Station_{sid}.parquet")


def station_era5_met_path(cfg: dict, sid: str) -> str:
    return os.path.join(cfg["paths"]["era5_met"], f"Station_{sid}.parquet")


def station_cams_path(cfg: dict, sid: str) -> str:
    """CAMS-Parquet in der GESPEICHERTEN Aufloesung (15 min), nicht in der
    Modellaufloesung. Die Aggregation auf das Zielraster passiert in
    data.load_cams, damit der Rohbestand feiner bleibt als das Modell."""
    return os.path.join(cfg["paths"]["cams"], f"Station_{sid}.parquet")


def station_processed_path(cfg: dict, sid: str) -> str:
    return os.path.join(cfg["paths"]["processed"], f"Station_{sid}.parquet")


def _station_ids_in(dirpath: str) -> set:
    return {m.group(1) for f in os.listdir(dirpath)
            if (m := _STATION_RE.match(f))}


def candidate_station_ids(cfg: dict) -> list:
    """Stationen mit Messdatei UND Solarcache-Datei - Vorfilter, bevor auf
    tatsaechlich vorhandene Messwerte geprueft wird (docs/daten.md: 204
    Stationen im Rohbestand, 202 im Solarcache; die 2 fehlenden haben ohnehin
    keine Messwerte)."""
    obs_ids = _station_ids_in(cfg["paths"]["obs_solar"])
    solar_ids = _station_ids_in(cfg["paths"]["era5_solar"])
    return sorted(obs_ids & solar_ids)
