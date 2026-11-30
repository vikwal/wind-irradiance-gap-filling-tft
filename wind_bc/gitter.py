"""ERA5-Gitternachbarschaft je Windstation.

Neu am 2026-09-01. Bis dahin gab es sie nicht -- nicht aus einem gemessenen
Grund, sondern weil `public.era5_wind` nur die 193 Stationszellen hielt
(16.8 % des Gitters). Seit `ingest/build_era5_wind_grid.py` steht das volle
Gitter in `public.era5_wind_grid`, und damit ist die Achse ueberhaupt erst
untersuchbar (wind/docs/daten.md §1.1 und §8.3).

## Was hier NICHT noch einmal geschrieben wird

Die Auswahllogik selbst steht in `solar_bc/grid.py` und wird von dort
IMPORTIERT, nicht kopiert -- dieselbe Regel, unter der `solar_bc/folds.py` und
`solar_bc/tft_imputer.py` benutzt werden (ERA5/CLAUDE.md). Sie bringt zwei
Dinge mit, die hier genauso gelten:

  * Distanz **geodaetisch** (pyproj/WGS84). Euklidisch in Grad ist auf 55 Grad
    Nord zu ungenau -- ein Grad Laenge hat dort nur 64 % der Laenge eines
    Grades Breite.
  * `verfahren='bilinear_corners'`: die vier geodaetisch naechsten sind NICHT das
    einschliessende Quadrat, weil das 0.25-Grad-Gitter in echter Distanz
    anisotrop ist (bei 51 N sind 0.25 Grad Laenge 17.5 km gegen 27.8 km in der
    Breite). Ohne Erzwingen liegen die naechsten Punkte bevorzugt in
    Ost-West-Richtung und fassen die Station nicht ein.

## Bedeutung von k

`k` ist die GESAMTZAHL der Zellen in der Nachbarschaft, nicht die Zahl der
zusaetzlichen. Damit heisst es dasselbe wie `next_n_grid_points` auf der
Solarseite.

    k = 0   aus. Der Zustand bis 2026-09-01 und die Vorgabe.
    k = 1   NUR die eigene naechste Zelle. Das ist eine KONTROLLE, kein
            Gewinn: dieselben Werte stehen ueber den Met-Cache schon in `X`.
            Wer hier einen Unterschied misst, misst Kapazitaet, nicht Information.
    k = 4   das einschliessende Quadrat (verfahren='bilinear_corners'). Der eigentlich
            interessante Fall.
    k = 2,3 ABGEWIESEN, siehe `nachbarschaften`.

## Feste Anordnung statt Distanzordnung

Die vier Ecken stehen in FESTER Himmelsrichtungsordnung -- `gitter_nw`,
`gitter_no`, `gitter_sw`, `gitter_so` --, nicht nach Distanz sortiert. Das ist
kein Schoenheitsdetail: nach Distanz waere `gitter0` an der einen Station die
Suedwestecke und an der naechsten die Nordostecke, je nachdem, wo die Station
zufaellig in ihrer Zelle liegt. Derselbe Kanal haette dann an jeder Station
eine andere Bedeutung, und ein raeumlicher Gradient waere daraus nicht
lernbar. Mit fester Ordnung ist `gitter_no - gitter_nw` ueberall derselbe
Ost-West-Unterschied. Details in `ordne_ecken`.

## Warum die Merkmale je Zelle knapp gehalten sind

Vorgabe ist `features.gitter_era5: [mag10]` -- genau EIN Kanal je Zelle, wie
`features.nachbar_era5` je Nachbarstation. Das ist Absicht: die offene Frage
ist, ob die FEINE RAEUMLICHE SKALA etwas traegt, die die Nachbarstationen nicht
abdecken (Gitterecken ~16 km, naechste Station im Median 29.9 km, fuenfte
59.6 km). Mit dreizehn Merkmalen je Zelle waere der Vergleich mit der
Nachbarschaft konfundiert -- man saehe den Unterschied zwischen 4 und 52
Kanaelen, nicht den zwischen zwei Geometrien.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

# Wie in wind_bc/folds.py: schlichter Import, kein sys.path-Eingriff. Die
# Aufrufer laufen aus dem Repowurzelverzeichnis.
from solar_bc.grid import select_neighbourhood

# Rohspalten, wie sie public.era5_wind_grid haelt. Identisch zu
# wind_bc.data.MET_ROH -- die Ableitung laeuft ueber wind_bc.data.era5_merkmale,
# damit Gitterzellen und Stationszelle GARANTIERT dieselbe Formel sehen.
ROH = ["u_wind_10m", "v_wind_10m", "u_wind_100m", "v_wind_100m",
       "wind_gust_10m", "friction_wind", "temp_2m", "pressure",
       "dew_point_2m"]

# `ERA5_GITTER_SUFFIX` haengt an beide Namen an und richtet damit den ganzen
# Lesepfad auf eine Kopie - fuer Proben des Randingests, bevor er auf den
# Produktivbestand losgelassen wird (ingest/probe_rand_ingest.py). Leer im
# Normalbetrieb.
_SUFFIX = os.environ.get("ERA5_GITTER_SUFFIX", "")
TABELLE = "public.era5_wind_grid" + _SUFFIX
PUNKTE = "public.era5_wind_grid_points" + _SUFFIX


def gitter_merkmale(cfg: dict) -> list[str]:
    """Merkmale je Gitterzelle. Vorgabe [mag10], siehe Modulkopf."""
    return list(cfg["features"].get("gitter_era5", ["mag10"]))


def cache_dir(cfg: dict) -> str:
    return cfg["paths"]["era5_gitter_cache"]


def cache_pfad(cfg: dict, sid: str) -> str:
    return os.path.join(cache_dir(cfg), f"Station_{sid}.parquet")


def lade_zellen(conn) -> pd.DataFrame:
    """Das Zellregister als DataFrame mit den Spalten, die
    solar_bc.grid.select_neighbourhood erwartet (grid_id, lat, lon)."""
    with conn.cursor() as cur:
        cur.execute(f"SELECT cell_id, lat, lon FROM {PUNKTE} ORDER BY cell_id;")
        rows = cur.fetchall()
    if not rows:
        raise SystemExit(
            f"{PUNKTE} ist leer - erst ingest/build_era5_wind_grid.py --setup")
    return pd.DataFrame(rows, columns=["grid_id", "lat", "lon"])


# Feste Reihenfolge der vier einschliessenden Ecken, im Uhrzeigersinn ab
# Nordwest. Siehe `ordne_ecken` fuer den Grund.
ECKEN = ("nw", "no", "sw", "so")


def ordne_ecken(zellen: pd.DataFrame, lat: float, lon: float,
                cell_ids: np.ndarray) -> np.ndarray:
    """Die vier einschliessenden Ecken in FESTER Himmelsrichtungsordnung
    (NW, NO, SW, SO), danach der Rest nach Distanz.

    WARUM DAS NOETIG IST. `select_neighbourhood` sortiert nach Distanz. Damit
    ist `gitter0` an der einen Station die Suedwestecke und an der naechsten
    die Nordostecke -- je nachdem, wo in ihrer Zelle die Station zufaellig
    liegt. Der Kanal bedeutet dann an jeder Station etwas anderes, und ein
    raeumlicher Gradient ist daraus nicht lernbar: das Modell saehe vier
    Zahlen ohne feste Bedeutung statt vier Ecken mit fester Lage.

    Mit fester Ordnung ist `gitter_no_mag10 - gitter_nw_mag10` ueberall
    derselbe Ost-West-Unterschied, und das Modell kann eine Gewichtung
    lernen, die an allen 204 Stationen dasselbe heisst.

    Die Sortierung nach (lat absteigend, lon aufsteigend) LIEFERT genau
    NW, NO, SW, SO: die beiden noerdlichen Ecken zuerst, innerhalb gleicher
    Breite die westliche zuerst. Kein Sonderfall noetig.
    """
    k = zellen.set_index("grid_id")
    lag = [(float(k.loc[int(c), "lat"]), float(k.loc[int(c), "lon"]), int(c))
           for c in cell_ids]
    ecken = sorted(lag[:4], key=lambda x: (-x[0], x[1]))
    if len({(a, b) for a, b, _ in ecken}) != 4:
        raise ValueError(
            f"Station bei ({lat}, {lon}): die vier Ecken sind nicht "
            f"verschieden - {ecken}. Das Gitter ist dort luecken- oder "
            "randbehaftet.")
    return np.array([c for _, _, c in ecken] + [c for _, _, c in lag[4:]],
                    dtype=int)


def nachbarschaften(zellen: pd.DataFrame, stationen: pd.DataFrame,
                    k: int) -> dict:
    """{station_id: (cell_ids (k,), dists_m (k,))}.

    Bei k >= 4 stehen die vier einschliessenden Ecken VORNE und in fester
    Himmelsrichtungsordnung (siehe `ordne_ecken`); alles weitere folgt nach
    Distanz. Bei k == 1 ist es die naechste Zelle, also die der Station
    selbst.

    k == 2 und k == 3 werden ABGEWIESEN: dort fasst die Auswahl die Station
    nicht ein, und eine feste geometrische Bedeutung je Spalte gibt es nicht.
    Ein Kanal, der an jeder Station etwas anderes heisst, ist kein Merkmal,
    sondern Rauschen mit Struktur.
    """
    if k in (2, 3):
        raise ValueError(
            f"next_n_grid_points={k} ist nicht zugelassen. Erlaubt sind 0 "
            "(aus), 1 (nur die eigene Zelle, Kontrolle) und >= 4 (die vier "
            "einschliessenden Ecken in fester Ordnung, danach nach Distanz). "
            "Bei 2 und 3 haetten die Spalten je Station eine andere "
            "geometrische Bedeutung - siehe ordne_ecken.")
    aus = {}
    for r in stationen.itertuples():
        lat, lon = float(r.lat), float(r.lon)
        ids, d = select_neighbourhood(zellen, lat, lon, k, "bilinear_corners")
        if k >= 4:
            # Distanzen MITZIEHEN, nicht neu berechnen: sonst berichtete das
            # Cache-Skript Distanzen zu anderen Zellen, als es schreibt.
            pos = {int(c): i for i, c in enumerate(ids)}
            ids = ordne_ecken(zellen, lat, lon, ids)
            d = np.array([d[pos[int(c)]] for c in ids])
        aus[str(r.station_id)] = (ids, d)
    return aus


def spaltennamen(k: int, merkmale: list[str]) -> list[str]:
    """Die Namen, unter denen der Cache liegt und die der Datensatz fuehrt.

    Die Namen TRAGEN die Geometrie: `gitter_nw_mag10` ist die Nordwestecke,
    an jeder Station. Positionen werden nirgends geraten - genau die
    Fragilitaet, die auf der Solarseite schon zu falschen Zahlen gefuehrt hat,
    und hier waere sie schlimmer, weil eine falsche Zuordnung nicht auffaellt:
    die Werte saehen plausibel aus.
    """
    if k <= 0:
        return []
    if k == 1:
        marken = ["nah"]                      # die eigene Zelle, Kontrolle
    else:
        marken = list(ECKEN) + [str(j) for j in range(4, k)]
    return [f"gitter_{s}_{m}" for s in marken for m in merkmale]


def lade_gitter(cfg: dict, sid: str, k: int, merkmale: list[str],
                index: pd.DatetimeIndex) -> np.ndarray:
    """Gitterkanaele einer Station, auf `index` ausgerichtet.

    Der Cache wird auf den Index des Stationsframes REINDIZIERT statt blind
    uebernommen: er deckt 2023-01 bis 2026-07 ab, der Arbeitszeitraum ist
    kuerzer, und ein stiller Versatz waere hier besonders teuer -- die Werte
    saehen plausibel aus.
    """
    if k <= 0:
        return np.zeros((len(index), 0), np.float32)
    pfad = cache_pfad(cfg, sid)
    if not os.path.exists(pfad):
        raise FileNotFoundError(
            f"Gittercache fehlt fuer Station {sid} ({pfad}) - erst "
            f"ingest/build_wind_grid_cache.py laufen lassen.")
    df = pd.read_parquet(pfad)
    noetig = spaltennamen(k, merkmale)
    fehlt = [c for c in noetig if c not in df.columns]
    if fehlt:
        raise ValueError(
            f"Station {sid}: {len(fehlt)} Spalte(n) fehlen im Gittercache, "
            f"zuerst {fehlt[0]}. Der Cache ist fuer ein kleineres k oder "
            f"andere Merkmale gebaut - neu bauen mit --k {k}.")
    aus = df.reindex(index)[noetig]
    n_nan = int(aus.isna().to_numpy().sum())
    if n_nan:
        raise ValueError(
            f"Station {sid}: {n_nan} NaN im Gittercache nach Reindizierung "
            f"auf {index[0]} .. {index[-1]}. Der Cache deckt den "
            f"Arbeitszeitraum nicht ab.")
    return aus.to_numpy(np.float32)
