"""Auswahl der ERA5-Gitterpunkt-Nachbarschaft je Station.

Signatur bewusst kompatibel zu
~/Work/forecasting_framework/geostatistics/train_stgnn2.py
:func:`load_ecmwf_parquet_at_stations_and_grid` gehalten, damit beide Projekte
dieselbe Konvention benutzen: geodaetische Distanz, argsort, top-k, Vereinigung
ueber alle Stationen als globaler Gitterindex.

Zwei Punkte, die nachgemessen sind und die man kennen muss:

1. Distanz **geodaetisch** (pyproj, WGS84). Euklidisch in Grad oder Haversine
   ist auf 55 Grad Nord zu ungenau, weil ein Grad Laenge dort nur noch 64 % der
   Laenge eines Grades Breite hat.

2. Deshalb ist ``k=4`` geodaetisch **nicht** das einschliessende Quadrat.
   Nachgemessen ueber die 93 Zielstationen: nur 37 ergeben ein 2x2, 55 ergeben
   2x3, eine sogar 1x4 - alle vier Punkte auf derselben Breite. Ursache ist die
   Anisotropie des 0.25-Grad-Gitters in echter Distanz (bei 51 Grad Nord sind
   0.25 Grad Laenge ~17.4 km gegen ~27.8 km in der Breite), die geodaetisch
   naechsten Punkte liegen also bevorzugt in Ost-West-Richtung.
   ``verfahren='bilinear_corners'`` erzwingt deshalb die 4 bilinearen Ecken.
   Bei k=4 ist das Ergebnis dann exakt das einschliessende Quadrat.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from pyproj import Geod

_GEOD = Geod(ellps="WGS84")


def load_grid_index(grid_dir: str) -> pd.DataFrame:
    """grid_index.csv aus build_era5_grid_cache.py: grid_id, lat, lon, datei."""
    return pd.read_csv(os.path.join(grid_dir, "grid_index.csv"))


def _corner_ids(grid: pd.DataFrame, lat: float, lon: float) -> list[int]:
    """Die 4 Ecken der einschliessenden Gitterzelle (dieselben Stuetzstellen,
    die build_era5_solar_cache.py bilinear gewichtet)."""
    ulat = np.sort(grid["lat"].unique())
    ulon = np.sort(grid["lon"].unique())
    i = np.clip(np.searchsorted(ulat, lat) - 1, 0, len(ulat) - 2)
    j = np.clip(np.searchsorted(ulon, lon) - 1, 0, len(ulon) - 2)
    key = {(round(r.lat, 5), round(r.lon, 5)): int(r.grid_id)
           for r in grid.itertuples()}
    out = []
    for la in (ulat[i], ulat[i + 1]):
        for lo in (ulon[j], ulon[j + 1]):
            gid = key.get((round(float(la), 5), round(float(lo), 5)))
            if gid is not None:
                out.append(gid)
    return out


# EIN Schalter fuer Auswahl UND Reihenfolge. Vorher waren es zwei
# (`force_corners` und eine Ordnung), die sich gegenseitig bedingten: eine
# feste Himmelsrichtungsordnung setzt erzwungene Ecken voraus, und "Ecken
# erzwingen, aber nach Distanz ordnen" war eine dritte Kombination, die kein
# Name trug. Zusammengelegt am 2026-09-02.
#
#   distance          die k geodaetisch naechsten Punkte, nach Distanz.
#                     KEIN einschliessendes Quadrat - bei k=4 trifft es nur an
#                     37 von 93 Stationen zu, weil das Gitter in echter Distanz
#                     anisotrop ist.
#   bilinear_corners  die 4 einschliessenden Ecken erzwungen, danach der Rest;
#                     alles nach Distanz sortiert. Das ist der Stand, auf dem
#                     HPO und Abschlusszahlen beruhen (frueher
#                     force_bilinear_corners: true).
#   geometry          dieselben Punkte, aber die vier Ecken fest als
#                     NW, NO, SW, SO; der Rest nach Distanz.
#
# Unter k = 4 sind `bilinear_corners` und `geometry` gleichbedeutend mit
# `distance`: es gibt kein Quadrat, das man erzwingen oder ordnen koennte.
VERFAHREN = ("distance", "bilinear_corners", "geometry")
MIT_ECKEN = ("bilinear_corners", "geometry")


def _ordne_himmelsrichtung(glat, glon, sel, pos_ecken):
    """Die vier Ecken in fester Ordnung NW, NO, SW, SO, danach der Rest.

    Sortiert nach (Breite absteigend, Laenge aufsteigend): die beiden
    noerdlichen Ecken zuerst, innerhalb gleicher Breite die westliche zuerst.
    Ein Sonderfall ist nicht noetig.

    `pos_ecken` benennt die Eckenpositionen AUSDRUECKLICH. Sie aus `sel[:4]`
    zu erraten waere nur bei k = 4 richtig: ab k > 4 ist `sel` nach Distanz
    sortiert, und die vier Ecken liegen dann irgendwo zwischen den uebrigen
    Punkten - bei k = 12 hat der Griff auf die ersten vier deshalb einen
    beliebigen Ausschnitt geordnet statt der Ecken (gefunden 2026-09-02 im
    Grenzfalltest, bevor ein Lauf damit gerechnet hat).

    Gibt None zurueck, wenn die Ecken keinen 2x2-Block bilden - dann gibt es
    keine feste geometrische Bedeutung je Spalte, und der Aufrufer bleibt bei
    der Distanzordnung. Das passiert an Stationen am Gitterrand, wo
    `_corner_ids` auf den Rand klippt und weniger als vier Ecken liefert.
    """
    ecken = [q for q in sel if q in pos_ecken]
    rest = [q for q in sel if q not in pos_ecken]
    if len(ecken) != 4:
        return None
    la = [round(float(glat[q]), 5) for q in ecken]
    lo = [round(float(glon[q]), 5) for q in ecken]
    if len(set(la)) != 2 or len(set(lo)) != 2:
        return None
    geordnet = sorted(ecken, key=lambda q: (-round(float(glat[q]), 5),
                                            round(float(glon[q]), 5)))
    return np.array(geordnet + rest, dtype=int)


def select_neighbourhood(grid: pd.DataFrame, lat: float, lon: float, k: int,
                         verfahren: str = "bilinear_corners"
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Die k geodaetisch naechsten Gitterpunkte zu (lat, lon).

    Rueckgabe
    ---------
    grid_ids : (k,) int
    dists    : (k,) float Meter, geodaetisch

    `verfahren` steuert Auswahl UND Reihenfolge - siehe VERFAHREN oben:

    ``"distance"``
        die k geodaetisch naechsten, nach Distanz. Kein Quadrat.

    ``"bilinear_corners"``
        die 4 einschliessenden Ecken erzwungen (sie verdraengen die jeweils
        entferntesten der kNN-Auswahl), alles nach Distanz sortiert. Spalte 0
        ist damit die NAECHSTE der vier Ecken. Vorgabe und bisheriger Stand.

    ``"geometry"``
        dieselbe Auswahl, aber die vier Ecken zuerst und in fester
        Himmelsrichtung NW, NO, SW, SO; danach der Rest nach Distanz.

        WARUM DAS EINEN UNTERSCHIED MACHT. Bei Distanzordnung ist `gitter0`
        an der einen Station die Suedwestecke und an der naechsten die
        Nordostecke - je nachdem, wo die Station zufaellig in ihrer Zelle
        liegt. Derselbe Eingangskanal bedeutet dann an jeder Station etwas
        anderes, und ein raeumlicher Gradient ist daraus nicht lernbar: das
        Modell sieht vier Zahlen ohne feste Lage. Mit fester Ordnung ist
        `gitter_no - gitter_nw` ueberall derselbe Ost-West-Unterschied.

        Auf der Windseite ist das seit 2026-09-01 die Vorgabe
        (wind/docs/daten.md 8.3.1). Hier ist es eine Option, damit der
        Unterschied MESSBAR ist statt angenommen.

    Bei k < 4 fallen alle drei auf dasselbe zusammen: dort umfasst die Auswahl
    kein vollstaendiges Quadrat, es gibt nichts zu erzwingen und keine
    Himmelsrichtung zu ordnen. Ebenso, wenn die vier Ausgewaehlten keinen
    2x2-Block bilden (Stationen am Gitterrand).
    """
    if verfahren not in VERFAHREN:
        raise ValueError(f"verfahren={verfahren!r}, erlaubt ist {VERFAHREN}")
    glat = grid["lat"].to_numpy(float)
    glon = grid["lon"].to_numpy(float)
    gid = grid["grid_id"].to_numpy(int)

    _, _, d = _GEOD.inv(np.full(len(glat), lon), np.full(len(glat), lat), glon, glat)
    order = np.argsort(d, kind="stable")

    pos_ecken: set = set()
    if verfahren in MIT_ECKEN and k >= 4:
        ecken = _corner_ids(grid, lat, lon)
        pos_ecken = {int(np.flatnonzero(gid == e)[0]) for e in ecken}
        rest = [p for p in order if p not in pos_ecken]
        sel = np.array(sorted(pos_ecken) + rest[: k - len(pos_ecken)], dtype=int)
        sel = sel[np.argsort(d[sel], kind="stable")]
    else:
        sel = order[:k]

    if verfahren == "geometry" and k >= 4:
        umgeordnet = _ordne_himmelsrichtung(glat, glon, sel, pos_ecken)
        if umgeordnet is None:
            # Kein 2x2: die Station liegt am Gitterrand, `_corner_ids` hat
            # geklippt. Kein Abbruch - der Fall ist echt und selten -, aber
            # gezaehlt, damit er nicht unbemerkt bleibt. Wer wissen will, wie
            # oft, liest `select_neighbourhood.rueckfaelle`.
            select_neighbourhood.rueckfaelle += 1
        else:
            sel = umgeordnet

    return gid[sel], d[sel]


# Zaehler der Stationen, an denen "geometry" auf die Distanzordnung
# zurueckfallen musste (kein 2x2-Block, Station am Gitterrand). Bei den 94
# Solarstationen ist er 0 - nachgemessen 2026-09-02.
select_neighbourhood.rueckfaelle = 0


def build_station_neighbourhoods(grid: pd.DataFrame, stations: pd.DataFrame,
                                 k: int,
                                 verfahren: str = "bilinear_corners") -> dict:
    """Fuer alle Stationen auf einmal.

    stations : DataFrame mit station_id, lat, lon

    Rueckgabe
    ---------
    dict mit
      per_station  : {station_id: (grid_ids (k,), dists (k,))}
      grid_ids     : (N_grid,) sortierte Vereinigung aller benoetigten Punkte
      index_of     : {grid_id: Zeile in grid_ids}
    """
    per_station = {}
    benoetigt: set[int] = set()
    for r in stations.itertuples():
        ids, d = select_neighbourhood(grid, float(r.lat), float(r.lon), k,
                                      verfahren)
        per_station[str(r.station_id)] = (ids, d)
        benoetigt.update(int(x) for x in ids)

    grid_ids = np.array(sorted(benoetigt), dtype=int)
    return {
        "per_station": per_station,
        "grid_ids": grid_ids,
        "index_of": {int(g): i for i, g in enumerate(grid_ids)},
    }
