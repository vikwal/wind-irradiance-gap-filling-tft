"""Landesumriss fuer die Stationskarte.

Ohne cartopy und ohne geopandas - beide fehlen in der Umgebung und waeren
fuer eine einzige Landesgrenze auch unverhaeltnismaessig. Das GeoJSON liegt
seit 2024 im Bestand und wird nur gelesen, dezimiert und gezeichnet.

Dezimiert wird bewusst: die Datei traegt 2.8 MB in 92 Ringen, was in einer
eingebetteten PDF-Abbildung ohne sichtbaren Gewinn landet.
"""

from __future__ import annotations

import json
import os

import numpy as np

GEOJSON = os.path.expanduser("~/Work/DWD/geoBoundaries-DE.geojson")


def deutschland(pfad: str = GEOJSON, min_punkte: int = 150,
                schritt: int = 3) -> list:
    """Aussenringe des Umrisses als (lon, lat)-Arrays.

    `min_punkte` wirft Inseln und Exklaven mit wenigen Stuetzpunkten weg,
    `schritt` dezimiert die verbleibenden. Beides ist rein optisch; keine
    Kennzahl haengt daran.
    """
    if not os.path.exists(pfad):
        return []
    with open(pfad) as f:
        d = json.load(f)
    ringe = []
    for feat in d.get("features", []):
        g = feat["geometry"]
        teile = (g["coordinates"] if g["type"] == "MultiPolygon"
                 else [g["coordinates"]])
        for teil in teile:
            aussen = np.asarray(teil[0], dtype=float)
            if len(aussen) >= min_punkte:
                ringe.append(aussen[::schritt])
    return ringe


def zeichne_umriss(ax, ringe=None, **kw) -> None:
    """Umriss in eine vorhandene Achse. Fehlt die Datei, passiert nichts."""
    from . import stil
    ringe = deutschland() if ringe is None else ringe
    args = dict(color=stil.GRAU, lw=0.4, zorder=1, alpha=0.7)
    args.update(kw)
    for r in ringe:
        ax.plot(r[:, 0], r[:, 1], **args)


TOPO = os.path.expanduser(
    "~/Work/synthetic_re_data_generation/data/round2_gate5/topo_features.csv")


def ergaenze_koordinaten(m, topo: str = TOPO):
    """Fehlende Lat/Lon/Hoehe aus topo_features.csv nachtragen.

    Station 13674 hat einen Met-Cache und einen Eintrag in topo_features,
    fehlt aber in stations_list.csv. Die Windkette faengt das seit jeher ab
    (wind_bc/windows.py); ohne dieselbe Rueckfallquelle zeigte die Karte 203
    statt der 204 Stationen, mit denen gerechnet wurde.
    """
    import pandas as pd
    fehlt = m.index[m["lat"].isna() | m["lon"].isna()]
    if not len(fehlt) or not os.path.exists(topo):
        return m
    t = pd.read_csv(topo, dtype={"location_id": str})
    t["station_id"] = t["location_id"].str.zfill(5)
    t = t.drop_duplicates("station_id").set_index("station_id")
    for sid in fehlt:
        if sid in t.index:
            m.loc[sid, ["lat", "lon", "hoehe"]] = [
                float(t.loc[sid, "latitude"]), float(t.loc[sid, "longitude"]),
                float(t.loc[sid, "elevation"])]
    return m
