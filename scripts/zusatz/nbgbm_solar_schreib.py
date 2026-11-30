#!/usr/bin/env python3
"""Experiment A, Solar: punktweiser Gegner mit (fast) derselben Information
wie der TFT.

Basis ist scripts/baselines_solar_punktweise.py (39 Merkmale: CAMS und ERA5 am
Stationspunkt, Verhaeltnisse, Zeit, Lage). Dazu kommen die beiden RAEUMLICHEN
Kanaele, die dem TFT den Vorsprung verschaffen koennten:

  * 4 naechste Nachbarstationen: Messung des jeweiligen Zielkanals und eine
    Verfuegbarkeitsflagge. Nachbarn sind NICHT von der kuenstlichen Luecke
    verdeckt - wie beim TFT.
  * 8 CAMS-Ringpunkte (3 und 8 km), je ghi und dhi - das ist der Ringumfang,
    den der Paperlauf benutzt (hpo_tft.py setzt kein `features`, windows.py
    faellt auf ["ghi","dhi"] zurueck).

Seit 2026-09-23 ENTHALTEN: die 4 ERA5-Gitterpunkte
(select_neighbourhood, verfahren="bilinear_corners" wie im Paperlauf), je 8
Felder. Damit fehlt dem Gegner nichts mehr, was der TFT punktweise sieht.

Frueher fehlten sie. Sie haengen an einem eigenen
Gitterobjekt; ERA5 ist fuer die Strahlung die schwaechere Quelle (bewertet
wird gegen CAMS), der Stationspunkt-ERA5 ist bereits drin, und der gemessen
wirksame Raumkanal ist der CAMS-Ring. Die Auslassung wirkt zugunsten des TFT
und wird so berichtet.
"""
from __future__ import annotations
import glob, json, os, sys, time
import numpy as np, pandas as pd
from pyproj import Geod
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import baselines_solar_punktweise as B                      # noqa: E402
from solar_bc.config import load_config                     # noqa: E402
from solar_bc.data import cams_auf_raster                   # noqa: E402
from solar_bc.data import auf_raster                        # noqa: E402
from solar_bc.grid import select_neighbourhood               # noqa: E402
from solar_bc.windows import station_ids, NACHBAR_FEATURES   # noqa: E402

GEOD, N_NB, RADIEN, RINGF = Geod(ellps="WGS84"), 4, [3.0, 8.0], ["ghi", "dhi"]
REIHEN = ("/mnt/lambda1/nvme1/synthetic/solar_bc/final/trial135_testset/"
          "reihen/trainval_L*.parquet")   # Testzellen, NICHT die Falten

cfg = load_config(B.DEFAULT_CONFIG)
seed, versatz = int(cfg["cv"]["seed"]), float(cfg["windows"]["timezone_offset_hours"])
sids = station_ids(cfg)
stat = pd.read_csv(cfg["paths"]["stations_list"], dtype={"Stations_id": str})
stat["station_id"] = stat["Stations_id"].str.zfill(5)
stat = (stat.rename(columns={"Stationshoehe": "hoehe", "geoBreite": "lat",
                             "geoLaenge": "lon"})
        .drop_duplicates("station_id").set_index("station_id"))

rp = pd.read_csv(cfg["paths"]["cams_ring_punkte"],
                 dtype={"punkt_id": str, "station_id": str})
rp = rp[rp.radius_km.isin(RADIEN)]
muster = rp[["radius_km", "azimut"]].drop_duplicates().sort_values(["radius_km", "azimut"])
ring_ids = {}
for sid in sids:
    teil = rp[rp.station_id == sid].set_index(["radius_km", "azimut"])
    try:
        ring_ids[sid] = [str(teil.loc[(k.radius_km, k.azimut), "punkt_id"])
                         for k in muster.itertuples(index=False)]
    except KeyError:
        ring_ids[sid] = None
print(f"{len(sids)} Stationen, {len(muster)} Ringpunkte je Station, "
      f"{sum(v is None for v in ring_ids.values())} ohne vollen Ring", flush=True)

spalten = sorted(set(["ghi_obs", "dhi_obs", "y_valid_ghi", "y_valid_dhi"]
                     + B.CAMS_MERKMALE + B.ERA5_MERKMALE))
rahmen, M, erlaubt = {}, {}, {}
for k, sid in enumerate(sids):
    p = os.path.join(cfg["paths"]["processed"], f"Station_{sid}.parquet")
    if not os.path.exists(p):
        continue
    df = pd.read_parquet(p, columns=spalten)
    rahmen[sid] = df
    M[sid] = B.baue_merkmale(df, stat.loc[sid], versatz)
    erlaubt[sid] = B.phase_maske(cfg, sid, df.index, None)   # trainval: ohne Testzellen
    if (k + 1) % 25 == 0:
        print(f"  Frames {k+1}/{len(sids)}", flush=True)
sids = sorted(rahmen)

la = np.array([stat.loc[s, "lat"] for s in sids], float)
lo = np.array([stat.loc[s, "lon"] for s in sids], float)
nb = {}
for i, s in enumerate(sids):
    _, _, d = GEOD.inv(np.full(len(sids), lo[i]), np.full(len(sids), la[i]), lo, la)
    d[i] = np.inf
    nb[s] = [sids[j] for j in np.argsort(d)[:N_NB]]

print("lade ERA5-Gitterpunkte ...", flush=True)
gidx = pd.read_csv(os.path.join(cfg["grid"]["cache"], "grid_index.csv"))
_zellen: dict[int, pd.DataFrame] = {}
def zelle(gid: int) -> pd.DataFrame:
    if gid not in _zellen:
        r = gidx.loc[gidx.grid_id == gid].iloc[0]
        _zellen[gid] = pd.read_parquet(
            os.path.join(cfg["grid"]["cache"], r["datei"]),
            columns=NACHBAR_FEATURES)
    return _zellen[gid]

K_GITTER = 4
gitter = {}
for k, sid in enumerate(sids):
    idx = rahmen[sid].index
    gids, _ = select_neighbourhood(gidx, float(stat.loc[sid, "lat"]),
                                   float(stat.loc[sid, "lon"]), K_GITTER,
                                   verfahren="bilinear_corners")
    gitter[sid] = np.hstack([
        auf_raster(zelle(int(g)), idx)[NACHBAR_FEATURES].to_numpy(np.float32)
        for g in gids])
    if (k + 1) % 25 == 0:
        print(f"  Gitter {k+1}/{len(sids)}", flush=True)

print("lade Ringpunkte ...", flush=True)
ring = {}
for k, sid in enumerate(sids):
    idx = rahmen[sid].index
    if ring_ids.get(sid) is None:
        ring[sid] = np.full((len(idx), len(muster) * len(RINGF)), np.nan, np.float32)
    else:
        sp = []
        for pid in ring_ids[sid]:
            f = os.path.join(cfg["paths"]["cams_ring"], f"Punkt_{pid}.parquet")
            rd = cams_auf_raster(pd.read_parquet(f), cfg).reindex(idx)
            sp.append(rd[RINGF].to_numpy(np.float32))
        ring[sid] = np.hstack(sp)
    if (k + 1) % 25 == 0:
        print(f"  Ring {k+1}/{len(sids)}", flush=True)

def X_fuer(sid: str, ziel: str) -> np.ndarray:
    df, idx = rahmen[sid], rahmen[sid].index
    teile = [M[sid][B.GBM_MERKMALE].to_numpy(np.float32), gitter[sid], ring[sid]]
    for n in nb[sid]:
        nd = rahmen[n].reindex(idx)
        o = nd[f"{ziel}_obs"].to_numpy(np.float32)
        da = np.isfinite(o) & nd[f"y_valid_{ziel}"].fillna(False).to_numpy(bool)
        teile.append(np.where(da, o, 0.0)[:, None].astype(np.float32))
        teile.append(da[:, None].astype(np.float32))
    return np.hstack(teile).astype(np.float32)

vorher = {}
for ziel in B.ZIELE:
    Xs, ys = [], []
    for sid in sids:
        df = rahmen[sid]
        y = df[f"{ziel}_obs"].to_numpy(float)
        fit = erlaubt[sid] & df[f"y_valid_{ziel}"].to_numpy(bool) & np.isfinite(y)
        if fit.sum() < 200:
            continue
        Xs.append(X_fuer(sid, ziel)[fit]); ys.append(y[fit].astype(np.float32))
    Xg, yg = np.vstack(Xs), np.concatenate(ys)
    print(f"{ziel}: fitte {Xg.shape[0]} Zeilen x {Xg.shape[1]} Merkmale", flush=True)
    g = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08,
                                      max_leaf_nodes=63, early_stopping=True,
                                      validation_fraction=0.1, random_state=seed)
    g.fit(Xg, yg); del Xg, yg, Xs, ys
    for sid in sids:
        vorher.setdefault(sid, {})[ziel] = pd.Series(
            np.maximum(g.predict(X_fuer(sid, ziel)), 0.0), index=rahmen[sid].index)

print("schreibe y_gbm in die Reihen ...", flush=True)
for f in sorted(glob.glob(REIHEN)):
    d = pd.read_parquet(f)
    d["zeit"] = pd.to_datetime(d["zeit"], utc=True)
    neu = np.full(len(d), np.nan)
    for (sid, ziel), grp in d.groupby(["station_id", "ziel"], sort=False):
        if sid in vorher and ziel in vorher[sid]:
            neu[grp.index.to_numpy()] = (vorher[sid][ziel]
                                         .reindex(grp["zeit"].to_numpy()).to_numpy())
    d["y_gbm"] = neu
    d.to_parquet(f, index=False)
    print(f"  {os.path.basename(f)} aktualisiert", flush=True)

print("bewerte ...", flush=True)
aus = {}
for f in sorted(glob.glob(REIHEN)):
    label = os.path.basename(f).split("_L")[-1].replace(".parquet", "")
    aus.setdefault(label, [])
    aus[label].append(f)

erg = {}
for label, dateien in sorted(aus.items()):
    d = pd.concat([pd.read_parquet(x) for x in dateien], ignore_index=True)
    d["zeit"] = pd.to_datetime(d["zeit"], utc=True)
    for ziel in B.ZIELE:
        t = d[d["ziel"] == ziel].copy()
        teile = []
        for sid, grp in t.groupby("station_id", sort=True):
            if sid not in vorher:
                continue
            gg = grp.copy()
            gg["y_nb"] = vorher[sid][ziel].reindex(grp["zeit"].to_numpy()).to_numpy()
            teile.append(gg)
        t = pd.concat(teile, ignore_index=True)
        je = {}
        for sp in ("y_nb", "y_gbm", "y_lin", "y_modell"):
            w = {}
            for sid, grp in t.groupby("station_id", sort=True):
                o = grp["y_obs"].to_numpy(np.float64)
                p = grp[sp].to_numpy(np.float64)
                c = grp["y_cams"].to_numpy(np.float64)
                m = np.isfinite(o) & np.isfinite(p) & np.isfinite(c)
                if m.sum() < 30:
                    continue
                ref = np.sqrt(np.mean((c[m] - o[m]) ** 2))
                if ref > 0:
                    w[sid] = 1 - np.sqrt(np.mean((p[m] - o[m]) ** 2)) / ref
            je[sp] = w
        paar = pd.DataFrame(je).dropna()
        dif = (paar["y_modell"] - paar["y_nb"]).to_numpy()
        z = {k: float(np.median(list(v.values()))) for k, v in je.items()}
        z.update(n=int(len(t)), gepaart_median=float(np.median(dif)),
                 gepaart_min=float(dif.min()),
                 nicht_positiv=int((dif <= 0).sum()), n_stationen=int(len(dif)))
        erg[f"{ziel}_L{label}"] = z
        print(f"  {ziel} L={label:5s}  Nachbar+Ring {z['y_nb']:.3f}  "
              f"GBM {z['y_gbm']:.3f}  lin {z['y_lin']:.3f}  TFT {z['y_modell']:.3f}"
              f"  ||  gepaart {z['gepaart_median']:+.3f}  min {z['gepaart_min']:+.3f}"
              f"  nicht positiv {z['nicht_positiv']}/{z['n_stationen']}", flush=True)

os.makedirs("results/zusatz", exist_ok=True)
with open("results/zusatz/nachbar_gbm_solar.json", "w") as fh:
    json.dump(erg, fh, indent=1)
print("\ngeschrieben: results/zusatz/nachbar_gbm_solar.json")
