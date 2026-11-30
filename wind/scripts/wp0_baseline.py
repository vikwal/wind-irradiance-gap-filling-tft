"""WP0 Wind - gemessene Grundlagen: Zeitstempelkonvention, Lueckenverteilung,
Baselines.

Erzeugt die Zahlen, gegen die spaeter jedes Modell gestellt wird:

  1. Zeitstempelkonvention der 10-min-Messung (label right/left/zentriert),
     empirisch gegen ERA5 mag10 entschieden statt aus der DWD-Doku geraten.
  2. Empirische Lueckenlaengenverteilung ueber alle echten Ausfallbloecke
     -> wind/data/gap_length_distribution.csv (Vorlage: solar_bc, docs/
     validierung.md "Lueckenerzeugung").
  3. Baselines auf IDENTISCHEN Positionen, faltentreu:
       era5_roh   hypot(u10, v10), keine Kalibrierung - Untergrenze
       ols        stationsweise LinearRegression auf den vier Merkmalen des
                  forecasting_framework (utils/era5_imputation.ERA5_FEATURES),
                  gefittet NUR auf Trainingsfalten
       ols_plus   dieselbe Form, erweiterter Merkmalssatz
       interp     lineare Interpolation ueber die kuenstliche Luecke
       persist    letzter sichtbarer Wert vor der Luecke
     geschichtet nach Lueckenlaenge L und nach Windklasse.

Alles nur lesend auf den Quellen; Ergebnisse nach wind/results/ und wind/data/.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from solar_bc.folds import fold_je_stunde          # noqa: E402

RAW = "/mnt/lambda1/nvme1/synthetic/raw/wind"
MET = "/mnt/lambda1/nvme1/synthetic/era5_met_cache"
HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

START, ENDE = "2023-07-24 00:00", "2026-07-31 23:00"
N_FOLDS, SEED = 3, 20260812          # identisch zu config.yaml: cv
FOLD_EVAL = 0
# Merkmalssatz des Produktivstands im forecasting_framework, unveraendert
# uebernommen, damit die Baseline die IST-Methode ist und nicht eine Variante.
OLS_FEATURES = ["mag10", "ratio_100_10", "friction_wind", "wind_gust_10m"]
OLS_PLUS = OLS_FEATURES + ["mag100", "temp_2m", "pressure", "dew_dep",
                           "u10_norm", "v10_norm", "gust_faktor"]
MIN_FIT_ROWS = 30
GUARD = (0.0, 40.0)                  # Plausibilitaetsgrenzen, m/s
L_STRATA = [1, 3, 6, 12, 24, 72]
# Merkmale des globalen Boosting-Modells: dieselben dynamischen wie ols_plus,
# plus Standort. Das forecasting_framework hat Boosting nie getestet
# (offener Punkt 2a) - es ist der staerkste punktweise Gegner, den es gibt.
GBM_STATIK = ["lat", "lon", "elevation", "slope", "tpi5", "tpi75", "tdi",
              "elev_std", "z0"]
TOPO_CSV = ("/home/viktor/Work/synthetic_re_data_generation/data/"
            "round2_gate5/topo_features.csv")
WINDKLASSEN = [(0, 5), (5, 10), (10, 15), (15, 999)]


def stationen() -> list[str]:
    sids = [os.path.basename(f).split("_")[1].split(".")[0]
            for f in sorted(glob.glob(f"{RAW}/Station_*.parquet"))]
    return [s for s in sids if os.path.exists(f"{MET}/Station_{s}.parquet")]


def lade(sid: str, idx: pd.DatetimeIndex, label: str = "left") -> pd.DataFrame:
    """Stundenframe: Messung + ERA5-Merkmale, auf idx ausgerichtet."""
    roh = pd.read_parquet(f"{RAW}/Station_{sid}.parquet",
                          columns=["wind_speed", "wind_direction"])
    ws = pd.to_numeric(roh["wind_speed"], errors="coerce")
    closed = "right" if label == "right" else "left"
    obs = ws.resample("1h", label=label, closed=closed).mean().reindex(idx)

    m = pd.read_parquet(f"{MET}/Station_{sid}.parquet").reindex(idx)
    d = pd.DataFrame(index=idx)
    d["obs"] = obs.to_numpy()
    d["mag10"] = np.hypot(m.u_wind_10m, m.v_wind_10m)
    d["mag100"] = np.hypot(m.u_wind_100m, m.v_wind_100m)
    d["ratio_100_10"] = d.mag100 / d.mag10.clip(lower=0.1)
    d["friction_wind"] = m.friction_wind
    d["wind_gust_10m"] = m.wind_gust_10m
    d["temp_2m"] = m.temp_2m
    d["pressure"] = m.pressure
    d["dew_dep"] = m.temp_2m - m.dew_point_2m
    d["u10_norm"] = m.u_wind_10m / d.mag10.clip(lower=0.1)
    d["v10_norm"] = m.v_wind_10m / d.mag10.clip(lower=0.1)
    d["gust_faktor"] = m.wind_gust_10m / d.mag10.clip(lower=0.1)
    return d


def luecken_bloecke(fehlt: np.ndarray) -> list[tuple[int, int]]:
    """[(start, laenge)] der zusammenhaengenden True-Blöcke."""
    out, i, T = [], 0, len(fehlt)
    while i < T:
        if fehlt[i]:
            j = i
            while j < T and fehlt[j]:
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def kuenstliche_luecken(gueltig: np.ndarray, L: int, rng: np.random.Generator,
                        abstand: int) -> np.ndarray:
    """Maske: nicht ueberlappende Bloecke der Laenge L auf gueltigen Stunden.

    Deterministisch je Station und L. Der Abstand haelt die Bloecke
    auseinander, damit die Interpolationsbaseline nicht aus einer
    Nachbarluecke heraus interpoliert.
    """
    T = len(gueltig)
    maske = np.zeros(T, dtype=bool)
    schritt = L + abstand
    starts = np.arange(0, T - L, schritt)
    if len(starts) == 0:
        return maske
    versatz = int(rng.integers(0, max(1, schritt)))
    for s in starts + versatz:
        if s + L > T:
            continue
        if gueltig[s:s + L].all():
            maske[s:s + L] = True
    return maske


def quantil_abbildung(x_fit: np.ndarray, y_fit: np.ndarray,
                      x_neu: np.ndarray, n_q: int = 100) -> np.ndarray:
    """Empirische Quantilabbildung: der p-te Quantilwert von ERA5 wird auf den
    p-ten Quantilwert der Messung abgebildet. Verteilungstreu - im Gegensatz
    zur Regression, die nur den bedingten Erwartungswert trifft und dabei
    systematisch Varianz verliert (von Storch 1999, docs/literatur.md 5)."""
    if len(x_fit) < MIN_FIT_ROWS:
        return np.full_like(x_neu, np.nan, dtype=np.float64)
    q = np.linspace(0, 100, n_q + 1)
    xq, yq = np.percentile(x_fit, q), np.percentile(y_fit, q)
    return np.interp(x_neu, xq, yq, left=yq[0], right=yq[-1])


def metriken(y: np.ndarray, p: np.ndarray) -> dict:
    e = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return dict(n=int(len(y)),
                rmse=float(np.sqrt((e ** 2).mean())),
                mae=float(np.abs(e).mean()),
                bias=float(e.mean()),
                r2=float(1 - (e ** 2).sum() / ss) if ss > 0 else np.nan)


def lade_statik() -> pd.DataFrame:
    t = pd.read_csv(TOPO_CSV)
    t["sid"] = t["location_id"].astype(str).str.zfill(5)
    t = t.rename(columns={"latitude": "lat", "longitude": "lon"})
    return t.drop_duplicates("sid").set_index("sid")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stationen", type=int, default=0)
    ap.add_argument("--label", default="left", choices=["left", "right"])
    ap.add_argument("--nur-konvention", action="store_true")
    ap.add_argument("--ohne-gbm", action="store_true")
    args = ap.parse_args()

    idx = pd.date_range(START, ENDE, freq="h", tz="UTC")
    T = len(idx)
    monat = idx.month.to_numpy()
    sids = stationen()
    if args.max_stationen:
        sids = sids[:args.max_stationen]
    statik = lade_statik()
    print(f"{len(sids)} Stationen, {T} Stunden je Station "
          f"({START} .. {ENDE}), label={args.label}", flush=True)

    # ---------- Durchgang 1: laden, Konvention, Luecken, Stationsmodelle ----
    daten: dict[str, dict] = {}
    konv, bloecke = [], []
    for k, sid in enumerate(sids):
        d = lade(sid, idx, args.label)
        obs = d["obs"].to_numpy(np.float64)
        era = d["mag10"].to_numpy(np.float64)
        hat_obs = np.isfinite(obs)
        gueltig = hat_obs & np.isfinite(era)

        andere = "right" if args.label == "left" else "left"
        v_a = lade(sid, idx, andere)["obs"].to_numpy(np.float64)
        for name, v in ((args.label, obs), (andere, v_a)):
            ok = np.isfinite(v) & np.isfinite(era)
            if ok.sum() > 500:
                konv.append(dict(sid=sid, variante=name,
                                 r=float(np.corrcoef(v[ok], era[ok])[0, 1]),
                                 rmse=float(np.sqrt(((era[ok] - v[ok]) ** 2).mean()))))
        if args.nur_konvention:
            continue
        for s, L in luecken_bloecke(~hat_obs):
            bloecke.append(dict(sid=sid, start=str(idx[s]), laenge_h=L))
        if gueltig.sum() < 500:
            print(f"  {sid}: nur {int(gueltig.sum())} gueltige Stunden - uebersprungen")
            continue

        fold = fold_je_stunde(sid, idx, N_FOLDS, SEED)
        ist_eval = (fold == FOLD_EVAL)
        fit = gueltig & ~ist_eval

        modelle: dict[str, np.ndarray] = {}
        for name, feats in (("ols", OLS_FEATURES), ("ols_plus", OLS_PLUS)):
            X = d[feats].to_numpy(np.float64)
            ok = fit & np.isfinite(X).all(axis=1)
            if ok.sum() < MIN_FIT_ROWS:
                continue
            lr = LinearRegression().fit(X[ok], obs[ok])
            modelle[name] = np.clip(lr.predict(np.nan_to_num(X)), *GUARD)

        # Quantilabbildung auf mag10, global und monatlich stratifiziert
        if fit.sum() >= MIN_FIT_ROWS:
            modelle["qmap"] = np.clip(
                quantil_abbildung(era[fit], obs[fit], np.nan_to_num(era)), *GUARD)
            qm = np.full(T, np.nan)
            for m in range(1, 13):
                sel_f, sel_a = fit & (monat == m), (monat == m)
                if sel_f.sum() >= MIN_FIT_ROWS:
                    qm[sel_a] = quantil_abbildung(era[sel_f], obs[sel_f],
                                                  np.nan_to_num(era[sel_a]))
            modelle["qmap_mon"] = np.clip(qm, *GUARD)

        daten[sid] = dict(d=d, obs=obs, era=era, gueltig=gueltig,
                          ist_eval=ist_eval, fit=fit, modelle=modelle)
        if (k + 1) % 25 == 0:
            print(f"  geladen {k+1}/{len(sids)}", flush=True)

    kdf = pd.DataFrame(konv)
    if len(kdf):
        piv = kdf.pivot_table(index="sid", columns="variante", values=["r", "rmse"])
        print("\n=== Zeitstempelkonvention (Median ueber Stationen) ===")
        for v in ("left", "right"):
            print(f"  {v:6s} r={piv[('r', v)].median():.5f}  "
                  f"RMSE={piv[('rmse', v)].median():.4f}")
        print(f"  left besser bei "
              f"{int((piv[('r','left')] > piv[('r','right')]).sum())} von {len(piv)}")
        kdf.to_csv(f"{HIER}/results/zeitstempel_konvention.csv", index=False)
    if args.nur_konvention:
        return

    # ---------- globales Boosting ------------------------------------------
    if not args.ohne_gbm:
        print("\nglobales Boosting: sammle Trainingszeilen ...", flush=True)
        Xs, ys = [], []
        for sid, z in daten.items():
            if sid not in statik.index:
                continue
            Xd = z["d"][OLS_PLUS].to_numpy(np.float32)
            st = statik.loc[sid, GBM_STATIK].to_numpy(np.float32)
            ok = np.where(z["fit"])[0][::3]          # jede dritte Zeile
            if len(ok) < MIN_FIT_ROWS:
                continue
            Xs.append(np.hstack([Xd[ok], np.tile(st, (len(ok), 1))]))
            ys.append(z["obs"][ok])
        Xg, yg = np.vstack(Xs).astype(np.float32), np.concatenate(ys)
        print(f"  {Xg.shape[0]} Zeilen x {Xg.shape[1]} Merkmale, fitte ...", flush=True)
        gbm = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
            early_stopping=True, validation_fraction=0.1, random_state=SEED)
        gbm.fit(Xg, yg)
        del Xg, yg, Xs, ys
        for sid, z in daten.items():
            if sid not in statik.index:
                continue
            Xd = z["d"][OLS_PLUS].to_numpy(np.float32)
            st = statik.loc[sid, GBM_STATIK].to_numpy(np.float32)
            X = np.hstack([Xd, np.tile(st, (len(Xd), 1))])
            z["modelle"]["gbm"] = np.clip(gbm.predict(X), *GUARD)
        print("  Boosting fertig", flush=True)

    # ---------- Durchgang 2: Bewertung -------------------------------------
    zeilen = []
    for sid, z in daten.items():
        obs, era, gueltig, ist_eval = z["obs"], z["era"], z["gueltig"], z["ist_eval"]
        rng = np.random.default_rng(int.from_bytes(sid.encode(), "little") ^ SEED)
        for L in L_STRATA:
            maske = kuenstliche_luecken(gueltig, L, rng, abstand=max(2 * L, 24))
            ziel = maske & ist_eval & gueltig
            if ziel.sum() < 20:
                continue
            y = obs[ziel]
            s_ser = pd.Series(np.where(maske, np.nan, obs), index=idx)
            kand = {"era5_roh": era,
                    "interp": s_ser.interpolate(method="time",
                                                limit_direction="both").to_numpy(),
                    "persist": s_ser.ffill().bfill().to_numpy()}
            kand.update(z["modelle"])
            for name, p in kand.items():
                pv = p[ziel]
                ok = np.isfinite(pv)
                if ok.sum() < 20:
                    continue
                zeilen.append(dict(sid=sid, L=L, verfahren=name,
                                   **metriken(y[ok], pv[ok])))
                for lo, hi in WINDKLASSEN:
                    sel = ok & (y >= lo) & (y < hi)
                    if sel.sum() >= 20:
                        zeilen.append(dict(sid=sid, L=L,
                                           verfahren=f"{name}|wk{lo}-{hi}",
                                           **metriken(y[sel], pv[sel])))

    os.makedirs(f"{HIER}/data", exist_ok=True)
    os.makedirs(f"{HIER}/results", exist_ok=True)

    bdf = pd.DataFrame(bloecke)
    vert = bdf.groupby("laenge_h").size().rename("n_bloecke").reset_index()
    vert["anteil"] = vert.n_bloecke / vert.n_bloecke.sum()
    vert.to_csv(f"{HIER}/data/gap_length_distribution.csv", index=False)
    bdf.to_csv(f"{HIER}/data/gap_blocks.csv", index=False)
    print(f"\n=== Lueckenverteilung ===\n{len(bdf)} Bloecke, "
          f"{int(bdf.laenge_h.sum())} fehlende Stunden "
          f"({100*bdf.laenge_h.sum()/(len(sids)*T):.2f} %), "
          f"Median {bdf.laenge_h.median():.0f} h, Max {bdf.laenge_h.max()} h")

    r = pd.DataFrame(zeilen)
    r.to_csv(f"{HIER}/results/baselines_wind.csv", index=False)
    bericht(r)


def bericht(r: pd.DataFrame) -> None:
    haupt = r[~r.verfahren.str.contains(r"\|", regex=True)].copy()

    def poolrmse(g):
        w = g.n.to_numpy()
        return float(np.sqrt(np.average(g.rmse ** 2, weights=w)))

    print("\n=== RMSE, MEDIAN ueber Stationen (m/s) ===")
    print(haupt.pivot_table(index="verfahren", columns="L", values="rmse",
                            aggfunc="median").round(4).to_string())

    piv = haupt.pivot_table(index=["sid", "L"], columns="verfahren", values="rmse")
    sk = pd.DataFrame({c: 1 - piv[c] / piv["era5_roh"]
                       for c in piv.columns if c != "era5_roh"})
    print("\n=== SKILL gegen rohes ERA5, MEDIAN ueber Stationen ===")
    print(sk.groupby(level="L").median().round(4).to_string())

    gp = haupt.groupby(["verfahren", "L"]).apply(poolrmse, include_groups=False)
    gp = gp.unstack("L")
    print("\n=== RMSE gepoolt ===")
    print(gp.round(4).to_string())
    print("\n=== SKILL gepoolt ===")
    print((1 - gp / gp.loc["era5_roh"]).round(4).to_string())

    wk = r[r.verfahren.str.contains(r"\|", regex=True) & (r.L == 6)].copy()
    if len(wk):
        wk[["verfahren", "klasse"]] = wk.verfahren.str.split("|", expand=True)
        p = wk.pivot_table(index=["sid", "klasse"], columns="verfahren", values="rmse")
        skw = pd.DataFrame({c: 1 - p[c] / p["era5_roh"]
                            for c in p.columns if c != "era5_roh"})
        print("\n=== Windklassen, L=6, RMSE Median ueber Stationen ===")
        print(p.groupby("klasse").median().round(3).to_string())
        print("\n=== Windklassen, L=6, SKILL Median ueber Stationen ===")
        print(skw.groupby(level="klasse").median().round(4).to_string())
        print("\nStationen je Klasse:")
        print(p.groupby("klasse").size().to_string())
        print("\nbewertete Zellen je Klasse:")
        print(wk[wk.verfahren == "era5_roh"].groupby("klasse").n.sum().to_string())


if __name__ == "__main__":
    main()
