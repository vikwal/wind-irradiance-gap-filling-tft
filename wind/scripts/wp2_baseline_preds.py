"""WP2 - Baseline-Vorhersagen je Station als volle Zeitreihe ablegen.

Warum das ein eigener Schritt ist: das Modell wird auf ZENTRIERTEN Luecken in
gleitenden Fenstern bewertet, wp0_baseline.py auf gekachelten Bloecken. Das
sind zwei verschiedene Positionsmengen. Ein Vergleich der beiden Tabellen
waere kein Vergleich - genau die Sorte Fehlpaarung, die auf der Solarseite
einen erfundenen Skill von 85 % erzeugt hat.

Deshalb: die Baselines sagen hier die GANZE Zeitreihe vorher, unabhaengig von
irgendeiner Lueckenmaske. Der Fensterdatensatz traegt sie als zusaetzliche
Referenzkanaele mit, und die Auswertung rechnet Modell und Baselines auf
EXAKT denselben Positionen.

Faltentreu: jedes Stationsmodell und das globale Boosting sehen beim Fit nur
Stunden AUSSERHALB der Bewertungsfalte. Das ist strenger als der
Produktivstand des forecasting_framework, der auf allen beobachteten Stunden
fittet.

Zwei Verfahren sind hier NICHT dabei, mit Absicht:
  * Interpolation und Persistenz - sie haengen von der Lueckenmaske ab und
    lassen sich nicht als lueckenunabhaengige Reihe ablegen. Sie werden im
    Auswerteskript aus dem sichtbaren Messkanal des Fensters gerechnet.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from solar_bc.folds import fold_je_stunde                     # noqa: E402
from wind_bc.config import load_config                        # noqa: E402
from wind_bc.windows import station_ids, stationskoordinaten   # noqa: E402

HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(HIER, "config.yaml")

# Der Produktivstand des forecasting_framework, unveraendert
# (utils/era5_imputation.ERA5_FEATURES) - damit die Baseline die IST-Methode
# ist und nicht eine Variante davon.
OLS_FEATURES = ["mag10", "ratio_100_10", "friction_wind", "wind_gust_10m"]
GBM_STATIK = ["lat", "lon", "hoehe"]
MIN_FIT_ROWS = 30
VERFAHREN = ["ols", "ols_plus", "qmap_mon", "gbm"]


def quantil_abbildung(x_fit, y_fit, x_neu, n_q=100):
    """Empirische Quantilabbildung. Verteilungstreu, im Gegensatz zur
    Regression, die nur den bedingten Erwartungswert trifft und dabei
    systematisch Varianz verliert (von Storch 1999)."""
    if len(x_fit) < MIN_FIT_ROWS:
        return np.full_like(x_neu, np.nan, dtype=np.float64)
    q = np.linspace(0, 100, n_q + 1)
    xq, yq = np.percentile(x_fit, q), np.percentile(y_fit, q)
    return np.interp(x_neu, xq, yq, left=yq[0], right=yq[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--fold", type=int, default=0,
                    help="Bewertungsfalte - auf ihr wird NICHT gefittet")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = args.out or os.path.join(HIER, "data", "baseline_preds")
    os.makedirs(out, exist_ok=True)
    sids = station_ids(cfg)
    if not sids:
        raise SystemExit(f"keine Stationsframes in {cfg['paths']['processed']} "
                         "- erst wp1_build_dataset.py laufen lassen")
    koord = stationskoordinaten(cfg, sids).set_index("station_id")
    guard = tuple(cfg["target"]["guard"])
    ols_plus_feat = list(cfg["features"]["era5"])
    seed = cfg["cv"]["seed"]
    print(f"{len(sids)} Stationen, Bewertungsfalte {args.fold}, "
          f"OLS+ auf {len(ols_plus_feat)} Merkmalen", flush=True)

    rahmen: dict[str, pd.DataFrame] = {}
    preds: dict[str, pd.DataFrame] = {}
    for k, sid in enumerate(sids):
        df = pd.read_parquet(os.path.join(cfg["paths"]["processed"],
                                          f"Station_{sid}.parquet"))
        fold = fold_je_stunde(sid, df.index, cfg["cv"]["n_folds"], seed)
        y = df["ws_obs"].to_numpy(float)
        fit = df["y_valid"].to_numpy() & (fold != args.fold)
        p = pd.DataFrame(index=df.index)

        for name, feats in (("ols", OLS_FEATURES), ("ols_plus", ols_plus_feat)):
            X = df[feats].to_numpy(float)
            ok = fit & np.isfinite(X).all(axis=1)
            if ok.sum() >= MIN_FIT_ROWS:
                lr = LinearRegression().fit(X[ok], y[ok])
                p[name] = np.clip(lr.predict(np.nan_to_num(X)), *guard)
            else:
                p[name] = np.nan

        era = df["mag10"].to_numpy(float)
        monat = df.index.month.to_numpy()
        qm = np.full(len(df), np.nan)
        for m in range(1, 13):
            f_m, a_m = fit & (monat == m), (monat == m)
            if f_m.sum() >= MIN_FIT_ROWS:
                qm[a_m] = quantil_abbildung(era[f_m], y[f_m],
                                            np.nan_to_num(era[a_m]))
        p["qmap_mon"] = np.clip(qm, *guard)

        rahmen[sid] = df
        preds[sid] = p
        if (k + 1) % 25 == 0:
            print(f"  Stationsmodelle {k+1}/{len(sids)}", flush=True)

    # --- globales Boosting: ein Modell ueber alle Stationen ----------------
    print("sammle Trainingszeilen fuer das globale Boosting ...", flush=True)
    Xs, ys = [], []
    for sid, df in rahmen.items():
        fold = fold_je_stunde(sid, df.index, cfg["cv"]["n_folds"], seed)
        fit = df["y_valid"].to_numpy() & (fold != args.fold)
        st = koord.loc[sid, GBM_STATIK].to_numpy(np.float32)
        # jede dritte Zeile: bei 204 Stationen x 26496 h sonst 3.6 Mio.
        # Zeilen. Wind ist stundenweise stark autokorreliert, die
        # Ausduennung kostet praktisch keine Information.
        w = np.where(fit)[0][::3]
        if len(w) < MIN_FIT_ROWS:
            continue
        Xd = df[ols_plus_feat].to_numpy(np.float32)[w]
        Xs.append(np.hstack([Xd, np.tile(st, (len(w), 1))]))
        ys.append(df["ws_obs"].to_numpy(np.float32)[w])
    Xg, yg = np.vstack(Xs).astype(np.float32), np.concatenate(ys)
    print(f"  {Xg.shape[0]} Zeilen x {Xg.shape[1]} Merkmale, fitte ...",
          flush=True)
    gbm = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
        early_stopping=True, validation_fraction=0.1, random_state=seed)
    gbm.fit(Xg, yg)
    del Xg, yg, Xs, ys

    for sid, df in rahmen.items():
        st = koord.loc[sid, GBM_STATIK].to_numpy(np.float32)
        X = np.hstack([df[ols_plus_feat].to_numpy(np.float32),
                       np.tile(st, (len(df), 1))])
        preds[sid]["gbm"] = np.clip(gbm.predict(X), *guard)
        preds[sid].to_parquet(os.path.join(out, f"Station_{sid}.parquet"))

    # --- Kontrollzahlen ----------------------------------------------------
    zeilen = []
    for sid, df in rahmen.items():
        fold = fold_je_stunde(sid, df.index, cfg["cv"]["n_folds"], seed)
        ev = df["y_valid"].to_numpy() & (fold == args.fold)
        y = df["ws_obs"].to_numpy(float)[ev]
        z = {"sid": sid, "n": int(ev.sum())}
        e = df["mag10"].to_numpy(float)[ev]
        z["era5_roh"] = float(np.sqrt(((y - e) ** 2).mean()))
        for v in VERFAHREN:
            pv = preds[sid][v].to_numpy(float)[ev]
            z[v] = float(np.sqrt(((y - pv) ** 2).mean()))
        zeilen.append(z)
    r = pd.DataFrame(zeilen)
    r.to_csv(os.path.join(cfg["paths"]["results"], "wp2_baseline_preds.csv"),
             index=False)
    print(f"\ngeschrieben: {out}/Station_*.parquet ({len(preds)} Stationen)")
    print("\n=== Kontrolle, ALLE Bewertungsstunden der Falte "
          f"{args.fold} (nicht nur Lueckenpositionen) ===")
    print("Median ueber Stationen, RMSE m/s:")
    for v in ["era5_roh"] + VERFAHREN:
        skill = 1 - r[v] / r["era5_roh"]
        print(f"  {v:10s} {r[v].median():.4f}   Skill {skill.median():+.4f}")


if __name__ == "__main__":
    main()
