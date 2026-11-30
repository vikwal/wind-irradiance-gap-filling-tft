#!/usr/bin/env python3
"""Punktweise Solar-Baselines je Station als volle Zeitreihe ablegen.

Das Gegenstueck zu wind/scripts/wp2_baseline_preds.py, das es solarseitig bis
2026-09-04 nicht gab: die Reihen des Abschlusslaufs tragen nur y_modell,
y_cams und y_era5, und die Kontextbaseline wird in auswertung/sammeln.py als
Kt-Interpolation rekonstruiert. Ein GELERNTER punktweiser Konkurrent fehlte
damit vollstaendig - waehrend die Windseite mit y_gbm genau den hat. Der
naheliegende Einwand eines Gutachters ("eine stationsweise Regression auf das
Satellitenprodukt tut es doch auch") war deshalb solarseitig unbeantwortbar.

Drei Verfahren, alle punktweise:

  lin   Stationsweise lineare Regression von den Kovariaten DESSELBEN
        Zeitschritts auf die Messung. Eingang sind CAMS und ERA5 zusammen,
        nicht CAMS allein: der Einwand ist erst dann erledigt, wenn die
        Regression alles bekommt, was das Modell punktweise auch sieht.
        Ein schwaecherer Eingang haette einen Strohmann ergeben.

  qm    Stationsweise empirische Quantilabbildung CAMS -> Messung, je
        KALENDERMONAT gefittet. Genau wie qmap_mon auf der Windseite. Sie
        trifft die Verteilung statt des bedingten Erwartungswerts und
        verliert deshalb keine Varianz (von Storch 1999) - der einzige
        Grund, sie neben der Regression noch zu fuehren.

  gbm   EIN globales HistGradientBoostingRegressor-Modell ueber alle
        Stationen, je Zielkanal eines. Das ist der staerkste punktweise
        Konkurrent und das direkte Gegenstueck zu y_gbm auf der Windseite
        sowie zum universellen Lueckenfueller von Koerner et al. (2018).
        Die Stationsidentitaet ist als Merkmal erlaubt (lat/lon/Hoehe, wie
        wind/scripts/wp2_baseline_preds.py) - das Modell hat ein
        Station-Embedding, ein Konkurrent ohne jede Stationsinformation
        waere kein fairer Vergleich.

PUNKTWEISE heisst hier woertlich: die Vorhersage an einer Lueckenposition
benutzt ausschliesslich Groessen DESSELBEN Zeitschritts (CAMS, ERA5,
Sonnengeometrie, Zeitmerkmale, Stationsstatik). Kein eigener Messwert der
Station, an keinem Schritt. Damit ist der Skill dieser Verfahren per
Konstruktion unabhaengig von der Lueckenlaenge - flach ueber alle Schichten,
wie y_gbm auf der Windseite - und genau das macht sie zur richtigen
Vergleichsgroesse fuer die Frage, was das Modell aus dem KONTEXT holt.

Deshalb auch hier, wie bei Wind: die Baselines sagen die GANZE Zeitreihe
vorher, unabhaengig von jeder Lueckenmaske. Die Auswertung rechnet Modell und
Baselines danach auf EXAKT denselben Positionen; eine eigene Positionsmenge
je Verfahren war solarseitig schon einmal die Ursache eines erfundenen Skills
von 85 % (solar_bc/windows.py::_referenz_aus_frame).

Faltentreu, und zwar strenger als noetig: gefittet wird ausschliesslich auf
Zellen mit ist_test == False (Phase trainval) bzw. zusaetzlich ausserhalb der
Bewertungsfalte (Phase fold{k}). solar_bc.folds.aufteilung liefert beide
Hashes an EINER Stelle, damit nicht versehentlich der eine ohne den anderen
angewandt wird.

NIE NaN: auswertung/sammeln.py wertet eine Schicht nur dort aus, wo JEDES
aktive Verfahren endlich ist. Ein einziges NaN in einer neuen Spalte wuerde
also still Positionen aus der Bewertung nehmen und JEDE bereits berichtete
Zahl verschieben. Wo eine stationsweise Anpassung zu wenig Stuetzpunkte hat,
faellt sie deshalb auf das globale Boosting zurueck; jeder Rueckfall wird mit
Station und Zeilenzahl protokolliert statt stillschweigend hingenommen.

Aufruf:

    .venv/bin/python scripts/baselines_solar_punktweise.py --phase trainval
    .venv/bin/python scripts/baselines_solar_punktweise.py --phase fold0
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solar_bc.config import load_config                    # noqa: E402
from solar_bc.folds import aufteilung                      # noqa: E402
from solar_bc.windows import station_ids                   # noqa: E402

HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(HIER, "config.yaml")

ZIELE = ("ghi", "dhi")

# CAMS-Spalten des Stationsframes, wie solar_bc.windows.CAMS_FEATURES sie
# fuehrt. cams_reliability bleibt dabei: er ist der Verfuegbarkeitskanal des
# Satellitenprodukts und sagt, wie sehr man dem uebrigen CAMS-Satz an dieser
# Stelle glauben darf.
CAMS_MERKMALE = ["cams_ghi", "cams_bhi", "cams_dhi", "cams_bni",
                 "cams_ghi_clear", "cams_bhi_clear", "cams_dhi_clear",
                 "cams_bni_clear", "cams_toa", "cams_reliability"]

# ERA5, punktweise am Stationsort. Das ist bewusst NICHT die Gitternachbar-
# schaft, die das Modell sieht: die ist raeumlicher Kontext, kein punktweiser
# Eingang. Eine Baseline, die die Nachbarschaft mitbekaeme, waere keine
# punktweise Baseline mehr und wuerde die Frage des Gutachters nicht
# beantworten.
ERA5_MERKMALE = ["ghi", "bhi", "ghi_clear", "bhi_clear", "toa", "albedo",
                 "cloud_total", "cloud_low", "cloud_mid", "cloud_high",
                 "water_vapour", "k_c", "f_dir", "dhi_era5", "lw_cre",
                 "temp_2m", "pressure", "dew_dep"]

# Dimensionslose Verhaeltnisse. Fuer die lineare Regression waeren sie
# redundant, fuer Baeume nicht: ein Baum kann kt = ghi/toa nicht aus zwei
# Spalten bilden, sondern muesste den Quotienten stueckweise nachbauen. Sie
# sind ausserdem die physikalisch sinnvollen Normierungen (Clearness-Index,
# Clear-Sky-Index, Diffusanteil) und damit ueber Stationen und Jahreszeiten
# hinweg vergleichbar - genau das, was ein GLOBALES Modell braucht.
VERHAELTNIS_MERKMALE = ["kt_cams", "kc_cams", "kd_cams", "kt_era5"]

# Zeit. Sinus/Kosinus statt Rohwerten, sonst haette Mitternacht den maximalen
# Abstand zu 23:30 Uhr. Ortszeit (windows.timezone_offset_hours), damit der
# Tagesgang ueber alle Stationen dieselbe Phase hat.
ZEIT_MERKMALE = ["stunde_sin", "stunde_cos", "jahr_sin", "jahr_cos"]

# Stationsstatik, wortgleich zu GBM_STATIK in wp2_baseline_preds.py. Lage und
# Hoehe identifizieren die Station eindeutig; das globale Boosting kann daran
# stationsspezifische Abweichungen lernen, so wie das Modell es ueber sein
# Station-Embedding tut.
STATIK_MERKMALE = ["lat", "lon", "hoehe"]

LIN_MERKMALE = CAMS_MERKMALE + ERA5_MERKMALE
GBM_MERKMALE = (CAMS_MERKMALE + ERA5_MERKMALE + VERHAELTNIS_MERKMALE
                + ZEIT_MERKMALE + STATIK_MERKMALE)

# Mindestumfaenge. Fuer die Regression grosszuegiger als die 30 der Windseite,
# weil hier 28 statt 4 Praediktoren angepasst werden; fuer die Quantil-
# abbildung je Kalendermonat, wo drei Jahre Messung rund 4000 Tagschritte je
# Monat liefern - 100 ist also weit unter jedem realen Fall und faengt nur
# Stationen mit sehr kurzer Aufzeichnung ab.
MIN_FIT_LIN = 500
MIN_FIT_QM = 100
MIN_FIT_GBM = 200


def quantil_abbildung(x_fit, y_fit, x_neu, n_q=100):
    """Empirische Quantilabbildung. Verteilungstreu, im Gegensatz zur
    Regression, die nur den bedingten Erwartungswert trifft und dabei
    systematisch Varianz verliert (von Storch 1999). Wortgleich zu
    wind/scripts/wp2_baseline_preds.py - zwei Fassungen derselben Formel
    waeren die sicherste Art, die beiden Kapitel auseinanderlaufen zu
    lassen."""
    q = np.linspace(0, 100, n_q + 1)
    xq, yq = np.percentile(x_fit, q), np.percentile(y_fit, q)
    return np.interp(x_neu, xq, yq, left=yq[0], right=yq[-1])


def baue_merkmale(df: pd.DataFrame, statik: pd.Series,
                  versatz_h: float) -> pd.DataFrame:
    """Volle Merkmalstabelle ueber den GANZEN Stationsindex.

    Ueber den ganzen Index und nicht nur ueber die Zielpositionen, weil die
    Vorhersagereihe lueckenunabhaengig abgelegt wird (siehe Modul-Docstring).
    """
    m = df[CAMS_MERKMALE + ERA5_MERKMALE].astype(np.float64).copy()
    # Nenner abgesichert: nachts geht cams_toa gegen null, und ein Quotient
    # 0/0 waere ein NaN in einer Spalte, die nie NaN sein darf.
    m["kt_cams"] = df["cams_ghi"] / np.maximum(df["cams_toa"], 1.0)
    m["kc_cams"] = df["cams_ghi"] / np.maximum(df["cams_ghi_clear"], 1.0)
    m["kd_cams"] = df["cams_dhi"] / np.maximum(df["cams_ghi"], 1.0)
    m["kt_era5"] = df["ghi"] / np.maximum(df["toa"], 1.0)

    lok = df.index + pd.Timedelta(hours=versatz_h)
    stunde = lok.hour.to_numpy(float) + lok.minute.to_numpy(float) / 60.0
    tag = lok.dayofyear.to_numpy(float) + stunde / 24.0
    m["stunde_sin"] = np.sin(2 * np.pi * stunde / 24.0)
    m["stunde_cos"] = np.cos(2 * np.pi * stunde / 24.0)
    m["jahr_sin"] = np.sin(2 * np.pi * tag / 365.25)
    m["jahr_cos"] = np.cos(2 * np.pi * tag / 365.25)

    for s in STATIK_MERKMALE:
        m[s] = float(statik[s])
    return m


def _fuelle(X: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Fehlende Praediktoren durch den Trainingsmedian derselben Spalte
    ersetzen.

    np.nan_to_num, wie es die Windseite benutzt, waere hier falsch: eine
    fehlende CAMS-Globalstrahlung als 0 zu lesen heisst "es ist Nacht" und
    zoege die Vorhersage mitten am Tag auf null. Der Median ist die
    ahnungsloseste Fuellung, die nicht luegt. Er stammt ausschliesslich aus
    Trainingszeilen - sonst floesse ueber die Fuellstatistik Testinformation
    zurueck.
    """
    X = np.array(X, dtype=np.float64, copy=True)
    fehlt = ~np.isfinite(X)
    if not fehlt.any():
        return X
    quelle = X[fit] if fit.any() else X
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(np.where(np.isfinite(quelle), quelle, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X[fehlt] = np.take(med, np.nonzero(fehlt)[1])
    return X


def phase_maske(cfg: dict, sid: str, index: pd.DatetimeIndex,
                fold: int | None) -> np.ndarray:
    """Zellen, auf denen gefittet werden DARF.

    fold None  -> alles ausser dem Testset (Phase trainval; das Modell des
                  Testlaufs hat genau dieselbe Menge gesehen)
    fold k     -> zusaetzlich ohne die Bewertungsfalte k
    """
    f, ist_test = aufteilung(cfg, sid, index)
    erlaubt = ~ist_test
    if fold is not None:
        erlaubt &= (f != fold)
    return erlaubt


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--phase", default="trainval",
                    help="trainval (nur Testzellen ausgenommen) oder fold{k}")
    ap.add_argument("--out", default=None)
    ap.add_argument("--gbm-schrittweite", type=int, default=1,
                    help="jede n-te Trainingszeile ins globale Boosting")
    ap.add_argument("--gbm-max-iter", type=int, default=2000,
                    help="Obergrenze der Baeume; Abbruch regelt early stopping")
    args = ap.parse_args()

    fold = None if args.phase == "trainval" else int(args.phase.replace("fold", ""))
    cfg = load_config(args.config)
    ergebnisse = cfg["paths"]["results"]
    out = args.out or os.path.join(
        ergebnisse, "baselines_punktweise"
        + ("" if fold is None else f"_fold{fold}"))
    os.makedirs(out, exist_ok=True)

    sids = station_ids(cfg)
    if not sids:
        raise SystemExit(f"keine Stationsframes in {cfg['paths']['processed']}")
    stat = pd.read_csv(cfg["paths"]["stations_list"], dtype={"Stations_id": str})
    stat["station_id"] = stat["Stations_id"].str.zfill(5)
    stat = (stat.rename(columns={"Stationshoehe": "hoehe", "geoBreite": "lat",
                                 "geoLaenge": "lon"})
            .drop_duplicates("station_id").set_index("station_id"))
    versatz = float(cfg["windows"]["timezone_offset_hours"])
    seed = int(cfg["cv"]["seed"])
    spalten = sorted(set(["ghi_obs", "dhi_obs", "y_valid_ghi", "y_valid_dhi"]
                         + CAMS_MERKMALE + ERA5_MERKMALE))

    print(f"Phase {args.phase}: {len(sids)} Stationen, "
          f"{len(LIN_MERKMALE)} Merkmale linear, {len(GBM_MERKMALE)} im "
          f"Boosting -> {out}", flush=True)

    merkmale: dict[str, pd.DataFrame] = {}
    beob: dict[str, pd.DataFrame] = {}
    fitmaske: dict[str, np.ndarray] = {}
    preds: dict[str, pd.DataFrame] = {}
    rueckfaelle: list[str] = []
    t0 = time.time()

    for k, sid in enumerate(sids):
        df = pd.read_parquet(os.path.join(cfg["paths"]["processed"],
                                          f"Station_{sid}.parquet"),
                             columns=spalten)
        erlaubt = phase_maske(cfg, sid, df.index, fold)
        M = baue_merkmale(df, stat.loc[sid], versatz)
        p = pd.DataFrame(index=df.index)
        n_zeilen = {}

        for ziel in ZIELE:
            y = df[f"{ziel}_obs"].to_numpy(float)
            # Gefittet wird auf genau der Population, die spaeter auch
            # vorhergesagt wird: gueltige Zielschritte (y_valid_* enthaelt die
            # Tagmaske bereits). Auf Nachtschritten zu fitten wuerde die
            # Quantilabbildung mit der Nullmasse ueberschwemmen.
            fit = erlaubt & df[f"y_valid_{ziel}"].to_numpy(bool) & np.isfinite(y)
            n_zeilen[ziel] = int(fit.sum())

            X = _fuelle(M[LIN_MERKMALE].to_numpy(float), fit)
            if fit.sum() >= MIN_FIT_LIN:
                lr = LinearRegression().fit(X[fit], y[fit])
                p[f"lin_{ziel}"] = np.maximum(lr.predict(X), 0.0)
            else:
                p[f"lin_{ziel}"] = np.nan
                rueckfaelle.append(f"lin_{ziel} Station {sid}: nur "
                                   f"{int(fit.sum())} Trainingszeilen")

            # Quantilabbildung: Eingang ist das SATELLITENPRODUKT, also
            # cams_ghi bzw. cams_dhi - der jeweils gleichnamige Kanal. Der
            # Monatsschnitt spiegelt qmap_mon der Windseite; er faengt den
            # Jahresgang des CAMS-Bias auf, den eine einzige Abbildung ueber
            # alle Monate mitteln wuerde.
            x = df[f"cams_{ziel}"].to_numpy(float)
            monat = df.index.month.to_numpy()
            qm = np.full(len(df), np.nan)
            x_sicher = np.where(np.isfinite(x), x, 0.0)
            for m in range(1, 13):
                f_m = fit & (monat == m) & np.isfinite(x)
                a_m = monat == m
                if f_m.sum() >= MIN_FIT_QM:
                    qm[a_m] = quantil_abbildung(x[f_m], y[f_m], x_sicher[a_m])
                elif (a_m & df[f"y_valid_{ziel}"].to_numpy(bool)).any():
                    rueckfaelle.append(
                        f"qm_{ziel} Station {sid} Monat {m:02d}: nur "
                        f"{int(f_m.sum())} Trainingszeilen")
            p[f"qm_{ziel}"] = np.maximum(qm, 0.0)

        merkmale[sid] = M
        beob[sid] = df[[f"{z}_obs" for z in ZIELE]
                       + [f"y_valid_{z}" for z in ZIELE]]
        fitmaske[sid] = erlaubt
        preds[sid] = p
        if (k + 1) % 25 == 0:
            print(f"  Stationsmodelle {k+1}/{len(sids)}  "
                  f"({time.time()-t0:.0f} s)", flush=True)
        if k < 5 or (k + 1) % 25 == 0:
            print(f"    {sid}: Trainingszeilen ghi {n_zeilen['ghi']}, "
                  f"dhi {n_zeilen['dhi']}", flush=True)

    # --- globales Boosting: EIN Modell je Zielkanal ueber alle Stationen ----
    for ziel in ZIELE:
        Xs, ys = [], []
        for sid in sids:
            g = beob[sid]
            fit = (fitmaske[sid] & g[f"y_valid_{ziel}"].to_numpy(bool)
                   & np.isfinite(g[f"{ziel}_obs"].to_numpy(float)))
            # Ausduennungsschritt, wie ihn die Windseite gegen 3.6 Mio.
            # Zeilen braucht. Solar kommt mit 94 statt 204 Stationen und nur
            # Tagschritten auf 1.8 Mio. Zeilen, die auf 256 Kernen in unter
            # einer Minute durchlaufen - deshalb steht die Vorgabe hier auf
            # 1, also ALLE Trainingszeilen. Ausduennen waere hier reine
            # Selbstschwaechung des Konkurrenten.
            w = np.flatnonzero(fit)[::args.gbm_schrittweite]
            if len(w) < MIN_FIT_GBM:
                rueckfaelle.append(f"gbm_{ziel} Station {sid}: nur {len(w)} "
                                   "Trainingszeilen, traegt nichts bei")
                continue
            Xs.append(merkmale[sid][GBM_MERKMALE].to_numpy(np.float32)[w])
            ys.append(g[f"{ziel}_obs"].to_numpy(np.float32)[w])
        Xg, yg = np.vstack(Xs), np.concatenate(ys)
        print(f"Boosting {ziel}: {Xg.shape[0]} Zeilen x {Xg.shape[1]} "
              "Merkmale, fitte ...", flush=True)
        t1 = time.time()
        # Lernrate, Blattzahl und die Abbruchregel wie in
        # wind/scripts/wp2_baseline_preds.py, NUR max_iter ist hier 2000
        # statt 400: mit 400 lief der Fit in beiden Kanaelen in die
        # Obergrenze statt in das early stopping, das Modell war also noch
        # nicht auskonvergiert. Ein kuenstlich abgeschnittener Konkurrent
        # waere genau der Strohmann, den dieses Skript widerlegen soll -
        # der Vergleich zaehlt nur, wenn das Boosting sein Bestes zeigen
        # durfte. Der Fit kostet auf CPU rund anderthalb Minuten je Kanal.
        #
        # NACHGEMESSEN (2026-09-04, auf den Testpositionen, Median ueber
        # Stationen), damit der Einwand "der Konkurrent war untertrainiert"
        # nicht offen bleibt:
        #     Baeume    400     2000     6000
        #     GHI    0.1335   0.1370   0.1376 (bricht bei 2786 selbst ab)
        #     DHI    0.2410   0.2579   0.2655
        # GHI ist bei 2000 auskonvergiert. DHI gewaenne mit 6000 Baeumen noch
        # 0.008 - gemessen, nicht geschaetzt - und bliebe damit immer noch
        # 0.09 bis 0.18 unter dem Modell. 2000 bleibt deshalb die Vorgabe:
        # der Unterschied zum Modell ist strukturell, nicht eine Frage der
        # Baumzahl, und ueber alle Phasen (trainval und die drei Falten)
        # dieselbe Kapazitaet zu fahren ist mehr wert als die letzten 0.008.
        gbm = HistGradientBoostingRegressor(
            max_iter=args.gbm_max_iter, learning_rate=0.08, max_leaf_nodes=63,
            early_stopping=True, validation_fraction=0.1, random_state=seed)
        gbm.fit(Xg, yg)
        print(f"  fertig nach {time.time()-t1:.0f} s, "
              f"{gbm.n_iter_} Iterationen", flush=True)
        del Xg, yg, Xs, ys
        for sid in sids:
            X = merkmale[sid][GBM_MERKMALE].to_numpy(np.float32)
            preds[sid][f"gbm_{ziel}"] = np.maximum(gbm.predict(X), 0.0)

    # --- Rueckfall und Ablage ---------------------------------------------
    n_gefuellt = 0
    for sid in sids:
        p = preds[sid]
        for ziel in ZIELE:
            for v in ("lin", "qm"):
                s = p[f"{v}_{ziel}"]
                fehlt = ~np.isfinite(s.to_numpy(float))
                if fehlt.any():
                    n_gefuellt += int(fehlt.sum())
                    p.loc[fehlt, f"{v}_{ziel}"] = p.loc[fehlt, f"gbm_{ziel}"]
        p = p[[f"{v}_{z}" for v in ("lin", "qm", "gbm") for z in ZIELE]]
        p = p.astype(np.float32)
        if not np.isfinite(p.to_numpy(float)).all():
            raise SystemExit(f"Station {sid}: NaN in der Baselinereihe - "
                             "das duerfte nach dem Rueckfall nicht mehr "
                             "vorkommen")
        p.to_parquet(os.path.join(out, f"Station_{sid}.parquet"))

    print(f"\ngeschrieben: {out}/Station_*.parquet ({len(sids)} Stationen)")
    if rueckfaelle:
        print(f"\n=== {len(rueckfaelle)} Rueckfaelle auf das globale "
              f"Boosting ({n_gefuellt} Schritte) ===")
        for z in rueckfaelle:
            print("  " + z)
    else:
        print("\nkeine Rueckfaelle: jede Station hatte genug Stuetzpunkte "
              "fuer beide stationsweisen Verfahren")


if __name__ == "__main__":
    main()
