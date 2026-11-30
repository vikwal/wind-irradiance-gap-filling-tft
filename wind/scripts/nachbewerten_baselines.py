#!/usr/bin/env python
"""Die drei uebrigen Baselines auf DENSELBEN Testpositionen nachbewerten.

Angelegt 2026-09-04. Abschnitt IV-E des Papiers nennt stationsweise
Transferfunktionen von der Reanalyse auf die Messung (lineare Anpassung und
Quantilabbildung) als Baselines. Auf der Windseite gab es die Zahlen nicht:
`wind/scripts/wp2_baseline_preds.py` rechnet je Station vier Spalten
(ols, ols_plus, qmap_mon, gbm) und legt sie als volle Zeitreihe ab, aber
`BASELINES = ["gbm"]` in `wind/scripts/hpo_wind_tft.py` traegt nur das
Boosting in den Fensterdatensatz. Nur das Boosting stand damit je auf den
Testpositionen.

Was dieses Skript tut
---------------------
Es trainiert NICHTS. Es laedt das fertige Testmodell aus
`modell_testmodell.pt`, baut denselben Bewertungsdatensatz wie die Phase
`testmodell` von `wind/scripts/final_wind_tft.py` - nur mit der erweiterten
Baselineliste - und schreibt die Reihen in ein NEUES Verzeichnis. Die
Belegdateien des Papiers unter `reihen_testmodell/` und
`metriken_testmodell.json` werden nicht angefasst.

Warum die Liste ueber das Modulattribut gesetzt wird
----------------------------------------------------
`baue_falten` liest `BASELINES` und `BASELINE_DIR` zur Laufzeit aus dem
Modulnamensraum von `hpo_wind_tft` (dort Zeile 393, die einzige Lesestelle
innerhalb des Moduls). Ein `hpo_wind_tft.BASELINES = [...]` vor dem Aufruf
wirkt deshalb, ohne dass am Bestand etwas geaendert werden muss - und der
naechste HPO-Lauf traegt weiterhin nur das Boosting mit, so wie es dort
begruendet ist.

Die Falle, wegen der es die Kontrolle unten gibt
------------------------------------------------
Die Auswertungspipeline (`auswertung/sammeln.py`, Regel 1) wertet je Schicht
nur Positionen, an denen JEDES aktive Verfahren endlich ist. Drei zusaetzliche
Spalten koennen damit still Positionen verwerfen und Zahlen verschieben, die
schon im Paper stehen. `qmap_mon` ist genau dort duenn, wo eine Station zu
wenige Stunden je Kalendermonat hat. Deshalb meldet dieses Skript je Schicht,
wie viele Zeilen NICHT-endliche Werte in den neuen Spalten haben, und
vergleicht die Zeilenzahlen mit den bestehenden Reihen.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import hpo_wind_tft                                             # noqa: E402

# MUSS vor `baue_falten` stehen und vor dem Import der Funktionen aus
# final_wind_tft (das Modul importiert baue_falten, aber die Funktion liest
# ihre Konstanten aus IHREM Modul - hier).
ERWEITERT = ["gbm", "ols", "ols_plus", "qmap_mon"]
hpo_wind_tft.BASELINES = list(ERWEITERT)

from hpo_wind_tft import (BEWERTUNG_MAX_SPAN, DEFAULT_CONFIG,    # noqa: E402
                          baue_falten, bewerte_falte, modellbauer, straten)
from final_wind_tft import (hole_params, je_station,             # noqa: E402
                            reihen_einer_falte, zeitachsen)
from solar_bc.optuna_robust import robustes_storage              # noqa: E402
from wind_bc.config import load_config                           # noqa: E402
from wind_bc.windows import (bewertung_vereinheitlichen,         # noqa: E402
                             station_ids, stationskoordinaten)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--trial", default="best")
    ap.add_argument("--storage", default=None)
    ap.add_argument("--lauf-dir",
                    default="/mnt/nvme1/synthetic/wind_bc/final/"
                            "trial071_richtung")
    ap.add_argument("--unter", default="reihen_testmodell_baselines",
                    help="NEUES Unterverzeichnis fuer die Reihen")
    ap.add_argument("--vergleich", default="reihen_testmodell",
                    help="bestehende Reihen fuer den Zeilenvergleich")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ohne-metriken", action="store_true",
                    help="nur die Reihen schreiben, kein bewerte_falte")
    ap.add_argument("--n-stationen", type=int, default=0,
                    help="nur fuer den Rauchtest")
    args = ap.parse_args()

    cfg = load_config(args.config)
    storage = robustes_storage(args.storage or os.environ["OPTUNA_STORAGE"])
    trial, p = hole_params(storage, args.trial)
    seed = cfg["cv"]["seed"]
    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Trial {trial.number}, Geraet {geraet}, Baselines {ERWEITERT}",
          flush=True)

    pfad_ck = os.path.join(args.lauf_dir, "modell_testmodell.pt")
    ck = torch.load(pfad_ck, map_location="cpu", weights_only=False)
    mit_richtung = bool(ck.get("mit_richtung", False))
    ids = [str(s) for s in ck["stationen"]]
    if args.n_stationen:
        ids = ids[: args.n_stationen]
    # Die Stationsliste MUSS die des Trainings sein: das Embedding ist eine
    # Tabelle mit einer Zeile je Stationsindex, eine andere Reihenfolge
    # vertauschte still die gelernten Zeilen.
    if not args.n_stationen and ids != station_ids(cfg):
        raise SystemExit("Stationsliste des Checkpoints weicht von "
                         "station_ids(cfg) ab - Reihenfolge pruefen.")
    abw = {k: (p.get(k), ck["params"].get(k))
           for k in set(p) | set(ck["params"])
           if p.get(k) != ck["params"].get(k)}
    if abw:
        raise SystemExit(f"{pfad_ck} wurde mit anderen Parametern "
                         f"trainiert: {abw}")
    print(f"{pfad_ck}: {len(ids)} Stationen, {ck.get('epochen')} Epochen, "
          f"mit_richtung={mit_richtung}", flush=True)

    # --- Datensatz wie in der Phase 'testmodell' ---------------------------
    # folds[0] und modus 'test': das Testset ist die Zellmenge aus
    # cv.test_seed und haengt nicht an der Falte, die Falte setzt hier nur
    # denselben Ausgangszustand wie im Abschlusslauf.
    folds = list(trial.user_attrs.get("folds", [0, 1, 2]))
    print("Falten bauen (liest 204 Stationsparquets plus Baselines) ...",
          flush=True)
    t0 = time.time()
    paare = baue_falten(cfg, ids, folds, seed, p, 0,
                        mit_richtung=mit_richtung)
    basis_ev = paare[0][1]
    te = copy.copy(basis_ev)
    te.fold, te.modus = folds[0], "test"
    te = bewertung_vereinheitlichen(cfg, te, BEWERTUNG_MAX_SPAN)
    T = float(te.T)
    print(f"  {len(te.stationen)} Stationen, {len(te.starts)} Fenster, "
          f"T={T:.0f} h, {te.n_vars} Variablen, "
          f"Baselines {te.baseline_namen}  ({time.time()-t0:.0f} s)",
          flush=True)
    if list(te.baseline_namen) != ERWEITERT:
        raise SystemExit(f"Baselineliste im Datensatz ist "
                         f"{te.baseline_namen}, erwartet {ERWEITERT}")

    # --- Vorhersagefunktion aus dem gesicherten Modell ---------------------
    # Ueber `modellbauer`, nicht nachgebaut: Zielform, Ruecknormierung und
    # Guard sollen dieselbe eine Stelle bleiben. Eine Kopie liefe still
    # auseinander, weil beide Wege plausible Zahlen ergaeben.
    baue_modell, mach_vorhersage = modellbauer(cfg, te, p, geraet, seed)
    modell = baue_modell()
    modell.load_state_dict(ck["state_dict"])
    modell.eval()
    vorhersage = mach_vorhersage(modell)

    koord = stationskoordinaten(cfg, list(te.stationen))
    hoehe = koord["hoehe"].to_numpy(float)
    lab = [x for x, _ in straten(cfg, T)]

    # --- Kennzahlen (jede Baseline auf IHREN endlichen Positionen) ---------
    if not args.ohne_metriken:
        print("bewerte_falte auf dem Testset ...", flush=True)
        t0 = time.time()
        d = bewerte_falte(cfg, vorhersage, te, geraet, args.workers, hoehe)
        sk = float(np.mean([d[x]["modell"]["skill"] for x in lab]))
        print(f"  mittlerer Skill Modell {sk:.5f} "
              f"({(time.time()-t0)/60:.0f} min)", flush=True)
        for x in lab:
            zeile = "  ".join(
                f"{v}={d[x][v]['skill']:.4f}"
                for v in ["modell"] + ERWEITERT if v in d[x])
            print(f"    L{x:>4}: {zeile}", flush=True)
        aus = {"aus_trial": trial.number, "lauf": args.lauf_dir,
               "quelle_modell": pfad_ck,
               "baselines": ERWEITERT,
               "verfahren": "Kein Training. Das Testmodell aus "
                            "modell_testmodell.pt wird auf demselben "
                            "Testsatz ausgewertet wie in der Phase "
                            "'testmodell', nur mit vier statt einer "
                            "Baselinespalte im Fensterdatensatz.",
               "test": d, "skill_mittel_test": sk}
        pfad_j = os.path.join(args.lauf_dir,
                              "metriken_testmodell_baselines.json")
        with open(pfad_j, "w") as f:
            json.dump(aus, f, indent=1, default=float)
        print(f"  -> {pfad_j}", flush=True)

    # --- Reihen ------------------------------------------------------------
    unter = os.path.join(args.lauf_dir, args.unter)
    os.makedirs(unter, exist_ok=True)
    print(f"Reihen des Testsets nach {unter} ...", flush=True)
    t0 = time.time()
    zeiten = zeitachsen(cfg, te.stationen)
    r, _rr = reihen_einer_falte(cfg, vorhersage, te, geraet, args.workers,
                                zeiten, -1, "test")
    print(f"  gerechnet ({(time.time()-t0)/60:.0f} min)", flush=True)

    # Richtungsreihen werden NICHT geschrieben: die Richtungsauswertung liest
    # weiter reihen_testmodell/, dort aendert sich nichts.
    bericht = []
    for label, df in r.items():
        df = df.sort_values(["station_id", "zeit"], ignore_index=True)
        dop = int(df.duplicated(["station_id", "zeit"]).sum())
        if dop:
            raise SystemExit(f"test L{label}: {dop} Doppelungen")
        df.to_parquet(os.path.join(unter, f"test_L{label}.parquet"),
                      index=False)
        je_station(df).to_csv(
            os.path.join(unter, f"test_L{label}_je_station.csv"), index=False)

        # Kontrolle: Zeilenzahl gegen die bestehenden Reihen, und wie viele
        # Positionen die drei neuen Spalten verlieren wuerden.
        z = {"stratum": label, "n_neu": len(df)}
        alt = os.path.join(args.lauf_dir, args.vergleich,
                           f"test_L{label}.parquet")
        if os.path.exists(alt):
            a = pd.read_parquet(alt, columns=["station_id"])
            z["n_alt"] = len(a)
            z["differenz"] = len(df) - len(a)
        for nm in ERWEITERT:
            z[f"nichtendlich_{nm}"] = int(
                (~np.isfinite(df[f"y_{nm}"].to_numpy(float))).sum())
        endlich = np.ones(len(df), bool)
        for nm in ERWEITERT:
            endlich &= np.isfinite(df[f"y_{nm}"].to_numpy(float))
        z["verlust_durch_schnitt"] = int((~endlich).sum())
        bericht.append(z)
        print(f"  test_L{label}.parquet: {len(df)} Zeilen, "
              f"Schnittverlust {z['verlust_durch_schnitt']}", flush=True)

    b = pd.DataFrame(bericht)
    b.to_csv(os.path.join(unter, "kontrolle_zeilen.csv"), index=False)
    print("\n=== Kontrolle ===")
    print(b.to_string(index=False))

    # Welche Stationen den Schnitt kosten - fuer den Bericht, nicht fuer die
    # Rechnung.
    for label, df in r.items():
        schlecht = ~np.isfinite(df["y_qmap_mon"].to_numpy(float))
        if schlecht.any():
            s = pd.Series(df["station_id"].to_numpy()[schlecht]).value_counts()
            print(f"  L{label}: qmap_mon fehlt an {int(schlecht.sum())} "
                  f"Positionen, Stationen {dict(s.head(5))}")
    print(f"\nFertig: {unter}")


if __name__ == "__main__":
    main()
