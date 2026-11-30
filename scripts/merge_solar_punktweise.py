#!/usr/bin/env python3
"""Die punktweisen Baselines in die Reihen des Abschlusslaufs einhaengen.

Zweiter Schritt zu scripts/baselines_solar_punktweise.py. Dort entstehen je
Station volle, lueckenunabhaengige Vorhersagereihen; hier bekommen die
Reihen-Parquets des Abschlusslaufs daraus die Spalten y_lin, y_qm und y_gbm,
verbunden ueber (station_id, zeit).

Die Reihen liegen im LANGFORMAT: eine Spalte `ziel` in {ghi, dhi}, beide
Kanaele in derselben Datei, und auswertung/spezifikation.py filtert sie in
zwei Ressourcen (solar_ghi, solar_dhi) auseinander. Deshalb entsteht je
Verfahren GENAU EINE neue Spalte, deren Wert zeilenweise aus dem
GHI- oder dem DHI-Satz der Baselinereihe kommt - nicht zwei Spaltensaetze.

Vor dem ersten Schreiben wird reihen/ nach reihen_vor_punktweise/ gesichert,
und gelesen wird danach IMMER aus der Sicherung. Ein zweiter Lauf haengt die
Spalten also wieder an das Original an, statt an ein bereits ergaenztes
Parquet - sonst waere die Sicherung nach dem zweiten Aufruf wertlos.

NIE NaN, aus demselben Grund wie im Fitskript: auswertung/sammeln.py wertet
nur Positionen aus, an denen JEDES aktive Verfahren endlich ist. Das Skript
bricht deshalb ab, statt eine Spalte mit Loechern zu schreiben.

Aufruf:

    .venv/bin/python scripts/merge_solar_punktweise.py --phase trainval
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auswertung.spezifikation import SOLAR_GHI              # noqa: E402
from solar_bc.config import load_config                     # noqa: E402

HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(HIER, "config.yaml")

# Anzeigename -> Praefix in der Baselinereihe. Die Zielspalte heisst y_<v>.
VERFAHREN = {"lin": "lin", "qm": "qm", "gbm": "gbm"}
ZIELE = ("ghi", "dhi")


def lade_baselines(verzeichnis: str) -> dict[str, pd.DataFrame]:
    dateien = sorted(glob.glob(os.path.join(verzeichnis, "Station_*.parquet")))
    if not dateien:
        raise SystemExit(f"keine Baselinereihen in {verzeichnis} - erst "
                         "scripts/baselines_solar_punktweise.py laufen lassen")
    aus = {}
    for pfad in dateien:
        sid = os.path.basename(pfad)[len("Station_"):-len(".parquet")]
        aus[sid] = pd.read_parquet(pfad)
    return aus


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--phase", default="trainval",
                    help="trainval (Testreihen) oder fold{k} (Validierung)")
    ap.add_argument("--lauf", default=SOLAR_GHI.lauf,
                    help="Verzeichnis des Abschlusslaufs")
    ap.add_argument("--baselines", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    fold = None if args.phase == "trainval" else int(
        args.phase.replace("fold", ""))
    quelle = args.baselines or os.path.join(
        cfg["paths"]["results"], "baselines_punktweise"
        + ("" if fold is None else f"_fold{fold}"))
    basis = lade_baselines(quelle)
    print(f"{len(basis)} Baselinereihen aus {quelle}", flush=True)

    reihen = os.path.join(args.lauf, "reihen")
    sicherung = os.path.join(args.lauf, "reihen_vor_punktweise")
    os.makedirs(sicherung, exist_ok=True)
    dateien = sorted(glob.glob(os.path.join(reihen,
                                            f"{args.phase}_L*.parquet")))
    if not dateien:
        raise SystemExit(f"keine Reihen {args.phase}_L*.parquet in {reihen}")

    for pfad in dateien:
        name = os.path.basename(pfad)
        sicher = os.path.join(sicherung, name)
        if not os.path.exists(sicher):
            shutil.copy2(pfad, sicher)
            print(f"  gesichert: {name}", flush=True)
        d = pd.read_parquet(sicher)
        ist_ghi = (d["ziel"] == "ghi").to_numpy()
        for v, prefix in VERFAHREN.items():
            d[f"y_{v}"] = np.float32(np.nan)
        fehlend = set()
        for sid, teil in d.groupby("station_id", observed=True, sort=False):
            p = basis.get(sid)
            if p is None:
                fehlend.add(sid)
                continue
            r = p.reindex(pd.DatetimeIndex(teil["zeit"]))
            g = ist_ghi[d.index.get_indexer(teil.index)]
            for v, prefix in VERFAHREN.items():
                werte = np.where(g, r[f"{prefix}_ghi"].to_numpy(float),
                                 r[f"{prefix}_dhi"].to_numpy(float))
                d.loc[teil.index, f"y_{v}"] = werte.astype(np.float32)
        if fehlend:
            raise SystemExit(f"{name}: keine Baselinereihe fuer "
                             f"{sorted(fehlend)}")
        for v in VERFAHREN:
            d[f"y_{v}"] = d[f"y_{v}"].astype(np.float32)
            n_nan = int((~np.isfinite(d[f"y_{v}"].to_numpy(float))).sum())
            if n_nan:
                raise SystemExit(
                    f"{name}: {n_nan} NaN in y_{v}. Das wuerde in "
                    "auswertung/sammeln.py still Positionen aus JEDER "
                    "Schicht nehmen und alle bereits berichteten Zahlen "
                    "verschieben - deshalb Abbruch statt Schreiben.")
        d.to_parquet(pfad, index=False)
        print(f"  {name}: {len(d)} Zeilen, y_lin/y_qm/y_gbm ergaenzt",
              flush=True)

    print(f"\nSicherung des Originalstands: {sicherung}")


if __name__ == "__main__":
    main()
