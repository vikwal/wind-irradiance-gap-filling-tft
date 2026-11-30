#!/usr/bin/env python3
"""WP1 - Datenaufbereitung und Qualitaetspruefung (docs/plan.md WP1).

Baut je Station mit eigenen Messwerten einen tidy Stundenframe aus Messung +
ERA5-Solarcache (+ Met-Cache) und schreibt:

    paths.processed/Station_XXXXX.parquet   (atomar: Temp + os.replace)
    paths.norm_stats                         Mittelwert/Std je Station, JSON
    results/wp1_quality_report.csv           Abdeckung, verworfene Stunden,
                                              Baseline-Metriken je Station

Abnahme (docs/plan.md, hart): Median-R2_ghi ueber die Zielstationen
0.846 +/- 0.005, Median-R2_dhi 0.638 +/- 0.005 gegen data/baseline_93.csv.

--dry-run: rechnet alles (inkl. Abnahmepruefung), schreibt aber keine
Dateien - nuetzlich, um die Baseline-Reproduktion zu pruefen ohne den
NVMe-Zielordner anzufassen.
--limit-stations N: nur die ersten N Kandidatenstationen (nach Sortierung
der Stations-ID), fuer schnelle Testlaeufe.
--stations ID,ID,...: nur genau diese Stationen, statt der ersten N. Hat
Vorrang vor --limit-stations, falls beides angegeben ist.
--out DIR: schreibt Stationsframes, Norm-Stats und Qualitaetsbericht nach DIR
statt nach paths.processed/paths.norm_stats/paths.results. Damit ueberschreibt
ein Testlauf (z.B. auf resolution: 30min) nie den bisherigen Stand unter
paths.processed - siehe docs/auftrag_windows_30min.md Aufgabe C. Norm-Stats
und Qualitaetsbericht landen dann als DIR/norm_stats.json bzw.
DIR/wp1_quality_report.csv, NICHT unter results/ (das ist fuer den
93-Stationen-Stundenlauf reserviert, docs/auftrag_windows_30min.md
Randbedingung 1).

Die Abnahmepruefung gegen data/baseline_93.csv gilt nur fuer den stuendlichen
Lauf OHNE CAMS (dort ist sie hart, docs/plan.md). Bei resolution != 1h oder
aktivem CAMS aendern sich Tagmaske und Streuung legitim - die Pruefung laeuft
trotzdem mit, aber ein Abweichen ist dann KEIN Fehler, nur ein Hinweis.

Aufruf immer mit dem venv-Interpreter (Systempython hat kein pyarrow):
    .venv/bin/python scripts/wp1_build_dataset.py
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd

from solar_bc.config import (candidate_station_ids, load_config, resolution,
                             station_processed_path)
from solar_bc.data import build_station_frame, compute_norm_stats, has_measurements

BASELINE_TOL = 0.005


def write_atomic(df: pd.DataFrame, path: str) -> None:
    tmp = path + ".tmp"
    df.to_parquet(tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="Pfad zu config.yaml (Default: Repo-Root)")
    ap.add_argument("--limit-stations", type=int, default=None)
    ap.add_argument("--stations", default=None,
                     help="kommagetrennte Stations-IDs, statt der ersten N Kandidaten")
    ap.add_argument("--out", default=None,
                     help="Ausgabeverzeichnis fuer Stationsframes/Norm-Stats/"
                          "Qualitaetsbericht, statt paths.processed/norm_stats/results")
    ap.add_argument("--dry-run", action="store_true",
                     help="rechnet und prueft, schreibt aber nichts")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()

    if args.out:
        # Eigenstaendiges Ausgabeverzeichnis statt der geschuetzten Pfade aus
        # config.yaml (docs/auftrag_windows_30min.md Randbedingung 1): weder
        # paths.processed noch results/*.csv werden angefasst.
        cfg["paths"]["processed"] = args.out
        cfg["paths"]["norm_stats"] = os.path.join(args.out, "norm_stats.json")
        report_dir = args.out
    else:
        report_dir = cfg["paths"]["results"]

    candidates = candidate_station_ids(cfg)
    if args.stations:
        gewuenscht = [s.strip().zfill(5) for s in args.stations.split(",")]
        fehlend = [s for s in gewuenscht if s not in candidates]
        if fehlend:
            raise ValueError(f"Stationen nicht unter den Kandidaten: {fehlend}")
        candidates = gewuenscht
    elif args.limit_stations:
        candidates = candidates[:args.limit_stations]
    print(f"Kandidatenstationen (Messung + Solarcache vorhanden): {len(candidates)}")

    if not args.dry_run:
        os.makedirs(cfg["paths"]["processed"], exist_ok=True)
        os.makedirs(os.path.dirname(cfg["paths"]["norm_stats"]), exist_ok=True)
        os.makedirs(report_dir, exist_ok=True)

    quality_rows = []
    norm_stats = {}
    skipped_no_obs = []
    t0 = time.time()

    for n, sid in enumerate(candidates, 1):
        df, q = build_station_frame(cfg, sid)
        if not has_measurements(df):
            skipped_no_obs.append(sid)
            continue

        quality_rows.append(q)
        norm_stats[sid] = compute_norm_stats(df, cfg)

        if not args.dry_run:
            write_atomic(df, station_processed_path(cfg, sid))

        if n % 25 == 0 or n == len(candidates):
            print(f"  {n:3d}/{len(candidates)}  {time.time() - t0:6.1f} s")

    n_target = len(quality_rows)
    print(f"\nZielstationen (mit eigenen Messwerten): {n_target}")
    print(f"Ohne Messwerte, uebersprungen: {len(skipped_no_obs)}")

    qdf = pd.DataFrame(quality_rows).sort_values("station_id").reset_index(drop=True)

    if not args.dry_run:
        report_path = os.path.join(report_dir, "wp1_quality_report.csv")
        qdf.to_csv(report_path, index=False)
        print(f"Qualitaetsbericht: {report_path}")

        with open(cfg["paths"]["norm_stats"] + ".tmp", "w") as f:
            json.dump(norm_stats, f, indent=2, sort_keys=True)
        os.replace(cfg["paths"]["norm_stats"] + ".tmp", cfg["paths"]["norm_stats"])
        print(f"Norm-Stats: {cfg['paths']['norm_stats']}")

    # --- Abnahmepruefung gegen data/baseline_93.csv ---
    # Hart nur fuer resolution 1h ohne CAMS (docs/plan.md); bei 30min/CAMS
    # aendert sich die Tagmaske und die Halbstundenstreuung legitim, siehe
    # Modul-Docstring oben.
    if resolution(cfg) != "1h":
        print(f"\nHinweis: resolution={resolution(cfg)!r} - die folgende "
              "Abnahmepruefung gegen data/baseline_93.csv (gemessen auf 1h "
              "ohne CAMS) ist hier nur informativ, kein Fehlschlagkriterium.")

    med_ghi_r2 = float(qdf["ghi_r2"].median())
    med_dhi_r2 = float(qdf["dhi_r2"].median())
    med_ghi_rmse = float(qdf["ghi_rmse"].median())
    med_dhi_rmse = float(qdf["dhi_rmse"].median())
    print(f"\nMedian ueber {n_target} Stationen (Tagstunden):")
    print(f"  GHI  R2 {med_ghi_r2:.4f}  RMSE {med_ghi_rmse:.2f}")
    print(f"  DHI  R2 {med_dhi_r2:.4f}  RMSE {med_dhi_rmse:.2f}")

    if os.path.exists(cfg["evaluation"]["baseline_csv"]):
        base = pd.read_csv(cfg["evaluation"]["baseline_csv"], dtype={"sid": str})
        ref_ghi = float(base["ghi_r2"].median())
        ref_dhi = float(base["dhi_r2"].median())
        ok_ghi = abs(med_ghi_r2 - ref_ghi) <= BASELINE_TOL
        ok_dhi = abs(med_dhi_r2 - ref_dhi) <= BASELINE_TOL
        print(f"\nReferenz {cfg['evaluation']['baseline_csv']}: "
              f"GHI R2 {ref_ghi:.4f}, DHI R2 {ref_dhi:.4f}")
        print(f"Abnahme GHI: {'OK' if ok_ghi else 'FEHLGESCHLAGEN'} "
              f"(Delta {med_ghi_r2 - ref_ghi:+.4f})")
        print(f"Abnahme DHI: {'OK' if ok_dhi else 'FEHLGESCHLAGEN'} "
              f"(Delta {med_dhi_r2 - ref_dhi:+.4f})")
    else:
        print(f"\nWARNUNG: Referenz {cfg['evaluation']['baseline_csv']} nicht gefunden, "
              "Abnahme nicht geprueft.")

    # --- DHI-Ausreisserstation ---
    worst = qdf.sort_values("dhi_r2").head(5)
    print("\nNiedrigste DHI-R2 (Kandidaten fuer die Ausreisserstation):")
    print(worst[["station_id", "n_day_hours", "coverage_ghi", "dhi_r2", "dhi_rmse",
                  "n_dhi_era5_negative"]].to_string(index=False))

    n_era5_bad = int((qdf["n_dhi_era5_negative"] > 0).sum())
    if n_era5_bad:
        print(f"\n{n_era5_bad} Station(en) mit dhi_era5 < 0 (ghi - bhi, ERA5-seitig): "
              + ", ".join(qdf.loc[qdf["n_dhi_era5_negative"] > 0, "station_id"]))

    if skipped_no_obs:
        print(f"\nKandidaten ohne Messwerte (kein Ziel): {len(skipped_no_obs)}")

    if args.dry_run:
        print("\n[DRY-RUN] keine Dateien geschrieben.")


if __name__ == "__main__":
    main()
