"""Empirische Laengenverteilung der ECHTEN inneren Messluecken.

Speist das Maskierungs-Curriculum (config.yaml gaps.empirical_gap_csv /
gaps.empirical_gap_csv_30min). Ohne das wuerde man Einzelschritte maskieren
und damit auf einen verschwindenden Bruchteil des Problems trainieren - bei
einer 1-Schritt-Luecke sind die Nachbarschritte bekannt und lineare
Interpolation ist fast unschlagbar, das Modell lernt Persistenz statt Physik.

Randbloecke (vor der ersten und nach der letzten Messung) sind ausgeschlossen:
dort war die Station nicht in Betrieb, es gibt nichts zu imputieren.

AUFLOESUNGSABHAENGIG seit docs/auftrag_windows_30min.md Aufgabe A: die
Blocklaenge zaehlt SCHRITTE des konfigurierten Rasters (config.resolution),
nicht zwingend Stunden. Bei 30min ist das eine ECHTE Neumessung, keine blosse
Umrechnung der stuendlichen Datei: ein halbstuendiger Ausfall erzeugte bei
stuendlicher Mittelung nie eine Luecke (die verbleibenden 10-Minuten-Werte
trugen den Mittelwert), auf 30 Minuten tut er das - die Bloeckezahl aendert
sich also real, nicht nur ihre Skala.

Ausgabeschema haengt an steps_per_hour(cfg):
    1h    (steps_per_hour == 1): Spalte laenge_h, wie vor dem Umbau -
          die bestehende data/gap_length_distribution.csv bleibt dabei
          unangetastet, solange --out nicht auf denselben Pfad zeigt.
    30min (steps_per_hour == 2): Spalte laenge_schritte plus laenge_h zur
          Lesbarkeit (laenge_schritte / steps_per_hour).
"""

import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import yaml

from solar_bc.config import resolution, steps_per_hour

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


def gap_lengths(missing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Laufblocklaengen fehlender Schritte, getrennt nach Rand und innen."""
    idx = np.flatnonzero(np.diff(np.r_[0, missing.view(np.int8), 0]))
    starts, ends = idx[0::2], idx[1::2]
    rand, innen = [], []
    for a, b in zip(starts, ends):
        (rand if (a == 0 or b == len(missing)) else innen).append(b - a)
    return np.array(rand, dtype=int), np.array(innen, dtype=int)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--out", default=None,
                     help="Ziel-CSV der Laengenverteilung (Default haengt von "
                          "resolution ab, s. Moduldoc)")
    ap.add_argument("--processed-dir", default=None,
                     help="ueberschreibt paths.processed - z.B. fuer "
                          "processed_30min, das (noch) nicht ueber die "
                          "Stationszahl von paths.processed verfuegt "
                          "(docs/auftrag_windows_30min.md Aufgabe A)")
    ap.add_argument("--per-station-out", default=None,
                     help="Ziel-CSV fuer die Kennzahlen je Station (Default "
                          "haengt von resolution ab, s. Moduldoc)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    basis = os.path.dirname(os.path.abspath(args.config))
    proc = args.processed_dir or cfg["paths"]["processed"]

    sph = steps_per_hour(cfg)
    freq = resolution(cfg)
    if sph == 1:
        default_out = os.path.join(basis, "data", "gap_length_distribution.csv")
        default_per_station = os.path.join(basis, "results", "gap_per_station.csv")
    else:
        # NIE nach data/gap_length_distribution.csv oder results/*.csv -
        # beides ist tabu (docs/auftrag_windows_30min.md Randbedingung 1).
        default_out = os.path.join(
            basis, "data", f"gap_length_distribution_{freq}.csv")
        default_per_station = os.path.join(
            basis, "data", f"gap_per_station_{freq}.csv")
    out = args.out or default_out
    per_station_out = args.per_station_out or default_per_station

    rows, alle_innen, alle_rand = [], [], []
    for p in sorted(glob.glob(os.path.join(proc, "Station_*.parquet"))):
        sid = re.search(r"Station_(\d+)", p).group(1)
        obs = pd.read_parquet(p, columns=["ghi_obs"])["ghi_obs"]
        rand, innen = gap_lengths(obs.isna().to_numpy())
        alle_innen.append(innen)
        alle_rand.append(rand)
        rows.append({"station_id": sid, "n_rand": len(rand),
                     "schritte_rand": int(rand.sum()), "n_innen": len(innen),
                     "schritte_innen": int(innen.sum())})

    innen = np.concatenate(alle_innen)
    rand = np.concatenate(alle_rand)

    laengen, anzahl = np.unique(innen, return_counts=True)  # in SCHRITTEN
    if sph == 1:
        df = pd.DataFrame({"laenge_h": laengen, "anzahl": anzahl})
        gewicht = df["laenge_h"] * df["anzahl"]
    else:
        df = pd.DataFrame({"laenge_schritte": laengen, "anzahl": anzahl})
        df["laenge_h"] = df["laenge_schritte"] / sph
        gewicht = df["laenge_schritte"] * df["anzahl"]
    df["p_block"] = df["anzahl"] / df["anzahl"].sum()
    df["p_schritte"] = gewicht / gewicht.sum()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)

    os.makedirs(os.path.dirname(per_station_out), exist_ok=True)
    pd.DataFrame(rows).to_csv(per_station_out, index=False)

    einheit = "Stunden" if sph == 1 else "Schritte"
    print(f"Verarbeitet aus: {proc}")
    print(f"Raster        : {freq} ({sph} Schritt(e)/Stunde)")
    print(f"Randbloecke   : {len(rand):>5} Bloecke, {rand.sum():>8,} {einheit}")
    print(f"innere Luecken: {len(innen):>5} Bloecke, {innen.sum():>8,} {einheit}")
    print(f"geschrieben   : {out}")
    print(f"je Station    : {per_station_out}\n")

    laenge_h = innen if sph == 1 else innen / sph
    print(f"{'Laenge':>12} {'Anzahl':>7} {'% Bloecke':>10} {'% Schritte':>10}")
    for lo, hi in [(1, 1), (2, 3), (4, 6), (7, 12), (13, 24), (25, 72),
                   (73, 168), (169, 720), (721, 10 ** 9)]:
        m = (laenge_h >= lo) & (laenge_h <= hi)
        lab = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10 ** 8 else ">720")
        print(f"{lab:>12} {m.sum():>7} {100 * m.mean():9.1f}% "
              f"{100 * innen[m].sum() / innen.sum():9.1f}%")

    print(f"\nMedian {np.median(laenge_h):.2f} h, Maximum {laenge_h.max():.2f} h")
    print(f"Ein-Schritt-Bloecke: {(innen == 1).sum()} von {len(innen)} "
          f"({100 * (innen == 1).mean():.1f}%)")
    ueber_48h = laenge_h > 48
    print(f"Bloecke > 48h: {ueber_48h.sum()} "
          f"({100 * ueber_48h.mean():.1f}% der Bloecke), "
          f"{innen[ueber_48h].sum()} von {innen.sum()} Schritten "
          f"({100 * innen[ueber_48h].sum() / innen.sum():.1f}% aller "
          "ausgefallenen Schritte)")


if __name__ == "__main__":
    main()
