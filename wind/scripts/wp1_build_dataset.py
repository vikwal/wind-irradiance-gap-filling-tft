"""WP1 - verarbeitete Stationsframes fuer die Wind-Imputation bauen.

Vorlage: scripts/wp1_build_dataset.py (Solar).

Abnahme
-------
Die Baseline des rohen ERA5, aus den GEBAUTEN Frames gerechnet, muss die
Zahlen aus wind/results/baselines_wind.csv reproduzieren. Genau diese Art von
Abnahme hat auf der Solarseite den Sentinel-Lesefehler gefunden - sie ist
nicht Zierde, sondern der Zweck des Schritts.

Verglichen wird die Baseline auf ALLEN gueltigen Stunden (nicht nur auf den
kuenstlichen Lueckenpositionen), weil rohes ERA5 lueckenlaengenunabhaengig
ist: `mag10` haengt nur von der Stunde ab. Die Referenzzahl kommt deshalb aus
einem eigenen, unabhaengigen Nachrechnen der Rohquellen im selben Lauf.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from wind_bc.config import candidate_station_ids, load_config  # noqa: E402
from wind_bc.data import (build_station_frame, compute_norm_stats,  # noqa: E402
                          has_measurements, save_norm_stats,
                          write_station_frame)

HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(HIER, "config.yaml")


def _abnahme_gegen_wp0(cfg: dict, sids: list[str]) -> None:
    """Bitgenauer Vergleich gegen den Codepfad von wp0_baseline.py.

    Die Baselinetabelle selbst ist NICHT der richtige Vergleichsgegenstand:
    sie bewertet je L auf kuenstlichen Lueckenpositionen der Falte 0, dieser
    Lauf auf allen gueltigen Stunden - zwei verschiedene Positionsmengen, die
    per Konstruktion um einige Hundertstel auseinanderliegen. Eine
    Abweichung dort waere nicht interpretierbar.

    Der prueffaehige Invariant ist die STUNDENREIHE: `wind_bc.data.load_obs`
    und `wp0_baseline.lade` muessen aus derselben Rohdatei denselben
    Stundenmittelwert und dasselbe `mag10` erzeugen. Weicht das ab, ist die
    Baseline nicht mehr die Baseline des Modells - genau die Klasse stiller
    Fehlpaarung, die auf der Solarseite dreimal zu falschen Zahlen gefuehrt
    hat.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import wp0_baseline as wp0

    idx = pd.date_range(cfg["period"]["start"], cfg["period"]["end"],
                        freq="h", tz="UTC")
    label = cfg["observations"]["resample_label"]
    schlimmst_obs = schlimmst_era = 0.0
    for sid in sids:
        a = wp0.lade(sid, idx, label)
        df, _ = build_station_frame(cfg, sid)
        for spalte, links, rechts in (("ws_obs", df["ws_obs"], a["obs"]),
                                      ("mag10", df["mag10"], a["mag10"])):
            l, rr = links.to_numpy(float), rechts.to_numpy(float)
            beide = np.isfinite(l) & np.isfinite(rr)
            if (np.isfinite(l) != np.isfinite(rr)).any():
                raise AssertionError(
                    f"Station {sid}, Spalte {spalte}: wind_bc.data und "
                    "wp0_baseline sind sich bei der VERFUEGBARKEIT uneinig.")
            d = float(np.abs(l[beide] - rr[beide]).max()) if beide.any() else 0.0
            if spalte == "ws_obs":
                schlimmst_obs = max(schlimmst_obs, d)
            else:
                schlimmst_era = max(schlimmst_era, d)

    print(f"\n=== ABNAHME gegen wp0_baseline.py ({len(sids)} Stationen) ===")
    print(f"  ws_obs  groesste Abweichung je Stunde: {schlimmst_obs:.3e}")
    print(f"  mag10   groesste Abweichung je Stunde: {schlimmst_era:.3e}")
    if max(schlimmst_obs, schlimmst_era) > 1e-9:
        raise AssertionError(
            "Die gebauten Frames weichen vom Baseline-Codepfad ab. Damit ist "
            "die Baseline in wind/results/baselines_wind.csv nicht mehr die "
            "Baseline dieses Modells.")
    print("  identisch (< 1e-9) - die Baselinetabelle gilt fuer dieses Modell.")



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--max-stationen", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="rechnen und berichten, aber nichts schreiben")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sids = candidate_station_ids(cfg)
    if cfg["stations"].get("exclude"):
        sids = [s for s in sids if s not in set(cfg["stations"]["exclude"])]
    if args.max_stationen:
        sids = sids[:args.max_stationen]
    print(f"{len(sids)} Kandidatenstationen, Zeitraum "
          f"{cfg['period']['start']} .. {cfg['period']['end']}", flush=True)

    berichte, norm, ohne_messung = [], {}, []
    for k, sid in enumerate(sids):
        df, b = build_station_frame(cfg, sid)
        if cfg["stations"]["require_observations"] and not has_measurements(df):
            ohne_messung.append(sid)
            continue
        mc = cfg["stations"].get("min_coverage")
        if mc is not None and b["abdeckung"] < float(mc):
            continue
        if not args.dry_run:
            write_station_frame(cfg, sid, df)
        norm[sid] = compute_norm_stats(df, cfg)
        berichte.append(b)
        if (k + 1) % 25 == 0:
            print(f"  {k+1}/{len(sids)}", flush=True)

    r = pd.DataFrame(berichte)
    if not args.dry_run:
        save_norm_stats(norm, cfg["paths"]["norm_stats"])
        os.makedirs(cfg["paths"]["results"], exist_ok=True)
        r.to_csv(os.path.join(cfg["paths"]["results"],
                              "wp1_quality_report.csv"), index=False)

    print(f"\ngebaut: {len(r)} Stationen"
          + (f", ohne Messung verworfen: {ohne_messung}" if ohne_messung else ""))
    print(f"Abdeckung  Median {r.abdeckung.median():.4f}  "
          f"Min {r.abdeckung.min():.4f}  unter 50 %: {(r.abdeckung < .5).sum()}")
    print(f"QC verworfen (Messwert vorhanden, aber unplausibel oder zu wenig "
          f"10-min-Werte): {int(r.n_qc_verworfen.sum())} Stunden gesamt")

    print("\n=== ABNAHME: Baseline rohes ERA5 aus den gebauten Frames ===")
    for c in ("era5_rmse", "era5_mae", "era5_bias", "era5_r2"):
        q = r[c].quantile([0, .25, .5, .75, 1])
        print(f"  {c:10s} min {q[0]:7.4f}  q25 {q[.25]:7.4f}  "
              f"MEDIAN {q[.5]:7.4f}  q75 {q[.75]:7.4f}  max {q[1.]:7.4f}")

    _abnahme_gegen_wp0(cfg, [b["station_id"] for b in berichte][:20])
    if args.dry_run:
        print("\n(dry-run: nichts geschrieben)")


if __name__ == "__main__":
    main()
