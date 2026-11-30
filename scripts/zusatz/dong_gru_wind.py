#!/usr/bin/env python
"""Dong et al. auf unserem Windnetz: GRU auf dem ERA5-Residual.

Angelegt 2026-09-24. Aufruf wie `wind/scripts/final_wind_tft.py` - dieses
Skript setzt nur zwei Dinge um und uebergibt dann an dessen `main()`:

  1. `modellbauer` liefert ein `GRUImputer` statt eines `TFTImputer`.
  2. `zielform` steht auf "residual", Dongs Form.

Alles andere - Falten, Fenster, Maskierung, Verlust, Early Stopping,
Ruecknormierung, Guard, Bewertung, Reihenausgabe - bleibt Zeile fuer Zeile
dasselbe wie beim TFT. Das ist der ganze Zweck: der Unterschied in der Zahl
soll die Architektur sein und nicht das Drumherum.

Warum gepatcht und nicht kopiert
--------------------------------
`trainiere` liest `modellbauer` zur Laufzeit aus dem Modulnamensraum von
`hpo_wind_tft` (dort Zeile 523). Ein Zuweisen vor dem Aufruf wirkt deshalb,
ohne dass am Bestand etwas geaendert wird - dasselbe Muster, mit dem
`nachbewerten_baselines.py` seine erweiterte Baselineliste setzt.

Der ORIGINALE `modellbauer` wird dabei aufgerufen und nur sein `baue_modell`
ersetzt. Zielform, Ruecknormierung und Guard kommen damit weiterhin aus der
einen Stelle, an der sie stehen. Eine eigene Kopie liefe still auseinander,
weil beide Wege plausible Zahlen ergaeben.

WICHTIG: --out-dir muss ein NEUES Verzeichnis sein. Die Belegdateien des
Papiers unter trial071_richtung/ werden nicht angefasst.
"""
from __future__ import annotations

import os
import sys

import torch

HIER = os.path.expanduser("~/Work/NWP/ERA5")
sys.path.insert(0, os.path.join(HIER, "wind", "scripts"))
sys.path.insert(0, HIER)

import hpo_wind_tft                                            # noqa: E402
from solar_bc.gru_imputer import GRUImputer                    # noqa: E402
from wind_bc.windows import lade_topo                          # noqa: E402

_orig_modellbauer = hpo_wind_tft.modellbauer


def modellbauer_gru(cfg, basis, p, geraet, seed):
    """Wie das Original, aber `baue_modell` liefert ein GRU.

    `mach_vorhersage` wird unveraendert durchgereicht - es kapselt Zielform,
    Ruecknormierung und Guard und darf hier nicht nachgebaut werden.
    """
    _baue_tft, mach_vorhersage = _orig_modellbauer(cfg, basis, p, geraet, seed)

    n_st = len(basis.stationen) if p["statik"] in ("id", "beides") else 0
    topo = (lade_topo(cfg, basis.stationen, cfg["static_covariates"]["topo"])
            if p["statik"] in ("topo", "beides") else None)
    static_dim = topo.shape[1] if topo is not None else 0

    def baue_modell():
        # Gleicher Seed wie beim TFT: die Modelle sollen sich durch die
        # Architektur unterscheiden, nicht durch die Initialisierung.
        torch.manual_seed(seed)
        return GRUImputer(
            n_vars=basis.n_vars, hidden_dim=p["hidden_dim"],
            n_stations=n_st, static_dim=static_dim,
            station_embedding_dim=p["station_embedding_dim"],
            dropout=p["dropout"], num_rnn_layers=p["num_rnn_layers"],
            n_targets=getattr(basis, "n_ziele", 1),
        ).to(geraet)

    return baue_modell, mach_vorhersage


hpo_wind_tft.modellbauer = modellbauer_gru

import final_wind_tft                                          # noqa: E402

final_wind_tft.modellbauer = modellbauer_gru

_orig_hole = final_wind_tft.hole_params


def hole_params_residual(storage, trial_wahl):
    """Dongs Zielform erzwingen, sonst unveraendert."""
    trial, p = _orig_hole(storage, trial_wahl)
    p = dict(p)
    vorher = p.get("zielform")
    p["zielform"] = "residual"
    print(f"  zielform {vorher!r} -> 'residual' (Dong et al.)", flush=True)
    print(f"  Modell: GRUImputer, hidden={p['hidden_dim']}, "
          f"layers={p['num_rnn_layers']}, dropout={p['dropout']}, "
          f"statik={p['statik']} - Hyperparameter vom TFT geerbt, "
          f"keine eigene Suche", flush=True)
    return trial, p


final_wind_tft.hole_params = hole_params_residual

if __name__ == "__main__":
    final_wind_tft.main()
