#!/usr/bin/env python
"""Dong et al. auf unserem Strahlungsnetz: GRU statt TFT.

Angelegt 2026-09-24, Gegenstueck zu `dong_gru_wind.py` auf ws. Aufruf wie
`scripts/final_solar_tft.py` - dieses Skript setzt nur die Modellklasse um und
uebergibt dann an dessen `main()`.

Warum es die Solarseite ueberhaupt gibt
---------------------------------------
Dong et al. ist eine WINDarbeit (FINO1/FINO3, u/v-Residuen gegen ERA5). Was
hier laeuft, ist deren Konstruktion auf eine andere Ressource uebertragen,
nicht eine Replikation - und genau so gehoert es in den Text. Der Grund fuer
die Uebertragung ist Symmetrie: ein Gegner, den nur eine Ressource bekommt,
macht den Wind/Solar-Vergleich schief, und genau dieser Vergleich ist die
tragende Contribution (Leitfaden kern.md §4b).

Ein Unterschied zur Windseite
-----------------------------
Dort musste `zielform` von "faktor" auf "residual" gestellt werden, weil das
Windmodell die Geschwindigkeit als Skalierungsfaktor gegen ERA5 vorhersagt.
Hier ist nichts umzustellen: das Solarziel IST schon der gegen die Quelle
normierte Index (Clear-Sky-Index und Diffusfraktion, §III-B), also Dongs
Residualgedanke in der Form, die die Strahlung zulaesst.

Zwei weitere Dinge kommen unveraendert aus dem Bestand und sind Absicht:
`static_dim=0`, weil die Hyperparametersuche der Strahlung die
Gelaendemerkmale weggenommen hat, und das Stationsembedding, das sie behalten
hat. Der Gegner bekommt also genau die Statik, die der TFT auch bekommt.

WICHTIG: --out-dir muss ein NEUES Verzeichnis sein. trial135_testset wird
nicht angefasst.
"""
from __future__ import annotations

import os
import sys

import torch

HIER = os.path.expanduser("~/Work/NWP/ERA5")
sys.path.insert(0, os.path.join(HIER, "scripts"))
sys.path.insert(0, HIER)

import hpo_tft                                                 # noqa: E402
from solar_bc.gru_imputer import GRUImputer                    # noqa: E402

_gemeldet = {"n": 0}


def baue_modell_leer_gru(basis, p, geraet, seed):
    """Signaturgleich zu `hpo_tft.baue_modell_leer`, nur andere Klasse.

    `trainiere` und `modell_aus_checkpoint` lesen die Funktion zur Laufzeit
    aus dem Modulnamensraum, ein Zuweisen vor dem Aufruf wirkt deshalb fuer
    beide, ohne dass am Bestand etwas geaendert wird.
    """
    # Gleicher Seed wie beim TFT: die Modelle sollen sich durch die
    # Architektur unterscheiden, nicht durch die Initialisierung.
    torch.manual_seed(seed)
    if _gemeldet["n"] == 0:
        print(f"  Modell: GRUImputer, hidden={p['hidden_dim']}, "
              f"layers={p['num_rnn_layers']}, dropout={p['dropout']}, "
              f"n_stations={len(basis.stationen)}, static_dim=0, "
              f"n_targets=2 - Hyperparameter vom TFT geerbt, keine eigene "
              f"Suche", flush=True)
        _gemeldet["n"] = 1
    return GRUImputer(
        n_vars=basis.n_vars, hidden_dim=p["hidden_dim"],
        n_stations=len(basis.stationen), static_dim=0,
        station_embedding_dim=p["station_embedding_dim"],
        dropout=p["dropout"], num_rnn_layers=p["num_rnn_layers"],
        n_targets=2,
    ).to(geraet)


hpo_tft.baue_modell_leer = baue_modell_leer_gru

import final_solar_tft                                         # noqa: E402

# final_solar_tft importiert modell_aus_checkpoint direkt; die Funktion ruft
# ihrerseits baue_modell_leer aus hpo_tft, ist also schon abgedeckt. Der
# Vollstaendigkeit halber auch hier setzen, falls ein Pfad sie lokal bindet.
if hasattr(final_solar_tft, "baue_modell_leer"):
    final_solar_tft.baue_modell_leer = baue_modell_leer_gru

if __name__ == "__main__":
    final_solar_tft.main()
