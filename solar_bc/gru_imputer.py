"""Rekurrenter Residual-Imputer als Vergleichsverfahren nach Dong et al.

Angelegt 2026-09-24. Der Koautor hat beanstandet, dass §II die 7 bis 21 %
RMSE-Reduktion von Dong et al. nennt, gemessen an FINO1 und FINO3, also auf
einer anderen Datengrundlage als unsere Zahlen. Dieses Modul baut deren
Konstruktion auf unserem Netz nach.

Was Dong et al. bauen
---------------------
Residuallernen gegen ERA5 mit den u/v-Komponenten als Ziel, gespeist aus
ERA5-Hintergrundfeld, eigener Stationshistorie und Nachbarstationen. Von den
verglichenen Modellklassen (statistisch, linear, baumbasiert, GRU) gewinnt
das GRU. Der entscheidende Unterschied zu unserem punktweisen Gegner ist
damit nicht die Information, sondern die ZEITLICHE STRUKTUR: ein GRU sieht
die Lueckenraender, ein Boosting sieht nur die zu fuellende Stunde.

Was hier anders ist, und warum
------------------------------
* **Kein eigenes Ziel.** Zielform, Ruecknormierung und Guard kommen
  unveraendert aus `modellbauer`; gesetzt wird nur `zielform="residual"`,
  Dongs Form, die unser Rahmen ohnehin kennt (wind_bc/windows.py:277).
* **Bidirektional.** Dong fuellt Bloecke, hat also Kontext auf beiden Seiten.
  Unidirektional waere eine kuenstliche Schwaechung.
* **Stationseinbettung und Gelaende wie beim TFT.** Dong fittet je Mast, also
  implizit stationsspezifisch. Die faire globale Entsprechung ist die
  Einbettung. Auch das beguenstigt den Gegner.
* **Hyperparameter vom TFT geerbt**, keine eigene Suche (Entscheidung des
  Users am 2026-09-24). Das ist im Text zu nennen. Es beguenstigt den Gegner
  eher, als dass es ihn benachteiligt: die Breite ist fuer ein Modell
  ausgelegt, das denselben Kanal zusaetzlich durch Variablenauswahl und
  Attention schickt.

Was bleibt, ist der Architekturunterschied: kein Variablenauswahlnetz, keine
Gated Residual Networks, keine Attention. Nur Projektion, rekurrenter Kern,
Kopf.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GRUImputer(nn.Module):
    """Bidirektionales GRU mit Ausgabe an jeder Fensterposition.

    Schnittstelle identisch zu `TFTImputer`, damit `modellbauer` und damit
    `trainiere`, `bewerte_falte` und die Reihenausgabe unveraendert bleiben.

    Eingabe
    -------
    x       (B, T, n_vars)   float, bereits standardisiert
    station (B,)             long, Index fuers Embedding (oder None)
    static  (B, static_dim)  float (oder None)

    Ausgabe
    -------
    (B, T, n_targets)
    """

    def __init__(self, n_vars: int, hidden_dim: int = 64,
                 n_stations: int = 0, static_dim: int = 0,
                 station_embedding_dim: int = 16, dropout: float = 0.1,
                 num_rnn_layers: int = 1, n_targets: int = 1):
        super().__init__()
        self.n_vars = n_vars
        self.hidden_dim = hidden_dim
        self.n_targets = n_targets

        self.station_emb = (nn.Embedding(n_stations, station_embedding_dim)
                            if n_stations > 0 else None)
        stat_in = (station_embedding_dim if n_stations > 0 else 0) + static_dim
        self.stat_in = stat_in

        # Die Statik wird an JEDE Position gehaengt, statt wie im TFT ueber
        # vier getrennte GRN-Kontexte einzuspeisen. Das ist der schlichte Weg
        # und genau der Punkt: was der TFT an Struktur mehr hat, soll er hier
        # nicht haben.
        self.inp = nn.Linear(n_vars + stat_in, hidden_dim)
        self.rnn = nn.GRU(hidden_dim, hidden_dim, num_layers=num_rnn_layers,
                          batch_first=True, bidirectional=True,
                          dropout=dropout if num_rnn_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim * 2, n_targets)

    def forward(self, x, station=None, static=None):
        teile = [x]
        T = x.shape[1]
        if self.station_emb is not None and station is not None:
            e = self.station_emb(station)
            teile.append(e[:, None, :].expand(-1, T, -1))
        if static is not None:
            teile.append(static[:, None, :].expand(-1, T, -1))
        h = self.inp(torch.cat(teile, dim=-1))
        h, _ = self.rnn(h)
        return self.out(self.drop(h))
