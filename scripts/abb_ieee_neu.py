"""Fig. 2 der IEEE-Fassung: Reichweite der Randmessung und ihr Mechanismus.

Wird von scripts/abb_ieee.py importiert.

**Der Gewinn wird nur fuer Wind gezeigt, und das ist keine Platzfrage.**
`scripts/final_solar_tft.py:188` setzt auf der Solarseite

    pos = np.flatnonzero(m)          # m = Maske der GEWERTETEN Schritte
    "pos_in_luecke": np.arange(len(pos))

und `m` enthaelt bei Strahlung die Tagmaske schon (solar_bc/windows.py:982).
`pos_in_luecke` ist dort also der laufende Rang unter den TAGSCHRITTEN, nicht
die Position in der Luecke. `auswertung/sammeln.py` rechnet daraus
`rand_abstand = min(p, L-1-p)` gegen L = 24 Schritte - eine Laenge, die die
Reihe im Winter gar nicht hat. Die Solar-x-Achse misst damit "Rang unter den
Tagschritten", nicht "Stunden bis zur naechsten Beobachtung", und der
Wiederanstieg des DHI-Gewinns zwischen vier und sechs Stunden ist ein Artefakt
davon.

Die Windseite ist korrekt: `wind/scripts/final_wind_tft.py:374` nimmt
`tidx % L`, also die echte Blockposition, und Wind hat keinen Tagfilter.

Die Autokorrelation unten stammt aus einer anderen Rechnung
(results/zusatz/autokorr_*.csv) und ist von dem Fehler nicht beruehrt, deshalb
stehen dort weiter alle drei Ressourcen.

- Oben: was die naechste Messung an einer Position noch wert ist. Die
  **Nulllinie ist der Fall ohne jeden Kontext** - der Skill, den dasselbe
  Modell im vollstaendig maskierten Fenster an denselben Stationen, Stunden
  und Monaten erreicht. Faellt die Kurve auf null, ist die eigene Messung
  nichts mehr wert.
- Unten: der Mechanismus. Wie lange bleibt die lueckenlose Quelle auf
  dieselbe Art falsch?
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import pandas as pd

# Farbe steht hier fuer die RESSOURCE, nicht fuer ein Verfahren: in dieser
# Tafel tritt kein Konkurrenzverfahren auf. Okabe-Ito, wie der Rest.
RESSOURCEN = [
    ("wind",      "Wind speed", "#0072B2", 24.0),
    ("solar_ghi", "GHI",        "#D55E00", 12.0),
    ("solar_dhi", "DHI",        "#009E73", 12.0),
]
INV_E = 0.36787944117144233


def _gewinn(wurzel: str, res: str, stratum: float) -> pd.DataFrame:
    d = pd.read_csv(os.path.join(wurzel, f"kontexthorizont_{res}.csv"))
    d = d[(d["abgleich"] == "stunde_monat") & (d["aggregation"] == "median")
          & (d["stratum"] == stratum)]
    return d.sort_values("abstand_h")


def zeichne(wurzel: str, breite: float, hoehe: float = 3.5):
    fig, (oben, unten) = plt.subplots(2, 1, sharex=True,
                                      figsize=(breite, hoehe))

    for res, titel, farbe, stratum in RESSOURCEN:
        if res == "wind":
            d = _gewinn(wurzel, res, stratum)
            x = d["abstand_h"].to_numpy()
            oben.fill_between(x, d["gewinn_lo"].to_numpy(),
                              d["gewinn_hi"].to_numpy(),
                              color=farbe, alpha=0.15, linewidth=0)
            oben.plot(x, d["gewinn"].to_numpy(), color=farbe, marker="o",
                      ms=2.6, label=titel, zorder=3)

        a = pd.read_csv(os.path.join(wurzel, f"autokorr_{res}.csv"))
        a = a[a["lag_h"] <= 12.5].sort_values("lag_h")
        xa = a["lag_h"].to_numpy()
        unten.fill_between(xa, a["q25"].to_numpy(), a["q75"].to_numpy(),
                           color=farbe, alpha=0.15, linewidth=0)
        unten.plot(xa, a["acf_median"].to_numpy(), color=farbe, marker="o",
                   ms=2.6, label=titel, zorder=3)

    for ax, schritt in ((oben, 0.025), (unten, 0.25)):
        ax.axhline(0.0, color="#6E6E6E", lw=0.9, ls=(0, (1, 2)), zorder=1)
        ax.set_xlim(0, 12.5)
        # Flache Felder bekommen sonst nur zwei oder drei y-Ticks.
        ax.yaxis.set_major_locator(MultipleLocator(schritt))
    oben.set_ylabel("context gain,\nwind speed")
    oben.set_ylim(-0.012, 0.105)
    # Die Nulllinie ist die eigentliche Aussage des Feldes und wird deshalb
    # benannt: sie ist der Skill ohne jeden eigenen Messwert.
    oben.annotate("no context (fully masked window)", (12.3, 0.0),
                  xytext=(0, 4), textcoords="offset points", ha="right",
                  va="bottom", fontsize=6.5, color="#6E6E6E")
    unten.legend(loc="upper right", fontsize=7)
    unten.axhline(INV_E, color="#6E6E6E", lw=0.9, ls="--", zorder=1)
    # Links statt rechts: rechts sitzt die Legende.
    unten.annotate("$1/e$", (0.2, INV_E), xytext=(0, 4),
                   textcoords="offset points", ha="left", fontsize=7,
                   color="#6E6E6E")
    unten.set_ylabel("autocorrelation of\nthe reference residual")
    unten.set_xlabel("distance from nearest observation, or lag (h)")
    fig.tight_layout()
    return fig
