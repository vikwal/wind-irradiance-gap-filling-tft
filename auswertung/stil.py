"""Abbildungsstil fuer die AMS-Vorlage.

Zwei Vorgaben treffen hier aufeinander.

**AMS** verlangt RGB, eine Abbildung je Datei, keine Pfade im Dateinamen und
Breiten von 19 pc (eine Spalte), 27 pc (zwei Drittel) oder 33 pc (zwei
Spalten). 1 pc = 12 pt, also 3.17 / 4.50 / 5.50 Zoll.

**Die Farbwahl** ist nicht Geschmack, sondern geprueft. Die vier
kategorialen Farben sind gegen Farbfehlsichtigkeit validiert (schlechtestes
Paar Delta E 13.1 deutan, 15.6 normalsichtig, alle Paare geprueft, nicht nur
benachbarte). Sie werden in FESTER Reihenfolge vergeben, nie zyklisch: die
Farbe gehoert zum Verfahren, nicht zu seinem Rang in einer Auswahl. Zwei der
vier liegen unter 3:1 Kontrast zum Papier, deshalb traegt jede Kurve
zusaetzlich Strichart und Marker und die Abbildungen sind direkt beschriftet.

Die Referenz (rohes ERA5 bzw. CAMS) ist KEINE kategoriale Farbe. Sie ist die
Null des Skills und wird als graue Bezugslinie gezeichnet.
"""

from __future__ import annotations

import matplotlib as mpl

# Geprueft mit dem Validator: Helligkeitsband, Chroma, CVD-Trennung ueber
# alle Paare, Normalsicht-Untergrenze. Reihenfolge = Vergabereihenfolge.
FARBEN = {
    "Model": "#0072B2",
    "Gradient boosting": "#D55E00",
    "Linear interpolation": "#56B4E9",
    "Persistence": "#E69F00",
    # Windrichtung, seit 2026-09-04: dieselben vier Rollen, dieselben vier
    # Farben. Ohne diese Eintraege fielen beide auf Grau-gepunktet zurueck
    # und waeren in einer Abbildung nicht voneinander zu trennen.
    "Neighbour mean": "#D55E00",      # punktweiser Konkurrent, wie Boosting
    "Arc interpolation": "#56B4E9",  # Interpolation, nur zirkulaer
    # Stationsweise Transferfunktionen, seit 2026-09-04 auf dem Testsatz
    # bewertet (wind/scripts/nachbewerten_baselines.py). Sie duerfen sich
    # KEINEN Platz mit einem bestehenden Verfahren teilen: in derselben
    # Abbildung stehen sie neben dem Boosting, und drei Kurven auf einer
    # Farbe waeren nicht auseinanderzuhalten.
    #
    # Nachgerechnet ueber ALLE Paare (CIEDE2000, CVD-Simulation nach
    # Vienot 1999): das schlechteste Paar des SIEBENERSATZES ist dasselbe
    # wie das des Vierersatzes, Gradient boosting gegen Persistence bei
    # 12.7 deutan; normalsichtig 22.2, protan 17.7, tritan 8.6 gegen 8.8
    # vorher. Die drei neuen Farben kosten den Satz also nichts. Alle drei
    # haben ausserdem ueber 3:1 Kontrast zum Papier (3.4, 12.3 und 8.7:1) -
    # anders als Linear interpolation und Persistence stehen sie nicht
    # allein auf der Sekundaerkodierung.
    "Linear regression": "#009E73",              # Okabe-Ito Blaugruen
    "Linear regression, extended": "#4B0092",    # Indigo
    "Quantile mapping": "#882255",               # Tol, gedecktes Weinrot
    # Dongs Konstruktion (GRU auf dem Residual), seit 2026-09-25 auf dem
    # Testsatz. Schwarz: maximaler Kontrast zu allen sieben Farben.
    "Bi-GRU": "#000000",
}
# Sekundaerkodierung. Ohne sie waeren die beiden kontrastschwachen Farben
# nicht zulaessig, und im Schwarzweissdruck waere die Abbildung tot.
STRICH = {
    "Model": "-",
    "Gradient boosting": "--",
    "Linear interpolation": "-.",
    "Persistence": ":",
    "Neighbour mean": "--",
    "Arc interpolation": "-.",
    # Eigene Muster, keines davon gleich einem der vier oben: im
    # Schwarzweissdruck ist die Strichart das Einzige, was bleibt.
    "Linear regression": (0, (3, 1, 1, 1)),
    "Linear regression, extended": (0, (5, 1)),
    "Quantile mapping": (0, (1, 1)),
    "Bi-GRU": (0, (6, 2, 1, 2)),
}
MARKER = {
    "Model": "o",
    "Gradient boosting": "s",
    "Linear interpolation": "^",
    "Persistence": "D",
    "Neighbour mean": "s",
    "Arc interpolation": "^",
    "Linear regression": "v",
    "Linear regression, extended": "P",
    "Quantile mapping": "X",
    "Bi-GRU": "d",
}
# Graue Bezugsreihen. Sie sind KEINE Verfahren und bekommen deshalb keine
# kategoriale Farbe - aber in einem Feld koennen zwei von ihnen stehen (Solar:
# CAMS als Skillnenner, ERA5 als zweite Reanalyse). Bis 2026-09-04 fielen
# beide auf dieselbe gepunktete Linie zurueck und waren nur an der
# Legendenreihenfolge zu unterscheiden; getrennte Strichmuster loesen das,
# ohne sie zu Verfahren zu machen.
REFERENZ_STRICH = {
    "ERA5": (0, (1, 2)),                 # fein gepunktet
    "CAMS": (0, (4.5, 1.5, 1, 1.5)),     # Strich-Punkt
}

GRAU = "#6E6E6E"        # Referenzlinie und Achsen
HELLGRAU = "#D9D9D9"    # Gitter, bewusst zurueckhaltend
TINTE = "#1A1A1A"       # Text, nie in Seriefarbe

# Sequentiell: ein Farbton, hell nach dunkel. Kein Regenbogen.
SEQUENTIELL = "Blues"
# Divergierend: zwei Toene mit neutraler grauer Mitte, fuer Bias-Karten.
DIVERGIEREND = "RdBu_r"

# "ieee": Textbreite einer zweispaltigen IEEEtran-Seite (7.16 in). Eine
# Tafel in dieser Breite wird mit width=\textwidth und Faktor 1 gesetzt,
# die Schrift laeuft also unveraendert in den Satz.
BREITE = {"eine": 3.17, "zweidrittel": 4.50, "zwei": 5.50, "ieee": 7.16}


def setze_stil() -> None:
    mpl.rcParams.update({
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,          # echte Schriften, kein Typ-3
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        # Deckender weisser Kasten statt rahmenlos. Rahmenlos war sauberer,
        # solange keine Kurve unter der Legende durchlief; in der
        # DHI-Tafel lief die ERA5-Bezugslinie quer durch den Eintrag
        # "Model". Kein Rand, damit der Kasten trotzdem nicht auftraegt.
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.facecolor": "white",
        "legend.edgecolor": "none",
        "legend.borderpad": 0.3,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.32,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRAU,
        "axes.labelcolor": TINTE,
        "text.color": TINTE,
        "xtick.color": GRAU,
        "ytick.color": GRAU,
        "xtick.labelcolor": TINTE,
        "ytick.labelcolor": TINTE,
        "axes.grid": True,
        "grid.color": HELLGRAU,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.4,
        "lines.markersize": 3.5,
    })


def sequentiell(unten: float = 0.22):
    """`SEQUENTIELL`, aber erst ab `unten` statt bei Weiss beginnend.

    Auf der Stationskarte liegen die Punkte auf weissem Papier innerhalb des
    Landesumrisses. Beginnt die Rampe bei Weiss, sind die schwaechsten
    Stationen unsichtbar und die Karte zeigt genau die Faelle nicht, um die
    es geht.
    """
    import matplotlib.colors as mcolors
    import numpy as np
    basis = mpl.colormaps[SEQUENTIELL]
    return mcolors.LinearSegmentedColormap.from_list(
        f"{SEQUENTIELL}_ab{unten:g}", basis(np.linspace(unten, 1.0, 256)))


def kurvenstil(verfahren: str) -> dict:
    """Farbe, Strichart und Marker eines Verfahrens, konsistent ueber alle
    Abbildungen. Unbekannte Verfahren bekommen Grau ohne Marker - sie sind
    Referenzen, keine Serien."""
    if verfahren in FARBEN:
        return dict(color=FARBEN[verfahren], linestyle=STRICH[verfahren],
                    marker=MARKER[verfahren])
    return dict(color=GRAU, linestyle=REFERENZ_STRICH.get(verfahren, (0, (1, 2))),
                marker=None)
