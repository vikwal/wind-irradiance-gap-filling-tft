#!/usr/bin/env python3
"""Die drei Ergebnisabbildungen der IEEE-Conference-Fassung als 1x3-Streifen.

Warum ueberhaupt eigene Tafeln: die IEEE-Fassung fuehrt keine Windrichtung als
eigenen Ergebnisabschnitt, ihr Streifen zeigt also Windgeschwindigkeit, GHI und
DHI. Bisher wurde er lokal aus den 2x2-PDFs der AMS-Fassung geschnitten
(`Renewables_Imputation_IEEE/scripts/split_kombi_panels.py`). Das kostete drei
Dinge: die Schnittpositionen mussten nach jeder Neuerzeugung von Hand
nachgemessen werden, die Felder liefen mit ungleichen Verkleinerungsfaktoren in
den Satz, und der Achsentitel der unteren Reihe fiel weg.

Hier entstehen die Tafeln direkt in der Zielbreite (7.16 in = Textbreite einer
zweispaltigen IEEEtran-Seite) und werden mit width=\\textwidth bei Faktor 1
eingebunden. Die Schrift laeuft damit unveraendert in den Satz.

Die 2x2-Tafeln der AMS-Fassung bleiben unberuehrt: dieses Skript schreibt nach
fig0{1,2,5}ieee.pdf.

    scripts/abb_ieee.py [--modus test]
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HIER)

from auswertung.spezifikation import ALLE          # noqa: E402
from auswertung import abbildungen_kombi as ak     # noqa: E402
from auswertung import stil                        # noqa: E402

RESSOURCEN = ["wind", "solar_ghi", "solar_dhi"]
BREITE = stil.BREITE["ieee"]
AUSGABE = os.path.join(HIER, "auswertung", "ausgabe", "pictures")

def _legende_unter_streifen(fig, spalten: int = 4):
    """Eine gemeinsame Legende unter dem Streifen statt je Feld eine.

    Im 1x3-Streifen ist ein Feld nur 2.4 in breit. Jeder Kasten darin verdeckt
    Kurven: bei loc="best" war es im GHI-Feld der Absturz der Interpolation,
    bei einer festen oberen Ecke die Modellkurve selbst. Unter den Feldern ist
    Platz ueber die volle Breite.

    Zulaessig ist das hier, weil der IEEE-Streifen die Windrichtung nicht
    fuehrt. Deren Verfahren (Nachbarmittel, Bogeninterpolation) heissen anders
    als die der drei anderen Ressourcen - an ihnen scheiterte die gemeinsame
    Legende der 2x2-Tafel. Windgeschwindigkeit, GHI und DHI teilen sich
    dagegen alle Verfahren bis auf Persistenz, die erweiterte Regression und
    die jeweilige Referenzquelle, und die stehen in der Bildunterschrift.
    """
    # Ein Eintrag kommt nur in die Legende, wenn seine Kurve in mindestens
    # einem Feld auch zu sehen ist. Nach dem Beschneiden der y-Achse liegt
    # etwa das rohe ERA5 der Solarfelder bei -0.57 und damit ausserhalb -
    # es stuende sonst als Name ohne Linie da.
    sichtbar = set()
    for ax in fig.axes:
        u, o = ax.get_ylim()
        for linie in ax.get_lines():
            y = linie.get_ydata()
            if len(y) and any(u <= w <= o for w in y if w == w):
                sichtbar.add(linie.get_label())
    griffe, namen = [], []
    for ax in fig.axes:
        alt_lg = ax.get_legend()
        if alt_lg is not None:
            alt_lg.remove()
        for h, n in zip(*ax.get_legend_handles_labels()):
            if n not in namen and n in sichtbar:
                namen.append(n)
                griffe.append(h)
    # Im Paper heisst das eigene Modell TFT, nicht "Model" (Viktor, 2026-09-28).
    # "Model" bleibt der interne Schluessel in spezifikation.py und stil.py.
    anzeige = {"Model": "TFT"}
    namen = [anzeige.get(n, n) for n in namen]
    fig.legend(griffe, namen, loc="lower center", ncol=spalten, fontsize=7,
               frameon=False, handlelength=1.6, columnspacing=1.4,
               bbox_to_anchor=(0.5, 0.0))
    zeilen_legende = -(-len(namen) // spalten)
    fig.tight_layout(rect=(0, 0.055 * zeilen_legende, 1, 1))


def zwischenpfad(name: str, modus: str) -> str:
    return os.path.join(HIER, "auswertung", "zwischenstand", name, modus)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modus", default="test")
    ap.add_argument("--hoehe", type=float, default=2.35)
    args = ap.parse_args()

    stil.setze_stil()
    os.makedirs(AUSGABE, exist_ok=True)
    paare = [(ALLE[n].fuer_modus(args.modus), zwischenpfad(n, args.modus))
             for n in RESSOURCEN]

    # Fig. 1 wird auf 0 bis 0.65 beschnitten. Unterhalb von null laeuft nur
    # noch die Interpolation und die rohe Reanalyse; dass die Interpolation
    # ueber einer Stunde Lueckenlaenge einbricht, ist die Aussage, und die
    # liest man am Verlassen der Nulllinie ab. Die abgeschnittenen Werte
    # stehen in der Bildunterschrift. Gewonnen wird die Streckung der
    # Achse dort, wo sich die Verfahren tatsaechlich unterscheiden.
    for kurz, f, schritt, grenzen in [
        ("fig01ieee.pdf",
         lambda: ak.kombi_skill(paare, breite=BREITE, hoehe_eine=args.hoehe),
         0.1, (0.0, 0.65)),
    ]:
        fig = f()
        # Der flache Streifen laesst matplotlib nur noch zwei y-Ticks setzen
        # (0 und -1 im Skillbild). Fester Abstand statt Automatik.
        for ax in fig.axes:
            ax.yaxis.set_major_locator(MultipleLocator(schritt))
            if grenzen:
                ax.set_ylim(*grenzen)
        _legende_unter_streifen(fig)
        ziel = os.path.join(AUSGABE, kurz)
        fig.savefig(ziel)
        plt.close(fig)
        print("geschrieben: %s" % ziel)

    # Fig. 2: Reichweite plus Mechanismus, einspaltig. Eigene Datei, weil sie
    # nicht auf den Zwischentabellen sitzt, sondern auf
    # results/zusatz/{kontexthorizont,autokorr}_*.csv.
    sys.path.insert(0, os.path.join(HIER, "scripts"))
    import abb_ieee_neu
    fig = abb_ieee_neu.zeichne(os.path.join(HIER, "results", "zusatz"),
                               breite=3.45, hoehe=2.3)
    ziel = os.path.join(AUSGABE, "fig02ieee.pdf")
    fig.savefig(ziel)
    plt.close(fig)
    print("geschrieben: %s" % ziel)

    # Fig. 3: Skill je Windklasse und Hoehenband. Loest den Perkins-Streifen
    # ab. Der Perkins-Score trennt auf der Solarseite kaum, weil der Tagesgang
    # die absolute Verteilung dominiert - GHI lief dort zwischen 0.930 und
    # 0.944 auf einer Achse von 0.825 bis 1.0. Die Klassenabbildung zeigt
    # stattdessen direkt, was die Contribution behauptet: dass das Modell auch
    # in der Klasse vorn liegt, in der Regressionen durch die Varianzdeflation
    # zurueckfallen. Sie ist wind-only, und das ist ehrlich - das
    # Verteilungsargument ist windspezifisch.
    from auswertung import abbildungen as ab
    wind = [(s, z) for s, z in paare if s.name == "wind"][0]
    fig = ab.fig_klassen(wind[0], wind[1], breite=BREITE, hoehe=1.60,
                         legende=False)
    ziel = os.path.join(AUSGABE, "fig03ieee.pdf")
    fig.savefig(ziel)
    plt.close(fig)
    print("geschrieben: %s" % ziel)


if __name__ == "__main__":
    main()
