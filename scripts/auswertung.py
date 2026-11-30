#!/usr/bin/env python3
"""Auswertung des Abschlusslaufs: Kennzahlen, Abbildungen, LaTeX-Fragmente.

    scripts/auswertung.py sammeln    --ressource wind --modus validierung
    scripts/auswertung.py abbilden   --ressource wind --modus validierung
    scripts/auswertung.py tabellen   --ressource wind --modus validierung

Stufe `sammeln` ist die teure; sie laeuft einmal je Lauf und Modus. `abbilden`
und `tabellen` lesen nur die kompakten Zwischentabellen und sind billig genug,
um sie beim Feilen an einer Abbildung beliebig oft zu wiederholen.

Die Ressourcen stehen in `auswertung/spezifikation.py`. Wind laeuft heute,
Solar mit denselben Aufrufen, sobald sein Abschlusslauf steht.
"""

from __future__ import annotations

import argparse
import os
import sys

HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HIER)

from auswertung.spezifikation import ALLE                      # noqa: E402

# `abbildungen` wird erst im Zweig importiert: Stufe 1 braucht kein
# matplotlib, und auf einem reinen Rechenknoten ist es oft nicht installiert.


def zwischenpfad(name: str, modus: str) -> str:
    return os.path.join(HIER, "auswertung", "zwischenstand", name, modus)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("schritt", choices=["sammeln", "abbilden", "tabellen",
                                        "kombi", "ablation", "alles"])
    ap.add_argument("--ressource", required=True, choices=sorted(ALLE),
                    nargs="+")
    ap.add_argument("--modus", default="validierung",
                    choices=["validierung", "test"],
                    help="validierung = kreuzvalidierter Lauf, test = Testmodell")
    ap.add_argument("--fenster", type=int, default=None,
                    help="Fensterlaenge in SCHRITTEN (Vorgabe: Spezifikation)")
    ap.add_argument("--ausgabe", default=os.path.join(HIER, "auswertung", "ausgabe"),
                    help="Zielverzeichnis fuer Abbildungen und .tex-Fragmente")
    args = ap.parse_args()

    if args.schritt == "ablation":
        # Zwei Laeufe, ein Verfahren: erster Name = Hauptmodell, zweiter =
        # Ablation. Beispiel: ablation --ressource wind wind_nur_ws
        if len(args.ressource) != 2:
            raise SystemExit("ablation braucht genau zwei Ressourcen")
        from auswertung import tabellen
        a, b = args.ressource
        ziel = os.path.join(args.ausgabe, "tables")
        os.makedirs(ziel, exist_ok=True)
        pfad = os.path.join(ziel, f"tab_ablation_{a}_{b}_{args.modus}.tex")
        with open(pfad, "w") as f:
            f.write(tabellen.tab_ablation(ALLE[a], zwischenpfad(a, args.modus),
                                          ALLE[b], zwischenpfad(b, args.modus))
                    + "\n")
        print(f"  {os.path.relpath(pfad, args.ausgabe)}")
        return

    for name in args.ressource:
        # `fuer_modus` haengt die Verfahren an, die es nur im Testmodus gibt
        # (Wind: die drei stationsweisen Transferfunktionen). Es steht hier
        # und nicht in `sammeln`, damit Stufe 1, Abbildungen und Tabellen
        # DENSELBEN Verfahrenssatz sehen - sonst sammelte Stufe 1 Spalten
        # ein, die die Tabellen nie ausgeben.
        spec = ALLE[name].fuer_modus(args.modus)
        zwischen = zwischenpfad(name, args.modus)
        if args.schritt in ("sammeln", "alles"):
            from auswertung import sammeln
            for zeile in sammeln.sammle(spec, args.modus, zwischen,
                                        fenster=args.fenster):
                print(zeile)
        if args.schritt in ("abbilden", "alles"):
            from auswertung import abbildungen
            for zeile in abbildungen.alle(spec, zwischen, args.ausgabe,
                                          args.modus, fenster=args.fenster):
                print(zeile)
        if args.schritt in ("tabellen", "alles"):
            from auswertung import tabellen
            for zeile in tabellen.alle(spec, zwischen, args.ausgabe, args.modus):
                print(zeile)

    if args.schritt in ("kombi", "alles") and len(args.ressource) > 1:
        from auswertung import abbildungen_kombi
        # Auch hier `fuer_modus`: sonst zeichnete die kombinierte
        # Abbildung einen anderen Verfahrenssatz als die Tabelle
        # daneben, und der Unterschied faellt niemandem auf.
        paare = [(ALLE[n].fuer_modus(args.modus), zwischenpfad(n, args.modus))
                 for n in args.ressource]
        for zeile in abbildungen_kombi.alle(paare, args.ausgabe, args.modus):
            print(zeile)


if __name__ == "__main__":
    main()
