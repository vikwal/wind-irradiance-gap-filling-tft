"""Faltenzuordnung und Testset-Abspaltung fuer die Wind-Imputation.

`fold_je_stunde` kommt UNVERAENDERT aus solar_bc und wird hier nur
weitergereicht - gleiche Funktion, gleicher Seed, damit eine Station in
beiden Projekten in derselben Falte liegt.

NEU gegenueber Solar: ein echtes **Testset**.

Warum es noetig ist. Bis 2026-08-21 hatte der Aufbau - von Solar uebernommen -
eine dreifache Verwendung derselben Daten: Falte 0 speiste das
Abbruchkriterium (Early Stopping), die HPO-Zielgroesse UND die berichteten
Kennzahlen. Fuer den Vergleich ZWISCHEN Varianten ist das folgenlos, alle
unterliegen demselben Protokoll. Fuer eine absolute Leistungsangabe ist es ein
optimistischer Bias, und mit einer HPO ueber 120 Trials wird er groesser, nicht
kleiner: die Suche waehlt genau die Konfiguration, die auf diesen Positionen am
besten aussieht. Die Solar-Doku benennt das als den einzigen Punkt des
Protokolls ohne Literaturbeleg (docs/validierung.md, "Early Stopping auf dem
Bewertungsfold") und nennt als Rueckfalloption einen zweiten Hash. Genau der
steht hier.

Aufbau. Ein von der Faltenzuordnung UNABHAENGIGER Hash zieht einen festen
Anteil der (Station, Tag)-Zellen als Testset heraus. Was uebrig bleibt, wird
wie bisher in n_folds Falten geteilt:

    Testset      ist_testzelle == True          nie Trainings-, nie Val-Ziel
    Validierung  ~test  &  fold == k            Early Stopping, HPO-Zielgroesse
    Training     ~test  &  fold != k            Verlust

Drei Eigenschaften, die dabei bewusst so sind:

1. **Der Test-Hash ist unabhaengig von der Faltenzuordnung.** Er benutzt einen
   eigenen Seed. Dadurch aendert das Abspalten die Faltenzugehoerigkeit der
   uebrigen Zellen NICHT - die Positionsmengen der bisherigen Experimente
   schrumpfen nur um den Testanteil, statt sich umzusortieren.

2. **Die Einheit ist wieder der (Station, Tag)**, nicht die Stunde. Bei
   r ~ 0.99 zwischen benachbarten Windstunden waere ein stundenweiser Split
   ein Leck (Roberts et al. 2017). Bei Wind gilt das staerker als bei Solar,
   weil kein Tagesgang die Autokorrelation jede Nacht bricht.

3. **Testtage bleiben als KONTEXT sichtbar**, sie sind nur nie Ziel. Das ist
   dieselbe Regel wie fuer die Falten und entspricht GRIN und SPIN: das Modell
   sieht alle verfuegbaren Beobachtungen, maskiert werden nur Zielpositionen.
   Es ist auch die Einsatzsituation - beim Fuellen einer Luecke liegen die
   Nachbartage tatsaechlich vor. Auswendiglernen ueber Fenstergrenzen scheitert
   daran, dass die Zeitmerkmale nur Stunde und Tag-des-Jahres als Sinus/Kosinus
   enthalten, OHNE Jahr.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from solar_bc.folds import (fold_je_stunde,      # noqa: F401  (Re-Export)
                            verteilung,
                            ist_testzelle,
                            aufteilung)

# `ist_testzelle` und `aufteilung` standen bis zum 2026-09-03 HIER und sind
# nach solar_bc/folds.py gezogen worden, als die Solarseite ebenfalls ein
# Testset bekam. Der Hash ist unveraendert - dieselben Zellen wie vorher
# liegen im Testset, die Windzahlen verschieben sich dadurch nicht. Die
# Begruendung oben bleibt stehen, weil sie an dieser Stelle entstanden ist.

__all__ = ["fold_je_stunde", "verteilung", "ist_testzelle", "aufteilung"]
