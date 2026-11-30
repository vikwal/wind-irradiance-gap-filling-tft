"""Kreuzvalidierung ueber (Station, Tag)-Zellen.

Festgelegt in config.yaml (cv) und docs/validierung.md: 3-fach, zufaellig ueber
(Station, Tag), **nicht** ueber die Zeit und **nicht** ueber disjunkte
Stationsmengen.

Warum nicht zeitlich: die Aufgabe ist Imputation, kein Forecasting. Zukunft und
Vergangenheit zu mischen ist hier legitim - im Betrieb hat man beim Fuellen
einer Luecke die spaeteren Messwerte tatsaechlich vorliegen. Ein Zeitsplit
wuerde eine Einschraenkung simulieren, die es nicht gibt.

Warum nicht ueber Stationen: eine Validierungsstation haette kein gelerntes
Station-Embedding.

Der Fold haengt an der **Zielstunde**, nicht am Fenster. Damit ist eine
Validierungs-Zielstunde nie zugleich Trainingsziel, auch wenn sich die Fenster
beliebig ueberlappen. Dass der KONTEXT aus allen Folds stammt, ist kein Leck,
sondern genau die Einsatzsituation.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def fold_je_stunde(station_id: str, index: pd.DatetimeIndex, n_folds: int,
                   seed: int) -> np.ndarray:
    """(n_stunden,) int - Fold-Nummer je Stunde, konstant innerhalb eines Tages.

    Deterministisch ueber einen Hash aus (seed, station_id, Datum): dieselbe
    Zelle landet in jedem Lauf und in jedem Skript im selben Fold, ohne dass
    eine Zuordnungstabelle mitgefuehrt werden muss.
    """
    tage = index.strftime("%Y-%m-%d").to_numpy()
    einzig, invers = np.unique(tage, return_inverse=True)
    zuweisung = np.empty(len(einzig), dtype=np.int64)
    for i, tag in enumerate(einzig):
        roh = f"{seed}|{station_id}|{tag}".encode()
        zuweisung[i] = int.from_bytes(hashlib.blake2b(roh, digest_size=8).digest(),
                                      "little") % n_folds
    return zuweisung[invers]


# Aufloesung des Test-Hashes. 10000 Eimer heisst: der tatsaechliche Anteil
# weicht um weniger als 0.01 Prozentpunkte vom angeforderten ab.
_EIMER = 10000


def ist_testzelle(station_id: str, index: pd.DatetimeIndex, anteil: float,
                  seed: int) -> np.ndarray:
    """(n_stunden,) bool - True fuer Stunden in Testzellen.

    HIERHER GEZOGEN AUS wind_bc/folds.py (2026-09-03), wortgleich. Die Wind-
    Seite hat das echte Testset am 2026-08-21 eingefuehrt und Solar hatte
    keines; jetzt braucht Solar es auch, und zwei Kopien desselben Hashes
    waeren die sicherste Art, die beiden Projekte unbemerkt auseinander-
    laufen zu lassen. wind_bc/folds.py importiert es von hier zurueck - die
    Faltenzuordnung lag ohnehin schon in dieser Richtung.

    Konstant innerhalb eines Tages, deterministisch ueber einen Hash aus
    (seed, station_id, Datum). Wie bei der Faltenzuordnung braucht es keine
    mitgefuehrte Tabelle: dieselbe Zelle landet in jedem Lauf, jedem Skript
    und jedem DataLoader-Prozess im selben Topf.

    `seed` MUSS sich von cv.seed unterscheiden. Mit demselben Seed waere der
    Test-Hash eine Funktion der Faltenzuordnung - das Testset laege dann
    systematisch in einer Falte statt gleichmaessig ueber alle.
    """
    if not 0.0 <= anteil < 1.0:
        raise ValueError(f"test_fraction {anteil} liegt nicht in [0, 1)")
    if anteil == 0.0:
        return np.zeros(len(index), dtype=bool)
    grenze = int(round(anteil * _EIMER))
    tage = index.strftime("%Y-%m-%d").to_numpy()
    einzig, invers = np.unique(tage, return_inverse=True)
    zuweisung = np.empty(len(einzig), dtype=bool)
    for i, tag in enumerate(einzig):
        roh = f"{seed}|{station_id}|{tag}".encode()
        h = int.from_bytes(hashlib.blake2b(roh, digest_size=8).digest(),
                           "little")
        zuweisung[i] = (h % _EIMER) < grenze
    return zuweisung[invers]


def aufteilung(cfg: dict, station_id: str,
               index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """(fold, ist_test) je Stunde - EINE Stelle, die beide Hashes liest.

    Damit koennen Aufrufer nicht versehentlich den einen ohne den anderen
    anwenden, was still ein Testset ins Training holen wuerde.

    Ohne `cv.test_fraction` in der Config ist `ist_test` ueberall False und
    das Verhalten damit BITGLEICH zum Stand vor dem Testset. Das ist Absicht:
    die Codeaenderung allein verschiebt keine einzige bestehende Zahl, erst
    der Eintrag in der Config tut es.
    """
    cv = cfg["cv"]
    fold = fold_je_stunde(station_id, index, cv["n_folds"], cv["seed"])
    test = ist_testzelle(station_id, index,
                         float(cv.get("test_fraction", 0.0)),
                         int(cv.get("test_seed", cv["seed"] + 1)))
    return fold, test


def verteilung(folds: dict[str, np.ndarray], n_folds: int) -> pd.DataFrame:
    """Kontrolltabelle: wie viele Stunden je Fold. Muss ausgeglichen sein -
    ein schiefer Hash waere sonst still."""
    zeilen = []
    for sid, f in folds.items():
        zeilen.append({"station_id": sid,
                       **{f"fold_{k}": int((f == k).sum()) for k in range(n_folds)}})
    return pd.DataFrame(zeilen)
