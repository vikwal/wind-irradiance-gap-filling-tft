"""Fensterwahl fuer das Fuellen ECHTER Luecken - gemeinsam fuer Solar und Wind.

Herausgezogen am 2026-09-03 aus wind/scripts/impute_wind.py, als die
Solarseite dasselbe brauchte. Die beiden Funktionen haengen an nichts
Projektspezifischem: sie sehen nur ein boolesches Fehlt-Array, die
Fensterlaenge und eine Schrittweite. Eine zweite Kopie waere die sicherste
Art, die beiden Imputationen unbemerkt auseinanderlaufen zu lassen - genau
das, was `era5_bc/README.md` fuer die Vorlage untersagt.

Die Zeiteinheit ist der SCHRITT des jeweiligen Datensatzes, nicht die Stunde:
bei Wind ist ein Schritt eine Stunde, bei Solar (resolution 30min) eine halbe.
Deshalb heisst es hier durchgaengig "Schritt".
"""

from __future__ import annotations

import numpy as np


def luecken_bloecke(fehlt: np.ndarray):
    """[(start, ende_exklusiv)] der zusammenhaengenden Fehlbloecke."""
    d = np.diff(np.r_[0, fehlt.view(np.int8), 0])
    anf = np.flatnonzero(d == 1)
    end = np.flatnonzero(d == -1)
    return list(zip(anf.tolist(), end.tolist()))


def fenster_fuer_luecken(fehlt: np.ndarray, T: int, schritt: int):
    """Fensterstarts, die jeden Fehlschritt mindestens einmal enthalten.

    Je Block wird ein Raster der Schrittweite `schritt` ueber den Bereich
    gelegt, in dem ein Fenster den Block beruehrt, also von `a - T + 1` bis
    `b`. Zusaetzlich kommt immer das MITTIGE Fenster dazu (der Block so
    zentriert wie moeglich) - das ist die Lage, unter der das Modell bewertet
    wurde, und bei kurzen Luecken die mit dem meisten Kontext auf beiden
    Seiten.

    Rueckgabe ist sortiert und doppelfrei; Bloecke, die naeher als T
    beieinanderliegen, teilen sich ihre Fenster.
    """
    n = len(fehlt)
    if n < T:
        return np.zeros(0, np.int64)
    starts = set()
    for a, b in luecken_bloecke(fehlt):
        L = b - a
        lo = max(0, a - T + 1)
        hi = min(n - T, b - 1)
        if hi < lo:
            hi = lo
        for t0 in range(lo, hi + 1, max(1, schritt)):
            starts.add(t0)
        starts.add(hi)
        # Mittig, soweit der Block ins Fenster passt.
        mitte = a - (T - min(L, T)) // 2
        starts.add(int(np.clip(mitte, 0, n - T)))
    return np.array(sorted(starts), dtype=np.int64)
