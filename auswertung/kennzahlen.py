"""Kennzahlen aus suffizienten Statistiken.

Der Grund fuer diesen Umweg: RMSE, MBE, R2 und Skill lassen sich alle aus
denselben fuenf Summen je Zelle rechnen (n, sum_e, sum_e2, sum_y, sum_y2).
Damit ist die teure Stufe genau einmal noetig, und die beiden Aggregationen,
die dieses Papier durchgaengig berichtet - gepoolt und Median ueber Stationen
- sind zwei verschiedene Reduktionen derselben Tabelle statt zwei Laeufe.

Wichtig fuer die Vergleichbarkeit: der Skill teilt durch den Fehler der
Referenz auf **denselben Positionen**. Weil alle Verfahren in denselben Zeilen
des Reihen-Parquets stehen, ist das durch die Konstruktion erfuellt und muss
nicht geprueft werden.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SUMMEN = ["n", "sum_e", "sum_e2", "sum_y", "sum_y2"]


def summiere(df: pd.DataFrame, gruppen: list[str]) -> pd.DataFrame:
    """Suffiziente Statistiken ueber `gruppen` aufaddieren."""
    return df.groupby(gruppen, observed=True)[SUMMEN].sum().reset_index()


def kennzahlen(d: pd.DataFrame) -> pd.DataFrame:
    """RMSE, MAE-freie Kennzahlen, MBE und R2 aus den Summen.

    MAE laesst sich aus suffizienten Statistiken nicht rekonstruieren; wer ihn
    braucht, muss ihn in Stufe 1 mitsummieren (`sum_abs_e`). Er ist hier
    bewusst nicht dabei, weil der Bericht den RMSE-basierten Skill fuehrt.
    """
    d = d.copy()
    n = d["n"].to_numpy(float)
    d["rmse"] = np.sqrt(d["sum_e2"] / n)
    d["mbe"] = d["sum_e"] / n
    varianz = d["sum_y2"] - d["sum_y"] ** 2 / n
    with np.errstate(divide="ignore", invalid="ignore"):
        d["r2"] = np.where(varianz > 0, 1.0 - d["sum_e2"] / varianz, np.nan)
    return d


def mit_skill(d: pd.DataFrame, referenz: str, schluessel: list[str],
              spalte_verfahren: str = "verfahren") -> pd.DataFrame:
    """Skill gegen die Referenz auf identischen Positionen anfuegen.

    `schluessel` sind die Spalten, die eine Zelle identifizieren, OHNE das
    Verfahren. Die Referenzzeile derselben Zelle liefert den Nenner.
    """
    ref = d[d[spalte_verfahren] == referenz][schluessel + ["sum_e2", "n"]]
    ref = ref.rename(columns={"sum_e2": "sum_e2_ref", "n": "n_ref"})
    d = d.merge(ref, on=schluessel, how="left", validate="many_to_one")
    # Die Positionsmengen muessen gleich sein. Wenn nicht, ist irgendwo ein
    # NaN durchgerutscht, und der Skill waere stillschweigend falsch.
    schief = (d["n"] != d["n_ref"]).sum()
    if schief:
        raise ValueError(
            f"{schief} Zellen mit abweichender Positionszahl gegen die "
            f"Referenz '{referenz}'. Der Skill waere nicht vergleichbar.")
    d["rmse_ref"] = np.sqrt(d["sum_e2_ref"] / d["n_ref"])
    with np.errstate(divide="ignore", invalid="ignore"):
        d["skill"] = 1.0 - np.sqrt(d["sum_e2"] / d["sum_e2_ref"])
    return d.drop(columns=["sum_e2_ref", "n_ref"])


def gepoolt(je_station: pd.DataFrame, gruppen: list[str], referenz: str,
            ) -> pd.DataFrame:
    """Erst ueber Stationen summieren, dann rechnen: die gepoolte Sicht.

    Sie gewichtet Stationen nach Positionszahl und Fehlergroesse. Bei Wind
    heisst das, dass die 22 Gipfelstationen sie dominieren - deshalb wird sie
    nie allein berichtet.
    """
    d = summiere(je_station, gruppen + ["verfahren"])
    d = kennzahlen(d)
    return mit_skill(d, referenz, gruppen)


def median_ueber_stationen(je_station: pd.DataFrame, gruppen: list[str],
                           referenz: str) -> pd.DataFrame:
    """Erst je Station rechnen, dann den Median nehmen: die stationsgleiche Sicht.

    Jede Station zaehlt gleich viel, unabhaengig von der Groesse ihres
    Fehlers. Das ist die Aggregation, die docs/validierung.md vorschreibt.
    """
    d = kennzahlen(je_station)
    d = mit_skill(d, referenz, gruppen + ["station_id"])
    aus = (d.groupby(gruppen + ["verfahren"], observed=True)
             .agg(rmse=("rmse", "median"), mbe=("mbe", "median"),
                  r2=("r2", "median"), skill=("skill", "median"),
                  rmse_ref=("rmse_ref", "median"),
                  skill_q25=("skill", lambda s: s.quantile(0.25)),
                  skill_q75=("skill", lambda s: s.quantile(0.75)),
                  skill_min=("skill", "min"), skill_max=("skill", "max"),
                  stationen=("station_id", "nunique"))
             .reset_index())
    return aus


def perkins_median(verteilung: pd.DataFrame, gruppen: list[str]) -> pd.DataFrame:
    """Perkins Skill Score JE STATION, dann Median ueber Stationen.

    Gepoolt mischte der PSS die Klimatologien aller Stationen und konnte
    verteilungstreu aussehen, obwohl jede einzelne Station verschoben ist
    (Review 2.3). Erwartet die per-Station-Verteilungstabelle.
    """
    je = perkins(verteilung, gruppen + ["station_id"])
    return (je.groupby(gruppen, observed=True)["pss"].median()
              .rename("pss").reset_index())


def bootstrap_median_skill(je_station: pd.DataFrame, gruppen: list[str],
                           referenz: str, verfahren_a: str,
                           verfahren_b: str | None = None,
                           n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Bootstrap ueber STATIONEN fuer den Median-Skill (oder die Differenz).

    Die Station ist der Block: Ziehung mit Zuruecklegen ueber Stationen,
    je Ziehung der Median des Skills (verfahren_a) bzw. der stationsweisen
    Differenz a - b. Rueckgabe je Gruppe: Punktwert, q025, q975.
    Kein neuer Modelllauf noetig — alles aus kennzahlen_station (Review 2.4).
    """
    d = kennzahlen(je_station)
    d = mit_skill(d, referenz, gruppen + ["station_id"])
    rng = np.random.default_rng(seed)
    zeilen = []
    for schluessel, g in d.groupby(gruppen, observed=True):
        pa = g[g["verfahren"] == verfahren_a].set_index("station_id")["skill"]
        if verfahren_b is not None:
            pb = g[g["verfahren"] == verfahren_b].set_index("station_id")["skill"]
            werte = (pa - pb).dropna().to_numpy()
        else:
            werte = pa.dropna().to_numpy()
        if len(werte) == 0:
            continue
        zieh = rng.integers(0, len(werte), size=(n_boot, len(werte)))
        med = np.median(werte[zieh], axis=1)
        rec = dict(zip(gruppen, schluessel if isinstance(schluessel, tuple)
                       else (schluessel,)))
        rec.update(punkt=float(np.median(werte)),
                   q025=float(np.quantile(med, 0.025)),
                   q975=float(np.quantile(med, 0.975)), stationen=len(werte))
        zeilen.append(rec)
    return pd.DataFrame(zeilen)


def perkins(verteilung: pd.DataFrame, gruppen: list[str]) -> pd.DataFrame:
    """Perkins Skill Score: Ueberlapp der Vorhersage- und Messverteilung.

    PSS = Summe ueber Bins von min(f_modell, f_obs), beide auf 1 normiert.
    1.0 heisst deckungsgleiche Verteilung. Houndekindo und Ouarda (2025)
    fuehren ihn als Hauptmetrik, weil eine punktgenaue Vorhersage die
    Verteilung trotzdem verfehlen kann - genau der Fall, den die
    Varianzdeflation erzeugt.

    Erwartet Spalten `bin`, `n_modell`, `n_obs` je Zelle.
    """
    def _pss(g: pd.DataFrame) -> float:
        a = g["n_modell"].to_numpy(float)
        b = g["n_obs"].to_numpy(float)
        if a.sum() <= 0 or b.sum() <= 0:
            return np.nan
        return float(np.minimum(a / a.sum(), b / b.sum()).sum())
    return (verteilung.groupby(gruppen, observed=True)
            .apply(_pss, include_groups=False)
            .rename("pss").reset_index())
