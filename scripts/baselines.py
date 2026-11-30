"""Alle Vergleichsverfahren unter EXAKT demselben Protokoll wie
scripts/exp_tft_ablation.py.

Warum ein eigenes Skript: ein Vergleich "TFT schlaegt Kennlinie" ist nur dann
etwas wert, wenn beide auf derselben Stichprobe, demselben Split und derselben
Definition von "Trainingsdaten" gemessen werden. Dieses Skript spiegelt daher
wortwoertlich main()/lauf() aus exp_tft_ablation.py:

  - dieselbe Stationsauswahl: station_ids(cfg), gleichmaessig ausgeduennt
    ueber --n-stations
  - derselbe Datensatz: solar_bc.windows.FensterDatensatz mit denselben k,
    window_len, max_fenster_pro_station, next_n_stations
  - derselbe Split: EIN FensterDatensatz mit modus="train", davon per
    copy.copy() eine flache Kopie mit modus="eval" (teilt X/obs/gueltig, nur
    modus unterschiedlich). Folds laufen ueber (Station, Tag)-Zellen der
    ZIELSTUNDEN (solar_bc/folds.py), nicht mehr ueber Monate:
      * modus="train": Luecke zufaellig platziert, Ziel = Stunden AUSSERHALB
        von --fold (Augmentierung, natuerliche Lueckenlaengenverteilung)
      * modus="eval":  Luecke ZENTRIERT (Einsatzsituation), Ziel = Stunden
        IM Fold, feste_luecke in {1, 6, 24}
    Trainingsdaten werden EINMAL aus dem train-Datensatz gezogen (natuerliche
    Luecke, kein festes L - wie das TFT sie auch sieht), Bewertung je L aus
    dem eval-Datensatz. Das ist eine bewusste Abweichung vom fruehen
    Monatssplit-Protokoll: der frueher benutzte Zeitsplit widersprach der
    Projektvorgabe (Imputation, kein Forecasting) und machte zugleich
    correct_and_smooth unbrauchbar (siehe unten).

Was jede Baseline prueft
-------------------------
era5_roh        Die eigentliche Referenz: was liefert die Reanalyse ohne
                jede Korrektur. Jede andere Methode muss das schlagen, sonst
                rechtfertigt sie ihren Aufwand nicht (docs/validierung.md).

interpolation   Reine Persistenz/Glaettung der MESSUNG, ohne ERA5, fenster-
                begrenzt (nur Kontext aus demselben T=window_len-Fenster, das
                das TFT auch sieht). Bei L=1 fast perfekt, bei grossem L
                wertlos bis schaedlich.

kennlinie       Punktweise, stationsspezifische Abbildung auf die Messung, NUR
                auf den (Station,Stunde)-Zellen AUSSERHALB von --fold
                gefittet - auf der VOLLEN Stationsreihe, nicht nur den
                zufaellig gezogenen Fenstern (der groesstmoegliche,
                unverzerrte Stuetzpunktumfang). SEIT docs/auftrag_runde3.md
                Abschnitt 1 dreimal gefahren, weil die Kennlinie sonst
                weiterhin nur gegen ERA5 gefittet wuerde, obwohl CAMS die
                Messlatte ist:
                  kennlinie_era5_*   Eingang ERA5, linear + Quantile Mapping
                  kennlinie_cams_*   Eingang CAMS, linear + Quantile Mapping
                  kennlinie_beide_linear  Eingang ERA5 UND CAMS zugleich,
                    stationsweise lineare Regression auf zwei Praediktoren -
                    der eigentliche Punkt: beantwortet, ob ERA5 neben CAMS
                    noch etwas Unabhaengiges beitraegt. NUR linear, weil sich
                    Quantile Mapping nicht auf zwei Eingaenge verallgemeinert
                    (kein Ersatz erfunden, Auftrag ausdruecklich).

boosting        HistGradientBoostingRegressor auf ERA5-Nachbarschaft +
                Nachbarstations-Kanaelen + lueckenrelativem Messkontext. Die
                staerkste klassische Baseline.

correct_and_smooth  Nach Betancourt et al. 2023 (Environ. Sci. Technol.
                57(46), 18246-18258). Knoten = (Station, Stunde). CORRECT
                propagiert den Fehler des Boosting-Modells an bekannten
                (Trainings-) Knoten zu unbekannten (Eval-) Knoten, SMOOTH
                glaettet danach ueber denselben Graphen. Zwei Korrekturen
                gegenueber einer frueheren, ungeprueften Version:

                (b) Kantenschwellen 100 km / +/-1 h statt vormals 50 km /
                    +/-6 h (--cs-max-km/--cs-max-h). Nachgemessen (WP-Notizen
                    2026-08-13): Median-Abstand zum naechsten Nachbarn ist
                    45.6 km, 33 von 93 Stationen haben ueberhaupt keinen
                    Nachbarn unter 50 km - mit 50 km war ein Drittel der
                    Stationen von vornherein isoliert. Der zeitliche Radius
                    von +/-6 h zerstoerte zusaetzlich den Tagesgang: die
                    Standardabweichung der SMOOTH-Vorhersage fiel auf 160
                    gegen 232 in der Messung (Vorhersage vor SMOOTH: 219);
                    mit +/-1 h verschwand der Schaden. 100 km/1 h sind also
                    keine willkuerlichen Zahlen, sondern das Ergebnis dieser
                    beiden Messungen.

                (c) CORRECT braucht den WAHREN (Generalisierungs-) Fehler des
                    Basismodells an den bekannten Knoten. In-Sample-Residuen
                    (Modell auf denselben Punkten fitten UND auswerten) sind
                    dafuer systematisch zu klein - das Residuenfeld, das
                    propagiert wird, waere strukturell gedaempft. Deshalb
                    hier ECHTE OUT-OF-FOLD-Residuen: die Trainingsknoten
                    selbst verteilen sich (ueber fold_je_stunde) auf
                    n_folds-1 der cv.n_folds Folds, weil sie ja gerade die
                    Stunden AUSSERHALB von --fold sind. Innerhalb dieser
                    Teilmenge wird zyklisch pro Fold ein Modell auf den
                    jeweils anderen Folds trainiert und auf dem
                    ausgelassenen vorhergesagt - jeder Trainingsknoten
                    bekommt so eine Vorhersage von einem Modell, das ihn nie
                    gesehen hat. Das eval-Modell selbst (fuer die
                    Boosting-Baseline und fuer die Basisvorhersage an den
                    Eval-Knoten) bleibt auf ALLEN Trainingsdaten gefittet -
                    das ist bereits out-of-fold bezueglich der Eval-Stunden,
                    weil die per Konstruktion in --fold liegen.

                PFLICHTPRUEFUNG (siehe Bericht des aufrufenden Skripts):
                beim fruehen Monatssplit gab es zwischen Trainings- und
                Validierungsknoten strukturell fast keine Kanten (gemessen:
                exakt 0 bei L=1 und L=6) - CORRECT transportierte also
                nichts. Mit (Station, Tag)-Folds sollte das funktionieren,
                weil ein raeumlicher Nachbar zur selben Stunde mit
                Wahrscheinlichkeit (n_folds-1)/n_folds in einem anderen Fold
                liegt. Dieses Skript zaehlt die Kreuz-Kanten explizit
                (n_kanten_kreuz je Zeile) statt es stillschweigend
                anzunehmen.

R2, RMSE, MAE, Bias=mean(pred-obs), n, n_eindeutig, plus zusaetzlich

    skill_era5 = 1 - RMSE_verfahren / RMSE_era5_roh

berechnet auf EXAKT denselben bewerteten Positionen wie das Verfahren selbst
(nicht gegen einen global gemittelten ERA5-RMSE - sonst vergleicht man zwei
verschiedene Stichproben). skill_era5 == 0 heisst "genauso gut wie ERA5
unkorrigiert uebernehmen", > 0 die relative RMSE-Reduktion gegenueber ERA5,
< 0 schlechter als nichts zu tun. Fuer die Zeile era5_roh ist er per
Konstruktion exakt 0 - das ist die eingebaute Selbstkontrolle, dass die
Rechnung stimmt.

n_eindeutig ist die Anzahl verschiedener (Station, Stunde)-Paare in der
bewerteten Menge. n selbst zaehlt jede Fensterposition einzeln - bei grossem
L maskieren mehrere ueberlappende Fenster dieselbe Zielstunde mehrfach
(gemessen: 68 % Doppelzaehlung bei L=24 in einer frueheren Version). Beide
Zahlen werden gefuehrt, damit n nicht faelschlich als Stichprobenumfang
gelesen wird.

Wo eine Baseline auf einer Teilmenge nicht rechenbar ist (Interpolation ohne
beidseitigen Kontext, Kennlinie ohne genug Trainingspunkte), wird die Anzahl
der ausgeschlossenen Positionen explizit mitgefuehrt statt stillschweigend
verworfen.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from pyproj import Geod
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from solar_bc.config import load_config  # noqa: E402
from solar_bc.windows import (CAMS_FEATURES, FensterDatensatz,  # noqa: E402
                              NACHBAR_FEATURES, eval_strata_stunden,
                              quellen_aus_config, station_ids)

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
_GEOD = Geod(ellps="WGS84")

ZIELE = ("ghi", "dhi")
# FESTE_LUECKEN kam bis 2026-08-19 hartcodiert, waehrend alles andere auf
# gaps.eval_strata_hours misst (docs/auftrag_runde4.md K5) - dadurch waren
# die Tabellen dieses Skripts nicht spaltenweise mit den anderen dreien
# vergleichbar. Jetzt in main() aus eval_strata_stunden(cfg) gebaut, PLUS
# das Stratum "voll", wie in den anderen Skripten.


# ---------------------------------------------------------------- Metriken --

def r2(o, p):
    o, p = np.asarray(o, float), np.asarray(p, float)
    ss_res = ((o - p) ** 2).sum()
    ss_tot = ((o - o.mean()) ** 2).sum()
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def _rmse_skill(o, p, referenz):
    """Ein Aufruf je Referenz - siehe metriken(). Kein Formel-Duplikat: die
    Rechnung steht genau einmal hier, metriken() ruft sie zweimal auf."""
    rmse_p = float(np.sqrt(((o - p) ** 2).mean()))
    rmse_ref = float(np.sqrt(((o - referenz) ** 2).mean()))
    skill = float(1 - rmse_p / rmse_ref) if rmse_ref > 0 else float("nan")
    return rmse_ref, skill


def metriken(o, p, era5, cams, si, t_glob, n_ausgeschlossen=0):
    """era5/cams : BEIDE Referenzen auf EXAKT denselben Positionen wie o/p -
    sonst vergleicht skill_* zwei verschiedene Stichproben und ist wertlos
    (siehe Modul-Docstring). Berichtet werden beide getrennt
    (docs/auftrag_runde2.md Abschnitt 0.3: CAMS ist die Messlatte fuers
    Abstract, ERA5 die Anbindung an die bisherigen Experimente). Fuer die
    Zeile era5_roh ist era5 == p (skill_era5 exakt 0), fuer cams_roh
    entsprechend cams == p (skill_cams exakt 0) - die eingebaute
    Selbstkontrolle.

    si/t_glob: (Station, Fensterstart+Position) je bewerteter Position -
    daraus n_eindeutig, die Anzahl verschiedener (Station, Stunde)-Paare.
    """
    o, p = np.asarray(o, float), np.asarray(p, float)
    era5, cams = np.asarray(era5, float), np.asarray(cams, float)
    rmse_era5, skill_era5 = _rmse_skill(o, p, era5)
    rmse_cams, skill_cams = _rmse_skill(o, p, cams)
    n_eindeutig = len(set(zip(np.asarray(si).tolist(), np.asarray(t_glob).tolist())))
    return {
        "r2": r2(o, p),
        "rmse": float(np.sqrt(((o - p) ** 2).mean())),
        "mae": float(np.abs(o - p).mean()),
        "bias": float((p - o).mean()),
        "rmse_era5": rmse_era5,
        "skill_era5": skill_era5,
        "rmse_cams": rmse_cams,
        "skill_cams": skill_cams,
        "n": int(len(o)),
        "n_eindeutig": n_eindeutig,
        "n_ausgeschlossen": int(n_ausgeschlossen),
    }


# ------------------------------------------------------- Fenster-Sampling --

def sample_windows(ds: FensterDatensatz, L: int | None):
    """Iteriert ALLE Fenster des Datensatzes (wie der DataLoader in
    exp_tft_ablation.py::lauf() - dort ohne Shuffle bei der Bewertung, hier
    ohnehin ein reiner Python-Loop). Der Zufall haengt am Fensterindex
    (windows.py Punkt 1), deshalb reicht das Setzen von feste_luecke, ohne
    einen eigenen Generator zu fuehren - ds[i] ist deterministisch.

    L=None  -> natuerliche Lueckenlaengenverteilung (Training, wie das TFT
               sie beim Training auch sieht)
    L=int   -> feste Luecke (Bewertung, geschichtet)
    """
    ds.feste_luecke = L
    rows = []
    for i in range(len(ds)):
        si, t0 = ds.starts[i]
        x, y, mk, _rk, _si_t, _L_t, referenz_cams, referenz_era5 = ds[i]
        rows.append({
            "si": si, "t0": t0,
            "x": x.numpy(), "y": y.numpy(), "mk": mk.numpy().astype(bool),
            # (T, 2) [GHI, DHI] - benannte Groessen aus dem Datensatz, KEIN
            # positionaler Zugriff auf ds.X mehr (docs/auftrag_runde2.md R3).
            "referenz_cams": referenz_cams.numpy(),
            "referenz_era5": referenz_era5.numpy(),
            # rohe (unstandardisierte) Merkmalszeile fuer den vollen
            # Kanalsatz (kennlinie_*_multi, docs/auftrag_runde4.md E1) -
            # dieselbe Groesse, die auch build_station_funcs_multi beim
            # Fitten liest (ds.X[si], ebenfalls roh).
            "x_roh": ds.X[si][t0:t0 + ds.T],
        })
    ds.feste_luecke = None
    return rows


def context_features(sichtbar, obs_std, era5_raw, T, obs_mu, obs_sd):
    """Luecken-relative Merkmale je Position im Fenster - das Fenster ist
    exakt das, was TFTImputer auch sieht (bidirektionale Attention ueber
    T=window_len), also der faire Vergleich "mit demselben Kontext".

    Rueckgabe je Position t in [0,T): (ov, dv, rv, on, dn, rn, interp)
        ov/on   letzter/erster sichtbarer Messwert vor/nach t (destandard.)
        dv/dn   Abstand in SCHRITTEN (T zaehlt Schritte, nicht zwingend
                Stunden - Doku sagte bis 2026-08-19 faelschlich "Stunden",
                docs/auftrag_runde3.md A8)
        rv/rn   Verhaeltnis Messung/ERA5 dort (lokaler Bias)
        interp  linear interpoliert; nur eine Seite -> diese; keine -> NaN
    """
    idx_arr = np.arange(T)
    last_idx = np.maximum.accumulate(np.where(sichtbar, idx_arr, -1))
    rev = np.where(sichtbar, idx_arr, T)
    next_idx = np.minimum.accumulate(rev[::-1])[::-1]

    obs_real = obs_std * obs_sd + obs_mu
    has_v, has_n = last_idx >= 0, next_idx < T
    j, k = np.clip(last_idx, 0, T - 1), np.clip(next_idx, 0, T - 1)

    ov = np.where(has_v, obs_real[j], np.nan)
    on = np.where(has_n, obs_real[k], np.nan)
    dv = np.where(has_v, (idx_arr - j).astype(float), np.nan)
    dn = np.where(has_n, (k - idx_arr).astype(float), np.nan)
    era5_v, era5_n = era5_raw[j], era5_raw[k]
    rv = np.where(has_v & (era5_v > 10), ov / np.maximum(era5_v, 1e-6), np.nan)
    rn = np.where(has_n & (era5_n > 10), on / np.maximum(era5_n, 1e-6), np.nan)

    w = np.where(has_v & has_n, dv / np.maximum(dv + dn, 1e-9), np.nan)
    interp = np.where(has_v & has_n, ov + w * (on - ov),
                       np.where(has_v, ov, np.where(has_n, on, np.nan)))
    return ov, dv, rv, on, dn, rn, interp


def interp_kt(sichtbar, obs_real, huelle, T, min_huelle=20.0, kt_max=1.5):
    """Lineare Interpolation im Clearness-Index Kt = Messung / TOA.

    Denhard et al. (2022), unsere Referenz fuer den Stand der Praxis,
    interpolieren NICHT die rohe Strahlung, sondern den Clearness-Index und
    multiplizieren mit der Huellkurve zurueck. Die rohe Variante (interp in
    context_features) scheitert an jeder Luecke ueber Sonnenauf-/-untergang
    oder Mittag schon am deterministischen Tagesgang - ein Teil ihres
    Kollapses ist also Artefakt der interpolierten Groesse, nicht Versagen
    des Prinzips (Renewables_Imputation/docs/review_2026-09.md 2.1). Beide
    Varianten werden berichtet; die Kt-Variante ist der faire Gegner.

    Die Huelle ist bewusst die TOA-Strahlung (cams_toa), NICHT McClear: die
    Baseline soll in der Kategorie "Messung + Astronomie, ohne exogene
    Information" bleiben, in der auch Denhard arbeitet. Mit McClear waere
    sie eine andere Verfahrensklasse (Clear-Sky-Modell als Zusatzwissen).

    Anker sind die naechsten Positionen, die sichtbar UND Tag sind
    (huelle > min_huelle) - naechtliche Nullen taugen fuer Kt nicht als
    Stuetzstelle. kt_max = 1.5 faengt Anker bei tiefer Sonne ab
    (Wolkenrand-Ueberhoehung), ohne normale Werte zu beruehren. DHI laeuft
    ueber dieselbe Huelle (kd = DHI/TOA), parallel konstruiert.
    """
    idx_arr = np.arange(T)
    tag = sichtbar & (huelle > min_huelle)
    last_idx = np.maximum.accumulate(np.where(tag, idx_arr, -1))
    rev = np.where(tag, idx_arr, T)
    next_idx = np.minimum.accumulate(rev[::-1])[::-1]
    has_v, has_n = last_idx >= 0, next_idx < T
    j, k = np.clip(last_idx, 0, T - 1), np.clip(next_idx, 0, T - 1)
    kt_v = np.where(has_v, np.clip(obs_real[j] / np.maximum(huelle[j], 1e-6),
                                   0.0, kt_max), np.nan)
    kt_n = np.where(has_n, np.clip(obs_real[k] / np.maximum(huelle[k], 1e-6),
                                   0.0, kt_max), np.nan)
    dv = (idx_arr - j).astype(float)
    dn = (k - idx_arr).astype(float)
    w = np.where(has_v & has_n, dv / np.maximum(dv + dn, 1e-9), np.nan)
    kt = np.where(has_v & has_n, kt_v + w * (kt_n - kt_v),
                  np.where(has_v, kt_v, np.where(has_n, kt_n, np.nan)))
    return kt * huelle


def flatten_positions(ds, rows, grenze, need_context=False,
                      era5_idx=None, cams_idx=None):
    """Fenster -> flache Arrays je Zielgroesse, ueber alle maskierten
    (=bewerteten) Positionen.

    x-Spaltenlayout ab `grenze` (siehe windows.py FensterDatensatz.__getitem__):
        [grenze : grenze+2]    Messkanal GHI, DHI (standardisiert, 0 wo
                                unsichtbar)
        [grenze+2 : grenze+4]  Sichtbarkeitsmaske GHI, DHI (0/1)
        [grenze+4 : ]          Nachbarstationen: je (Wert, Verfuegbarkeit)

    ERA5 bleibt die Kovariate, gegen die kennlinie/boosting den lokalen Bias
    (rv/rn) bilden und auf der era5_roh faehrt - unveraendertes Design dieses
    Skripts. NEU (docs/auftrag_runde2.md R3): beide Referenzen kommen
    BENANNT aus dem Datensatz-Rueckgabewert (row["referenz_era5"]/
    ["referenz_cams"], je (T, 2) [GHI, DHI]), NICHT mehr durch positionalen
    Zugriff auf ds.X rekonstruiert. Die alte Rekonstruktion
    (`era5_bhi = ds.X[si][t0:t0+T, 1]`) nahm an, Spalte 1 von X sei immer
    ERA5-bhi des naechsten Gitterpunkts - das gilt seit quellen="cams"/"beide"
    nicht mehr und war derselbe Fehler wie der DHI-Referenzfehler vom
    2026-08-17 in windows.py, nur hierher verschoben (Review-Befund).
    """
    T = rows[0]["x"].shape[0] if rows else 0
    n_t = len(ZIELE)
    # Alle drei Blockgrenzen ueber den NAMEN gefunden, nicht ueber
    # Zaehlarithmetik ab `grenze` (docs/auftrag_runde4.md K4 - A5 gilt
    # streng, auch innerhalb des angehaengten Kanalblocks).
    sichtbar_start = ds.spalten_namen.index("eigen_ghi_sichtbar")
    neighbour_start = (ds.spalten_namen.index("nachbar0_wert")
                       if ds.next_n_stations > 0 else len(ds.spalten_namen))
    assert sichtbar_start == grenze + n_t, "eigen_*_sichtbar nicht direkt nach eigen_*_wert"
    assert neighbour_start == grenze + 2 * n_t, "nachbar0_wert nicht direkt nach eigen_*_sichtbar"
    schluessel = ["si", "t_glob", "y", "era5", "cams", "ov", "dv",
                 "rv", "on", "dn", "rn", "interp", "interp_kt"]
    mit_multi = era5_idx is not None and cams_idx is not None
    if mit_multi:
        schluessel += ["era5_multi", "cams_multi"]
    out = {z: {k: [] for k in schluessel} for z in ZIELE}
    ctx_lists = {z: [] for z in ZIELE}
    n_vars_ctx = None

    # Huellkurve fuer interp_kt: TOA am Stationspunkt, wenn CAMS geladen
    # ist; sonst Rueckfall auf ERA5-Clear-Sky am naechsten Gitterpunkt
    # (Kategorie-Einwand dokumentiert in interp_kt). Ueber den NAMEN
    # gefunden, nie ueber eine Position (R3).
    if "cams_toa" in ds.spalten_namen:
        huelle_idx = ds.spalten_namen.index("cams_toa")
    else:
        huelle_idx = ds.spalten_namen.index("era5_ghi_clear_nn0")
    assert huelle_idx < grenze, "Huellenspalte liegt nicht im X-Block"

    for r in rows:
        si, t0, x, y, mk = r["si"], r["t0"], r["x"], r["y"], r["mk"]
        era5_by_ziel = {"ghi": r["referenz_era5"][:, 0], "dhi": r["referenz_era5"][:, 1]}
        cams_by_ziel = {"ghi": r["referenz_cams"][:, 0], "dhi": r["referenz_cams"][:, 1]}

        sichtbar_all = x[:, sichtbar_start:neighbour_start] > 0.5
        huelle = np.asarray(r["x_roh"][:, huelle_idx], dtype=np.float64)
        val_std_all = x[:, grenze:sichtbar_start]
        if need_context:
            eigen = np.concatenate(
                [x[:, :grenze], x[:, neighbour_start:]], axis=1)
            n_vars_ctx = eigen.shape[1]

        for ti, ziel in enumerate(ZIELE):
            pos = np.flatnonzero(mk[:, ti])
            if len(pos) == 0:
                continue
            ov, dv, rv, on, dn, rn, interp = context_features(
                sichtbar_all[:, ti], val_std_all[:, ti], era5_by_ziel[ziel],
                T, ds.obs_mu[ti], ds.obs_sd[ti])
            o = out[ziel]
            o["si"].append(np.full(len(pos), si))
            o["t_glob"].append(t0 + pos)
            o["y"].append(y[pos, ti])
            o["era5"].append(era5_by_ziel[ziel][pos])
            o["cams"].append(cams_by_ziel[ziel][pos])
            o["ov"].append(ov[pos]); o["dv"].append(dv[pos]); o["rv"].append(rv[pos])
            o["on"].append(on[pos]); o["dn"].append(dn[pos]); o["rn"].append(rn[pos])
            o["interp"].append(interp[pos])
            obs_real_z = (val_std_all[:, ti] * ds.obs_sd[ti] + ds.obs_mu[ti])
            o["interp_kt"].append(interp_kt(
                sichtbar_all[:, ti], obs_real_z, huelle, T)[pos])
            if need_context:
                ctx_lists[ziel].append(eigen[pos])
            if mit_multi:
                # roh (unstandardisiert), fuer kennlinie_*_multi
                # (docs/auftrag_runde4.md E1) - dieselbe Rohquelle wie
                # build_station_funcs_multi beim Fitten.
                o["era5_multi"].append(r["x_roh"][pos][:, era5_idx])
                o["cams_multi"].append(r["x_roh"][pos][:, cams_idx])

    flat = {}
    for ziel in ZIELE:
        f = {k: (np.concatenate(v) if v else np.array([]))
             for k, v in out[ziel].items()}
        f["si"] = f["si"].astype(int)
        f["t_glob"] = f["t_glob"].astype(int)
        if need_context:
            f["ctx"] = (np.concatenate(ctx_lists[ziel]) if ctx_lists[ziel]
                        else np.zeros((0, n_vars_ctx or 0)))
        flat[ziel] = f
    return flat


def boost_matrix(flat):
    msg = np.stack([flat["ov"], flat["dv"], flat["rv"],
                    flat["on"], flat["dn"], flat["rn"]], axis=1)
    return np.hstack([flat["ctx"], msg])


def fold_of(ds, si_arr, t_glob_arr):
    """Fold-Nummer je Position, aus ds.fold_je_t (ueber die VOLLE
    Stationsreihe vorberechnet in FensterDatensatz.__init__). Fuer
    Trainingspositionen liegt das Ergebnis per Konstruktion nie auf
    ds.fold (die Zielmaske schliesst das aus)."""
    out = np.empty(len(si_arr), dtype=int)
    for si in np.unique(si_arr):
        m = si_arr == si
        out[m] = ds.fold_je_t[si][t_glob_arr[m]]
    return out


# ------------------------------------------------------------- Kennlinie --

def fit_kennlinie(era5_tr, obs_tr, n_quant=200, min_punkte=30):
    """Linear (kleinste Quadrate) und Quantile Mapping (n_quant Quantile),
    NUR auf Trainingsdaten gefittet. eq wird streng monoton gemacht (winzige
    Rampe addiert), sonst bricht np.interp bei Quantil-Plateaus (haeufige
    identische ERA5-Werte, z.B. viele Nachtstunden-nahe Randwerte)."""
    m = np.isfinite(era5_tr) & np.isfinite(obs_tr)
    e, o = era5_tr[m], obs_tr[m]
    if len(e) < min_punkte:
        return None
    a, b = np.polyfit(e, o, 1)
    q = np.linspace(0.0, 1.0, n_quant)
    eq = np.quantile(e, q) + np.arange(n_quant) * 1e-9
    eq = np.maximum.accumulate(eq)
    oq = np.quantile(o, q)
    return {
        "linear": (lambda x, a=a, b=b: a * x + b),
        "quantil": (lambda x, eq=eq, oq=oq: np.interp(x, eq, oq)),
        "n": int(len(e)),
    }


def build_station_funcs(ds, fold, ziel_i, referenz):
    """Je Station auf ALLEN Stunden AUSSERHALB von `fold` (nicht nur den
    Stunden in den Sample-Fenstern) - der groesstmoegliche, unverzerrte
    Stuetzpunktumfang fuer die Kennlinie. ds.fold_je_t[si] deckt die volle
    Stationsreihe ab, unabhaengig von den gezogenen Fenstern.

    `referenz`: "era5" oder "cams" - waehlt ds.referenz_era5/ds.referenz_cams,
    beides BENANNTE Groessen (T_gesamt, 2) [GHI, DHI], nicht ds.X[si][:, 0/1]
    (docs/auftrag_runde2.md R3). Seit docs/auftrag_runde3.md Abschnitt 1 wird
    die Kennlinie DREIMAL gefahren (ERA5, CAMS, beide zugleich - siehe
    build_station_funcs_beide) - die CAMS-Messlatte allein macht "die
    Kennlinie" sonst irrefuehrend, weil sie weiterhin nur gegen ERA5 fitten
    wuerde. Kleiner Nebeneffekt bei referenz="era5": referenz_era5 clippt DHI
    auf max(ghi-bhi, 0) (windows.py _referenz_aus_frame), die sehr alte
    Rechnung (vor Runde 2) tat das nicht - physikalisch korrekter, im Sinne
    der uebrigen Referenzstellen im Projekt."""
    quelle_arr = ds.referenz_era5 if referenz == "era5" else ds.referenz_cams
    funcs, n_train = {}, {}
    for si in range(len(ds.stationen)):
        obs = ds.obs[si][:, ziel_i]
        x = quelle_arr[si][:, ziel_i]
        g = (ds.gueltig[si][:, ziel_i] & np.isfinite(obs)
             & (ds.fold_je_t[si] != fold))
        funcs[si] = fit_kennlinie(x[g], obs[g])
        n_train[si] = int(g.sum())
    return funcs, n_train


def apply_kennlinie(flat, funcs, kind, referenz):
    p = np.full(len(flat["y"]), np.nan)
    for si, f in funcs.items():
        if f is None:
            continue
        m = flat["si"] == si
        if m.any():
            p[m] = f[kind](flat[referenz][m])
    return p


def build_station_funcs_beide(ds, fold, ziel_i, min_punkte=30):
    """Stationsweise lineare Regression auf ZWEI Praediktoren (ERA5 UND
    CAMS) zugleich - docs/auftrag_runde3.md Abschnitt 1, der eigentliche
    Punkt dieser Runde: beantwortet "traegt ERA5 neben CAMS noch etwas
    Unabhaengiges bei", indem CAMS mit im Modell steht und ERA5 nur noch
    zaehlt, wenn es UEBER CAMS hinaus erklaert. NUR linear - Quantilabbildung
    verallgemeinert sich nicht auf zwei Eingaben, kein Ersatz erfunden
    (Auftrag, ausdruecklich). Kleinste Quadrate ueber [era5, cams, 1]."""
    funcs, n_train = {}, {}
    for si in range(len(ds.stationen)):
        obs = ds.obs[si][:, ziel_i]
        era5 = ds.referenz_era5[si][:, ziel_i]
        cams = ds.referenz_cams[si][:, ziel_i]
        g = (ds.gueltig[si][:, ziel_i] & np.isfinite(obs)
             & (ds.fold_je_t[si] != fold))
        e, c, o = era5[g], cams[g], obs[g]
        gut = np.isfinite(e) & np.isfinite(c) & np.isfinite(o)
        e, c, o = e[gut], c[gut], o[gut]
        if len(e) < min_punkte:
            funcs[si] = None
            n_train[si] = int(gut.sum())
            continue
        A = np.column_stack([e, c, np.ones_like(e)])
        (a, b, c0), *_ = np.linalg.lstsq(A, o, rcond=None)
        funcs[si] = (lambda era5, cams, a=a, b=b, c0=c0:
                    a * era5 + b * cams + c0)
        n_train[si] = int(len(e))
    return funcs, n_train


def apply_kennlinie_beide(flat, funcs):
    p = np.full(len(flat["y"]), np.nan)
    for si, f in funcs.items():
        if f is None:
            continue
        m = flat["si"] == si
        if m.any():
            p[m] = f(flat["era5"][m], flat["cams"][m])
    return p


def build_station_funcs_multi(ds, fold, ziel_i, cams_idx, min_punkte=30):
    """kennlinie_cams_multi (docs/auftrag_runde4.md E1): stationsweise
    lineare Regression auf ALLE ZEHN CAMS-Kanaele, ohne ERA5 - die ehrliche
    Vergleichsgroesse fuer kennlinie_beide_multi. Ohne sie behauptet die
    Tabelle einen ERA5-Beitrag, der zur Haelfte eine Clear-Sky- und
    Geometrienormierung ist, die CAMS selbst mitliefert (Runde-3-Review).
    `cams_idx`: Spaltenindizes von CAMS_FEATURES in ds.X, ueber
    ds.spalten_namen.index(...) bestimmt (Aufrufer)."""
    funcs, n_train = {}, {}
    for si in range(len(ds.stationen)):
        obs = ds.obs[si][:, ziel_i]
        cams = ds.X[si][:, cams_idx]
        g = (ds.gueltig[si][:, ziel_i] & np.isfinite(obs)
             & (ds.fold_je_t[si] != fold))
        c, o = cams[g], obs[g]
        gut = np.all(np.isfinite(c), axis=1) & np.isfinite(o)
        c, o = c[gut], o[gut]
        if len(o) < min_punkte:
            funcs[si] = None
            n_train[si] = int(gut.sum())
            continue
        A = np.column_stack([c, np.ones(len(o))])
        coef, *_ = np.linalg.lstsq(A, o, rcond=None)
        funcs[si] = (lambda cams, coef=coef: cams @ coef[:-1] + coef[-1])
        n_train[si] = int(len(o))
    return funcs, n_train


def apply_kennlinie_multi(flat, funcs, spalte):
    p = np.full(len(flat["y"]), np.nan)
    for si, f in funcs.items():
        if f is None:
            continue
        m = flat["si"] == si
        if m.any():
            p[m] = f(flat[spalte][m])
    return p


def build_station_funcs_beide_multi(ds, fold, ziel_i, era5_idx, cams_idx,
                                    min_punkte=30):
    """kennlinie_beide_multi (docs/auftrag_runde4.md E1): alle zehn
    CAMS-Kanaele UND der volle ERA5-Nachbarschaftssatz am naechsten
    Gitterpunkt (acht Kanaele, NACHBAR_FEATURES) zugleich. Erst der
    Vergleich cams_multi gegen beide_multi beziffert den marginalen
    ERA5-Beitrag sauber - kennlinie_beide_linear (ein CAMS-Kanal) ueberschaetzt
    ihn, weil die fehlenden neun CAMS-Kanaele dort faelschlich als
    ERA5-Beitrag erscheinen."""
    funcs, n_train = {}, {}
    for si in range(len(ds.stationen)):
        obs = ds.obs[si][:, ziel_i]
        era5 = ds.X[si][:, era5_idx]
        cams = ds.X[si][:, cams_idx]
        g = (ds.gueltig[si][:, ziel_i] & np.isfinite(obs)
             & (ds.fold_je_t[si] != fold))
        e, c, o = era5[g], cams[g], obs[g]
        gut = (np.all(np.isfinite(e), axis=1) & np.all(np.isfinite(c), axis=1)
              & np.isfinite(o))
        e, c, o = e[gut], c[gut], o[gut]
        if len(o) < min_punkte:
            funcs[si] = None
            n_train[si] = int(gut.sum())
            continue
        A = np.column_stack([e, c, np.ones(len(o))])
        coef, *_ = np.linalg.lstsq(A, o, rcond=None)
        n_e = e.shape[1]
        funcs[si] = (lambda era5, cams, coef=coef, n_e=n_e:
                    era5 @ coef[:n_e] + cams @ coef[n_e:-1] + coef[-1])
        n_train[si] = int(len(o))
    return funcs, n_train


def apply_kennlinie_beide_multi(flat, funcs):
    p = np.full(len(flat["y"]), np.nan)
    for si, f in funcs.items():
        if f is None:
            continue
        m = flat["si"] == si
        if m.any():
            p[m] = f(flat["era5_multi"][m], flat["cams_multi"][m])
    return p


# ------------------------------------------------- Correct-and-Smooth-Graph --

def geod_dist_km(lat1, lon1, lat2, lon2):
    """lat1/lon1 Skalar, lat2/lon2 (n,) - pyproj verlangt gleiche
    Arraylaenge (wie solar_bc/grid.py), deshalb Skalar zuerst broadcasten."""
    lat2, lon2 = np.atleast_1d(lat2), np.atleast_1d(lon2)
    _, _, d = _GEOD.inv(np.full(len(lon2), lon1), np.full(len(lat2), lat1),
                        lon2, lat2)
    return d / 1000.0


def build_graph(t_glob, si_arr, coords, max_km, max_h, max_nodes=500000):
    """Knoten = (Station, Stunde). Kante zwischen zwei Knoten, wenn
    geodaetische Stationsdistanz <= max_km UND zeitlicher Abstand <= max_h
    (Betancourt et al. 2023). Gewicht linear zerfallend in beiden Groessen,
    0 ausserhalb der Schwellen -> das SIND die Schwellen.

    Defaults (siehe CLI und Modul-Docstring): 100 km / +/-1 h, gemessen statt
    geraten - 50 km/6 h liess ein Drittel der Stationen isoliert und
    zerstoerte per +/-6h-Glaettung den Tagesgang.

    t_glob ist eine Ganzzahl-Fensterposition (Stunden seit Stationsbeginn);
    da alle Stationsdateien denselben durchgehenden Stundenindex tragen
    (2023-07-24 -> 2026-07-31, nachgemessen ueber die processed-Dateien),
    entspricht eine Differenz in t_glob direkt einer Differenz in Stunden -
    ein gemeinsamer Zeitindex muss dafuer nicht extra geladen werden.

    Vereinfachung: der Graph wird nur ueber die Knoten gebaut, die dieses
    Skript ohnehin schon gezogen hat (Trainings- plus Eval-Fensterpositionen
    fuer ein festes L), nicht ueber alle Stationen x volle Zeitreihe.

    Stationspaare ausserhalb max_km werden VOR der Knotensuche verworfen
    (kleine Stationsanzahl -> billig), die Zeitsuche je verbleibendem Paar
    ueber sortierte Zeiten per two-pointer/searchsorted - O(n log n) statt
    O(n^2) ueber alle Knotenpaare.

    Sicherheitsnetz: bei mehr als max_nodes Knoten wird zufaellig (aber
    reproduzierbar) auf max_nodes herunter-gesamplet und die Anzahl der
    verworfenen Knoten zurueckgegeben - lieber langsamer/kleiner als
    stillschweigend haengend.

    Rueckgabe: S (zeilennormierte Uebergangsmatrix), W (rohe, ungewichtete
    Adjazenz - fuer die Kantenpruefung zwischen bekannt/unbekannt), grad
    (Knotengrad aus W), keep_idx (Index in die ORIGINALEN Arrays, falls
    heruntergesamplet wurde), verworfen (Anzahl verworfener Knoten).
    """
    n = len(t_glob)
    verworfen = 0
    keep_idx = np.arange(n)
    if n > max_nodes:
        rng = np.random.default_rng(0)
        keep_idx = np.sort(rng.choice(n, max_nodes, replace=False))
        verworfen = n - max_nodes
        t_glob, si_arr = t_glob[keep_idx], si_arr[keep_idx]
        n = max_nodes

    stationen = sorted(set(si_arr.tolist()))
    lat = np.array([coords[s][0] for s in stationen])
    lon = np.array([coords[s][1] for s in stationen])
    n_st = len(stationen)
    dist_st = np.zeros((n_st, n_st))
    for a in range(n_st):
        dist_st[a] = geod_dist_km(lat[a], lon[a], lat, lon)

    by_station = {}
    for s in stationen:
        ids = np.flatnonzero(si_arr == s)
        order = np.argsort(t_glob[ids])
        by_station[s] = ids[order]

    rows, cols, vals = [], [], []
    for a in range(n_st):
        for b in range(n_st):
            if dist_st[a, b] > max_km:
                continue
            sa, sb = stationen[a], stationen[b]
            ia, ib = by_station[sa], by_station[sb]
            if len(ia) == 0 or len(ib) == 0:
                continue
            tb = t_glob[ib]
            d_km = dist_st[a, b]
            for gi in ia:
                ti = t_glob[gi]
                lo = np.searchsorted(tb, ti - max_h, side="left")
                hi = np.searchsorted(tb, ti + max_h, side="right")
                if hi <= lo:
                    continue
                js = ib[lo:hi]
                dt = np.abs(tb[lo:hi] - ti)
                if sa == sb:
                    keep = js != gi
                    js, dt = js[keep], dt[keep]
                    if len(js) == 0:
                        continue
                w = (np.clip(1 - d_km / max_km, 0, None)
                     * np.clip(1 - dt / max_h, 0, None))
                keep = w > 0
                if not keep.any():
                    continue
                rows.append(np.full(keep.sum(), gi))
                cols.append(js[keep])
                vals.append(w[keep])

    if rows:
        W = sp.coo_matrix((np.concatenate(vals),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, n)).tocsr()
    else:
        W = sp.csr_matrix((n, n))

    grad = np.asarray(W.sum(axis=1)).ravel()
    row_sum = grad.copy()
    row_sum[row_sum == 0] = 1.0
    S = sp.diags(1.0 / row_sum) @ W
    return S, W, grad, keep_idx, verworfen


def propagate(F0, S, alpha, grad, n_iter, clamp_mask=None):
    """Iteriertes gewichtetes Mitteln mit Daempfung, nach Zhou et al. (2004)
    "Learning with Local and Global Consistency": F <- alpha*S@F + (1-alpha)*F0.

    Design-Entscheidung: Knoten OHNE Nachbarn (grad==0) wuerden unter dieser
    Formel bei jeder Iteration auf (1-alpha)*F0 schrumpfen, statt bei F0 zu
    bleiben - fuer einen isolierten Knoten waere das eine willkuerliche
    Verzerrung Richtung 0. Deshalb bekommen isolierte Knoten alpha=0 (pro
    Knoten, nicht global): sie bleiben exakt bei ihrem Startwert F0.

    clamp_mask: Knoten, deren F0 in JEDER Iteration hart zurueckgesetzt wird
    (CORRECT-Semantik: der wahre Fehler an bekannten Knoten aendert sich
    nicht, er wird nur nach aussen propagiert). Ohne clamp_mask (SMOOTH):
    weiche Variante, alle Knoten duerfen sich zum Nachbarschaftsmittel hin
    bewegen.
    """
    alpha_vec = np.where(grad > 0, alpha, 0.0)
    F = F0.copy()
    for _ in range(n_iter):
        F = alpha_vec * (S @ F) + (1 - alpha_vec) * F0
        if clamp_mask is not None:
            F[clamp_mask] = F0[clamp_mask]
    return F


def fit_boosting_oof(X_tr, y_tr, fold_tr, seed):
    """Out-of-fold-Vorhersage je Trainingsknoten (Korrektur (c), siehe
    Modul-Docstring): Trainingspositionen verteilen sich per Konstruktion auf
    n_folds-1 Folds (alles ausser dem Eval-Fold). Zyklisch wird pro
    verbleibendem Fold ein Modell auf den JEWEILS ANDEREN dieser Folds
    trainiert und auf dem ausgelassenen vorhergesagt, sodass jeder
    Trainingsknoten eine Vorhersage von einem Modell bekommt, das ihn nie
    gesehen hat. In-Sample-Residuen waeren hier systematisch zu klein und
    haetten das propagierte Fehlerfeld gedaempft."""
    oof = np.full(len(y_tr), np.nan)
    for f in np.unique(fold_tr):
        te = fold_tr == f
        tr2 = ~te
        if te.sum() == 0 or tr2.sum() < 30:
            continue
        m = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.08, early_stopping=True,
            random_state=seed)
        m.fit(X_tr[tr2], y_tr[tr2])
        oof[te] = m.predict(X_tr[te])
    fehlend = int(np.isnan(oof).sum())
    if fehlend:
        # Verbleibende NaN (zu kleiner Restfold) auf den Zielmittelwert -
        # neutral, betrifft im Test nur vereinzelte Randfaelle.
        oof[np.isnan(oof)] = np.nanmean(y_tr)
    return oof, fehlend


# ------------------------------------------------------------------- Main --

def _station_koordinaten(cfg, stationen):
    st = pd.read_csv(cfg["paths"]["stations_list"])
    st["Stations_id"] = st["Stations_id"].astype(str).str.zfill(5)
    st = st.drop_duplicates(subset=["Stations_id"]).set_index("Stations_id")
    return {si: (float(st.loc[sid, "geoBreite"]), float(st.loc[sid, "geoLaenge"]))
            for si, sid in enumerate(stationen)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--n-stations", type=int, default=20)
    ap.add_argument("--fenster-pro-station", type=int, default=3000)
    ap.add_argument("--k", type=int, default=None,
                    help="Gitterpunkt-Nachbarschaft; Default cfg grid.next_n_grid_points")
    ap.add_argument("--next-n-stations", type=int, default=None,
                    help="Nachbarstationen als Kanaele; Default cfg grid.next_n_stations")
    ap.add_argument("--fold", type=int, default=0,
                    help="Eval-Fold ueber (Station, Tag)-Zellen; 0..cv.n_folds-1")
    ap.add_argument("--cs-max-km", type=float, default=100.0,
                    help="correct_and_smooth: Kantenschwelle geodaetische Distanz "
                         "(gemessen: Median-Naechster-Nachbar 45.6 km, 33/93 "
                         "Stationen ohne Nachbarn unter 50 km)")
    ap.add_argument("--cs-max-h", type=float, default=1.0,
                    help="correct_and_smooth: Kantenschwelle zeitlicher Abstand "
                         "(gemessen: +/-6h zerstoerte den Tagesgang, Std. der "
                         "SMOOTH-Vorhersage 219->160 gegen 232 in der Messung; "
                         "mit +/-1h verschwand der Schaden)")
    ap.add_argument("--cs-alpha", type=float, default=0.8,
                    help="correct_and_smooth: Daempfungsfaktor")
    ap.add_argument("--cs-iter", type=int, default=50,
                    help="correct_and_smooth: feste Anzahl Propagationsschritte")
    ap.add_argument("--cs-max-nodes", type=int, default=500000,
                    help="correct_and_smooth: Sicherheitsnetz gegen einen zu "
                         "grossen Graphen (Downsampling statt Haengen)")
    ap.add_argument("--out", required=True,
                    help="Zieldatei fuer die Ergebnis-CSV. PFLICHT, kein "
                         "Default mehr (docs/auftrag_runde3.md A7) - der "
                         "alte Default results/baselines.csv war eine tabu "
                         "Datei, die ein Lauf ohne --out stillschweigend "
                         "ueberschrieben haette.")
    ap.add_argument("--exclude", default="",
                    help="kommagetrennte Stations-IDs, die trotz "
                         "Kandidatenstatus NICHT geladen werden - fuer "
                         "Stationen mit einem bekannten, ungeklaerten "
                         "Datenproblem (siehe Abschlussbericht Runde 4: "
                         "06163/06197/07370 haben CAMS-Dateien, die nicht "
                         "den vollen Modellzeitraum abdecken, ungleich den "
                         "8 Stationen aus docs/auftrag_runde3.md A2, die "
                         "GAR KEINE Messwerte haben).")
    args = ap.parse_args()

    # load_config und NICHT yaml.safe_load - der Loader normalisiert
    # period.start/end (end ist ein Kalendertag, +23h). Siehe CLAUDE.md.
    cfg = load_config(args.config)
    cfg["_basis"] = os.path.dirname(os.path.abspath(args.config))
    out = args.out
    seed = cfg["cv"]["seed"]
    n_folds = cfg["cv"]["n_folds"]
    k = args.k if args.k is not None else cfg["grid"]["next_n_grid_points"]
    nst = (args.next_n_stations if args.next_n_stations is not None
           else cfg["grid"]["next_n_stations"])
    window_len = cfg["windows"]["window_len_hours"]

    # -------- dieselbe Stationsauswahl wie exp_tft_ablation.py --------
    alle = station_ids(cfg)
    ausschluss = {s.strip().zfill(5) for s in args.exclude.split(",") if s.strip()}
    if ausschluss:
        vorher = len(alle)
        alle = [s for s in alle if s not in ausschluss]
        print(f"Ausgeschlossen ({len(ausschluss)} von {vorher} Kandidaten): "
              f"{sorted(ausschluss)}", flush=True)
    schritt = max(1, len(alle) // args.n_stations)
    ids = alle[::schritt][: args.n_stations]
    print(f"Stationen ({len(ids)}): {ids}", flush=True)
    print(f"Fold {args.fold} von {n_folds}   k={k}   next_n_stations={nst}",
          flush=True)
    _q = quellen_aus_config(cfg)
    if _q != "beide":
        print(f"HINWEIS: features.quellen ist '{_q}', dieses Skript rechnet "
              f"aber bewusst mit 'beide' - die Vergleichstabelle ist ueber "
              f"beide Quellen definiert (siehe Kommentar am Datensatzaufbau).",
              flush=True)

    t0 = time.time()
    ds_tr = FensterDatensatz(
        cfg=cfg, ids=ids, fold=args.fold, modus="train", k=k,
        next_n_stations=nst, window_len=window_len, seed=seed,
        max_fenster_pro_station=args.fenster_pro_station,
        # HIER bewusst FEST "beide", abweichend von den drei anderen
        # Aufrufern (docs/auftrag_tft_quellen.md Aufgabe A verlangt dort den
        # Config-Schluessel).
        #
        # Grund: dieses Skript ist kein Modell, sondern der Erzeuger der
        # Vergleichstabelle, und deren Zeilen sind ueber BEIDE Quellen
        # DEFINIERT - era5_roh, cams_roh, kennlinie_era5_*, kennlinie_cams_*,
        # kennlinie_beide_* und kennlinie_*_multi. Mit features.quellen:
        # cams gibt es keine era5_*-Spalten, und der Aufbau bricht in
        # build_station_funcs_multi mit "era5_ghi_nn0 is not in list" ab
        # (nachgemessen 2026-08-21). Die Tabelle waere ohnehin sinnlos: sie
        # soll ja gerade die Quellen gegeneinander stellen.
        #
        # Der Config-Schluessel steuert das MODELL, nicht die Baseline. Wer
        # eine quellenbeschraenkte Baseline will, braucht andere Zeilen, nicht
        # einen anderen Wert hier. quellen_aus_config wird trotzdem gelesen
        # und gemeldet, damit im Protokoll steht, dass hier abgewichen wird.
        quellen="beide")
    ds_ev = copy.copy(ds_tr)  # flache Kopie: teilt X/obs/gueltig/starts
    ds_ev.modus = "eval"
    print(f"Datensatz: {len(ds_tr)} Fenster, {ds_tr.n_vars} Variablen "
          f"({time.time()-t0:.0f}s)", flush=True)

    # Ueber den NAMEN gefunden, nicht als Breite von ds_tr.X angenommen
    # (docs/auftrag_runde3.md A5).
    grenze = ds_tr.spalten_namen.index("eigen_ghi_wert")
    assert grenze == ds_tr.X[0].shape[1], "spalten_namen/X-Breite auseinander"
    # Spaltenindizes fuer die *_multi-Kennlinien (docs/auftrag_runde4.md E1),
    # ueber den NAMEN, nicht ueber eine angenommene Reihenfolge.
    era5_idx = [ds_tr.spalten_namen.index(f"era5_{c}_nn0") for c in NACHBAR_FEATURES]
    cams_idx = [ds_tr.spalten_namen.index(c) for c in CAMS_FEATURES]
    coords = _station_koordinaten(cfg, ds_tr.stationen)

    # -------- Trainingsdaten: EINMAL, natuerliche Luecke, Ziel = ausserhalb
    #          des Folds (wie das TFT im Training) --------
    t0 = time.time()
    rows_tr = sample_windows(ds_tr, L=None)
    flat_tr = flatten_positions(ds_tr, rows_tr, grenze, need_context=True)
    for z in ZIELE:
        print(f"  Trainingspositionen {z}: {len(flat_tr[z]['y'])}", flush=True)
    print(f"  ({time.time()-t0:.0f}s)", flush=True)

    # -------- Kennlinie: je Station auf allen Stunden ausserhalb des Folds,
    #          DREIMAL - ERA5, CAMS, beide zugleich (docs/auftrag_runde3.md
    #          Abschnitt 1) --------
    kl_funcs_era5, kl_funcs_cams, kl_funcs_beide = {}, {}, {}
    kl_funcs_cams_multi, kl_funcs_beide_multi = {}, {}
    for ti, z in enumerate(ZIELE):
        kl_funcs_era5[z], _ = build_station_funcs(ds_tr, args.fold, ti, "era5")
        kl_funcs_cams[z], _ = build_station_funcs(ds_tr, args.fold, ti, "cams")
        kl_funcs_beide[z], _ = build_station_funcs_beide(ds_tr, args.fold, ti)
        kl_funcs_cams_multi[z], _ = build_station_funcs_multi(
            ds_tr, args.fold, ti, cams_idx)
        kl_funcs_beide_multi[z], _ = build_station_funcs_beide_multi(
            ds_tr, args.fold, ti, era5_idx, cams_idx)
        for label, funcs in (("era5", kl_funcs_era5[z]), ("cams", kl_funcs_cams[z]),
                             ("beide", kl_funcs_beide[z]),
                             ("cams_multi", kl_funcs_cams_multi[z]),
                             ("beide_multi", kl_funcs_beide_multi[z])):
            fehlend = sum(1 for f in funcs.values() if f is None)
            if fehlend:
                print(f"Kennlinie {z}/{label}: {fehlend}/{len(funcs)} Stationen "
                      f"ohne gefittete Funktion (< 30 Trainingspunkte)", flush=True)

    # -------- Boosting: EIN Modell je Zielgroesse auf allen Trainingsdaten,
    #          PLUS out-of-fold-Residuen fuer correct_and_smooth (Korrektur c) --
    boost = {}
    for z in ZIELE:
        X_tr = boost_matrix(flat_tr[z])
        y_tr = flat_tr[z]["y"]
        mod = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.08, early_stopping=True,
            random_state=seed)
        mod.fit(X_tr, y_tr)
        fold_tr = fold_of(ds_tr, flat_tr[z]["si"], flat_tr[z]["t_glob"])
        assert (fold_tr == args.fold).sum() == 0, (
            "Trainingsposition mit Fold == Eval-Fold - Zielmaske in "
            "windows.py sollte das ausschliessen.")
        oof, n_oof_fehlend = fit_boosting_oof(X_tr, y_tr, fold_tr, seed)
        if n_oof_fehlend:
            print(f"Boosting {z}: {n_oof_fehlend} Trainingspositionen ohne "
                  f"out-of-fold-Vorhersage (zu kleiner Restfold) - auf "
                  f"Zielmittelwert gesetzt", flush=True)
        boost[z] = {"mod": mod, "X_tr": X_tr, "y_tr": y_tr,
                    "residual_oof": y_tr - oof,
                    "si_tr": flat_tr[z]["si"], "t_glob_tr": flat_tr[z]["t_glob"]}
        print(f"Boosting {z}: {len(y_tr)} Trainingspositionen, "
              f"{len(np.unique(fold_tr))} Folds fuer OOF-Residuen", flush=True)

    zeilen = []
    # Aus gaps.eval_strata_hours PLUS "voll" (docs/auftrag_runde4.md K5/
    # Abschnitt 3), damit die Tabellen dieses Skripts dieselben Schichten
    # fuehren wie hpo_tft.py/exp_tft_ablation.py/exp_gnn.py.
    strata = [(str(Lh), Lh) for Lh in eval_strata_stunden(cfg)
             if Lh < ds_ev.fenster_stunden]
    strata.append(("voll", ds_ev.fenster_stunden))

    for label, L in strata:
        t_L = time.time()
        rows_ev = sample_windows(ds_ev, L=L)
        flat_ev = flatten_positions(ds_ev, rows_ev, grenze, need_context=True,
                                    era5_idx=era5_idx, cams_idx=cams_idx)

        for z in ZIELE:
            fev = flat_ev[z]
            n_ev = len(fev["y"])
            print(f"\nL={L} {z}: {n_ev} bewertete Eval-Positionen", flush=True)
            if n_ev == 0:
                print("  keine bewertbaren Positionen - uebersprungen", flush=True)
                continue

            # ---- 1) era5_roh ----
            # era5=p (dieselbe Groesse) -> skill_era5 ist per Konstruktion 0.
            m = metriken(fev["y"], fev["era5"], fev["era5"], fev["cams"],
                        fev["si"], fev["t_glob"])
            zeilen.append({"baseline": "era5_roh", "ziel": z, "L": label, **m})

            # ---- 1b) cams_roh ---- CAMS ist seit dem Umbau die Messlatte
            # (docs/auftrag_runde2.md Abschnitt 0.3), analog zu era5_roh.
            m = metriken(fev["y"], fev["cams"], fev["era5"], fev["cams"],
                        fev["si"], fev["t_glob"])
            zeilen.append({"baseline": "cams_roh", "ziel": z, "L": label, **m})

            # ---- 2) interpolation ----
            p = fev["interp"]
            gut = np.isfinite(p)
            m = metriken(fev["y"][gut], p[gut], fev["era5"][gut], fev["cams"][gut],
                        fev["si"][gut], fev["t_glob"][gut],
                        n_ausgeschlossen=int((~gut).sum()))
            zeilen.append({"baseline": "interpolation", "ziel": z, "L": label, **m})

            # ---- 2b) interpolation_kt ----
            # Kt-Interpolation nach Denhard (Begruendung in interp_kt). Die
            # rohe Zeile bleibt fuer die Fussnote im Paper bestehen; die
            # Kt-Zeile ist die, gegen die argumentiert wird.
            p = fev["interp_kt"]
            gut = np.isfinite(p)
            m = metriken(fev["y"][gut], p[gut], fev["era5"][gut],
                        fev["cams"][gut], fev["si"][gut], fev["t_glob"][gut],
                        n_ausgeschlossen=int((~gut).sum()))
            zeilen.append({"baseline": "interpolation_kt", "ziel": z,
                           "L": label, **m})

            # ---- 3) kennlinie: sechs Zeilen -----------------------------
            # (docs/auftrag_runde3.md Abschnitt 1, docs/auftrag_runde4.md E1).
            # kennlinie_cams_multi ist die ehrliche Vergleichsgroesse (alle
            # zehn CAMS-Kanaele, kein ERA5); erst beide_multi minus cams_multi
            # beziffert den marginalen ERA5-Beitrag sauber - kennlinie_beide_
            # linear (nur EIN CAMS-Kanal) ueberschaetzt ihn, weil dort neun
            # fehlende CAMS-Kanaele faelschlich wie ein ERA5-Beitrag aussehen.
            praediktionen = {}
            for quelle, funcs in (("era5", kl_funcs_era5[z]),
                                  ("cams", kl_funcs_cams[z])):
                for kind in ("linear", "quantil"):
                    praediktionen[f"kennlinie_{quelle}_{kind}"] = apply_kennlinie(
                        fev, funcs, kind, quelle)
            praediktionen["kennlinie_beide_linear"] = apply_kennlinie_beide(
                fev, kl_funcs_beide[z])
            praediktionen["kennlinie_cams_multi"] = apply_kennlinie_multi(
                fev, kl_funcs_cams_multi[z], "cams_multi")
            praediktionen["kennlinie_beide_multi"] = apply_kennlinie_beide_multi(
                fev, kl_funcs_beide_multi[z])

            # Gemeinsamer Gueltigkeitsfilter (docs/auftrag_runde4.md K6):
            # faellt an einer Station EIN Fit aus, faellt die Position aus
            # ALLEN sechs Kennlinienzeilen, nicht nur aus der einen - sonst
            # bewerten die Zeilen leise verschiedene Positionsmengen und
            # waeren nicht mehr vergleichbar. Bisher (0 fehlende Fits in allen
            # Testlaeufen) aendert das nichts, ist aber genau die Fehlerklasse,
            # die diesem Projekt schon zweimal passiert ist (windows.py-
            # Referenzfehler, baseline_93.csv-n-Spalte).
            gut_gesamt = np.all(
                [np.isfinite(p) for p in praediktionen.values()], axis=0)
            n_ausgeschlossen_kennlinie = int((~gut_gesamt).sum())
            for name, p in praediktionen.items():
                m = metriken(fev["y"][gut_gesamt], p[gut_gesamt],
                            fev["era5"][gut_gesamt], fev["cams"][gut_gesamt],
                            fev["si"][gut_gesamt], fev["t_glob"][gut_gesamt],
                            n_ausgeschlossen=n_ausgeschlossen_kennlinie)
                zeilen.append({"baseline": name, "ziel": z, "L": label, **m})

            # ---- 4) boosting ----
            X_va = boost_matrix(fev)
            pred_va = boost[z]["mod"].predict(X_va)
            m = metriken(fev["y"], pred_va, fev["era5"], fev["cams"],
                        fev["si"], fev["t_glob"])
            zeilen.append({"baseline": "boosting", "ziel": z, "L": label, **m})

            # ---- 5) correct_and_smooth ----
            y_tr, si_tr, t_glob_tr = (boost[z]["y_tr"], boost[z]["si_tr"],
                                      boost[z]["t_glob_tr"])
            residual_oof = boost[z]["residual_oof"]
            n_tr = len(y_tr)

            t_glob_all = np.concatenate([t_glob_tr, fev["t_glob"]])
            si_all = np.concatenate([si_tr, fev["si"]])
            known_mask = np.zeros(len(t_glob_all), bool)
            known_mask[:n_tr] = True

            S, W, grad, keep_idx, verworfen = build_graph(
                t_glob_all, si_all, coords, args.cs_max_km, args.cs_max_h,
                max_nodes=args.cs_max_nodes)
            known_mask = known_mask[keep_idx]
            n_isoliert_va = int(((grad == 0) & ~known_mask).sum())
            n_kanten_kreuz = int(W[known_mask][:, ~known_mask].nnz)

            tr_kept = keep_idx[keep_idx < n_tr]
            va_kept = keep_idx[keep_idx >= n_tr] - n_tr

            # CORRECT: out-of-fold-Fehler an bekannten Knoten (Korrektur c),
            # hart geklemmt, propagiert zu den unbekannten.
            E0 = np.zeros(len(known_mask))
            E0[known_mask] = residual_oof[tr_kept]
            E_final = propagate(E0, S, args.cs_alpha, grad, args.cs_iter,
                                clamp_mask=known_mask)

            pred_va_kept = pred_va[va_kept]
            y_va_kept = fev["y"][va_kept]
            corrected_va = pred_va_kept + E_final[~known_mask]

            # SMOOTH: Labelpropagation ueber denselben Graphen. Bekannt =
            # wahre Messung, unbekannt = das gerade korrigierte Boosting.
            # Kein Clamping (weich, Zhou et al. 2004).
            Y0 = np.empty(len(known_mask))
            Y0[known_mask] = y_tr[tr_kept]
            Y0[~known_mask] = corrected_va
            Y_final = propagate(Y0, S, args.cs_alpha, grad, args.cs_iter,
                                clamp_mask=None)
            pred_va_cs = Y_final[~known_mask]

            n_va_verworfen = n_ev - len(va_kept)
            m = metriken(y_va_kept, pred_va_cs, fev["era5"][va_kept],
                        fev["cams"][va_kept],
                        fev["si"][va_kept], fev["t_glob"][va_kept],
                        n_ausgeschlossen=n_va_verworfen)
            m["n_isoliert"] = n_isoliert_va
            m["n_kanten_kreuz"] = n_kanten_kreuz
            zeilen.append({"baseline": "correct_and_smooth", "ziel": z, "L": label, **m})
            print(f"  Graph: {len(known_mask)} Knoten, {n_kanten_kreuz} Kanten "
                  f"zwischen bekannten und unbekannten Knoten, {n_isoliert_va} "
                  f"isolierte Eval-Knoten (fallen auf Boosting zurueck), "
                  f"{n_va_verworfen} Eval-Positionen wegen max_nodes "
                  f"ausgeschlossen", flush=True)

        print(f"  ({time.time()-t_L:.0f}s)", flush=True)

    df = pd.DataFrame(zeilen)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\ngeschrieben: {out}")

    strata_labels = [lab for lab, _ in strata]
    for z in ZIELE:
        dz = df[df["ziel"] == z]
        print(f"\n=== {z.upper()} ===")
        print(f"{'Baseline':<22}" + "".join(f"{'L='+lab:>16}" for lab in strata_labels))
        for metrik in ("r2", "rmse", "skill_cams", "skill_era5", "n_eindeutig"):
            print(f"-- {metrik} --")
            for b in dz["baseline"].unique():
                zeile = dz[dz["baseline"] == b].set_index("L")
                print(f"{b:<22}" + "".join(
                    f"{zeile.loc[lab, metrik]:>16.4f}" if lab in zeile.index else f"{'--':>16}"
                    for lab in strata_labels))


if __name__ == "__main__":
    main()
