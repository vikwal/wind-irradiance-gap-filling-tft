#!/usr/bin/env python
"""Abschlusslauf der Wind-Imputation: beste HPO-Konfiguration, drei Falten,
Validierung UND Testset, mit gesicherten Modellen und Vorhersagereihen.

WOZU
----
Die HPO ist am 2026-08-31 beendet worden (wind/docs/status.md: die letzten 19
abgeschlossenen Trials brachten +0.00033 Skill, ein Viertel der
Faltenstreuung). Was fehlt, ist die Auswertung, auf die sich das Paper stuetzt
- und vor allem die ROHEN VORHERSAGEN, damit jede weitere Frage (Jahreszeit,
Windklasse, Hoehenlage, einzelne Stationen) ohne erneutes Training beantwortet
werden kann.

Der Treiber macht deshalb dreierlei:

1. **Training.** Dieselbe Prozedur wie in der HPO - `baue_falten` und
   `trainiere` werden aus `hpo_wind_tft` IMPORTIERT, nicht kopiert. Damit ist
   die Validierungszahl direkt mit dem Trial vergleichbar, aus dem die
   Konfiguration stammt. Weicht sie um mehr als die Faltenstreuung ab, stimmt
   etwas nicht, und der Lauf sagt es.
2. **Bewertung.** Validierung mit `bewerte` (unveraendert), danach dasselbe
   auf `modus="test"`. Das Testset ist die 15-%-Zellmenge aus `cv.test_seed`,
   die weder im Training noch in der Validierung je ein Ziel war
   (wind_bc/windows.py: `ist_test` wird bei train UND eval abgezogen).
3. **Vorhersagereihen.** Je Stratum eine Parquetdatei mit einer Zeile je
   (Station, Stunde).

ZWEI MESSUNGEN, ABSICHTLICH VERSCHIEDEN
---------------------------------------
Die Kennzahlen und die gespeicherten Reihen entstehen auf verschiedenen
Positionsmengen, und das ist kein Versehen:

* **Kennzahlen** wie in der HPO: JEDES Fenster, Luecke mittig. Bei Stratum
  L=24 und Fensterlaenge 48 ist damit dieselbe Stunde in 24 Fenstern Ziel,
  einmal an jeder Position innerhalb der Luecke. Das ist die richtige
  Mittelung ueber Lueckenpositionen - eine Stunde am Lueckenrand ist leichter
  als eine in der Mitte.
* **Reihen** gekachelt: nur Fenster, deren Zielblock auf einem Vielfachen von
  L beginnt. Jede Stunde ist dann hoechstens einmal Ziel, die Luecken liegen
  luecken- und ueberlappungsfrei hintereinander, und `pos_in_luecke` sagt, wo
  in der Luecke die Stunde lag.

Der Grund ist Groesse. Ungekachelt waeren es rund 385 Mio. Zeilen (5.35 Mio.
Fenster x 94 Zielstunden ueber alle Strata x 3 Falten x Anteil im Fold);
gekachelt sind es rund 31 Mio. Die Kennzahlen aus beiden Mengen stehen
nebeneinander in `metriken.json` - weichen sie stark ab, ist das ein Befund
ueber die Lueckenposition und keine Panne.

AUFRUF
------
Auf EINER Karte, alles in einem Zug:

    wind/scripts/final_wind_tft.py --trial best

VERTEILT auf mehrere Karten - so ist es deutlich schneller. Gemessen am
2026-08-31 laeuft der Hauptprozess mit 100 % EINES Kerns bei 33 %
GPU-Auslastung, waehrend die zwoelf DataLoader-Kinder bei je 4 % liegen: der
Engpass ist die Python-Schleife im Hauptprozess, nicht die Karte. Mehrere
GPUs im SELBEN Prozess braechten deshalb nichts - getrennte PROZESSE dagegen
schon, weil jeder seinen eigenen Kern bekommt.

    # 1. trainieren (eine Karte - die drei Falten haengen ueber das
    #    gemeinsame Early Stopping zusammen und lassen sich nicht trennen,
    #    ohne die Prozedur zu aendern)
    ... --phase trainieren --out-dir DIR
    # 2. bewerten: sechs unabhaengige Jobs auf sechs Karten
    CUDA_VISIBLE_DEVICES=k ... --phase auswerten --falte K --modus MODUS
    # 3. einsammeln
    ... --phase zusammenfuehren --out-dir DIR

Gegengeprueft am 2026-08-31: der verteilte Weg liefert BITGLEICH dieselben
Zahlen wie `--phase alles` (Rauchtest mit 10 Stationen, Validierung 0.05648
und Test 0.05335 in beiden Wegen, alle zwoelf Stratum-Skills identisch).

Vorgabeziel ist `paths.hpo_artefakte/final/<zeitstempel>`; der Lauf schreibt
dorthin Modelle, Kennzahlen, Reihen und die Konfiguration, aus der er kam.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import optuna                                                   # noqa: E402
from optuna.trial import FixedTrial                              # noqa: E402

from hpo_wind_tft import (winkelfehler_grad,  # noqa: F401
                          BEWERTUNG_MAX_SPAN, DEFAULT_CONFIG,     # noqa: E402
                          baue_falten, bewerte_falte,
                          falten_zusammenfassen, metriken, modellbauer,
                          straten, trainiere)
from solar_bc.optuna_robust import robustes_storage              # noqa: E402
from wind_bc.config import load_config                           # noqa: E402
from wind_bc.hpo import sample_params, study_name                # noqa: E402
from wind_bc.windows import (bewertung_vereinheitlichen,         # noqa: E402
                             station_ids, stationskoordinaten)


# ---------------------------------------------------------------- Konfig ---

def hole_params(storage, trial_wahl: str):
    """Konfiguration aus der Study holen, samt Herkunftsnachweis.

    Die Study haelt nur die GESUCHTEN Achsen. Die geschlossenen (window_len,
    zielform, statik, lr_schedule, w_stark, w_rekon, era5_merkmale_voll)
    stehen als Konstanten in `wind_bc/hpo.py` und werden hier ueber
    `sample_params(FixedTrial(...))` zurueckgeholt: ein FixedTrial gibt fuer
    jede `suggest_*`-Anfrage den gespeicherten Wert zurueck, und was gar nicht
    gefragt wird, faellt als Konstante genauso an wie im Original.

    Gegengeprueft am 2026-08-31 an Trial 71: die Rekonstruktion ist mit der
    `params.json` des Trialordners in allen 17 Schluesseln identisch. Der
    Ordner wird trotzdem gelesen, WENN er erreichbar ist - auf L1 zeigt
    `/mnt/lambda1/nvme1` auf die dortige eigene NVMe, dort gibt es ihn nicht.
    Stimmen Datei und Rekonstruktion nicht ueberein, bricht der Lauf ab: dann
    haben sich die Konstanten seit dem Trial geaendert.
    """
    st = optuna.load_study(study_name=study_name(), storage=storage)
    if trial_wahl == "best":
        t = st.best_trial
    else:
        nr = int(trial_wahl)
        treffer = [x for x in st.trials if x.number == nr]
        if not treffer:
            raise SystemExit(f"Trial {nr} gibt es in {study_name()} nicht.")
        t = treffer[0]
    if t.state.name != "COMPLETE":
        raise SystemExit(f"Trial {t.number} ist {t.state.name}, nicht COMPLETE.")

    voll = sample_params(FixedTrial(t.params))
    fehlend = [k for k in ("window_len", "zielform", "statik", "lr_schedule")
               if k not in voll]
    if fehlend:
        raise SystemExit(f"Rekonstruktion unvollstaendig, es fehlen: {fehlend}")

    zd = t.user_attrs.get("ziel_dir")
    pfad = os.path.join(zd, "params.json") if zd else None
    if pfad and os.path.exists(pfad):
        with open(pfad) as f:
            datei = json.load(f)
        abw = {k: (voll.get(k), datei.get(k)) for k in set(voll) | set(datei)
               if voll.get(k) != datei.get(k)}
        if abw:
            raise SystemExit(
                f"Rekonstruktion weicht von {pfad} ab: {abw}. Die Konstanten "
                "in wind_bc/hpo.py haben sich seit dem Trial geaendert - "
                "der Lauf waere nicht die Wiederholung dieses Trials.")
        print(f"  Parameter gegen {pfad} geprueft: identisch")
    else:
        print(f"  Trialordner nicht erreichbar ({zd!r}) - Parameter aus "
              "wind_bc/hpo.py rekonstruiert, ungeprueft")
    return t, voll


# ------------------------------------------------------- Zeitachse holen ---

def zeitachsen(cfg, stationen):
    """DatetimeIndex je Station, in der Reihenfolge von `ds.stationen`.

    Der Datensatz haelt die Zeitachse nicht - er braucht sie nicht. Fuer die
    Reihen brauchen wir sie, und sie noch einmal aus den Parquets zu lesen ist
    billiger und ungefaehrlicher, als `wind_bc/windows.py` dafuer anzufassen.
    Gelesen wird NUR der Index.
    """
    aus = []
    for sid in stationen:
        pfad = os.path.join(cfg["paths"]["processed"], f"Station_{sid}.parquet")
        aus.append(pd.read_parquet(pfad, columns=[]).index)
    return aus


# ------------------------------------------------------------- Kacheln ----

def gekachelte_starts(starts, T: int, L: int):
    """Maske auf `ds.starts`: nur Fenster, deren Zielblock auf einem
    Vielfachen von L beginnt.

    In `modus` "eval"/"test" liegt die Luecke mittig, also bei
    a = (T - L) // 2 im Fenster. Der Zielblock beginnt damit bei t0 + a.
    Fordert man (t0 + a) % L == 0, liegen die Bloecke je Station
    ueberlappungsfrei hintereinander und jede Stunde ist hoechstens einmal
    Ziel. Ohne die Bedingung ist dieselbe Stunde in L Fenstern Ziel.
    """
    a = (T - L) // 2
    t0 = starts[:, 1].astype(np.int64)
    return ((t0 + a) % L) == 0


def _grad_aus_sincos(sin_t, cos_t, maske):
    """(sin, cos) auf maskierten Positionen -> Grad in [0, 360)."""
    w = torch.atan2(sin_t[maske], cos_t[maske]).numpy()
    return (np.rad2deg(w) % 360.0).astype(np.float32)


def knn_richtung_grad(ds):
    """Nachbar-KNN der Windrichtung als volle Reihe je Station, in Grad.

    Der operative Massstab: das forecasting_framework fuellt die Richtung
    ueber die naechsten Nachbarstationen (dort 9.1 Grad mittlerer Fehler
    gegen 31.5 fuer rohes ERA5). Hier dieselbe Idee auf den geladenen
    Nachbarn des Datensatzes: zirkulaeres Mittel der Einheitsvektoren,
    gewichtet mit der inversen Distanz, nur ueber Nachbarn mit gueltiger
    Richtung (inkl. Schwachwind-Schwelle, wie ueberall). NaN, wo kein
    Nachbar etwas beitraegt.

    Absichtlich VOR der Fensterung gerechnet: die Baseline haengt nicht an
    der kuenstlichen Luecke der Zielstation, nur an der ECHTEN
    Verfuegbarkeit der Nachbarn - exakt wie im Einsatz.
    """
    aus = []
    for si in range(len(ds.stationen)):
        n_t = len(ds.obs[si])
        acc_s = np.zeros(n_t, np.float64)
        acc_c = np.zeros(n_t, np.float64)
        wsum = np.zeros(n_t, np.float64)
        for j, nb in enumerate(ds.nachbarn[si]):
            g = ds.gueltig[nb][:, 1] & np.isfinite(ds.obs[nb][:, 1])
            w = 1.0 / max(float(ds.nachbar_dist[si][j]), 1.0)
            acc_s += np.where(g, ds.obs[nb][:, 1], 0.0) * w
            acc_c += np.where(g, ds.obs[nb][:, 2], 0.0) * w
            wsum += g.astype(np.float64) * w
        wk = np.rad2deg(np.arctan2(acc_s, acc_c)) % 360.0
        aus.append(np.where(wsum > 0, wk, np.nan).astype(np.float32))
    return aus


def _knn_ziehen(knn, sidx, tidx):
    aus = np.empty(len(sidx), np.float32)
    for s0 in np.unique(sidx):
        sel = sidx == s0
        aus[sel] = knn[s0][tidx[sel]]
    return aus


def reihen_einer_falte(cfg, vorhersage, ds, geraet, workers, zeiten,
                       fold, modus):
    """Vorhersagereihen fuer EINE Falte, je Stratum gekachelt.

    Gibt einen DataFrame je Stratum zurueck. Die Rueckrechnung von der
    Batchposition auf (Station, Stunde) laeuft ueber `ds.starts`: der
    DataLoader laeuft ohne shuffle, also ist die laufende Nummer im Durchlauf
    zugleich der Datensatzindex.
    """
    T = int(ds.T)
    voll_starts = ds.starts
    rahmen = {}
    # Richtung: eigene Reihen mit eigener Maske (Kanal 1), samt KNN-Baseline
    # und den Geschwindigkeiten fuer die Klassenschnitte der Auswertung.
    mit_r = bool(getattr(ds, "mit_richtung", False))
    knn = knn_richtung_grad(ds) if mit_r else None
    rahmen_r = {}
    try:
        for label, Lf in straten(cfg, float(T)):
            L = int(round(Lf))
            a = (T - L) // 2
            # WICHTIG auf `voll_starts`, nicht auf `ds.starts`: das ist im
            # zweiten Stratum bereits das gefilterte Array des ersten.
            maske_st = gekachelte_starts(voll_starts, T, L)
            ds.starts = voll_starts[maske_st]
            ds.feste_luecke = L
            # Absolute Startstunde des Zielblocks je behaltenem Fenster.
            si_w = ds.starts[:, 0].astype(np.int64)
            t0_w = ds.starts[:, 1].astype(np.int64) + a

            lv = DataLoader(ds, batch_size=256, num_workers=workers,
                            shuffle=False)
            SI, TT, Y, P, E, B = [], [], [], [], [], []
            RSI, RTT, RY, RP, RE, RWS, RWE = ([] for _ in range(7))
            lauf = 0
            with torch.no_grad():
                for x, y, mk, _, si, _, ref, bl in lv:
                    n = x.shape[0]
                    idx = np.arange(lauf, lauf + n)
                    lauf += n
                    m = mk[..., 0]
                    if not m.any():
                        continue
                    pr = vorhersage(x.to(geraet), si.to(geraet),
                                    ref.to(geraet)).cpu()
                    mn = m.numpy()
                    # Position innerhalb des Fensters -> absolute Stunde.
                    zeile, spalte = np.nonzero(mn)
                    SI.append(si_w[idx[zeile]])
                    TT.append(t0_w[idx[zeile]] + (spalte - a))
                    Y.append(y[..., 0][m].numpy())
                    P.append(pr[..., 0][m].numpy())
                    E.append(ref[..., 0][m].numpy())
                    B.append(bl[m].numpy())
                    if mit_r:
                        mr = mk[..., 1]
                        if mr.any():
                            zr, sr = np.nonzero(mr.numpy())
                            RSI.append(si_w[idx[zr]])
                            RTT.append(t0_w[idx[zr]] + (sr - a))
                            RY.append(_grad_aus_sincos(y[..., 1], y[..., 2], mr))
                            RP.append(_grad_aus_sincos(pr[..., 1], pr[..., 2], mr))
                            RE.append(_grad_aus_sincos(ref[..., 1], ref[..., 2], mr))
                            RWS.append(y[..., 0][mr].numpy())
                            RWE.append(ref[..., 0][mr].numpy())
            if mit_r and RSI:
                rsidx = np.concatenate(RSI)
                rtidx = np.concatenate(RTT)
                rahmen_r[label] = pd.DataFrame({
                    "station_id": np.asarray(ds.stationen,
                                             dtype=object)[rsidx],
                    "zeit": _zeiten_ziehen(zeiten, rsidx, rtidx),
                    "fold": np.int8(fold),
                    "modus": modus,
                    "stratum": label,
                    "pos_in_luecke": _pos_in_luecke(rtidx, L),
                    "y_obs": np.concatenate(RY),
                    "y_modell": np.concatenate(RP),
                    "y_era5": np.concatenate(RE),
                    "y_knn": _knn_ziehen(knn, rsidx, rtidx),
                    "y_ws_obs": np.concatenate(RWS).astype(np.float32),
                    "y_ws_era5": np.concatenate(RWE).astype(np.float32),
                })
            if not SI:
                continue
            sidx = np.concatenate(SI)
            tidx = np.concatenate(TT)
            d = {
                "station_id": np.asarray(ds.stationen, dtype=object)[sidx],
                "zeit": _zeiten_ziehen(zeiten, sidx, tidx),
                "fold": np.int8(fold),
                "modus": modus,
                "stratum": label,
                "pos_in_luecke": _pos_in_luecke(tidx, L),
                "y_obs": np.concatenate(Y).astype(np.float32),
                "y_modell": np.concatenate(P).astype(np.float32),
                "y_era5": np.concatenate(E).astype(np.float32),
            }
            bl_arr = np.concatenate(B)
            for j, nm in enumerate(ds.baseline_namen):
                d[f"y_{nm}"] = bl_arr[:, j].astype(np.float32)
            rahmen[label] = pd.DataFrame(d)
    finally:
        ds.starts = voll_starts
        ds.feste_luecke = None
    return rahmen, rahmen_r


def _zeiten_ziehen(zeiten, sidx, tidx):
    """Zeitstempel je (Stationsindex, Stundenindex), stationsweise gebuendelt.

    Einzeln zu indizieren waere bei zweistelligen Millionen Zeilen quaelend
    langsam; hier wird je Station EINMAL in ihren Index gegriffen.

    Die ZEITZONE muss mit: die Stationsparquets tragen `datetime64[us, UTC]`.
    `DatetimeIndex.values` wirft sie ab, und eine naive Spalte laesst sich
    spaeter nicht mehr gegen die Quelle joinen - im Rauchtest genau daran
    gescheitert. Die zugrundeliegenden Werte SIND UTC-Epochen, `utc=True`
    heftet die Zone also nur wieder an, ohne etwas zu verschieben.
    """
    aus = np.empty(len(sidx), dtype="datetime64[ns]")
    for s in np.unique(sidx):
        sel = sidx == s
        aus[sel] = zeiten[s].values[tidx[sel]]
    return pd.to_datetime(aus, utc=True)


def _pos_in_luecke(tidx, L):
    """0 .. L-1: Position der Stunde innerhalb ihres Zielblocks.

    Weil gekachelt wird, beginnt jeder Block auf einem Vielfachen von L - die
    Position ist damit schlicht der Rest.
    """
    return (tidx % L).astype(np.int16)


# ------------------------------------------------------------ Bewertung ---

def bewerte_reihen(df, hoehe_je_station, stark_ab, berg_ab):
    """Kennzahlen aus den gespeicherten Reihen - dieselben Klassen wie
    `bewerte_falte`, aber auf der gekachelten Positionsmenge."""
    o = df["y_obs"].to_numpy(np.float64)
    p = df["y_modell"].to_numpy(np.float64)
    e = df["y_era5"].to_numpy(np.float64)
    d = {"modell": metriken(o, p, e)}
    for sp in [c for c in df.columns if c.startswith("y_")
               and c not in ("y_obs", "y_modell", "y_era5")]:
        b = df[sp].to_numpy(np.float64)
        ok = np.isfinite(b)
        d[sp[2:]] = metriken(o[ok], b[ok], e[ok])
    st = o >= stark_ab
    if st.sum() >= 30:
        d["modell_stark"] = metriken(o[st], p[st], e[st])
    h = df["station_id"].map(hoehe_je_station).to_numpy(float)
    for kl, sel in (("flach", h < berg_ab), ("berg", h >= berg_ab)):
        if sel.sum() >= 30:
            d[f"modell_{kl}"] = metriken(o[sel], p[sel], e[sel])
    return d


def je_station(df):
    """Kennzahlen Station fuer Station - die Tabelle, aus der der Median ueber
    Stationen entsteht. Bei Wind ist der Unterschied zur gepoolten Zahl gross
    (22 Gipfelstationen), deshalb steht beides im Bericht."""
    zeilen = []
    for sid, g in df.groupby("station_id", sort=True):
        m = metriken(g["y_obs"].to_numpy(np.float64),
                     g["y_modell"].to_numpy(np.float64),
                     g["y_era5"].to_numpy(np.float64))
        zeilen.append({"station_id": sid, **m})
    return pd.DataFrame(zeilen)


# ----------------------------------------------------- Rendezvous -------

def mach_rendezvous(ziel, fold, alle_folds, wartefrist=7200.0):
    """Rueckruf fuer `trainiere(falten_mittel=...)`: Faltenmittel ueber drei
    getrennte Prozesse.

    Jeder Prozess legt seinen Validierungsverlust der Epoche als Datei ab und
    wartet, bis die anderen ihre abgelegt haben. Erst dann bildet er das
    Mittel - dieselbe Zahl, die der einprozessige Lauf aus `np.mean(vals)`
    bekommt. Damit trifft JEDER Prozess dieselbe Abbruchentscheidung, und der
    Lauf bleibt Zeile fuer Zeile die Wiederholung des HPO-Trials.

    Warum ueber Dateien und nicht ueber torch.distributed: die drei Prozesse
    trainieren nichts gemeinsam - sie tauschen je Epoche EINE Zahl aus. Ein
    Prozessgruppen-Backend dafuer aufzusetzen brauchte NCCL, feste Ports und
    einen sauberen Abbau bei jedem Fehlerfall. Eine Datei je Epoche und Falte
    ist hier die kleinere Angriffsflaeche.

    `wartefrist` bricht laut ab, statt ewig zu haengen: stirbt ein Prozess,
    warteten die anderen sonst bis in alle Ewigkeit und der Lauf saehe von
    aussen aus, als rechne er noch.
    """
    verz = os.path.join(ziel, "rendezvous")
    os.makedirs(verz, exist_ok=True)

    def falten_mittel(ep, vals):
        meins = os.path.join(verz, f"ep{ep:04d}_f{fold}.json")
        # Erst daneben schreiben, dann umbenennen: ein Leser darf nie eine
        # halb geschriebene Datei sehen.
        tmp = meins + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"fold": fold, "epoche": ep, "val": float(vals[0])}, f)
        os.replace(tmp, meins)

        pfade = [os.path.join(verz, f"ep{ep:04d}_f{k}.json")
                 for k in alle_folds]
        t0 = time.time()
        while not all(os.path.exists(x) for x in pfade):
            if time.time() - t0 > wartefrist:
                fehlt = [x for x in pfade if not os.path.exists(x)]
                raise SystemExit(
                    f"Rendezvous Epoche {ep}: nach {wartefrist/60:.0f} min "
                    f"fehlen noch {fehlt}. Ein Prozess ist vermutlich tot.")
            time.sleep(2.0)
        werte = []
        for x in pfade:
            with open(x) as f:
                werte.append(float(json.load(f)["val"]))
        return float(np.mean(werte))

    return falten_mittel


# ------------------------------------------------- Modell zurueckladen ---

def lade_vorhersage(cfg, basis, p, geraet, seed, ziel, fold):
    """`vorhersage`-Funktion einer Falte aus dem gesicherten Checkpoint.

    Der Aufbau kommt aus `hpo_wind_tft.modellbauer` - derselbe Code, der beim
    Training lief. Waere er hier nachgebaut, liefe jede spaetere Aenderung an
    Zielform oder Guard auseinander, ohne dass es auffiele: beide Wege
    lieferten plausible Zahlen.
    """
    pfad = os.path.join(ziel, f"modell_fold{fold}.pt")
    if not os.path.exists(pfad):
        raise SystemExit(f"Kein Modell fuer Falte {fold}: {pfad}")
    ck = torch.load(pfad, map_location=geraet, weights_only=False)
    abw = {k: (p.get(k), ck["params"].get(k))
           for k in set(p) | set(ck["params"]) if p.get(k) != ck["params"].get(k)}
    if abw:
        raise SystemExit(
            f"{pfad} wurde mit anderen Parametern trainiert: {abw}")
    baue_modell, mach_vorhersage = modellbauer(cfg, basis, p, geraet, seed)
    m = baue_modell()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    print(f"  Modell Falte {fold} geladen (beste Epoche "
          f"{ck.get('beste_epoche')}, val {ck.get('val_loss', float('nan')):.5f})")
    return mach_vorhersage(m)


# --------------------------------------------------------- Einsammeln ----

def zusammenfuehren(cfg, ziel, folds, T, trial):
    """Teilergebnisse der Falten zu den Berichtsdateien verbinden.

    Die Aggregation ueber die Falten kommt aus `hpo_wind_tft`
    (`falten_zusammenfassen`) - dieselbe Rechnung wie in der HPO. Sie hier
    nachzubauen waere heikel: RMSE und R2 werden exakt ueber die
    Fehlerquadratsummen gepoolt, der Skill dagegen als MITTEL ueber die
    Falten. Wer das verwechselt, bekommt Zahlen, die um 1e-4 danebenliegen
    und in keiner Kontrolle auffallen.
    """
    teile = os.path.join(ziel, "teile")
    lab = [x for x, _ in straten(cfg, T)]
    ergebnis = {"aus_trial": trial.number, "skill_hpo": float(trial.value),
                "study": study_name(), "folds": folds}
    ck = os.path.join(ziel, f"modell_fold{folds[0]}.pt")
    if os.path.exists(ck):
        d = torch.load(ck, map_location="cpu", weights_only=False)
        ergebnis["beste_epoche"] = d.get("beste_epoche")
        ergebnis["val_loss"] = d.get("val_loss")

    for nm in ("validierung", "test"):
        je_falte = []
        for k in folds:
            f = os.path.join(teile, f"{nm}_f{k}_metriken.json")
            if not os.path.exists(f):
                if nm == "test":
                    # Seit 2026-09-03 optional: die Faltenmodelle auf den
                    # Testzellen werden nicht berichtet (Testzahl ist das
                    # Testmodell, --phase testmodell). Fehlen die Teile,
                    # wird der Modus uebersprungen statt abzubrechen - sonst
                    # blieben auch die Validierungsreihen ungeschrieben.
                    print(f"{nm}: kein Teilergebnis ({os.path.basename(f)}) "
                          "- Modus uebersprungen", flush=True)
                    je_falte = None
                    break
                raise SystemExit(f"Teilergebnis fehlt: {f}")
            with open(f) as fh:
                je_falte.append(json.load(fh))
        if je_falte is None:
            continue
        ergebnis[nm] = falten_zusammenfassen(je_falte)
        ergebnis[f"skill_mittel_{nm}"] = float(
            np.mean([ergebnis[nm][x]["modell"]["skill"] for x in lab]))
        # WAS `skill_streuung` in den beiden Faellen MISST, ist nicht
        # dasselbe, und die Zahl steht in derselben Spalte:
        #   validierung  Streuung ueber drei DATENAUFTEILUNGEN - die Zahl,
        #                wegen der kreuzvalidiert wird.
        #   test         Streuung ueber drei MODELLE auf identischen
        #                Positionen. Entsprechend ist `n` dort dreimal die
        #                Zahl der Testpositionen, nicht deren Summe.
        ergebnis[f"streuung_bedeutung_{nm}"] = (
            "ueber Datenaufteilungen" if nm == "validierung"
            else "ueber die drei Kreuzvalidierungsmodelle, identische "
                 "Positionen; n zaehlt jede Position dreimal")
        print(f"{nm}: mittlerer Skill "
              f"{ergebnis[f'skill_mittel_{nm}']:.5f}"
              + ("" if nm == "validierung"
                 else "  (Mittel ueber die drei CV-Modelle auf demselben "
                      "Testsatz)"))

    ab = ergebnis["skill_mittel_validierung"] - float(trial.value)
    ergebnis["abweichung_zum_trial"] = ab
    sig = float(trial.user_attrs.get("skill_streuung_falten", 0.0012))
    print(f"Validierung gegen Trial {trial.number}: {ab:+.5f} "
          f"({abs(ab) / max(sig, 1e-9):.2f} Faltenstreuungen)")
    if abs(ab) > 3 * sig:
        print("  ACHTUNG: groesser als drei Faltenstreuungen. Der Lauf ist "
              "NICHT die Wiederholung des Trials - vor dem Berichten klaeren.")

    # Reihen: je Stratum EINE Datei ueber alle Falten. Die Falten sind in den
    # Zielstunden disjunkt, die Datei ist damit eine vollstaendige Reihe.
    os.makedirs(os.path.join(ziel, "reihen"), exist_ok=True)
    hoehe_je_station = None
    stark_ab = float(cfg.get("hpo", {}).get("stark_ab_ms", 10.0))
    kanten = [float(x) for x in cfg["stations"].get(
        "elevation_bins", [0, 300, 700, 4000])]
    berg_ab = kanten[-2]
    gekachelt = {}
    for nm in ("validierung", "test"):
        for label in lab:
            dateien = [os.path.join(teile, f"{nm}_L{label}_f{k}.parquet")
                       for k in folds]
            dateien = [d for d in dateien if os.path.exists(d)]
            if not dateien:
                continue
            df = pd.concat([pd.read_parquet(d) for d in dateien],
                           ignore_index=True)
            df = df.sort_values(["station_id", "zeit", "fold"],
                                ignore_index=True)
            # SCHLUESSEL DER DATEI, und der ist bei den beiden Modi
            # VERSCHIEDEN:
            #
            #   validierung  (station_id, zeit)         - die Falten sind in
            #     den Zielstunden disjunkt, jede Stunde kommt genau einmal
            #     vor, `fold` sagt, aus welcher Falte sie stammt.
            #   test         (station_id, zeit, fold)   - das Testset ist EIN
            #     Satz Zellen, unabhaengig von der Falte (windows.py, Zweig
            #     modus == "test": `gehoert = t`, `fold` geht gar nicht ein).
            #     Die drei Teildateien decken deshalb IDENTISCHE Positionen
            #     ab - nachgemessen am 2026-09-01: 526 719 Positionen je
            #     Teil, Schnittmenge = Vereinigung. `fold` ist hier also die
            #     Nummer des MODELLS, nicht der Datenaufteilung.
            #
            # Wer beim Test nach (station_id, zeit) gruppiert, mittelt damit
            # ueber die drei Kreuzvalidierungsmodelle - das ist eine sinnvolle
            # Operation, aber eine andere als bei der Validierung.
            schluessel = (["station_id", "zeit"] if nm == "validierung"
                          else ["station_id", "zeit", "fold"])
            dop = int(df.duplicated(schluessel).sum())
            if dop:
                raise SystemExit(
                    f"{nm}_L{label}: {dop} Doppelungen auf {schluessel}. "
                    "Die Kachelung stimmt nicht - siehe wind_bc/windows.py, "
                    "_luecke (die Luecke muss bei eval UND test mittig "
                    "liegen).")
            df.to_parquet(os.path.join(ziel, "reihen",
                                       f"{nm}_L{label}.parquet"), index=False)
            if hoehe_je_station is None:
                koord = stationskoordinaten(cfg, sorted(df.station_id.unique()))
                hoehe_je_station = dict(zip(koord.index.astype(str),
                                            koord["hoehe"].to_numpy(float)))
            gekachelt.setdefault(nm, {})[label] = bewerte_reihen(
                df, hoehe_je_station, stark_ab, berg_ab)
            je_station(df).to_csv(
                os.path.join(ziel, "reihen",
                             f"{nm}_L{label}_je_station.csv"), index=False)
            print(f"  {nm}_L{label}.parquet: {len(df)} Zeilen, Skill "
                  f"{gekachelt[nm][label]['modell']['skill']:.4f}")

    # Richtungsreihen: gleiche Zusammenfuehrung, gleiche Schluesselpruefung.
    # Kennzahlen entstehen NICHT hier, sondern in der Auswerte-Pipeline
    # (auswertung/, Spezifikation wind_dir) - je_station/bewerte_reihen
    # rechnen lineare Fehler und waeren auf Winkeln schlicht falsch.
    for nm in ("validierung", "test"):
        for label in lab:
            dateien = [os.path.join(teile,
                                    f"richtung_{nm}_L{label}_f{k}.parquet")
                       for k in folds]
            dateien = [d for d in dateien if os.path.exists(d)]
            if not dateien:
                continue
            df = pd.concat([pd.read_parquet(d) for d in dateien],
                           ignore_index=True)
            df = df.sort_values(["station_id", "zeit", "fold"],
                                ignore_index=True)
            schluessel = (["station_id", "zeit"] if nm == "validierung"
                          else ["station_id", "zeit", "fold"])
            dop = int(df.duplicated(schluessel).sum())
            if dop:
                raise SystemExit(
                    f"richtung {nm}_L{label}: {dop} Doppelungen auf "
                    f"{schluessel}.")
            df.to_parquet(os.path.join(ziel, "reihen",
                                       f"richtung_{nm}_L{label}.parquet"),
                          index=False)
            print(f"  richtung_{nm}_L{label}.parquet: {len(df)} Zeilen")
    if gekachelt:
        ergebnis["gekachelt"] = gekachelt

    with open(os.path.join(ziel, "metriken.json"), "w") as f:
        json.dump(ergebnis, f, indent=1, default=float)
    print(f"\nmetriken.json geschrieben: {ziel}")


# --------------------------------------- EIN Modell, feste Epochenzahl ---

def _epochen_aus_cv(ziel, folds):
    """Epochenzahl aus dem kreuzvalidierten Lauf.

    Ohne zurueckgehaltene Stunden gibt es kein ehrliches Early-Stopping-
    Signal mehr. Die Kreuzvalidierung hat genau dafuer eine Zahl geliefert -
    sie ist der einzige begruendete Wert.
    """
    ck = os.path.join(ziel, f"modell_fold{folds[0]}.pt")
    if not os.path.exists(ck):
        raise SystemExit(
            "--epochen-fest nicht gesetzt und kein kreuzvalidiertes Modell "
            f"in {ziel} - ohne eine der beiden Quellen gibt es keine "
            "begruendete Epochenzahl.")
    n = int(torch.load(ck, map_location="cpu",
                       weights_only=False)["beste_epoche"])
    print(f"  Epochenzahl {n} aus dem kreuzvalidierten Lauf")
    return n


def bewerte_richtung(cfg, vorhersage, ds_ev, geraet, workers):
    """Winkelfehler des Modells gegen den von rohem ERA5, je Lueckenlaenge.

    Aufgebaut wie `bewerte_falte`, aber auf den Kanaelen 1 und 2. Beide
    Verfahren werden auf EXAKT denselben Positionen gerechnet - das ist der
    Grund, warum die ERA5-Richtung in der Referenzspalte mitlaeuft und nicht
    hinterher aus einer zweiten Tabelle geholt wird.

    Berichtet werden Median und Mittel des absoluten Winkelfehlers. Der Median
    ist die ehrlichere Zahl: die Verteilung hat einen langen Schwanz aus
    Stunden mit schwachem Wind, in denen die gemessene Richtung selbst kaum
    bestimmt ist (bei ws < 0.5 m/s betrifft das rund 1.4 % der Stunden).
    Deshalb steht daneben dieselbe Auswertung nur fuer ws >= 2 m/s.
    """
    aus = {}
    try:
        for label, L in straten(cfg, float(ds_ev.T)):
            ds_ev.feste_luecke = L
            lv = DataLoader(ds_ev, batch_size=256, num_workers=workers)
            P, Y, E, WS = [], [], [], []
            with torch.no_grad():
                for x, y, mk, _, si, _, ref, _ in lv:
                    m = mk[..., 1]          # Richtung gueltig UND maskiert
                    if not m.any():
                        continue
                    pr = vorhersage(x.to(geraet), si.to(geraet),
                                    ref.to(geraet)).cpu()
                    P.append(pr[..., 1:3][m])
                    Y.append(y[..., 1:3][m])
                    E.append(ref[..., 1:3][m])
                    WS.append(y[..., 0][m])
            if not P:
                continue
            P = torch.cat(P).numpy(); Y = torch.cat(Y).numpy()
            E = torch.cat(E).numpy(); WS = torch.cat(WS).numpy()
            fm = winkelfehler_grad(P[:, 0], P[:, 1], Y[:, 0], Y[:, 1])
            fe = winkelfehler_grad(E[:, 0], E[:, 1], Y[:, 0], Y[:, 1])
            kraeftig = WS >= 2.0
            aus[label] = {
                "n": int(len(fm)),
                "modell": {"mae_grad": float(np.mean(fm)),
                           "median_grad": float(np.median(fm))},
                "era5": {"mae_grad": float(np.mean(fe)),
                         "median_grad": float(np.median(fe))},
                "ab_2ms": {
                    "n": int(kraeftig.sum()),
                    "modell_mae_grad": float(np.mean(fm[kraeftig]))
                    if kraeftig.any() else float("nan"),
                    "era5_mae_grad": float(np.mean(fe[kraeftig]))
                    if kraeftig.any() else float("nan")},
                # Laenge des vorhergesagten Vektors: sie ist nicht auf 1
                # festgelegt und faellt dort, wo das Modell unsicher ist.
                "vektorlaenge_median": float(
                    np.median(np.hypot(P[:, 0], P[:, 1]))),
            }
    finally:
        ds_ev.feste_luecke = None
    return aus


def _trainiere_eins(cfg, ds_tr, ds_regel, p, geraet, seed, ep_fest, args,
                    was):
    """EIN Modell, genau `ep_fest` Epochen, kein Early Stopping.

    `ds_regel` treibt allein den Plateau-Scheduler (bei Wind fest
    eingestellt). Seine Positionen sind Trainingsziele - als Regelgroesse
    taugt der Wert, als Kennzahl NICHT, und er wird deshalb nirgends
    berichtet.
    """
    t0 = time.time()
    stand = {"t": time.time()}

    def melde(ep, val):
        jetzt = time.time()
        print(f"  {was} Epoche {ep:3d}/{ep_fest}  Regelgroesse {val:.5f}  "
              f"{jetzt - stand['t']:.0f} s", flush=True)
        stand["t"] = jetzt

    modelle, vorhersagen, letzter, letzte_ep, verlauf = trainiere(
        cfg, [(ds_tr, ds_regel)], p, geraet, seed, ep_fest,
        geduld=10 ** 9, workers=args.workers, melde=melde,
        fenster_je_epoche=args.fenster_je_epoche,
        eval_je_epoche=args.eval_je_epoche, feste_epochen=True)
    print(f"{was} fertig: {letzte_ep} Epochen, "
          f"{(time.time() - t0) / 60:.0f} min", flush=True)
    return modelle[0], vorhersagen[0], float(letzter)


# ----------------------------------------------------------------- main ---

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--trial", default="best",
                    help="'best' oder eine Trialnummer aus der Study")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--storage", default=None)
    ap.add_argument("--max-epochen", type=int, default=200)
    ap.add_argument("--geduld", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--fenster-je-epoche", type=int, default=400000)
    ap.add_argument("--eval-je-epoche", type=int, default=120000)
    ap.add_argument("--fenster-pro-station", type=int, default=0)
    ap.add_argument("--n-stationen", type=int, default=0,
                    help="nur fuer den Rauchtest")
    ap.add_argument("--phase", default="alles",
                    choices=("alles", "trainieren", "auswerten",
                             "zusammenfuehren", "testmodell", "vollmodell"),
                    help="'alles' wie bisher (eine GPU). Zum Verteilen: erst "
                         "'trainieren', dann je Falte und Modus ein "
                         "'auswerten' auf einer eigenen GPU, zuletzt "
                         "'zusammenfuehren'.")
    ap.add_argument("--falte", type=int, default=None,
                    help="nur diese Falte auswerten (Phase 'auswerten')")
    ap.add_argument("--modus", default=None,
                    choices=("validierung", "test"),
                    help="nur diesen Modus auswerten (Phase 'auswerten')")
    ap.add_argument("--epochen-fest", type=int, default=None,
                    help="Phase 'vollmodell': genau so viele Epochen, ohne "
                         "Early Stopping. Vorgabe ist die beste Epoche des "
                         "kreuzvalidierten Laufs aus --out-dir.")
    ap.add_argument("--ohne-stationen", default="",
                    help="Stationen ausschliessen, kommagetrennt")
    ap.add_argument("--mit-richtung", action="store_true",
                    help="Windrichtung als zweites Ziel (wd_sin, wd_cos) und "
                         "zusaetzlich als Merkmal - eigene und Nachbarrichtung. "
                         "Ohne das Flag ist jeder Tensor bitgleich zum Bestand.")
    ap.add_argument("--ohne-reihen", action="store_true",
                    help="nur Kennzahlen, keine Parquets der Vorhersagen")
    args = ap.parse_args()

    # `_basis` setzt load_config selbst auf das Verzeichnis der Config.
    # Es hier zu ueberschreiben hat im Rauchtest die SOLAR-Lueckenverteilung
    # geladen (ERA5/data statt wind/data) - der Lauf starb an einer
    # fehlenden Spalte, haette aber genauso gut still falsche Luecken
    # ziehen koennen.
    cfg = load_config(args.config)
    storage = robustes_storage(args.storage or os.environ["OPTUNA_STORAGE"])
    trial, p = hole_params(storage, args.trial)
    print(f"Konfiguration aus Trial {trial.number} "
          f"(Skill {trial.value:.5f}, Streuung "
          f"{trial.user_attrs.get('skill_streuung_falten', float('nan')):.5f})")

    folds = list(trial.user_attrs.get("folds", [0, 1, 2]))
    seed = cfg["cv"]["seed"]
    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    ids = station_ids(cfg)
    # AUSSCHLUSS VOR der Kappung: sonst haengt es von --n-stationen ab, ob
    # eine ausgeschlossene Station ueberhaupt in der Liste war, und der
    # Rauchtest scheitert an einer Station, die er gar nicht haette.
    raus = {x.strip() for x in args.ohne_stationen.split(",") if x.strip()}
    if raus:
        fehlt = raus - set(ids)
        if fehlt:
            raise SystemExit(f"--ohne-stationen kennt {sorted(fehlt)} nicht")
        ids = [x for x in ids if x not in raus]
        print(f"  {len(raus)} Station(en) ausgeschlossen: {sorted(raus)}")
    if args.n_stationen:
        ids = ids[: args.n_stationen]
    koord = stationskoordinaten(cfg, ids)
    hoehe = koord["hoehe"].to_numpy(float)

    ziel = args.out_dir or os.path.join(
        cfg["paths"].get("hpo_artefakte") or cfg["paths"]["results"],
        "final", f"trial{trial.number:03d}_{time.strftime('%Y%m%d_%H%M')}")
    os.makedirs(ziel, exist_ok=True)
    os.makedirs(os.path.join(ziel, "reihen"), exist_ok=True)
    with open(os.path.join(ziel, "params.json"), "w") as f:
        json.dump({"aus_trial": trial.number, "skill_hpo": trial.value,
                   "study": study_name(), **p}, f, indent=1)
    print(f"Zielverzeichnis {ziel}")

    print("Falten bauen ...", flush=True)
    paare = baue_falten(cfg, ids, folds, seed, p, args.fenster_pro_station,
                        mit_richtung=args.mit_richtung)
    basis_ev = paare[0][1]
    T = float(basis_ev.T)
    print(f"  {len(basis_ev.stationen)} Stationen, {len(basis_ev.starts)} "
          f"Fenster, T={T:.0f} h, {basis_ev.n_vars} Variablen", flush=True)

    # --- Testdatensaetze ----------------------------------------------------
    # Flache Kopien wie in baue_falten: dieselben Fenster, andere Zielmenge.
    paare_test = []
    for k in folds:
        te = copy.copy(paare[0][1])
        te.fold, te.modus = k, "test"
        paare_test.append((paare[0][0],
                           bewertung_vereinheitlichen(cfg, te,
                                                      BEWERTUNG_MAX_SPAN)))
    nach_modus = {"validierung": paare, "test": paare_test}

    # ======================================================================
    # Phase 'zusammenfuehren' - nichts rechnen, nur einsammeln
    # ======================================================================
    if args.phase == "zusammenfuehren":
        zusammenfuehren(cfg, ziel, folds, T, trial)
        return

    # ======================================================================
    # Phase 'testmodell' - EIN Modell, EIN Testset
    # ======================================================================
    # Die eigentliche Frage "wie gut ist das Modell auf unabhaengigen Daten".
    # Ein Modell auf allem AUSSER dem Testset (modus "trainval"), danach
    # genau eine Bewertung auf dem Testset. Keine Falten, kein Mitteln ueber
    # Modelle, keine Streuung ueber Aufteilungen - eine Zahl je Schicht.
    #
    # Die Kreuzvalidierung davor hat einen anderen Zweck: sie hat die
    # Hyperparameter ausgewaehlt und die Epochenzahl geliefert. Sie IST nicht
    # die Testmessung.
    if args.phase == "testmodell":
        ep_fest = args.epochen_fest or _epochen_aus_cv(ziel, folds)
        tv = copy.copy(paare[0][0])
        tv.fold, tv.modus = folds[0], "trainval"
        te = copy.copy(paare[0][1])
        te.fold, te.modus = folds[0], "test"
        te = bewertung_vereinheitlichen(cfg, te, BEWERTUNG_MAX_SPAN)

        modell, vorhersage, letzter = _trainiere_eins(
            cfg, tv, paare[0][1], p, geraet, seed, ep_fest, args, "Testmodell")
        torch.save({"state_dict": modell.state_dict(), "params": p,
                    "aus_trial": trial.number, "modus": "trainval",
                    "epochen": int(ep_fest), "stationen": ids,
                    "mit_richtung": bool(args.mit_richtung),
                    "n_ziele": int(getattr(tv, "n_ziele", 1))},
                   os.path.join(ziel, "modell_testmodell.pt"))

        print("Bewertung auf dem Testset (ein Modell, ein Testsatz) ...",
              flush=True)
        t0 = time.time()
        d = bewerte_falte(cfg, vorhersage, te, geraet, args.workers, hoehe)
        lab = [x for x, _ in straten(cfg, T)]
        sk = float(np.mean([d[x]["modell"]["skill"] for x in lab]))
        print(f"  mittlerer Skill {sk:.5f}  ({(time.time()-t0)/60:.0f} min)")
        richtung = None
        if args.mit_richtung:
            print("Bewertung der Windrichtung ...", flush=True)
            richtung = bewerte_richtung(cfg, vorhersage, te, geraet,
                                        args.workers)
            for lab_, r in richtung.items():
                print(f"  L{lab_}: Modell {r['modell']['mae_grad']:.1f} Grad "
                      f"(Median {r['modell']['median_grad']:.1f}), "
                      f"ERA5 {r['era5']['mae_grad']:.1f} Grad, "
                      f"n={r['n']}")
        aus = {"aus_trial": trial.number, "skill_hpo": float(trial.value),
               "epochen": int(ep_fest), "stationen": len(ids),
               "mit_richtung": bool(args.mit_richtung),
               "richtung": richtung,
               "verfahren": "EIN Modell auf allen Nicht-Testdaten "
                            "(modus trainval), EINE Bewertung auf dem "
                            "Testset. Keine Faltenmittelung, keine "
                            "Streuung ueber Aufteilungen.",
               "test": d, "skill_mittel_test": sk}
        with open(os.path.join(ziel, "metriken_testmodell.json"), "w") as f:
            json.dump(aus, f, indent=1, default=float)

        if not args.ohne_reihen:
            zeiten = zeitachsen(cfg, basis_ev.stationen)
            print("Reihen des Testsets ...", flush=True)
            r, rr = reihen_einer_falte(cfg, vorhersage, te, geraet,
                                       args.workers, zeiten, -1, "test")
            os.makedirs(os.path.join(ziel, "reihen_testmodell"), exist_ok=True)
            for label, df in r.items():
                df = df.sort_values(["station_id", "zeit"], ignore_index=True)
                dop = int(df.duplicated(["station_id", "zeit"]).sum())
                if dop:
                    raise SystemExit(f"test L{label}: {dop} Doppelungen")
                df.to_parquet(os.path.join(ziel, "reihen_testmodell",
                                           f"test_L{label}.parquet"),
                              index=False)
                je_station(df).to_csv(
                    os.path.join(ziel, "reihen_testmodell",
                                 f"test_L{label}_je_station.csv"), index=False)
                print(f"  test_L{label}.parquet: {len(df)} Zeilen")
            for label, df in rr.items():
                df = df.sort_values(["station_id", "zeit"],
                                    ignore_index=True)
                dop = int(df.duplicated(["station_id", "zeit"]).sum())
                if dop:
                    raise SystemExit(
                        f"richtung test L{label}: {dop} Doppelungen")
                df.to_parquet(
                    os.path.join(ziel, "reihen_testmodell",
                                 f"richtung_test_L{label}.parquet"),
                    index=False)
                print(f"  richtung_test_L{label}.parquet: {len(df)} Zeilen")
        print(f"\nFertig. {ziel}/metriken_testmodell.json")
        return

    # ======================================================================
    # Phase 'vollmodell' - EIN Modell auf ALLEN gemessenen Stunden
    # ======================================================================
    # Fuer das Fuellen der echten Luecken. Es gibt danach keine Zahl mehr,
    # die man diesem Modell abnehmen koennte - die Guete steht aus dem
    # kreuzvalidierten Lauf fest. Genau deshalb darf hier auch alles ins
    # Training: jede zurueckgehaltene Stunde waere verschenkte Information
    # ohne Gegenwert.
    if args.phase == "vollmodell":
        ep_fest = args.epochen_fest or _epochen_aus_cv(ziel, folds)
        voll = copy.copy(paare[0][0])
        voll.fold, voll.modus = folds[0], "voll"
        modell, _, letzter = _trainiere_eins(
            cfg, voll, paare[0][1], p, geraet, seed, ep_fest, args,
            "Vollmodell")
        torch.save({"state_dict": modell.state_dict(), "fold": None,
                    "params": p, "aus_trial": trial.number, "modus": "voll",
                    "epochen": int(ep_fest), "stationen": ids,
                    "mit_richtung": bool(args.mit_richtung),
                    "n_ziele": int(getattr(voll, "n_ziele", 1)),
                    "regelgroesse_letzte_epoche": letzter},
                   os.path.join(ziel, "modell_voll.pt"))
        print(f"modell_voll.pt gesichert: {ep_fest} Epochen, "
              f"{len(ids)} Stationen")
        return

    # ======================================================================
    # Training
    # ======================================================================
    if args.phase in ("alles", "trainieren"):
        t0 = time.time()
        # EINE Falte je Prozess, wenn --falte gesetzt ist. Die drei Prozesse
        # bleiben ueber `mach_rendezvous` im Gleichschritt und treffen
        # dieselbe Abbruchentscheidung wie ein einprozessiger Lauf.
        if args.falte is not None:
            if args.falte not in folds:
                raise SystemExit(f"Falte {args.falte} nicht in {folds}")
            trainings_paare = [dict(zip(folds, paare))[args.falte]]
            falten_mittel = mach_rendezvous(ziel, args.falte, folds)
            meine_folds = [args.falte]
        else:
            trainings_paare, falten_mittel = paare, None
            meine_folds = folds

        # Fortschritt JE EPOCHE ausgeben. Der erste Lauf am 2026-08-31 lief
        # mit melde=None und schrieb zwischen "Falten bauen" und "Training
        # fertig" ueber Stunden keine Zeile - es war von aussen nicht zu
        # sagen, ob er bei Epoche 5 oder 70 stand. `melde` ist der Haken, den
        # die HPO fuer Hyperband benutzt; hier kostet er nichts.
        stand = {"t": time.time()}

        def melde(ep, val):
            jetzt = time.time()
            print(f"  Epoche {ep:3d}  val {val:.5f}  "
                  f"{jetzt - stand['t']:.0f} s  "
                  f"({(jetzt - t0) / 60:.0f} min gesamt)", flush=True)
            stand["t"] = jetzt

        modelle, vorhersagen, bestes, beste_ep, verlauf = trainiere(
            cfg, trainings_paare, p, geraet, seed, args.max_epochen,
            args.geduld, args.workers, melde=melde,
            fenster_je_epoche=args.fenster_je_epoche,
            eval_je_epoche=args.eval_je_epoche,
            falten_mittel=falten_mittel)
        print(f"Training fertig: beste Epoche {beste_ep}, "
              f"Verlust {bestes:.5f}, {(time.time() - t0) / 60:.0f} min",
              flush=True)
        suffix = "" if args.falte is None else f"_f{args.falte}"
        verlauf.to_csv(os.path.join(ziel, f"verlauf{suffix}.csv"), index=False)
        for k, m in zip(meine_folds, modelle):
            torch.save({"state_dict": m.state_dict(), "fold": k, "params": p,
                        "aus_trial": trial.number,
                        "beste_epoche": int(beste_ep),
                        "val_loss": float(bestes)},
                       os.path.join(ziel, f"modell_fold{k}.pt"))
        print(f"  {len(modelle)} Modell(e) gesichert in {ziel}", flush=True)
        if args.phase == "trainieren":
            return
        aufgaben = [(nm, k) for nm in ("validierung", "test")
                    for k in meine_folds]
        vorh = dict(zip(meine_folds, vorhersagen))
    else:
        # Phase 'auswerten': genau EINE (Modus, Falte) aus dem Checkpoint.
        if args.falte is None or args.modus is None:
            raise SystemExit("Phase 'auswerten' braucht --falte und --modus.")
        aufgaben = [(args.modus, args.falte)]
        vorh = {args.falte: lade_vorhersage(cfg, paare[0][0], p, geraet,
                                            seed, ziel, args.falte)}

    # ======================================================================
    # Bewertung und Reihen, je (Modus, Falte) getrennt ablegen
    # ======================================================================
    zeiten = (None if args.ohne_reihen
              else zeitachsen(cfg, basis_ev.stationen))
    os.makedirs(os.path.join(ziel, "teile"), exist_ok=True)
    for nm, k in aufgaben:
        ds = dict(zip(folds, nach_modus[nm]))[k][1]
        print(f"Bewertung {nm}, Falte {k} (HPO-Verfahren) ...", flush=True)
        t0 = time.time()
        d = bewerte_falte(cfg, vorh[k], ds, geraet, args.workers, hoehe)
        with open(os.path.join(ziel, "teile",
                               f"{nm}_f{k}_metriken.json"), "w") as f:
            json.dump(d, f, indent=1, default=float)
        lab = [x for x, _ in straten(cfg, T)]
        sk = float(np.mean([d[x]["modell"]["skill"] for x in lab]))
        print(f"  mittlerer Skill {sk:.5f}  "
              f"({(time.time() - t0) / 60:.0f} min)", flush=True)

        if args.ohne_reihen:
            continue
        print(f"Reihen {nm}, Falte {k} ...", flush=True)
        t0 = time.time()
        r, rr = reihen_einer_falte(cfg, vorh[k], ds, geraet, args.workers,
                                   zeiten, k, nm)
        for label, df in r.items():
            df.to_parquet(os.path.join(ziel, "teile",
                                       f"{nm}_L{label}_f{k}.parquet"),
                          index=False)
        for label, df in rr.items():
            df.to_parquet(os.path.join(ziel, "teile",
                                       f"richtung_{nm}_L{label}_f{k}.parquet"),
                          index=False)
        print(f"  {sum(len(x) for x in r.values())} Zeilen, "
              f"{(time.time() - t0) / 60:.0f} min", flush=True)

    if args.phase == "alles":
        zusammenfuehren(cfg, ziel, folds, T, trial)
    else:
        print(f"\nTeilergebnis in {ziel}/teile. Wenn alle "
              f"{2 * len(folds)} Teile da sind: --phase zusammenfuehren")


if __name__ == "__main__":
    main()
