#!/usr/bin/env python3
"""Optuna-HPO fuer TFTImputer auf der Imputationsaufgabe.

Aufbau nach ~/Work/synthetic_re_data_generation/scripts/era5_bc/wp4_hpo_dl.py:
mehrere Worker (einer je GPU) teilen sich eine Study ueber das Storage und
halten an, sobald --target-trials abgeschlossene Trials erreicht sind. Suchraum
in solar_bc/hpo.py.

Aufruf:
    .venv/bin/python scripts/hpo_tft.py --setup
    scripts/run_solar_hpo.sh                 # alle Hosts, alle GPUs
    HOSTS="l2" scripts/run_solar_hpo.sh      # nur lokal

Von Hand, falls einmal ein einzelner Worker gebraucht wird - dann aber JE
WORKER EIN EIGENES --sampler-seed, sonst rechnen zwei dieselbe Konfiguration:
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/hpo_tft.py \
        --target-trials 120 --sampler-seed 1

Je Trial: results/hpo/trial_NNN/{params.json,summary.json,verlauf.csv}


DREI ABWEICHUNGEN VON DER VORLAGE, alle begruendet:

1. **Zielgroesse ist der Skill, nicht der Validierungsverlust.**
   Die Vorlage minimiert den rohen Validierungsverlust. Das geht hier nicht:
   window_len ist eine Suchdimension, und laengere Fenster lassen laengere
   Luecken zu, also waeren die Verluste zwischen Trials nicht vergleichbar.
   Maximiert wird stattdessen der Mittelwert von 1 - RMSE/RMSE_era5 ueber die
   sechs Kombinationen aus {GHI, DHI} x L in {1, 6, 24}. Der Skill normiert
   innerhalb des Trials gegen rohes ERA5 auf EXAKT denselben Positionen und
   ist damit gegen Verschiebungen der Positionsmenge erster Ordnung robust.
   Es ist ausserdem genau die Zahl, die spaeter berichtet wird - die HPO
   optimiert damit die Berichtsgroesse und keinen Stellvertreter.

2. **Die Lueckenverteilung der Bewertung wird auf BEWERTUNG_MAX_SPAN (48 h)
   festgezurrt** (`solar_bc.windows.bewertung_vereinheitlichen`), unabhaengig
   von window_len. Sonst zoege ein 96-h-Fenster im Early Stopping laengere
   Luecken als ein 48-h-Fenster und das Pruning-Signal waere trial-abhaengig
   skaliert. Das Protokoll darf sich nicht mit einem Hyperparameter aendern.
   (Korrigiert docs/auftrag_runde4.md K1: stand hier bis 2026-08-19 als
   "46 h", der tatsaechliche Wert war und ist 48.)


3. **Kreuzvalidierung ueber alle Falten** (neu in v3, --folds).
   v1 lief auf Falte 0 allein. Die Wind-HPO v2 hat gezeigt, was das kostet:
   dort liegen die sechs besten Trials innerhalb von 0.0024 Skillpunkten bei
   einer Faltenstreuung von 0.0013 - auf einer einzelnen Falte haette man die
   Rangfolge fuer bare Muenze genommen, obwohl sie nicht aufloesbar ist. Die
   Zielgroesse ist jetzt das MITTEL ueber die Falten, `skill_streuung_falten`
   laeuft als user_attr mit. Alle Falten trainieren im Gleichschritt, damit
   der an Hyperband gemeldete Zwischenwert schon das Faltenmittel ist.


BEKANNTE UNSCHAERFE, bewusst in Kauf genommen (entschieden 2026-08-17):
Early Stopping laeuft auf demselben Fold, auf dem bewertet wird. Fuer den
Vergleich zwischen Trials folgenlos - alle unterliegen demselben Protokoll -,
fuer eine absolute Leistungsangabe ein optimistischer Bias. Siehe
docs/validierung.md, Abschnitt "Early Stopping auf dem Bewertungsfold".
"""

import argparse
import copy
import hashlib
import json
import os
import re
import sys

import numpy as np
import optuna
import pandas as pd
import torch
# Shared-Memory-Tensoren ueber DATEIEN statt ueber File-Deskriptoren
# austauschen. Ohne diese Zeile bricht jeder Lauf ueber den vollen
# Stationsbestand mit "RuntimeError: Too many open files" ab.
#
# Ursache, nachgemessen am Absturz vom 2026-08-19: die geschichtete
# Bewertung sammelt ALLE Batches in Listen (P/Y/M/ECAMS/EERA5/SI), und
# y, maske, referenz_cams, referenz_era5 und si kommen als
# Shared-Memory-Tensoren aus dem DataLoader - bei der Vorgabestrategie
# 'file_descriptor' haelt jeder davon einen eigenen fd offen, solange die
# Liste ihn referenziert. Bei 94 Stationen x 3000 Fenstern sind das
# 282 000 / 256 = 1100 Batches x 5 Tensoren = rund 5500 fds gegen ein
# weiches Limit von 1024. Im 20-Stationen-Vorlauf waren es 117 Batches,
# also rund 585 fds - deshalb ist der Fehler dort NICHT aufgetreten und
# skaliert erst mit dem Stationsbestand herein.
#
# 'file_system' braucht statt eines fd je Tensor eine Datei in /dev/shm und
# ist damit von der fd-Grenze unabhaengig. Numerisch aendert die Strategie
# nichts - sie betrifft nur den Transportweg zwischen den Worker-Prozessen.
torch.multiprocessing.set_sharing_strategy("file_system")
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from solar_bc.config import load_config  # noqa: E402
from solar_bc.hpo import sample_params, study_name  # noqa: E402
from solar_bc.optuna_robust import (optimize_robust,  # noqa: E402
                                    robustes_storage)
from solar_bc.tft_imputer import TFTImputer, imputations_loss  # noqa: E402
from solar_bc.windows import (FensterDatensatz, bewertung_vereinheitlichen,  # noqa: E402
                              eval_strata_stunden, quellen_aus_config,
                              station_ids)

CONFIG = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
N_STARTUP_TRIALS = 15          # Zufallserkundung, bevor TPE greift
# Schichten mit Kontext plus "voll" = L gleich Fensterlaenge, das
# kontextfreie Regime im Inneren einer gekachelten langen Luecke. Label statt
# Zahl, damit die Spalten unabhaengig von window_len gleich heissen.
# Dynamisch, weil sonst bei window_len 24 die Schicht "24" und "voll"
# dieselbe Groesse waeren und in der Zielfunktion doppelt zaehlten.
# ALLE Laengen hier sind STUNDEN (docs/auftrag_runde2.md Abschnitt 0.1) -
# FensterDatensatz.feste_luecke rechnet intern in Schritte um.
# Die Kandidatenschichten selbst kommen jetzt aus config.yaml
# gaps.eval_strata_hours (docs/auftrag_runde3.md A6) statt hier hartcodiert
# zu stehen - vorher stand dieselbe Liste an drei Stellen im Projekt
# (hpo_tft.py, exp_tft_ablation.py, exp_gnn.py), ohne dass eine Aenderung des
# Config-Schluessels irgendwo ankam.
BEWERTUNG_MAX_SPAN = 48        # Stunden, fest, siehe Abweichung 2 im Modulkopf


def straten(cfg, T_stunden: float):
    """Bewertungsschichten fuer ein Fenster der Laenge T_stunden (Stunden),
    aus config.yaml gaps.eval_strata_hours."""
    s = [(str(L), L) for L in eval_strata_stunden(cfg) if L < T_stunden]
    return s + [("voll", T_stunden)]


def metriken(o, p, e):
    """Generisch fuer EINE Referenz `e`. Wird fuer BEIDE Referenzen (CAMS,
    ERA5) separat aufgerufen (docs/auftrag_runde2.md Abschnitt 0.3) - das ist
    kein Duplikat der Formel, nur ein zweiter Aufruf mit anderem Argument.

    Die vier Groessen mit Unterstrich sind Rohsummen. Sie dienen allein dazu,
    in `bewerte` ueber die Falten EXAKT zu poolen: ein Mittel der Wurzeln ist
    nicht die Wurzel des Mittels, und wer den Skill aus faltengemittelten RMSE
    nachrechnete, bekaeme eine andere Zahl als die berichtete.
    """
    if len(o) < 2:
        return dict(r2=np.nan, rmse=np.nan, rmse_referenz=np.nan, skill=np.nan,
                    n=len(o), _sse=0.0, _sse_ref=0.0, _sum_y=0.0, _sum_y2=0.0)
    sse = float(((o - p) ** 2).sum())
    sse_ref = float(((o - e) ** 2).sum())
    rm = float(np.sqrt(sse / len(o)))
    re_ = float(np.sqrt(sse_ref / len(o)))
    return dict(r2=float(1 - sse / ((o - o.mean()) ** 2).sum()),
                rmse=rm, rmse_referenz=re_,
                skill=float(1 - rm / re_) if re_ > 0 else np.nan, n=len(o),
                _sse=sse, _sse_ref=sse_ref,
                _sum_y=float(o.sum()), _sum_y2=float((o ** 2).sum()))


def hyperband_min_resource(max_resource: int, reduction_factor: int = 3,
                           ziel: int = 8) -> int:
    """min_resource so, dass die Hyperband-Leiter unter max_resource passt.

    Wortgleich aus wind/scripts/hpo_wind_tft.py uebernommen - dieselbe Formel,
    dieselbe Begruendung. Die Sprossen liegen bei `min_resource * rf^k`, die
    Bracketzahl ist `floor(log_rf(max_resource / min_resource)) + 1. Passt die
    oberste Sprosse nicht mehr unter max_resource, faellt ein ganzes Bracket
    weg und die Ueberlebenden laufen den Rest UNGEPRUEFT durch.

    NACHGERECHNET fuer max_resource = 120:
        min_resource 13 -> 3 Brackets, Sprossen 13/39/117
        min_resource 4  -> 4 Brackets, Sprossen 4/12/36/108, danach 12 Epochen
    Gewaehlt wird die Leiter, deren erste Sprosse am naechsten an `ziel` liegt.
    """
    kandidaten = []
    for k in range(1, 9):
        mr = int(max_resource / reduction_factor ** k)
        if mr >= 1:
            kandidaten.append((abs(mr - ziel), -k, mr))
    return max(1, min(kandidaten)[2]) if kandidaten else 1


def baue_falten(cfg, ids, folds, seed, p, fenster_pro_station):
    """Je Falte ein Paar (Trainingsdatensatz, Bewertungsdatensatz).

    KREUZVALIDIERUNG, neu in v3 - uebernommen aus der Wind-HPO v2
    (wind/docs/hpo_bewertung.md). Bis dahin lief die Solar-HPO auf Falte 0
    allein; dort ist der Abstand zwischen den besten Trials kleiner als die
    Streuung ueber die Aufteilung, ohne dass man es sehen koennte.

    Teuer ist nur der ERSTE Aufbau: er liest die Stationsparquets, den
    CAMS-Ring und die Gitterzellen. Die weiteren Falten sind flache Kopien -
    sie teilen alle grossen Arrays und unterscheiden sich einzig in `fold` und
    `modus`, also darin, WELCHE Zielstunden ins Training und welche in die
    Bewertung fallen. Der Speicher waechst dadurch nicht mit der Faltenzahl.
    Das traegt, weil `FensterDatensatz.__getitem__` `self.fold` und
    `self.modus` erst beim Zugriff auswertet (solar_bc/windows.py).
    """
    basis = FensterDatensatz(
        cfg=cfg, ids=ids, fold=folds[0], modus="train",
        k=p["next_n_grid_points"], next_n_stations=p["next_n_stations"],
        window_len=p["window_len"], seed=seed, mit_kc=p["mit_kc"],
        max_fenster_pro_station=fenster_pro_station,
        # Ringradien sind aus p["next_n_grid_points"] abgeleitet
        # (solar_bc.hpo.cams_ring_radien), nicht eigenstaendig gesucht.
        cams_ring=(None if p.get("ring_radien") is None else
                   {"dir": cfg["paths"]["cams_ring"],
                    "punkte": cfg["paths"]["cams_ring_punkte"],
                    "radien": p["ring_radien"]}),
        # Quellenwahl aus config.yaml (features.quellen) statt hart "beide"
        # (docs/auftrag_tft_quellen.md Aufgabe A). Der Schluessel gilt fuer
        # die GANZE Study und steht deshalb auch im Study-Namen
        # (solar_bc.hpo.study_name) - Trials verschiedener Quellen sind nicht
        # vergleichbar, sie haben verschieden breite Eingaenge und
        # verschiedene Parametersaetze.
        quellen=p["quellen"])
    paare = []
    for k in folds:
        tr = copy.copy(basis)
        tr.fold, tr.modus = k, "train"
        ev = copy.copy(basis)
        ev.fold, ev.modus = k, "eval"
        # Lueckenverteilung des Bewertungsdatensatzes auf BEWERTUNG_MAX_SPAN
        # festzurren, damit das Early-Stopping-Signal ueber window_len hinweg
        # vergleichbar bleibt (window_len ist eine Suchdimension). Die
        # Umrechnung Stunden->Schritte passiert in
        # bewertung_vereinheitlichen selbst, und sie arbeitet auf der KOPIE -
        # der Trainingsdatensatz behaelt die volle Verteilung.
        paare.append((tr, bewertung_vereinheitlichen(cfg, ev,
                                                     BEWERTUNG_MAX_SPAN)))
    return paare


def baue_schedule(optim, art, max_epochen):
    """Lernratenplan. Bis 2026-08-17 gab es gar keinen.

    plateau haengt am Validierungsverlust und braucht deshalb ein Argument in
    step(); die beiden anderen nicht. Der Aufrufer unterscheidet das ueber
    `braucht_val`.
    """
    if art == "cosine":
        # eta_min statt 0: bei T_max = max_epochen liefe die Lernrate sonst
        # exakt auf null und die letzte Epoche waere wirkungslos.
        lr0 = optim.param_groups[0]["lr"]
        return (torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, T_max=max_epochen, eta_min=lr0 * 0.01), False)
    if art == "plateau":
        return (torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, mode="min", factor=0.5, patience=2), True)
    return (None, False)


def baue_modell_leer(basis, p, geraet, seed):
    """EIN TFTImputer aus (Datensatz, Parametersatz).

    Herausgezogen am 2026-09-03 aus `trainiere`, damit `impute_solar.py` ein
    gesichertes Modell laden kann, ohne den Aufbau zu kopieren. Waere er
    kopiert, brauchte jede spaetere Aenderung an n_targets, Statik oder
    Einbettungsbreite zwei Stellen und faende eine nicht - und der Fehler
    faellt nicht auf, weil beide Wege plausible Zahlen liefern. Dieselbe
    Begruendung wie bei `modellbauer` auf der Windseite.

    `trainiere` ruft es unveraendert auf; am Verhalten aendert sich nichts.
    """
    # Gleicher Seed vor jedem Modell: die Falten sollen sich durch die
    # DATEN unterscheiden, nicht durch die Initialisierung.
    torch.manual_seed(seed)
    return TFTImputer(
        n_vars=basis.n_vars, hidden_dim=p["hidden_dim"],
        num_heads=p["num_heads"], n_stations=len(basis.stationen),
        static_dim=0, dropout=p["dropout"],
        station_embedding_dim=p["station_embedding_dim"],
        num_rnn_layers=p["num_rnn_layers"], n_targets=2, kausal=False,
    ).to(geraet)


def modell_aus_checkpoint(ds, p, ck, geraet, seed):
    """(modell, mu, sd) aus einem gesicherten state_dict.

    mu und sd kommen AUS DEM CHECKPOINT, nicht aus dem frisch gebauten
    Datensatz: sie sind Trainingsgroessen. Ein Datensatz mit anderer
    Stationsmenge oder anderem Zeitraum lieferte andere Werte, und die
    Vorhersage waere still um einen Faktor daneben.
    """
    modell = baue_modell_leer(ds, p, geraet, seed)
    modell.load_state_dict(ck["state_dict"])
    mu = torch.tensor(ck["obs_mu"], device=geraet)
    sd = torch.tensor(ck["obs_sd"], device=geraet)
    return modell, mu, sd


def trainiere(cfg, paare, p, geraet, seed, max_epochen, geduld, workers,
              melde=None):
    """Trainiert EIN Modell JE FALTE, im Gleichschritt.

    Alle Falten durchlaufen dieselbe Epoche, bevor der gemeinsame
    Validierungsverlust gebildet wird. Das ist der Grund fuer den
    Gleichschritt statt "erst Falte 0 fertig, dann Falte 1": nur so ist der an
    Hyperband gemeldete Zwischenwert schon das Faltenmittel und nicht die Zahl
    einer einzigen Falte. Sonst pruente Hyperband auf einem Signal, das die
    Zielgroesse gar nicht misst.

    Zwei Dinge halten die Falten VERGLEICHBAR - sie sollen sich einzig durch
    die Aufteilung unterscheiden, nicht durch Zufall:

    * **Gleiche Startgewichte.** `torch.manual_seed(seed)` vor JEDEM Modell.
    * **Gleiche Fenster und gleiche Dropout-Masken je Epoche.** Der globale
      RNG wird VOR JEDER FALTE auf denselben Wert gesetzt. Ohne das ziehen die
      Falten nacheinander aus demselben Strom, bekommen verschiedene
      Shuffle-Reihenfolgen und verschiedene Dropout-Masken - und die Streuung
      ueber die Falten, wegen der ueberhaupt kreuzvalidiert wird, waere nicht
      mehr interpretierbar. Die Epoche geht in den Seed ein, damit sich die
      Ziehung ueber die Epochen trotzdem aendert.

    `persistent_workers` bleibt aus: bei drei Falten haelt jeder Worker sonst
    3 x (Trainings- + Bewertungs-)Loader-Prozesse am Leben. Da immer nur EINE
    Falte aktiv ist, kostet das Neuforken je Epoche wenig und spart den
    Grossteil der Prozesse.
    """
    basis = paare[0][0]
    mu = torch.tensor(basis.obs_mu, device=geraet)
    sd = torch.tensor(basis.obs_sd, device=geraet)

    def baue_modell():
        return baue_modell_leer(basis, p, geraet, seed)

    modelle, optims, planer_l, lade_tr_l, lade_ev_l = [], [], [], [], []
    for ds_tr, ds_ev in paare:
        m = baue_modell()
        modelle.append(m)
        o = torch.optim.AdamW(m.parameters(), lr=p["lr"],
                              weight_decay=p["weight_decay"])
        optims.append(o)
        planer_l.append(baue_schedule(o, p["lr_schedule"], max_epochen))
        lade_tr_l.append(DataLoader(ds_tr, batch_size=p["batch_size"],
                                    shuffle=True, num_workers=workers,
                                    drop_last=True))
        lade_ev_l.append(DataLoader(ds_ev, batch_size=256,
                                    num_workers=workers))

    bestes, beste_ep, seit, zustaende = float("inf"), 0, 0, None
    verlauf = []
    for ep in range(1, max_epochen + 1):
        vals = []
        for k in range(len(paare)):
            torch.manual_seed(seed * 100003 + ep)
            modelle[k].train()
            for x, y, mk, rk, si, _, _, _ in lade_tr_l[k]:
                pred = modelle[k](x.to(geraet), si.to(geraet)) * sd + mu
                v, _ = imputations_loss(pred, y.to(geraet), mk.to(geraet),
                                        rk.to(geraet), w_rekon=p["w_rekon"],
                                        w_konsistenz=p["w_konsistenz"])
                optims[k].zero_grad()
                v.backward()
                torch.nn.utils.clip_grad_norm_(modelle[k].parameters(),
                                               p["grad_clip"])
                optims[k].step()

            modelle[k].eval()
            summe, anz = 0.0, 0
            with torch.no_grad():
                for x, y, mk, rk, si, _, _, _ in lade_ev_l[k]:
                    pr = modelle[k](x.to(geraet), si.to(geraet)) * sd + mu
                    # w_rekon/w_konsistenz bewusst 0: der Validierungsverlust
                    # misst allein die Imputation und bleibt so zwischen
                    # Trials vergleichbar, obwohl die Gewichte gesucht werden.
                    v, _ = imputations_loss(pr, y.to(geraet), mk.to(geraet),
                                            rk.to(geraet), w_rekon=0.0,
                                            w_konsistenz=0.0)
                    summe += float(v) * len(x)
                    anz += len(x)
            vals.append(summe / max(anz, 1))

        # MITTEL ueber die Falten - die Groesse, auf der sowohl das Early
        # Stopping als auch Hyperband arbeiten.
        val = float(np.mean(vals))
        for k, (planer, braucht_val) in enumerate(planer_l):
            if planer is not None:
                planer.step(vals[k]) if braucht_val else planer.step()
        # Lernrate JE FALTE: bei lr_schedule="plateau" laufen die Falten
        # auseinander, weil jede ihren eigenen Verlust sieht. Eine einzelne
        # lr-Spalte waere dann nicht repraesentativ. ACHTUNG: der Wert steht
        # NACH planer.step(), Zeile e zeigt also die Lernrate fuer Epoche e+1.
        verlauf.append({"epoche": ep, "val": val,
                        **{f"val_falte{k}": v for k, v in enumerate(vals)},
                        "val_streuung": float(np.std(vals)),
                        **{f"lr_falte{k}": o.param_groups[0]["lr"]
                           for k, o in enumerate(optims)}})
        if melde is not None:
            melde(ep, val)
        if val < bestes - 1e-4:
            bestes, beste_ep, seit = val, ep, 0
            zustaende = [{kk: q.detach().clone()
                          for kk, q in m.state_dict().items()}
                         for m in modelle]
        else:
            seit += 1
            if seit >= geduld:
                break
    if zustaende is None:
        # Nur erreichbar, wenn keine Epoche je eine Verbesserung gegen inf
        # lieferte (NaN-Verlust). Ohne die Wache liefen UNTRAINIERTE Modelle
        # in die Bewertung und der Trial schloesse mit einer Zufallszahl ab.
        raise optuna.TrialPruned()
    for m, z in zip(modelle, zustaende):
        m.load_state_dict(z)
        m.eval()
    return modelle, mu, sd, bestes, beste_ep, pd.DataFrame(verlauf)


def bewerte_falte(cfg, modell, ds_ev, mu, sd, geraet, workers):
    """EINE Falte, geschichtet nach Lueckenlaenge, gegen BEIDE Referenzen
    (CAMS und ERA5) auf denselben Positionen (docs/auftrag_runde2.md
    Abschnitt 0.3). aus[(ziel, label)] ist ein Dict
    {"cams": {...}, "era5": {...}}."""
    modell.eval()
    aus = {}
    for label, L in straten(cfg, ds_ev.fenster_stunden):
        ds_ev.feste_luecke = L
        lv = DataLoader(ds_ev, batch_size=256, num_workers=workers)
        P, Y, ECAMS, EERA5, M = [], [], [], [], []
        with torch.no_grad():
            for x, y, mk, _, si, _, cams, era5 in lv:
                P.append((modell(x.to(geraet), si.to(geraet)) * sd + mu).cpu())
                # .clone() ist hier NICHT kosmetisch, seit 2026-09-03.
                #
                # y, mk, cams und era5 kommen unveraendert aus den
                # Worker-Prozessen und liegen im GETEILTEN Speicher - je
                # Tensor ein eigenes Mapping (sharing_strategy
                # "file_system"). Werden sie roh in diese Listen gehaengt,
                # bleibt jedes Mapping bis zum torch.cat am Ende bestehen.
                #
                # Bei 4.46 Mio. Fenstern sind das 17400 Batches mal vier
                # Tensoren, also rund 70000 gleichzeitige Mappings gegen ein
                # vm.max_map_count von 65530. Der Lauf stirbt dann mitten in
                # der Bewertung mit
                #
                #   RuntimeError: unable to mmap ... Cannot allocate memory
                #
                # was nach Speichermangel aussieht und keiner ist: freier RAM
                # und freies /dev/shm sagen beide nichts ueber die Zahl der
                # Mappings. Mit --fenster-pro-station 1500 blieb es unter der
                # Grenze, deshalb ist es erst beim ersten Lauf ueber ALLE
                # Fenster aufgetreten.
                #
                # .clone() zieht die Daten in normalen Prozessspeicher, das
                # Mapping wird sofort wieder freigegeben. P braucht es nicht -
                # der Tensor entsteht frisch auf der GPU.
                Y.append(y.clone()); M.append(mk.clone())
                ECAMS.append(cams.clone()); EERA5.append(era5.clone())
        P, Y, M = torch.cat(P), torch.cat(Y), torch.cat(M)
        ECAMS, EERA5 = torch.cat(ECAMS), torch.cat(EERA5)
        for zi, ziel in enumerate(("ghi", "dhi")):
            m = M[..., zi]
            aus[(ziel, label)] = {
                "cams": metriken(Y[..., zi][m].numpy(), P[..., zi][m].numpy(),
                                 ECAMS[..., zi][m].numpy()),
                "era5": metriken(Y[..., zi][m].numpy(), P[..., zi][m].numpy(),
                                 EERA5[..., zi][m].numpy()),
            }
    ds_ev.feste_luecke = None
    return aus


def bewerte(cfg, modelle, paare, mu, sd, geraet, workers):
    """Kreuzvalidierte Bewertung: jede Falte mit IHREM Modell auf IHREN
    Bewertungspositionen, danach Mittel und Streuung ueber die Falten.

    Gemittelt wird ueber die FALTEN, nicht ueber zusammengeworfene Positionen.
    Beides waere fuer den Mittelwert fast gleich, aber nur so bekommt man die
    Streuung - und die ist der eigentliche Grund, warum hier kreuzvalidiert
    wird: sie sagt, wie stark die Berichtszahl an der Aufteilung haengt. Genau
    diese Zahl fehlte der Wind-HPO v1 und liess dort eine Rangfolge entstehen,
    die keine war.

    RMSE und R2 werden dagegen EXAKT aus den Fehlerquadratsummen gepoolt, denn
    ein Mittel der Wurzeln ist nicht die Wurzel des Mittels. `n` wird
    SUMMIERT: die Zahl bewerteter Positionen ist ueber die Falten additiv.
    """
    je_falte = [bewerte_falte(cfg, m, ds_ev, mu, sd, geraet, workers)
                for m, (_, ds_ev) in zip(modelle, paare)]
    aus = {}
    for schluessel in je_falte[0]:
        aus[schluessel] = {}
        for quelle in je_falte[0][schluessel]:
            w = [f[schluessel][quelle] for f in je_falte]
            n = float(sum(x["n"] for x in w))
            sse = sum(x["_sse"] for x in w)
            sse_ref = sum(x["_sse_ref"] for x in w)
            sy, sy2 = sum(x["_sum_y"] for x in w), sum(x["_sum_y2"] for x in w)
            sst = sy2 - sy * sy / n if n > 0 else 0.0
            skills = [x["skill"] for x in w]
            aus[schluessel][quelle] = {
                "rmse": float(np.sqrt(sse / n)) if n > 0 else np.nan,
                "rmse_referenz": (float(np.sqrt(sse_ref / n)) if n > 0
                                  else np.nan),
                "r2": float(1 - sse / sst) if sst > 0 else np.nan,
                "n": n,
                # SKILL bleibt das MITTEL UEBER DIE FALTEN - das ist die
                # definierte Zielgroesse: jede Falte ist eine eigene
                # Schaetzung, und nur so hat die Streuung darunter eine
                # Bedeutung. Der gepoolte Skill laeuft daneben mit, damit der
                # Unterschied sichtbar bleibt statt still zu verwirren.
                "skill": float(np.mean(skills)),
                "skill_streuung": float(np.std(skills)),
                "skill_gepoolt": (float(1 - np.sqrt(sse / sse_ref))
                                  if sse_ref > 0 else np.nan),
            }
    return aus


def make_objective(cfg, ids, args, geraet):
    seed = cfg["cv"]["seed"]
    zwischen = {}          # (k, n_nachbarn, window_len) -> (ds_tr, ds_ev)

    quellen = quellen_aus_config(cfg)

    def objective(trial: optuna.Trial) -> float:
        p = sample_params(trial, quellen=quellen)
        print(f"[{study_name(quellen=quellen)}] Trial {trial.number}: {p}",
              flush=True)

        # ALLE Groessen, die den Datensatz veraendern - sonst wuerde ein
        # falsch gebauter Datensatz stillschweigend wiederverwendet.
        # quellen gehoert dazu, obwohl es je Study konstant ist: der Cache
        # ueberlebt sonst eine Config-Aenderung waehrend eines laufenden
        # Workers und liefert still den Datensatz der alten Quelle.
        schluessel = (p["next_n_grid_points"], p["next_n_stations"],
                      p["window_len"], p["mit_kc"], p["quellen"],
                      tuple(p["ring_radien"] or ()))
        if schluessel not in zwischen:
            zwischen.clear()          # Datensaetze sind gross - nur einer
            zwischen[schluessel] = baue_falten(
                cfg, ids, args.folds, seed, p, args.fenster_pro_station)
        paare = zwischen[schluessel]
        ds_ev0 = paare[0][1]

        # Verzeichnis = STUDY-NAME. Bis 2026-08-27 stand hier die
        # STUDY_VERSION; die gibt es nicht mehr, und der Study-Name ist
        # ohnehin der bessere Schluessel - er ist genau das, wonach man die
        # Artefakte spaeter sucht.
        ziel_dir = os.path.join(cfg["_basis"], "results",
                                study_name(quellen=quellen),
                                f"trial_{trial.number:03d}")
        os.makedirs(ziel_dir, exist_ok=True)
        with open(os.path.join(ziel_dir, "params.json"), "w") as f:
            json.dump(p, f, indent=1)

        def melde(ep, val):
            # NEGIERT - Fehlerkorrektur vom 2026-08-24, gefunden an der
            # Wind-HPO (wind/docs/hpo_bewertung.md 2).
            #
            # Die Study laeuft auf direction="maximize" (Zielgroesse ist der
            # Skill, Zeile "return wert"). Optunas Pruner vergleichen die
            # gemeldeten Zwischenwerte IN DER RICHTUNG DER STUDY - bei
            # "maximize" gilt also groesser = besser. `val` ist aber ein
            # Huber-VERLUST, bei dem kleiner = besser ist. Ungenegiert prunt
            # der Pruner damit genau die Trials, die am besten laufen.
            #
            # In der Wind-HPO v1 ist das nachweislich passiert: alle sechs
            # gepruneten Trials lagen ueber dem Median, zwei davon besser als
            # 100 % der abgeschlossenen. Diese Study hier hatte zum Zeitpunkt
            # der Korrektur noch 0 Trials - der Fehler ist also nie wirksam
            # geworden.
            trial.report(-val, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()

        modelle, mu, sd, bestes, beste_ep, verlauf = trainiere(
            cfg, paare, p, geraet, seed, args.max_epochen, args.geduld,
            args.workers, melde=melde)
        verlauf.to_csv(os.path.join(ziel_dir, "verlauf.csv"), index=False)

        aus = bewerte(cfg, modelle, paare, mu, sd, geraet, args.workers)
        # Zielgroesse = mittlerer Skill GEGEN CAMS ueber GHI/DHI x den
        # Schichten aus gaps.eval_strata_hours, die kuerzer sind als das
        # Fenster, plus "voll". Bei window_len 24 und [1,3,6,12,24] sind
        # das 1/3/6/12/voll, also 2 x 5 = 10 Zahlen. (Stand bis
        # 2026-08-27 hier "1/6/24/voll" - das war seit der Umstellung auf
        # den Config-Schluessel falsch.)
        # CAMS ist seit docs/auftrag_runde2.md Abschnitt 0.3 die Messlatte;
        # ERA5 laeuft in aus[...]["era5"] als Anbindung an die bisherigen
        # Experimente mit, geht aber nicht in die Optimierung ein. "voll" ist
        # bewusst drin: 77 % der real ausgefallenen Stunden liegen in
        # Bloecken ueber 48 h, deren Inneres beim Kacheln kontextfrei ist.
        # Ohne dieses Stratum optimierte die HPO nur den kurzen Fall.
        skills = [aus[(z, lab)]["cams"]["skill"]
                  for z in ("ghi", "dhi")
                  for lab, _ in straten(cfg, ds_ev0.fenster_stunden)]
        if not np.all(np.isfinite(skills)):
            raise optuna.TrialPruned()   # leere Maske -> kein verwertbarer Wert
        wert = float(np.mean(skills))

        npar = sum(q.numel() for q in modelle[0].parameters())
        trial.set_user_attr("beste_epoche", beste_ep)
        trial.set_user_attr("val_loss", bestes)
        trial.set_user_attr("n_params", npar)
        trial.set_user_attr("folds", list(args.folds))
        # Streuung der Zielgroesse ueber die Falten. DIE Zahl, an der man
        # ablesen kann, ob ein Vorsprung in der Rangliste ueberhaupt
        # aufloesbar ist - ohne sie entsteht eine Rangfolge, die keine ist
        # (wind/docs/hpo_bewertung.md, Wind-HPO v2 Top-6).
        streu = [aus[(z, lab)]["cams"]["skill_streuung"]
                 for z in ("ghi", "dhi")
                 for lab, _ in straten(cfg, ds_ev0.fenster_stunden)]
        trial.set_user_attr("skill_streuung_falten", float(np.mean(streu)))
        trial.set_user_attr("ziel_dir", ziel_dir)
        for (z, L), qm in aus.items():
            # rmse (Modellvorhersage gegen Messung) ist unabhaengig von der
            # Referenz - identisch fuer cams/era5, deshalb nur einmal
            # geloggt statt wie bis 2026-08-19 (docs/auftrag_runde3.md A8)
            # unter zwei quelle-Suffixen mit identischem Wert.
            trial.set_user_attr(f"{z}_rmse_modell_L{L}",
                                next(iter(qm.values()))["rmse"])
            for quelle, m in qm.items():
                trial.set_user_attr(f"{z}_skill_{quelle}_L{L}", m["skill"])
                trial.set_user_attr(f"{z}_rmse_referenz_{quelle}_L{L}",
                                    m["rmse_referenz"])

        with open(os.path.join(ziel_dir, "summary.json"), "w") as f:
            json.dump({"trial": trial.number, **p, "skill_mittel_cams": wert,
                       "beste_epoche": beste_ep, "val_loss": bestes,
                       "n_params": npar,
                       **{f"{z}_{kk}_{quelle}_L{L}": vv
                          for (z, L), qm in aus.items()
                          for quelle, m in qm.items()
                          for kk, vv in m.items()}}, f, indent=1)
        print(f"  Trial {trial.number}: Skill {wert:.4f} +- "
              f"{np.mean(streu):.4f} ueber {len(paare)} Falten  "
              f"({npar/1000:.0f}k Parameter, Epoche {beste_ep})", flush=True)
        return wert

    return objective


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--setup", action="store_true",
                    help="Study anlegen und beenden")
    ap.add_argument("--target-trials", type=int, default=None,
                    help="abgeschlossene Trials der Study insgesamt "
                         "(Default: hpo.n_trials aus der config)")
    ap.add_argument("--storage", default=None,
                    help="Optuna-Storage-URL; Default $OPTUNA_STORAGE, sonst "
                         "SQLite unter results/")
    ap.add_argument("--n-stations", type=int, default=0, help="0 = alle 94")
    ap.add_argument("--fenster-pro-station", type=int, default=1500)
    # 120 statt der 40 aus v1. Die 40 sind KEIN gemessener Wert - die Study
    # v1 hat nie einen Trial gerechnet, die Zahl stammt aus der Vorlage. Mit
    # Hyperband kostet ein hoher Deckel wenig: die Leiter gibt allen Trials
    # wenig Budget und nur den Ueberlebenden viel. Die Wind-HPO v2 hat bei
    # Deckel 200 als beste Epoche Median 60 und Maximum 109 gemessen, also
    # deutlich mehr als 40 - ein zu knapper Deckel schneidet genau die
    # Trials ab, die noch besser wuerden.
    ap.add_argument("--max-epochen", type=int, default=120)
    ap.add_argument("--min-resource", type=int, default=None,
                    help="erste Hyperband-Sprosse. Vorgabe: automatisch so, "
                         "dass die Leiter unter --max-epochen passt "
                         "(120 -> 4, Sprossen 4/12/36/108).")
    ap.add_argument("--geduld", type=int, default=4)
    # KREUZVALIDIERUNG, neu in v3. v1 lief auf Falte 0 allein, nach dem
    # Protokoll aus docs/validierung.md. Die Wind-HPO v2 hat gezeigt, warum
    # das zu wenig ist: dort liegen die sechs besten Trials innerhalb von
    # 0.0024 Skillpunkten bei einer Faltenstreuung von 0.0013 - auf EINER
    # Falte haette man die Rangfolge fuer bare Muenze genommen.
    ap.add_argument("--folds", default="alle",
                    help="Falten der Kreuzvalidierung: 'alle' (Vorgabe, aus "
                         "cv.n_folds) oder eine Liste wie '0,1'.")
    ap.add_argument("--workers", type=int, default=4,
                    help="DataLoader-Prozesse je Falte")
    ap.add_argument("--sampler-seed", type=int, default=None,
                    help="Seed des TPE-Samplers. MUSS sich zwischen parallel "
                         "laufenden Workern UNTERSCHEIDEN. Der Sampler-RNG "
                         "lebt im Prozess, nicht im Storage: mit demselben "
                         "Seed ziehen zwei Worker in der Zufallsphase "
                         "(n_startup_trials) exakt dieselben Konfigurationen "
                         "und rechnen sie doppelt. Vorgabe: aus Hostname und "
                         "CUDA_VISIBLE_DEVICES abgeleitet, damit ein "
                         "vergessenes Flag nicht still Arbeit verdoppelt.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["_basis"] = os.path.dirname(os.path.abspath(args.config))
    ziel = args.target_trials or cfg["hpo"]["n_trials"]
    storage = (args.storage or os.environ.get("OPTUNA_STORAGE")
               or "sqlite:///" + os.path.join(cfg["_basis"], "results",
                                              study_name() + ".db"))
    # Nicht die nackte URL: ein Neustart der PostgreSQL hat am
    # 2026-08-30 alle 26 Wind-Worker getoetet. Siehe
    # solar_bc/optuna_robust.py - der Fehler tritt hier genauso auf.
    roh_url = storage
    storage = robustes_storage(storage)
    os.makedirs(os.path.join(cfg["_basis"], "results"), exist_ok=True)

    args.folds = (list(range(cfg["cv"]["n_folds"])) if args.folds == "alle"
                  else [int(x) for x in str(args.folds).split(",") if x != ""])
    if not args.folds or any(not 0 <= k < cfg["cv"]["n_folds"]
                             for k in args.folds):
        raise SystemExit(f"--folds {args.folds} liegt ausserhalb von "
                         f"0..{cfg['cv']['n_folds'] - 1}")
    if len(set(args.folds)) != len(args.folds):
        raise SystemExit(f"--folds {args.folds} enthaelt Doppelte - dieselbe "
                         "Falte zweimal zu trainieren kostet Rechenzeit und "
                         "taeuscht eine Streuung vor, die keine ist.")
    min_res = (args.min_resource if args.min_resource
               else hyperband_min_resource(args.max_epochen))
    # Sampler-Seed je Worker verschieden, ohne dass jemand daran denken muss.
    # Aus Hostname und sichtbarer GPU ist er per Konstruktion eindeutig.
    if args.sampler_seed is not None:
        sampler_seed = args.sampler_seed
    else:
        roh = (f"{os.uname().nodename}|"
               f"{os.environ.get('CUDA_VISIBLE_DEVICES', '')}").encode()
        sampler_seed = int.from_bytes(
            hashlib.blake2b(roh, digest_size=4).digest(), "little")

    quellen = quellen_aus_config(cfg)
    study = optuna.create_study(
        study_name=study_name(quellen=quellen), storage=storage,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(n_startup_trials=N_STARTUP_TRIALS,
                                           seed=sampler_seed),
        # Hyperband statt MedianPruner: der Median-Vergleich gibt jedem Trial
        # dasselbe Budget, bis er greift. Hyperband gibt allen wenig und nur
        # den Ueberlebenden viel - genau die Konstruktion, die ein langes
        # Epochenbudget bezahlbar macht (--max-epochen 120 statt 40).
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=min_res, max_resource=args.max_epochen,
            reduction_factor=3),
        load_if_exists=True)

    # Hyperband partitioniert die Study in Brackets, deren ANZAHL von
    # max_resource abhaengt. Zwei Worker mit verschiedenem --max-epochen
    # wuerden dieselbe Study verschieden aufteilen. Ebenso die Faltenmenge:
    # die Zielgroesse ist das Mittel ueber die Falten, verschiedene Mengen
    # ergeben unvergleichbare Werte. Beides wird beim ersten Worker
    # festgeschrieben.
    fest = study.user_attrs.get("max_epochen")
    if fest is None:
        study.set_user_attr("max_epochen", args.max_epochen)
        study.set_user_attr("folds", list(args.folds))
        study.set_user_attr("fenster_pro_station", args.fenster_pro_station)
    fest_f = study.user_attrs.get("folds")
    if fest_f is not None and list(fest_f) != list(args.folds):
        raise SystemExit(
            f"--folds {args.folds}, aber die Study '{study.study_name}' "
            f"laeuft mit {fest_f}. Die Zielgroesse ist das Mittel ueber die "
            "Falten - verschiedene Faltenmengen ergeben unvergleichbare "
            "Werte in derselben Study.")
    if fest is not None and fest != args.max_epochen:
        raise SystemExit(
            f"--max-epochen {args.max_epochen}, aber die Study "
            f"'{study.study_name}' laeuft mit {fest}. Verschiedene Werte "
            "zerlegen die Sprossenvergleiche. Entweder denselben Wert "
            "benutzen oder die Study loeschen und neu anlegen - seit "
            "2026-08-27 gibt es keinen Versionszaehler mehr, der das von "
            "selbst trennt (solar_bc.hpo.study_name).")

    if args.setup:
        sprossen = [min_res * 3 ** k for k in range(9)
                    if min_res * 3 ** k <= args.max_epochen]
        print(f"{study.study_name}: bereit ({len(study.trials)} Trials)")
        print(f"features.quellen: {quellen}")
        print(f"Falten:           {args.folds}")
        print(f"Epochen:          Deckel {args.max_epochen}, "
              f"Hyperband-Sprossen {'/'.join(str(x) for x in sprossen)}")
        print(f"Sampler-Seed:     {sampler_seed}"
              + ("" if args.sampler_seed is not None
                 else "  (aus Hostname + CUDA_VISIBLE_DEVICES)"))
        # Nicht das Storage-Objekt und nicht die rohe URL - da steht das
        # Passwort drin, und --setup laeuft in ein Logfile.
        print("Storage: " + re.sub(r"//[^@]*@", "//***@", roh_url))
        return

    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    ids = station_ids(cfg)
    if args.n_stations:
        ids = ids[: args.n_stations]
    print(f"Geraet {geraet}   Stationen {len(ids)}   Falten {args.folds}   "
          f"Ziel {ziel} Trials", flush=True)

    def stop_wenn_erreicht(st: optuna.Study, _t):
        n = len(st.get_trials(deepcopy=False,
                              states=(optuna.trial.TrialState.COMPLETE,)))
        if n >= ziel:
            st.stop()

    # Laufzeitfehler eines Trials (etwa OOM bei hidden 128 x window 96 x
    # batch 256) duerfen den Worker nicht beenden - Optuna markiert FAIL.
    # optimize_robust statt study.optimize: `catch` faengt nur, was IN der
    # Zielfunktion fliegt. Ein StorageInternalError entsteht in Optunas
    # _tell-Phase und beendete am 2026-08-30 alle 26 Wind-Worker.
    optimize_robust(study, make_objective(cfg, ids, args, geraet),
                    n_trials=ziel, gc_after_trial=True,
                    callbacks=[stop_wenn_erreicht],
                    catch=(RuntimeError, ValueError))
    # `study.best_value` wirft ValueError, wenn (noch) kein Trial COMPLETE
    # ist - etwa wenn dieser Worker nur geprunte Trials hatte oder ein anderer
    # das Ziel vorher erreicht hat. Der Worker haette dann nach vollstaendiger
    # Arbeit einen Traceback hinterlassen.
    fertig = study.get_trials(deepcopy=False,
                              states=(optuna.trial.TrialState.COMPLETE,))
    if fertig:
        print(f"Worker fertig. Beste: {study.best_value:.4f} "
              f"{study.best_params}")
    else:
        print("Worker fertig. Noch kein abgeschlossener Trial in der Study.")


if __name__ == "__main__":
    main()
