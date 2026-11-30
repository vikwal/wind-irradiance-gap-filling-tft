#!/usr/bin/env python3
"""Optuna-HPO fuer die Wind-Imputation.

Aufbau nach scripts/hpo_tft.py (Solar), das seinerseits era5_bc/wp4_hpo_dl.py
folgt: mehrere Worker (einer je GPU) teilen sich eine Study ueber das Storage
und halten an, sobald --target-trials abgeschlossene Trials erreicht sind.
Suchraum in wind_bc/hpo.py.

Aufruf:
    wind/scripts/run_wind_hpo.sh           # alle drei Hosts, 12 Worker
    HOSTS=l2 wind/scripts/run_wind_hpo.sh  # nur lokal

Zwei Groessen, bei denen die Worker genau umgekehrt zueinander
stehen muessen:
  --sampler-seed  MUSS je Worker VERSCHIEDEN sein. Wird sonst aus
                  Hostname und sichtbarer GPU abgeleitet, also von
                  selbst eindeutig.
  --max-epochen   MUSS auf allen Workern GLEICH sein. Hyperband teilt
                  die Study nach max_resource in Brackets;
                  verschiedene Werte zerlegen die Sprossenvergleiche.
                  Wird gegen study.user_attrs geprueft.

Je Trial, auf dem GETEILTEN Speicher (alle drei Hosts sehen ihn):
    $WIND_DATEN_WURZEL/synthetic/wind_bc/hpo/v2/trial_NNN/
        {params.json, summary.json, verlauf.csv}


## Was v2 gegenueber v1 aendert (2026-08-24)

Auswertung von v1 in wind/docs/hpo_bewertung.md. Vier Aenderungen, alle
dort gemessen begruendet:

1. **KEINE Fensterkappe mehr, Epochen 30 -> 72, Geduld 3 -> 8.**
   v1 lief mit 600 Fenstern je Station und sah damit nur rund 26-30 % der
   verfuegbaren Trainingszielstunden; bei 15 der 20 besten Trials lag die
   beste Epoche bei 29 oder 30, also am Anschlag. In v2 steht der VOLLE
   Bestand zur Verfuegung (~26 430 Startpunkte je Station, 5.35 Mio.
   insgesamt, --fenster-pro-station 0), und die Epochenlaenge steuert
   --fenster-je-epoche: je Epoche wird daraus frisch gezogen. Ein voller
   Durchlauf dauerte sonst 72 Minuten, und Early Stopping wie Hyperband
   haetten genau diese Aufloesung.

   72 Epochen, nicht 70: die Bracketzahl von Hyperband ist
   floor(log_3(max_resource / min_resource)) + 1, mit min_resource 8 also
   2 bei 70 und 3 bei 72. Zwei Epochen mehr verdoppeln die
   Pruning-Aufloesung (Sprossen 8/24/72 statt nur 8/24).

2. **Masken-Augmentierung im Training** (wind_bc/windows.py::setze_epoche).
   Bis v1 bekam dasselbe Fenster in JEDER Epoche dieselbe Luecke; das Modell
   sah 30 Epochen lang exakt dieselben Zielstunden. Jetzt geht die Epoche in
   den Masken-Seed ein - aber NUR im Training. Bewertung und Testlauf bleiben
   bitgleich zu v1, sonst waeren die Zahlen der Ablation nicht mehr
   vergleichbar.

3. **Hyperband statt MedianPruner, und das Vorzeichen korrigiert.** v1 hat
   6 von 112 Trials gestoppt (5.4 %), alle bei Epoche 5, danach nie wieder.
   Schlimmer: es traf die FALSCHEN. Die Study laeuft auf
   direction="maximize", gemeldet wurde aber ein Verlust - der Pruner hat
   damit die BESTEN Trials abgebrochen (zwei davon liefen besser als 100 %
   der spaeter abgeschlossenen). Behoben mit trial.report(-val, ep). Ohne
   diese Korrektur waere Hyperband katastrophal gewesen: er haette das
   verkehrte Vorzeichen an JEDER Sprosse systematisch angewandt.

4. **Das Budget steht jetzt am Trial.** In v1 landeten --fenster-pro-station,
   --max-epochen, --geduld und --fold nirgends in der DB; da die
   Trial-Verzeichnisse zudem auf einem anderen Host lagen, war aus der Study
   allein nicht rekonstruierbar, womit gerechnet worden war.

Der Suchraum selbst ist in wind_bc/hpo.py verengt worden: `w_stark` und
`w_rekon` sind aus v1 beantwortet und festgenagelt, fuenf Achsen waren an
ihrem Rand haengengeblieben und sind dort geoeffnet.


DREI ABWEICHUNGEN VON DER SOLAR-VORLAGE, alle begruendet:

1. **Zielgroesse ist der Skill gegen ROHES ERA5**, nicht gegen CAMS. Bei Wind
   gibt es keine zweite unabhaengige Beobachtungsquelle; rohes ERA5 ist die
   einzige Referenz, gegen die auch alle Baselines normiert sind
   (wind/docs/daten.md 5). Der Abstand zum staerksten punktweisen Gegner -
   dem globalen Boosting - laeuft als user_attr mit, geht aber nicht in die
   Optimierung ein: er haengt an einem separat gefitteten Modell und waere
   als Zielgroesse eine bewegliche Latte.

2. **Starkwind-Verlustgewicht `w_stark`.** In v1 Suchdimension, in v2 auf 0.0
   festgelegt: die 20 besten Trials von v1 lagen ausnahmslos unter 0.05 bei
   einem Raum bis 2.0. Der Code traegt den Term weiter, damit die Frage
   nachvollziehbar bleibt und wieder geoeffnet werden kann.

3. **Kein `mit_kc`, kein `next_n_grid_points`.** Beides sind Solar-Achsen ohne
   Entsprechung: der Met-Cache haelt genau einen Gitterpunkt je Station.


BEKANNTE UNSCHAERFE, unveraendert von der Solarseite uebernommen: Early
Stopping laeuft auf demselben Fold, auf dem bewertet wird. Fuer den Vergleich
zwischen Trials folgenlos - alle unterliegen demselben Protokoll -, fuer eine
absolute Leistungsangabe ein optimistischer Bias. Seit 2026-08-21 gibt es
dafuer ein echtes Testset (wind_bc/folds.py); es ist bislang NIE ausgewertet
worden und gehoert genau einmal an den Schluss, nach dem Abschlusslauf.
Siehe docs/validierung.md, Abschnitt "Early Stopping auf dem Bewertungsfold".
"""

import argparse
import copy
import hashlib
import json
import math
import os
import sys

import numpy as np
import optuna
import pandas as pd
import torch
# Shared-Memory-Tensoren ueber DATEIEN statt File-Deskriptoren austauschen.
# Ohne diese Zeile bricht jeder Lauf ueber den vollen Stationsbestand mit
# "Too many open files" ab: die geschichtete Bewertung haelt alle Batches in
# Listen, und jeder Tensor daraus haelt sonst einen eigenen fd offen.
torch.multiprocessing.set_sharing_strategy("file_system")
from torch.utils.data import DataLoader                        # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from solar_bc.tft_imputer import TFTImputer                     # noqa: E402
from solar_bc.optuna_robust import (optimize_robust,            # noqa: E402
                                    robustes_storage)
from wind_bc.config import load_config                          # noqa: E402
from wind_bc.hpo import (merkmale_fuer,                          # noqa: E402
                         sample_params, study_name)
from wind_bc.windows import (FensterDatensatz,                   # noqa: E402
                             bewertung_vereinheitlichen,
                             eval_strata_stunden, lade_topo, station_ids,
                             stationskoordinaten, zielform_anwenden)

HIER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(HIER, "config.yaml")
BASELINE_DIR = os.path.join(HIER, "data", "baseline_preds")
# Nur das Boosting wird mitgefuehrt: es ist der staerkste punktweise Gegner
# (wind/docs/daten.md 5). Die uebrigen Baselines gehoeren in die Ablation,
# nicht in jeden HPO-Trial - sie kosten Speicher und aendern nichts.
BASELINES = ["gbm"]
# v2: 10 statt 15. Der Suchraum ist von zwoelf auf elf Achsen geschrumpft
# und sechs davon sind stark verengt; gleichzeitig ist das Trialbudget
# kleiner (30 statt 120). 15 Zufallstrials waeren die Haelfte des Laufs.
# 40 statt 10 (2026-08-27). Der Wert zaehlt die ABGESCHLOSSENEN Trials der
# ganzen Study, nicht die neuen. Die Study startet mit 14 recycelten Trials,
# TPE griffe bei 10 also ab dem ersten neuen Trial - und exploitete sofort um
# hidden_dim 128 / next_n_stations 6, weil alle 14 dort liegen. Die eben
# geoeffneten Bereiche (hidden_dim bis 200, bis 15 Nachbarn) bekaemen nie
# eine ehrliche Zufallsabdeckung, und die Erweiterung waere umsonst gewesen.
# 40 laesst rund 26 neue Trials zufaellig ziehen, bevor TPE uebernimmt.
N_STARTUP_TRIALS = 40
BEWERTUNG_MAX_SPAN = 48        # Stunden, fest - siehe unten
# Vorgabe, falls die Config den Schluessel nicht hat. Der wirksame Wert kommt
# aus wind/config.yaml (hpo.stark_ab_ms) - eine Schwelle, die im Code UND in
# der Config steht, laeuft sonst auseinander.
STARK_AB_VORGABE = 10.0


class ZufallsAuswahl(torch.utils.data.Sampler):
    """N Fenster je Epoche, ohne Zuruecklegen, frisch aus dem VOLLEN Bestand.

    Wie `RandomSampler(replacement=False, num_samples=N)`, aber ohne dessen
    Kosten: der zieht intern `torch.randperm(n).tolist()[:N]` und
    materialisiert damit die ganze Permutation als Python-Liste. Nachgemessen
    bei 5.35 Mio. Fenstern 6.3 s und 217 MB je Epoche, blockierend im
    Hauptprozess vor dem ersten Prefetch - ueber 72 Epochen rund 7 Minuten je
    Trial fuer nichts. Hier bleibt die Permutation ein Tensor, und nur die N
    behaltenen Indizes werden zur Liste.

    EIGENER Generator je Runde statt des globalen RNG (v2): bei der
    Kreuzvalidierung bekommt jede Falte einen eigenen Sampler, und die sollen
    in derselben Epoche DIESELBEN Fenster ziehen. Sonst unterschieden sich die
    Falten nicht nur durch die Aufteilung, sondern zusaetzlich durch die
    Stichprobe - und die Streuung ueber die Falten, wegen der die
    Kreuzvalidierung ueberhaupt gerechnet wird, waere nicht mehr
    interpretierbar.
    """

    def __init__(self, laenge: int, n: int, seed: int = 0):
        self.laenge, self.n, self.seed = int(laenge), int(n), int(seed)
        self.runde = 0

    def __len__(self):
        return self.n

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.runde)
        self.runde += 1
        yield from torch.randperm(
            self.laenge, generator=g)[: self.n].tolist()


def hyperband_min_resource(max_resource: int, reduction_factor: int = 3,
                           ziel: int = 8) -> int:
    """min_resource so, dass die Hyperband-Leiter unter max_resource passt.

    Die Sprossen liegen bei `min_resource * rf^k`. Die Bracketzahl ist
    `floor(log_rf(max_resource / min_resource)) + 1` - passt die oberste
    Sprosse nicht mehr unter max_resource, faellt ein ganzes Bracket weg, und
    die Ueberlebenden laufen den Rest UNGEPRUEFT durch.

    NACHGERECHNET fuer max_resource = 200:
        min_resource 8 -> 3 Brackets, Sprossen 8/24/72,     danach 128 Epochen
                          ohne jede Pruefung
        min_resource 7 -> 4 Brackets, Sprossen 7/21/63/189, danach 11
    Fuer max_resource = 72 liefert die Formel wieder genau 8 (72 = 8 * 3^2),
    also den Wert, mit dem v1 ausgewertet wurde.

    `ziel` ist die angestrebte erste Sprosse: 8 Epochen sind aus v1 belegt -
    dort korrelierte der Verlust bei Epoche 8 mit der Zielgroesse am Ende zu
    -0.866, und KEINER der zehn besten Trials lag dort im schlechtesten
    Drittel (wind/docs/hpo_bewertung.md 2).
    """
    kandidaten = []
    for k in range(1, 9):
        mr = int(max_resource / reduction_factor ** k)
        if mr >= 1:
            kandidaten.append((abs(mr - ziel), -k, mr))
    return max(1, min(kandidaten)[2]) if kandidaten else 1


def straten(cfg, T: float):
    """Bewertungsschichten fuer ein Fenster der Laenge T (Stunden).

    'voll' = L gleich Fensterlaenge: das kontextfreie Regime im Inneren einer
    gekachelten langen Luecke. Dynamisch gefiltert, damit bei window_len 24
    nicht die Schicht '24' und 'voll' dieselbe waeren und doppelt zaehlten.
    """
    s = [(str(int(L)), float(L)) for L in eval_strata_stunden(cfg) if L < T]
    return s + [("voll", float(T))]


def metriken(o, p, e):
    """Kennzahlen einer Falte, plus die Rohsummen fuer exaktes Poolen.

    Die `_`-Schluessel (Fehlerquadratsummen und die beiden Momente von o)
    dienen allein dazu, in `bewerte` ueber die Falten EXAKT zu poolen statt
    arithmetisch zu mitteln. Sie werden dort nach der Kombination entfernt und
    tauchen in keiner Ausgabe auf.
    """
    if len(o) < 2:
        return dict(r2=np.nan, rmse=np.nan, rmse_referenz=np.nan,
                    skill=np.nan, n=len(o),
                    _sse=0.0, _sse_ref=0.0, _sum_y=0.0, _sum_y2=0.0)
    sse = float(((o - p) ** 2).sum())
    sse_ref = float(((o - e) ** 2).sum())
    rm = float(np.sqrt(sse / len(o)))
    re_ = float(np.sqrt(sse_ref / len(o)))
    nen = ((o - o.mean()) ** 2).sum()
    return dict(r2=float(1 - sse / nen) if nen > 0 else np.nan,
                rmse=rm, rmse_referenz=re_,
                skill=float(1 - rm / re_) if re_ > 0 else np.nan, n=len(o),
                _sse=sse, _sse_ref=sse_ref,
                _sum_y=float(o.sum()), _sum_y2=float((o ** 2).sum()))




def wind_verlust(pred, ziel, maske, rekon, delta, w_rekon, w_stark,
                 stark_ab=STARK_AB_VORGABE):
    """Maskierter Huber, erweitert um ein Starkwindgewicht.

    Aufbau wie solar_bc.tft_imputer.imputations_loss - bewusst NICHT dort
    geaendert, weil solar_bc unangetastet bleibt und der Zusatzterm
    windspezifisch ist.

    w_stark legt zusaetzliches Gewicht auf Zielstunden ueber `stark_ab` m/s.
    Der Term ist ADDITIV zum normalen Imputationsverlust, nicht ersetzend:
    bei w_stark = 0 ist das Ergebnis bitgleich zur Solarform. Damit ist die
    Vorgabe der Vorlage ein moegliches Ergebnis der Suche und keine
    stillschweigend verworfene Option.

    Gewichtet wird nach dem BEOBACHTETEN Wert, nicht nach dem vorhergesagten:
    sonst koennte das Modell dem Zusatzgewicht ausweichen, indem es einfach
    keine hohen Werte mehr vorhersagt - und genau das ist der Fehler, den der
    Term beheben soll.
    """
    def huber(d):
        ad = d.abs()
        quad = torch.clamp(ad, max=delta)
        return 0.5 * quad ** 2 + delta * (ad - quad)

    teile = {}
    verlust = pred.sum() * 0.0
    if maske.any():
        h = huber((pred - ziel)[maske])
        teile["imputation"] = h.mean()
        verlust = verlust + teile["imputation"]
        if w_stark > 0:
            stark = ziel[maske] >= stark_ab
            if stark.any():
                teile["stark"] = h[stark].mean()
                verlust = verlust + w_stark * teile["stark"]
    if w_rekon > 0 and rekon.any():
        teile["rekonstruktion"] = huber((pred - ziel)[rekon]).mean()
        verlust = verlust + w_rekon * teile["rekonstruktion"]
    # .detach() vor float(): sonst warnt torch bei jedem Aufruf ueber die
    # Konvertierung eines Tensors mit requires_grad. Rein kosmetisch - die
    # Rueckgabe ist nur fuer die Protokollierung, der Gradient haengt an
    # `verlust` -, aber die Warnung flutet sonst jedes Trial-Log.
    return verlust, {k: float(v.detach()) for k, v in teile.items()}


W_RICHTUNG_VORGABE = 1.0


def wind_verlust_mit_richtung(pred, ziel, maske, rekon, delta, w_rekon,
                              w_stark, stark_ab=STARK_AB_VORGABE,
                              w_richtung=W_RICHTUNG_VORGABE):
    """Verlust fuer das Modell mit Windrichtung: (ws, wd_sin, wd_cos).

    Der Geschwindigkeitsteil ist UNVERAENDERT `wind_verlust` auf Kanal 0 -
    dieselbe Huber-Schwelle, dasselbe Starkwindgewicht. Ein Lauf mit
    w_richtung = 0 ist deshalb bitgleich zum reinen Geschwindigkeitsmodell,
    abgesehen von den zusaetzlichen Kopfgewichten.

    Der Richtungsteil laeuft NICHT ueber dieselbe Huber-Schwelle. `delta`
    stammt aus der Konfiguration und ist in m/s gedacht (Vorgabe 1.0 bei einer
    Streuung von rund 2 m/s); auf sin/cos, die in [-1, 1] liegen, waere
    dieselbe Schwelle faktisch reiner Quadratfehler. Hier steht deshalb ein
    eigenes delta von 0.3 - unterhalb davon quadratisch, darueber linear, also
    robust gegen die Stunden, in denen die gemessene Richtung bei Windstille
    springt.

    Gemittelt wird ueber sin und cos GEMEINSAM: beide gehoeren zu einer
    Groesse, und ein Kanalmittel wuerde eine Stunde mit nur einem gueltigen
    Kanal doppelt zaehlen. Die Maske hat je Kanal einen eigenen Wert, weil
    wd_obs fehlen kann, wo ws_obs dasteht.
    """
    verlust, teile = wind_verlust(
        pred[..., :1], ziel[..., :1], maske[..., :1], rekon[..., :1],
        delta, w_rekon, w_stark, stark_ab)
    if w_richtung <= 0 or pred.shape[-1] < 3:
        return verlust, teile

    def huber_r(d, dl=0.3):
        ad = d.abs()
        quad = torch.clamp(ad, max=dl)
        return 0.5 * quad ** 2 + dl * (ad - quad)

    mr = maske[..., 1:3]
    if mr.any():
        teile["richtung"] = huber_r((pred[..., 1:3] - ziel[..., 1:3])[mr]).mean()
        verlust = verlust + w_richtung * teile["richtung"]
    rr = rekon[..., 1:3]
    if w_rekon > 0 and rr.any():
        teile["richtung_rekon"] = huber_r(
            (pred[..., 1:3] - ziel[..., 1:3])[rr]).mean()
        verlust = verlust + w_richtung * w_rekon * teile["richtung_rekon"]
    return verlust, {k: (float(v.detach()) if torch.is_tensor(v) else float(v))
                     for k, v in teile.items()}


def winkelfehler_grad(pred_sin, pred_cos, ziel_sin, ziel_cos):
    """Mittlerer absoluter Winkelfehler in Grad, auf dem kurzen Weg.

    Der Vorhersagevektor wird NICHT auf Laenge 1 normiert - arctan2 ist
    invariant gegen die Laenge, und die Laenge selbst ist eine eigene,
    nuetzliche Groesse (sie faellt, wo das Modell unsicher ist). Die
    Fehlerdifferenz wird ueber arctan2(sin(d), cos(d)) auf (-180, 180]
    zurueckgeholt, sonst waere der Fehler zwischen 359 und 1 Grad 358 statt 2.
    """
    import numpy as _np
    a = _np.arctan2(pred_sin, pred_cos)
    b = _np.arctan2(ziel_sin, ziel_cos)
    d = _np.arctan2(_np.sin(a - b), _np.cos(a - b))
    return _np.abs(_np.rad2deg(d))


def baue_falten(cfg, ids, folds, seed, p, fenster_pro_station,
                mit_richtung=False):
    """Je Falte ein Paar (Trainingsdatensatz, Bewertungsdatensatz).

    Teuer ist nur der ERSTE Aufbau: er liest 204 Stationsparquets plus die
    Baseline-Vorhersagen. Die weiteren Falten sind flache Kopien davon - sie
    teilen alle grossen Arrays (X, obs, referenz, baselines, nachbar_x) und
    unterscheiden sich einzig in `fold` und `modus`, also darin, WELCHE
    Zielstunden ins Training und welche in die Bewertung fallen.

    Genau das ist der Punkt der Kreuzvalidierung hier: dieselben Fenster,
    dieselben Lueckenmasken, nur eine andere Aufteilung. Der Speicher waechst
    dadurch nicht mit der Faltenzahl.

    `epoche` wird von allen Kopien GETEILT (es ist ein share_memory_-Tensor).
    Das ist gewollt: alle Falten trainieren dieselbe Epoche, also dieselbe
    Masken-Augmentierung.
    """
    basis = FensterDatensatz(
        cfg=cfg, ids=ids, fold=folds[0], modus="train",
        next_n_stations=p["next_n_stations"], window_len=p["window_len"],
        seed=seed, max_fenster_pro_station=fenster_pro_station,
        era5_merkmale=merkmale_fuer(cfg, p),
        baseline_dir=BASELINE_DIR, baseline_namen=BASELINES,
        mit_richtung=mit_richtung)
    paare = []
    for k in folds:
        tr = copy.copy(basis)
        tr.fold, tr.modus = k, "train"
        ev = copy.copy(basis)
        ev.fold, ev.modus = k, "eval"
        # Lueckenverteilung der Bewertung auf BEWERTUNG_MAX_SPAN festzurren,
        # damit das Early-Stopping-Signal ueber window_len hinweg vergleichbar
        # bleibt. `bewertung_vereinheitlichen` setzt laengen/p_laengen auf der
        # KOPIE - der Trainingsdatensatz behaelt die volle Verteilung.
        paare.append((tr, bewertung_vereinheitlichen(cfg, ev,
                                                     BEWERTUNG_MAX_SPAN)))
    return paare


def baue_schedule(optim, art, max_epochen):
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


def modellbauer(cfg, basis, p, geraet, seed):
    """(baue_modell, mach_vorhersage) fuer EINE Konfiguration.

    Aus `trainiere` herausgezogen (2026-08-31), damit der Abschlusslauf
    `wind/scripts/final_wind_tft.py` GESICHERTE Modelle laden und bewerten
    kann, ohne den Aufbau zu kopieren. Waere er kopiert, wuerde jede spaetere
    Aenderung an Zielform, Guard oder Statik an zwei Stellen gebraucht und an
    einer vergessen - und der Fehler faellt nicht auf, weil beide Wege
    plausible Zahlen liefern.

    `trainiere` ruft es unveraendert auf; am Verhalten aendert sich nichts.
    """
    guard = tuple(cfg["target"]["guard"])
    form = p["zielform"]
    n_st = len(basis.stationen) if p["statik"] in ("id", "beides") else 0
    topo = (lade_topo(cfg, basis.stationen,
                      cfg["static_covariates"]["topo"]).to(geraet)
            if p["statik"] in ("topo", "beides") else None)
    obs_mu, obs_sd = float(basis.obs_mu[0]), float(basis.obs_sd[0])

    def baue_modell():
        # Gleicher Seed vor jedem Modell: die Falten sollen sich durch die
        # DATEN unterscheiden, nicht durch die Initialisierung.
        torch.manual_seed(seed)
        return TFTImputer(
            n_vars=basis.n_vars, hidden_dim=p["hidden_dim"],
            num_heads=p["num_heads"], n_stations=n_st,
            static_dim=topo.shape[1] if topo is not None else 0,
            dropout=p["dropout"],
            station_embedding_dim=p["station_embedding_dim"],
            num_rnn_layers=p["num_rnn_layers"],
            n_targets=getattr(basis, "n_ziele", 1), kausal=False,
        ).to(geraet)

    n_ziele = getattr(basis, "n_ziele", 1)

    def mach_vorhersage(modell):
        def vorhersage(x, si, ref):
            roh = modell(x, si if n_st else None,
                         topo[si] if topo is not None else None)
            # Zielform, Ruecknormierung und Guard gelten NUR fuer die
            # Geschwindigkeit. Sinus und Kosinus der Richtung sind weder
            # normiert noch relativ zu ERA5 ausgedrueckt; sie liefen durch
            # `zielform_anwenden` sonst durch eine Multiplikation mit mag10
            # und kaemen als etwas heraus, das keine Richtung mehr ist.
            ws = roh[..., :1]
            if form == "absolut":
                ws = ws * obs_sd + obs_mu
            elif form == "faktor":
                ws = ws + 1.0        # Startpunkt "ERA5 unveraendert"
            # ref[..., :1]: bei mit_richtung fuehrt die Referenz zusaetzlich
            # die ERA5-Richtung. Ohne das Zuschneiden multiplizierte die
            # Zielform die Geschwindigkeit gegen drei Spalten und lieferte
            # stillschweigend einen (B, T, 3)-Tensor.
            ws = zielform_anwenden(ws, ref[..., :1], form, guard)
            if n_ziele == 1:
                return ws
            return torch.cat([ws, roh[..., 1:]], dim=-1)
        return vorhersage

    return baue_modell, mach_vorhersage


def trainiere(cfg, paare, p, geraet, seed, max_epochen, geduld,
              workers, melde=None, fenster_je_epoche=None,
              eval_je_epoche=None, falten_mittel=None,
              feste_epochen=False):
    """Trainiert EIN Modell JE FALTE, im Gleichschritt.

    `paare` ist die Liste (ds_tr, ds_ev) aus `baue_falten`. Alle Falten
    durchlaufen dieselbe Epoche, bevor der gemeinsame Validierungsverlust
    gebildet wird. Das ist der Grund fuer den Gleichschritt statt "erst Falte 0
    fertig, dann Falte 1": nur so ist der an Hyperband gemeldete Zwischenwert
    bei Epoche 8 schon das Faltenmittel und nicht die Zahl einer einzigen
    Falte. Sonst pruente Hyperband auf einem Signal, das die Zielgroesse gar
    nicht misst.

    Drei Dinge, die die Falten VERGLEICHBAR halten - sie sollen sich einzig
    durch die Aufteilung unterscheiden:

    * **Gleiche Startgewichte.** `torch.manual_seed(seed)` vor JEDEM Modell.
    * **Gleiche Fenster je Epoche.** Alle Sampler bekommen denselben Seed und
      ziehen damit in Epoche e dieselbe Stichprobe (siehe ZufallsAuswahl).
    * **Gleiche Lueckenmasken.** Die Datensaetze teilen den Epochentensor.

    `persistent_workers=False`, anders als in v2: bei drei Falten haelt jeder
    Worker sonst 3 x (12 Trainings- + 12 Bewertungs-)Loader-Prozesse am Leben,
    also ueber 70 je HPO-Worker und ueber 500 auf L1. Da immer nur EINE Falte
    aktiv ist, kostet das Neuforken je Epoche unter einem Prozent der
    Epochenzeit und spart den Grossteil der Prozesse.
    """
    tr_cfg = cfg["training"]
    delta = float(tr_cfg["huber_delta"])
    # Ein Datensatz mit Richtung bringt drei Zielkanaele mit; der Verlust muss
    # dann wissen, welcher davon die Geschwindigkeit ist. Bei einem Kanal ist
    # es woertlich die alte Funktion - kein Zweig, der sich einschleicht.
    verlust_fn = (wind_verlust_mit_richtung
                  if getattr(paare[0][0], "n_ziele", 1) > 1 else wind_verlust)
    stark_ab = float(cfg.get("hpo", {}).get("stark_ab_ms", STARK_AB_VORGABE))
    basis = paare[0][0]
    baue_modell, mach_vorhersage = modellbauer(cfg, basis, p, geraet, seed)

    modelle, optims, planer_l, vorhersagen = [], [], [], []
    lade_tr_l, lade_ev_l = [], []
    for ds_tr, ds_ev in paare:
        m = baue_modell()
        modelle.append(m)
        vorhersagen.append(mach_vorhersage(m))
        o = torch.optim.AdamW(m.parameters(), lr=p["lr"],
                              weight_decay=p["weight_decay"])
        optims.append(o)
        planer_l.append(baue_schedule(o, p["lr_schedule"], max_epochen))

        # Fenster je Epoche entkoppelt von der Datensatzgroesse: der volle
        # Bestand sind 5.35 Mio. Fenster, ein voller Durchlauf dauert rund
        # 72 min - Early Stopping und Hyperband haetten dann diese Aufloesung.
        # Je Epoche wird stattdessen frisch aus dem GANZEN Bestand gezogen,
        # mit fuer alle Falten identischem Seed.
        n_pro = min(fenster_je_epoche or len(ds_tr), len(ds_tr))
        lade_tr_l.append(DataLoader(
            ds_tr, batch_size=p["batch_size"],
            sampler=ZufallsAuswahl(len(ds_tr), n_pro, seed=seed),
            num_workers=workers, drop_last=True, prefetch_factor=(
                4 if workers else None)))

        # FESTE Auswahl fuer den Validierungsverlust, gleicher Generator je
        # Falte: er muss zwischen Epochen, Falten und Trials vergleichbar
        # sein. Eine je Epoche neu gezogene Stichprobe traegt Rauschen ins
        # Early-Stopping-Signal. Die abschliessende geschichtete Bewertung
        # laeuft weiterhin ueber ALLES.
        if eval_je_epoche and eval_je_epoche < len(ds_ev):
            g = torch.Generator().manual_seed(seed)
            idx = torch.randperm(len(ds_ev),
                                 generator=g)[:eval_je_epoche].tolist()
            quelle = torch.utils.data.Subset(ds_ev, idx)
        else:
            quelle = ds_ev
        lade_ev_l.append(DataLoader(quelle, batch_size=256,
                                    num_workers=workers))

    bestes, beste_ep, seit = float("inf"), 0, 0
    zustaende = None
    verlauf = []
    for ep in range(1, max_epochen + 1):
        # Masken-Augmentierung: neue Lueckenpositionen je Epoche. Der Tensor
        # ist zwischen allen Falten GETEILT - ein Aufruf genuegt, und alle
        # Falten sehen dieselben Masken.
        basis.setze_epoche(ep)

        vals = []
        for k in range(len(paare)):
            # RNG VOR JEDER FALTE gleich setzen. Ohne das ziehen die Falten
            # nacheinander aus demselben globalen Strom und bekommen damit
            # VERSCHIEDENE Dropout-Masken - sie unterschieden sich dann nicht
            # nur durch die Aufteilung, sondern zusaetzlich durch den Zufall
            # im Training. Genau das wuerde die Faltenstreuung verfaelschen,
            # also die Zahl, wegen der ueberhaupt kreuzvalidiert wird.
            #
            # NACHGEMESSEN (Review 2026-08-24) mit drei IDENTISCHEN Falten,
            # also ganz ohne Aufteilungsunterschied:
            #     dropout 0.0  -> Modelle bitgleich, val 0.567730 dreimal
            #     dropout 0.2  -> Modelle verschieden, val 0.5818/0.5745/0.5862
            # Bei dropout > 0 - und das ist der Regelfall, die Achse laeuft
            # von 0 bis 0.35 - streute die Bewertung also um sigma ~ 0.005,
            # ohne dass es etwas zu messen gaebe.
            #
            # Die Epoche geht in den Seed ein, damit die Masken ueber die
            # Epochen trotzdem variieren.
            torch.manual_seed(seed * 100003 + ep)
            modelle[k].train()
            for x, y, mk, rk, si, _, ref, _ in lade_tr_l[k]:
                pr = vorhersagen[k](x.to(geraet), si.to(geraet),
                                    ref.to(geraet))
                v, _ = verlust_fn(pr, y.to(geraet), mk.to(geraet),
                                  rk.to(geraet), delta, p["w_rekon"],
                                  p["w_stark"], stark_ab)
                optims[k].zero_grad()
                v.backward()
                torch.nn.utils.clip_grad_norm_(modelle[k].parameters(),
                                               p["grad_clip"])
                optims[k].step()

            modelle[k].eval()
            summe, anz = 0.0, 0
            with torch.no_grad():
                for x, y, mk, rk, si, _, ref, _ in lade_ev_l[k]:
                    pr = vorhersagen[k](x.to(geraet), si.to(geraet),
                                        ref.to(geraet))
                    # w_rekon und w_stark bewusst 0: der Validierungsverlust
                    # misst allein die Imputation und bleibt so zwischen
                    # Trials vergleichbar, obwohl beide gesucht werden.
                    v, _ = verlust_fn(pr, y.to(geraet), mk.to(geraet),
                                      rk.to(geraet), delta, 0.0, 0.0,
                                        stark_ab)
                    summe += float(v) * len(x)
                    anz += len(x)
            vals.append(summe / max(anz, 1))

        # MITTEL ueber die Falten - das ist die Groesse, auf der sowohl das
        # Early Stopping als auch Hyperband arbeiten.
        #
        # `falten_mittel` erlaubt, die drei Falten auf DREI PROZESSE zu
        # verteilen (wind/scripts/final_wind_tft.py, Phase 'trainieren' mit
        # --falte). Jeder Prozess haelt dann nur EINE Falte, und der Rueckruf
        # holt sich die Verluste der anderen beiden, bevor er das Mittel
        # bildet. Ohne ihn traefe jeder Prozess seine Abbruchentscheidung auf
        # seiner eigenen Falte - das waere eine ANDERE Prozedur als in der
        # HPO, und die Zahlen waeren nicht mehr vergleichbar.
        #
        # Gebraucht wird das, weil der Engpass ein einzelner Kern ist:
        # gemessen am 2026-08-31 laeuft der Hauptprozess mit 100 % eines
        # Kerns bei 33 % GPU-Auslastung. Eine Epoche kostet rund 19 Minuten,
        # ein voller Lauf ueber ~76 Epochen also fast einen Tag.
        val = (float(np.mean(vals)) if falten_mittel is None
               else float(falten_mittel(ep, vals)))
        for k, (planer, braucht_val) in enumerate(planer_l):
            if planer is not None:
                planer.step(vals[k]) if braucht_val else planer.step()
        # Lernrate JE FALTE: bei lr_schedule="plateau" laufen die drei
        # auseinander, weil jede Falte ihren eigenen Verlust sieht. Eine
        # einzelne lr-Spalte waere dann nicht repraesentativ.
        # ACHTUNG: der Wert steht NACH planer.step(), Zeile e zeigt also die
        # Lernrate, mit der Epoche e+1 rechnet.
        verlauf.append({"epoche": ep, "val": val,
                        **{f"val_falte{k}": v for k, v in enumerate(vals)},
                        "val_streuung": float(np.std(vals)),
                        **{f"lr_falte{k}": o.param_groups[0]["lr"]
                           for k, o in enumerate(optims)}})
        if melde is not None:
            melde(ep, val)
        if feste_epochen:
            # ABSCHLUSSMODELL auf allen Daten: es gibt keine zurueckgehaltene
            # Stunde mehr, also auch kein ehrliches Early-Stopping-Signal. Die
            # Epochenzahl kommt aus dem kreuzvalidierten Lauf, und gesichert
            # wird der Stand NACH der letzten Epoche, nicht der mit dem
            # kleinsten `val`. Auf `val` zu optimieren waere hier Auswahl auf
            # Trainingsdaten.
            #
            # Der Auswertungsdurchlauf bleibt trotzdem drin: lr_schedule ist
            # bei Wind fest "plateau" und BRAUCHT ein Signal. Es stammt jetzt
            # aus Positionen, die im Training vorkommen - als Regelgroesse
            # taugt es, als Kennzahl NICHT.
            bestes, beste_ep = val, ep
            zustaende = [{kk: q.detach().clone()
                          for kk, q in m.state_dict().items()}
                         for m in modelle]
        elif val < bestes - 1e-5:
            bestes, beste_ep, seit = val, ep, 0
            zustaende = [{kk: q.detach().clone()
                          for kk, q in m.state_dict().items()}
                         for m in modelle]
        else:
            seit += 1
            if seit >= geduld:
                break
    if zustaende is None:
        # Nur erreichbar bei max_epochen < 1 oder wenn keine Epoche je eine
        # Verbesserung gegen inf lieferte (NaN-Verlust). Ohne die Wache liefen
        # UNTRAINIERTE Modelle in die Bewertung und der Trial schloesse mit
        # einer Zufallszahl ab.
        raise optuna.TrialPruned()
    for m, z in zip(modelle, zustaende):
        m.load_state_dict(z)
    for m in modelle:
        m.eval()
    return modelle, vorhersagen, bestes, beste_ep, pd.DataFrame(verlauf)


def bewerte_falte(cfg, vorhersage, ds_ev, geraet, workers, hoehe):  # noqa: C901
    """EINE Falte, geschichtet nach Lueckenlaenge. Modell UND Boosting auf exakt denselben
    Positionen - das ist der ganze Grund, warum die Baselines als Zeitreihe
    mitlaufen (wind/scripts/wp2_baseline_preds.py).

    ZWEI KORREKTUREN nach dem Review vom 2026-08-24:

    1. **try/finally um die Stratenschleife.** `feste_luecke` wird je Stratum
       gesetzt und war vorher erst NACH der Schleife zurueckgesetzt. `ds_ev`
       lebt aber im Datensatz-Cache ueber Trials hinweg, und `study.optimize`
       faengt RuntimeError und ValueError ab. Ein Abbruch mitten in `bewerte`
       liess damit die feste Lueckenlaenge stehen, und JEDER folgende Trial
       desselben Workers rechnete seinen Validierungsverlust auf einer festen
       statt der empirischen Lueckenverteilung. Das verfaelscht Early
       Stopping und - schlimmer - das an Hyperband gemeldete Signal: bei
       geleakter Laenge 1 h ist der Verlust drastisch kleiner, der verfaelschte
       Trial ueberlebt jede Sprosse, und die ehrlichen werden gegen ihn
       geprunt.

    2. **Sofort auf die maskierten Punkte reduzieren**, statt ganze Fenster zu
       sammeln. Vorher hielten die Listen die Shared-Memory-Tensoren der
       DataLoader-Worker; mit `set_sharing_strategy("file_system")` bekommt
       jeder davon eine eigene Mapping-Region. Nachgemessen 5.04 Mappings je
       behaltenem Batch, bei 5.39 Mio. Fenstern und Batch 256 also rund
       107 000 - und `vm.max_map_count` steht auf L1 und WS auf dem
       Linux-Standard 65 530. Der Lauf waere dort mitten im ersten Stratum
       gestorben, mit einem RuntimeError, den `catch=` schluckt, was
       unmittelbar Korrektur 1 ausgeloest haette.

       Die Indizierung mit der Maske legt eine NEUE Kopie im Elternprozess an;
       der Shared-Memory-Block des Workers wird danach frei. Nebenbei sinkt
       der Speicher von gemessenen +5.7 GB auf rund +1.7 GB, weil nur noch die
       Zielstunden gehalten werden statt aller 48 Stunden je Fenster - und
       38 bis 72 % der Fenster haben ueberhaupt kein Ziel.
    """
    stark_ab = float(cfg.get("hpo", {}).get("stark_ab_ms", STARK_AB_VORGABE))
    # Hoehengrenze aus der Config statt hart im Code - dieselbe Regel wie fuer
    # stark_ab_ms. `elevation_bins` ist [0, 300, 700, 4000], die Trennung
    # laeuft an der vorletzten Kante.
    kanten = [float(x) for x in cfg["stations"].get("elevation_bins",
                                                    [0, 300, 700, 4000])]
    berg_ab = kanten[-2]
    aus = {}
    try:
        for label, L in straten(cfg, float(ds_ev.T)):
            ds_ev.feste_luecke = L
            lv = DataLoader(ds_ev, batch_size=256, num_workers=workers)
            P, Y, REF, BL, SI = [], [], [], [], []
            with torch.no_grad():
                for x, y, mk, _, si, _, ref, bl in lv:
                    m = mk[..., 0]
                    if not m.any():
                        continue          # Fenster ohne Ziel in dieser Falte
                    pr = vorhersage(x.to(geraet), si.to(geraet),
                                    ref.to(geraet)).cpu()
                    P.append(pr[..., 0][m])
                    Y.append(y[..., 0][m])
                    REF.append(ref[..., 0][m])
                    BL.append(bl[m])                    # (n_ziel, n_baselines)
                    SI.append(si[:, None].expand(-1, m.shape[1])[m])
            if not P:
                aus[label] = {"modell": metriken(np.zeros(0), np.zeros(0),
                                                 np.zeros(0))}
                continue
            o = torch.cat(Y).numpy()
            e = torch.cat(REF).numpy()
            pr = torch.cat(P).numpy()
            blv = torch.cat(BL).numpy()
            sidx = torch.cat(SI).numpy()
            d = {"modell": metriken(o, pr, e)}
            for j, nm in enumerate(ds_ev.baseline_namen):
                b = blv[:, j]
                ok = np.isfinite(b)
                d[nm] = metriken(o[ok], b[ok], e[ok])
            # Starkwind getrennt: die Frage, fuer die w_stark in v1 im
            # Suchraum stand (dort beantwortet, hier weiter berichtet).
            st = o >= stark_ab
            if st.sum() >= 30:
                d["modell_stark"] = metriken(o[st], pr[st], e[st])
            # Hoehenlage: 22 Gipfelstationen dominieren sonst jede gepoolte Zahl.
            h = hoehe[sidx]
            for kl, sel in (("flach", h < berg_ab), ("berg", h >= berg_ab)):
                if sel.sum() >= 30:
                    d[f"modell_{kl}"] = metriken(o[sel], pr[sel], e[sel])
            aus[label] = d
    finally:
        # IMMER zuruecksetzen, auch bei Abbruch - siehe Korrektur 1 oben.
        ds_ev.feste_luecke = None
    return aus



def bewerte(cfg, vorhersagen, paare, geraet, workers, hoehe):
    """Kreuzvalidierte Bewertung: jede Falte mit IHREM Modell auf IHREN
    Bewertungspositionen, danach Mittel und Streuung ueber die Falten.

    Gemittelt wird ueber die FALTEN, nicht ueber zusammengeworfene Positionen.
    Beides waere fuer den Mittelwert fast gleich, aber nur so bekommt man die
    Streuung - und die ist der eigentliche Grund, warum hier
    kreuzvalidiert wird: sie sagt, wie stark die Berichtszahl an der
    Aufteilung haengt. Sie laeuft als `_streuung` je Kennzahl mit.

    `n` wird SUMMIERT statt gemittelt: die Zahl bewerteter Positionen ist ueber
    die Falten additiv, ein Mittelwert waere dort irrefuehrend.
    """
    je_falte = [bewerte_falte(cfg, v, ds_ev, geraet, workers, hoehe)
                for v, (_, ds_ev) in zip(vorhersagen, paare)]
    return falten_zusammenfassen(je_falte)


def falten_zusammenfassen(je_falte):
    """Aggregation ueber die Falten - aus `bewerte` herausgezogen (2026-08-31).

    Der Abschlusslauf rechnet die Falten auf VERSCHIEDENEN GPUs und in
    getrennten Prozessen; er braucht dieselbe Zusammenfassung, nachdem die
    Teilergebnisse wieder eingesammelt sind. Eine zweite Fassung davon waere
    genau die Art Doppelung, die still auseinanderlaeuft: die exakte Poolung
    ueber Fehlerquadratsummen unten ist leicht falsch nachzubauen.
    """
    aus = {}
    for label in je_falte[0]:
        aus[label] = {}
        # Nur Verfahren nehmen, die in ALLEN Falten vorkommen - die
        # Hoehen- und Starkwindklassen haben eine Mindestbesetzung von 30 und
        # koennen in einer Falte fehlen. Ein Mittel ueber unterschiedlich
        # viele Falten waere still inkonsistent.
        verfahren = set(je_falte[0][label])
        for f in je_falte[1:]:
            verfahren &= set(f.get(label, {}))
        for verf in sorted(verfahren):
            w = [f[label][verf] for f in je_falte]
            n = float(sum(x["n"] for x in w))
            sse = sum(x["_sse"] for x in w)
            sse_ref = sum(x["_sse_ref"] for x in w)
            sy, sy2 = (sum(x["_sum_y"] for x in w),
                       sum(x["_sum_y2"] for x in w))
            sst = sy2 - sy * sy / n if n > 0 else 0.0
            skills = [x["skill"] for x in w]
            d = {
                # RMSE und R2 EXAKT gepoolt aus den Fehlerquadratsummen, nicht
                # arithmetisch ueber die Falten gemittelt. Ein Mittel der
                # Wurzeln ist nicht die Wurzel des Mittels; wer den Skill aus
                # gemittelten RMSE nachrechnete, bekaeme eine andere Zahl als
                # die berichtete (gemessen 1e-4, waechst mit ungleichen
                # Faltengroessen).
                "rmse": float(np.sqrt(sse / n)) if n > 0 else np.nan,
                "rmse_referenz": float(np.sqrt(sse_ref / n)) if n > 0 else np.nan,
                "r2": float(1 - sse / sst) if sst > 0 else np.nan,
                "n": n,
                # SKILL bleibt das MITTEL UEBER DIE FALTEN - das ist die
                # definierte Zielgroesse: jede Falte ist eine eigene
                # Schaetzung, und nur so hat die Streuung darunter eine
                # Bedeutung. Der gepoolte Skill laeuft daneben mit, damit der
                # Unterschied sichtbar bleibt statt still zu verwirren.
                "skill": float(np.mean(skills)),
                "skill_gepoolt": (float(1 - np.sqrt(sse / max(sse_ref, 1e-300)))
                                  if sse_ref > 0 else np.nan),
                # Populationsstreuung ueber die Falten (ddof=0), KEIN
                # Standardfehler des Mittelwerts.
                "skill_streuung": float(np.std(skills)),
                "skill_je_falte": [float(x) for x in skills],
            }
            aus[label][verf] = d
    return aus


def make_objective(cfg, ids, args, geraet, hoehe):
    seed = cfg["cv"]["seed"]
    zwischen = {}

    def objective(trial: optuna.Trial) -> float:
        p = sample_params(trial)
        print(f"[{study_name()}] Trial {trial.number}: {p}", flush=True)

        # ALLE Groessen, die den Datensatz veraendern - sonst wuerde ein
        # falsch gebauter Datensatz stillschweigend wiederverwendet.
        schluessel = (p["next_n_stations"], p["window_len"],
                      p["era5_merkmale_voll"])
        if schluessel not in zwischen:
            zwischen.clear()          # Datensaetze sind gross - nur einer
            zwischen[schluessel] = baue_falten(
                cfg, ids, args.folds, seed, p, args.fenster_pro_station)
        paare = zwischen[schluessel]
        ds_ev0 = paare[0][1]          # nur fuer T / Schichtenliste

        # Auf den GETEILTEN Speicher, mit Rueckfall auf results: bei v1 lagen
        # die Trial-Verzeichnisse lokal auf dem Rechner des Workers und waren
        # von den anderen aus unsichtbar.
        ziel_dir = os.path.join(cfg["paths"].get("hpo_artefakte")
                                or cfg["paths"]["results"],
                                study_name(),
                                f"trial_{trial.number:03d}")
        os.makedirs(ziel_dir, exist_ok=True)
        with open(os.path.join(ziel_dir, "params.json"), "w") as f:
            json.dump(p, f, indent=1)

        def melde(ep, val):
            # NaN/inf koennen aus einem einzelnen NaN in den Kovariaten
            # kommen (bei Solar genau so passiert) oder aus einer Divergenz.
            # Ohne die Wache laeuft der Trial stumm bis zum Ende durch und
            # liefert einen Wert, der TPEs Dichteschaetzung vergiftet.
            if not np.isfinite(val):
                print(f"  Trial {trial.number}: Verlust {val} in Epoche {ep} "
                      "- gepruned", flush=True)
                raise optuna.TrialPruned()
            # NEGIERT. Das ist eine FEHLERKORREKTUR, nicht Kosmetik.
            #
            # Die Study laeuft auf direction="maximize" (Zielgroesse ist der
            # Skill). Optunas Pruner vergleichen die gemeldeten
            # Zwischenwerte IN DER RICHTUNG DER STUDY - bei "maximize" gilt
            # also groesser = besser. `val` ist aber ein Huber-VERLUST, bei
            # dem kleiner = besser ist. Ungenegiert prunt der Pruner damit
            # exakt die Trials, die am besten laufen.
            #
            # In v1 IST DAS PASSIERT: alle 6 gepruneten Trials lagen bei
            # Epoche 5 ueber dem Median, zwei davon besser als 100 % der
            # abgeschlossenen (wind/docs/hpo_bewertung.md 2). Mit dem
            # MedianPruner blieb der Schaden klein - er feuerte ohnehin fast
            # nie. Mit Hyperband waere er systematisch: jede Sprosse haette
            # das beste Drittel getoetet und das schlechteste behalten.
            #
            # Der Verlauf in verlauf.csv bleibt der POSITIVE Verlust, damit
            # er lesbar bleibt; negiert wird nur, was an den Pruner geht.
            # ACHTUNG beim Vergleich mit v1: dort stehen positive Verluste in
            # intermediate_values, ab v2 negative.
            trial.report(-val, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()

        modelle, vorhersagen, bestes, beste_ep, verlauf = trainiere(
            cfg, paare, p, geraet, seed, args.max_epochen, args.geduld,
            args.workers, melde=melde,
            fenster_je_epoche=args.fenster_je_epoche,
            eval_je_epoche=args.eval_je_epoche)
        verlauf.to_csv(os.path.join(ziel_dir, "verlauf.csv"), index=False)

        aus = bewerte(cfg, vorhersagen, paare, geraet, args.workers, hoehe)

        # Zielgroesse: mittlerer Skill gegen ROHES ERA5 ueber alle Schichten
        # inklusive 'voll'. 'voll' ist bewusst drin - 60 % der real
        # ausgefallenen Stunden liegen in Bloecken ueber 168 h, deren Inneres
        # beim Kacheln kontextfrei ist. Ohne dieses Stratum optimierte die
        # HPO nur den kurzen Fall.
        #
        # Der Skill je Schicht ist bereits das MITTEL UEBER DIE FALTEN
        # (siehe bewerte). Die Zielgroesse ist damit kreuzvalidiert und
        # haengt nicht mehr an Falte 0 allein.
        lab_l = [lab for lab, _ in straten(cfg, float(ds_ev0.T))]
        skills = [aus[lab]["modell"]["skill"] for lab in lab_l]
        if not np.all(np.isfinite(skills)):
            raise optuna.TrialPruned()   # leere Maske -> kein Wert
        wert = float(np.mean(skills))
        # Streuung ueber die Falten, gemittelt ueber die Schichten - die
        # Zahl, wegen der kreuzvalidiert wird. Sie sagt, wie stark das
        # Ergebnis an der Aufteilung haengt, und gehoert neben jeden
        # berichteten Wert.
        streuung = float(np.mean([aus[lab]["modell"]["skill_streuung"]
                                  for lab in lab_l]))

        npar = sum(q.numel() for q in modelle[0].parameters())
        # Das Budget des Laufs GEHOERT AN DEN TRIAL. In v1 stand es nirgends
        # in der DB: aus der Study allein war nicht rekonstruierbar, mit
        # wie vielen Fenstern und Epochen die 104 Trials gerechnet haben
        # (wind/docs/hpo_bewertung.md 4). Da die Trial-Verzeichnisse auf
        # einem anderen Host lagen, war das nicht bloss unschoen.
        trial.set_user_attr("fenster_pro_station", args.fenster_pro_station)
        trial.set_user_attr("fenster_je_epoche", args.fenster_je_epoche)
        trial.set_user_attr("eval_je_epoche", args.eval_je_epoche)
        trial.set_user_attr("host", os.uname().nodename)
        trial.set_user_attr("max_epochen", args.max_epochen)
        trial.set_user_attr("min_resource",
                            args.min_resource
                            or hyperband_min_resource(args.max_epochen))
        trial.set_user_attr("geduld", args.geduld)
        trial.set_user_attr("folds", list(args.folds))
        trial.set_user_attr("skill_streuung_falten", streuung)
        trial.set_user_attr("n_stationen", len(paare[0][0].stationen))
        trial.set_user_attr("n_fenster_train", len(paare[0][0]))
        trial.set_user_attr("beste_epoche", beste_ep)
        trial.set_user_attr("val_loss", bestes)
        trial.set_user_attr("n_params", npar)
        trial.set_user_attr("n_vars", paare[0][0].n_vars)
        trial.set_user_attr("ziel_dir", ziel_dir)
        # Abstand zum staerksten punktweisen Gegner - die Zahl, um die es im
        # Projekt geht. Nur berichtet, nicht optimiert (Abweichung 1 oben).
        vorsprung = [aus[lab]["modell"]["skill"] - aus[lab]["gbm"]["skill"]
                     for lab in lab_l
                     if np.isfinite(aus[lab].get("gbm", {}).get("skill", np.nan))]
        if vorsprung:
            trial.set_user_attr("vorsprung_gbm_mittel", float(np.mean(vorsprung)))
        for lab, d in aus.items():
            for verf, m in d.items():
                trial.set_user_attr(f"{verf}_skill_L{lab}", m["skill"])
                trial.set_user_attr(f"{verf}_rmse_L{lab}", m["rmse"])
                if verf == "modell":
                    trial.set_user_attr(f"modell_skillstreu_L{lab}",
                                        m["skill_streuung"])

        with open(os.path.join(ziel_dir, "summary.json"), "w") as f:
            json.dump({"trial": trial.number, **p, "skill_mittel_era5": wert,
                       "beste_epoche": beste_ep, "val_loss": bestes,
                       "n_params_je_falte": npar,
                       "n_vars": paare[0][0].n_vars,
                       "folds": list(args.folds),
                       "skill_streuung_falten": streuung,
                       **{f"{verf}_{kk}_L{lab}": vv
                          for lab, d in aus.items()
                          for verf, m in d.items()
                          for kk, vv in m.items()}}, f, indent=1)
        vg = trial.user_attrs.get("vorsprung_gbm_mittel", float("nan"))
        print(f"  Trial {trial.number}: Skill {wert:.4f} +- {streuung:.4f} "
              f"ueber {len(paare)} Falten  (Vorsprung Boosting {vg:+.4f}, "
              f"{npar/1000:.0f}k Parameter je Falte, Epoche {beste_ep})",
              flush=True)
        return wert

    return objective


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--setup", action="store_true",
                    help="Study anlegen und beenden")
    ap.add_argument("--target-trials", type=int, default=None,
                    help="abgeschlossene Trials der Study insgesamt "
                         "(Default: hpo.n_trials aus der Config)")
    ap.add_argument("--storage", default=None,
                    help="Optuna-Storage-URL; Default $OPTUNA_STORAGE, sonst "
                         "SQLite unter wind/results/")
    ap.add_argument("--n-stationen", type=int, default=0, help="0 = alle 204")
    # v2-Vorgaben. v1 lief mit 600 / 30 / 3 - beides zu knapp: das Training
    # sah damit nur rund 26-30 % der verfuegbaren Trainingszielstunden, und
    # bei 15 der 20 besten Trials lag die beste Epoche bei 29 oder 30, also
    # am Anschlag (wind/docs/hpo_bewertung.md 1 und 4). Zusammen mit der
    # Masken-Augmentierung deckt 2000 den Bestand praktisch vollstaendig ab.
    ap.add_argument("--fenster-pro-station", type=int, default=0,
                    help="Kappe je Station. 0 = KEINE Kappe, also der volle "
                         "Bestand (~26 430 Startpunkte je Station, 5.35 Mio. "
                         "insgesamt). Die Epochenlaenge steuert dann "
                         "--fenster-je-epoche, nicht diese Zahl.")
    ap.add_argument("--fenster-je-epoche", type=int, default=400_000,
                    help="Fenster je Trainingsepoche, je Epoche neu aus dem "
                         "VOLLEN Bestand gezogen. Entkoppelt die Epochenlaenge "
                         "von der Datensatzgroesse - ohne das dauerte eine "
                         "Epoche ueber alle 5.35 Mio. Fenster ~72 min und "
                         "Early Stopping wie Hyperband waeren blind.")
    ap.add_argument("--eval-je-epoche", type=int, default=120_000,
                    help="Fenster fuer den Validierungsverlust je Epoche, "
                         "FESTE Auswahl. Die abschliessende geschichtete "
                         "Bewertung laeuft immer ueber den ganzen Bestand.")
    # 72, nicht 70: die Bracketzahl von Hyperband ist
    # floor(log_3(max_resource / min_resource)) + 1, mit min_resource 8 also
    # floor(log_3(70/8)) + 1 = 2 gegen floor(log_3(72/8)) + 1 = 3. Zwei
    # Epochen mehr verdoppeln die Pruning-Aufloesung: Sprossen bei 8/24/72
    # statt nur 8/24. Mit 70 liefe ein Trial, der Epoche 24 ueberlebt, noch
    # 46 Epochen voellig ungeprueft durch.
    ap.add_argument("--max-epochen", type=int, default=200,
                    help="Obergrenze je Trial. 200 (Entscheidung des Nutzers "
                         "2026-08-24). Early Stopping mit --geduld ist der "
                         "eigentliche Mechanismus, die Schranke der "
                         "Rueckfall. In v1 war sie mit 30 bindend: bei 15 der "
                         "20 besten Trials lag die beste Epoche bei 29 "
                         "oder 30.")
    ap.add_argument("--min-resource", type=int, default=None,
                    help="erste Hyperband-Sprosse. Vorgabe: automatisch so, "
                         "dass die Leiter unter --max-epochen passt "
                         "(200 -> 7, Sprossen 7/21/63/189).")
    ap.add_argument("--geduld", type=int, default=8)
    # KREUZVALIDIERUNG, neu in v2. v1 lief auf Falte 0 allein, nach dem
    # Protokoll aus docs/validierung.md ("die HPO selbst laeuft auf Fold 0").
    # Entscheidung des Nutzers am 2026-08-24: die Selektion soll nicht an
    # einer Aufteilung haengen, Rechenzeit ist kein Kriterium.
    # Jeder Trial trainiert damit ein Modell je Falte und wird auf dem
    # Faltenmittel bewertet - rund dreifache Kosten je Trial.
    ap.add_argument("--folds", default="alle",
                    help="Falten der Kreuzvalidierung: 'alle' (Vorgabe, aus "
                         "cv.n_folds) oder eine Liste wie '0,1'. ACHTUNG: "
                         "'0' ist NICHT bitgleich zu v2 - der Sampler zieht "
                         "seit v2 aus einem eigenen Generator statt aus dem "
                         "globalen RNG, also andere Fenster je Epoche. "
                         "v1- und v2-Trialwerte sind nicht vergleichbar.")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sampler-seed", type=int, default=None,
                    help="Seed des TPE-Samplers. MUSS sich zwischen parallel "
                         "laufenden Workern UNTERSCHEIDEN. Der Sampler-RNG "
                         "lebt im Prozess, nicht im Storage: mit demselben "
                         "Seed ziehen zwei Worker in der Zufallsphase "
                         "(n_startup_trials) exakt dieselben Konfigurationen "
                         "und rechnen sie doppelt. Vorgabe cv.seed - richtig "
                         "fuer EINEN Worker, falsch fuer mehrere.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    args.folds = (list(range(int(cfg["cv"]["n_folds"])))
                  if str(args.folds).strip().lower() == "alle"
                  else [int(x) for x in str(args.folds).split(",") if x != ""])
    if not args.folds or any(not 0 <= f < cfg["cv"]["n_folds"]
                             for f in args.folds):
        raise SystemExit(f"--folds {args.folds} liegt ausserhalb von "
                         f"0..{cfg['cv']['n_folds'] - 1}")
    if len(set(args.folds)) != len(args.folds):
        raise SystemExit(f"--folds {args.folds} enthaelt Doppelte - dieselbe "
                         "Falte zweimal zu trainieren kostet Rechenzeit und "
                         "taeuscht eine Streuung vor, die keine ist.")
    ziel = args.target_trials or cfg["hpo"]["n_trials"]
    min_res = (args.min_resource if args.min_resource
               else hyperband_min_resource(args.max_epochen))
    # Sampler-Seed: je Worker verschieden, ohne dass jemand daran denken muss.
    # Vorgabe war cv.seed - richtig fuer EINEN Worker, falsch fuer elf, und
    # ein vergessenes Flag faellt erst in der Auswertung auf (zwei Worker
    # rechnen in der Zufallsphase dieselben Konfigurationen doppelt).
    # Aus Hostname und sichtbarer GPU ist er per Konstruktion eindeutig.
    if args.sampler_seed is not None:
        sampler_seed = args.sampler_seed
    else:
        roh = (f"{os.uname().nodename}|"
               f"{os.environ.get('CUDA_VISIBLE_DEVICES', '')}").encode()
        sampler_seed = int.from_bytes(
            hashlib.blake2b(roh, digest_size=4).digest(), "little")
    storage = (args.storage or os.environ.get("OPTUNA_STORAGE")
               or "sqlite:///" + os.path.join(cfg["paths"]["results"],
                                              study_name() + ".db"))
    # Nicht die nackte URL: ein Neustart der PostgreSQL hat am
    # 2026-08-30 alle 26 Worker getoetet. Siehe solar_bc/optuna_robust.py.
    storage = robustes_storage(storage)
    os.makedirs(cfg["paths"]["results"], exist_ok=True)

    study = optuna.create_study(
        study_name=study_name(), storage=storage, direction="maximize",
        sampler=optuna.samplers.TPESampler(
            n_startup_trials=N_STARTUP_TRIALS,
            # PFLICHT bei parallelen Workern. Ohne constant_liar sehen alle
            # 11 Worker beim Start dieselben (naemlich keine) abgeschlossenen
            # Trials und ziehen unabhaengig; laufende Trials gehen in die
            # Dichteschaetzung gar nicht ein. constant_liar rechnet sie als
            # vorlaeufig schlecht mit, sodass die Worker sich verteilen statt
            # dieselbe Region abzugrasen. Bei 11 Workern und nur 30
            # Ziel-Trials gibt es hoechstens zwei bis drei sequentielle
            # Wellen - das ist der einzige Hebel, der da noch wirkt.
            constant_liar=True,
            seed=sampler_seed),
        # v2: Hyperband statt MedianPruner. In v1 hat der Median-Pruner
        # 6 von 112 Trials gestoppt (5.4 %), alle bei Epoche 5 - danach nie
        # wieder. Bei einer Trialdauer im Stundenbereich ist das zu wenig:
        # aussichtslose Konfigurationen liefen voll durch. Hyperband gibt
        # allen wenig Budget und nur den Ueberlebenden viel, was genau die
        # Konstruktion ist, die ein langes Epochenbudget bezahlbar macht.
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=min_res, max_resource=args.max_epochen,
            reduction_factor=3),
        load_if_exists=True)

    # Hyperband partitioniert die Study in Brackets, deren ANZAHL von
    # max_resource abhaengt (siehe --max-epochen). Zwei Worker mit
    # verschiedenem --max-epochen wuerden dieselbe Study verschieden
    # aufteilen und ihre Sprossenvergleiche ueber inkonsistente Mengen
    # fuehren; ausserdem wandert min_resource mit, sodass die Sprossen bei
    # verschiedenen Epochen liegen und Trials mit kuerzerem Budget auf einer
    # fallenden Verlustkurve systematisch schlechter aussehen. Deshalb wird
    # das Budget beim ersten Worker in der Study festgeschrieben.
    fest = study.user_attrs.get("max_epochen")
    if fest is None:
        study.set_user_attr("max_epochen", args.max_epochen)
        study.set_user_attr("fenster_je_epoche", args.fenster_je_epoche)
        study.set_user_attr("eval_je_epoche", args.eval_je_epoche)
        study.set_user_attr("fenster_pro_station", args.fenster_pro_station)
        study.set_user_attr("folds", list(args.folds))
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
            f"'{study.study_name}' laeuft mit {fest}. Hyperband teilt die "
            "Study nach max_resource in Brackets - verschiedene Werte "
            "zerlegen die Sprossenvergleiche. Entweder denselben Wert "
            "benutzen oder die Study loeschen und neu anlegen - seit "
            "2026-08-27 gibt es keinen Versionszaehler mehr, der das von "
            "selbst trennt (wind_bc.hpo.study_name).")

    if args.setup:
        print(f"{study.study_name}: bereit ({len(study.trials)} Trials)")
        print(f"Sampler-Seed dieses Workers: {sampler_seed}"
              + ("" if args.sampler_seed is not None
                 else "  (abgeleitet aus Hostname + CUDA_VISIBLE_DEVICES, "
                      "also je Worker verschieden)"))
        print(f"Storage: {storage}")
        from wind_bc.hpo import (OFFEN, STATIK_WERTE_V2, W_REKON, W_STARK,
                                 WINDOW_LEN, ZIELFORM)
        kappe = (f"{args.fenster_pro_station} Fenster/Station"
                 if args.fenster_pro_station
                 else "KEINE Fensterkappe (voller Bestand)")
        nb = math.floor(math.log(args.max_epochen / min_res, 3)) + 1
        spr, r = [], min_res
        while r <= args.max_epochen:
            spr.append(r)
            r *= 3
        print(f"\nBudget je Trial: {kappe}, "
              f"{args.fenster_je_epoche:,} Fenster je Epoche, "
              f"{args.eval_je_epoche:,} fuer den Validierungsverlust")
        print(f"                 bis {args.max_epochen} Epochen, Geduld "
              f"{args.geduld}")
        print(f"Kreuzvalidierung: Falten {args.folds} - je Trial ein Modell "
              f"je Falte, Zielgroesse ist das Faltenmittel")
        print(f"Pruner: Hyperband, {nb} Bracket(s), Sprossen {spr}, "
              f"danach {args.max_epochen - spr[-1]} Epochen ungeprueft")
        print(f"Ziel: {ziel} abgeschlossene Trials")
        print("\nFESTGELEGT aus der Ablation (2026-08-20):")
        print(f"  zielform={ZIELFORM}  window_len={WINDOW_LEN}  "
              f"era5_merkmale=voll  kausal=False  Messkanal=an")
        print("FESTGELEGT aus HPO v1 (2026-08-24):")
        print(f"  w_stark={W_STARK}   (v1: Top-20 alle unter 0.05 "
              "bei Raum bis 2.0)")
        print(f"  w_rekon={W_REKON}  (v1: Top-20 0.085..0.155)")
        # AUS DEN VERTEILUNGEN GELESEN, nicht behauptet. Bis 2026-08-27
        # stand hier ein fest verdrahteter Text, und der war nach jeder
        # Suchraum-Aenderung falsch: er meldete `statik` und `lr_schedule`
        # noch als gesucht, nachdem beide festgenagelt waren, und nannte
        # `hidden_dim 64/96/128`, als die Achse laengst ganzzahlig war. Wer
        # den Bericht liest, um zu wissen was laeuft, wurde belogen.
        probe = optuna.create_study(
            sampler=optuna.samplers.RandomSampler(seed=0))
        pt = probe.ask()
        pp = sample_params(pt)
        vert = dict(pt.distributions)
        print(f"\nGESUCHT ({len(vert)} Achsen):")
        for k in sorted(vert):
            d = vert[k]
            if hasattr(d, "choices"):
                b = "/".join(str(c) for c in d.choices)
            else:
                b = f"{d.low:g}..{d.high:g}"
                if getattr(d, "log", False):
                    b += " log"
                elif getattr(d, "step", None) not in (None, 1):
                    b += f" Schritt {d.step:g}"
            print(f"    {k:<24} {b}")
        fest = {k: v for k, v in pp.items()
                if k not in vert and not isinstance(v, (list, dict))}
        if fest:
            print("\nNICHT GESUCHT, fest belegt:")
            for k in sorted(fest):
                print(f"    {k:<24} {fest[k]}")
        print("\nBegruendung je Achse: wind_bc/hpo.py, Abschnitt "
              "'Stand nach HPO v1'")
        print("Auswertung von v1:        wind/docs/hpo_bewertung.md")
        return

    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    ids = station_ids(cfg)
    if args.n_stationen:
        ids = ids[: args.n_stationen]
    hoehe = stationskoordinaten(cfg, ids)["hoehe"].to_numpy(float)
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
    # _tell-Phase und beendete am 2026-08-30 den ganzen Prozess.
    optimize_robust(study, make_objective(cfg, ids, args, geraet, hoehe),
                    n_trials=ziel, gc_after_trial=True,
                    callbacks=[stop_wenn_erreicht],
                    catch=(RuntimeError, ValueError))
    # `study.best_value` wirft ValueError, wenn (noch) kein Trial COMPLETE
    # ist - etwa wenn dieser Worker nur geprunte Trials hatte oder ein
    # anderer das Ziel vorher erreicht hat. Der Worker haette dann nach
    # vollstaendiger Arbeit einen Traceback hinterlassen.
    fertig = study.get_trials(deepcopy=False,
                              states=(optuna.trial.TrialState.COMPLETE,))
    if fertig:
        print(f"Worker fertig. Beste: {study.best_value:.4f} "
              f"{study.best_params}")
    else:
        print("Worker fertig. Noch kein abgeschlossener Trial in der Study.")


if __name__ == "__main__":
    main()
