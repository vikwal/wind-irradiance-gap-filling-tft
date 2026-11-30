#!/usr/bin/env python
"""Abschlusslauf Solar: die HPO-Gewinnerkonfiguration, kreuzvalidiert.

Was hier anders ist als `exp_tft_ablation.py`
---------------------------------------------
Der Ablationstreiber stammt aus der Zeit VOR der HPO und kennt deren
Parameter nicht: er faehrt feste Grundwerte (Lernrate 1e-3, kein Scheduler,
mit_kc aus, next_n_stations aus der Config). Nachgemessen am 2026-09-02
erreicht er damit Skill 0.24 gegen 0.31327 des besten Trials - der Unterschied
ist die Konfiguration, kein Fehler.

Dieses Skript nimmt die Parameter AUS DER STUDY und benutzt dieselben
Bausteine wie die HPO selbst (`baue_falten`, `trainiere`, `bewerte_falte` aus
scripts/hpo_tft.py), damit der Lauf die Wiederholung eines Trials ist und
keine zweite Implementierung davon. Aufgebaut wie
`wind/scripts/final_wind_tft.py`.

Zusaetzlich - und das ist der eigentliche Anlass - werden die Ergebnisse
AUFGEHOBEN: je Falte das Modell und die Vorhersagereihen. Der Ablationstreiber
haelt sein `state_dict` nur im Speicher und schreibt allein Kennzahlen; eine
spaetere Analyse haette nichts, woran sie arbeiten koennte.

Aufruf
------
    # je Falte ein Prozess, je eine GPU
    for k in 0 1 2; do CUDA_VISIBLE_DEVICES=$k scripts/final_solar_tft.py \\
        --trial best --fold $k --out-dir DIR & done; wait

Ausgabe je Falte
----------------
    modell_fold{k}.pt        state_dict, Parameter, Herkunftstrial, Stationen
    metriken_fold{k}.json    dieselben Kennzahlen wie die HPO sie rechnet
    reihen/fold{k}_L*.parquet  Vorhersage je Position, mit Station und Zeit

Die Reihen entstehen GEKACHELT: nur Fenster, deren Zielblock auf einem
Vielfachen von L beginnt, sodass jede Stunde hoechstens einmal Ziel ist. Ohne
das waere dieselbe Stunde in L Fenstern Ziel und jede Auswertung ueber die
Reihen zaehlte sie mehrfach.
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
torch.multiprocessing.set_sharing_strategy("file_system")

# Weiches Limit fuer offene Dateien auf das harte anheben.
#
# Die Strategie "file_system" legt je geteiltem Tensor eine Datei unter
# /dev/shm an und haelt sie offen. Auf L1 steht das weiche Limit bei 1024,
# das harte bei 1048576. Am 2026-09-03 ist der trainval-Lauf deshalb ZWEIMAL
# in bewerte_falte gescheitert, mit
#
#     RuntimeError: unable to mmap 98368 bytes ... Cannot allocate memory (12)
#
# Die Meldung fuehrt in die Irre: /dev/shm war zu 1 % belegt und 638 GB RAM
# waren frei. Nicht der Speicher war zu Ende, sondern die Deskriptoren.
# Beim zweiten Mal lief der Lauf schon mit nur zwei Workern - die Zahl der
# Worker war also nicht die Ursache.
try:
    import resource
    _weich, _hart = resource.getrlimit(resource.RLIMIT_NOFILE)
    if _weich < _hart:
        resource.setrlimit(resource.RLIMIT_NOFILE, (_hart, _hart))
except Exception as _e:                                   # pragma: no cover
    print(f"Hinweis: RLIMIT_NOFILE nicht angehoben ({_e})")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import optuna                                              # noqa: E402
from optuna.trial import FixedTrial                        # noqa: E402

from hpo_tft import (CONFIG, baue_falten, bewerte_falte,    # noqa: E402
                     modell_aus_checkpoint, straten, trainiere)
from solar_bc.config import load_config                     # noqa: E402
from solar_bc.hpo import sample_params, study_name          # noqa: E402
from solar_bc.optuna_robust import robustes_storage         # noqa: E402
from solar_bc.windows import station_ids                    # noqa: E402


def hole_params(storage, trial_wahl: str):
    """Konfiguration aus der Study, samt Herkunftsnachweis.

    Die Study haelt nur die GESUCHTEN Achsen; die geschlossenen stehen als
    Konstanten in solar_bc/hpo.py und kommen ueber `sample_params(FixedTrial)`
    zurueck - ein FixedTrial gibt fuer jede suggest_*-Anfrage den
    gespeicherten Wert, und was gar nicht gefragt wird, faellt als Konstante
    genauso an wie im Original. Dasselbe Verfahren wie beim Wind.
    """
    st = optuna.load_study(study_name=study_name(), storage=storage)
    if trial_wahl == "best":
        t = st.best_trial
    else:
        treffer = [x for x in st.trials if x.number == int(trial_wahl)]
        if not treffer:
            raise SystemExit(f"Trial {trial_wahl} gibt es nicht.")
        t = treffer[0]
    if t.state.name != "COMPLETE":
        raise SystemExit(f"Trial {t.number} ist {t.state.name}, nicht COMPLETE.")
    voll = sample_params(FixedTrial(t.params))
    # Gegenprobe gegen die params.json des Trials, wenn erreichbar. Weichen sie
    # ab, haben sich die Konstanten seit dem Trial geaendert und der Lauf waere
    # nicht seine Wiederholung.
    pfad = f"results/{study_name()}/trial_{t.number:03d}/params.json"
    if os.path.exists(pfad):
        with open(pfad) as f:
            datei = json.load(f)
        abw = {k: (voll.get(k), datei.get(k)) for k in voll
               if k in datei and voll.get(k) != datei.get(k)}
        if abw:
            raise SystemExit(f"Rekonstruktion weicht von {pfad} ab: {abw}")
        print(f"  Parameter gegen {pfad} geprueft: identisch")
    else:
        print(f"  {pfad} nicht da - Parameter rekonstruiert, ungeprueft")
    return t, voll


def zeitachsen(cfg, stationen):
    """DatetimeIndex je Station, in der Reihenfolge von ds.stationen.

    Der Datensatz haelt die Zeitachse nicht - er braucht sie nicht. Sie noch
    einmal aus den Parquets zu lesen ist billiger und ungefaehrlicher, als
    solar_bc/windows.py dafuer anzufassen. Gelesen wird NUR der Index.
    """
    return [pd.read_parquet(
        os.path.join(cfg["paths"]["processed"], f"Station_{s}.parquet"),
        columns=[]).index for s in stationen]


def gekachelte_starts(starts, T: int, L_schritte: int):
    """Maske auf ds.starts: nur Fenster, deren Zielblock auf einem Vielfachen
    von L beginnt. In modus "eval" liegt die Luecke mittig, also bei
    a = (T - L) // 2; mit (t0 + a) % L == 0 liegen die Bloecke je Station
    ueberlappungsfrei hintereinander."""
    a = (T - L_schritte) // 2
    t0 = np.asarray(starts)[:, 1].astype(np.int64)
    return ((t0 + a) % max(L_schritte, 1)) == 0


def reihen_einer_falte(cfg, modell, ds_ev, mu, sd, geraet, workers, zeiten,
                       fold):
    """Vorhersagereihen je Lueckenlaenge, mit Station und Zeitstempel."""
    # KOPIE als Array, nicht als Liste: `starts` ist seit dem 2026-09-02 ein
    # (n, 2)-int32-Array, und __getitem__ indiziert es zweidimensional. Eine
    # gefilterte Python-Liste braeche dort.
    alle_starts = np.asarray(ds_ev.starts).copy()
    aus = {}
    try:
        for label, L in straten(cfg, ds_ev.fenster_stunden):
            L_schritte = int(round(L * ds_ev.schritte_pro_stunde))
            maske = gekachelte_starts(alle_starts, int(ds_ev.T), L_schritte)
            ds_ev.starts = alle_starts[maske]
            if len(ds_ev.starts) == 0:
                continue
            ds_ev.feste_luecke = L
            lv = DataLoader(ds_ev, batch_size=256, num_workers=workers)
            teile = []
            with torch.no_grad():
                for bi, (x, y, mk, rk, si, Ls, cams, era5) in enumerate(lv):
                    # WOERTLICH wie in bewerte_falte (hpo_tft.py): modell(x, si).
                    # Waeren es hier zwei verschiedene Aufrufe, wichen Reihen
                    # und Kennzahlen voneinander ab, ohne dass es auffiele.
                    p = (modell(x.to(geraet), si.to(geraet)) * sd + mu).cpu()
                    # Fensterindex im Datensatz -> (Station, Startschritt)
                    basis = bi * 256
                    for j in range(len(si)):
                        sidx, t0 = (int(ds_ev.starts[basis + j, 0]),
                                    int(ds_ev.starts[basis + j, 1]))
                        for zi, ziel in enumerate(("ghi", "dhi")):
                            m = mk[j, :, zi].numpy()
                            if not m.any():
                                continue
                            pos = np.flatnonzero(m)
                            teile.append(pd.DataFrame({
                                "station_id": ds_ev.stationen[sidx],
                                "zeit": zeiten[sidx][t0 + pos],
                                "ziel": ziel,
                                "stratum": label,
                                "pos_in_luecke": np.arange(len(pos)),
                                "y_obs": y[j, pos, zi].numpy(),
                                "y_modell": p[j, pos, zi].numpy(),
                                "y_cams": cams[j, pos, zi].numpy(),
                                "y_era5": era5[j, pos, zi].numpy(),
                            }))
            if teile:
                d = pd.concat(teile, ignore_index=True)
                d["fold"] = fold
                aus[label] = d
    finally:
        ds_ev.starts = alle_starts
        ds_ev.feste_luecke = None
    return aus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--trial", default="best", help="'best' oder eine Nummer")
    ap.add_argument("--fold", type=int, required=True,
                    help="Bei --phase trainval/voll bedeutungslos, aber als "
                         "Namensbestandteil noch verlangt: 0 nehmen.")
    ap.add_argument("--phase", default="falte",
                    choices=("falte", "trainval", "voll"),
                    help="falte    - eine Falte, Bewertung auf der Falte "
                         "(Kreuzvalidierung, wie bisher)\n"
                         "trainval - EIN Modell auf allem ausser dem "
                         "Testset, Bewertung auf dem TESTSET\n"
                         "voll     - EIN Modell auf ALLEN Daten, keine "
                         "Bewertung. Fuer das Fuellen der echten Luecken.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--storage", default=None)
    ap.add_argument("--n-stations", type=int, default=0, help="0 = alle")
    ap.add_argument("--ohne-stationen", default="",
                    help="Stationen ausschliessen, kommagetrennt. Fuer die "
                         "Leave-Stations-Out-Diagnose (solar_bc/lso.py); "
                         "leer = unveraendertes Verhalten.")
    ap.add_argument("--fenster-pro-station", type=int, default=1500)
    ap.add_argument("--max-epochen", type=int, default=60)
    ap.add_argument("--geduld", type=int, default=8)
    ap.add_argument("--epochen-fest", type=int, default=None,
                    help="Early Stopping abschalten und genau so viele "
                         "Epochen rechnen (z.B. die beste Epoche des Trials)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ohne-reihen", action="store_true")
    ap.add_argument("--nur-bewerten", action="store_true",
                    help="Nicht trainieren, sondern modell_<marke>.pt aus "
                         "--out-dir laden und nur bewerten. Fuer den Fall, "
                         "dass das Training durchlief und erst die Bewertung "
                         "gescheitert ist - am 2026-09-03 an einer "
                         "mmap-Grenze bei fuenf gleichzeitigen Prozessen auf "
                         "demselben Host. 3.5 h Training dafuer zu "
                         "wiederholen waere Verschwendung.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["_basis"] = os.path.dirname(os.path.abspath(args.config))
    storage = robustes_storage(args.storage or os.environ["OPTUNA_STORAGE"])
    trial, p = hole_params(storage, args.trial)
    print(f"Konfiguration aus Trial {trial.number} (Skill {trial.value:.5f})")
    for k, v in sorted(p.items()):
        print(f"    {k:24s} {v}")

    seed = cfg["cv"]["seed"]
    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    ids = station_ids(cfg)
    # AUSSCHLUSS VOR der Kappung, wie auf der Windseite: sonst haengt es von
    # --n-stations ab, ob eine ausgeschlossene Station ueberhaupt in der
    # Liste war, und ein Rauchtest scheitert an einer Station, die er gar
    # nicht geladen haette.
    raus = {x.strip() for x in args.ohne_stationen.split(",") if x.strip()}
    if raus:
        fehlt = raus - set(ids)
        if fehlt:
            raise SystemExit(f"--ohne-stationen kennt {sorted(fehlt)} nicht")
        ids = [x for x in ids if x not in raus]
        print(f"  {len(raus)} Station(en) ausgeschlossen: {sorted(raus)}")
    if args.n_stations:
        ids = ids[: args.n_stations]
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "reihen"), exist_ok=True)

    if args.phase == "falte":
        print(f"Falte {args.fold} bauen ({len(ids)} Stationen) ...", flush=True)
        paare = baue_falten(cfg, ids, [args.fold], seed, p,
                            args.fenster_pro_station)
        ds_tr, ds_ev = paare[0]
        marke, ausw_modus = f"fold{args.fold}", "eval"
    else:
        # trainval und voll bauen auf DENSELBEN Bausteinen auf - nur der Topf
        # der Zielstunden ist ein anderer. `baue_falten` liefert flache
        # Kopien, deren `modus` nachtraeglich umgestellt werden darf; genau
        # dafuer wertet FensterDatensatz.__getitem__ ihn erst beim Zugriff
        # aus. Ein zweiter Aufbau waere reine Wartezeit und - schlimmer - eine
        # zweite Stelle, an der die Datensatzargumente stimmen muessten.
        print(f"{args.phase} bauen ({len(ids)} Stationen) ...", flush=True)
        paare = baue_falten(cfg, ids, [0], seed, p, args.fenster_pro_station)
        ds_tr, ds_ev = paare[0]
        ds_tr.modus = "trainval" if args.phase == "trainval" else "voll"
        if args.phase == "trainval":
            ds_ev.modus, marke, ausw_modus = "test", "trainval", "test"
        else:
            # Beim Vollmodell gibt es NICHTS zu bewerten: jede Stunde war
            # Trainingsziel. Der Bewertungsdatensatz bleibt nur bestehen,
            # weil `trainiere` ein Paar erwartet - sein Verlust wird nicht
            # als Guete berichtet und darf es auch nicht.
            marke, ausw_modus = "voll", None
            if args.epochen_fest is None:
                raise SystemExit(
                    "--phase voll braucht --epochen-fest: es gibt keinen "
                    "unabhaengigen Datensatz, auf dem Early Stopping "
                    "stoppen koennte. Die Epochenzahl kommt aus dem "
                    "kreuzvalidierten Lauf.")
        print(f"  Zieltopf Training: {ds_tr.modus}, "
              f"Bewertung: {ds_ev.modus}")
    print(f"  {len(ds_tr.stationen)} Stationen, {len(ds_tr.starts)} Fenster, "
          f"T={ds_tr.T} Schritte, {ds_tr.n_vars} Variablen", flush=True)

    t0 = time.time()
    stand = {"t": time.time()}

    def melde(ep, val):
        jetzt = time.time()
        print(f"  Epoche {ep:3d}  Verlust {val:.5f}  "
              f"{jetzt - stand['t']:.0f} s", flush=True)
        stand["t"] = jetzt

    ep_max = args.epochen_fest or args.max_epochen
    geduld = 10 ** 9 if args.epochen_fest else args.geduld
    pfad_modell = os.path.join(args.out_dir, f"modell_{marke}.pt")
    if args.nur_bewerten:
        if not os.path.exists(pfad_modell):
            raise SystemExit(f"--nur-bewerten, aber {pfad_modell} fehlt.")
        ck = torch.load(pfad_modell, map_location=geraet, weights_only=False)
        if ck.get("modus") != args.phase:
            raise SystemExit(f"{pfad_modell} hat modus={ck.get('modus')!r}, "
                             f"verlangt ist {args.phase!r}.")
        modell, mu, sd = modell_aus_checkpoint(ds_tr, p, ck, geraet, seed)
        modell.eval()
        beste_ep = int(ck.get("beste_epoche", 0))
        print(f"modell_{marke}.pt geladen, beste Epoche {beste_ep} - "
              f"NICHT neu trainiert")
    else:
        modelle, mu, sd, bestes, beste_ep, verlauf = trainiere(
            cfg, paare, p, geraet, seed, ep_max, geduld, args.workers,
            melde=melde)
        modell = modelle[0]
        verlauf.to_csv(os.path.join(args.out_dir,
                                    f"verlauf_{marke}.csv"), index=False)
        print(f"Training fertig: beste Epoche {beste_ep}, "
              f"{(time.time()-t0)/60:.0f} min", flush=True)

        torch.save({"state_dict": modell.state_dict(), "params": p,
                    "aus_trial": trial.number,
                    "skill_hpo": float(trial.value),
                    "study": study_name(), "modus": args.phase,
                    "trainiert_auf": ds_tr.modus,
                    "fold": args.fold if args.phase == "falte" else None,
                    "beste_epoche": int(beste_ep),
                    "stationen": ds_tr.stationen,
                    "obs_mu": mu.detach().cpu().numpy().tolist(),
                    "obs_sd": sd.detach().cpu().numpy().tolist()},
                   pfad_modell)
        print(f"modell_{marke}.pt gesichert")

    if ausw_modus is None:
        print("Vollmodell - KEINE Bewertung. Jede Stunde war Trainingsziel; "
              "eine Kennzahl hier waere eine Kennzahl auf Trainingsdaten.")
        with open(os.path.join(args.out_dir, "metriken_voll.json"), "w") as f:
            json.dump({"aus_trial": trial.number, "modus": "voll",
                       "epochen": int(beste_ep),
                       "stationen": len(ds_tr.stationen),
                       "metriken": None,
                       "hinweis": "Vollmodell: alle Stunden im Training, "
                                  "deshalb keine Guete. Die belastbaren "
                                  "Zahlen stehen im kreuzvalidierten Lauf "
                                  "und im Testlauf (metriken_trainval.json)."},
                      f, indent=1)
        print(f"\nFertig. {args.out_dir}")
        return

    print(f"Bewertung auf modus={ds_ev.modus} ...", flush=True)
    d = bewerte_falte(cfg, modell, ds_ev, mu, sd, geraet, args.workers)
    zielwerte = [d[(z, lab)]["cams"]["skill"] for z in ("ghi", "dhi")
                 for lab, _ in straten(cfg, ds_ev.fenster_stunden)]
    skill = float(np.mean(zielwerte))
    wo = ("dieser Falte" if args.phase == "falte" else "auf dem TESTSET")
    print(f"  Zielgroesse {wo}: {skill:.5f}  "
          f"(Trialmittel der HPO ueber drei Falten war {trial.value:.5f})")
    with open(os.path.join(args.out_dir,
                           f"metriken_{marke}.json"), "w") as f:
        json.dump({"aus_trial": trial.number,
                   "modus": args.phase,
                   "trainiert_auf": ds_tr.modus,
                   "bewertet_auf": ds_ev.modus,
                   "fold": args.fold if args.phase == "falte" else None,
                   "beste_epoche": int(beste_ep), "skill_ziel": skill,
                   "stationen": len(ds_tr.stationen),
                   "verfahren": (
                       "Eine Falte der Kreuzvalidierung. Testzellen sind "
                       "weder Trainings- noch Bewertungsziel."
                       if args.phase == "falte" else
                       "EIN Modell auf allem ausser dem Testset, EINE "
                       "Bewertung auf dem Testset. Keine Faltenmittelung, "
                       "keine Streuung ueber Aufteilungen."),
                   "metriken": {f"{z}|{lab}": v for (z, lab), v in d.items()}},
                  f, indent=1, default=float)

    if not args.ohne_reihen:
        print("Reihen schreiben ...", flush=True)
        zeiten = zeitachsen(cfg, ds_ev.stationen)
        r = reihen_einer_falte(cfg, modell, ds_ev, mu, sd, geraet,
                               args.workers, zeiten,
                               args.fold if args.phase == "falte" else -1)
        for label, df in r.items():
            df = df.sort_values(["ziel", "station_id", "zeit"],
                                ignore_index=True)
            pfad = os.path.join(args.out_dir, "reihen",
                                f"{marke}_L{label}.parquet")
            df.to_parquet(pfad, index=False)
            print(f"  {os.path.basename(pfad)}: {len(df)} Zeilen, "
                  f"{df.station_id.nunique()} Stationen")
    print(f"\nFertig. {args.out_dir}")


if __name__ == "__main__":
    main()
