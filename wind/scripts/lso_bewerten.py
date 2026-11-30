#!/usr/bin/env python
"""Leave-Stations-Out, Windseite: Bewertung der zurueckgehaltenen Stationen.

Angelegt 2026-09-04. Abschnitt IV-B des Papiers verspricht diese Diagnose,
und der Konfigurationsschalter `cv.leave_stations_out` stand seit Monaten
da, ohne dass ihn Code gelesen haette.

Die Frage
---------
Das Modell lernt die stationsfeste Abweichung der Reanalyse ueber ein
Stations-Embedding. Was bleibt davon an einer Station uebrig, die beim
Training nicht dabei war? Fuer eine neue Station gibt es keine gelernte
Zeile in der Einbettungstabelle - wohl aber ihre Gelaendemerkmale, ihre
Nachbarn und die Reanalyse.

Der Aufbau
----------
`wind/scripts/run_lso_wind.sh` trainiert je Gruppe ein Modell auf den 184
nicht zurueckgehaltenen Stationen, mit der Konfiguration des Papiers und
derselben Epochenzahl. Dieses Skript bewertet dasselbe Modell auf den
Testzellen der 20 zurueckgehaltenen Stationen.

Vier Dinge, die dabei stimmen muessen und leicht zu uebersehen sind:

1. **Die Standardisierung muss die des TRAININGS bleiben.** `mu`, `sd`,
   `obs_mu/sd` und `nb_mu/sd` entstehen im Datensatz aus den GELADENEN
   Stationen. Der Bewertungsdatensatz laedt alle 204 (die zurueckgehaltenen
   Stationen brauchen ihre echten Nachbarn), haette damit aber andere
   Konstanten als das Training. Sie werden hier aus derselben
   Stationsteilmenge in derselben Reihenfolge neu gebildet und ueberschrieben
   - dadurch bitgleich zum Training.

2. **Die Gelaendemerkmale ebenso.** `lade_topo` standardisiert ueber die
   uebergebenen Stationen; mit `roh=True` kommt die unstandardisierte Matrix
   fuer alle 204, und mu/sd kommen aus den 184 Trainingszeilen.

3. **Das Embedding braucht einen Ersatz.** Zwei Varianten, beide auf
   denselben Positionen:
       nachbar  die Zeile der geodaetisch naechsten TRAININGSSTATION
       mittel   das Spaltenmittel ueber alle gelernten Zeilen
   Die erste unterstellt, dass sich benachbarte Stationen aehnlich verhalten,
   die zweite unterstellt gar nichts. Ihr Abstand sagt, wie viel im
   Embedding ortsgebunden ist.

4. **Alle 204 Stationen bleiben als KONTEXT geladen.** Eine neue Station hat
   im Einsatz die uebrigen Stationen des Netzes als Nachbarn; sie
   wegzulassen waere eine Einschraenkung, die es nicht gibt.

Die Vergleichszahlen
--------------------
    Station im Training, dasselbe Modell   metriken_testmodell.json des
                                           LSO-Laufs (die 184 Stationen)
    Station im Training, Modell des Papiers  reihen_testmodell/ von
                                           trial071_richtung, auf dieselben
                                           60 Stationen eingeschraenkt
    Station NICHT im Training              was dieses Skript rechnet
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from hpo_wind_tft import (BEWERTUNG_MAX_SPAN, DEFAULT_CONFIG,      # noqa: E402
                          baue_falten, bewerte_falte, straten)
from final_wind_tft import (bewerte_richtung, hole_params,          # noqa: E402
                            je_station, reihen_einer_falte, zeitachsen)
from solar_bc.optuna_robust import robustes_storage                 # noqa: E402
from solar_bc.tft_imputer import TFTImputer                         # noqa: E402
from wind_bc.config import load_config                              # noqa: E402
from wind_bc.windows import (bewertung_vereinheitlichen, lade_topo,  # noqa: E402
                             station_ids, stationskoordinaten,
                             zielform_anwenden)

_GEOD = None


def _geod():
    global _GEOD
    if _GEOD is None:
        from pyproj import Geod
        _GEOD = Geod(ellps="WGS84")
    return _GEOD


def statistiken_der_teilmenge(ds, behalten_idx):
    """mu/sd/obs/nb/git so, wie sie ein Datensatz NUR aus `behalten_idx` haette.

    Wortgleich zu FensterDatensatz.__init__ - inklusive der float64-
    Akkumulation, die dort ausfuehrlich begruendet ist (zwei numpy-Versionen
    summieren float32 verschieden, und der Unterschied wandert ueber die
    Normierung in jede Modelleingabe). Die Reihenfolge der Verkettung ist
    dieselbe wie im Training, weil `behalten_idx` aufsteigend durchlaufen
    wird und die Stationsliste dieselbe Sortierung hat.
    """
    idx = sorted(int(i) for i in behalten_idx)
    alle = np.concatenate([ds.X[i] for i in idx], axis=0)
    mu = alle.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = alle.std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-6] = 1.0

    o = np.concatenate([ds.obs[i] for i in idx], axis=0).astype(np.float64)
    obs_mu = np.zeros(o.shape[1], np.float32)
    obs_sd = np.ones(o.shape[1], np.float32)
    obs_mu[0] = np.nanmean(o[:, 0])
    obs_sd[0] = max(float(np.nanstd(o[:, 0])), 1e-6)

    if ds.nachbar_x and ds.nachbar_x[0].shape[1]:
        nx = np.concatenate([ds.nachbar_x[i] for i in idx],
                            axis=0).astype(np.float64)
        nb_mu = np.nanmean(nx, 0).astype(np.float32)
        nb_sd = np.nanstd(nx, 0).astype(np.float32)
        nb_sd[nb_sd < 1e-6] = 1.0
    else:
        nb_mu = nb_sd = np.zeros(0, np.float32)

    if getattr(ds, "next_n_grid_points", 0) > 0:
        gx = np.concatenate([ds.gitter_x[i] for i in idx],
                            axis=0).astype(np.float64)
        git_mu = np.nanmean(gx, 0).astype(np.float32)
        git_sd = np.nanstd(gx, 0).astype(np.float32)
        git_sd[git_sd < 1e-6] = 1.0
    else:
        git_mu = git_sd = np.zeros(0, np.float32)
    return dict(mu=mu, sd=sd, obs_mu=obs_mu, obs_sd=obs_sd,
                nb_mu=nb_mu, nb_sd=nb_sd, git_mu=git_mu, git_sd=git_sd)


def naechste_trainingsstation(cfg, alle, trainiert):
    """Je Station in `alle` der Index IN `trainiert` der naechsten solchen.

    Fuer eine Trainingsstation ist das sie selbst (Abstand null), fuer eine
    zurueckgehaltene der geodaetisch naechste Nachbar, der ein gelerntes
    Embedding hat. Dieselbe Idee wie der Topo-Rueckfall in `lade_topo`, und
    aus demselben Grund geodaetisch statt ueber einen Mittelwert: eine
    Station 20 km entfernt steht in demselben Gelaende, das Netzmittel nicht.
    """
    koord = stationskoordinaten(cfg, list(alle)).set_index("station_id")
    la = koord.loc[list(alle), "lat"].to_numpy(float)
    lo = koord.loc[list(alle), "lon"].to_numpy(float)
    t_pos = [alle.index(s) for s in trainiert]
    tla, tlo = la[t_pos], lo[t_pos]
    aus = np.empty(len(alle), dtype=np.int64)
    dist = np.zeros(len(alle), dtype=float)
    for i in range(len(alle)):
        _, _, d = _geod().inv(np.full(len(tlo), lo[i]),
                              np.full(len(tla), la[i]), tlo, tla)
        j = int(np.argmin(d))
        aus[i] = j
        dist[i] = d[j]
    return aus, dist


def baue_vorhersage(ck, p, ds_ev, cfg, geraet, variante, ersatz_idx,
                    ist_zurueck, topo_ev, seed):
    """(vorhersage, modell) fuer eine Ersatzvariante des Embeddings.

    Der Aufbau folgt `hpo_wind_tft.modellbauer`; er ist hier NICHT
    wiederverwendbar, weil dort Embedding-Index und Topo-Zeile beide ueber
    denselben Stationsindex laufen. Genau das muss hier auseinandergehen:
    die Topo-Zeile ist die der ECHTEN Station (Gelaendemerkmale gibt es fuer
    jede Station, auch ohne Messung), der Embedding-Index der einer
    Ersatzstation.
    """
    n_train = len(ck["stationen"])
    guard = tuple(cfg["target"]["guard"])
    form = p["zielform"]
    n_ziele = int(ck.get("n_ziele", 1))
    n_st_modell = n_train + (1 if variante == "mittel" else 0)

    torch.manual_seed(seed)
    modell = TFTImputer(
        n_vars=ds_ev.n_vars, hidden_dim=p["hidden_dim"],
        num_heads=p["num_heads"], n_stations=n_st_modell,
        static_dim=topo_ev.shape[1] if topo_ev is not None else 0,
        dropout=p["dropout"],
        station_embedding_dim=p["station_embedding_dim"],
        num_rnn_layers=p["num_rnn_layers"], n_targets=n_ziele,
        kausal=False).to(geraet)

    sd_ = dict(ck["state_dict"])
    idx = np.array(ersatz_idx, dtype=np.int64, copy=True)
    if variante == "mittel":
        # Eine zusaetzliche Zeile, das Spaltenmittel der gelernten, und NUR
        # die zurueckgehaltenen Stationen zeigen darauf. Die Trainings-
        # stationen behalten ihre eigene Zeile, sonst maesse die Variante
        # zwei Dinge auf einmal.
        w = sd_["station_emb.weight"]
        sd_["station_emb.weight"] = torch.cat(
            [w, w.mean(dim=0, keepdim=True)], dim=0)
        idx[np.asarray(ist_zurueck, dtype=bool)] = n_train
    modell.load_state_dict(sd_)
    modell.eval()

    ersatz = torch.as_tensor(idx, dtype=torch.long, device=geraet)
    topo_t = (topo_ev.to(geraet) if topo_ev is not None else None)
    obs_mu = float(ds_ev.obs_mu[0])
    obs_sd = float(ds_ev.obs_sd[0])

    def vorhersage(x, si, ref):
        si_emb = ersatz[si]
        roh = modell(x, si_emb, topo_t[si] if topo_t is not None else None)
        ws = roh[..., :1]
        if form == "absolut":
            ws = ws * obs_sd + obs_mu
        elif form == "faktor":
            ws = ws + 1.0
        ws = zielform_anwenden(ws, ref[..., :1], form, guard)
        if n_ziele == 1:
            return ws
        return torch.cat([ws, roh[..., 1:]], dim=-1)

    return vorhersage, modell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--trial", default="71")
    ap.add_argument("--storage", default=None)
    ap.add_argument("--lauf-dir", required=True,
                    help="Verzeichnis eines LSO-Laufs, z. B. .../lso_g0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--varianten", default="nachbar,mittel")
    ap.add_argument("--ohne-reihen", action="store_true")
    ap.add_argument("--n-stationen", type=int, default=0,
                    help="nur fuer den Rauchtest: Stationsliste kappen, "
                         "genau wie --n-stationen in final_wind_tft.py")
    args = ap.parse_args()

    cfg = load_config(args.config)
    storage = robustes_storage(args.storage or os.environ["OPTUNA_STORAGE"])
    trial, p = hole_params(storage, args.trial)
    seed = cfg["cv"]["seed"]
    geraet = "cuda" if torch.cuda.is_available() else "cpu"

    pfad_ck = os.path.join(args.lauf_dir, "modell_testmodell.pt")
    ck = torch.load(pfad_ck, map_location="cpu", weights_only=False)
    trainiert = [str(s) for s in ck["stationen"]]
    mit_richtung = bool(ck.get("mit_richtung", False))
    alle = station_ids(cfg)
    if args.n_stationen:
        alle = alle[: args.n_stationen]
    zurueck = [s for s in alle if s not in set(trainiert)]
    print(f"{pfad_ck}: {len(trainiert)} Trainingsstationen, "
          f"{len(zurueck)} zurueckgehalten, mit_richtung={mit_richtung}")
    if not zurueck:
        raise SystemExit("keine zurueckgehaltenen Stationen - falscher Lauf?")

    abw = {k: (p.get(k), ck["params"].get(k))
           for k in set(p) | set(ck["params"]) if p.get(k) != ck["params"].get(k)}
    if abw:
        raise SystemExit(f"{pfad_ck} wurde mit anderen Parametern trainiert: {abw}")

    print("Bewertungsdatensatz ueber ALLE Stationen bauen ...", flush=True)
    paare = baue_falten(cfg, alle, [0], seed, p, 0, mit_richtung=mit_richtung)
    ds = copy.copy(paare[0][1])
    ds.fold, ds.modus = 0, "test"
    ds = bewertung_vereinheitlichen(cfg, ds, BEWERTUNG_MAX_SPAN)
    print(f"  {len(ds.stationen)} Stationen, {len(ds.starts)} Fenster, "
          f"{ds.n_vars} Variablen", flush=True)

    # --- Standardisierung auf den Trainingsstand zuruecksetzen -------------
    pos_train = [i for i, s in enumerate(ds.stationen) if s in set(trainiert)]
    if len(pos_train) != len(trainiert):
        raise SystemExit(
            f"{len(pos_train)} von {len(trainiert)} Trainingsstationen im "
            "Bewertungsdatensatz gefunden - Stationsliste passt nicht.")
    st = statistiken_der_teilmenge(ds, pos_train)
    for k, v in st.items():
        setattr(ds, k, v)
    print("  Standardisierung auf die 184 Trainingsstationen zurueckgesetzt")

    # --- Gelaendemerkmale, mit den mu/sd des Trainings ---------------------
    topo_ev = None
    if p["statik"] in ("topo", "beides"):
        spalten = cfg["static_covariates"]["topo"]
        roh = lade_topo(cfg, ds.stationen, spalten, roh=True)
        a_tr = roh[np.asarray(pos_train)]
        mu = np.nanmean(a_tr, axis=0)
        sd = np.nanstd(a_tr, axis=0)
        sd[sd < 1e-6] = 1.0
        z = np.nan_to_num((roh - mu) / sd, nan=0.0).astype(np.float32)
        topo_ev = torch.from_numpy(z)
        print(f"  Topo {z.shape}, standardisiert mit den Trainingsstationen")

    ersatz_idx, ersatz_dist = naechste_trainingsstation(cfg, list(ds.stationen),
                                                        trainiert)
    d_zur = [ersatz_dist[i] / 1000.0 for i, s in enumerate(ds.stationen)
             if s in set(zurueck)]
    print(f"  Ersatzstation im Median {np.median(d_zur):.1f} km entfernt "
          f"(max {np.max(d_zur):.1f} km)")

    # --- Nur die zurueckgehaltenen Stationen bewerten ----------------------
    ist_zurueck = np.array([s in set(zurueck) for s in ds.stationen],
                           dtype=bool)
    idx_zur = np.flatnonzero(ist_zurueck).astype(np.int64)
    voll_starts = ds.starts
    ds.starts = voll_starts[np.isin(voll_starts[:, 0], idx_zur)]
    print(f"  {len(ds.starts)} Fenster an den zurueckgehaltenen Stationen")

    koord = stationskoordinaten(cfg, list(ds.stationen))
    hoehe = koord["hoehe"].to_numpy(float)
    T = float(ds.T)
    lab = [x for x, _ in straten(cfg, T)]
    zeiten = zeitachsen(cfg, ds.stationen) if not args.ohne_reihen else None

    aus = {"aus_trial": trial.number, "lauf": args.lauf_dir,
           "n_training": len(trainiert), "n_zurueck": len(zurueck),
           "zurueckgehalten": zurueck,
           "ersatz_km_median": float(np.median(d_zur)),
           "ersatz_km_max": float(np.max(d_zur)),
           "verfahren": "Modell auf 184 Stationen trainiert, bewertet auf "
                        "den Testzellen der 20 zurueckgehaltenen. Alle 204 "
                        "Stationen als Kontext geladen, Standardisierung und "
                        "Topo-mu/sd aus dem Training, Embedding ersetzt.",
           "varianten": {}}

    for variante in [v.strip() for v in args.varianten.split(",") if v.strip()]:
        print(f"\n=== Variante {variante!r} ===", flush=True)
        vorhersage, _ = baue_vorhersage(ck, p, ds, cfg, geraet, variante,
                                        ersatz_idx, ist_zurueck, topo_ev,
                                        seed)
        t0 = time.time()
        d = bewerte_falte(cfg, vorhersage, ds, geraet, args.workers, hoehe)
        sk = float(np.mean([d[x]["modell"]["skill"] for x in lab]))
        print(f"  mittlerer Skill {sk:.5f}  ({(time.time()-t0)/60:.0f} min)")
        for x in lab:
            print(f"    L{x:>4}: {d[x]['modell']['skill']:.4f}")
        eintrag = {"test": d, "skill_mittel_test": sk}
        if mit_richtung:
            r = bewerte_richtung(cfg, vorhersage, ds, geraet, args.workers)
            eintrag["richtung"] = r
            for lb, rr in r.items():
                print(f"    Richtung L{lb}: Modell {rr['modell']['mae_grad']:.1f} "
                      f"Grad, ERA5 {rr['era5']['mae_grad']:.1f} Grad")
        aus["varianten"][variante] = eintrag

        if not args.ohne_reihen:
            unter = os.path.join(args.lauf_dir, f"reihen_lso_{variante}")
            os.makedirs(unter, exist_ok=True)
            r, rr = reihen_einer_falte(cfg, vorhersage, ds, geraet,
                                       args.workers, zeiten, -1, "test")
            for label, df in r.items():
                df = df.sort_values(["station_id", "zeit"], ignore_index=True)
                dop = int(df.duplicated(["station_id", "zeit"]).sum())
                if dop:
                    raise SystemExit(f"L{label}: {dop} Doppelungen")
                df.to_parquet(os.path.join(unter, f"test_L{label}.parquet"),
                              index=False)
                je_station(df).to_csv(
                    os.path.join(unter, f"test_L{label}_je_station.csv"),
                    index=False)
                print(f"    test_L{label}.parquet: {len(df)} Zeilen")
            for label, df in rr.items():
                df = df.sort_values(["station_id", "zeit"], ignore_index=True)
                df.to_parquet(
                    os.path.join(unter, f"richtung_test_L{label}.parquet"),
                    index=False)

    with open(os.path.join(args.lauf_dir, "metriken_lso.json"), "w") as f:
        json.dump(aus, f, indent=1, default=float)
    print(f"\nFertig: {args.lauf_dir}/metriken_lso.json")


if __name__ == "__main__":
    main()
