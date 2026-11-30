#!/usr/bin/env python
"""Leave-Stations-Out, Solarseite: Bewertung der zurueckgehaltenen Stationen.

Gegenstueck zu wind/scripts/lso_bewerten.py; dort steht die ausfuehrliche
Begruendung des Aufbaus. Zwei Unterschiede zur Windseite:

* Die Solarkonfiguration fuehrt KEINE Gelaendemerkmale (statik = nur
  Stations-ID, ein gemessenes Ergebnis der Ablation), also ist das
  Embedding der EINZIGE stationsspezifische statische Eingang. Was ohne
  gelernte Zeile uebrig bleibt, kommt hier allein aus Satellit, Reanalyse
  und Nachbarstationen - die Diagnose ist damit schaerfer als beim Wind.
* `bewerte_falte` und `reihen_einer_falte` bekommen auf dieser Seite das
  MODELL statt einer Vorhersagefunktion. Der Ersatzindex wird deshalb in
  einen duennen Wrapper gelegt, der `modell(x, si)` abfaengt, statt in eine
  Closure.

Die Normierungsstatistik ist auch hier auf den Trainingsstand
zurueckzusetzen. Sie entsteht in solar_bc/windows.py aus den ZIELSTATIONEN
(`self.X[:self.n_ziele]`), und der Bewertungsdatensatz hat 94 davon statt der
79, mit denen trainiert wurde.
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
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hpo_tft import (CONFIG, baue_falten, baue_modell_leer,      # noqa: E402
                     bewerte_falte, straten)
from final_solar_tft import (hole_params, reihen_einer_falte,     # noqa: E402
                             zeitachsen)
from solar_bc.config import load_config                           # noqa: E402
from solar_bc.optuna_robust import robustes_storage               # noqa: E402
from solar_bc.windows import station_ids                          # noqa: E402

_GEOD = None


def _geod():
    global _GEOD
    if _GEOD is None:
        from pyproj import Geod
        _GEOD = Geod(ellps="WGS84")
    return _GEOD


class ErsatzEmbedding(torch.nn.Module):
    """Reicht `modell(x, si)` durch, ersetzt aber den Embedding-Index.

    Als Modul und nicht als Closure, weil `bewerte_falte` und
    `reihen_einer_falte` das Modell selbst entgegennehmen und beide
    `modell(x, si)` aufrufen. Ein zweiter Aufrufweg waere genau die Art von
    Doppelung, an der Reihen und Kennzahlen spaeter unbemerkt auseinander-
    laufen.
    """

    def __init__(self, modell, ersatz):
        super().__init__()
        self.modell = modell
        self.register_buffer("ersatz", ersatz)

    def forward(self, x, station=None, static=None):
        st = self.ersatz[station] if station is not None else None
        return self.modell(x, st, static)


def koordinaten(cfg, ids):
    import pandas as pd
    st = pd.read_csv(cfg["paths"]["stations_list"])
    st["Stations_id"] = st["Stations_id"].astype(str).str.zfill(5)
    st = st.drop_duplicates(subset=["Stations_id"]).set_index("Stations_id")
    la = np.array([float(st.loc[s, "geoBreite"]) for s in ids])
    lo = np.array([float(st.loc[s, "geoLaenge"]) for s in ids])
    return la, lo


def naechste_trainingsstation(cfg, alle, trainiert):
    """Je Station der Index IN `trainiert` der geodaetisch naechsten solchen."""
    la, lo = koordinaten(cfg, list(alle))
    t_pos = [list(alle).index(s) for s in trainiert]
    tla, tlo = la[t_pos], lo[t_pos]
    aus = np.empty(len(alle), dtype=np.int64)
    dist = np.zeros(len(alle), dtype=float)
    for i in range(len(alle)):
        _, _, d = _geod().inv(np.full(len(tlo), lo[i]),
                              np.full(len(tla), la[i]), tlo, tla)
        j = int(np.argmin(d))
        aus[i], dist[i] = j, d[j]
    return aus, dist


def statistiken_der_teilmenge(ds, pos_train):
    """mu/sd/ncams so, wie sie ein Datensatz mit NUR diesen Zielstationen
    haette - wortgleich zu solar_bc/windows.py, inklusive der Sonderregel,
    dass `cams_reliability` roh bleibt."""
    idx = sorted(int(i) for i in pos_train)
    alle = np.concatenate([ds.X[i] for i in idx], axis=0)
    mu = np.nanmean(alle, axis=0)
    sd = np.nanstd(alle, axis=0)
    sd[sd < 1e-6] = 1.0
    if "cams_reliability" in getattr(ds, "spalten_namen", []):
        j = ds.spalten_namen.index("cams_reliability")
        mu[j] = 0.0
        sd[j] = 1.0
    aus = {"mu": mu, "sd": sd}
    if getattr(ds, "nachbar_cams_werte", None):
        nc = np.concatenate([ds.nachbar_cams_werte[i] for i in idx], axis=0)
        n_mu = np.nanmean(nc, axis=0)
        n_sd = np.nanstd(nc, axis=0)
        n_sd[n_sd < 1e-6] = 1.0
        aus["ncams_mu"], aus["ncams_sd"] = n_mu, n_sd
    return aus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--trial", default="135")
    ap.add_argument("--storage", default=None)
    ap.add_argument("--lauf-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--varianten", default="nachbar,mittel")
    ap.add_argument("--ohne-reihen", action="store_true")
    ap.add_argument("--n-stationen", type=int, default=0,
                    help="nur fuer den Rauchtest")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["_basis"] = os.path.dirname(os.path.abspath(args.config))
    storage = robustes_storage(args.storage or os.environ["OPTUNA_STORAGE"])
    trial, p = hole_params(storage, args.trial)
    seed = cfg["cv"]["seed"]
    geraet = "cuda" if torch.cuda.is_available() else "cpu"

    pfad_ck = os.path.join(args.lauf_dir, "modell_trainval.pt")
    ck = torch.load(pfad_ck, map_location="cpu", weights_only=False)
    trainiert = [str(s) for s in ck["stationen"]]
    alle = station_ids(cfg)
    if args.n_stationen:
        alle = alle[: args.n_stationen]
    zurueck = [s for s in alle if s not in set(trainiert)]
    print(f"{pfad_ck}: {len(trainiert)} Trainingsstationen, "
          f"{len(zurueck)} zurueckgehalten")
    if not zurueck:
        raise SystemExit("keine zurueckgehaltenen Stationen - falscher Lauf?")

    print("Bewertungsdatensatz ueber ALLE Stationen bauen ...", flush=True)
    paare = baue_falten(cfg, alle, [0], seed, p, 0)
    ds = copy.copy(paare[0][1])
    ds.fold, ds.modus = 0, "test"
    print(f"  {len(ds.stationen)} Stationen ({ds.n_ziele} Ziele), "
          f"{len(ds.starts)} Fenster, {ds.n_vars} Variablen", flush=True)

    ziel_stationen = list(ds.stationen[: ds.n_ziele])
    pos_train = [i for i, s in enumerate(ziel_stationen) if s in set(trainiert)]
    if len(pos_train) != len(trainiert):
        raise SystemExit(
            f"{len(pos_train)} von {len(trainiert)} Trainingsstationen unter "
            "den Zielstationen gefunden - Stationsliste passt nicht.")
    for k, v in statistiken_der_teilmenge(ds, pos_train).items():
        setattr(ds, k, v)
    print(f"  Normierung auf die {len(pos_train)} Trainingsstationen "
          "zurueckgesetzt")

    ersatz_idx, ersatz_dist = naechste_trainingsstation(cfg, ziel_stationen,
                                                        trainiert)
    ist_zurueck = np.array([s in set(zurueck) for s in ziel_stationen],
                           dtype=bool)
    d_zur = ersatz_dist[ist_zurueck] / 1000.0
    print(f"  Ersatzstation im Median {np.median(d_zur):.1f} km entfernt "
          f"(max {np.max(d_zur):.1f} km)")

    idx_zur = np.flatnonzero(ist_zurueck).astype(np.int64)
    voll_starts = np.asarray(ds.starts).copy()
    ds.starts = voll_starts[np.isin(voll_starts[:, 0], idx_zur)]
    print(f"  {len(ds.starts)} Fenster an den zurueckgehaltenen Stationen")

    mu = torch.tensor(ck["obs_mu"], device=geraet)
    sd = torch.tensor(ck["obs_sd"], device=geraet)
    lab = [x for x, _ in straten(cfg, ds.fenster_stunden)]
    zeiten = zeitachsen(cfg, ds.stationen) if not args.ohne_reihen else None

    aus = {"aus_trial": trial.number, "lauf": args.lauf_dir,
           "n_training": len(trainiert), "n_zurueck": len(zurueck),
           "zurueckgehalten": zurueck,
           "ersatz_km_median": float(np.median(d_zur)),
           "ersatz_km_max": float(np.max(d_zur)),
           "verfahren": "Modell auf den Trainingsstationen trainiert, "
                        "bewertet auf den Testzellen der zurueckgehaltenen. "
                        "Alle Stationen als Kontext geladen, Normierung aus "
                        "dem Training, Embedding ersetzt.",
           "varianten": {}}

    for variante in [v.strip() for v in args.varianten.split(",") if v.strip()]:
        print(f"\n=== Variante {variante!r} ===", flush=True)
        idx = ersatz_idx.copy()
        sd_ = dict(ck["state_dict"])
        n_train = len(trainiert)
        if variante == "mittel":
            w = sd_["station_emb.weight"]
            sd_["station_emb.weight"] = torch.cat(
                [w, w.mean(dim=0, keepdim=True)], dim=0)
            idx[ist_zurueck] = n_train
        klon = copy.copy(ds)
        klon.stationen = list(ds.stationen)
        # baue_modell_leer liest n_stations aus len(basis.stationen); fuer die
        # Variante 'mittel' braucht die Tabelle eine Zeile mehr.
        klon.stationen = list(trainiert) + (["_mittel"] if variante == "mittel"
                                            else [])
        modell = baue_modell_leer(klon, p, geraet, seed)
        modell.load_state_dict(sd_)
        modell.eval()
        gewickelt = ErsatzEmbedding(
            modell, torch.as_tensor(idx, dtype=torch.long)).to(geraet)
        gewickelt.eval()

        t0 = time.time()
        d = bewerte_falte(cfg, gewickelt, ds, mu, sd, geraet, args.workers)
        # `bewerte_falte` gibt auf der Solarseite aus[(ziel, label)] mit
        # {"cams": ..., "era5": ...} zurueck - zwei Ziele je Schicht und zwei
        # Referenzen je Ziel. Ein Tupel als Schluessel laesst sich nicht als
        # JSON schreiben, und die Windform d[label]["modell"] gibt es hier
        # gar nicht; beides wird deshalb hier umgeschluesselt.
        flach = {f"{ziel}|{label}": w for (ziel, label), w in d.items()}
        je_ziel = {}
        for ziel in ("ghi", "dhi"):
            werte = [flach[f"{ziel}|{x}"]["cams"]["skill"] for x in lab
                     if f"{ziel}|{x}" in flach]
            je_ziel[ziel] = float(np.mean(werte)) if werte else float("nan")
            print(f"  {ziel.upper()}: mittlerer Skill gegen CAMS "
                  f"{je_ziel[ziel]:.5f}")
            for x in lab:
                k = f"{ziel}|{x}"
                if k in flach:
                    print(f"    L{x:>5}: {flach[k]['cams']['skill']:.4f}")
        print(f"  ({(time.time()-t0)/60:.0f} min)")
        aus["varianten"][variante] = {"test": flach,
                                      "skill_mittel_test": je_ziel}

        if not args.ohne_reihen:
            unter = os.path.join(args.lauf_dir, f"reihen_lso_{variante}")
            os.makedirs(unter, exist_ok=True)
            r = reihen_einer_falte(cfg, gewickelt, ds, mu, sd, geraet,
                                   args.workers, zeiten, -1)
            for label, df in r.items():
                df = df.sort_values(["station_id", "zeit", "ziel"],
                                    ignore_index=True)
                df.to_parquet(os.path.join(unter,
                                           f"trainval_L{label}.parquet"),
                              index=False)
                print(f"    trainval_L{label}.parquet: {len(df)} Zeilen")

    with open(os.path.join(args.lauf_dir, "metriken_lso.json"), "w") as f:
        json.dump(aus, f, indent=1, default=float)
    print(f"\nFertig: {args.lauf_dir}/metriken_lso.json")


if __name__ == "__main__":
    main()
