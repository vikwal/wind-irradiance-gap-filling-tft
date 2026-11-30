#!/usr/bin/env python
"""Nachbar-Dropout-Test (Gutachten Konferenz 2026-11-30, R2-M2).

Laedt das Testmodell von trial071_richtung UNVERAENDERT und bewertet es wie
`final_wind_tft.py --phase testmodell` auf dem Testset. Einziger Eingriff:
nach dem Aufbau des Fensters werden die Messkanaele der Nachbarstationen
(nachbarN_wert, _verfuegbar, _wd_sin, _wd_cos) auf 0 gesetzt, also auf
"Nachbar fehlt" - ein Eingangszustand, den das Modell aus dem Training kennt.
Die ERA5-Merkmale am Gitterpunkt der Nachbarn bleiben, sie sind lueckenlos.

Varianten:
  basis    kein Eingriff (muss metriken_testmodell.json reproduzieren)
  fenster  Nachbarn fehlen im ganzen Fenster
  luecke   Nachbarn fehlen genau dort, wo die eigene Messung fehlt
           (gleichzeitiger regionaler Ausfall)
"""
import argparse, copy, json, os, sys, time
import numpy as np
import torch

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HIER))))
from hpo_wind_tft import (BEWERTUNG_MAX_SPAN, DEFAULT_CONFIG, baue_falten,  # noqa
                          bewerte_falte, modellbauer, straten)
from wind_bc.config import load_config  # noqa
from wind_bc.windows import (bewertung_vereinheitlichen, station_ids,  # noqa
                             stationskoordinaten)

LAUF = "/mnt/nvme1/synthetic/wind_bc/final/trial071_richtung"


def patch(ds, variante):
    namen = ds.spalten_namen
    nb = [i for i, n in enumerate(namen) if n.startswith("nachbar")
          and n.split("_", 1)[1] in ("wert", "verfuegbar", "wd_sin", "wd_cos")]
    eigen = namen.index("eigen_ws_sichtbar")
    print(f"  {len(nb)} Nachbar-Messkanaele: {[namen[i] for i in nb][:4]} ...")
    basis = type(ds)

    class Gepatcht(basis):
        def __getitem__(self, i):
            out = basis.__getitem__(self, i)
            x = out[0].clone()
            if variante == "fenster":
                x[:, nb] = 0.0
            elif variante == "luecke":
                weg = x[:, eigen] < 0.5
                x[torch.nonzero(weg).squeeze(1)[:, None], torch.tensor(nb)] = 0.0
            return (x,) + tuple(out[1:])

    ds.__class__ = Gepatcht
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", required=True,
                    choices=("basis", "fenster", "luecke"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--aus", default=os.path.join(LAUF, "zusatz_nachbar_dropout"))
    a = ap.parse_args()
    cfg = load_config(DEFAULT_CONFIG)
    geraet = "cuda"
    ck = torch.load(os.path.join(LAUF, "modell_testmodell.pt"),
                    map_location=geraet, weights_only=False)
    p, ids = ck["params"], list(ck["stationen"])
    seed = cfg["cv"]["seed"]
    hoehe = stationskoordinaten(cfg, ids)["hoehe"].to_numpy(float)
    paare = baue_falten(cfg, ids, [0, 1, 2], seed, p, 0,
                        mit_richtung=bool(ck["mit_richtung"]))
    te = copy.copy(paare[0][1])
    te.fold, te.modus = 0, "test"
    te = bewertung_vereinheitlichen(cfg, te, BEWERTUNG_MAX_SPAN)
    baue, mach = modellbauer(cfg, te, p, geraet, seed)
    m = baue(); m.load_state_dict(ck["state_dict"]); m.eval()
    te = patch(te, a.variante)
    t0 = time.time()
    d = bewerte_falte(cfg, mach(m), te, geraet, a.workers, hoehe)
    os.makedirs(a.aus, exist_ok=True)
    with open(os.path.join(a.aus, f"metriken_{a.variante}.json"), "w") as f:
        json.dump(d, f, indent=1, default=float)
    for lab, _ in straten(cfg, float(te.T)):
        print(f"  L{lab}: Skill {d[lab]['modell']['skill']:.4f}")
    print(f"fertig {(time.time()-t0)/60:.0f} min")


if __name__ == "__main__":
    main()
