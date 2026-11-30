#!/usr/bin/env python
"""Nachbar-Dropout-Test, Solar (Gutachten Konferenz 2026-11-30, R2-M2).

Gegenstueck zu wind/scripts/zusatz/nachbar_dropout_wind.py (l1). Laedt
modell_trainval.pt von trial135_testset unveraendert und bewertet wie
final_solar_tft.py --phase trainval auf dem Testtopf. Einziger Eingriff:
nachbarN_wert und nachbarN_verfuegbar werden auf 0 gesetzt ("Nachbar
fehlt"). Die CAMS-Werte am Ort der Nachbarn bleiben, sie sind lueckenlos.

  basis    kein Eingriff (muss metriken_trainval.json reproduzieren)
  fenster  Nachbarn fehlen im ganzen Fenster
  luecke   Nachbarn fehlen, wo die eigene Messung (GHI) nicht sichtbar ist
"""
import argparse, copy, json, os, sys, time
import numpy as np
import torch

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))
sys.path.insert(0, os.path.dirname(os.path.dirname(HIER)))
from hpo_tft import CONFIG, baue_falten, bewerte_falte, modell_aus_checkpoint, straten  # noqa
from solar_bc.config import load_config  # noqa
from solar_bc.windows import station_ids  # noqa

LAUF = "/mnt/lambda1/nvme1/synthetic/solar_bc/final/trial135_testset"


def patch(ds, variante):
    namen = ds.spalten_namen
    nb = [i for i, n in enumerate(namen) if n.startswith("nachbar")
          and n.split("_", 1)[1] in ("wert", "verfuegbar")]
    eigen = namen.index("eigen_ghi_sichtbar")
    print(f"  {len(nb)} Nachbar-Messkanaele: {[namen[i] for i in nb]}")
    basis = type(ds)
    nb_t = torch.tensor(nb)

    class Gepatcht(basis):
        def __getitem__(self, i):
            out = basis.__getitem__(self, i)
            x = out[0].clone()
            if variante == "fenster":
                x[:, nb_t] = 0.0
            elif variante == "luecke":
                zeilen = torch.nonzero(x[:, eigen] < 0.5).squeeze(1)
                x[zeilen[:, None], nb_t] = 0.0
            return (x,) + tuple(out[1:])

    ds.__class__ = Gepatcht
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", required=True, choices=("basis", "fenster", "luecke"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--aus", default=os.path.join(LAUF, "zusatz_nachbar_dropout"))
    a = ap.parse_args()
    cfg = load_config(CONFIG)
    cfg["_basis"] = os.path.dirname(os.path.abspath(CONFIG))
    geraet = "cuda"
    ck = torch.load(os.path.join(LAUF, "modell_trainval.pt"), map_location="cpu",
                    weights_only=False)
    p = ck["params"]
    ids = [str(s) for s in ck["stationen"]]
    seed = cfg["cv"]["seed"]
    paare = baue_falten(cfg, list(station_ids(cfg)), [0], seed, p, 0)
    ds_tr, ds = paare[0]
    ds.modus = "test"
    modell, mu, sd = modell_aus_checkpoint(ds_tr, p, ck, geraet, seed)
    modell.eval()
    ds = patch(ds, a.variante)
    t0 = time.time()
    d = bewerte_falte(cfg, modell, ds, mu, sd, geraet, a.workers)
    flach = {f"{z}|{l}": w for (z, l), w in d.items()}
    os.makedirs(a.aus, exist_ok=True)
    with open(os.path.join(a.aus, f"metriken_{a.variante}.json"), "w") as f:
        json.dump(flach, f, indent=1, default=float)
    for k, w in flach.items():
        print(f"  {k}: Skill gegen CAMS {w['cams']['skill']:.4f}")
    print(f"fertig {(time.time()-t0)/60:.0f} min")


if __name__ == "__main__":
    main()
