#!/usr/bin/env python
"""Nachbar-Dropout Wind, Auswertung JE STATION (Median wie im Paper).

Wie nachbar_dropout_wind.py, aber statt bewerte_falte (gepoolt) eine eigene
Schleife, die SSE gegen Modell und ERA5 je Station und Lueckenlaenge sammelt.
Skill je Station = 1 - RMSE_modell/RMSE_ERA5, Median ueber Stationen.
"""
import argparse, copy, json, os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
sys.path.insert(0, os.path.dirname(HIER))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HIER))))
from nachbar_dropout_wind import LAUF, patch  # noqa
from hpo_wind_tft import (BEWERTUNG_MAX_SPAN, DEFAULT_CONFIG, baue_falten,  # noqa
                          modellbauer, straten)
from wind_bc.config import load_config  # noqa
from wind_bc.windows import bewertung_vereinheitlichen  # noqa

N = 8192


def bewerte_je_station(cfg, vorhersage, ds_ev, geraet, workers):
    aus = {}
    try:
        for label, L in straten(cfg, float(ds_ev.T)):
            ds_ev.feste_luecke = L
            lv = DataLoader(ds_ev, batch_size=256, num_workers=workers)
            sse, sref, n = np.zeros(N), np.zeros(N), np.zeros(N)
            with torch.no_grad():
                for x, y, mk, _, si, _, ref, bl in lv:
                    m = mk[..., 0]
                    if not m.any():
                        continue
                    pr = vorhersage(x.to(geraet), si.to(geraet), ref.to(geraet)).cpu()
                    o = y[..., 0][m].double().numpy()
                    p = pr[..., 0][m].double().numpy()
                    e = ref[..., 0][m].double().numpy()
                    s = si[:, None].expand(-1, m.shape[1])[m].numpy().astype(int)
                    sse += np.bincount(s, (o - p) ** 2, minlength=N)
                    sref += np.bincount(s, (o - e) ** 2, minlength=N)
                    n += np.bincount(s, minlength=N)
            ok = n >= 2
            sk = 1 - np.sqrt(sse[ok] / sref[ok])
            aus[label] = dict(median_skill=float(np.median(sk)),
                              gepoolt_skill=float(1 - sse.sum() / sref.sum()),
                              n_stationen=int(ok.sum()),
                              je_station={int(i): [float(sse[i]), float(sref[i]), int(n[i])]
                                          for i in np.nonzero(ok)[0]})
            print(f"  L{label}: Median {aus[label]['median_skill']:.4f}  "
                  f"gepoolt {aus[label]['gepoolt_skill']:.4f}  ({ok.sum()} St.)", flush=True)
    finally:
        ds_ev.feste_luecke = None
    return aus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", required=True, choices=("basis", "fenster", "luecke"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--aus", default=os.path.join(LAUF, "zusatz_nachbar_dropout"))
    a = ap.parse_args()
    cfg = load_config(DEFAULT_CONFIG)
    geraet = "cuda"
    ck = torch.load(os.path.join(LAUF, "modell_testmodell.pt"),
                    map_location=geraet, weights_only=False)
    p, ids = ck["params"], list(ck["stationen"])
    seed = cfg["cv"]["seed"]
    paare = baue_falten(cfg, ids, [0, 1, 2], seed, p, 0,
                        mit_richtung=bool(ck["mit_richtung"]))
    te = copy.copy(paare[0][1])
    te.fold, te.modus = 0, "test"
    te = bewertung_vereinheitlichen(cfg, te, BEWERTUNG_MAX_SPAN)
    baue, mach = modellbauer(cfg, te, p, geraet, seed)
    m = baue(); m.load_state_dict(ck["state_dict"]); m.eval()
    te = patch(te, a.variante)
    t0 = time.time()
    d = bewerte_je_station(cfg, mach(m), te, geraet, a.workers)
    os.makedirs(a.aus, exist_ok=True)
    with open(os.path.join(a.aus, f"station_{a.variante}.json"), "w") as f:
        json.dump(d, f)
    print(f"fertig {(time.time()-t0)/60:.0f} min")


if __name__ == "__main__":
    main()
