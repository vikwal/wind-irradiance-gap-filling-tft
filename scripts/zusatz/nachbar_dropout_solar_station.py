#!/usr/bin/env python
"""Nachbar-Dropout Solar, Auswertung JE STATION (Median wie im Paper).

Wie nachbar_dropout_solar.py, aber mit eigener Schleife: SSE gegen Modell und
CAMS je Station, Ziel (GHI/DHI) und Lueckenlaenge. Skill je Station =
1 - RMSE_modell/RMSE_CAMS, Median ueber Stationen.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
sys.path.insert(0, os.path.dirname(HIER))
sys.path.insert(0, os.path.dirname(os.path.dirname(HIER)))
from nachbar_dropout_solar import LAUF, patch  # noqa
from hpo_tft import CONFIG, baue_falten, modell_aus_checkpoint, straten  # noqa
from solar_bc.config import load_config  # noqa
from solar_bc.windows import station_ids  # noqa

N = 8192


def bewerte_je_station(cfg, modell, ds_ev, mu, sd, geraet, workers):
    aus = {}
    try:
        for label, L in straten(cfg, ds_ev.fenster_stunden):
            ds_ev.feste_luecke = L
            lv = DataLoader(ds_ev, batch_size=256, num_workers=workers)
            acc = {z: [np.zeros(N), np.zeros(N), np.zeros(N)] for z in ("ghi", "dhi")}
            with torch.no_grad():
                for x, y, mk, _, si, _, cams, era5 in lv:
                    pr = (modell(x.to(geraet), si.to(geraet)) * sd + mu).cpu()
                    for zi, z in enumerate(("ghi", "dhi")):
                        m = mk[..., zi]
                        if not m.any():
                            continue
                        o = y[..., zi][m].double().numpy()
                        p = pr[..., zi][m].double().numpy()
                        e = cams[..., zi][m].double().numpy()
                        s = si[:, None].expand(-1, m.shape[1])[m].numpy().astype(int)
                        acc[z][0] += np.bincount(s, (o - p) ** 2, minlength=N)
                        acc[z][1] += np.bincount(s, (o - e) ** 2, minlength=N)
                        acc[z][2] += np.bincount(s, minlength=N)
            for z, (sse, sref, n) in acc.items():
                ok = n >= 2
                sk = 1 - np.sqrt(sse[ok] / sref[ok])
                k = f"{z}|{label}"
                aus[k] = dict(median_skill=float(np.median(sk)),
                              gepoolt_skill=float(1 - sse.sum() / sref.sum()),
                              n_stationen=int(ok.sum()),
                              je_station={int(i): [float(sse[i]), float(sref[i]), int(n[i])]
                                          for i in np.nonzero(ok)[0]})
                print(f"  {k}: Median {aus[k]['median_skill']:.4f}  "
                      f"gepoolt {aus[k]['gepoolt_skill']:.4f}  ({ok.sum()} St.)", flush=True)
    finally:
        ds_ev.feste_luecke = None
    return aus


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
    seed = cfg["cv"]["seed"]
    paare = baue_falten(cfg, list(station_ids(cfg)), [0], seed, p, 0)
    ds_tr, ds = paare[0]
    ds.modus = "test"
    modell, mu, sd = modell_aus_checkpoint(ds_tr, p, ck, geraet, seed)
    modell.eval()
    ds = patch(ds, a.variante)
    t0 = time.time()
    d = bewerte_je_station(cfg, modell, ds, mu, sd, geraet, a.workers)
    os.makedirs(a.aus, exist_ok=True)
    with open(os.path.join(a.aus, f"station_{a.variante}.json"), "w") as f:
        json.dump(d, f)
    print(f"fertig {(time.time()-t0)/60:.0f} min")


if __name__ == "__main__":
    main()
