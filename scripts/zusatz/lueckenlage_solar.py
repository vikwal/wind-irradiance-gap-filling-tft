#!/usr/bin/env python
"""Hat es Einfluss, WO im Fenster die kuenstliche Luecke liegt? (Strahlung)

Gegenstueck zu `lueckenlage_wind.py` auf l1, angelegt 2026-09-24 auf die
Rueckfrage des Koautors: "Hat das denn einen Einfluss auf die Ergebnisse, wo
man die Luecke platziert?"

Wind hat die Frage schon beantwortet: bei einer Stundenluecke kostet die
randstaendige Lage 0.068 Skillpunkte, an 204 von 204 Stationen. Diese Datei
misst dasselbe fuer GHI und DHI, damit der Befund symmetrisch ueber beide
Ressourcen steht (Leitfaden kern.md §4b).

Es trainiert NICHTS. Es laedt `modell_trainval.pt` und wertet zweimal aus.

Kennzahl ist die PAPIERKONVENTION (§IV-D): RMSE je Station, daraus der Skill
gegen CAMS (die Solar-Referenz, nicht ERA5), daraus der Median ueber
Stationen. `bewerte_falte` in hpo_tft.py rechnet gepoolt und ueber beide
Referenzen und ist deshalb hier nicht benutzt.

Beide Lagen laufen in EINEM Durchgang ueber dieselben Fenster, damit die
Paarung je Station exakt ist.

Speicher: die Batches werden SOFORT auf die Zielpositionen reduziert. Roh
gesammelt haelt jeder Tensor sein eigenes /dev/shm-Mapping bis zum `torch.cat`
am Ende, und bei 4.46 Mio. Fenstern sprengt das `vm.max_map_count` (siehe den
langen Kommentar in hpo_tft.bewerte_falte). Das Indizieren mit der Maske legt
eine neue Kopie im Elternprozess an und gibt das Mapping sofort frei, ist also
zugleich der billigere Weg.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

torch.multiprocessing.set_sharing_strategy("file_system")
try:
    import resource
    _weich, _hart = resource.getrlimit(resource.RLIMIT_NOFILE)
    if _weich < _hart:
        resource.setrlimit(resource.RLIMIT_NOFILE, (_hart, _hart))
except Exception as _e:                                   # pragma: no cover
    print(f"Hinweis: RLIMIT_NOFILE nicht angehoben ({_e})")

# Der Benutzername unterscheidet sich zwischen l1 und l2, deshalb ueber das
# Home aufgeloest statt fest verdrahtet.
HIER = os.path.expanduser("~/Work/NWP/ERA5")
sys.path.insert(0, os.path.join(HIER, "scripts"))
sys.path.insert(0, HIER)

from hpo_tft import (CONFIG, baue_falten,                   # noqa: E402
                     modell_aus_checkpoint, straten)
from final_solar_tft import hole_params                     # noqa: E402
from solar_bc.config import load_config                     # noqa: E402
from solar_bc.optuna_robust import robustes_storage         # noqa: E402
from solar_bc.windows import station_ids                    # noqa: E402

ZIELE = ("ghi", "dhi")


def skill_je_station(o, pr, e, sidx, min_n=30):
    """RMSE je Station, daraus Skill gegen die Referenz. Papierkonvention."""
    aus = {}
    for s in np.unique(sidx):
        m = sidx == s
        if m.sum() < min_n:
            continue
        rm = float(np.sqrt(np.mean((pr[m] - o[m]) ** 2)))
        rr = float(np.sqrt(np.mean((e[m] - o[m]) ** 2)))
        if rr > 0:
            aus[int(s)] = 1.0 - rm / rr
    return aus


def sammle(modell, ds, mu, sd, geraet, workers):
    """Ein Durchgang, je Ziel sofort auf die Zielpositionen reduziert."""
    lv = DataLoader(ds, batch_size=256, num_workers=workers)
    P = {z: [] for z in ZIELE}
    Y = {z: [] for z in ZIELE}
    REF = {z: [] for z in ZIELE}
    SI = {z: [] for z in ZIELE}
    with torch.no_grad():
        for x, y, mk, _, si, _, cams, _era5 in lv:
            pr = (modell(x.to(geraet), si.to(geraet)) * sd + mu).cpu()
            for zi, z in enumerate(ZIELE):
                m = mk[..., zi]
                if not m.any():
                    continue
                P[z].append(pr[..., zi][m])
                Y[z].append(y[..., zi][m])
                REF[z].append(cams[..., zi][m])
                SI[z].append(si[:, None].expand(-1, m.shape[1])[m])
    aus = {}
    for z in ZIELE:
        if not P[z]:
            aus[z] = None
            continue
        aus[z] = (torch.cat(Y[z]).numpy(), torch.cat(P[z]).numpy(),
                  torch.cat(REF[z]).numpy(), torch.cat(SI[z]).numpy())
    return aus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--trial", default="best")
    ap.add_argument("--out-dir",
                    default="/mnt/lambda1/nvme1/synthetic/solar_bc/final/"
                            "trial135_testset")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="/tmp/lueckenlage_solar.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # final_solar_tft.py setzt das direkt nach load_config (dort Zeile 245);
    # solar_bc/windows.py liest es an zwei Stellen, um die Datenpfade
    # relativ zum Config-Verzeichnis aufzuloesen. Ohne den Schluessel
    # scheitert schon der Datensatzaufbau.
    cfg["_basis"] = os.path.dirname(os.path.abspath(args.config))
    storage = robustes_storage(os.environ["OPTUNA_STORAGE"])
    trial, p = hole_params(storage, args.trial)
    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    seed = int(cfg["cv"]["seed"])
    ids = station_ids(cfg)

    print(f"trainval bauen ({len(ids)} Stationen) ...", flush=True)
    t0 = time.time()
    paare = baue_falten(cfg, ids, [0], seed, p, 0)
    ds_tr, ds_ev = paare[0]
    ds_tr.modus = "trainval"
    ds_ev.modus = "test"
    print(f"  {len(ds_tr.stationen)} Stationen, {len(ds_ev.starts)} Fenster, "
          f"T={ds_tr.T} Schritte  ({time.time() - t0:.0f} s)", flush=True)

    pfad_modell = os.path.join(args.out_dir, "modell_trainval.pt")
    ck = torch.load(pfad_modell, map_location=geraet, weights_only=False)
    if ck.get("modus") != "trainval":
        raise SystemExit(f"{pfad_modell} hat modus={ck.get('modus')!r}")
    modell, mu, sd = modell_aus_checkpoint(ds_tr, p, ck, geraet, seed)
    modell.eval()
    print(f"{pfad_modell} geladen, beste Epoche "
          f"{ck.get('beste_epoche')} - NICHT neu trainiert", flush=True)

    ergebnis = {}
    try:
        for label, L in straten(cfg, ds_ev.fenster_stunden):
            ds_ev.feste_luecke = L
            je_lage = {}
            for lage in ("mitte", "rand"):
                ds_ev.luecke_lage = lage
                t1 = time.time()
                je_lage[lage] = sammle(modell, ds_ev, mu, sd, geraet,
                                       args.workers)
                for z in ZIELE:
                    got = je_lage[lage][z]
                    if got is None:
                        print(f"  L{label} {z} {lage}: keine Positionen",
                              flush=True)
                        continue
                    o, pr, e, sidx = got
                    js = skill_je_station(o, pr, e, sidx)
                    print(f"  L{label:>5} {z} {lage:5s}: Skill "
                          f"{np.median(list(js.values())):.4f} "
                          f"({len(js)} St., {o.size} Pos.)", flush=True)
                print(f"    ({time.time() - t1:.0f} s)", flush=True)
            for z in ZIELE:
                a, b = je_lage["mitte"][z], je_lage["rand"][z]
                if a is None or b is None:
                    continue
                jm = skill_je_station(*a)
                jr = skill_je_station(*b)
                gem = sorted(set(jm) & set(jr))
                if not gem:
                    continue
                d = np.array([jr[s] - jm[s] for s in gem])
                ergebnis[f"{z}_L{label}"] = {
                    "mitte_median": float(np.median([jm[s] for s in gem])),
                    "rand_median": float(np.median([jr[s] for s in gem])),
                    "n": len(gem),
                    "median_diff": float(np.median(d)),
                    "min_diff": float(d.min()),
                    "max_diff": float(d.max()),
                    "anteil_rand_schlechter": float((d < 0).mean()),
                    "je_station_mitte": jm,
                    "je_station_rand": jr,
                }
                print(f"    {z} gepaart rand-mitte: Median "
                      f"{np.median(d):+.4f}  [{d.min():+.4f}, {d.max():+.4f}]"
                      f"  {(d < 0).mean() * 100:.0f} % schlechter", flush=True)
    finally:
        ds_ev.feste_luecke = None
        ds_ev.luecke_lage = "mitte"

    with open(args.out, "w") as f:
        json.dump({"lauf": args.out_dir, "quelle_modell": pfad_modell,
                   "aus_trial": trial.number, "straten": ergebnis}, f,
                  indent=2)
    print(f"\ngeschrieben: {args.out}", flush=True)


if __name__ == "__main__":
    main()
