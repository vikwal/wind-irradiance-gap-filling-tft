#!/usr/bin/env python
"""Fuellt die ECHTEN Luecken der DWD-Solarmessungen mit dem Abschlussmodell.

Gegenstueck zu wind/scripts/impute_wind.py, mit denselben Regeln und
denselben Spaltennamen, soweit die Aufgabe es zulaesst. Drei Dinge sind bei
Solar zwangslaeufig anders:

1. **ZWEI Ziele.** ghi und dhi werden gemeinsam vorhergesagt und getrennt
   ausgewiesen. Ihre Luecken fallen fast, aber nicht ganz zusammen: dhi faellt
   zusaetzlich aus, wo die Qualitaetskontrolle dhi > ghi gefunden hat.

2. **Die Nacht ist keine Luecke.** `y_valid_*` ist nachts ohnehin False, weil
   die Tagmaske darin steckt. Ohne eine eigene Tagmaske erklaerte `~gueltig`
   jede Nachtstunde zur Fehlstelle und das Modell "fuellte" den halben
   Bestand mit Werten, die schlicht null sind. Gefuellt wird nur, wo
   `day_mask` True ist (solar_bc/windows.py, modus="impute").

3. **Das Raster ist 30 Minuten, nicht eine Stunde** (config.yaml,
   resolution: 30min). `--schritt` zaehlt deshalb SCHRITTE, nicht Stunden -
   der Vorgabewert 24 sind 12 Stunden.

WAS HIER ANDERS IST ALS IN DER BEWERTUNG
----------------------------------------
In Training und Bewertung wird die Luecke GEWUERFELT und die Wahrheit ist
bekannt - nur so laesst sich messen. Hier ist die Luecke die tatsaechliche,
und es gibt keine Wahrheit.

**Zu diesen Werten gibt es keine Kennzahl.** Was das Modell taugt, steht im
kreuzvalidierten Abschlusslauf und im Testlauf. Ob es an den ECHTEN Luecken
genauso gut ist, kann niemand wissen: fiel der Sensor bei Schnee auf der
Kuppel aus, sind diese Stunden systematisch andere als die kuenstlich
verdeckten.

AUSGABE je Station
------------------
    ghi_raw / dhi_raw            Messung, NaN wo keine gueltige vorliegt
    ghi_imputed / dhi_imputed    Modellwert, NaN wo kein Fenster hinreichte
    ghi_observed / dhi_observed  Messung, wo vorhanden; sonst der Modellwert
    n_fenster_ghi / n_fenster_dhi  wie viele Fenster diesen Schritt trafen
    ist_tag                      Tagmaske - ausserhalb ist nichts zu fuellen
    kontextfrei                  im ganzen Fenster keine eigene Messung

AUFRUF
------
    scripts/impute_solar.py --modell DIR/modell_voll.pt --ziel PFAD
    scripts/impute_solar.py ... --trockenlauf      # nichts schreiben
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hpo_tft import CONFIG, modell_aus_checkpoint            # noqa: E402
from solar_bc.config import load_config                      # noqa: E402
from solar_bc.luecken import fenster_fuer_luecken            # noqa: E402
from solar_bc.windows import FensterDatensatz                # noqa: E402

ZIELE = ("ghi", "dhi")


def imputiere(ds, modell, mu, sd, geraet, workers, schritt, batch):
    """Summe, Anzahl und Kontextfreiheit je Station, Schritt und Ziel."""
    voll_starts = np.asarray(ds.starts).copy()
    neue, fehlt_je = [], {}
    for si in range(len(ds.stationen)):
        tag = ds.tag_je_t[si]
        # Fehlstelle = Tagschritt ohne brauchbaren Messwert. "Brauchbar"
        # schliesst die Qualitaetskontrolle ein: ein von der QC verworfener
        # Wert ist so wenig verwendbar wie ein fehlender und wird ersetzt.
        fehlt = tag[:, None] & ~ds.gueltig[si]
        fehlt_je[si] = fehlt
        beide = fehlt.any(axis=1)
        if not beide.any():
            continue
        t0 = fenster_fuer_luecken(beide, int(ds.T), schritt)
        if len(t0):
            neue.append(np.stack([np.full(len(t0), si, np.int64), t0], 1))
    if not neue:
        raise SystemExit("keine einzige Fehlstelle gefunden - nichts zu tun")
    ds.starts = np.concatenate(neue).astype(np.int32)
    n_fehl = sum(int(v.any(axis=1).sum()) for v in fehlt_je.values())
    print(f"  {len(ds.starts)} Fenster fuer {n_fehl} Fehlschritte", flush=True)

    n_t = [len(ds.gueltig[i]) for i in range(len(ds.stationen))]
    summe = [np.zeros((n, 2), np.float64) for n in n_t]
    anzahl = [np.zeros((n, 2), np.int32) for n in n_t]
    frei = [np.ones(n, bool) for n in n_t]

    si_w = ds.starts[:, 0].astype(np.int64)
    t0_w = ds.starts[:, 1].astype(np.int64)
    lv = DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False)
    lauf, t_start = 0, time.time()
    with torch.no_grad():
        for x, y, mk, rk, si, _, cams, era5 in lv:
            n = x.shape[0]
            idx = np.arange(lauf, lauf + n)
            lauf += n
            if not mk.any():
                continue
            # WOERTLICH wie in bewerte_falte (hpo_tft.py): modell(x, si).
            # Waeren es zwei verschiedene Aufrufe, wichen die gefuellten
            # Werte von den bewerteten ab, ohne dass es auffiele.
            p = (modell(x.to(geraet), si.to(geraet)) * sd + mu).cpu().numpy()
            # `rekon` ist True, wo eine eigene Messung SICHTBAR ist - genau
            # die Groesse, an der sich "kontextfrei" entscheidet.
            hat_kontext = rk.numpy().any(axis=(1, 2))
            for zi in range(2):
                m = mk[..., zi].numpy()
                if not m.any():
                    continue
                zeile, spalte = np.nonzero(m)
                s = si_w[idx[zeile]]
                t = t0_w[idx[zeile]] + spalte
                w = p[zeile, spalte, zi]
                for u in np.unique(s):
                    sel = s == u
                    np.add.at(summe[u][:, zi], t[sel], w[sel])
                    np.add.at(anzahl[u][:, zi], t[sel], 1)
                    if zi == 0:
                        mit = hat_kontext[zeile[sel]]
                        if mit.any():
                            frei[u][t[sel][mit]] = False
            if lauf % (200 * batch) < batch:
                print(f"    {lauf}/{len(ds.starts)} Fenster, "
                      f"{(time.time()-t_start)/60:.0f} min", flush=True)
    ds.starts = voll_starts
    return summe, anzahl, frei, fehlt_je


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--modell", required=True,
                    help="Pfad auf modell_voll.pt aus --phase voll")
    ap.add_argument("--ziel", required=True)
    ap.add_argument("--sicherung", default=None)
    ap.add_argument("--schritt", type=int, default=24,
                    help="Rasterweite der Fensterstarts in SCHRITTEN "
                         "(30 min je Schritt), Vorgabe 24 = 12 h")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--trockenlauf", action="store_true")
    ap.add_argument("--ohne-physikgrenzen", action="store_true",
                    help="die rohe Modellausgabe schreiben, ohne GHI>=0 und "
                         "DHI<=GHI zu erzwingen. Nur zur Diagnose.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["_basis"] = os.path.dirname(os.path.abspath(args.config))
    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.modell, map_location=geraet, weights_only=False)
    if ck.get("modus") != "voll":
        raise SystemExit(
            f"{args.modell} ist kein Vollmodell (modus={ck.get('modus')!r}). "
            "Die Faltenmodelle haben je ein Drittel der Stunden nie gesehen, "
            "und das Trainval-Modell nie das Testset - fuer die Ausgabe soll "
            "das Modell alles gesehen haben.")
    p = ck["params"]
    ids = ck["stationen"]
    print(f"Modell aus Trial {ck['aus_trial']}, {ck.get('beste_epoche')} "
          f"Epochen, {len(ids)} Stationen")

    print("Datensatz bauen ...", flush=True)
    ds = FensterDatensatz(
        cfg=cfg, ids=ids, fold=0, modus="impute",
        k=p["next_n_grid_points"], next_n_stations=p["next_n_stations"],
        window_len=p["window_len"], seed=cfg["cv"]["seed"],
        mit_kc=p["mit_kc"], max_fenster_pro_station=0,
        cams_ring=(None if p.get("ring_radien") is None else
                   {"dir": cfg["paths"]["cams_ring"],
                    "punkte": cfg["paths"]["cams_ring_punkte"],
                    "radien": p["ring_radien"]}),
        quellen=p["quellen"])
    print(f"  {len(ds.stationen)} Stationen, T={ds.T} Schritte, "
          f"{ds.n_vars} Variablen", flush=True)

    modell, mu, sd = modell_aus_checkpoint(ds, p, ck, geraet,
                                           cfg["cv"]["seed"])
    modell.eval()

    t0 = time.time()
    summe, anzahl, frei, fehlt_je = imputiere(
        ds, modell, mu, sd, geraet, args.workers, args.schritt, args.batch)
    print(f"Vorhersage fertig, {(time.time()-t0)/60:.0f} min", flush=True)

    if not args.trockenlauf:
        if os.path.isdir(args.ziel) and os.listdir(args.ziel):
            sich = args.sicherung or (args.ziel.rstrip("/") + "_vor_tft_"
                                      + time.strftime("%Y%m%d"))
            if not os.path.exists(sich):
                print(f"Sichere bisherigen Bestand nach {sich} ...", flush=True)
                shutil.copytree(args.ziel, sich)
            else:
                print(f"Sicherung {sich} existiert schon - nicht ueberschrieben")
        os.makedirs(args.ziel, exist_ok=True)

    bericht = []
    for si, sid in enumerate(ds.stationen):
        zeit = pd.read_parquet(
            os.path.join(cfg["paths"]["processed"], f"Station_{sid}.parquet"),
            columns=[]).index
        tag = ds.tag_je_t[si]
        fehlt = fehlt_je[si]
        df = pd.DataFrame({"station_id": sid, "timestamp": zeit,
                           "ist_tag": tag})
        zeile = {"station_id": sid, "schritte": len(df),
                 "tagschritte": int(tag.sum())}
        for zi, z in enumerate(ZIELE):
            roh = ds.obs[si][:, zi].astype(np.float64)
            roh = np.where(ds.gueltig[si][:, zi], roh, np.nan)
            nf = anzahl[si][:, zi]
            imp = np.divide(summe[si][:, zi], np.maximum(nf, 1),
                            out=np.full(len(nf), np.nan), where=nf > 0)
            # Nachts wird NICHTS gefuellt - dort ist die Strahlung null und
            # nicht unbekannt. Der Modellwert waere dort auch nie entstanden,
            # die Zeile steht als Zusicherung.
            imp = np.where(tag, imp, np.nan)
            roh_imp = imp.copy()
            df[f"{z}_raw"] = roh.astype(np.float32)
            df[f"{z}_imputed"] = imp.astype(np.float32)
            df[f"{z}_observed"] = np.where(np.isfinite(roh), roh,
                                           imp).astype(np.float32)
            df[f"n_fenster_{z}"] = nf.astype(np.int16)
            zeile.update({
                f"{z}_fehlend": int(fehlt[:, zi].sum()),
                f"{z}_gefuellt": int((fehlt[:, zi] & (nf > 0)).sum()),
                f"{z}_offen": int((fehlt[:, zi] & (nf == 0)).sum())})
        if not args.ohne_physikgrenzen:
            # Das Modell sagt GHI und DHI als zwei UNABHAENGIGE Kanaele
            # vorher; nichts in der Architektur zwingt sie zueinander. Im
            # Ergebnis stehen zwei physikalisch unmoegliche Faelle:
            #
            #   GHI < 0        1.21 % der gefuellten Schritte, Betrag im
            #                  Median 2.2 W/m2, groesster 8.7 - Daemmerung.
            #   DHI > GHI     25.6 % der Schritte, Ueberschuss im Median
            #                  2.3 W/m2, groesster 19.4. Passiert bei
            #                  niedrigem Niveau, wo die beiden unabhaengigen
            #                  Vorhersagen sich kreuzen.
            #
            # Die MESSUNG verletzt beides nie: die Qualitaetskontrolle
            # erzwingt dhi <= ghi (target.enforce_dhi_le_ghi). Eine Ausgabe,
            # die es verletzt, ist als Eingabe fuer alles Nachgelagerte
            # unbrauchbar - unabhaengig davon, wie klein der Betrag ist.
            #
            # Beschnitten wird deshalb, und es wird GEZAEHLT: die Zahlen
            # stehen in _bericht.csv und in _herkunft.json. Sind sie einmal
            # gross, ist das ein Modellbefund und keine Formalie mehr.
            g = df["ghi_imputed"].to_numpy(np.float64)
            h = df["dhi_imputed"].to_numpy(np.float64)
            n_neg = int(np.nansum(g < 0) + np.nansum(h < 0))
            g = np.where(np.isfinite(g), np.maximum(g, 0.0), g)
            h = np.where(np.isfinite(h), np.maximum(h, 0.0), h)
            kreuz = np.isfinite(g) & np.isfinite(h) & (h > g)
            n_kreuz = int(kreuz.sum())
            h = np.where(kreuz, g, h)
            df["ghi_imputed"] = g.astype(np.float32)
            df["dhi_imputed"] = h.astype(np.float32)
            for z, w in (("ghi", g), ("dhi", h)):
                r = df[f"{z}_raw"].to_numpy(np.float64)
                df[f"{z}_observed"] = np.where(
                    np.isfinite(r), r, w).astype(np.float32)
            zeile.update({"beschnitten_negativ": n_neg,
                          "beschnitten_dhi_gt_ghi": n_kreuz})
        df["kontextfrei"] = fehlt.any(axis=1) & frei[si]
        zeile["kontextfrei"] = int(df.kontextfrei.sum())
        bericht.append(zeile)
        if not args.trockenlauf:
            df.to_parquet(os.path.join(args.ziel, f"Station_{sid}.parquet"),
                          index=False)

    b = pd.DataFrame(bericht)
    print()
    print(f"{len(b)} Stationen, {b.tagschritte.sum()} Tagschritte")
    for z in ZIELE:
        print(f"  {z.upper()}: {b[z+'_fehlend'].sum()} fehlend, "
              f"{b[z+'_gefuellt'].sum()} gefuellt, "
              f"{b[z+'_offen'].sum()} offen geblieben")
    print(f"kontextfrei (keine eigene Messung im Fenster): "
          f"{b.kontextfrei.sum()}")
    if "beschnitten_negativ" in b.columns:
        n_g = int(b.beschnitten_negativ.sum())
        n_k = int(b.beschnitten_dhi_gt_ghi.sum())
        ges = int(b[[z + "_gefuellt" for z in ZIELE]].to_numpy().sum())
        print(f"Physikgrenzen: {n_g} negative Werte auf 0 gesetzt, "
              f"{n_k} mal DHI auf GHI begrenzt "
              f"({100*(n_g+n_k)/max(ges,1):.2f} % der gefuellten Werte)")
    if not args.trockenlauf:
        b.to_csv(os.path.join(args.ziel, "_bericht.csv"), index=False)
        with open(os.path.join(args.ziel, "_herkunft.json"), "w") as f:
            json.dump({"modell": os.path.abspath(args.modell),
                       "aus_trial": ck["aus_trial"],
                       "epochen": ck.get("beste_epoche"),
                       "params": p, "schritt": args.schritt,
                       "aufloesung": cfg.get("resolution"),
                       "erzeugt": time.strftime("%Y-%m-%d %H:%M"),
                       "stationen": len(ds.stationen),
                       "spalten": list(df.columns),
                       "physikgrenzen": (None if args.ohne_physikgrenzen else
                                         {"ghi_min": 0.0,
                                          "dhi_le_ghi": True,
                                          "negativ_gesetzt":
                                              int(b.beschnitten_negativ.sum()),
                                          "dhi_begrenzt":
                                              int(b.beschnitten_dhi_gt_ghi.sum())}),
                       "hinweis": "ghi_imputed/dhi_imputed sind "
                                  "MODELLVORHERSAGEN ohne Wahrheit. Guete "
                                  "siehe kreuzvalidierten Lauf und Testlauf, "
                                  "nicht diese Werte. Nachts wird nicht "
                                  "gefuellt (ist_tag)."}, f, indent=1)
        print(f"\ngeschrieben nach {args.ziel}")
    else:
        print("\nTROCKENLAUF - nichts geschrieben")


if __name__ == "__main__":
    main()
