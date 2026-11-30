#!/usr/bin/env python
"""Fuellt die ECHTEN Luecken der Windmessungen mit dem Abschlussmodell.

Ergebnis: je Station ein Parquet unter `paths.interpol` im Format, das
`forecasting_framework/utils/imputation.py` liest - dieselbe Datei, die
bisher die Regression-Kriging-Vorhersage `rk_pred` trug, jetzt mit der
Spalte `imputed`.

WAS HIER ANDERS IST ALS IN DER BEWERTUNG
----------------------------------------
In Training und Bewertung wird die Luecke GEWUERFELT und die Wahrheit ist
bekannt - nur so laesst sich messen. Hier ist die Luecke die tatsaechliche,
und es gibt keine Wahrheit. Der Datensatz laeuft deshalb in `modus="impute"`
(wind_bc/windows.py): die Maske ist genau die Fehlstundenmenge, und die
Bedingung `np.isfinite(obs)` an der Zielmaske faellt weg.

**Zu diesen Werten gibt es keine Kennzahl.** Was das Modell taugt, steht im
kreuzvalidierten Abschlusslauf (wind/docs/status.md) - gemessen an kuenstlich
verdeckten, aber tatsaechlich beobachteten Stunden. Ob es an den ECHTEN
Luecken genauso gut ist, kann niemand wissen: fiel der Sensor bei Sturm aus,
sind diese Stunden systematisch andere als die kuenstlich verdeckten.

DREI DINGE, DIE MAN BEIM LESEN DER AUSGABE WISSEN MUSS
------------------------------------------------------
1. **Ueberlappende Fenster werden gemittelt.** Eine Fehlstunde liegt in
   mehreren Fenstern, je nach Schrittweite. Gemittelt wird ueber alle, die
   sie enthalten; `n_fenster` sagt, wie viele es waren. Das ist eine milde
   Ensemblebildung und glaettet die Fenstergrenzen.
2. **`kontextfrei` markiert die tiefe Luecke.** True heisst: im ganzen
   Fenster gab es KEINE eigene Messung dieser Station. Dort speist sich die
   Vorhersage allein aus ERA5, den Nachbarstationen und der Statik. 60 % der
   Fehlstunden im Bestand liegen in Bloecken ueber 168 h - diese Spalte
   trennt sie von den kurzen, gut gestuetzten Luecken.
3. **`wind_speed_observed` ist NICHT durchgaengig gemessen.** Der Name kommt
   aus dem Vorgaengerformat und wird beibehalten, damit vorhandene Leser
   funktionieren. Wo `wind_speed_raw` NaN ist, steht dort der Modellwert.

AUFRUF
------
    wind/scripts/impute_wind.py --modell DIR/modell_voll.pt --ziel PFAD
    wind/scripts/impute_wind.py ... --trockenlauf     # nichts schreiben

WINDRICHTUNG
------------
Traegt der Checkpoint `mit_richtung=True` (drei Zielkanaele: Geschwindigkeit,
Sinus, Kosinus), schaltet sich die Richtung von selbst dazu - es gibt keinen
Schalter, weil eine falsch gesetzte Flagge hier still die Merkmalsspalten
verschoebe. Zusaetzliche Spalten:

    wind_dir_raw          gemessene Richtung in Grad, NaN wo keine Messung
    imputed_dir           Modellwert in Grad, NaN wo kein Fenster hinreichte
    wind_dir_observed     Messung, wo vorhanden; sonst imputed_dir
    imputed_dir_guete     Einigkeit der ueberlappenden Fenster, 0 bis 1
    n_fenster_dir         wie viele Fenster diese Stunde als Richtungsziel sahen

`imputed_dir_guete` ist KEIN Fehler in Grad. Sie sagt nur, wie einig sich die
ueberlappenden Fenster waren, und kann hoch sein, waehrend alle gemeinsam
danebenliegen. Der belastbare Fehler steht im kreuzvalidierten Lauf.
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
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from hpo_wind_tft import (BASELINE_DIR, BASELINES, DEFAULT_CONFIG,  # noqa: E402
                          modellbauer)
from wind_bc.config import load_config                              # noqa: E402
from wind_bc.hpo import merkmale_fuer                               # noqa: E402
from solar_bc.luecken import fenster_fuer_luecken            # noqa: E402
from wind_bc.windows import FensterDatensatz                       # noqa: E402


def imputiere(ds, vorhersage, geraet, workers, schritt, batch):
    """(summe, anzahl, kontextfrei, fehlt, richtung) je Station.

    Der Datensatz wird auf die Fenster umgestellt, die Luecken beruehren -
    bei 1.3 % Fehlstunden sind das rund 2 % der 5.35 Mio. Fenster, der Rest
    waere reine Rechenzeit ohne Ausgabe.

    RICHTUNG (nur wenn das Modell sie mitfuehrt, `ds.n_ziele == 3`)
    --------------------------------------------------------------
    Ueber die ueberlappenden Fenster wird die Richtung NICHT als Winkel
    gemittelt, sondern als VEKTOR: Sinus und Kosinus werden getrennt
    aufsummiert und erst ganz am Ende ueber arctan2 zurueckgeholt. Der
    Winkelmittelwert von 350 und 10 Grad ist 0, nicht 180 - eine Mittelung
    der Gradzahlen legte den Wert genau in die Gegenrichtung.

    Die Laenge des Summenvektors, geteilt durch die Fensterzahl, faellt dabei
    als Nebenprodukt ab und wandert als `imputed_dir_guete` in die Ausgabe:
    1.0 heisst, alle Fenster waren sich einig, 0.0 heisst, sie zeigten in
    alle Richtungen. Das ist die einzige Unsicherheitsangabe, die dieser
    Lauf ueberhaupt liefern kann.

    Die Richtungsmaske ist EIGENSTAENDIG (`mk[..., 1]`), nicht die der
    Geschwindigkeit: `gueltig` faellt fuer die Richtung auch unterhalb der
    Schwachwindschwelle, wo die Fahne pendelt. Beide Masken hier
    gleichzusetzen fuellte entweder zu wenig oder ueberschriebe Gemessenes.
    """
    voll_starts = ds.starts
    mit_r = int(getattr(ds, "n_ziele", 1)) == 3
    neue, je_station = [], {}
    for si, sid in enumerate(ds.stationen):
        fehlt = ~ds.gueltig[si][:, 0]
        je_station[si] = fehlt
        # Die Fenster muessen ALLE Groessen abdecken, die geschrieben werden,
        # nicht nur die Geschwindigkeit. Bis zum 2026-09-03 stand hier allein
        # Kanal 0; Richtungsluecken, die weiter als T von der naechsten
        # Geschwindigkeitsluecke entfernt lagen, erreichte deshalb kein
        # Fenster und blieben offen (277 Stunden an 49 Stationen).
        #
        # Gezaehlt wird die FEHLENDE Messung (obs ist NaN), nicht `~gueltig`:
        # letzteres ist auch unterhalb der Schwachwindschwelle False, wo eine
        # Messung sehr wohl vorliegt und behalten wird. Die dortigen Fenster
        # waeren reine Rechenzeit ohne Ausgabe.
        beruehrt = fehlt
        if mit_r:
            beruehrt = fehlt | ~np.isfinite(ds.obs[si][:, 1])
        if not beruehrt.any():
            continue
        t0 = fenster_fuer_luecken(beruehrt, int(ds.T), schritt)
        if len(t0):
            neue.append(np.stack([np.full(len(t0), si, np.int64), t0], 1))
    if not neue:
        raise SystemExit("keine einzige Fehlstunde gefunden - nichts zu tun")
    ds.starts = np.concatenate(neue).astype(np.int32)
    print(f"  {len(ds.starts)} Fenster fuer "
          f"{sum(int(v.sum()) for v in je_station.values())} Fehlstunden",
          flush=True)

    n_t = [len(ds.gueltig[i]) for i in range(len(ds.stationen))]
    summe = [np.zeros(n, np.float64) for n in n_t]
    anzahl = [np.zeros(n, np.int32) for n in n_t]
    frei = [np.ones(n, bool) for n in n_t]     # bleibt True nur ohne Kontext
    s_sin = [np.zeros(n, np.float64) for n in n_t] if mit_r else None
    s_cos = [np.zeros(n, np.float64) for n in n_t] if mit_r else None
    n_dir = [np.zeros(n, np.int32) for n in n_t] if mit_r else None
    fehlt_dir = ([~ds.gueltig[i][:, 1].copy() for i in range(len(ds.stationen))]
                 if mit_r else None)

    si_w = ds.starts[:, 0].astype(np.int64)
    t0_w = ds.starts[:, 1].astype(np.int64)
    lv = DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False)
    lauf, t_start = 0, time.time()
    with torch.no_grad():
        for x, y, mk, rk, si, _, ref, _ in lv:
            n = x.shape[0]
            idx = np.arange(lauf, lauf + n)
            lauf += n
            m = mk[..., 0]
            m_dir = mk[..., 1] if mit_r else None
            if not m.any() and not (mit_r and m_dir.any()):
                continue
            roh = vorhersage(x.to(geraet), si.to(geraet),
                             ref.to(geraet)).cpu()
            pr = roh[..., 0]
            mn = m.numpy()
            # `rekon` ist True, wo eine eigene Messung SICHTBAR ist - genau
            # die Groesse, an der sich "kontextfrei" entscheidet.
            hat_kontext = rk[..., 0].numpy().any(axis=1)
            zeile, spalte = np.nonzero(mn)
            s = si_w[idx[zeile]]
            t = t0_w[idx[zeile]] + spalte
            p = pr.numpy()[zeile, spalte]
            for u in np.unique(s):
                sel = s == u
                np.add.at(summe[u], t[sel], p[sel])
                np.add.at(anzahl[u], t[sel], 1)
                # Sobald EIN Fenster Kontext hatte, ist die Stunde nicht mehr
                # kontextfrei.
                mit = hat_kontext[zeile[sel]]
                if mit.any():
                    frei[u][t[sel][mit]] = False
            if mit_r and m_dir.any():
                # Eigene Maske, eigene Zaehlung: die Richtung fehlt an mehr
                # Stunden als die Geschwindigkeit (Schwachwind, fehlendes
                # wd_obs bei vorhandenem ws_obs).
                dn = m_dir.numpy()
                zd, sd = np.nonzero(dn)
                sdd = si_w[idx[zd]]
                td = t0_w[idx[zd]] + sd
                psin = roh.numpy()[zd, sd, 1]
                pcos = roh.numpy()[zd, sd, 2]
                # Auf Einheitslaenge bringen, BEVOR summiert wird. Sonst
                # wuerde ein Fenster, in dem das Modell einen langen Vektor
                # ausgibt, die Mittelung staerker gewichten als ein anderes -
                # die Laenge ist hier Ausdruck der Sicherheit des Modells,
                # nicht eine Stimmenzahl.
                laenge = np.hypot(psin, pcos)
                laenge = np.where(laenge > 1e-6, laenge, 1.0)
                for u in np.unique(sdd):
                    sel = sdd == u
                    np.add.at(s_sin[u], td[sel], psin[sel] / laenge[sel])
                    np.add.at(s_cos[u], td[sel], pcos[sel] / laenge[sel])
                    np.add.at(n_dir[u], td[sel], 1)
            if lauf % (200 * batch) < batch:
                print(f"    {lauf}/{len(ds.starts)} Fenster, "
                      f"{(time.time()-t_start)/60:.0f} min", flush=True)
    ds.starts = voll_starts
    richtung = ({"sin": s_sin, "cos": s_cos, "n": n_dir, "fehlt": fehlt_dir}
                if mit_r else None)
    return summe, anzahl, frei, je_station, richtung


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--modell", required=True,
                    help="Pfad auf modell_voll.pt aus --phase vollmodell")
    ap.add_argument("--ziel", required=True,
                    help="Ausgabeverzeichnis, je Station ein Parquet")
    ap.add_argument("--sicherung", default=None,
                    help="Vorhandenes Zielverzeichnis hierhin sichern, bevor "
                         "geschrieben wird. Vorgabe: <ziel>_vor_tft_<datum>")
    ap.add_argument("--schritt", type=int, default=12,
                    help="Schrittweite des Fensterrasters in Stunden")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-stationen", type=int, default=0,
                    help="Stationsliste beschneiden. NUR mit einem Modell\n"
                         "derselben Stationszahl nutzbar - das Vollmodell\n"
                         "traegt ein Embedding ueber alle 203, ein\n"
                         "beschnittener Lauf bricht an load_state_dict\n"
                         "(gemessen 2026-09-02). Fuer einen Probelauf des\n"
                         "Vollmodells gibt es deshalb keine kurze Form.")
    ap.add_argument("--trockenlauf", action="store_true",
                    help="rechnen und berichten, aber nichts schreiben")
    args = ap.parse_args()

    cfg = load_config(args.config)
    geraet = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.modell, map_location=geraet, weights_only=False)
    if ck.get("modus") != "voll":
        raise SystemExit(
            f"{args.modell} ist kein Vollmodell (modus={ck.get('modus')!r}). "
            "Die Faltenmodelle haben je ein Drittel der Stunden nie gesehen - "
            "fuer die Ausgabe soll das Modell alles gesehen haben.")
    p = ck["params"]
    ids = ck["stationen"]
    if args.n_stationen:
        ids = ids[: args.n_stationen]
    print(f"Modell aus Trial {ck['aus_trial']}, {ck['epochen']} Epochen, "
          f"{len(ids)} Stationen")

    # Ein Richtungsmodell hat drei Ausgangsneuronen und einen breiteren
    # Eingang (eigene Richtung, Nachbarrichtungen). Der Datensatz MUSS
    # deshalb genauso gebaut werden wie beim Training, sonst passt
    # `load_state_dict` nicht - und wo es zufaellig passte, waeren die
    # Merkmalsspalten gegeneinander verschoben und das Ergebnis still falsch.
    mit_r = bool(ck.get("mit_richtung", False))
    if mit_r != (int(ck.get("n_ziele", 1)) == 3):
        raise SystemExit(
            f"Checkpoint widerspruechlich: mit_richtung={ck.get('mit_richtung')}, "
            f"n_ziele={ck.get('n_ziele')}")
    print(f"Richtung: {'ja, 3 Zielkanaele' if mit_r else 'nein, nur Geschwindigkeit'}")

    print("Datensatz bauen ...", flush=True)
    ds = FensterDatensatz(
        cfg=cfg, ids=ids, fold=0, modus="impute",
        next_n_stations=p["next_n_stations"], window_len=p["window_len"],
        seed=cfg["cv"]["seed"], max_fenster_pro_station=0,
        era5_merkmale=merkmale_fuer(cfg, p),
        baseline_dir=BASELINE_DIR, baseline_namen=BASELINES,
        mit_richtung=mit_r)
    if int(getattr(ds, "n_ziele", 1)) != int(ck.get("n_ziele", 1)):
        raise SystemExit(
            f"Datensatz hat {ds.n_ziele} Zielkanaele, das Modell erwartet "
            f"{ck.get('n_ziele')}.")
    print(f"  {len(ds.stationen)} Stationen, T={ds.T:.0f} h, "
          f"{ds.n_vars} Variablen", flush=True)

    _, mach_vorhersage = modellbauer(cfg, ds, p, geraet, cfg["cv"]["seed"])
    baue, _ = modellbauer(cfg, ds, p, geraet, cfg["cv"]["seed"])
    modell = baue()
    modell.load_state_dict(ck["state_dict"])
    modell.eval()
    vorhersage = mach_vorhersage(modell)

    t0 = time.time()
    summe, anzahl, frei, fehlt_je, richtung = imputiere(
        ds, vorhersage, geraet, args.workers, args.schritt, args.batch)
    print(f"Vorhersage fertig, {(time.time()-t0)/60:.0f} min", flush=True)

    # --- Schreiben ---------------------------------------------------------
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
        roh = ds.obs[si][:, 0].astype(np.float64)
        roh = np.where(ds.gueltig[si][:, 0], roh, np.nan)
        n_f = anzahl[si]
        imp = np.divide(summe[si], np.maximum(n_f, 1),
                        out=np.full(len(n_f), np.nan), where=n_f > 0)
        fehlt = fehlt_je[si]
        offen = int((fehlt & (n_f == 0)).sum())
        df = pd.DataFrame({
            "station_id": sid,
            "timestamp": zeit,
            "wind_speed_raw": roh.astype(np.float32),
            "imputed": imp.astype(np.float32),
            "wind_speed_observed": np.where(np.isfinite(roh), roh,
                                            imp).astype(np.float32),
            "n_fenster": n_f.astype(np.int16),
            "kontextfrei": (fehlt & frei[si]),
        })
        zeile = {"station_id": sid, "stunden": len(df),
                 "fehlend": int(fehlt.sum()),
                 "gefuellt": int((fehlt & (n_f > 0)).sum()),
                 "offen": offen,
                 "kontextfrei": int((fehlt & frei[si]).sum()),
                 "n_fenster_median": float(np.median(n_f[fehlt]))
                 if fehlt.any() else 0.0}

        if richtung is not None:
            # Gemessene Richtung aus den beiden Zielkanaelen zurueckholen.
            # obs traegt sin und cos; wo nicht gemessen wurde, sind beide NaN.
            o_sin = ds.obs[si][:, 1].astype(np.float64)
            o_cos = ds.obs[si][:, 2].astype(np.float64)
            dir_roh = np.where(np.isfinite(o_sin) & np.isfinite(o_cos),
                               np.degrees(np.arctan2(o_sin, o_cos)) % 360.0,
                               np.nan)
            nd = richtung["n"][si]
            vs = np.divide(richtung["sin"][si], np.maximum(nd, 1),
                           out=np.zeros(len(nd)), where=nd > 0)
            vc = np.divide(richtung["cos"][si], np.maximum(nd, 1),
                           out=np.zeros(len(nd)), where=nd > 0)
            dir_imp = np.where(nd > 0,
                               np.degrees(np.arctan2(vs, vc)) % 360.0, np.nan)
            guete = np.where(nd > 0, np.hypot(vs, vc), np.nan)
            f_dir = richtung["fehlt"][si]
            df["wind_dir_raw"] = dir_roh.astype(np.float32)
            df["imputed_dir"] = dir_imp.astype(np.float32)
            # Gemessenes hat Vorrang. Der Modellwert kommt NUR dort hin, wo
            # gar nichts gemessen wurde - nicht an den Schwachwindstunden,
            # an denen zwar eine Messung existiert, die Fahne aber pendelt
            # und die Stunde deshalb aus dem TRAINING fiel.
            df["wind_dir_observed"] = np.where(
                np.isfinite(dir_roh), dir_roh, dir_imp).astype(np.float32)
            df["imputed_dir_guete"] = guete.astype(np.float32)
            df["n_fenster_dir"] = nd.astype(np.int16)
            ohne_messung = ~np.isfinite(dir_roh)
            zeile.update({
                "dir_fehlend": int(ohne_messung.sum()),
                "dir_gefuellt": int((ohne_messung & (nd > 0)).sum()),
                "dir_offen": int((ohne_messung & (nd == 0)).sum()),
                # Stunden, an denen eine Richtung GEMESSEN wurde, sie aber
                # unterhalb der Schwachwindschwelle lag: das Modell hat dort
                # einen Wert erzeugt, der NICHT in die Ausgabe wandert.
                "dir_schwachwind_uebergangen":
                    int((f_dir & np.isfinite(dir_roh)).sum()),
                "dir_guete_median": float(np.nanmedian(guete[nd > 0]))
                if (nd > 0).any() else float("nan")})
        bericht.append(zeile)
        if not args.trockenlauf:
            df.to_parquet(os.path.join(args.ziel, f"Station_{sid}.parquet"),
                          index=False)

    b = pd.DataFrame(bericht)
    print()
    print(f"{len(b)} Stationen, {b.fehlend.sum()} Fehlstunden, "
          f"{b.gefuellt.sum()} gefuellt, {b.offen.sum()} offen geblieben")
    print(f"davon kontextfrei (keine eigene Messung im Fenster): "
          f"{b.kontextfrei.sum()} "
          f"({100*b.kontextfrei.sum()/max(b.fehlend.sum(),1):.0f} %)")
    print(f"Fenster je Fehlstunde, Median ueber Stationen: "
          f"{b.n_fenster_median.median():.0f}")
    if richtung is not None:
        print()
        print(f"RICHTUNG: {b.dir_fehlend.sum()} Stunden ohne gemessene "
              f"Richtung, {b.dir_gefuellt.sum()} gefuellt, "
              f"{b.dir_offen.sum()} offen geblieben")
        print(f"  Einigkeit der Fenster (Vektorlaenge), Median ueber "
              f"Stationen: {b.dir_guete_median.median():.3f}")
        print(f"  {b.dir_schwachwind_uebergangen.sum()} Schwachwindstunden "
              f"haben eine Messung und behalten sie - das Modell hat dort "
              f"zwar gerechnet, der Wert geht aber nicht in "
              f"wind_dir_observed.")
    if b.offen.sum():
        print("  OFFEN GEBLIEBEN heisst: kein Fenster hat diese Stunde "
              "erreicht - bei Reihen kuerzer als das Fenster moeglich.")
        print(b[b.offen > 0][["station_id", "fehlend", "offen"]].to_string(
            index=False))
    if not args.trockenlauf:
        b.to_csv(os.path.join(args.ziel, "_bericht.csv"), index=False)
        with open(os.path.join(args.ziel, "_herkunft.json"), "w") as f:
            json.dump({"modell": os.path.abspath(args.modell),
                       "aus_trial": ck["aus_trial"], "epochen": ck["epochen"],
                       "params": p, "schritt_h": args.schritt,
                       "erzeugt": time.strftime("%Y-%m-%d %H:%M"),
                       "stationen": len(ds.stationen),
                       "mit_richtung": bool(richtung is not None),
                       "spalten": list(df.columns),
                       "hinweis": "imputed ist eine MODELLVORHERSAGE ohne "
                                  "Wahrheit. Guete siehe kreuzvalidierten "
                                  "Abschlusslauf, nicht diese Werte.",
                       "hinweis_richtung":
                           ("imputed_dir ist in GRAD (0-360, meteorologisch "
                            "wie die Messung). imputed_dir_guete ist die "
                            "Laenge des gemittelten Einheitsvektors ueber "
                            "die ueberlappenden Fenster, NICHT ein Fehler "
                            "in Grad - 1.0 = alle Fenster einig. "
                            "wind_dir_observed nimmt die Messung, wo es eine "
                            "gibt, sonst imputed_dir."
                            if richtung is not None else None)}, f,
                      indent=1)
        print(f"\ngeschrieben nach {args.ziel}")
    else:
        print("\nTROCKENLAUF - nichts geschrieben")


if __name__ == "__main__":
    main()
