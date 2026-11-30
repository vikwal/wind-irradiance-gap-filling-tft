"""Stufe 1: Reihen-Parquets -> kompakte suffiziente Statistiken.

Der teure Schritt, einmal je Lauf und Modus. Vier kleine Tabellen, aus denen
alle Abbildungen und Tabellen des Papiers folgen:

    kennzahlen_station.parquet   (stratum, verfahren, station_id)
    kennzahlen_klasse.parquet    (stratum, verfahren, hoehenklasse,
                                  wertklasse, refklasse)
    kennzahlen_position.parquet  (stratum, verfahren, rand_abstand [Schritte])
    verteilung.parquet           (stratum, verfahren, station_id, bin)

Entscheidungen, die hier getroffen und nicht spaeter geheilt werden:

1. **Identische Positionen.** Je Schicht zaehlen nur Zeilen, in denen *jedes
   aktive* Verfahren endlich ist; der Verlust wird protokolliert.
2. **Kontextbaselines fehlen in der Schicht `voll`** (keine Stuetzstelle im
   Fenster) und werden dort aus dem Verfahrenssatz genommen.
3. **Zwei Klassenschnitte.** `wertklasse` schneidet nach der Beobachtung
   (Standard, aber forecaster's dilemma: bedingt auf extreme Beobachtungen
   gewinnt, wer ueberschaetzt — Lerch et al. 2017), `refklasse` nach der
   Referenzquelle, die immer verfuegbar ist. Das Paper berichtet beide;
   steht die Rangfolge in beiden Schnitten, ist der Einwand tot.
4. **Verteilungen je Station**, nicht gepoolt: der Perkins Skill Score wird
   je Station gerechnet und als Median berichtet, sonst mischt er 200
   Klimatologien (Review 2.3).
5. **Kontextbaseline nach Ressource:** Wind interpoliert roh zwischen den
   unmittelbaren Lueckenraendern; Solar interpoliert den Clearness-Index
   Kt = Messung/TOA zwischen den naechsten sichtbaren TAG-Positionen
   (Suche nach aussen, gedeckelt) und multipliziert mit der Huelle zurueck —
   die Denhard-Variante, Begruendung in docs/kt_interpolation.md auf l2.
"""

from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

from .spezifikation import Spezifikation

KONTEXT_VERFAHREN = ("Linear interpolation", "Persistence",
                     "Arc interpolation")


def winkeldiff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vorzeichenbehaftete Winkeldistanz a - b in Grad, auf (-180, 180].

    Die rohe Differenz waere am 0/360-Umbruch um bis zu 358 Grad falsch;
    jede zirkulaere Kennzahl dieses Moduls laeuft ueber diese Funktion."""
    return (np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 - 180.0
KT_MIN_HUELLE = 20.0      # W/m2: Anker muss Tag sein
KT_MAX = 1.5              # Klipp fuer Kt an Ankern mit tiefer Sonne
KT_SUCHWEITE = 96         # Schritte (2 Tage bei 30 min): Ankersuche nach aussen


# ---------------------------------------------------------------------------
# Hilfsgroessen
# ---------------------------------------------------------------------------
def _stationsmerkmale(spec: Spezifikation) -> pd.DataFrame:
    d = pd.read_csv(spec.stationsmerkmale, dtype={spec.spalte_station: str})
    d = d.rename(columns={spec.spalte_station: "station_id",
                          spec.spalte_hoehe: "hoehe",
                          spec.spalte_lat: "lat", spec.spalte_lon: "lon"})
    d["station_id"] = d["station_id"].str.zfill(5)
    d = d[["station_id", "hoehe", "lat", "lon"]].drop_duplicates("station_id")
    return d.set_index("station_id")


def _klassifiziere(werte: np.ndarray, klassen: list) -> pd.Categorical:
    labels = [k[2] for k in klassen]
    aus = np.full(len(werte), None, dtype=object)
    for u, o, lab in klassen:
        aus[(werte >= u) & (werte < o)] = lab
    return pd.Categorical(aus, categories=labels, ordered=True)


def _norm_stratum(roh: str) -> str:
    """'6.0' -> '6', 'voll' bleibt 'voll'."""
    return roh[:-2] if roh.endswith(".0") else roh


def _stratum_schritte(stratum: str, spec: Spezifikation) -> int:
    if stratum == "voll":
        return spec.fenster_schritte
    return int(round(float(stratum) * 60.0 / spec.schritt_min))


# ---------------------------------------------------------------------------
# Kontextbaselines nachrechnen
# ---------------------------------------------------------------------------
def _anker_aussen(gueltig: np.ndarray, li: np.ndarray, ri: np.ndarray,
                  weite: int) -> tuple[np.ndarray, np.ndarray]:
    """Naechste gueltige Position <= li bzw. >= ri, Suche nach aussen.

    Vektorisiert ueber Vorgaenger-/Nachfolgerindizes: prev[t] ist der letzte
    gueltige Index <= t, next[t] der erste >= t. -1 bzw. n = keiner.
    """
    n = len(gueltig)
    idx = np.arange(n)
    prev = np.maximum.accumulate(np.where(gueltig, idx, -1))
    nxt = np.minimum.accumulate(np.where(gueltig, idx, n)[::-1])[::-1]
    a = np.where((li >= 0) & (li < n), prev[np.clip(li, 0, n - 1)], -1)
    b = np.where((ri >= 0) & (ri < n), nxt[np.clip(ri, 0, n - 1)], n)
    a = np.where((a >= 0) & (li - a <= weite), a, -1)
    b = np.where((b < n) & (b - ri <= weite), b, -1)
    return a, b


def kontextbaselines(df: pd.DataFrame, spec: Spezifikation, L: int,
                     protokoll: list[str]) -> pd.DataFrame:
    """Interpolation (und bei Wind Persistenz) aus den Stationsframes.

    `pos_in_luecke` verraet den Blockanfang; die Stuetzstellen sind die
    gemessenen Werte um den Block. Wind: unmittelbare Raender, roh. Solar:
    naechste TAG-Anker (Huelle > 20 W/m2) nach aussen gesucht, Interpolation
    in Kt, Rueckmultiplikation mit der Huelle der Zielposition.
    """
    df["_interp"] = np.nan
    if "_persist" in spec.verfahren.values():
        df["_persist"] = np.nan
    fehlend = 0
    schritt = pd.Timedelta(minutes=spec.schritt_min)
    spalten = [spec.spalte_obs] + ([spec.spalte_huelle]
                                   if spec.kontext_transform == "kt" else [])
    for sid, teil in df.groupby("station_id", observed=True, sort=False):
        pfad = os.path.join(spec.processed, f"Station_{sid}.parquet")
        if not os.path.exists(pfad):
            fehlend += len(teil)
            continue
        reihe = pd.read_parquet(pfad, columns=spalten)
        obs = reihe[spec.spalte_obs].to_numpy(float)
        t0 = reihe.index[0]
        pos = ((teil["zeit"] - t0) // schritt).to_numpy(np.int64)
        start = pos - teil["pos_in_luecke"].to_numpy(np.int64)
        p = teil["pos_in_luecke"].to_numpy(float)

        if spec.kontext_transform == "zirkular":
            # Richtung: Anker sind die naechsten Positionen mit gueltiger
            # Richtung UND Wind ueber der Schwachwind-Schwelle - dieselbe
            # Regel wie im Modellziel (wind/config.yaml min_ws_richtung).
            # Interpoliert wird der EINHEITSVEKTOR, der Winkel kommt ueber
            # atan2 zurueck: das folgt dem kuerzeren Bogen, waehrend eine
            # Gradgerade am Umbruch 358 Grad weit liefe.
            ws = pd.read_parquet(pfad, columns=["ws_obs"])["ws_obs"].to_numpy(float)
            gueltig = np.isfinite(obs) & np.isfinite(ws) & (ws >= 0.5)
            a, b = _anker_aussen(gueltig, start - 1, start + L, KT_SUCHWEITE)
            hat_a, hat_b = a >= 0, b >= 0
            ia = np.clip(a, 0, len(obs) - 1)
            ib = np.clip(b, 0, len(obs) - 1)
            ra = np.deg2rad(obs[ia])
            rb = np.deg2rad(obs[ib])
            da = (pos - a).astype(float)
            db = (b - pos).astype(float)
            w = np.where(hat_a & hat_b, da / np.maximum(da + db, 1e-9), 0.0)
            sa, ca = np.sin(ra), np.cos(ra)
            sb, cb = np.sin(rb), np.cos(rb)
            si_ = np.where(hat_a & hat_b, sa + w * (sb - sa),
                           np.where(hat_a, sa, sb))
            co_ = np.where(hat_a & hat_b, ca + w * (cb - ca),
                           np.where(hat_a, ca, cb))
            winkel = np.rad2deg(np.arctan2(si_, co_)) % 360.0
            keiner = ~hat_a & ~hat_b
            df.loc[teil.index, "_interp"] = np.where(keiner, np.nan, winkel)
            if "_persist" in df.columns:
                df.loc[teil.index, "_persist"] = np.where(
                    hat_a, obs[ia] % 360.0, np.nan)
        elif spec.kontext_transform == "kt":
            huelle = reihe[spec.spalte_huelle].to_numpy(float)
            gueltig = np.isfinite(obs) & (huelle > KT_MIN_HUELLE)
            a, b = _anker_aussen(gueltig, start - 1, start + L, KT_SUCHWEITE)
            hat_a, hat_b = a >= 0, b >= 0
            ka = np.clip(obs[np.clip(a, 0, len(obs) - 1)]
                         / np.maximum(huelle[np.clip(a, 0, len(obs) - 1)], 1e-6),
                         0.0, KT_MAX)
            kb = np.clip(obs[np.clip(b, 0, len(obs) - 1)]
                         / np.maximum(huelle[np.clip(b, 0, len(obs) - 1)], 1e-6),
                         0.0, KT_MAX)
            da = (pos - a).astype(float)
            db = (b - pos).astype(float)
            w = np.where(hat_a & hat_b, da / np.maximum(da + db, 1e-9), np.nan)
            kt = np.where(hat_a & hat_b, ka + w * (kb - ka),
                          np.where(hat_a, ka, np.where(hat_b, kb, np.nan)))
            df.loc[teil.index, "_interp"] = kt * huelle[pos]
            if "_persist" in df.columns:
                # Smart persistence: der letzte gueltige Clearness-Index vor
                # der Luecke, auf die Huelle der Zielstunde angewandt. Die
                # Rohwert-Persistenz waere hier sinnlos, weil der Tagesgang
                # dominiert - derselbe Grund, aus dem die Interpolation auf
                # dem Index laeuft.
                df.loc[teil.index, "_persist"] = np.where(
                    hat_a, ka * huelle[pos], np.nan)
        else:
            li, ri = start - 1, start + L
            gut = (li >= 0) & (ri < len(obs))
            links = np.where(gut, obs[np.clip(li, 0, len(obs) - 1)], np.nan)
            rechts = np.where(gut, obs[np.clip(ri, 0, len(obs) - 1)], np.nan)
            df.loc[teil.index, "_interp"] = links + (rechts - links) * (p + 1) / (L + 1)
            if "_persist" in df.columns:
                df.loc[teil.index, "_persist"] = links
    if fehlend:
        protokoll.append(f"    {fehlend} Zeilen ohne Stationsframe, "
                         f"Kontextbaselines dort NaN")
    return df


# ---------------------------------------------------------------------------
# Stufe 1
# ---------------------------------------------------------------------------
def _summen(df: pd.DataFrame, ziel: str, spalte: str,
            gruppen: list[str], zirkular: bool = False) -> pd.DataFrame:
    if zirkular:
        e = winkeldiff(df[spalte].to_numpy(float), df[ziel].to_numpy(float))
    else:
        e = df[spalte].to_numpy(float) - df[ziel].to_numpy(float)
    y = df[ziel].to_numpy(float)
    t = pd.DataFrame({"n": 1.0, "sum_e": e, "sum_e2": e * e,
                      "sum_y": y, "sum_y2": y * y}, index=df.index)
    for g in gruppen:
        t[g] = df[g].to_numpy()
    return t.groupby(gruppen, observed=True).sum().reset_index()


def eine_schicht(stratum: str, dateien: list[str], spec: Spezifikation,
                 merkmale: pd.DataFrame, bins: np.ndarray,
                 protokoll: list[str]) -> dict[str, pd.DataFrame]:
    L = _stratum_schritte(stratum, spec)
    teile = []
    for pfad in dateien:
        d = pd.read_parquet(pfad)
        if spec.ziel_filter:
            d = d[d["ziel"] == spec.ziel_filter].drop(columns=["ziel"])
        teile.append(d)
    df = pd.concat(teile, ignore_index=True)
    roh = len(df)

    aktiv = dict(spec.verfahren)
    if stratum == "voll":
        for v in KONTEXT_VERFAHREN:
            aktiv.pop(v, None)
    if any(c.startswith("_") for c in aktiv.values()):
        df = kontextbaselines(df, spec, L, protokoll)

    # Regel 1: identische Positionen ueber alle aktiven Verfahren.
    endlich = np.isfinite(df[spec.ziel].to_numpy(float))
    for c in aktiv.values():
        endlich &= np.isfinite(df[c].to_numpy(float))
    df = df[endlich]
    verlust = roh - len(df)
    protokoll.append(
        f"  L={stratum:>4s}  {len(df):>9d} Positionen, {len(aktiv)} Verfahren"
        + (f", {verlust} verworfen ({100*verlust/max(roh,1):.2f} %)"
           if verlust else ""))

    # Facetten
    df = df.join(merkmale, on="station_id")
    df["hoehenklasse"] = _klassifiziere(df["hoehe"].to_numpy(float),
                                        spec.hoehenklassen)
    klasse_sp = spec.spalte_klasse or spec.ziel
    df["wertklasse"] = _klassifiziere(df[klasse_sp].to_numpy(float),
                                      spec.wertklassen)
    # Zweiter Schnitt nach der Referenzquelle (immer beobachtbar) gegen das
    # forecaster's dilemma; bei der Richtung ist das die ERA5-Geschwindigkeit
    # (spalte_refklasse), sonst die Referenzspalte selbst.
    ref_spalte = spec.spalte_refklasse or spec.verfahren[spec.referenz]
    df["refklasse"] = _klassifiziere(df[ref_spalte].to_numpy(float),
                                     spec.wertklassen)
    p = df["pos_in_luecke"].to_numpy(np.int64)
    df["rand_abstand"] = np.minimum(p, L - 1 - p)
    df["bin"] = np.clip(np.digitize(df[spec.ziel].to_numpy(float), bins) - 1,
                        0, len(bins) - 2)

    aus = {k: [] for k in ("station", "klasse", "position", "verteilung")}
    for name, spalte in aktiv.items():
        for schluessel, gruppen in (
                ("station", ["station_id"]),
                ("klasse", ["hoehenklasse", "wertklasse", "refklasse"]),
                ("position", ["rand_abstand"])):
            t = _summen(df, spec.ziel, spalte, gruppen,
                        zirkular=spec.zirkular)
            t.insert(0, "verfahren", name)
            t.insert(0, "stratum", stratum)
            aus[schluessel].append(t)
        # Verteilung fuer Perkins, JE STATION (Review 2.3).
        b_mod = np.clip(np.digitize(df[spalte].to_numpy(float), bins) - 1,
                        0, len(bins) - 2)
        v = pd.DataFrame({"station_id": df["station_id"].to_numpy(),
                          "bin": b_mod, "n_modell": 1.0})
        v = v.groupby(["station_id", "bin"], observed=True).sum().reset_index()
        vo = pd.DataFrame({"station_id": df["station_id"].to_numpy(),
                           "bin": df["bin"].to_numpy(), "n_obs": 1.0})
        vo = vo.groupby(["station_id", "bin"], observed=True).sum().reset_index()
        v = v.merge(vo, on=["station_id", "bin"], how="outer").fillna(0.0)
        v.insert(0, "verfahren", name)
        v.insert(0, "stratum", stratum)
        aus["verteilung"].append(v)
    return {k: pd.concat(v, ignore_index=True) for k, v in aus.items()}


def sammle(spec: Spezifikation, modus: str, ziel_dir: str,
           fenster: int | None = None,
           bin_breite: float | None = None) -> list[str]:
    """Alle Schichten eines Modus einsammeln und die vier Tabellen schreiben.

    `fenster` ueberschreibt spec.fenster_schritte (Schritte!), sonst spec.
    """
    if fenster:
        spec.fenster_schritte = fenster
    if modus == "test" and spec.reihen_muster_test:
        # Solar: Testmodell-Reihen liegen unter reihen/ mit eigenem Namen.
        muster = os.path.join(spec.lauf, "reihen", spec.reihen_muster_test)
    else:
        unterdir = ("reihen" if modus != "test"
                    else (spec.reihen_dir_test or "reihen_testmodell"))
        muster = os.path.join(spec.lauf, unterdir,
                              spec.reihen_muster.format(modus=modus))
    dateien = sorted(glob.glob(muster))
    if not dateien:
        raise SystemExit(f"keine Reihen unter {muster}")
    je_stratum: dict[str, list[str]] = {}
    for pfad in dateien:
        s = _norm_stratum(re.search(r"_L([^.].*?)\.parquet$",
                                    os.path.basename(pfad)).group(1))
        je_stratum.setdefault(s, []).append(pfad)

    if bin_breite is None:
        bin_breite = (spec.bin_breite if spec.bin_breite is not None
                      else (0.5 if spec.schritt_min == 60 else 20.0))
    obergrenze = (spec.bin_max if spec.bin_max is not None
                  else spec.wertklassen[-1][1])
    bins = np.arange(0.0, obergrenze + bin_breite, bin_breite)

    merkmale = _stationsmerkmale(spec)
    protokoll = [f"{spec.name} / {modus}: {len(je_stratum)} Schichten aus "
                 f"{len(dateien)} Dateien"]
    teile: dict[str, list] = {k: [] for k in
                              ("station", "klasse", "position", "verteilung")}
    for stratum in sorted(je_stratum, key=lambda s: (s == "voll",
                                                     float(s) if s != "voll" else 0)):
        for k, v in eine_schicht(stratum, je_stratum[stratum], spec, merkmale,
                                 bins, protokoll).items():
            teile[k].append(v)

    os.makedirs(ziel_dir, exist_ok=True)
    for k, v in teile.items():
        name = "kennzahlen_" + k if k != "verteilung" else k
        pd.concat(v, ignore_index=True).to_parquet(
            os.path.join(ziel_dir, f"{name}.parquet"), index=False)
    pd.Series(bins).to_csv(os.path.join(ziel_dir, "bins.csv"), index=False,
                           header=["kante"])
    protokoll.append(f"  -> {ziel_dir}")
    return protokoll
