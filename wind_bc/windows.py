"""Fenster mit kuenstlichen Luecken - Datensatz fuer die Wind-Imputation.

Aufbau eines Beispiels:

    |<---- Kontext ---->|<-- Luecke L -->|<---- Kontext ---->|
    Messung sichtbar      Messung maskiert  Messung sichtbar
    ERA5 ueberall sichtbar (Reanalyse hat keine Luecken)
    Nachbarstationen: ihre ECHTE Verfuegbarkeit

Vorlage ist solar_bc/windows.py. Was uebernommen wird, ist die Konstruktion:
Zufall am Fensterindex (nicht am Objekt), Falten ueber (Station, Tag) der
Zielstunden, Nachbarn mit echter Verfuegbarkeit, kuenstliche Lueckenlaengen
aus der EMPIRISCHEN Verteilung, geklippt statt gefiltert.

Vier dokumentierte Abweichungen (wind/docs/):

1. **Ein Zielkanal statt zwei.** Windgeschwindigkeit. Die Richtung liegt im
   Stationsframe (`wd_obs`) und ist als WP7 vorgesehen, geht hier aber nicht
   ein.

2. **Keine Tag-/Nachtmaske.** Bei Solar faellt die halbe Zeitachse aus Loss
   und Metrik, und der Tagesgang bricht die Autokorrelation jede Nacht. Bei
   Wind laeuft die Reihe durch. Die Folge fuer die Validierung: die Blockung
   des Fold-Hashes auf TAGESEBENE ist das einzige, was Leckage ueber die
   Faltengrenze verhindert (wind/docs/literatur.md 2).

3. **Ein ERA5-Gitterpunkt statt bis zu sechs.** Der Met-Cache haelt den
   nearest grid point je Station; ein Gittercache wie bei Solar existiert fuer
   Wind nicht. Raeumliche ERA5-Information kommt stattdessen ueber die
   NACHBARSTATIONEN - jede bringt ihren eigenen Gitterpunkt mit
   (`features.nachbar_era5`). Das ist dieselbe Information plus die dortige
   Messung, und es kostet keine Neuextraktion.

4. **Zielform als Konstruktorargument.** `absolut` / `residual` / `faktor`,
   alle drei belegt (wind/docs/literatur.md 3.2). Das Modell sagt IMMER in
   m/s vorher; bei `residual` wird der Kopf auf `mag10` addiert, bei `faktor`
   damit multipliziert. Die Rueckrechnung passiert in `zielform_anwenden`,
   damit sie an genau einer Stelle steht.

Was NICHT maskiert wird: ERA5. Die Reanalyse liegt lueckenlos vor, das ist der
ganze Grund fuer dieses Projekt.
"""

from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from pyproj import Geod
from torch.utils.data import Dataset

from .folds import aufteilung
from .gitter import gitter_merkmale, lade_gitter, spaltennamen

_GEOD = Geod(ellps="WGS84")

ZIEL = "ws_obs"
# Zweites und drittes Ziel, wenn mit_richtung=True: die Windrichtung, zirkulaer
# als Sinus und Kosinus. In Grad waere sie als Ziel unbrauchbar - 359 und 1 sind
# benachbart, im Quadratfehler aber 358 auseinander, und ein Modell, das den
# Fehler minimiert, sagt fuer beides 180 vorher. Die Zerlegung in sin/cos hat
# diesen Sprung nicht; zurueck geht es mit arctan2.
ZIEL_RICHTUNG = "wd_obs"
ZIELFORMEN = ("absolut", "residual", "faktor")


def _zeitmerkmale(idx: pd.DatetimeIndex, offset_h: int) -> np.ndarray:
    """Stunde und Tag des Jahres als Sinus/Kosinus, festes CET wie in era5_bc.

    OHNE Jahr, und das ist Absicht: der 06.07.2023 und der 06.07.2026 sind
    derselbe Eingang bei verschiedenen Werten. Auswendiglernen ueber
    Fenstergrenzen hinweg scheitert daran.
    """
    lokal = idx + pd.Timedelta(hours=offset_h)
    h = lokal.hour.to_numpy() + lokal.minute.to_numpy() / 60.0
    d = lokal.dayofyear.to_numpy()
    return np.stack([
        np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
        np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25),
    ], axis=1).astype(np.float32)


def lade_luecken_verteilung(pfad: str, max_span: int):
    """Laengen in Stunden und Wahrscheinlichkeiten, auf max_span GEKLIPPT.

    Gewichtet nach ANZAHL DER BLOECKE, nicht nach Stunden: eine 1-h-Luecke und
    eine 300-h-Luecke sind je ein Imputationsereignis. Nach Stunden gewichtet
    wuerden die 41 Bloecke ueber 168 h das Training dominieren - sie tragen
    60 % aller Ausfallstunden, aber nur 2.2 % der Faelle
    (wind/docs/daten.md 3).

    GEKLIPPT statt gefiltert, wie bei Solar seit 2026-08-18: ein Block laenger
    als das Fenster faellt nicht aus der Verteilung, sondern geht als
    vollstaendig maskiertes Fenster ein. Beim Einsatz wird eine lange Luecke
    gekachelt; die inneren Kacheln sind voll maskiert und leben von ERA5 und
    den Nachbarn. Wer sie herausfiltert, trainiert einen Fall nie, den er im
    Betrieb staendig hat.
    """
    d = pd.read_csv(pfad)
    g = (d.assign(L=d["laenge_h"].clip(upper=max_span))
          .groupby("L")["n_bloecke"].sum())
    p = g.to_numpy(float)
    return g.index.to_numpy(int), p / p.sum()


def bewertung_vereinheitlichen(cfg: dict, ds: "FensterDatensatz",
                               max_span_stunden: float) -> "FensterDatensatz":
    """Setzt die Lueckenverteilung der BEWERTUNG auf einen von window_len
    unabhaengigen Wert. Sonst zoege ein 96-h-Fenster laengere Luecken als ein
    48-h-Fenster und der Vergleich waere keiner."""
    pfad = os.path.join(cfg["_basis"], cfg["gaps"]["empirical_gap_csv"])
    ds.laengen, ds.p_laengen = lade_luecken_verteilung(
        pfad, int(round(min(max_span_stunden, ds.T))))
    return ds


def eval_strata_stunden(cfg: dict) -> list[float]:
    return [float(x) for x in cfg["gaps"]["eval_strata_hours"]]


def station_ids(cfg: dict) -> list[str]:
    return [re.search(r"Station_(\d+)", p).group(1) for p in
            sorted(glob.glob(os.path.join(cfg["paths"]["processed"],
                                          "Station_*.parquet")))]


def stationskoordinaten(cfg: dict, ids: list[str]) -> pd.DataFrame:
    """Lat/Lon/Hoehe je Station, mit topo_features.csv als Rueckfallquelle.

    Der Rueckfall ist nicht Bequemlichkeit: `stations_list.csv` deckt 204 der
    205 Windmessstationen ab, aber nicht `13674` - die Station hat Messwerte,
    einen Met-Cache und einen Eintrag in topo_features.csv, fehlt aber in der
    DWD-Stationsliste. Ohne Rueckfall waere sie stumm aus der
    Nachbarschaftsberechnung gefallen, obwohl alle ihre Daten vorliegen.

    Die Solarseite hat diesen Fall nie gesehen: dort sind nur 94 Stationen
    Ziel, und `13674` ist keine davon.
    """
    st = pd.read_csv(cfg["paths"]["stations_list"])
    st["Stations_id"] = st["Stations_id"].astype(str).str.zfill(5)
    st = st.drop_duplicates(subset=["Stations_id"]).set_index("Stations_id")
    topo = pd.read_csv(cfg["paths"]["topo_features"])
    topo["sid"] = topo["location_id"].astype(str).str.zfill(5)
    topo = topo.drop_duplicates(subset=["sid"]).set_index("sid")

    lat, lon, hoe, ersatz = [], [], [], []
    for s in ids:
        if s in st.index:
            lat.append(float(st.loc[s, "geoBreite"]))
            lon.append(float(st.loc[s, "geoLaenge"]))
            hoe.append(float(st.loc[s, "Stationshoehe"]))
        elif s in topo.index:
            lat.append(float(topo.loc[s, "latitude"]))
            lon.append(float(topo.loc[s, "longitude"]))
            hoe.append(float(topo.loc[s, "elevation"]))
            ersatz.append(s)
        else:
            raise KeyError(
                f"Station {s} steht weder in {cfg['paths']['stations_list']} "
                f"noch in {cfg['paths']['topo_features']} - ohne Koordinaten "
                "ist keine Nachbarschaft berechenbar.")
    if ersatz:
        print(f"  Koordinaten aus topo_features.csv statt stations_list.csv "
              f"fuer: {ersatz}", flush=True)
    return pd.DataFrame({"station_id": ids, "lat": lat, "lon": lon,
                         "hoehe": hoe})


def lade_topo(cfg: dict, stationen: list[str], spalten: list[str],
              roh: bool = False):
    """Standardisierte Topo-Merkmale in der Reihenfolge von `stationen`.

    EINE Stelle fuer beide Aufrufer (wind/scripts/exp_wind_tft.py und
    hpo_wind_tft.py) - bis 2026-08-20 stand die Funktion doppelt da, und
    jede Korrektur haette an zwei Orten gemacht werden muessen.

    Zwei Dinge, die hier nicht offensichtlich sind:

    1. `aspect` geht als Sinus/Kosinus ein, nicht als roher Winkel. Als Grad
       laege 359 maximal weit von 1 entfernt, obwohl es dieselbe
       Nordrichtung ist - derselbe zirkulaere Fallstrick wie bei der
       Windrichtung.

    2. **Rueckfall auf die naechste Station.** `topo_features.csv` deckt 203
       der 204 Windstationen ab; es fehlt `05839` (Emden, dieselbe Station,
       die auf der Solarseite nachgetragen wurde, dort mit 5.6 % Abdeckung).
       Ohne Rueckfall wuerde JEDE Variante mit Topo-Merkmalen scheitern - in
       der Ablation mit einem Abbruch, in der HPO stiller: Optuna faengt den
       ValueError und markiert FAIL, und rund zwei Drittel aller Trials
       fielen aus, ohne dass es auffiele.

       Genommen wird die geodaetisch naechste Station MIT Merkmalen, nicht
       der Spaltenmedian: Emden liegt auf Meereshoehe an der Kueste, der
       Median ueber 204 deutsche Stationen liegt einige Hundert Meter
       darueber. Ein Nachbar in wenigen Kilometern Entfernung ist die weit
       bessere Schaetzung. Die Entfernung wird ausgegeben, damit ein zu
       weiter Rueckfall nicht unbemerkt bleibt.
    """
    import torch

    t = pd.read_csv(cfg["paths"]["topo_features"])
    t["sid"] = t["location_id"].astype(str).str.zfill(5)
    t = t.drop_duplicates(subset=["sid"]).set_index("sid")
    t["aspect_sin"] = np.sin(np.deg2rad(t["aspect"]))
    t["aspect_cos"] = np.cos(np.deg2rad(t["aspect"]))

    fehlt = [s for s in stationen if s not in t.index]
    if fehlt:
        koord = stationskoordinaten(cfg, list(stationen)).set_index("station_id")
        vorhanden = [s for s in stationen if s in t.index]
        if not vorhanden:
            raise ValueError(
                "keine einzige Station hat Topo-Merkmale - ist "
                f"{cfg['paths']['topo_features']} der richtige Pfad?")
        vlat = koord.loc[vorhanden, "lat"].to_numpy(float)
        vlon = koord.loc[vorhanden, "lon"].to_numpy(float)
        zeilen = []
        for s in fehlt:
            la, lo = float(koord.loc[s, "lat"]), float(koord.loc[s, "lon"])
            _, _, d = _GEOD.inv(np.full(len(vlon), lo), np.full(len(vlat), la),
                                vlon, vlat)
            j = int(np.argmin(d))
            zeilen.append(t.loc[vorhanden[j]].copy().rename(s))
            print(f"  Topo-Merkmale fuer {s} vom naechsten Nachbarn "
                  f"{vorhanden[j]} ({d[j]/1000:.1f} km)", flush=True)
        t = pd.concat([t, pd.DataFrame(zeilen)])

    a = t.loc[list(stationen), spalten].to_numpy(np.float32)
    if roh:
        # UNSTANDARDISIERT zurueck, NaN erhalten. Gebraucht von der
        # Leave-Stations-Out-Diagnose (wind/scripts/lso_bewerten.py): dort
        # wird auf einer Stationsmenge trainiert und auf einer groesseren
        # bewertet, und die Standardisierung muss die des TRAININGS
        # bleiben. Ein schlichtes lade_topo(alle_stationen) holte mu und sd
        # aus der anderen Stationsmenge und verschoebe JEDE statische
        # Eingabe um einen kleinen Betrag - auch die der Stationen, die im
        # Training waren. Der Vergleich "Station gesehen" gegen "Station
        # nicht gesehen" ginge damit still kaputt. Ohne den Schalter ist
        # jeder Rueckgabewert bitgleich zum Bestand.
        return a
    # nanmean/nanstd, NICHT mean/std. Station 02961 (Leuchtturm Kiel) hat `tdi = NaN` - auf einem
    # Leuchtturm ist ein Gelaendeindex nicht definiert; mit
    # a.mean(0) wird daraus ein NaN im Spaltenmittel, und die Division macht
    # die GANZE Spalte fuer alle 204 Stationen zu NaN - aus einem fehlenden
    # Wert werden 204. Das faellt nicht auf, weil der Verlust dann still NaN
    # wird und der Lauf ohne Fehlermeldung durchlaeuft.
    fehlend = np.isnan(a)
    if fehlend.any():
        wo = {spalten[j]: int(fehlend[:, j].sum())
              for j in range(len(spalten)) if fehlend[:, j].any()}
        print(f"  Topo: fehlende Einzelwerte auf den Spaltenmittelwert "
              f"gesetzt: {wo}", flush=True)
    mu = np.nanmean(a, axis=0)
    sd = np.nanstd(a, axis=0)
    sd[sd < 1e-6] = 1.0
    z = (a - mu) / sd
    # Nach der Standardisierung ist 0 genau der Spaltenmittelwert - der
    # neutralste Ersatz fuer einen fehlenden Einzelwert.
    return torch.from_numpy(np.nan_to_num(z, nan=0.0).astype(np.float32))


def zielform_anwenden(kopf: torch.Tensor, mag10: torch.Tensor, form: str,
                      guard: tuple[float, float]) -> torch.Tensor:
    """Kopfausgabe -> Windgeschwindigkeit in m/s.

    EINE Stelle fuer die Rueckrechnung. Der Guard (Vorgabe [0, 40] m/s) ist
    derselbe wie im Produktivstand des forecasting_framework
    (utils/era5_imputation.py) und gilt bei ALLEN Zielformen - auch bei
    `absolut`, wo das Modell theoretisch schon nichtnegativ ausgeben koennte.
    """
    if form == "absolut":
        v = kopf
    elif form == "residual":
        v = mag10 + kopf
    elif form == "faktor":
        v = mag10 * kopf
    else:
        raise ValueError(f"unbekannte Zielform '{form}', erwartet "
                         f"{'/'.join(ZIELFORMEN)}")
    return v.clamp(guard[0], guard[1])


class FensterDatensatz(Dataset):
    """Ein Beispiel = ein Fenster einer Station mit kuenstlicher Luecke.

    Rueckgabe
    ---------
    x        (T, n_vars) float32, standardisiert
    y        (T, 1)      float32, Windgeschwindigkeit in m/s (unskaliert)
    maske    (T, 1)      bool, True = geht in Loss/Metrik ein
    rekon    (T, 1)      bool, sichtbare Stunden (Rekonstruktionsziel)
    station  ()          long
    L        ()          long, Laenge der kuenstlichen Luecke (Stunden)
    baselines (T, n_b)   float32, Vorhersagen der punktweisen Verfahren an
                         denselben Positionen (leer, wenn nicht angefordert)
    referenz (T, 1)      float32, rohes ERA5 `mag10` - die Skill-Referenz.
                         Eine EIGENE Groesse aus dem Stationsframe, nicht aus
                         einer angenommenen Spalte von x: bei Solar hat genau
                         dieser Kurzschluss einen erfundenen DHI-Skill von
                         85 % erzeugt (solar_bc/windows.py, _referenz_aus_frame).

    modus
    -----
    "train"  Luecke zufaellig platziert (Augmentierung: ein- wie beidseitiger
             Kontext), Ziel sind Stunden AUSSERHALB des Folds und ausserhalb
             des Testsets.
    "eval"   Luecke zentriert - die Einsatzsituation, in der man das Fenster
             um die bekannte Luecke legt. Ziel sind Stunden IM Fold, ohne
             Testset. Speist Early Stopping und die HPO-Zielgroesse.
    "test"   wie "eval", aber Ziel sind die TESTZELLEN. Wird einmal am Ende
             gerechnet, nie waehrend der Suche.
    "trainval" alles AUSSER dem Testset - Training und Validierung der
             Kreuzvalidierung zusammengelegt. Fuer das EINE Modell, dessen
             Guete anschliessend auf dem unabhaengigen Testset gemessen wird.
    "voll"   wie "trainval", aber MIT dem Testset: jede gemessene Stunde ist
             Ziel. Nur fuer das Modell, das anschliessend die echten Luecken
             fuellt - eine Kennzahl daraus waere auf Trainingsdaten gerechnet.
    """

    def __init__(self, cfg: dict, ids: list[str], fold: int, modus: str,
                 next_n_stations: int | None = None,
                 next_n_grid_points: int | None = None,
                 window_len: float | None = None, seed: int = 0,
                 feste_luecke: float | None = None,
                 max_fenster_pro_station: int | None = None,
                 era5_merkmale: list[str] | None = None,
                 era5_permutiert: bool = False,
                 baseline_dir: str | None = None,
                 baseline_namen: list[str] | None = None,
                 mit_richtung: bool = False):
        assert modus in ("train", "eval", "test", "trainval", "voll",
                         "impute")
        self.modus = modus
        self.fold = fold
        # Windrichtung als zusaetzliches Ziel UND als zusaetzliches Merkmal.
        # Vorgabe aus: mit False ist jeder Tensor bitgleich zu dem Stand, mit
        # dem HPO, Abschlusslauf und Imputation gerechnet wurden. Die Erweiterung
        # ist damit eine Variante, keine Aenderung am Bestand.
        self.mit_richtung = bool(mit_richtung)
        self.n_ziele = 3 if self.mit_richtung else 1
        self.seed = int(seed)
        self.cfg = cfg
        self.next_n_stations = (cfg["grid"]["next_n_stations"]
                                if next_n_stations is None else next_n_stations)
        # ERA5-Gitternachbarschaft, neu am 2026-09-01. Vorgabe 0 = aus, also
        # exakt das Verhalten, mit dem HPO und Abschlussmodelle gerechnet
        # wurden. Siehe wind_bc/gitter.py fuer die Bedeutung von k.
        self.next_n_grid_points = int(
            cfg["grid"].get("next_n_grid_points", 0)
            if next_n_grid_points is None else next_n_grid_points)
        gitter_merk = (gitter_merkmale(cfg) if self.next_n_grid_points > 0
                       else [])
        self.T = int(round(window_len if window_len is not None
                           else cfg["windows"]["window_len_hours"]))
        self.feste_luecke = feste_luecke
        self.p_nachbar_ausfall = float(cfg["gaps"].get("neighbour_cooccurrence", 0.0))
        era5_merkmale = list(era5_merkmale or cfg["features"]["era5"])
        nachbar_era5 = list(cfg["features"].get("nachbar_era5", []))
        n_folds = cfg["cv"]["n_folds"]

        max_span = int(round(min(cfg["gaps"]["max_mask_span_hours"], self.T)))
        self.laengen, self.p_laengen = lade_luecken_verteilung(
            os.path.join(cfg["_basis"], cfg["gaps"]["empirical_gap_csv"]),
            max_span)

        spalten_namen = [f"era5_{c}" for c in era5_merkmale]
        spalten_namen += ["zeit_sin_h", "zeit_cos_h", "zeit_sin_doy", "zeit_cos_doy"]

        self.stationen: list[str] = []
        self.X: list[np.ndarray] = []
        self.obs: list[np.ndarray] = []       # (n_t, 1)
        self.gueltig: list[np.ndarray] = []   # (n_t, 1)
        self.referenz: list[np.ndarray] = []  # (n_t, 1) rohes ERA5 mag10
        # (n_t, n_baselines) - Vorhersagen der punktweisen Verfahren als volle
        # Zeitreihe (wind/scripts/wp2_baseline_preds.py). Sie werden hier
        # MITGEFUEHRT, damit die Auswertung Modell und Baselines auf EXAKT
        # denselben Positionen rechnet. Der Vergleich zweier getrennt
        # erzeugter Tabellen waere keiner - die Positionsmengen sind
        # verschieden (zentrierte Fensterluecken gegen gekachelte Bloecke).
        self.baseline_namen = list(baseline_namen or [])
        self.baselines: list[np.ndarray] = []
        self.nachbar_x: list[np.ndarray] = []  # (n_t, len(nachbar_era5))
        # (n_t, k * len(gitter_era5)) - die eigene Gitternachbarschaft der
        # Station, nicht die eines Nachbarn. Anders als nachbar_x wird sie
        # NICHT ueber den Nachbarindex angesprochen.
        self.gitter_x: list[np.ndarray] = []
        self.fold_je_t: list[np.ndarray] = []
        self.test_je_t: list[np.ndarray] = []
        self.starts: list[tuple[int, int]] = []

        for sid in ids:
            pfad = os.path.join(cfg["paths"]["processed"], f"Station_{sid}.parquet")
            if not os.path.exists(pfad):
                continue
            df = pd.read_parquet(pfad)
            idx = df.index
            Xs = np.hstack([
                df[era5_merkmale].to_numpy(np.float32),
                _zeitmerkmale(idx, cfg["windows"]["timezone_offset_hours"]),
            ]).astype(np.float32)
            if era5_permutiert:
                # KONTROLLE, keine Augmentierung: die ERA5-Kanaele behalten
                # Randverteilung und Kanalzahl, verlieren aber die
                # Zeitzuordnung zur Messung. Der Unterschied zur unpermutierten
                # Variante ist der ERA5-Beitrag BEI KONSTANTER KAPAZITAET.
                rng_p = np.random.default_rng([self.seed, 0xE5A5, int(sid)])
                j = list(range(len(era5_merkmale)))
                Xs[:, j] = Xs[rng_p.permutation(len(Xs))][:, j]
            self.X.append(Xs)
            v = df[["y_valid"]].to_numpy(bool)
            if self.mit_richtung:
                # Eigene Gueltigkeit je Kanal: wd_obs fehlt an 0.05 % der
                # Stunden, an denen ws_obs dasteht (nachgemessen 2026-09-02).
                # Eine gemeinsame Maske wuerde dort entweder die
                # Geschwindigkeit mit verwerfen oder eine NaN-Richtung ins
                # Ziel nehmen.
                wd = df[ZIEL_RICHTUNG].to_numpy(np.float64)
                rad = np.deg2rad(wd)
                self.obs.append(np.column_stack([
                    df[ZIEL].to_numpy(np.float64), np.sin(rad), np.cos(rad),
                ]).astype(np.float32))
                # Schwachwind-Schwelle: unterhalb davon ist die gemessene
                # Richtung kaum bestimmt (Fahne pendelt) und als Ziel reines
                # Etikettenrauschen - dieselbe Logik wie die Calm-Regel der
                # faktor-Zielform (min_era5_mag, gleicher Vorgabewert). Gilt
                # fuer das EIGENE Ziel und, weil `gueltig` auch die
                # Nachbarkanaele speist, fuer die Nachbarrichtung als
                # Eingang. Bewertet wird dadurch ebenfalls nur ab der
                # Schwelle; die ab-2-m/s-Sicht in bewerte_richtung bleibt
                # als strengerer Schnitt daneben bestehen.
                schwelle_wd = float(cfg["target"].get("min_ws_richtung", 0.5))
                ws_roh = df[ZIEL].to_numpy(np.float64)
                wd_da = (v[:, 0] & np.isfinite(wd)
                         & (ws_roh >= schwelle_wd))
                self.gueltig.append(np.column_stack([v[:, 0], wd_da, wd_da]))
            else:
                self.obs.append(df[[ZIEL]].to_numpy(np.float32))
                self.gueltig.append(v)
            if self.mit_richtung:
                # Spalte 0 bleibt mag10 - daran haengen Zielform und Guard.
                # Spalte 1 und 2 sind die ERA5-Richtung, die im Bestand schon
                # als sin/cos vorliegt. Sie werden NICHT ins Modell gegeben
                # (das geschieht ueber die Merkmale), sondern nur mitgefuehrt,
                # damit die Auswertung die Baseline "rohes ERA5" auf EXAKT
                # denselben Positionen rechnen kann wie das Modell. Ohne das
                # waere die Richtungszahl eine Zahl ohne Vergleich.
                self.referenz.append(df[["mag10", "era5_dir_sin",
                                         "era5_dir_cos"]]
                                     .to_numpy(np.float32))
            else:
                self.referenz.append(df[["mag10"]].to_numpy(np.float32))
            self.nachbar_x.append(
                df[nachbar_era5].to_numpy(np.float32) if nachbar_era5
                else np.zeros((len(df), 0), np.float32))
            self.gitter_x.append(
                lade_gitter(cfg, sid, self.next_n_grid_points, gitter_merk,
                            idx))
            if self.baseline_namen:
                bp = os.path.join(baseline_dir, f"Station_{sid}.parquet")
                if not os.path.exists(bp):
                    raise FileNotFoundError(
                        f"Baseline-Vorhersagen fehlen fuer Station {sid} "
                        f"({bp}) - erst wind/scripts/wp2_baseline_preds.py "
                        "laufen lassen.")
                b = pd.read_parquet(bp)
                fehlt = [c for c in self.baseline_namen if c not in b.columns]
                if fehlt:
                    raise ValueError(
                        f"Station {sid}: Baselinespalten {fehlt} fehlen in "
                        f"{bp}. Vorhanden: {list(b.columns)}")
                self.baselines.append(
                    b.reindex(idx)[self.baseline_namen].to_numpy(np.float32))
            f, t = aufteilung(cfg, sid, idx)
            self.fold_je_t.append(f)
            self.test_je_t.append(t)
            self.stationen.append(sid)

        if not self.stationen:
            raise ValueError("keine Stationen geladen - wurde WP1 gebaut "
                             f"({cfg['paths']['processed']})?")

        # --- Nachbarstationen, geodaetisch ---------------------------------
        koord = stationskoordinaten(cfg, self.stationen)
        la, lo = koord.lat.to_numpy(), koord.lon.to_numpy()
        n = len(self.stationen)
        if self.next_n_stations >= n:
            raise ValueError(
                f"next_n_stations={self.next_n_stations}, aber nur {n} "
                "Stationen geladen - mehr Stationen oder weniger Nachbarn.")
        self.nachbarn, self.nachbar_dist = [], []
        for i in range(n):
            _, _, d = _GEOD.inv(np.full(n, lo[i]), np.full(n, la[i]), lo, la)
            d[i] = np.inf
            o = np.argsort(d)[:self.next_n_stations]
            self.nachbarn.append(o)
            self.nachbar_dist.append(d[o])

        # --- Fensterstarts --------------------------------------------------
        for si in range(n):
            g = self.gueltig[si][:, 0]
            moeglich = np.flatnonzero(
                np.convolve(g.astype(int), np.ones(self.T, int), "valid") > 0)
            if max_fenster_pro_station and len(moeglich) > max_fenster_pro_station:
                rng = np.random.default_rng([self.seed, si])
                moeglich = np.sort(rng.choice(moeglich, max_fenster_pro_station,
                                              replace=False))
            self.starts += [(si, int(t0)) for t0 in moeglich]
        if not self.starts:
            raise ValueError("keine brauchbaren Fenster gefunden")
        # NEU 2026-08-24: als numpy-Array statt Liste von Tupeln. Ohne Kappe
        # sind das 5.35 Mio. Fenster; als Python-Tupel waeren das ~342 MB
        # Objekte, und JEDER DataLoader-Worker fasst sie beim Indizieren an.
        # Fork ist copy-on-write, aber CPython schreibt beim Refcounting in
        # den Objektkopf - die Seiten werden also doch kopiert, einmal je
        # Worker. Mit 12 Workern waeren das ~4 GB fuer nichts. Als int32-Array
        # sind es 43 MB, die keiner anfasst.
        self.starts = np.asarray(self.starts, dtype=np.int32)

        # Ein einziges NaN in den Kovariaten macht den Loss NaN und damit nach
        # dem ersten Schritt alle Gewichte - der Lauf liefert dann stumm NaN,
        # ohne dass irgendwo ein Fehler auftaucht. Bei Solar genau so passiert.
        for si, sid in enumerate(self.stationen):
            n_nan = int(np.isnan(self.X[si]).sum())
            if n_nan:
                z = np.flatnonzero(np.isnan(self.X[si]).any(axis=1))
                raise ValueError(
                    f"Station {sid}: {n_nan} NaN in den Kovariaten, erste bei "
                    f"Index {z[0]} ({self.stationen[si]}). Bekannte Ursache: "
                    "der Met-Cache deckt den Zeitraum der Config nicht ab.")

        # Normierungsstatistiken IMMER in float64 akkumulieren, Ergebnis
        # zurueck auf float32. Die Eingangsarrays sind float32, und ohne
        # `dtype=np.float64` summiert numpy auch in float32.
        #
        # NACHGEMESSEN 2026-08-24 an zwei Hosts mit identischen Rohdaten:
        #     numpy 2.5.2 (L2)  nanmean(nachbar_x) = 3.762651
        #     numpy 2.2.6 (WS)  nanmean(nachbar_x) = 3.7626505
        #     beide in float64  nanmean            = 3.76265099
        # Die Summationsreihenfolge (SIMD-Blockung) unterscheidet sich
        # zwischen numpy-Versionen; in float32 schlaegt das aufs letzte Bit
        # durch, in float64 nicht. Der Unterschied ist mit ~1e-7 relativ
        # winzig - aber er wandert ueber die Normierung in JEDE Modelleingabe,
        # und damit waeren zwei Hosts, die dieselbe Konfiguration rechnen,
        # nicht mehr bitgleich. Fuer eine HPO ueber drei Rechner mit
        # verschiedenen numpy-Versionen ist das die Voraussetzung dafuer, dass
        # Trials ueberhaupt vergleichbar sind.
        #
        # Nebenbei ist es schlicht genauer: 212 000 float32-Werte in float32
        # aufzusummieren verliert Stellen.
        alle = np.concatenate(self.X, axis=0)
        self.mu = alle.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.sd = alle.std(axis=0, dtype=np.float64).astype(np.float32)
        self.sd[self.sd < 1e-6] = 1.0
        o = np.concatenate(self.obs, axis=0).astype(np.float64)
        # NUR die Geschwindigkeit wird normiert. Sinus und Kosinus liegen von
        # sich aus in [-1, 1] und sind bereits um null zentriert; sie zu
        # standardisieren wuerde die Laenge des Richtungsvektors verzerren -
        # und genau die traegt die Information, wie gut die Richtung bestimmt
        # ist. mu=0, sd=1 laesst sie unveraendert durch.
        self.obs_mu = np.zeros(o.shape[1], np.float32)
        self.obs_sd = np.ones(o.shape[1], np.float32)
        self.obs_mu[0] = np.nanmean(o[:, 0])
        self.obs_sd[0] = max(float(np.nanstd(o[:, 0])), 1e-6)
        if nachbar_era5:
            nx = np.concatenate(self.nachbar_x, axis=0).astype(np.float64)
            self.nb_mu = np.nanmean(nx, 0).astype(np.float32)
            self.nb_sd = np.nanstd(nx, 0).astype(np.float32)
            self.nb_sd[self.nb_sd < 1e-6] = 1.0
        else:
            self.nb_mu = self.nb_sd = np.zeros(0, np.float32)
        # Eigene Normierung fuer die Gitterkanaele - aus demselben Grund wie
        # bei nachbar_x in float64 gemittelt: die Summationsreihenfolge
        # unterscheidet sich zwischen numpy-Versionen, und in float32 schlaegt
        # das aufs letzte Bit durch. Drei Hosts muessen bitgleich rechnen.
        if self.next_n_grid_points > 0:
            gx = np.concatenate(self.gitter_x, axis=0).astype(np.float64)
            self.git_mu = np.nanmean(gx, 0).astype(np.float32)
            self.git_sd = np.nanstd(gx, 0).astype(np.float32)
            self.git_sd[self.git_sd < 1e-6] = 1.0
        else:
            self.git_mu = self.git_sd = np.zeros(0, np.float32)

        # Kanaele, die __getitem__ anhaengt: eigener Messkanal (Wert +
        # sichtbar), je Nachbar (Wert, verfuegbar, + dessen ERA5-Merkmale).
        # Namen werden GEFUEHRT, damit spaeter niemand Positionen raet - genau
        # die Fragilitaet, die bei Solar zu falschen Zahlen gefuehrt hat.
        if self.mit_richtung:
            # Reihenfolge folgt dem hstack in __getitem__: erst alle Werte,
            # dann alle Sichtbarkeitsfahnen.
            spalten_namen += ["eigen_ws_wert", "eigen_wd_sin_wert",
                              "eigen_wd_cos_wert", "eigen_ws_sichtbar",
                              "eigen_wd_sin_sichtbar", "eigen_wd_cos_sichtbar"]
        else:
            spalten_namen += ["eigen_ws_wert", "eigen_ws_sichtbar"]
        # Gitterkanaele VOR den Nachbarstationen: sie hangen an der Station
        # selbst, nicht an einem Nachbarn, und gehoeren damit neben den
        # eigenen Messkanal. Die Reihenfolge ist nur eine Konvention - aber
        # sie steht in spalten_namen und wird nirgends geraten.
        spalten_namen += spaltennamen(self.next_n_grid_points, gitter_merk)
        for j in range(self.next_n_stations):
            spalten_namen += [f"nachbar{j}_wert", f"nachbar{j}_verfuegbar"]
            if self.mit_richtung:
                # Die GEMESSENE Richtung des Nachbarn, gleich kodiert wie die
                # eigene. Sie ist der Grund, warum Nachbarstationen fuer die
                # Richtung ueberhaupt etwas beitragen koennen: ein Frontdurchgang
                # dreht den Wind regional, und die Nachbarn sehen ihn zuerst.
                spalten_namen += [f"nachbar{j}_wd_sin", f"nachbar{j}_wd_cos"]
            spalten_namen += [f"nachbar{j}_era5_{c}" for c in nachbar_era5]
        self.spalten_namen = spalten_namen
        self.n_era5 = len(era5_merkmale)
        self.n_nachbar_era5 = len(nachbar_era5)
        self.n_gitter = self.next_n_grid_points * len(gitter_merk)
        self.n_vars = len(spalten_namen)

        # --- Masken-Augmentierung ueber die Epochen -------------------------
        # NEU 2026-08-24 (HPO v2). Bis v1 war die Luecke allein an den
        # Fensterindex gebunden: dasselbe Fenster bekam in JEDER Epoche
        # dieselbe Luecke an derselben Stelle. Fuer die Bewertung ist das
        # zwingend richtig - sonst misst jede Variante auf anderen Positionen.
        # Im TRAINING kostet es die einzige Augmentierung, die diese Aufgabe
        # ueberhaupt hergibt: bei 600 Fenstern je Station sieht das Modell
        # sonst 30 Epochen lang exakt dieselben ~920k Zielstunden mit
        # denselben Lueckenraendern (wind/docs/hpo_bewertung.md 4).
        #
        # Wirkt NUR bei modus == "train"; "eval" und "test" bleiben bitgleich
        # zu v1, damit die HPO-Zielgroesse und alle Ablationszahlen
        # vergleichbar bleiben.
        #
        # Als geteilter Tensor, NICHT als int: bei persistent_workers=True
        # forkt der DataLoader den Datensatz einmal und sieht spaetere
        # Zuweisungen im Elternprozess nie. share_memory_() ist die einzige
        # Variante, die ohne Neustart der Worker je Epoche auskommt.
        self.epoche = torch.zeros(1, dtype=torch.long).share_memory_()

    def setze_epoche(self, ep: int) -> None:
        """Vor jeder Trainingsepoche aufrufen. Ohne den Aufruf verhaelt sich
        der Datensatz exakt wie in v1 (Epoche bleibt 0)."""
        self.epoche[0] = int(ep)

    def __len__(self):
        return len(self.starts)

    def _luecke(self, rng):
        L = (int(self.feste_luecke) if self.feste_luecke is not None
             else int(rng.choice(self.laengen, p=self.p_laengen)))
        L = min(L, self.T)
        # MITTIG bei eval UND test. Bis zum 2026-09-01 stand hier nur
        # "eval"; `test` fiel damit in den Zufallszweig, obwohl die
        # Modus-Beschreibung oben sagt "wie eval, aber Ziel sind die
        # Testzellen". Folgen, beide am 2026-09-01 nachgewiesen:
        #
        #   1. Die Testkennzahl wurde auf ZUFAELLIG platzierten Luecken
        #      gerechnet, die Validierungskennzahl auf mittigen. Der
        #      Unterschied ist klein (0.6177 gegen 0.6157 im Abschlusslauf),
        #      aber es waren nicht dieselben Bedingungen.
        #   2. Die gekachelte Reihenausgabe in final_wind_tft.py rechnet die
        #      Blockgrenzen aus a = (T - L) // 2. Bei zufaelligem a kachelt
        #      nichts: in test_L6.parquet waren 1.87 von 2.40 Mio. Zeilen
        #      Doppelungen, und `pos_in_luecke` war dort bedeutungslos.
        # luecke_lage (2026-09-24): Vorgabe "mitte" ist das bisherige
        # Verhalten, bitgleich. "rand" legt die Luecke ans Fensterende, der
        # Kontext liegt dann NUR davor - der einseitige Extremfall, mit dem
        # die Rueckfrage des Koautors beantwortet wird, ob die Platzierung
        # die Ergebnisse beeinflusst. Nur ueber getattr gelesen, damit kein
        # Aufrufer und kein Pickle-Stand angefasst werden muss.
        if self.modus in ("eval", "test"):
            lage = getattr(self, "luecke_lage", "mitte")
            a = (self.T - L) if lage == "rand" else (self.T - L) // 2
        else:
            a = int(rng.integers(0, self.T - L + 1))
        luecke = np.zeros(self.T, bool)
        luecke[a:a + L] = True
        return luecke, L

    def __getitem__(self, i):
        si, t0 = int(self.starts[i, 0]), int(self.starts[i, 1])
        sl = slice(t0, t0 + self.T)
        # Zufall AM INDEX: gleiches Fenster -> gleiche Luecke, unabhaengig von
        # Zugriffsreihenfolge und DataLoader-Prozess. Sonst misst jede
        # Ablationsvariante auf anderen Positionen.
        #
        # Im TRAINING kommt die Epoche als dritter Schluessel dazu (siehe
        # setze_epoche): dasselbe Fenster liefert dann je Epoche eine andere
        # Luecke. Die Bewertung bleibt bewusst zweischluessig - dort waere
        # Augmentierung ein Messfehler, kein Gewinn.
        rng = np.random.default_rng(
            [self.seed, i, int(self.epoche[0])] if self.modus == "train"
            else [self.seed, i])

        x = (self.X[si][sl] - self.mu) / self.sd
        obs = self.obs[si][sl]
        gueltig = self.gueltig[si][sl]
        fold = self.fold_je_t[si][sl]
        ist_test = self.test_je_t[si][sl]
        if self.modus == "impute":
            # ECHTE Luecke statt gewuerfelter: Ziel ist genau, was fehlt.
            #
            # JE KANAL, seit 2026-09-03. Bis dahin stand hier
            # `luecke = ~gueltig[:, 0]`, also allein der
            # Geschwindigkeitskanal. Eine fehlende RICHTUNG bei vorhandener
            # Geschwindigkeit war damit keine Luecke, die Zielmaske feuerte
            # dort nie, und die Stunde blieb ungefuellt - 277 Stunden an 49
            # Stationen, nachgewiesen am Bestand vom 2026-09-03. Der Fehler
            # war unsichtbar, solange nur die Geschwindigkeit gefuellt wurde.
            luecke = (~gueltig).any(axis=1)
            L = int(luecke.sum())
            # `sichtbar` bleibt KANALWEISE an der Verfuegbarkeit haengen und
            # nicht an `luecke`. Sonst nimmt eine fehlende Richtung dem
            # Modell die im selben Schritt vorhandene Geschwindigkeit als
            # Kontext weg - es wuerde sich seine beste Eingabe selbst
            # verdecken.
            sichtbar = gueltig & np.isfinite(obs)
        else:
            luecke, L = self._luecke(rng)
            sichtbar = (~luecke)[:, None] & np.isfinite(obs)
        kanal = np.where(sichtbar, (obs - self.obs_mu) / self.obs_sd, 0.0)
        spalten = [x, kanal.astype(np.float32), sichtbar.astype(np.float32)]

        # Gitterzellen der Station. KEINE Verfuegbarkeitsspalte und keine
        # Ausfallsimulation: ERA5 liegt lueckenlos vor, das ist der ganze
        # Grund fuer dieses Projekt. Nachbarstationen brauchen sie, Zellen
        # nicht.
        if self.n_gitter:
            spalten.append(((self.gitter_x[si][sl] - self.git_mu)
                            / self.git_sd).astype(np.float32))

        for nb in self.nachbarn[si]:
            n_obs = self.obs[nb][sl, 0]
            n_da = np.isfinite(n_obs) & self.gueltig[nb][sl, 0]
            # Optionale Simulation gleichzeitiger Ausfaelle, NUR im Training.
            # In der Bewertung waere sie falsch - dort soll die Verfuegbarkeit
            # die sein, die im Einsatz vorliegt.
            if (self.modus == "train" and self.p_nachbar_ausfall > 0
                    and rng.random() < self.p_nachbar_ausfall):
                n_da = n_da & ~luecke
            spalten.append(np.where(n_da, (n_obs - self.obs_mu[0])
                                    / self.obs_sd[0], 0.0)[:, None].astype(np.float32))
            spalten.append(n_da[:, None].astype(np.float32))
            if self.mit_richtung:
                # Eigene Verfuegbarkeit: die Richtung des Nachbarn kann fehlen,
                # wo seine Geschwindigkeit dasteht. Wo sie fehlt, steht 0 - das
                # ist derselbe Wert wie fuer "kein Beitrag", und die Fahne
                # nachbar{j}_verfuegbar sagt dem Modell, dass hier nichts steht.
                nd = self.gueltig[nb][sl, 1] & np.isfinite(self.obs[nb][sl, 1])
                spalten.append(np.where(nd[:, None], self.obs[nb][sl, 1:3],
                                        0.0).astype(np.float32))
            if self.n_nachbar_era5:
                spalten.append(((self.nachbar_x[nb][sl] - self.nb_mu)
                                / self.nb_sd).astype(np.float32))
        x = np.hstack(spalten).astype(np.float32)

        # Ziel: maskiert, gueltig, Messwert vorhanden, und im richtigen Topf.
        # Der Topf haengt an der ZIELSTUNDE, nicht am Fenster - dasselbe
        # Fenster liegt in allen Datensaetzen, verschieden ist nur die Maske.
        #
        #   test   Testzellen, nie im Training und nie in der Validierung
        #   eval   Falte k, ohne Testzellen  -> Early Stopping, HPO-Zielgroesse
        #   train  alles uebrige, ohne Testzellen
        #
        # `ist_test` wird bei train UND eval abgezogen. Wuerde man es nur bei
        # einem tun, saessen die Testzellen still im anderen.
        im_fold = (fold == self.fold)[:, None]
        t = ist_test[:, None]
        if self.modus == "test":
            gehoert = t
        elif self.modus == "eval":
            gehoert = im_fold & ~t
        elif self.modus == "trainval":
            # ALLES AUSSER DEM TESTSET. Fuer das eine Modell, dessen Guete
            # auf dem unabhaengigen Testset gemessen wird: Training und
            # Validierung der Kreuzvalidierung zusammengelegt, das Testset
            # bleibt unberuehrt.
            #
            # Unterschied zu "voll": dort ist auch das Testset drin, weil es
            # danach nichts mehr zu messen gibt (Produktionsmodell).
            # Unterschied zu "train": dort fehlt zusaetzlich die eigene
            # Falte, weil sie als Validierung gebraucht wird.
            gehoert = ~t
        elif self.modus == "impute":
            # Kein Topf, keine Falte: Ziel ist JEDE Fehlstunde im Fenster.
            # Die uebliche Bedingung `np.isfinite(obs)` unten faellt hier
            # weg - sie waere genau verkehrt herum, denn gefuellt wird ja,
            # wo NICHTS gemessen wurde.
            gehoert = np.ones_like(t)
        elif self.modus == "voll":
            # ALLE gemessenen Stunden sind Ziel - keine Falte, kein Testset
            # ausgenommen. Nur fuer das Abschlussmodell, das die ECHTEN
            # Luecken fuellt (wind/scripts/impute_wind.py): dort gibt es
            # nichts mehr zu validieren, die Guete steht aus der
            # Kreuzvalidierung fest, und jede zurueckgehaltene Stunde waere
            # verschenkte Information.
            #
            # WER DAMIT EINE KENNZAHL RECHNET, RECHNET AUF TRAININGSDATEN.
            # Deshalb faellt in diesem Modus auch das Early Stopping weg;
            # die Epochenzahl kommt aus dem kreuzvalidierten Lauf.
            gehoert = np.ones_like(t)
        else:
            gehoert = ~im_fold & ~t
        if self.modus == "impute":
            # Ohne `luecke`-Faktor: jedes Fenster meldet JEDE fehlende
            # Groesse, die es ueberdeckt. Der Faktor stammte aus der Zeit der
            # gewuerfelten Luecke und schnitt hier nur Ziele weg.
            maske = ~gueltig
        else:
            maske = luecke[:, None] & gueltig & np.isfinite(obs) & gehoert
        rekon = sichtbar & gueltig & gehoert

        return (torch.from_numpy(x),
                torch.from_numpy(np.nan_to_num(obs, nan=0.0)),
                torch.from_numpy(maske),
                torch.from_numpy(rekon),
                torch.tensor(si, dtype=torch.long),
                torch.tensor(L, dtype=torch.long),
                torch.from_numpy(self.referenz[si][sl].copy()),
                torch.from_numpy(
                    self.baselines[si][sl].copy() if self.baseline_namen
                    else np.zeros((self.T, 0), np.float32)))
