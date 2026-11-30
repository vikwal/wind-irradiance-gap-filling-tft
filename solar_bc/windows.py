"""Fenster mit kuenstlichen Luecken - Datensatz fuer TFTImputer.

Aufbau eines Beispiels:

    |<---- Kontext ---->|<-- Luecke L -->|<---- Kontext ---->|
    Messung sichtbar      Messung maskiert  Messung sichtbar
    ERA5 ueberall sichtbar (Reanalyse hat keine Luecken)
    Nachbarstationen: ihre ECHTE Verfuegbarkeit

Die Fensterlaenge T ist fest (Batching), die Lueckenlaenge L wird je Beispiel
aus der EMPIRISCHEN Verteilung gezogen (data/gap_length_distribution.csv).
Nachgemessen deckt T=48 bei je 12 h Kontext 76.4 % der echten inneren Luecken
ab; groessere Fenster kaufen nur Luecken von 25-72 h dazu, wo der Messkontext
ohnehin wertlos ist (Experiment 2: bei L=24 traegt er exakt nichts mehr).

Vier Dinge, die hier bewusst so und nicht anders sind:

1. **Zufall pro Fensterindex**, nicht pro Datensatz. Vorher hing der
   Zufallsgenerator am Objekt; bei shuffle und mehreren DataLoader-Prozessen
   bekam dasselbe Fenster bei jedem Zugriff eine andere Luecke, und jede
   Ablationsvariante mass auf anderen Positionen (Jaccard 0.43 bei L=1).

2. **Folds ueber (Station, Tag) der ZIELSTUNDEN** (solar_bc/folds.py), nicht
   ueber die Zeit. Kontext darf aus jedem Fold kommen - im Betrieb hat man die
   Nachbarstunden ja auch. Der frueher benutzte Monatssplit widersprach der
   Projektvorgabe und machte zugleich correct_and_smooth unbrauchbar.

3. **Nachbarstationen mit echter Verfuegbarkeit.** Nachgemessen faellt der
   naechste Nachbar in 30.6 % der Faelle mit aus, wenn die Zielstation fehlt -
   dreifach ueber der Grundrate von 10.2 %. Wer die Nachbarn immer sichtbar
   laesst, ueberschaetzt ihren Nutzen systematisch. Deshalb zusaetzlich zur
   echten Luecke ein Ausfall waehrend der kuenstlichen Luecke mit der
   gemessenen Rate (gaps.neighbour_cooccurrence). Das ist eine NAEHERUNG: die
   echte gemeinsame Ausfallstruktur wird nicht konditional nachgebildet.
   Messung: r(ghi_obs) zwischen Stationen betraegt 0.92 bei 25-50 km und faellt
   bis 150 km nur auf 0.86 - eine echte Messung 60 km entfernt ist damit so
   informativ wie ein ERA5-Gitterpunkt derselben Distanz, traegt aber
   Sub-Grid-Information, die ERA5 grundsaetzlich fehlt.

4. **Zwei Zielgroessen** (GHI und DHI) in einem Modell. DHI ist der eigentliche
   Hebel (Baseline R2 0.641 gegen 0.846) und physikalisch an GHI gekoppelt.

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

from .config import resolution, steps_per_hour
from .data import auf_raster, cams_auf_raster
from .folds import aufteilung
from .grid import MIT_ECKEN, VERFAHREN, select_neighbourhood

_GEOD = Geod(ellps="WGS84")

NACHBAR_FEATURES = ["ghi", "bhi", "ghi_clear", "cloud_total", "cloud_low",
                    "cloud_mid", "cloud_high", "water_vapour"]

# CAMS-Spalten aus dem verarbeiteten Stationsframe (solar_bc.data.
# build_station_frame haengt sie mit Praefix cams_ an, bereits auf dem
# Zielraster - hier nur zu lesen, docs/auftrag_windows_30min.md Aufgabe B3).
# cams_reliability ist der VERFUEGBARKEITSKANAL (Anteil verlaesslicher
# Rohdaten im Intervall, 0..1) - keine Strahlungsgroesse. ANDERS als die
# uebrigen Merkmale bleibt er ROH, 0 bis 1, NICHT ueber self.mu/self.sd
# standardisiert (Entscheidung docs/auftrag_runde2.md Abschnitt 0.2 - der
# urspruengliche Auftrag war hier widerspruechlich formuliert). Genau wie die
# anderen Verfuegbarkeitskanaele im Datensatz (das `sichtbar`-Flag des
# Messkanals, das Nachbar-Flag) ist eine 0/1-nahe Groesse mit eigener,
# unmittelbarer Bedeutung - eine z-Standardisierung wuerde diese zerstoeren.
CAMS_FEATURES = ["cams_ghi", "cams_bhi", "cams_dhi", "cams_bni",
                 "cams_ghi_clear", "cams_bhi_clear", "cams_dhi_clear",
                 "cams_bni_clear", "cams_toa", "cams_reliability"]

# Nachgemessen ueber 8 Stationen und die 22 naechsten Gitterpunkte
# (Raumstreuung relativ zur Zeitstreuung / Korrelation naechster gegen
# entferntesten Punkt):
#     ghi_clear      0.9 %  r=0.9999   <- ueber die Nachbarschaft redundant
#     water_vapour  13.3 %  r=0.9834   <- Grenzfall
#     k_c           22.2 %  r=0.9103   <- traegt raeumliche Information
#     cloud_*    19-26 %    r=0.86-0.90
# ghi/bhi roh sehen mit r=0.97-0.99 redundant aus, das ist aber ein Artefakt
# des gemeinsamen Tagesgangs.
NUR_NAECHSTER_STANDARD: list[str] = []


def _referenz_aus_frame(df: pd.DataFrame, quelle: str) -> np.ndarray:
    """Referenz je Station als (T, 2): [GHI, DHI] - eine EIGENE, explizit
    gefuehrte Groesse aus dem verarbeiteten Stationsframe, unabhaengig von der
    Merkmalsmatrix X (docs/auftrag_windows_30min.md Aufgabe B4).

    Diese Referenz geht NUR in die Metrik (Skill-Score), nie in den Verlust.

    Bis 2026-08-17 leitete windows.py die Referenz stattdessen aus Spalte 0/1
    von X ab (ghi/bhi des naechsten Gitterpunkts). Das war doppelt zerbrechlich:
    es hing an der Spaltenreihenfolge von X, UND es haengte ERA5-GHI auf beide
    Zielkanaele, wodurch die DHI-Vorhersage gegen die GLOBALstrahlung verglichen
    wurde - rmse_era5 227 statt 58.6 W/m2, ein erfundener DHI-Skill von 85 %
    statt der tatsaechlichen 30-45 %. Mit quellen="cams" gibt es die
    X-Spalten 0/1 ausserdem gar nicht mehr zwangslaeufig in dieser Reihenfolge.
    Deshalb jetzt: fester Zugriff auf benannte Spalten des Stationsframes,
    unabhaengig davon, was in X liegt oder welche Reihenfolge X hat.
    """
    if quelle == "cams":
        ghi = df["cams_ghi"].to_numpy(np.float32)
        dhi = df["cams_dhi"].to_numpy(np.float32)
        return np.stack([ghi, dhi], axis=1).astype(np.float32)
    if quelle == "era5":
        ghi = df["ghi"].to_numpy(np.float32)
        bhi = df["bhi"].to_numpy(np.float32)
        return np.stack([ghi, np.maximum(ghi - bhi, 0.0)],
                        axis=1).astype(np.float32)
    raise ValueError(f"unbekannte referenz '{quelle}', erwartet 'era5'/'cams'")

ZIELE = ["ghi_obs", "dhi_obs"]
GUELTIG = ["y_valid_ghi", "y_valid_dhi"]


def _zeitmerkmale(idx: pd.DatetimeIndex, offset_h: int) -> np.ndarray:
    """Stunde und Tag des Jahres als Sinus/Kosinus. Festes CET wie in era5_bc -
    Sommerzeit wuerde den festen 24-h-Tag zerreissen."""
    lokal = idx + pd.Timedelta(hours=offset_h)
    h = lokal.hour.to_numpy() + lokal.minute.to_numpy() / 60.0
    d = lokal.dayofyear.to_numpy()
    return np.stack([
        np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
        np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25),
    ], axis=1).astype(np.float32)


def lade_luecken_verteilung(pfad: str, spalte: str, max_span: int):
    """Laengen (in SCHRITTEN, nicht zwingend Stunden) und Wahrscheinlichkeiten,
    auf max_span GEKLIPPT.

    `spalte` waehlt die Laengenspalte der CSV: "laenge_h" fuer die stuendliche
    Datei (dort ist 1 Schritt = 1 Stunde, siehe FensterDatensatz.__init__),
    "laenge_schritte" fuer die auf 30 Minuten neu gemessene Datei
    (docs/auftrag_windows_30min.md Aufgabe A - eine Umrechnung waere falsch,
    weil ein halbstuendiger Ausfall bei stuendlicher Mittelung nie eine Luecke
    erzeugte und die Bloeckezahl sich damit echt aendert, nicht nur die Skala).

    Gewichtet nach ANZAHL DER BLOECKE, nicht nach Schritten: eine 1-Schritt-
    Luecke und eine 72-Schritt-Luecke sind je ein Imputationsereignis. Nach
    Schritten gewichtet wuerden die wenigen sehr langen Bloecke das Training
    dominieren, obwohl sie einen verschwindenden Anteil der Faelle stellen.

    ABWEICHUNG ZUR VORLAGE (2026-08-18): frueher stand hier
    ``d = d[d["laenge_h"] <= max_span]``, also ein FILTER. Bloecke laenger als
    max_span wurden ersatzlos verworfen statt gekuerzt. Bei window_len 48
    (max_span 46) fielen damit 189 der 1043 Bloecke weg -- 18.1 % der Faelle
    und rund 78 % aller Ausfallstunden. Das Modell sah nie ein Fenster mit
    weniger als 2 sichtbaren Stunden.

    Beim Einsatz wird eine lange Luecke aber gekachelt: ein 48-h-Fenster wird
    ueber die Luecke geschoben, die inneren Fenster sind VOLLSTAENDIG maskiert.
    Informationslos sind sie nicht -- ERA5 und die 8 Nachbarstationen bleiben
    da (Nachbarkontext nachgemessen konstant 42.4 h, unabhaengig von L). Der
    eigene Messkanal trug bei L=46 ohnehin nur noch 2.0 sichtbare Stunden bei,
    davon 1.0 Tagstunde.

    Geklippt statt gefiltert traineren alle Fensterlaengen auf DENSELBEN 1043
    Bloecken. Bei window_len 48 werden 10.2 % der Ziehungen voll maskiert.

    Gewichtet wird weiterhin nach Blockanzahl, nicht nach Kachelanzahl
    ceil(L/T). Kachelgewichtung waere naeher an der Einsatzverteilung, holt
    aber die Schwanzdominanz zurueck: 27.5 % aller 1792 Kacheln entfallen auf
    drei Bloecke (0.3 % der Faelle). Siehe docs/validierung.md.
    """
    d = pd.read_csv(pfad)
    g = (d.assign(L=d[spalte].clip(upper=max_span))
          .groupby("L", as_index=True)["anzahl"].sum())
    p = g.to_numpy(float)
    return g.index.to_numpy(int), p / p.sum()


def lueckendatei(cfg: dict) -> tuple[str, str]:
    """Pfad und Laengenspalte der empirischen Luecken-CSV, aufloesungsabhaengig.

    EINE Stelle fuer diese Fallunterscheidung. Vor Runde 2 stand dieselbe
    Logik dreifach da (hier, scripts/hpo_tft.py, scripts/exp_tft_ablation.py)
    - genau die Sorte Duplikat, die der Review in docs/auftrag_runde2.md R1
    als Anlass fuer den Skalenfehler R2 benannt hat. Aufrufer, die die
    Verteilung fuer sich selbst festzurren wollen (siehe
    `bewertung_vereinheitlichen`), benutzen dieselbe Funktion.
    """
    basis = cfg["_basis"]
    sph = steps_per_hour(cfg)
    if sph == 1:
        return os.path.join(basis, cfg["gaps"]["empirical_gap_csv"]), "laenge_h"
    if resolution(cfg) == "30min" and "empirical_gap_csv_30min" in cfg["gaps"]:
        return (os.path.join(basis, cfg["gaps"]["empirical_gap_csv_30min"]),
                "laenge_schritte")
    raise ValueError(
        f"keine empirische Luecken-CSV fuer resolution {resolution(cfg)} "
        "konfiguriert (gaps.empirical_gap_csv_30min in config.yaml)")


def bewertung_vereinheitlichen(cfg: dict, ds: "FensterDatensatz",
                               max_span_stunden: float) -> "FensterDatensatz":
    """Setzt ds.laengen/ds.p_laengen auf eine von window_len UNABHAENGIGE
    Lueckenverteilung fuer die Bewertung (HPO/Ablation). `max_span_stunden`
    ist wie ueberall im Projekt in STUNDEN gemeint; die Umrechnung in Schritte
    passiert hier, nicht beim Aufrufer (docs/auftrag_runde2.md Abschnitt 0.1).

    Grund: window_len ist teils eine Suchdimension, laengere Fenster liessen
    sonst laengere Luecken zu und das Trainings-/Pruning-Signal waere
    zwischen Trials nicht vergleichbar (siehe scripts/hpo_tft.py Modulkopf).
    """
    pfad, spalte = lueckendatei(cfg)
    max_span_schritte = int(round(
        min(max_span_stunden, ds.fenster_stunden) * ds.schritte_pro_stunde))
    ds.laengen, ds.p_laengen = lade_luecken_verteilung(
        pfad, spalte, max_span_schritte)
    return ds


QUELLEN_WERTE = ("era5", "cams", "beide")


def quellen_aus_config(cfg: dict) -> str:
    """Quellenwahl aus config.yaml (features.quellen), EINE Stelle fuer das
    Lesen UND das Pruefen (docs/auftrag_tft_quellen.md Aufgabe A).

    Bis 2026-08-19 war `quellen` nur Konstruktorargument von
    FensterDatensatz, und alle vier Aufrufer setzten "beide" hart. Damit war
    die Quellenwahl nicht ohne Codeaenderung umstellbar - und genau sie ist
    die Achse der Ablation.

    ZWEI Dinge scheitern hier absichtlich laut statt still zurueckzufallen:

    * ein ungueltiger WERT (Auflage des Auftrags),
    * ein FEHLENDER Schluessel.

    Der zweite Fall folgt der Entscheidung aus docs/auftrag_runde2.md R2, mit
    der schon die alten Schluessel ohne `_hours`-Suffix ersatzlos entfernt
    wurden: ein KeyError an einer nicht umgestellten Stelle ist das
    gewuenschte Verhalten. Ein Rueckfall auf "beide" wuerde eine
    nicht-umgestellte Config still weiterlaufen lassen und damit genau die
    Fehlerklasse erzeugen, die in diesem Projekt dreimal zu falschen Zahlen
    gefuehrt hat (einmal zu einem erfundenen DHI-Skill von 85 %).
    """
    if "features" not in cfg or "quellen" not in cfg.get("features", {}):
        raise KeyError(
            "features.quellen fehlt in der Config. Der Schluessel ist seit "
            "docs/auftrag_tft_quellen.md Aufgabe A Pflicht und hat bewusst "
            "KEINE Vorgabe - erlaubt sind "
            f"{'/'.join(QUELLEN_WERTE)}.")
    q = cfg["features"]["quellen"]
    if q not in QUELLEN_WERTE:
        raise ValueError(
            f"features.quellen '{q}' ist ungueltig, erwartet "
            f"{'/'.join(QUELLEN_WERTE)}.")
    return str(q)


def eval_strata_stunden(cfg: dict) -> list[float]:
    """Bewertungsschichten in STUNDEN aus config.yaml (gaps.eval_strata_hours),
    EINE Stelle statt hartcodierter Listen in scripts/hpo_tft.py,
    scripts/exp_tft_ablation.py, scripts/exp_gnn.py (docs/auftrag_runde3.md
    A6 - der Schluessel existierte, wurde aber von niemandem gelesen)."""
    return [float(x) for x in cfg["gaps"]["eval_strata_hours"]]


def station_ids(cfg: dict) -> list[str]:
    return [re.search(r"Station_(\d+)", p).group(1) for p in
            sorted(glob.glob(os.path.join(cfg["paths"]["processed"],
                                          "Station_*.parquet")))]


def _stationskoordinaten(cfg: dict, ids: list[str]) -> pd.DataFrame:
    st = pd.read_csv(cfg["paths"]["stations_list"])
    st["Stations_id"] = st["Stations_id"].astype(str).str.zfill(5)
    st = st.drop_duplicates(subset=["Stations_id"]).set_index("Stations_id")
    return pd.DataFrame({"station_id": ids,
                         "lat": [float(st.loc[s, "geoBreite"]) for s in ids],
                         "lon": [float(st.loc[s, "geoLaenge"]) for s in ids]})


class FensterDatensatz(Dataset):
    """Ein Beispiel = ein Fenster einer Station mit kuenstlicher Luecke.

    Gibt zurueck:
        x       (T, n_vars)  float32, standardisiert
        y       (T, 2)       float32, GHI und DHI in W/m2 (unskaliert)
        maske   (T, 2)       bool, True = geht in Loss/Metrik ein
        rekon   (T, 2)       bool, sichtbare Stunden (Rekonstruktionsziel)
        station ()           long
        L       ()           long, Laenge der kuenstlichen Luecke (SCHRITTE)
        referenz_cams (T, 2) float32, [GHI, DHI] aus CAMS
        referenz_era5 (T, 2) float32, [GHI, DHI] aus rohem ERA5 (ghi,
                             max(ghi-bhi, 0)), beide aus dem verarbeiteten
                             Stationsframe, unabhaengig von der
                             Merkmalsmatrix X - siehe _referenz_aus_frame.
                             BEIDE liegen immer vor (docs/auftrag_runde2.md
                             Abschnitt 0.3: CAMS ist die Messlatte fuers
                             Abstract, ERA5 die Anbindung an die bisherigen
                             Experimente - keine waehlbare Einzelreferenz
                             mehr). Bis 2026-08-18 hiess das Feld "era5" im
                             Rueckgabetupel, obwohl standardmaessig CAMS
                             darin stand; das war irrefuehrend.

    nur_nachbar_ids (Konstruktorargument, Vorgabe None):
        Stationen, die geladen werden, um NACHBARKANAELE zu liefern, aber
        selbst KEIN Bewertungsziel sind: sie bekommen keine Fenster in
        `starts`, keine Merkmalsmatrix und gehen nicht in mu/sd ein.

        Anlass ist der CAMS-Ringversuch: seine 8 Stationen sind bewusst weit
        auseinander gewaehlt, damit sich die Ringe nicht ueberlappen - unter
        ihnen allein liegt der naechste Nachbar bei 170 bis 442 km und traegt
        nichts. Unter allen 94 Messstationen sind es 28 bis 104 km. Ohne
        diesen Mechanismus haette der Ringversuch den Nachbarblock faktisch
        abgeschaltet und damit gemessen, was der Ring OHNE Nachbarn bringt -
        eine Zahl, die im Produktivaufbau nicht gilt.

    nachbar_cams (Konstruktorargument, Vorgabe False):
        Haengt je Nachbarstation zusaetzlich deren CAMS-Werte (cams_ghi,
        cams_dhi) an x an - die KOSTENLOSE Variante des Ringversuchs: CAMS
        liegt an allen 203 Stationspunkten bereits vor, der naechste Nachbar
        ist im Median 45.6 km entfernt.

        Anders als der Messkanal der Nachbarn braucht das KEINEN
        Verfuegbarkeitskanal: CAMS ist an der Nachbarstation auch dann da,
        wenn dort nicht gemessen wurde. Genau darin liegt der mutmassliche
        Nutzen.

        Standardisiert ueber eigene mu/sd, gebildet nur ueber die
        ZIELstationen - wie alle uebrigen Statistiken des Datensatzes.

    cams_ring (Konstruktorargument, Vorgabe None):
        Dict mit den Schluesseln `dir` (Verzeichnis mit Punkt_XXXX.parquet),
        `punkte` (Pfad zur ringpunkte.csv), optional `radien` (Liste der zu
        benutzenden Radien in km, None = alle) und `features` (CAMS-Spalten
        je Ringpunkt, Vorgabe ghi und dhi).

        Haengt je Ringpunkt die genannten Spalten an x an. Verlangt den Ring
        fuer JEDE Zielstation und scheitert sonst laut - ein Datensatz, in
        dem die Haelfte der Stationen Nullkanaele haette, waere kein
        Vergleich, sondern eine stille Fehlerquelle.

    era5_permutiert (Konstruktorargument, Vorgabe False):
        Kontrollvariante fuer die Quellen-Ablation: die ERA5-Kanaele bleiben
        in x, verlieren aber durch eine Permutation der Zeitachse (je Station,
        deterministisch) ihre Zuordnung zur Messung. Kanalzahl und
        Parameterzahl sind damit identisch zu quellen="beide", die
        ERA5-Information ist es nicht. Nur sinnvoll mit quellen "era5" oder
        "beide"; mit "cams" scheitert der Aufruf.

    quellen (Konstruktorargument, "era5" | "cams" | "beide", Vorgabe None):
        Vorgabe None heisst "aus config.yaml lesen" (features.quellen, siehe
        quellen_aus_config); ein explizit uebergebener Wert gewinnt ueber die
        Config. Bis 2026-08-19 war die Vorgabe "beide" und alle vier Aufrufer
        setzten sie zusaetzlich hart - die Quellenwahl war damit nicht ohne
        Codeaenderung umstellbar (docs/auftrag_tft_quellen.md Aufgabe A).
        Der Wert steuert, welche Merkmalsgruppen in x landen - die Achse fuer die
        spaetere Ablation (docs/auftrag_windows_30min.md Aufgabe B3). Betrifft
        NUR x, nicht referenz_cams/referenz_era5 - die liegen unabhaengig
        davon immer beide vor. Deshalb verlangt AUCH quellen="era5" einen
        Stationsframe mit CAMS-Spalten (referenz_cams ist Pflicht, nicht
        abschaltbar, docs/auftrag_runde2.md Abschnitt 0.3) - das ist gewollt,
        nicht ein uebersehener Nebeneffekt (docs/auftrag_runde3.md A8).

    window_len (Konstruktorargument, Aufruf in STUNDEN):
        Die Umrechnung in Schritte (config.steps_per_hour) passiert INNERHALB
        dieser Klasse, nicht beim Aufrufer (docs/auftrag_runde2.md Abschnitt
        0.1 - Korrektur gegenueber der ersten Fassung dieses Umbaus, wo genau
        das vier Aufrufer stillschweigend auf der halben Fensterlaenge hat
        rechnen lassen). Dasselbe gilt fuer `feste_luecke`: als Attribut
        gesetzt (ds.feste_luecke = 24) erwartet es STUNDEN und rechnet ueber
        eine Property intern in Schritte um.

    modus:
        "train" - Luecke zufaellig platziert (Augmentierung: das Modell sieht
                  ein- wie beidseitigen Kontext), Ziel sind Stunden AUSSERHALB
                  des angegebenen Folds
        "eval"  - Luecke zentriert. Das ist die Einsatzsituation: im Betrieb
                  kennt man die Lueckenlage und legt das Fenster darum, es gibt
                  also genau eine Inferenz je Luecke und nichts zu kombinieren.
                  Ziel sind Stunden IM Fold, OHNE Testzellen.
        "test"  - wie "eval", aber Ziel sind die TESTZELLEN. Nie im Training,
                  nie in der Validierung, nie in der HPO gesehen.
        "trainval" - alles ausser dem Testset. Fuer das eine Modell, dessen
                  Guete auf dem Testset gemessen wird.
        "voll"  - ALLE gemessenen Stunden sind Ziel, auch die Testzellen. Nur
                  fuer das Abschlussmodell, das die echten Luecken fuellt.
                  WER DAMIT EINE KENNZAHL RECHNET, RECHNET AUF TRAININGSDATEN.
        "impute" - kein Topf, keine Falte: Ziel ist jede FEHLstunde. Die
                  Bedingung np.isfinite(obs) faellt weg, denn gefuellt wird
                  genau dort, wo nichts gemessen wurde.

    Die vier letzten sind am 2026-09-03 von der Windseite uebernommen worden
    (wind_bc/windows.py, dort seit 2026-08-21). Ohne Testset in der Config
    ist `ist_test` ueberall False; "eval" und "train" verhalten sich dann
    bitgleich zu vorher.
    """

    def __init__(self, cfg: dict, ids: list[str], fold: int, modus: str,
                 k: int = 4, next_n_stations: int = 0, window_len: float = 48,
                 seed: int = 0, feste_luecke: float | None = None,
                 max_fenster_pro_station: int | None = None,
                 nur_naechster: list[str] | None = None, mit_kc: bool = False,
                 quellen: str | None = None, era5_permutiert: bool = False,
                 nur_nachbar_ids: list[str] | None = None,
                 cams_ring: dict | None = None, nachbar_cams: bool = False,
                 grid_selection: str | None = None):
        assert modus in ("train", "eval", "test", "trainval", "voll",
                         "impute")
        # Reihenfolge der Gitterpunkte. None = Config-Schluessel, wie bei
        # `quellen`; ein expliziter Wert gewinnt, damit die Ablation je
        # Variante umschalten kann. Siehe solar_bc/grid.py fuer die Bedeutung.
        grid_selection = (cfg["grid"].get("grid_selection", "bilinear_corners")
                          if grid_selection is None else grid_selection)
        if grid_selection not in VERFAHREN:
            raise ValueError(
                f"unbekanntes grid_selection '{grid_selection}', erwartet "
                f"{'/'.join(VERFAHREN)}")
        # Der alte Schluessel ist ersetzt, nicht umbenannt: er steuerte nur die
        # Auswahl, grid_selection steuert Auswahl und Reihenfolge. Eine Config,
        # die ihn noch fuehrt, meint etwas, das der Code nicht mehr kennt -
        # also Abbruch mit Anleitung statt stillem Ignorieren.
        if "force_bilinear_corners" in cfg["grid"]:
            raise ValueError(
                "config: grid.force_bilinear_corners ist durch "
                "grid.grid_selection ersetzt. true -> 'bilinear_corners', "
                "false -> 'distance'; die feste Himmelsrichtungsordnung heisst "
                "'geometry'.")
        self.grid_selection = grid_selection
        # Ehrlich benennen, statt still nichts zu tun: unter vier Punkten ist
        # kein Quadrat ausgewaehlt, und eine Himmelsrichtungsordnung gibt es
        # nicht. Der Aufrufer soll das im Protokoll sehen.
        # "wirksam" heisst: unterscheidet sich ueberhaupt von 'distance'.
        self.grid_selection_wirksam = bool(grid_selection in MIT_ECKEN and k >= 4)
        # `nur_naechster` gibt dem ERSTEN Gitterpunkt einen groesseren
        # Merkmalssatz als den uebrigen. Mit ordnung="geometry" waere das die
        # NW-Ecke statt der naechsten - der Vergleich zweier Ordnungen maesse
        # dann zwei Dinge auf einmal, und die Spaltennamen (die den vollen
        # Satz an Position 0 fuehren) beschrieben etwas anderes als der
        # Inhalt. Die Kombination ist nicht definiert, also wird sie
        # abgewiesen statt still falsch gerechnet.
        if (grid_selection == "geometry"
                and (nur_naechster or NUR_NAECHSTER_STANDARD)):
            raise ValueError(
                "grid_selection='geometry' und nur_naechster schliessen "
                f"einander aus (nur_naechster={nur_naechster or NUR_NAECHSTER_STANDARD}). "
                "Mit fester Himmelsrichtungsordnung bekaeme die NW-Ecke den "
                "groesseren Merkmalssatz statt der naechsten Zelle.")
        # None = "nimm den Config-Schluessel". Ein explizit uebergebener Wert
        # gewinnt ueber die Config (Auflage docs/auftrag_tft_quellen.md
        # Aufgabe A) - so kann die Ablation je Variante umschalten, ohne dass
        # der Normalfall die Quellenwahl noch hart setzen muss.
        quellen = quellen_aus_config(cfg) if quellen is None else quellen
        if quellen not in QUELLEN_WERTE:
            raise ValueError(
                f"unbekannte quellen '{quellen}', erwartet "
                f"{'/'.join(QUELLEN_WERTE)}")
        if mit_kc and quellen == "cams":
            raise ValueError(
                "mit_kc leitet sich aus dem ERA5-Gitter ab (ghi/ghi_clear/bhi "
                "des naechsten Punktes), aber quellen='cams' laedt keine "
                "ERA5-Gittermerkmale - Widerspruch im Aufruf.")
        if era5_permutiert and quellen == "cams":
            raise ValueError(
                "era5_permutiert zerstoert die Zeitzuordnung der "
                "ERA5-Gittermerkmale, aber quellen='cams' laedt gar keine - "
                "Widerspruch im Aufruf.")
        nur_nachbar_ids = [str(x) for x in (nur_nachbar_ids or [])]
        ziel_ids = [x for x in ids if x not in set(nur_nachbar_ids)]
        if not ziel_ids:
            raise ValueError("keine Zielstationen uebrig")
        # Reihenfolge: erst Ziele, dann reine Nachbarn. Die Nachbarsuche
        # laeuft ueber ALLE geladenen, die Fensterbildung nur ueber die
        # ersten len(ziel_ids).
        ids = ziel_ids + [x for x in nur_nachbar_ids if x not in set(ziel_ids)]
        self.n_ziele = len(ziel_ids)
        self.modus = modus
        self.fold = fold
        self.seed = int(seed)
        self.next_n_stations = next_n_stations
        self.quellen = quellen
        self.era5_permutiert = bool(era5_permutiert)
        self.nachbar_cams = bool(nachbar_cams)
        # fuer GraphFensterDatensatz, das die Fensterauswahl anders macht
        self.max_fenster = max_fenster_pro_station
        nur_naechster = list(nur_naechster or NUR_NAECHSTER_STANDARD)

        basis = cfg["_basis"]
        n_folds = cfg["cv"]["n_folds"]
        # ALLE Dauern kommen in STUNDEN herein, die Umrechnung in Schritte
        # gehoert HIERHIN, nicht zu den Aufrufern (docs/auftrag_runde2.md
        # Abschnitt 0.1 - Korrektur nach Review-Befund R2: die erste Fassung
        # verteilte die Umrechnung auf die Aufrufer, keiner von ihnen hat sie
        # tatsaechlich gemacht, jeder 30-Minuten-Lauf mass still auf der
        # halben Fensterlaenge).
        self.schritte_pro_stunde = steps_per_hour(cfg)
        self.fenster_stunden = float(window_len)
        self.T = int(round(window_len * self.schritte_pro_stunde))
        # feste_luecke ueber die Property unten - dieselbe Umrechnung gilt
        # sinngemaess fuer sie (siehe Klassendoc).
        self.feste_luecke = feste_luecke
        self.p_nachbar_ausfall = float(
            cfg["gaps"].get("neighbour_cooccurrence", 0.28))
        koord = _stationskoordinaten(cfg, ids).set_index("station_id")

        mit_era5 = quellen in ("era5", "beide")
        mit_cams = quellen in ("cams", "beide")

        ring_je_station, ring_spalten = {}, []
        if cams_ring:
            rp = pd.read_csv(cams_ring["punkte"],
                             dtype={"punkt_id": str, "station_id": str})
            radien = cams_ring.get("radien")
            if radien is not None:
                rp = rp[rp.radius_km.isin([float(r) for r in radien])]
            # azimute (2026-09-24): None = alle vier, sonst eine Teilmenge von
            # {N, O, S, W}. Gebraucht fuer die Frage, ob VIER Punkte je Radius
            # noetig sind oder ob weniger reichen - im Bestand war nur die
            # Radienzahl regelbar. Das `muster` unten wird aus dem gefilterten
            # rp gebildet, die Vollstaendigkeitspruefung und die Spaltennamen
            # ziehen also automatisch mit.
            azimute = cams_ring.get("azimute")
            if azimute is not None:
                rp = rp[rp.azimut.isin([str(a) for a in azimute])]
            ring_features = list(cams_ring.get("features", ["ghi", "dhi"]))
            # Reihenfolge der Ringpunkte EINMAL festlegen und fuer jede
            # Station gleich anwenden - sonst stuende an derselben
            # Spaltenposition je Station ein anderer Azimut.
            muster = (rp[["radius_km", "azimut"]].drop_duplicates()
                      .sort_values(["radius_km", "azimut"]))
            for sid in ziel_ids:
                teil = rp[rp.station_id == sid].set_index(["radius_km", "azimut"])
                fehlt = [k for k in muster.itertuples(index=False)
                         if (k.radius_km, k.azimut) not in teil.index]
                if fehlt:
                    raise ValueError(
                        f"Station {sid}: Ringpunkte fehlen fuer {fehlt}. "
                        "cams_ring verlangt den vollen Ring an JEDER "
                        "Zielstation.")
                ring_je_station[sid] = [
                    (k.radius_km, k.azimut,
                     str(teil.loc[(k.radius_km, k.azimut), "punkt_id"]))
                    for k in muster.itertuples(index=False)]
            ring_spalten = [f"camsring_{r:g}{a}_{f}"
                            for r, a in muster.itertuples(index=False)
                            for f in ring_features]

        if mit_era5:
            grid = pd.read_csv(os.path.join(cfg["grid"]["cache"], "grid_index.csv"))

        # window_len statt window_len - 2: eine vollstaendig maskierte Sequenz
        # ist ein gueltiger Fall (Inneres einer gekachelten langen Luecke), kein
        # Randfall. _luecke klippt ohnehin mit min(L, T); die Verlustterme sind
        # fuer leeres rekon bzw. leere maske abgesichert.
        #
        # Die Verteilung selbst ist AUFLOESUNGSABHAENGIG (Aufgabe A): bei 1h
        # ist ein Schritt eine Stunde, die alte Datei (Spalte laenge_h) gilt
        # unveraendert. Bei 30min gilt NICHT laenge_h * steps_per_hour - die
        # Verteilung wurde auf dem Halbstundenraster neu gemessen (Spalte
        # laenge_schritte), weil ein halbstuendiger Ausfall bei stuendlicher
        # Mittelung nie als Luecke sichtbar war.
        #
        # KEIN Rueckfall mehr auf den alten Schluessel gaps.max_mask_span
        # (Entscheidung docs/auftrag_runde2.md R2): ein KeyError an einer noch
        # nicht umgestellten Stelle ist das gewuenschte Verhalten - laut
        # scheitern statt still auf der falschen Skala rechnen.
        max_span_hours = cfg["gaps"]["max_mask_span_hours"]
        max_span_steps = int(round(max_span_hours * self.schritte_pro_stunde))
        gap_pfad, gap_spalte = lueckendatei(cfg)
        self.laengen, self.p_laengen = lade_luecken_verteilung(
            gap_pfad, gap_spalte, min(max_span_steps, self.T))

        zellen: dict[int, pd.DataFrame] = {}

        def zelle(gid):
            if gid not in zellen:
                r = grid.loc[grid.grid_id == gid].iloc[0]
                zellen[gid] = pd.read_parquet(
                    os.path.join(cfg["grid"]["cache"], r["datei"]),
                    columns=NACHBAR_FEATURES)
            return zellen[gid]

        # Spaltennamen parallel zu `teile` - fuer zwei Zwecke: (1) die
        # cams_reliability-Sonderbehandlung unten (nicht standardisieren),
        # (2) damit jede kuenftige Sonderbehandlung ueber den NAMEN statt
        # eine POSITION geht (R3: "kein positionaler Zugriff auf X mehr").
        # Haengt nur an quellen/k/nur_naechster/mit_kc, nicht an der Station -
        # einmal vor der Schleife gebaut.
        ueberall = [c for c in NACHBAR_FEATURES if c not in nur_naechster]
        spalten_namen: list[str] = []
        if mit_era5:
            for n_g in range(k):
                cols = NACHBAR_FEATURES if n_g == 0 else ueberall
                spalten_namen += [f"era5_{c}_nn{n_g}" for c in cols]
                if mit_kc:
                    spalten_namen += [f"era5_kc_gh_gc_nn{n_g}",
                                      f"era5_kc_bh_gh_nn{n_g}"]
        spalten_namen += ["zeit_sin_h", "zeit_cos_h", "zeit_sin_doy", "zeit_cos_doy"]
        if mit_cams:
            spalten_namen += list(CAMS_FEATURES)
        spalten_namen += ring_spalten
        self.spalten_namen = spalten_namen
        # Ueber den NAMEN, nicht ueber eine angenommene Position (R3). Wird
        # nur von era5_permutiert gebraucht; hier gebaut, weil spalten_namen
        # an dieser Stelle noch genau den X-Block beschreibt (die von
        # __getitem__ angehaengten Kanaele kommen erst am Ende dazu).
        era5_spalten = [j for j, nm in enumerate(spalten_namen)
                        if nm.startswith("era5_")]
        if era5_permutiert and not era5_spalten:
            raise ValueError(
                "era5_permutiert gesetzt, aber kein einziger era5_-Kanal in "
                "der Merkmalsmatrix - der Aufruf haette keine Wirkung.")

        self.stationen: list[str] = []
        self.X: list[np.ndarray] = []
        self.obs: list[np.ndarray] = []          # (n_t, 2)
        self.gueltig: list[np.ndarray] = []      # (n_t, 2)
        self.fold_je_t: list[np.ndarray] = []
        self.test_je_t: list[np.ndarray] = []
        # Nur fuer modus="impute" gebraucht: `gueltig` enthaelt die Tagmaske
        # bereits, aber UND-verknuepft mit "Messung vorhanden". Zum Fuellen
        # braucht es die Tagmaske allein - sonst waere jede Nachtstunde eine
        # zu fuellende Luecke.
        self.tag_je_t: list[np.ndarray] = []
        # (n_t, 2) je Station, [GHI, DHI], siehe _referenz_aus_frame. BEIDE
        # immer gefuehrt (docs/auftrag_runde2.md Abschnitt 0.3), unabhaengig
        # von `quellen`.
        # (n_t, 2) je geladener Station - auch fuer reine Nachbarstationen,
        # denn genau die sollen sie liefern.
        self.nachbar_cams_werte: list[np.ndarray] = []
        self.referenz_cams: list[np.ndarray] = []
        self.referenz_era5: list[np.ndarray] = []
        self.starts: list[tuple[int, int]] = []

        for sid in ids:
            pfad = os.path.join(cfg["paths"]["processed"],
                                f"Station_{sid}.parquet")
            if not os.path.exists(pfad):
                continue
            df = pd.read_parquet(pfad)
            idx = df.index
            teile = []

            if mit_era5:
                # Gittercache ist STUENDLICH (docs/auftrag_windows_30min.md
                # Aufgabe B2); auf das Zielraster mit derselben Semantik wie
                # data.py umgesetzt (Intervallmittel wiederholen, Momentanwerte
                # interpolieren) - dieselbe Funktion, keine zweite Variante.
                gids, _ = select_neighbourhood(
                    grid, float(koord.loc[sid, "lat"]), float(koord.loc[sid, "lon"]),
                    k, verfahren=grid_selection)
                for n_g, g in enumerate(gids):
                    z = auf_raster(zelle(int(g)), idx)
                    teile.append(z[NACHBAR_FEATURES if n_g == 0 else ueberall]
                                 .to_numpy(np.float32))
                    if mit_kc:
                        gh = z["ghi"].to_numpy(np.float32)
                        gc = z["ghi_clear"].to_numpy(np.float32)
                        bh = z["bhi"].to_numpy(np.float32)
                        # Epsilon im Nenner statt NaN: nachts ist der Nenner 0,
                        # und ein NaN dort wuerde jedes Fenster vergiften, das
                        # die Nacht streift (offener Punkt F3 aus dem Review).
                        teile.append(np.stack([gh / np.maximum(gc, 1.0),
                                               bh / np.maximum(gh, 1.0)], axis=1))

            teile.append(_zeitmerkmale(
                idx, cfg["windows"]["timezone_offset_hours"]))

            if mit_cams:
                # CAMS liegt bereits auf dem Zielraster im Stationsframe
                # (solar_bc.data.build_station_frame) - nur zu lesen, keine
                # eigene Aggregation noetig (Aufgabe B3).
                fehlend = [c for c in CAMS_FEATURES if c not in df.columns]
                if fehlend:
                    raise ValueError(
                        f"Station {sid}: quellen enthaelt 'cams', aber "
                        f"CAMS-Spalten fehlen im Stationsframe: {fehlend}. "
                        "Wurde der Frame mit CAMS-Anbindung gebaut "
                        "(paths.cams in config.yaml, solar_bc.data.build_station_frame)?")
                teile.append(df[CAMS_FEATURES].to_numpy(np.float32))

            if cams_ring and sid in ring_je_station:
                for _, _, pid in ring_je_station[sid]:
                    pfad_r = os.path.join(cams_ring["dir"], f"Punkt_{pid}.parquet")
                    if not os.path.exists(pfad_r):
                        raise ValueError(
                            f"Station {sid}: Ringpunkt {pid} fehlt ({pfad_r})")
                    # DIESELBE Rasterumsetzung wie der Stationspunkt
                    # (solar_bc.data.cams_auf_raster), keine zweite Abschrift.
                    rd = cams_auf_raster(pd.read_parquet(pfad_r), cfg).reindex(idx)
                    teile.append(rd[ring_features].to_numpy(np.float32))

            Xs = np.hstack(teile).astype(np.float32)
            if era5_permutiert:
                # KONTROLLE fuer die Quellen-Ablation, keine Augmentierung:
                # die ERA5-Kanaele bleiben mit unveraenderter Randverteilung
                # und unveraenderter Kanalzahl stehen, verlieren aber ihre
                # Zeitzuordnung zur Messung. Eine Variante mit permutiertem
                # ERA5 hat damit exakt dieselbe Eingangsbreite und exakt
                # dieselbe Parameterzahl wie quellen="beide", traegt aber
                # keine ERA5-INFORMATION - der Unterschied zwischen beiden
                # ist der marginale ERA5-Beitrag bei konstanter Kapazitaet.
                # Ohne diese Zeile misst "beide gegen nur_cams" zugleich die
                # Quellenwahl UND einen Groessenunterschied (56 gegen 14
                # Kanaele bei k=4/nst=3).
                #
                # Dieselbe Kontrolle hat in docs/auftrag_runde4.md Abschnitt 0
                # den Kennlinien-Befund abgesichert (permutiertes ERA5 brachte
                # dort exakt null).
                #
                # Permutiert wird die GANZE Stationsreihe, nicht innerhalb des
                # Fensters: sonst blieben Tagesgang und Jahreszeit erhalten
                # und die Kontrolle waere zu schwach. Deterministisch je
                # Station (Seed + Stations-ID), damit alle Falten, Epochen
                # und DataLoader-Prozesse dieselbe Permutation sehen.
                rng_p = np.random.default_rng([self.seed, 0xE5A5, int(sid)])
                Xs[:, era5_spalten] = Xs[rng_p.permutation(len(Xs))][
                    :, era5_spalten]
            self.X.append(Xs)
            self.obs.append(df[ZIELE].to_numpy(np.float32))
            self.gueltig.append(df[GUELTIG].to_numpy(bool))
            f_t, t_t = aufteilung(cfg, sid, idx)
            self.fold_je_t.append(f_t)
            self.test_je_t.append(t_t)
            if "day_mask" not in df.columns:
                raise ValueError(
                    f"Station {sid}: day_mask fehlt im Stationsframe. "
                    "Sie wird in solar_bc/data.py gesetzt und von modus="
                    "'impute' gebraucht.")
            self.tag_je_t.append(df["day_mask"].to_numpy(bool))
            # referenz_cams braucht cams_ghi/cams_dhi UNABHAENGIG von quellen -
            # der Skill wird gegen beide Referenzen berichtet, nicht nur gegen
            # die, die gerade in x liegt (docs/auftrag_runde2.md Abschnitt 0.3).
            if not set(("cams_ghi", "cams_dhi")).issubset(df.columns):
                raise ValueError(
                    f"Station {sid}: cams_ghi/cams_dhi fehlen im Stationsframe, "
                    "aber referenz_cams ist Pflicht (nicht abschaltbar). "
                    "Wurde der Frame mit CAMS-Anbindung gebaut "
                    "(paths.cams in config.yaml, solar_bc.data.build_station_frame)?")
            self.nachbar_cams_werte.append(
                df[["cams_ghi", "cams_dhi"]].to_numpy(np.float32)
                if nachbar_cams else np.zeros((len(df), 2), np.float32))
            self.referenz_cams.append(_referenz_aus_frame(df, "cams"))
            self.referenz_era5.append(_referenz_aus_frame(df, "era5"))
            self.stationen.append(sid)

        if not self.stationen:
            raise ValueError("keine Stationen geladen")

        # --- Nachbarstationen -------------------------------------------------
        if next_n_stations > 0:
            la = np.array([koord.loc[s, "lat"] for s in self.stationen])
            lo = np.array([koord.loc[s, "lon"] for s in self.stationen])
            n = len(self.stationen)
            if next_n_stations >= n:
                raise ValueError(
                    f"next_n_stations={next_n_stations}, aber nur {n} Stationen "
                    f"geladen - waehle mehr Stationen oder weniger Nachbarn.")
            self.nachbarn = []
            for i in range(n):
                _, _, d = _GEOD.inv(np.full(n, lo[i]), np.full(n, la[i]), lo, la)
                d[i] = np.inf
                self.nachbarn.append(np.argsort(d)[:next_n_stations])
        else:
            self.nachbarn = [np.array([], dtype=int) for _ in self.stationen]

        # Nur ZIELstationen bekommen Fenster. Reine Nachbarstationen liefern
        # ausschliesslich self.obs fuer den Nachbarblock.
        for si in range(self.n_ziele):
            g = self.gueltig[si].any(axis=1)
            moeglich = np.flatnonzero(
                np.convolve(g.astype(int), np.ones(self.T, int), "valid") > 0)
            if max_fenster_pro_station and len(moeglich) > max_fenster_pro_station:
                rng = np.random.default_rng([self.seed, si])
                moeglich = np.sort(rng.choice(moeglich, max_fenster_pro_station,
                                              replace=False))
            self.starts += [(si, int(t0)) for t0 in moeglich]

        # Als numpy-Array statt Liste von Tupeln - uebernommen aus
        # wind_bc/windows.py (dort seit 2026-08-24). Bei 1500 Fenstern je
        # Station faellt es nicht auf; ohne Kappe sind es 5.0 Mio., und als
        # Python-Tupel waeren das ~320 MB Objekte, die JEDER DataLoader-Worker
        # beim Indizieren anfasst. Fork ist copy-on-write, aber CPython
        # schreibt beim Refcounting in den Objektkopf - die Seiten werden also
        # doch kopiert, einmal je Worker. Als int32-Array sind es 40 MB, die
        # keiner anfasst.
        #
        # __getitem__ entpackt weiterhin `si, t0 = self.starts[i]`; bei einem
        # (n, 2)-Array liefert das zwei numpy-Skalare, die int() vertragen.
        self.starts = np.asarray(self.starts, dtype=np.int32)
        if len(self.starts) == 0:
            raise ValueError("keine brauchbaren Fenster gefunden")

        # Ein einziges NaN in den Kovariaten macht den Loss NaN und damit nach
        # dem ersten Schritt alle Gewichte - die Laeufe liefern dann stumm
        # durchgehend NaN, ohne dass irgendwo ein Fehler auftaucht. Genau so
        # passiert (der Zeitindex lief 23 h ueber den Gittercache hinaus).
        for si, sid in enumerate(self.stationen[:self.n_ziele]):
            n_nan = int(np.isnan(self.X[si]).sum())
            if n_nan:
                z = np.flatnonzero(np.isnan(self.X[si]).any(axis=1))
                raise ValueError(
                    f"Station {sid}: {n_nan} NaN in den Kovariaten, "
                    f"{len(z)} Schritte, erste bei Index {z[0]}. Zwei bekannte "
                    "Ursachen: (1) der Gittercache deckt den Zeitraum der "
                    "Stationsdateien nicht ab, (2) bei quellen 'cams'/'beide' "
                    "liegt fuer diesen Schritt KEIN 15-min-CAMS-Wert vor - "
                    "load_cams() liefert dann NaN (docs/auftrag_runde3.md A2: "
                    "ueber alle 203 CAMS-Stationen 1.46 % der Halbstunden "
                    "betroffen, aber NICHT als einzelne fehlende "
                    "Teilintervalle - es sind 8 vollstaendige "
                    "Jahresausfaelle (je ~17520 Halbstunden = 365 Tage) auf "
                    "8 Stationen OHNE eigene Messwerte, keine Luecken auf "
                    "Zielstationen).")

        alle = np.concatenate(self.X[:self.n_ziele], axis=0)
        self.mu = np.nanmean(alle, axis=0)
        self.sd = np.nanstd(alle, axis=0)
        self.sd[self.sd < 1e-6] = 1.0
        if "cams_reliability" in self.spalten_namen:
            # ROH lassen, 0 bis 1 (docs/auftrag_runde2.md Abschnitt 0.2) -
            # ueber den NAMEN gefunden, nicht ueber eine angenommene Position
            # (R3). mu=0/sd=1 macht (x-mu)/sd unten zur Identitaet fuer genau
            # diese eine Spalte.
            j = self.spalten_namen.index("cams_reliability")
            self.mu[j] = 0.0
            self.sd[j] = 1.0
        if nachbar_cams:
            nc = np.concatenate(self.nachbar_cams_werte[:self.n_ziele], axis=0)
            self.ncams_mu = np.nanmean(nc, axis=0)
            self.ncams_sd = np.nanstd(nc, axis=0)
            self.ncams_sd[self.ncams_sd < 1e-6] = 1.0
        o = np.concatenate(self.obs[:self.n_ziele], axis=0)
        self.obs_mu = np.nanmean(o, axis=0)
        self.obs_sd = np.nanstd(o, axis=0)
        self.obs_sd[self.obs_sd < 1e-6] = 1.0
        # + 2 Kanaele je Zielgroesse (Wert + Maske) + 2 je Nachbarstation
        self.n_vars = (self.X[0].shape[1] + 2 * len(ZIELE)
                       + 2 * next_n_stations
                       + (2 * next_n_stations if nachbar_cams else 0))

        # spalten_namen deckt bis hierhin nur den X-Block ab. __getitem__
        # haengt danach den eigenen Messkanal (Wert+Sichtbar je Zielgroesse)
        # und je Nachbarstation (Wert, Verfuegbarkeit) an, in GENAU dieser
        # Reihenfolge - siehe dort. Ohne diese Erweiterung muessten Aufrufer
        # (baselines.py, exp_tft_ablation.py) die Offsets selbst annehmen,
        # dieselbe Fragilitaetsklasse wie der behobene Referenzfehler
        # (docs/auftrag_runde3.md A5). ziel_kurz statt ZIELE ("ghi_obs" ->
        # "ghi"), damit die Namen zu den uebrigen Konventionen passen
        # (NACHBAR_FEATURES, CAMS_FEATURES).
        ziel_kurz = [z.removesuffix("_obs") for z in ZIELE]
        eigen_namen = ([f"eigen_{z}_wert" for z in ziel_kurz]
                       + [f"eigen_{z}_sichtbar" for z in ziel_kurz])
        nachbar_namen = []
        for j in range(next_n_stations):
            nachbar_namen += [f"nachbar{j}_wert", f"nachbar{j}_verfuegbar"]
            if nachbar_cams:
                nachbar_namen += [f"nachbar{j}_cams_ghi", f"nachbar{j}_cams_dhi"]
        self.spalten_namen = self.spalten_namen + eigen_namen + nachbar_namen
        assert len(self.spalten_namen) == self.n_vars, (
            f"spalten_namen ({len(self.spalten_namen)}) deckt nicht die "
            f"volle Breite von x ({self.n_vars}) ab")

    def __len__(self):
        return len(self.starts)

    @property
    def feste_luecke(self):
        """In STUNDEN, wie beim Konstruktorargument window_len - siehe
        Klassendoc. `ds.feste_luecke = 24` funktioniert unabhaengig von
        resolution identisch."""
        return self._feste_luecke_stunden

    @feste_luecke.setter
    def feste_luecke(self, wert):
        self._feste_luecke_stunden = wert
        self._feste_luecke_schritte = (
            None if wert is None
            else int(round(wert * self.schritte_pro_stunde)))

    def _luecke(self, rng):
        L = (self._feste_luecke_schritte
             if self._feste_luecke_schritte is not None
             else int(rng.choice(self.laengen, p=self.p_laengen)))
        L = min(L, self.T)
        # "test" wird wie "eval" ZENTRIERT: die Testzahl soll unter genau
        # demselben Protokoll entstehen wie die Validierungszahl, sonst
        # unterscheiden sich beide zusaetzlich durch die Lueckenlage und der
        # Vergleich misst zwei Dinge auf einmal. Ebenso in wind_bc/windows.py.
        # luecke_lage (2026-09-24): Vorgabe "mitte" ist das bisherige
        # Verhalten, bitgleich. "rand" legt die Luecke ans Fensterende, der
        # Kontext liegt dann NUR davor - der einseitige Extremfall, mit dem
        # die Rueckfrage des Koautors beantwortet wird, ob die Platzierung
        # die Ergebnisse beeinflusst. Nur ueber getattr gelesen, damit kein
        # Aufrufer und kein Pickle-Stand angefasst werden muss.
        # Gleichlautend in wind_bc/windows.py auf l1 - das Projekt ist KEIN
        # Git-Repo, beide Seiten werden von Hand gleich gehalten.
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
        # Zugriffsreihenfolge und DataLoader-Prozess.
        rng = np.random.default_rng([self.seed, i])

        x = (self.X[si][sl] - self.mu) / self.sd
        obs = self.obs[si][sl]
        gueltig = self.gueltig[si][sl]
        fold = self.fold_je_t[si][sl]
        ist_test = self.test_je_t[si][sl]
        ist_tag = self.tag_je_t[si][sl]
        if self.modus == "impute":
            # Wie auf der Windseite: die ECHTE Fehlstelle ist die Luecke, je
            # Kanal. Eine gewuerfelte Luecke waere hier sinnlos - sie
            # verdeckte teils Vorhandenes und liesse teils Fehlendes aus.
            luecke = (~gueltig).any(axis=1) & ist_tag
            L = int(luecke.sum())
            sichtbar = gueltig & np.isfinite(obs)
        else:
            luecke, L = self._luecke(rng)
            sichtbar = (~luecke)[:, None] & np.isfinite(obs)
        kanal = np.where(sichtbar, (obs - self.obs_mu) / self.obs_sd, 0.0)
        spalten = [x, kanal.astype(np.float32), sichtbar.astype(np.float32)]

        for nb in self.nachbarn[si]:
            n_obs = self.obs[nb][sl, 0]
            n_da = np.isfinite(n_obs)
            # Optionale Simulation gleichzeitiger Ausfaelle, NUR im Training.
            # In der Bewertung waere sie falsch: dort soll die Verfuegbarkeit
            # die sein, die im Einsatz auch vorliegt - da wird nichts gewuerfelt.
            # Default 0.0, weil der Verfuegbarkeitskanal das Problem bereits
            # weitgehend erledigt: echte Nachbarluecken stecken in den Daten
            # (10.2 % aller Stunden), das Modell sieht also ohnehin regelmaessig
            # fehlende Nachbarn. Der Term verschiebt nur die BEDINGTE Rate.
            # Nachgemessen ist die ausserdem nicht monoton - Anteil der Stunden
            # mit mindestens einem von drei Nachbarn verfuegbar:
            #   1-6 h 98.7 % | 7-24 h 70.5 % | 25-46 h 98.2 %
            #   47-168 h 54.2 % | 169-720 h 100.0 % | >720 h 99.8 %
            # Ein pauschaler Wert waere bei kurzen und sehr langen Luecken zu
            # pessimistisch und bei mehrtaegigen zu optimistisch.
            if (self.modus == "train" and self.p_nachbar_ausfall > 0
                    and rng.random() < self.p_nachbar_ausfall):
                n_da = n_da & ~luecke
            spalten.append(np.where(
                n_da, (n_obs - self.obs_mu[0]) / self.obs_sd[0], 0.0
            )[:, None].astype(np.float32))
            spalten.append(n_da[:, None].astype(np.float32))
            if self.nachbar_cams:
                # KEIN Verfuegbarkeitsflag und kein Nullsetzen: CAMS liegt an
                # der Nachbarstation unabhaengig davon vor, ob dort gemessen
                # wurde. Die Reihenfolge (Wert, Verfuegbar, cams_ghi,
                # cams_dhi) je Nachbar muss zu spalten_namen passen.
                spalten.append(((self.nachbar_cams_werte[nb][sl]
                                 - self.ncams_mu) / self.ncams_sd
                                ).astype(np.float32))
        x = np.hstack(spalten).astype(np.float32)

        # Ziel: maskiert, gueltig, Messwert vorhanden, und im richtigen Topf.
        # Der Topf haengt an der ZIELSTUNDE, nicht am Fenster - dasselbe
        # Fenster liegt in allen Datensaetzen, verschieden ist nur die Maske.
        #
        #   test      Testzellen, nie im Training und nie in der Validierung
        #   eval      Falte k, ohne Testzellen -> Early Stopping, HPO-Ziel
        #   train     alles uebrige, ohne Testzellen
        #   trainval  alles ausser dem Testset
        #   voll      alles, auch das Testset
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
            gehoert = ~t
        elif self.modus in ("voll", "impute"):
            gehoert = np.ones_like(t)
        else:
            gehoert = ~im_fold & ~t
        if self.modus == "impute":
            # Genau verkehrt herum zum Rest: Ziel ist, wo KEIN brauchbarer
            # Messwert steht - fehlend ODER von der Qualitaetskontrolle
            # verworfen. Beides wird gefuellt, beides zaehlt der Aufrufer
            # getrennt.
            #
            # `& ist_tag` ist der Unterschied zur Windseite: `gueltig`
            # enthaelt die Tagmaske schon, `~gueltig` waere deshalb nachts
            # ueberall True und erklaerte jede Nachtstunde zur Luecke. Nachts
            # ist GHI aber nicht unbekannt, sondern null.
            maske = ~gueltig & ist_tag[:, None]
        else:
            maske = luecke[:, None] & gueltig & np.isfinite(obs) & gehoert
        rekon = sichtbar & gueltig & gehoert

        return (torch.from_numpy(x),
                torch.from_numpy(np.nan_to_num(obs, nan=0.0)),
                torch.from_numpy(maske),
                torch.from_numpy(rekon),
                torch.tensor(si, dtype=torch.long),
                torch.tensor(L, dtype=torch.long),
                torch.from_numpy(self.referenz_cams[si][sl]),
                torch.from_numpy(self.referenz_era5[si][sl]))
