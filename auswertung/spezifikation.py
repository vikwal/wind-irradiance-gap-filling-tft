"""Ressourcen-Spezifikationen fuer die Auswertung der Abschlusslaeufe.

Eine Spezifikation sagt der Pipeline alles, was sie ueber eine Zielgroesse
wissen muss. Alles andere in `auswertung/` ist ressourcenblind; eine neue
Zielgroesse ist eine neue Spezifikation, kein neuer Code.

Die zwei Laeufe schreiben verschiedene Formate, und beide sind hier
abgebildet statt vereinheitlicht — die Reihen sind Belegdateien der
Abschlusslaeufe und werden nicht angefasst:

  Wind  (l1): reihen/validierung_L{s}.parquet, breit (y_gbm als Spalte),
              Stundenschritte, Positionen = Stunden.
  Solar (l2): reihen/fold{k}_L{s}.parquet, lang (Spalte `ziel` in
              {ghi, dhi}), 30-min-Schritte, Positionen = Schritte,
              Stratumnamen mit .0-Suffix. Seit 2026-09-04 MIT den
              punktweisen Baselinespalten y_lin, y_qm und y_gbm,
              nachtraeglich eingehaengt von
              scripts/merge_solar_punktweise.py; der Originalstand
              liegt daneben unter reihen_vor_punktweise/.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

HOME = os.path.expanduser("~")


@dataclass
class Spezifikation:
    name: str                      # Kurzname, geht in Dateinamen ein
    titel: str                     # Beschriftung in Abbildungen
    einheit: str                   # AMS-Schreibweise, negative Exponenten
    lauf: str                      # Verzeichnis des Abschlusslaufs
    verfahren: dict[str, str]      # Anzeigename -> Spalte im Parquet
    referenz: str                  # Anzeigename des Skill-Nenners
    schritt_min: int               # Zeitschritt in Minuten (Wind 60, Solar 30)
    fenster_schritte: int          # Fensterlaenge in SCHRITTEN (Stratum voll)
    fenster_stunden: float         # dieselbe Laenge in Stunden (Abbildungen)
    stationsmerkmale: str          # CSV mit Stationshoehe und Koordinaten
    spalte_station: str
    spalte_hoehe: str
    spalte_lat: str
    spalte_lon: str
    reihen_muster: str = "{modus}_L*.parquet"   # relativ zu lauf/reihen*
    # Reihen des TESTMODELLS, wenn sie nicht unter lauf/reihen_testmodell/
    # nach reihen_muster liegen (Wind), sondern unter lauf/reihen/ mit
    # eigenem Namen (Solar: trainval_L*.parquet). Leer = Wind-Konvention.
    reihen_muster_test: str = ""
    # Verzeichnis der Testmodell-Reihen, wenn es nicht lauf/reihen_testmodell
    # ist. Wind zeigt seit 2026-09-04 auf reihen_testmodell_baselines: dort
    # liegen DIESELBEN Positionen wie in reihen_testmodell, aber mit allen
    # vier Baselinespalten statt nur y_gbm.
    reihen_dir_test: str = ""
    # Verfahren, die es NUR im Testmodus gibt. Die drei stationsweisen
    # Transferfunktionen wurden am 2026-09-04 nachtraeglich auf den
    # Testpositionen bewertet (wind/scripts/nachbewerten_baselines.py); die
    # Reihen des kreuzvalidierten Laufs kennen ihre Spalten nicht. Sie hier
    # statt in `verfahren` zu fuehren haelt die Validierungsauswertung
    # unveraendert lauffaehig - sonst braeche sie an der fehlenden Spalte,
    # und die Validierungstabellen bekaemen drei Zeilen aus Gedankenstrichen.
    verfahren_test: dict = field(default_factory=dict)
    ziel_filter: str = ""          # Langformat: Wert der Spalte `ziel`
    processed: str = ""            # Stationsframes fuer Kontextbaselines
    spalte_obs: str = "ws_obs"     # Messspalte dort
    kontext_transform: str = "roh" # roh | kt  (kt: Denhard-Interpolation)
    spalte_huelle: str = ""        # Huellkurve fuer kt (z. B. cams_toa)
    wertklassen: list = field(default_factory=list)   # (untere, obere, Label)
    hoehenklassen: list = field(default_factory=list)
    ziel: str = "y_obs"
    # Zirkulaere Zielgroesse (Windrichtung): Fehler = Winkeldistanz in Grad
    # auf (-180, 180], nie die rohe Differenz. R2 ist dann bedeutungslos und
    # wird ignoriert.
    zirkular: bool = False
    # Klassenschnitte aus EIGENEN Spalten statt aus Ziel/Referenz - bei der
    # Richtung wird nach der GESCHWINDIGKEIT geschichtet, nicht nach dem
    # Winkel. Leer = Vorgabe (Ziel bzw. Referenzspalte).
    spalte_klasse: str = ""
    spalte_refklasse: str = ""
    klassen_titel: str = ""        # Beschriftung der Klassenachse
    klassen_einheit: str = ""
    # Histogramm fuer die Verteilungstreue: Vorgabe haengt an wertklassen,
    # bei zirkulaeren Groessen stattdessen Sektoren ueber den Vollkreis.
    bin_breite: float | None = None
    bin_max: float | None = None

    def fuer_modus(self, modus: str) -> "Spezifikation":
        """Dieselbe Spezifikation, aber mit dem Verfahrenssatz DIESES Modus.

        Die Nur-Test-Verfahren werden ANGEHAENGT, nicht eingeschoben: die
        vier bestehenden Zeilen der Papiertabellen behalten damit ihre
        Reihenfolge, und der Zuwachs steht als Block darunter.
        """
        if modus == "test" and self.verfahren_test:
            return replace(self,
                           verfahren={**self.verfahren, **self.verfahren_test},
                           verfahren_test={})
        return self

    @property
    def verfahren_reihenfolge(self) -> list[str]:
        """Feste Reihenfolge. Farben werden nach ihr vergeben, nie zyklisch."""
        return list(self.verfahren.keys())


# ---------------------------------------------------------------------------
# Wind. Der Abschlusslauf liegt auf L1 lokal, NICHT ueber NFS sichtbar
# (wind/docs/abschlusslauf.md 1).
# ---------------------------------------------------------------------------
WIND = Spezifikation(
    name="wind",
    titel="Wind speed",
    einheit=r"m s$^{-1}$",
    # Seit 2026-09-03 ist das GEMEINSCHAFTSMODELL (Geschwindigkeit + Richtung
    # als Ziel, final_wind_tft.py --mit-richtung) das Modell des Papiers; die
    # Geschwindigkeitsreihen dieses Laufs haben dasselbe Format wie vorher.
    # Der reine Geschwindigkeitslauf trial071 lebt als WIND_NUR_WS weiter
    # (Ablation, nur Validierung).
    lauf="/mnt/nvme1/synthetic/wind_bc/final/trial071_richtung",
    verfahren={
        "Model": "y_modell",
        "Gradient boosting": "y_gbm",
        "Linear interpolation": "_interp",
        "Persistence": "_persist",
        "ERA5": "y_era5",
    },
    # Stationsweise Transferfunktionen von der Reanalyse auf die Messung
    # (Paper IV-E). Sie stehen nur in den Testreihen; Begruendung am Feld
    # `verfahren_test`. "ols_plus" ist dieselbe Regression auf dem VOLLEN
    # ERA5-Merkmalssatz statt auf den vier Produktivmerkmalen.
    verfahren_test={
        # Eine Regression statt zwei (2026-09-23): der Produktivstand auf vier
        # Feldern ist gestrichen, berichtet wird die staerkere auf dem VOLLEN
        # ERA5-Satz. y_gbm traegt seit demselben Datum das Boosting MIT
        # Nachbarstationen und Gelaende, leckfrei gefittet.
        "Linear regression": "y_ols_plus",
        "Quantile mapping": "y_qmap_mon",
        # Dongs Konstruktion unter unserem Protokoll (2026-09-25),
        # per merge_dong.py in die Testreihen geschrieben.
        "Bi-GRU": "y_dong",
    },
    referenz="ERA5",
    schritt_min=60,
    fenster_schritte=48,
    fenster_stunden=48.0,
    stationsmerkmale=os.path.join(HOME, "Work/NWP/DWD/data/stations_list.csv"),
    spalte_station="Stations_id",
    spalte_hoehe="Stationshoehe",
    spalte_lat="geoBreite",
    spalte_lon="geoLaenge",
    reihen_dir_test="reihen_testmodell_baselines",
    processed="/mnt/nvme1/synthetic/wind_bc/processed",
    spalte_obs="ws_obs",
    kontext_transform="roh",
    # Windklassen wie in wind/docs/daten.md 7, Hoehengrenzen wie config.yaml.
    wertklassen=[(0, 5, "0-5"), (5, 10, "5-10"), (10, 15, "10-15"),
                 (15, 99, ">15")],
    hoehenklassen=[(0, 300, "lowland"), (300, 700, "hills"),
                   (700, 4000, "summits")],
)


# Ablation: dasselbe Modell mit NUR der Geschwindigkeit als Ziel, also der
# HPO-Abschlusslauf trial071. Wird in der Validierung dem Gemeinschaftsmodell
# gegenuebergestellt (scripts/auswertung.py ablation --ressource wind
# wind_nur_ws); auf dem Testset wird nur das Gemeinschaftsmodell berichtet.
WIND_NUR_WS = replace(
    WIND,
    name="wind_nur_ws",
    titel="Wind speed (speed-only target)",
    lauf="/mnt/nvme1/synthetic/wind_bc/final/trial071",
    # Die Nachbewertung der Transferfunktionen gibt es nur fuer das
    # Gemeinschaftsmodell. Ohne diese zwei Zeilen erbte die Ablation ueber
    # `replace` beides und suchte Reihen, die es in trial071 nicht gibt.
    verfahren_test={},
    reihen_dir_test="",
)


# ---------------------------------------------------------------------------
# Solar, Trial 135 (docs/abschlusslauf_solar.md). Zwei Zielkanaele im
# Langformat -> zwei Spezifikationen mit demselben Lauf und ziel_filter.
# Die Kontextbaseline wird als Kt-Interpolation rekonstruiert
# (docs/kt_interpolation.md) — die rohe Variante waere der Strohmann, den das
# Review 2.1 gerade beerdigt hat. Persistenz gibt es solar-seitig nicht
# (Paper IV-E: nur Wind).
# ---------------------------------------------------------------------------
def _solar(kanal: str, titel: str) -> Spezifikation:
    return Spezifikation(
        name=f"solar_{kanal}",
        titel=titel,
        einheit=r"W m$^{-2}$",
        # Seit 2026-09-03 der Lauf MIT Testset (cv.test_fraction 0.15,
        # test_seed wie Wind; RESULTS.md 5.2/5.3). trial135 ohne Testset
        # bleibt nur als Vorstufe liegen und wird nicht mehr berichtet.
        lauf="/mnt/lambda1/nvme1/synthetic/solar_bc/final/trial135_testset",
        verfahren={
            "Model": "y_modell",
            # Punktweise, gelernte Konkurrenten der Solarseite, ergaenzt am
            # 2026-09-04 (scripts/baselines_solar_punktweise.py). Bis dahin
            # hatte die Strahlung gar keinen - anders als Wind, wo y_gbm seit
            # jeher mitlaeuft -, und Paper IV-E behauptete einen, den es nicht
            # gab. Damit war die naechstliegende Gutachterfrage ("eine
            # stationsweise Regression auf das Satellitenprodukt tut es doch
            # auch") solarseitig unbeantwortbar. "Gradient boosting" traegt
            # bewusst denselben Anzeigenamen wie beim Wind: dieselbe Rolle,
            # dieselbe Farbe ueber auswertung/stil.py.
            "Gradient boosting": "y_gbm",
            "Linear regression": "y_lin",
            "Quantile mapping": "y_qm",
            "Linear interpolation": "_interp",
            # Smart persistence auf dem Clearness-Index, ergaenzt 2026-09-23.
            "Persistence": "_persist",
            "CAMS": "y_cams",
            "ERA5": "y_era5",
        },
        referenz="CAMS",
        schritt_min=30,
        fenster_schritte=48,
        fenster_stunden=24.0,
        stationsmerkmale=os.path.join(HOME, "Work/NWP/DWD/data/stations_list.csv"),
        spalte_station="Stations_id",
        spalte_hoehe="Stationshoehe",
        spalte_lat="geoBreite",
        spalte_lon="geoLaenge",
        reihen_muster="fold*_L*.parquet",
        reihen_muster_test="trainval_L*.parquet",
        verfahren_test={"Bi-GRU": "y_dong"},
        ziel_filter=kanal,
        processed="/mnt/lambda1/nvme1/synthetic/solar_bc/processed_30min",
        spalte_obs=f"{kanal}_obs",
        kontext_transform="kt",
        spalte_huelle="cams_toa",
        wertklassen=[(0, 100, "0-100"), (100, 300, "100-300"),
                     (300, 600, "300-600"), (600, 1400, ">600")],
        hoehenklassen=[(0, 300, "lowland"), (300, 700, "hills"),
                       (700, 4000, "summits")],
    )


SOLAR_GHI = _solar("ghi", "Global horizontal irradiance")
SOLAR_DHI = _solar("dhi", "Diffuse horizontal irradiance")


# ---------------------------------------------------------------------------
# Windrichtung, aus dem mit_richtung-Lauf (final_wind_tft.py --mit-richtung).
# Winkel in Grad [0, 360); alle Fehler zirkulaer. Die Klassen schneiden nach
# der GESCHWINDIGKEIT (y_ws_obs bzw. ERA5-mag10), weil der Richtungsfehler
# bei Schwachwind bedeutungslos und bei Starkwind teuer ist. KNN ist der
# operative Massstab (forecasting_framework: 9.1 Grad gegen 31.5 fuer ERA5).
# ---------------------------------------------------------------------------
WIND_DIR = Spezifikation(
    name="wind_dir",
    titel="Wind direction",
    einheit=r"$^\circ$",
    lauf="/mnt/nvme1/synthetic/wind_bc/final/trial071_richtung",
    verfahren={
        "Model": "y_modell",
        "Neighbour mean": "y_knn",
        "Arc interpolation": "_interp",
        "Persistence": "_persist",
        "ERA5": "y_era5",
    },
    referenz="ERA5",
    schritt_min=60,
    fenster_schritte=48,
    fenster_stunden=48.0,
    stationsmerkmale=os.path.join(HOME, "Work/NWP/DWD/data/stations_list.csv"),
    spalte_station="Stations_id",
    spalte_hoehe="Stationshoehe",
    spalte_lat="geoBreite",
    spalte_lon="geoLaenge",
    reihen_muster="richtung_{modus}_L*.parquet",
    processed="/mnt/nvme1/synthetic/wind_bc/processed",
    spalte_obs="wd_obs",
    kontext_transform="zirkular",
    zirkular=True,
    spalte_klasse="y_ws_obs",
    spalte_refklasse="y_ws_era5",
    klassen_titel="Wind speed",
    klassen_einheit=r"m s$^{-1}$",
    wertklassen=[(0, 5, "0-5"), (5, 10, "5-10"), (10, 15, "10-15"),
                 (15, 99, ">15")],
    hoehenklassen=[(0, 300, "lowland"), (300, 700, "hills"),
                   (700, 4000, "summits")],
    bin_breite=22.5,
    bin_max=360.0,
)

ALLE = {s.name: s for s in (WIND, WIND_NUR_WS, SOLAR_GHI, SOLAR_DHI,
                            WIND_DIR)}
