"""Suchraum und Study-Benennung fuer die TFT-Imputation.

Aufbau nach ~/Work/synthetic_re_data_generation/era5_bc/hpo.py. Abweichungen
von der Vorlage sind unten einzeln begruendet - so verlangt es era5_bc/README.

Grundsatz: **was in scripts/exp_tft_ablation.py durchgefallen ist, kommt nicht
in den Suchraum.** Die Ablation hatte je Variante genau eine Abweichung vom
Grundentwurf; ihre Befunde sind hier als Festlegungen verbaut, nicht als
Dimensionen. Das spart Trials fuer die Achsen, die tatsaechlich offen sind.

## Festgelegt, nicht gesucht

kausal = False
    Bidirektional. Nachgemessen kostet Kausalitaet 8 Skillpunkte bei L=1
    (0.2750 gegen 0.3580). Ein Imputationsmodell darf die Zukunft sehen.

Messkanal = an
    ohne_messkanal faellt bei L=1 auf Skill 0.1627 gegen 0.3580 - der
    deutlichste Einzelbefund der ganzen Ablation.

num_rnn_layers >= 1
    Ohne rekurrenten Encoder waere es kein TFT mehr. Bewusst nie getestet.

Topo-Merkmale aus
    Sie SCHADEN, auch zusaetzlich zur ID: topo_und_id liegt bei
    -0.0135 / -0.0078 / -0.0088 Skill unter dem Grundentwurf (L=1/6/24).
    Die Stations-ID dagegen TRAEGT - ohne_station_id verliert
    -0.0040 / -0.0063 / -0.0104, zunehmend mit der Lueckenlaenge. Das
    Embedding bleibt also, nur die neun Topo-Spalten fallen weg.

    (Ein frueherer Vermerk hier behauptete, alle Statik-Varianten laegen
    innerhalb von 0.0026. Das stammte aus results/exp_pooled.csv - einem
    Boosting-Versuch mit dem alten Monatssplit - und gilt fuer den TFT nicht.)

window_len = 24
    Festgelegt statt gesucht (2026-08-17): drei Werte bedeuten drei
    Datensatzaufbauten und damit den teuersten Eintrag im ganzen Raum. Der
    Wert legt ausserdem fest, wie lang eine Luecke ohne Kachelung sein darf -
    eher eine Festlegung des Einsatzbereichs als ein Hyperparameter.

    Wert aus dem Experiment (2026-08-18, results/exp_tft_fenster_v2_*.csv,
    93 Stationen, geklippte Lueckenverteilung). Kombinierter Skill GHI+DHI
    ueber die in allen Varianten vergleichbaren Schichten 1/6/12:

        24 h  34.21     48 h  34.05     72 h  34.51     96 h  34.16

    Spanne 0.46 Prozentpunkte bei einer Rauschgrenze von rund 0.5 pp
    (0.0006 R2 bei R2 ~ 0.94), Verlauf nicht monoton. Kein unterscheidbarer
    Effekt zwischen 24 und 96 h. Entschieden wurde daher nach Kosten und
    Einsatzverhalten:

    - Parameterzahl ist von T UNABHAENGIG (463882 in allen vier Varianten):
      der LSTM liefert die Positionsinformation, es gibt keine
      Positionskodierung, die Attention-Projektionen sind d_model x d_k je
      Zeitschritt und die T x T-Matrix ist Aktivierung, kein Gewicht.
    - Schrittzeit gemessen (Batch 128, GPU): bei hidden_dim 32 ist T ohne
      Wirkung (kernel-launch-gebunden, Streuung groesser als der Effekt), bei
      hidden_dim 128 kostet 48 h das 1.32-fache und 96 h das 2.32-fache von
      24 h. Die Ablation zeigt, dass kleine Modelle gewinnen, die HPO wird
      also ueberwiegend im unempfindlichen Bereich arbeiten - der Vorteil ist
      real, aber klein.
    - Der gesamte interessante Teil der Skill-Kurve liegt UNTERHALB von 6 h
      (GHI T=48: L1 38.07 -> L6 28.14 -> L12 26.28 -> L24 25.50 -> voll
      24.47). Ab L=6 ist die Kurve flach; die zusaetzlichen Stuetzstellen
      eines laengeren Fensters liegen alle im flachen Teil.

    Gegen 24 h sprechen zwei nachgemessene, quantifizierte Nachteile - beide
    zu klein, um die Wahl zu tragen, und beide in den Zahlen oben bereits
    enthalten:

    - Luecken zwischen 24 und 48 h haben bei T=24 keinen eigenen Messkontext
      mehr, bei T=48 noch etwas. Wert des Kontexts: T=48 erreicht bei L=24
      25.50 gegen 24.47 kontextfrei, also rund 1 pp. Betroffen sind 14 % der
      Bloecke (24.2 % minus 10.2 %), gewichtet also etwa 0.14 pp.
    - Bei T=24 und L=12 haben 8.2 % der Fenster keine sichtbare TAGstunde
      mehr (bei T=48: 0.1 %). Diese Faelle fallen auf ERA5+Nachbarn zurueck,
      was rund 2 pp kostet - gewichtet etwa 0.16 pp.

    Bei einer spaeteren Aenderung mitziehen: cfg["gaps"]["eval_strata_hours"],
    gelesen ueber solar_bc.windows.eval_strata_stunden() und benutzt in
    scripts/hpo_tft.py::straten(cfg, T) (Korrektur docs/auftrag_runde4.md K2 -
    stand hier bis 2026-08-19 als "L_STRATEN", ein Name, den es seit Runde 3
    nicht mehr gibt).

huber_delta = 50.0
    Wie in der Vorlage NICHT gesucht - delta skaliert den Verlust, und der
    Verlust ist unser Pruning-Signal. Waere er trial-abhaengig skaliert, waere
    jeder Median-Vergleich zwischen Trials sinnlos.

## Gesucht

hidden_dim  40..128 in Schritten von 4
    Seit 2026-08-26 DIREKT gezogen, nicht mehr als Produkt num_heads x
    head_dim. Das Produkt garantierte die Teilbarkeit, koppelte aber zwei
    Achsen und splittete damit TPEs Dichte. Die Schrittweite 4 haelt die
    Teilbarkeit bei Koepfen aus {2, 4}; der dritte Kopf ist deshalb entfallen.
    Untergrenze 40, weil die Ablation das untere Ende vorn sah (klein_h32 mit
    376k Parametern schlug gross_h128 mit 4.9M) - der Bereich darunter ist
    damit beantwortet und kostet keine Trials mehr.

next_n_grid_points  (Bedeutung haengt an features.quellen)

    Bei quellen "cams" ist es die Zahl der CAMS-PUNKTE auf der kumulativen
    Leiter 1 / 5 / 9 (Stationspunkt / + 4 Punkte bei 3 km / + 4 Punkte bei
    8 km), siehe CAMS_PUNKTE. Der Ring ist der groesste bisher gemessene
    Hebel des Projekts: acht nahe Punkte bringen +7.2 (GHI) und +5.4 (DHI)
    Skillpunkte im vollmaskierten Fenster (docs/cams_ring.md). Weiter
    entfernte Punkte tragen daneben nichts, deshalb endet die Leiter bei 8 km.

    Bei quellen "era5"/"beide" gilt unveraendert:

next_n_grid_points  1..6 (ERA5-Gitterpunkte)
    Bewusst eng (entschieden 2026-08-17). Grosse k sind im TFT nicht belegt:
    k=12 war bei ALLEN Lueckenlaengen schlechter als k=4 (0.3495/0.2035/0.1621
    gegen 0.3580/0.2056/0.1644) bei 2.5-facher Parameterzahl, k=22 hat nie ein
    Sequenzmodell gesehen. Nur das Boosting zeigt einen monotonen Gewinn bis
    22, und der ist mit 0.63 W/m2 zwischen k=12 und k=22 klein gegen einen
    ERA5-RMSE von 93.

    **Wenn die HPO gegen die obere Grenze 6 konvergiert, wird der Bereich
    manuell nachgezogen** - das ist der vereinbarte Weg, statt teure grosse k
    von Anfang an mitzuschleppen.

    ACHTUNG, Bedeutungsgrenze bei 4: die Eckenauswahl greift erst ab
    k >= 4 (solar_bc/grid.py:79). Bei k = 1..3 ist die Station NICHT mehr
    eingefasst, die Stuetzstellen liegen einseitig. k=1 ist der reine naechste
    Gitterpunkt. Der Bereich ist also keine glatte Achse; ein Optimum bei
    k >= 4 waere zugleich ein Beleg, dass die Einfassung zaehlt.

next_n_stations
    Bis 10 statt bis 8. 8 war in der Ablation der beste getestete Wert und
    zugleich der groesste - der Rand ist nicht abgesucht.

batch_size  32..256, log
    Ganzzahlig statt kategorial. Log-Skala, weil die Wirkung multiplikativ ist
    und weitgehend von der Lernrate aufgesogen wird (so auch die Vorlage).

grad_clip  0.1..10.0, log
    Bisher fest 1.0. Bewusst NICHT bei 0 beginnend: clip_grad_norm_(0) setzt
    den Gradienten auf null, das Modell lernte gar nichts mehr. Das obere Ende
    ist die Entsprechung von "aus" - Gradientennormen ueber 10 kommen hier
    praktisch nicht vor. Log-Skala, weil der Unterschied zwischen 0.1 und 1
    schwerer wiegt als der zwischen 9 und 10.

lr_schedule  konstant | cosine | plateau
    Bis 2026-08-17 gab es GAR KEINEN Schedule - konstante Lernrate ueber bis
    zu 40 Epochen. Die besten Laeufe stoppten bei Epoche 11 bis 15, dort ist
    ein Abklingen plausibel.
      konstant  wie bisher
      cosine    CosineAnnealingLR ueber max_epochen
      plateau   ReduceLROnPlateau auf dem Validierungsverlust, Faktor 0.5

station_embedding_dim  2..32
    Bisher fest 16. Das Embedding ist der einzige verbliebene Statikkanal und
    traegt nachweislich (siehe oben), also lohnt seine Breite.

mit_kc  False | True
    Zwei abgeleitete Kanaele je Gitterpunkt: k_c = ghi/ghi_clear und
    f_dir = bhi/ghi. Aufgenommen wegen eines Vorzeichenwechsels in der
    Ablation: mit_kc war bei L=1 die zweitschlechteste Variante ueberhaupt
    (0.3400 gegen 0.3580) und bei L=24 die drittbeste (0.1696). Genau die
    Sorte Widerspruch, die eine HPO aufloesen soll.

w_rekon, w_konsistenz
    Gewicht des Rekonstruktions- und des Konsistenzterms (dhi <= ghi). Beide
    gehen NICHT in den Validierungsverlust ein (dort w_rekon=w_konsistenz=0),
    das Pruning-Signal bleibt also vergleichbar.
"""

import optuna

# v2 seit 2026-08-19 (docs/auftrag_runde3.md A4): die HPO-Zielgroesse
# wechselte von einer waehlbaren Einzelreferenz auf den Mittelwert der
# CAMS-Skills (docs/auftrag_runde2.md Abschnitt 0.3), das user_attr-Schema in
# scripts/hpo_tft.py ebenfalls (getrennt nach cams/era5 je Schicht). Der alte
# Study-Name solar_bc_tft_imputation_v1 hat in der gemeinsamen Postgres-DB
# 0 Trials - nichts geht verloren, der Namenswechsel dokumentiert nur die
# Aenderung des Protokolls.
# v3 seit 2026-08-20: features.quellen ist eine Config-Achse geworden
# (docs/auftrag_tft_quellen.md Aufgabe A), und der Suchraum haengt davon ab -
# bei quellen "cams" gibt es keine ERA5-Gitternachbarschaft, also weder
# next_n_grid_points noch mit_kc. Trials aus verschiedenen Quellen sind
# deshalb NICHT in einer Study vergleichbar: sie haetten verschiedene
# Parametersaetze und verschieden breite Eingaenge. Der Quellenname steht
# darum im Study-Namen, nicht nur in der Version.
WINDOW_LEN = 24        # fest, nicht gesucht - Begruendung im Modulkopf

# Dimensionen, die nur mit ERA5-Gitternachbarschaft eine Bedeutung haben.
ERA5_DIMENSIONEN = ("mit_kc",)

# next_n_grid_points bedeutet je nach Quelle etwas anderes:
#
#   quellen era5/beide : Zahl der ERA5-GITTERPUNKTE (1..6, ganzzahlig)
#   quellen cams       : Zahl der CAMS-PUNKTE auf einer KUMULATIVEN Leiter
#
# Die Leiter ist kumulativ, nicht auswaehlend: 5 heisst Mittelpunkt PLUS die
# vier 3-km-Punkte, 9 heisst zusaetzlich die vier 8-km-Punkte. Damit bleibt
# die Achse monoton in der Informationsmenge und TPE kann sie sinnvoll
# absuchen - eine Achse "welcher Radius" waere kategorial ohne Ordnung.
#
# Warum genau diese drei Stufen: gemessen (docs/cams_ring.md Abschnitt 8)
# erreichen acht nahe Punkte den vollen 16-Punkt-Ring, waehrend 20 und 45 km
# daneben nichts mehr tragen (+2.19 gegen +7.20 GHI im Stratum voll). Weitere
# Radien in den Suchraum zu nehmen hiesse, Trials auf eine belegt
# wirkungslose Achse zu verteilen - und je Stufe muessten 4 Punkte je Station
# zusaetzlich von ADS geladen werden.
CAMS_PUNKTE = (1, 5, 9)
# FEST auf 9, also den vollen Ring aus acht nahen Punkten (3 und 8 km x
# N/O/S/W), seit 2026-08-27. Die Leiter ist AUSGEMESSEN und braucht keine
# Trials mehr - docs/cams_ring.md Abschnitt 8, Gewinn gegenueber "kein Ring"
# im Stratum voll, Rauschboden GHI 0.87 / DHI 1.21 Skillpunkte:
#
#     Stufe 1 (kein Ring)          Bezugspunkt
#     Stufe 5 (4 Punkte, 3 km)     +5.59 GHI / +3.67 DHI
#     Stufe 9 (8 Punkte, 3+8 km)   +7.20 GHI / +5.39 DHI   <- gewaehlt
#     16 Punkte, alle Radien       +6.70 bzw. +7.55 (zwei Seeds)
#
# Stufe 9 schlaegt Stufe 5 um 1.6 GHI-Punkte, also rund das Doppelte des
# Rauschbodens. Sechzehn Punkte bringen daruber hinaus nichts: die beiden
# Seeds derselben Konfiguration klammern Stufe 9 ein, sie unterscheiden sich
# staerker voneinander als von ihr.
#
# Warum das Festnageln hier besonders viel spart: die Stufe steht im
# Datensatz-Cacheschluessel. Jede Aenderung loest einen vollstaendigen Neubau
# ueber 94 Stationen aus - zusammen mit next_n_grid_points ist das die
# teuerste Achse im ganzen Raum.
#
# EINSCHRAENKUNG, die dazugehoert: gemessen wurde an 8 Stationen, nicht an 94,
# und in einem Lauf ohne die spaetere Trennung von ERA5- und Ringachse. Dass
# sich die Reihenfolge 9 > 5 > 1 umdreht, sobald ERA5 danebensteht, ist
# unwahrscheinlich, aber nicht ausgeschlossen.
CAMS_RING_STUFE = 9

# ERA5-Gitterpunkte: nur zwei Stufen, seit 2026-08-27. Vorher 0..8 ganzzahlig.
#
# WARUM NICHT MEHR STUFEN NACH OBEN. Das Gitterexperiment (docs/status.md,
# Paper-Abschnitt 9.2) hat die Frage beantwortet - mittlerer Skill:
#     k=4   0.3315      <- gewaehlt
#     k=12  0.3302      bei 5x Parametern und 3x Rechenzeit
#     k=22  0.3289
# Der Nutzen faellt monoton, k=8 laege dazwischen. Nach dem Grundsatz dieses
# Projekts - was gemessen beantwortet ist, kostet keine Trials mehr - faellt
# der obere Bereich damit raus. Das wiegt hier doppelt: jeder Wert bedeutet
# einen eigenen Datensatzaufbau ueber 94 Stationen, und der Trial-Cache haelt
# nur EINEN.
#
# WARUM NICHT 1, 2, 3. Die Achse ist dort NICHT GLATT: die Eckenauswahl
# greift erst ab k >= 4 (grid.py:79). Darunter ist die Station nicht mehr von
# ihren vier Gitterecken eingefasst, die Auswahl ist einseitig statt kleiner.
# "3 Punkte" ist also keine Zwischenstufe zwischen 0 und 4, sondern eine
# andere Geometrie. Genau davor warnt docs/validierung.md.
#
# WARUM DIE NULL BLEIBT. Sie ist die einzige an dieser Achse noch offene
# Frage: ob ERA5 neben CAMS UND dem vollen Ring ueberhaupt noch etwas
# beitraegt. Das Gitterexperiment lief ohne Ring und beantwortet es nicht;
# docs/cams_ring.md Abschnitt 6 sagt ausdruecklich, dass der Ring NICHT
# erklaert, was ERA5 beitraegt. Bei k=0 baut FensterDatensatz keinen einzigen
# era5_*-Kanal (nachgemessen: n_vars faellt von 72 auf 30).
#
# Sollte sich zeigen, dass k=4 durchgaengig gewinnt, ist ein einzelner
# gezielter Lauf mit k=8 billiger, als die Stufe durch die ganze HPO zu
# schleppen.
ERA5_STUFEN = (0, 4)
_CAMS_RADIEN = {1: None, 5: [3.0], 9: [3.0, 8.0]}


def cams_ring_radien(n_punkte: int):
    """Ringradien in km zu einer Stufe der CAMS-Punkteleiter, oder None fuer
    den blossen Stationspunkt. EINE Stelle fuer diese Zuordnung - sie steht
    sonst in hpo.py und in scripts/hpo_tft.py doppelt und laeuft auseinander
    (dieselbe Fehlerklasse wie `lueckendatei`, docs/auftrag_runde2.md R2)."""
    if int(n_punkte) not in _CAMS_RADIEN:
        raise ValueError(
            f"next_n_grid_points={n_punkte} ist bei quellen 'cams' keine "
            f"gueltige Stufe, erlaubt {CAMS_PUNKTE}")
    return _CAMS_RADIEN[int(n_punkte)]


def study_name(modell: str = "tft", quellen: str | None = None) -> str:
    """Eine Study, ein Name - ohne Versionszaehler und ohne Quellensuffix
    (Entscheidung des Nutzers 2026-08-27).

    WAS DAMIT WEGFAELLT. Beides war kein Schmuck, sondern Absicherung:

      * die VERSION verhinderte, dass Trials mit unvereinbaren Verteilungen
        in einer Study landen. Optuna nimmt eine geaenderte Verteilung
        stillschweigend an und legt beide nebeneinander ab; TPE liest die
        gemischte Historie dann falsch.
      * das QUELLENSUFFIX verhinderte, dass Trials mit verschieden breiten
        Eingaengen unter derselben Zielgroesse stehen - bei quellen="cams"
        sind es rund 30 Kanaele, bei "beide" rund 70. TPE konditionierte
        Lernrate, hidden_dim und Dropout sonst auf einen Mittelwert aus zwei
        Modellklassen.

    Beides gibt es jetzt nicht mehr automatisch. An ihre Stelle tritt eine
    Regel, die von Hand einzuhalten ist:

        WER DEN SUCHRAUM ODER features.quellen AENDERT, LOESCHT DIE STUDY
        VORHER.

            optuna.delete_study(study_name="solar_imputation",
                                storage=os.environ["OPTUNA_STORAGE"])

        Vorher exportieren, falls die alten Trials noch gebraucht werden -
        `study.trials_dataframe().to_csv(...)`.

    Was WEITER automatisch geprueft wird: `--folds` und `--max-epochen`
    stehen in `study.user_attrs` und werden beim Start abgeglichen
    (scripts/hpo_tft.py). Suchraum und Quellenwahl werden NICHT geprueft.

    `quellen` bleibt im Aufruf, damit die Aufrufer sich nicht aendern
    muessen, geht aber nicht mehr in den Namen ein. `modell` bleibt im Namen,
    sobald es nicht der Standard ist - ein GNN-Lauf soll nicht in derselben
    Study landen wie der TFT.
    """
    return ("solar_imputation" if modell == "tft"
            else f"solar_imputation_{modell}")


def sample_params(trial: optuna.Trial, quellen: str = "beide") -> dict:
    """Suchraum. `quellen` steuert, welche Dimensionen ueberhaupt existieren.

    Warum quellenabhaengig statt einfach immer alles ziehen: bei
    quellen="cams" laedt FensterDatensatz keine ERA5-Gittermerkmale.

      * `mit_kc=True` waere dann ein WIDERSPRUCH - FensterDatensatz wirft
        dafuer bewusst einen ValueError. Wuerde die HPO es trotzdem ziehen,
        fiele rund die Haelfte aller Trials mit einem Fehler aus.
      * `next_n_grid_points` waere WIRKUNGSLOS, stuende aber im
        Datensatz-Cacheschluessel. Jede Aenderung wuerde einen vollstaendigen
        Neubau ueber 94 Stationen ausloesen, der bitgleich dasselbe Ergebnis
        liefert, und TPE verteilte sein Budget auf eine Achse ohne Effekt.

    `quellen` selbst ist KEINE Suchdimension. Nachgemessen
    (results/exp_tft_quellen.csv, 94 Stationen) liegen "beide" und "cams" auf
    der Zielgroesse 0.29 Punkte auseinander - aufloesbar, aber die Antwort
    haengt stark von der Lueckenlaenge ab und wechselt bei 4 bis 6 h das
    Vorzeichen. Ein Skalar verdeckt genau das, deshalb gehoert die
    Entscheidung in die Config und die Begruendung in eine Ablation.
    """
    if quellen not in ("era5", "cams", "beide"):
        raise ValueError(f"unbekannte quellen '{quellen}'")
    mit_era5 = quellen in ("era5", "beide")
    p = {
        # hidden_dim DIREKT als Ganzzahl statt als Produkt num_heads x
        # head_dim (Entscheidung des Nutzers 2026-08-26). Das Produkt hat die
        # Teilbarkeit zwar per Konstruktion garantiert, aber es koppelt zwei
        # Achsen: dieselbe Modellbreite ist ueber mehrere (Kopf, Kopfbreite)-
        # Paare erreichbar, und TPE verteilt seine Dichte darauf statt auf die
        # Breite selbst. Dieselbe Kritik erhebt wind_bc/hpo.py an der v1 der
        # Wind-HPO.
        #
        # SCHRITTWEITE 4, nicht 1: InterpretableMultiHeadAttention hat ein
        # hartes `assert d_model % n_head == 0`
        # (solar_bc/vendor/tft_forecasting.py). Ein AssertionError wird von
        # `catch=(RuntimeError, ValueError)` in hpo_tft.py NICHT gefangen -
        # der Worker stuerbe ab, statt den Trial als FAIL zu markieren. Mit
        # Schritt 4 und Koepfen aus {2, 4} gilt die Teilbarkeit immer.
        # Deshalb faellt auch der dritte Kopf weg: 3 Koepfe verlangten
        # Vielfache von 12 und liessen von 40..128 nur acht Werte uebrig.
        # Die Wind-HPO v2 misst fuer num_heads ohnehin eine fanova-Bedeutung
        # von 0.000.
        "hidden_dim":        trial.suggest_int("hidden_dim", 40, 128, step=4),
        "num_heads":         trial.suggest_categorical("num_heads", [2, 4]),
        "num_rnn_layers":    trial.suggest_int("num_rnn_layers", 1, 2),
        "dropout":           trial.suggest_float("dropout", 0.0, 0.3),
        "lr":                trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay":      trial.suggest_float("weight_decay", 1e-6, 1e-3,
                                                 log=True),
        "batch_size":        trial.suggest_int("batch_size", 32, 256,
                                               log=True),
        "grad_clip":         trial.suggest_float("grad_clip", 0.1, 10.0,
                                                 log=True),
        "lr_schedule":       trial.suggest_categorical(
                                 "lr_schedule",
                                 ["konstant", "cosine", "plateau"]),
        # 2..32 statt 4..16 (Entscheidung des Nutzers 2026-08-26). Die
        # Wind-HPO v2 hat den Raum 2..24 an der OBERGRENZE ausgereizt: sieben
        # der zehn besten Trials liegen bei 18..22. Nach unten bleibt es bei
        # 2 offen, weil dieselbe Achse in der Wind-v1 (Raum 4..128) noch bei
        # 4..8 lag - die Antwort haengt an der Datenmenge, nicht am Modell.
        "station_embedding_dim": trial.suggest_int("station_embedding_dim",
                                                   2, 32),
        "next_n_stations":   trial.suggest_int("next_n_stations", 0, 10),
        "w_rekon":           trial.suggest_float("w_rekon", 0.0, 0.3),
        "w_konsistenz":      trial.suggest_float("w_konsistenz", 0.0, 0.3),
        "window_len":        WINDOW_LEN,      # fest, siehe Modulkopf
        "quellen":           quellen,         # fest, siehe Docstring
    }
    if mit_era5:
        # v4: Raum 0..8 statt 1..6 (Entscheidung des Nutzers 2026-08-27).
        #
        # Die NULL ist der eigentliche Punkt: bei k=0 baut FensterDatensatz
        # keinen einzigen ERA5-Kanal, der Trial ist dann inhaltlich eine
        # reine CAMS-Konfiguration (nachgemessen: n_vars faellt von 72 auf 30).
        # Damit entscheidet der Optimierer selbst, ob ERA5 neben CAMS und Ring
        # noch etwas traegt, statt dass die Config es vorgibt. Die Achse bleibt
        # monoton in der Informationsmenge, TPE kann sie also absuchen.
        #
        # ABGRENZUNG zur Aussage im Docstring, `quellen` sei keine Suchachse:
        # sie gilt weiter. k=0 schaltet den ERA5-BLOCK ab, laesst aber alles
        # andere (CAMS-Block, Ring, Zeit, eigene Messung, Nachbarn) unveraendert
        # und bleibt EINE Zahl auf EINER Skala. `quellen` dagegen wuerde
        # zusaetzlich die Bedeutung von next_n_grid_points selbst umschalten.
        # Der Vorbehalt aus dem Docstring bleibt aber teilweise gueltig: die
        # Zielgroesse ist ein Skalar, und der Vorteil von ERA5 wechselt
        # zwischen 4 und 6 h Lueckenlaenge das Vorzeichen. Was die HPO hier
        # findet, ist das im Mittel Beste - die laengenaufgeloeste Antwort
        # bleibt Sache der Ablation.
        #
        # Obergrenze 8 statt 6: das Gitter im Cache ist ein vollstaendiges
        # Rechteck (32 x 38 = 1216 Zellen ueber Deutschland), die acht
        # naechsten Punkte existieren an jeder Station. Nachgemessen laeuft
        # k=8 durch (n_vars 94, mit_kc 110).
        #
        # KOSTEN: k ist die teuerste Achse - jeder Wert bedeutet einen eigenen
        # Datensatzaufbau ueber 94 Stationen, und der Trial-Cache haelt nur
        # EINEN. Neun Stufen statt sechs heisst entsprechend mehr Neubauten.
        p["next_n_grid_points"] = trial.suggest_categorical(
            "next_n_grid_points", list(ERA5_STUFEN))
        # NUR ziehen, wenn es ueberhaupt Gitterpunkte gibt. Bei k=0 gibt es
        # keine era5_*-Spalten, mit_kc waere dann eine tote Achse in der
        # Study - derselbe Vorwurf, den der Docstring oben gegen
        # next_n_grid_points bei quellen="cams" erhebt.
        p["mit_kc"] = (trial.suggest_categorical("mit_kc", [False, True])
                       if p["next_n_grid_points"] > 0 else False)
        if quellen == "beide":
            # EIGENE Achse fuer den CAMS-Ring, nur bei "beide" noetig.
            #
            # Bis 2026-08-26 trug `next_n_grid_points` bei quellen="cams" die
            # Ringleiter und bei quellen="beide" die ERA5-Gitterpunkte. Damit
            # war der Ring bei "beide" UEBERHAUPT NICHT ERREICHBAR -
            # resolve_params setzte ring_radien dort auf None. Genau die
            # Einstellung, die den Ring neben ERA5 stellen soll, hat ihn
            # stillschweigend abgeschaltet.
            #
            # Aufgefallen ist es erst, als der Ring am 2026-08-26 fuer alle
            # 94 Stationen fertig wurde und "beide" fuer die HPO v3 gewaehlt
            # wurde (docs/cams_ring.md Abschnitt 6: der Ring erklaert NICHT,
            # was ERA5 beitraegt - beide gehoeren also nebeneinander).
            # FEST, nicht gesucht - siehe CAMS_RING_STUFE oben.
            p["cams_ring_stufe"] = CAMS_RING_STUFE
    else:
        # Dieselbe Achse, andere Bedeutung: Zahl der CAMS-Punkte statt der
        # ERA5-Gitterpunkte (siehe CAMS_PUNKTE oben). Ebenfalls FEST auf die
        # gemessene Stufe - bei quellen="cams" ist das die Ringleiter, und
        # die ist dieselbe beantwortete Frage wie bei "beide".
        p["next_n_grid_points"] = CAMS_RING_STUFE
        # mit_kc leitet sich aus dem ERA5-Gitter ab und ist hier ein
        # Widerspruch, den FensterDatensatz laut abweist. NICHT ueber
        # trial.suggest_* setzen, sonst stuende eine tote Achse in der Study.
        p["mit_kc"] = False
    return resolve_params(p)


def resolve_params(params: dict) -> dict:
    """Abgeleitete Groessen. Auch beim Zurueckladen aus der Study benutzt."""
    p = dict(params)
    # Altbestand: bis 2026-08-26 wurde hidden_dim aus num_heads x head_dim
    # gebildet. Trials aus der Zeit lassen sich so weiter zurueckladen.
    if "hidden_dim" not in p:
        p["hidden_dim"] = int(p["num_heads"]) * int(p["head_dim"])
    # Ringradien aus der Punkteleiter - abgeleitet, nicht gesucht, damit die
    # Zuordnung auch beim Zurueckladen eines alten Trials gilt.
    if p.get("quellen") == "cams":
        p["ring_radien"] = cams_ring_radien(p["next_n_grid_points"])
    elif p.get("quellen") == "beide":
        # Eigene Achse, siehe sample_params. `.get` mit Vorgabe 1 (= kein
        # Ring) haelt Trials lesbar, die vor der Trennung entstanden sind.
        p["ring_radien"] = cams_ring_radien(p.get("cams_ring_stufe", 1))
    else:
        p["ring_radien"] = None
    return p
