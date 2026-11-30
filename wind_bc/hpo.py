"""Suchraum und Study-Benennung fuer die Wind-Imputation.

Aufbau nach solar_bc/hpo.py, das seinerseits era5_bc/hpo.py folgt.
Abweichungen sind unten einzeln begruendet - so verlangt es era5_bc/README.

Grundsatz, unveraendert von der Solarseite uebernommen: **was in
wind/scripts/exp_wind_tft.py durchgefallen ist, kommt nicht in den Suchraum.**
Die Ablation hat je Variante genau eine Abweichung vom Grundentwurf; ihre
Befunde gehoeren hier als Festlegungen verbaut, nicht als Dimensionen.

## Stand nach der Ablation (2026-08-20, 17 Varianten, wind/results/exp_wind_wp4_*.csv)

Vier der fuenf zunaechst offenen Achsen sind entschieden und unten festgelegt.
Nur `statik` bleibt Suchdimension - dort ist der Befund echt knapp und haengt
zudem an `station_embedding_dim`, das ohnehin gesucht wird.

Zahlen jeweils Skill als Median ueber 204 Stationen, Ablationsbudget
(600 Fenster je Station, Falte 0).

## Stand nach HPO v1 (2026-08-24, 104 abgeschlossene Trials, 5 d 20 h GPU)

Auswertung in wind/docs/hpo_bewertung.md. Fuer den Suchraum zaehlen vier
Ergebnisse, alle abgelesen an den 20 besten Trials:

**Beantwortet, gehen als feste Werte in v2:**

    w_stark      Raum 0..2.0, Top-20 alle unter 0.05 -> 0.0
    w_rekon      Raum 0..0.3, Top-20 0.085..0.155    -> 0.12

`w_stark` ist damit ein sauberes Negativergebnis: das Starkwindgewicht traegt
nicht. Es passt zum WP3-Befund, dass die Varianzdeflation beim Sequenzmodell
gar nicht erst auftritt - wo nichts kaputt ist, hilft kein Reparaturterm.

**Am Suchraumrand haengengeblieben, in v2 GEOEFFNET:**

    num_rnn_layers         Top-20 alle 2 = Obergrenze; 3 nie gemessen
    station_embedding_dim  Top-20 4..8 bei Raum 4..128; unter 4 nie gemessen
    grad_clip              Top-20 0.11..0.34 bei Untergrenze 0.10
    weight_decay           Top-20 1.3e-6..2.1e-5 bei Untergrenze 1e-6
    next_n_stations        Top-20 2..5 bei Untergrenze 2

Die Ausweitung von `station_embedding_dim` auf 128 war umsonst - TPE geht auf
den unteren Rand. Die Achse bleibt drin, aber nach UNTEN geoeffnet.

**Mit dem Budget von v1 konfundiert, deshalb in v2 erneut gesucht:**

    lr, batch_size, lr_schedule, dropout, hidden_dim

v1 lief mit 600 Fenstern je Station und `max_epochen = 30`. Bei 15 der 20
besten Trials lag die beste Epoche bei 29 oder 30, also am Anschlag - das
Budget war bindend. `lr_schedule = cosine` gewann 20 von 20 Plaetzen, aber
Cosine laeuft mit `T_max = max_epochen` per Konstruktion am Budgetende gegen
`eta_min`; es ist der Schedule, der ein FESTES KURZES Budget am besten
ausnutzt, und diese Auswahl ist auf ein langes Budget nicht uebertragbar.
Dasselbe Argument gilt fuer `lr`, `batch_size` und `dropout`, die alle an der
Datenmenge je Epoche haengen - und die vervierfacht sich in v2.

`hidden_dim` ist der wichtigste dieser Faelle, und v1 hat ihn NICHT
beantwortet, obwohl die Top-20 einhellig aussehen (alle 4 x 16 = 64). Der
Grund steht in der Trialverteilung: von 104 Trials hatten nur 8 ein
hidden >= 72, davon 7 in der Zufallsphase (Trials 0-14), der letzte war
Trial 20 von 111. Danach 91 Trials in Folge bei 64 oder darunter. Die
schlechten Werte dieser 8 (0.49..0.52 gegen 0.59) sind wertlos - dort waren
lr, dropout und batch_size mitgewuerfelt.

Belastbar ist nur die WP4-Ablation, wo ausschliesslich hidden variiert:
64 (0.5803) und 128 (0.5798) liegen GLEICHAUF, aber 128 stoppt bei Epoche 17
gegen 36 - die Signatur von Ueberanpassung bei knapper Datenmenge. Genau
diese Knappheit hebt v2 auf. 32 liegt mit 0.5779 hinter beiden und faellt
raus; der Raum ist deshalb {64, 96, 128}.

ZUGLEICH aendert sich in v2 die PARAMETRISIERUNG: hidden_dim wird direkt
gezogen statt als Produkt num_heads x head_dim. In v1 war es dadurch gar
kein Study-Parameter, und dieselbe Kapazitaet war ueber mehrere Paare
erreichbar (64 = 2x32 = 4x16), was TPEs Dichte splittet. Details am
Ziehcode.

**Offen geblieben:**

    statik   Top-20: 14x topo, 6x beides - aber der beste Trial ist `beides`,
             und Trial 63 (beides) und 104 (topo) liegen auf 0.0001 gleich.
             `id` faellt raus (nie in den Top-20). Bleibt als Zweiwahl.


## Festgelegt, nicht gesucht

kausal = False
    Bidirektional. Imputation darf die Zukunft sehen - im Betrieb liegen die
    Messwerte nach der Luecke tatsaechlich vor. NACHGEMESSEN kostet der
    Verzicht 9.6 Skillpunkte bei L=1 (0.4841 gegen 0.5802), abnehmend auf
    -1.6 bei L=24. Das ist genau der Preis, den Dong et al. (2026) fuer ihre
    quasi-Echtzeit-Anwendung zahlen; unsere Aufgabe ist offline, wir muessen
    ihn nicht zahlen. (Auf der Solarseite: 8 Punkte, praktisch derselbe Wert.)

Messkanal = an
    Der deutlichste Einzelbefund, wie bei Solar. NACHGEMESSEN faellt der Skill
    bei L=1 von 0.5802 auf 0.3758, also -20.4 Punkte. Ohne Messkanal ist der
    Skill ausserdem ueber ALLE Lueckenlaengen flach (0.3714 bis 0.3770) - der
    eigene Messkanal ist die einzige lueckenlaengenabhaengige
    Informationsquelle des Modells.

zielform = "faktor"
    NACHGEMESSEN an allen sechs Bewertungsschichten dieselbe Ordnung, ohne
    Ausnahme: absolut < residual < faktor.

        Schicht     absolut  residual   faktor
        L=1          0.5814    0.5802   0.5840
        L=3          0.4921    0.4923   0.4967
        L=6          0.4384    0.4481   0.4512
        L=12         0.4054    0.4141   0.4197
        L=24         0.3824    0.3935   0.3970
        voll         0.3463    0.3534   0.3687
        Mittel       0.4410    0.4469   0.4529

    Die Abstaende sind klein (0.6 bis 1.2 Punkte), die Konsistenz ueber alle
    Schichten macht sie belastbar. Es ist zugleich die Zielform der
    Architekturvorlage (Houndekindo & Ouarda 2025 modellieren einen
    zeitaufgeloesten Skalierungsfaktor).

    WICHTIG, Abweichung zur Vorlage: die dortige Calm-Regel
    (ws_era5 < 0.5 m/s maskiert, Faktor auf [0,8] geklippt) ist hier NICHT
    noetig. Sie behebt die schlechte Konditionierung der ZIELGROESSE, wenn
    man auf das Verhaeltnis ws_obs/ws_era5 trainiert. Wir trainieren in m/s -
    der Kopf multipliziert mag10, der Verlust misst die Geschwindigkeit -,
    der verschwindende Nenner tritt also gar nicht erst auf.

window_len = 48
    NACHGEMESSEN kein unterscheidbarer Effekt: 24 / 48 / 96 liegen auf den
    gemeinsamen Schichten innerhalb von 0.6 Punkten, nicht monoton.

        Schicht      24 h    48 h    96 h
        L=1        0.5736  0.5802  0.5785
        L=3        0.4965  0.4923  0.4927
        L=6        0.4503  0.4481  0.4497
        L=12       0.4106  0.4141  0.4090

    Entschieden nach Kosten und Einsatzverhalten, wie bei Solar:
      * Epochenzeit 99 s (24 h) / 104 s (48 h) / 150 s (96 h) - 24 und 48
        gleich teuer, 96 um die Haelfte teurer.
      * Parameterzahl von T UNABHAENGIG (354k in allen drei) - der LSTM
        liefert die Positionsinformation, die T x T-Matrix ist Aktivierung.
      * Bei 24 h ist eine 24-h-Luecke bereits kontextfrei (0.3528); bei 48 h
        hat sie noch 24 h Messkontext und kommt auf 0.3935. Der eigene
        Messkanal ist dort also 4 Punkte wert, und betroffen sind 24.5 % der
        echten Ausfallbloecke (7-24 h) plus ein Teil der 13.8 % zwischen 25
        und 72 h.
    48 h ist damit gratis gegenueber 24 h und besser; 96 h kauft nichts.
    ANDERS als bei Solar, wo 24 h gewaehlt wurde, weil der Kontextwert dort
    mit ~0.14 Punkten zu klein war, um die Kosten zu tragen.

era5_merkmale = voll (13 Merkmale)
    NACHGEMESSEN kostet der Produktivmerkmalssatz des forecasting_framework
    (4 Merkmale) -1.4 Punkte bei L=1, -2.1 bei L=6, -4.8 bei L=24 und
    -6.8 im voll maskierten Fenster. Der Beitrag waechst mit der
    Lueckenlaenge, also genau dort, wo ERA5 die einzige Quelle ist. In der
    OLS-Baseline waren es konstant +6.6 Punkte (wind/docs/daten.md 5).

    Gegenprobe `era5_permutiert` (ERA5 behaelt Randverteilung und Kanalzahl,
    verliert die Zeitzuordnung): -6.4 bei L=1 bis -7.6 bei voll. Der
    ERA5-Beitrag ist real und nicht bloss Kapazitaet.

num_rnn_layers >= 1
    Ohne rekurrenten Encoder waere es kein TFT mehr. Bewusst nie getestet.

next_n_grid_points
    EXISTIERT NICHT als Achse - anders als bei Solar. Der era5_met_cache haelt
    genau EINEN Gitterpunkt je Station (nearest grid point); einen
    Gittercache wie fuer Solar gibt es fuer Wind nicht. Raeumliche
    ERA5-Information kommt ueber die Nachbarstationen, von denen jede ihren
    eigenen Gitterpunkt mitbringt (features.nachbar_era5).

huber_delta = 1.0
    Wie in beiden Vorlagen NICHT gesucht: delta skaliert den Verlust, und der
    Verlust ist das Pruning-Signal. Trial-abhaengig skaliert waere jeder
    Median-Vergleich zwischen Trials sinnlos. Wert 1.0 statt der 50.0 der
    Solarseite, weil die Einheit m/s ist und nicht W/m2.

w_konsistenz = 0.0
    Der Term erzwingt bei Solar dhi <= ghi. Bei einem Zielkanal hat er kein
    Analogon und ist in imputations_loss ohnehin durch
    `pred.shape[-1] >= 2` inert.

## Wind-spezifisch: w_stark - in v1 gesucht, in v2 auf 0.0 festgelegt

ERGEBNIS v1: die Antwort ist NEIN. Der Raum reichte bis 2.0, die 20 besten
Trials liegen ausnahmslos unter 0.05 (Median 0.008). Die Achse war so gebaut,
dass 0.0 im Bereich liegt und die Solar-Vorgabe ein moegliches Ergebnis ist -
sie ist es geworden. Die urspruengliche Begruendung steht unveraendert
darunter, weil sie erklaert, WARUM die Frage gestellt wurde; beantwortet ist
sie jetzt.

Die Erklaerung liefert WP3: die Varianzdeflation, die der Term beheben
sollte, tritt beim Sequenzmodell gar nicht erst auf - das Modell gewinnt in
jeder Windklasse, auch ueber 15 m/s. Ein Reparaturterm fuer einen Schaden,
den es nicht gibt, kann nur kosten.

--- urspruengliche Begruendung, v1 ---

w_stark  0.0 .. 2.0
    ABWEICHUNG ZUR VORLAGE, die es bei Solar nicht gibt. Zusaetzliches
    Verlustgewicht auf Zielstunden ueber `stark_ab` m/s.

    Begruendung, dreifach belegt (wind/docs/literatur.md 5): regressions-
    basierte Verfahren treffen nur den bedingten Erwartungswert und verlieren
    dabei systematisch Varianz (von Storch 1999, "Inflation"). An den
    Verteilungsraendern ist das der dominierende Fehler. Nachgemessen
    (wind/docs/daten.md 7): im Flachland ueberholt die Quantilabbildung ab
    10 m/s beide OLS-Varianten, ab 15 m/s auch das Boosting. Houndekindo &
    Ouarda (2025) berichten dasselbe fuer ihr DL-Modell.

    von Storch verwirft das naive Aufblaehen der Vorhersagevarianz
    ausdruecklich. Ein Verlustgewicht ist etwas anderes: es blaeht nichts auf,
    sondern verschiebt, wo der Schaetzer genau sein soll. Ob das traegt, ist
    eine offene Frage - deshalb eine Suchdimension mit 0.0 im Bereich, also
    mit der Solar-Vorgabe als moeglichem Ergebnis.

    Wirkt NICHT auf den Validierungsverlust (dort w_stark=0), damit das
    Pruning-Signal zwischen Trials vergleichbar bleibt - dieselbe Regel wie
    fuer w_rekon.
"""

import optuna

# v2 (2026-08-24): zweite Study fuer Wind, nach der Auswertung von v1
# (wind/docs/hpo_bewertung.md). Eigener Name, damit v1 als Beleg unberuehrt
# in der PostgreSQL stehen bleibt - die 104 Trials und ihre Epochenkurven
# sind die Begruendung fuer diesen Suchraum und duerfen nicht ueberschrieben
# werden.
#
# Der Name enthaelt die Zielform NICHT, obwohl sie in v1 (noch) gesucht wurde
# - sie aendert nur die Rueckrechnung des Kopfes, nicht die Eingangsbreite.

# Festlegungen aus der Ablation vom 2026-08-20 (Begruendung im Modulkopf).
WINDOW_LEN = 48
ZIELFORM = "faktor"
STATIK = "beides"          # nur wirksam, falls OFFEN["statik"] auf False geht
ERA5_MERKMALE_VOLL = True

# Aus HPO v1 beantwortet und deshalb NICHT mehr gesucht (Begruendung im
# Modulkopf, Abschnitt "Stand nach HPO v1"). Beides waren Suchdimensionen mit
# der Solar-Vorgabe im Bereich; genau so gehoert ein beantworteter Punkt
# festgenagelt statt weiter Budget zu kosten.
W_STARK = 0.0              # Top-20 alle unter 0.05 bei Raum bis 2.0
W_REKON = 0.12             # Top-20 0.085..0.155, Median 0.119

# `OFFEN` steuert, welche Achsen ueberhaupt in der Study existieren. Der
# Grundsatz der Solar-Vorlage, hier zum zweiten Mal angewandt: was gemessen
# beantwortet ist, kommt raus - erst die Ablation (2026-08-20), jetzt v1.
OFFEN = {
    "zielform":        False,   # faktor, an allen 6 Schichten vorn (Ablation)
    "window_len":      False,   # 24/48/96 innerhalb 0.6 Punkten (Ablation)
    "era5_merkmale":   False,   # voller Satz traegt bis -6.8 Punkte (Ablation)
    "w_stark":         False,   # v1: Top-20 alle unter 0.05
    "w_rekon":         False,   # v1: Top-20 0.085..0.155
    # 2026-08-27 geschlossen, beide mit v2-Messung:
    "statik":          False,   # beides 0.6090 gegen topo 0.5935, 5.6 sigma
    "lr_schedule":     False,   # plateau 0.6124 / konstant 0.6038 / cosine
                                # 0.5956, 6.1 sigma - die groesste gemessene
                                # Spanne im ganzen Raum, und plateau steht in
                                # ALLEN zehn besten Trials. Die Vermutung aus
                                # v1, cosine gewinne nur wegen des kurzen
                                # Budgets, ist damit bestaetigt: bei 200
                                # Epochen dreht sich das Bild.
    "next_n_stations": True,    # v1: an der Untergrenze 2 haengengeblieben
}

# Wirksam, weil OFFEN["lr_schedule"] auf False steht.
LR_SCHEDULE = "plateau"

STATIK_WERTE = ("id", "topo", "beides")
# v2: `id` faellt raus - in v1 nie in den Top-20. Uebrig bleibt die Zweiwahl,
# die v1 nicht aufloesen konnte (Trial 63 `beides` und Trial 104 `topo` liegen
# auf 0.0001 gleich).
STATIK_WERTE_V2 = ("topo", "beides")
ZIELFORM_WERTE = ("absolut", "residual", "faktor")
# Produktivstand des forecasting_framework (utils/era5_imputation.ERA5_FEATURES)
ERA5_MERKMALE_KURZ = ["mag10", "ratio_100_10", "friction_wind", "wind_gust_10m"]


def study_name(modell: str = "tft") -> str:
    """Eine Study, ein Name - ohne Versionszaehler (Entscheidung des Nutzers
    2026-08-27).

    WAS DAMIT WEGFAELLT, und was an seine Stelle tritt. Bis dahin trug der
    Name eine Version, und die war kein Schmuck: Optuna nimmt eine geaenderte
    Verteilung stillschweigend an und legt beide nebeneinander ab. Trials aus
    `hidden_dim` 64/96/128 und aus 40..128 in derselben Study heissen, dem
    TPE-Sampler eine Historie unterzuschieben, die er falsch liest. Die
    Version hat das durch einen neuen Namen verhindert.

    Diese Absicherung gibt es jetzt nicht mehr automatisch. An ihre Stelle
    tritt eine Regel, die von Hand einzuhalten ist:

        WER DEN SUCHRAUM AENDERT, LOESCHT DIE STUDY VORHER.

            optuna.delete_study(study_name="wind_imputation",
                                storage=os.environ["OPTUNA_STORAGE"])

        Vorher exportieren, falls die alten Trials noch gebraucht werden -
        `study.trials_dataframe().to_csv(...)`, so liegt der Altbestand der
        frueheren v1 unter wind/results/hpo_v1_trials.csv.

    Was WEITER automatisch geprueft wird: `--folds` und `--max-epochen`
    stehen in `study.user_attrs` und werden beim Start abgeglichen
    (hpo_wind_tft.py). Der Suchraum selbst wird NICHT geprueft.

    `modell` bleibt im Namen, sobald es nicht der Standard ist - ein
    GNN-Lauf soll nicht in derselben Study landen wie der TFT.
    """
    return ("wind_imputation" if modell == "tft"
            else f"wind_imputation_{modell}")


def sample_params(trial: optuna.Trial) -> dict:
    """Suchraum v2. `OFFEN` steuert, welche Achsen ueberhaupt existieren.

    Achsen auf False landen als FESTER Wert im Rueckgabedict, nicht ueber
    trial.suggest_* - sonst stuenden tote Dimensionen in der Study und TPE
    verteilte sein Budget darauf.

    Elf Achsen statt der zwoelf von v1, aber es sind teils andere: drei sind
    beantwortet und rausgeflogen (`w_stark`, `w_rekon`, und `id` bei
    `statik`), fuenf sind an ihrem Rand GEOEFFNET worden, und `hidden_dim`
    ist neu drin, weil v1 es nur unter Datenknappheit entschieden hat.
    Begruendung je Achse im Modulkopf, Abschnitt "Stand nach HPO v1".
    """
    p = {
        # --- am Suchraumrand von v1 haengengeblieben, hier geoeffnet -------
        # v1: Top-20 ausnahmslos 2 = Obergrenze. 3 hat nie jemand gemessen.
        "num_rnn_layers":  trial.suggest_int("num_rnn_layers", 1, 3),
        # v1: Top-20 0.11..0.34 bei Untergrenze 0.10 - der Rand war bindend.
        # Nach unten bis 0.02 geoeffnet, nach oben auf 2.0 gekuerzt (alles
        # darueber war in v1 chancenlos und wuerde nur Budget kosten).
        "grad_clip":       trial.suggest_float("grad_clip", 0.02, 2.0,
                                               log=True),
        # v1: Top-20 1.3e-6..2.1e-5 bei Untergrenze 1e-6. Zwei Dekaden tiefer
        # angesetzt; 1e-7 ist praktisch "aus", also liegt auch die Antwort
        # "keine Gewichtsdaempfung" im Bereich.
        "weight_decay":    trial.suggest_float("weight_decay", 1e-7, 1e-4,
                                               log=True),

        # --- mit dem 30-Epochen-Budget von v1 konfundiert, neu gesucht -----
        # v1 lief mit 600 Fenstern und 30 Epochen, v2 mit dem Vielfachen.
        # Alle vier haengen an der Datenmenge je Epoche bzw. an der Laenge
        # des Budgets und sind aus v1 nicht uebertragbar.
        # v2 gemessen: unteres Terzil 0.6100, oberes 0.5941 - monoton
        # fallend, 5.8 sigma. Die zehn besten liegen bei 2.1e-4 .. 1.7e-3,
        # der BESTE genau auf der alten Untergrenze 2e-4. Also beides:
        # Untergrenze zwei Dekaden tiefer, damit die Achse nach unten nicht
        # mehr anschlaegt, und Obergrenze von 3e-3 auf 2e-3.
        #
        # Die Obergrenze bewusst NICHT auf 1.5e-3: die Terzil-Befunde sind
        # Marginalverteilungen einer nicht gleichverteilten Stichprobe (TPE
        # zog spaeter bevorzugt im Guten), und 1.7e-3 steht in den Top-10.
        # Bei 2e-3 faellt das schlechteste Drittel weg, ohne einen belegten
        # guten Wert auszusperren.
        "lr":              trial.suggest_float("lr", 5e-5, 2e-3, log=True),
        # Untergrenze 64 statt 32 (Entscheidung des Nutzers 2026-08-24,
        # nachdem die ersten Trials gemessen waren). Die Epochenzeit haengt an
        # der SCHRITTZAHL, also an 1/batch, und die streute im Probelauf um
        # Faktor 14:
        #     batch  39  ->  65 min je CV-Epoche  ->  200 Epochen in 9 Tagen
        #     batch 242  -> 4.8 min je CV-Epoche  ->  200 Epochen in 16 h
        # Ein einzelner langsamer Trial im nicht-prunenden Bracket bestimmt
        # damit allein die Gesamtlaufzeit.
        #
        # Der Bereich unter 64 ist zudem durch NICHTS belegt: in v1 lagen die
        # besten Trials bei batch 49..91, aber bei 122 400 Fenstern je Epoche.
        # Hier sind es 1.2 Mio. je CV-Epoche - bei batch 64 also 18 750
        # Gradientenschritte je Epoche statt der damaligen 1 912. Der Grund,
        # aus dem kleine Batches in v1 vorn lagen (ueberhaupt genug Schritte
        # zu bekommen), existiert nicht mehr.
        "batch_size":      trial.suggest_int("batch_size", 64, 256, log=True),
        # v2 gemessen: unteres Terzil 0.6098, oberes 0.5952 - monoton
        # fallend, 5.3 sigma. Die zehn besten liegen bei 0.018 .. 0.110, sechs
        # davon unter 0.05. Die obere Haelfte des alten Raums war gemessen
        # schlechter und hat nur Trials gekostet. 0.15 laesst allen Top-10
        # Luft; die Null bleibt drin, "keine Regularisierung" ist eine
        # zulaessige Antwort (weight_decay zeigt dasselbe Bild).
        "dropout":         trial.suggest_float("dropout", 0.0, 0.15),
        # v1: cosine gewann 20 von 20 Top-Plaetzen. Das ist KEIN uebertragbarer
        # Befund: Cosine faehrt mit T_max = max_epochen per Konstruktion am
        # Budgetende gegen eta_min und ist damit der Schedule, der ein festes
        # kurzes Budget am besten ausnutzt. Bei langem Budget offen.
        "lr_schedule":     (trial.suggest_categorical(
                                "lr_schedule",
                                ["konstant", "cosine", "plateau"])
                            if OFFEN["lr_schedule"] else LR_SCHEDULE),
        # ABWEICHUNG ZU v1: hidden_dim wird DIREKT gezogen, nicht mehr als
        # Produkt num_heads x head_dim. Das Modell nimmt ohnehin (hidden_dim,
        # num_heads) entgegen; das Produkt war eine reine hpo.py-Konstruktion,
        # um die Teilbarkeit zu sichern. Sie hat zwei Nachteile, die v1
        # sichtbar gemacht hat:
        #
        # 1. Sie SPLITTET TPEs Dichte. Derselbe hidden_dim ist ueber mehrere
        #    Paare erreichbar (64 = 2x32 = 4x16, 96 = 3x32 = 4x24), und die
        #    Evidenz fuer eine Kapazitaet verteilt sich auf Konfigurationen,
        #    die der Sampler als verschieden fuehrt.
        # 2. hidden_dim stand deshalb GAR NICHT als Parameter in der Study -
        #    weder in best_params noch in der Trials-Tabelle.
        #
        # Und v1 hat die obere Haelfte faktisch nie abgesucht: von 104 Trials
        # hatten 8 ein hidden >= 72, davon 7 in der Zufallsphase (Trials 0-14),
        # der letzte war Trial 20 von 111. Danach 91 Trials in Folge bei 64
        # oder darunter. Die schlechten Werte dieser 8 (0.49..0.52 gegen 0.59)
        # sind wertlos: dort waren lr, dropout und batch_size mitgewuerfelt.
        #
        # Die belastbare Messung ist die WP4-Ablation, wo nur hidden variiert:
        #     hidden  32   0.5779   354k Parameter, beste Epoche 27
        #     hidden  64   0.5803  1246k Parameter, beste Epoche 36
        #     hidden 128   0.5798  4654k Parameter, beste Epoche 17
        # 64 und 128 liegen GLEICHAUF (0.05 Punkte), aber 128 stoppt bei
        # Epoche 17 statt 36 - Ueberanpassung bei knapper Datenmenge. Genau
        # die hebt v2 auf (2000 statt 600 Fenster, dazu Masken-Augmentierung),
        # also ist der obere Bereich neu zu messen.
        #
        # Nach unten ist die Frage beantwortet: 32 liegt hinter 64. Der Raum
        # beginnt deshalb bei 64 - derselbe Grundsatz wie ueberall hier, was
        # gemessen beantwortet ist, kostet keine Trials mehr.
        # v3: GANZZAHL 40..128 statt der drei Stufen 64/96/128
        # (Entscheidung des Nutzers 2026-08-26). v2 hat die groesste Stufe
        # ausgereizt - 128 steht in sechs der zehn besten Trials -, aber Platz
        # 4 und 5 nehmen 64. Die Achse ist also nicht monoton ausgeschoepft,
        # sondern schlicht zu grob abgetastet: zwischen 64 und 128 lagen nur
        # 96 und sonst nichts.
        #
        # SCHRITTWEITE 4, nicht 1: InterpretableMultiHeadAttention hat ein
        # hartes `assert d_model % n_head == 0`. Ein AssertionError wird von
        # `catch=(RuntimeError, ValueError)` in hpo_wind_tft.py NICHT
        # gefangen - der Worker stuerbe ab, statt den Trial als FAIL zu
        # markieren. Mit Schritt 4 und Koepfen aus {2, 4} gilt die
        # Teilbarkeit immer.
        # Obergrenze 200 (Entscheidung des Nutzers 2026-08-27). Das obere
        # Terzil des Raums 40..128 lag 3.8 sigma vor dem unteren, die Achse
        # ist also nach oben nicht ausgereizt. Die Schrittweite 4 BLEIBT: das
        # Modell hat ein hartes `assert d_model % n_head == 0`, und ein
        # AssertionError wird von `catch=(RuntimeError, ValueError)` im
        # Treiber NICHT gefangen - der Worker stuerbe ab, statt den Trial als
        # FAIL zu markieren. 40..200 in Schritten von 4 sind 41 Werte, alle
        # durch 2 und 4 teilbar.
        "hidden_dim":      trial.suggest_int("hidden_dim", 40, 200, step=4),
        # Teilt jedes hidden_dim aus dem Raster oben ohne Rest. 3 Koepfe
        # waeren nicht teilbar und fielen sonst auf ein anderes hidden_dim
        # zurueck - genau die stille Kopplung, die v1 hatte. v2 misst fuer
        # diese Achse eine fanova-Bedeutung von 0.000.
        "num_heads":       trial.suggest_categorical("num_heads", [2, 4]),
    }

    # --- aus v1 beantwortet: feste Werte, keine Suchdimensionen ------------
    p["w_stark"] = (trial.suggest_float("w_stark", 0.0, 2.0)
                    if OFFEN["w_stark"] else W_STARK)
    p["w_rekon"] = (trial.suggest_float("w_rekon", 0.0, 0.3)
                    if OFFEN["w_rekon"] else W_REKON)

    p["zielform"] = (trial.suggest_categorical("zielform", list(ZIELFORM_WERTE))
                     if OFFEN["zielform"] else ZIELFORM)
    # v1 hat die Achse nicht aufgeloest: 14 von 20 Top-Trials nehmen `topo`,
    # der beste nimmt `beides`, und Trial 63 (beides) gegen Trial 104 (topo)
    # trennen 0.0001 - unterhalb des Aufloesungsbodens. `id` allein faellt
    # raus, es steht in keinem der 20 besten Trials. Die Wahl haengt an
    # station_embedding_dim, das ohnehin gesucht wird.
    p["statik"] = (trial.suggest_categorical("statik", list(STATIK_WERTE_V2))
                   if OFFEN["statik"] else STATIK)
    # NUR ziehen, wenn die Stations-ID ueberhaupt eingeht. Bei statik="topo"
    # setzt hpo_wind_tft.py n_stations=0, TFTImputer legt das Embedding dann
    # gar nicht erst an, und station_embedding_dim geht nirgends ins Modell -
    # es waere eine tote Achse in rund der Haelfte aller Trials. Genau der
    # Vorwurf, den dieser Modulkopf gegen die num_heads x head_dim-Kopplung
    # von v1 erhebt: sie splittet TPEs Dichte, nur unbemerkt.
    #
    # v1: Top-20 4..8 bei Raum 4..128 - die Ausweitung auf 128 war umsonst.
    # Jetzt nach UNTEN geoeffnet. 204 Stationen brauchen offenbar sehr wenige
    # Dimensionen; ob 2 reichen, ist unbeantwortet.
    #
    # v3: Obergrenze 24 -> 32 (Entscheidung des Nutzers 2026-08-26). v2 hat
    # sie ausgereizt: sieben der zehn besten Trials liegen bei 18..22, also im
    # obersten Sechstel des log-Raums. Nach unten bleibt 2 stehen - v1 lag mit
    # Raum 4..128 noch bei 4..8, die Antwort haengt an der Datenmenge.
    p["station_embedding_dim"] = (
        trial.suggest_int("station_embedding_dim", 2, 32, log=True)
        if p["statik"] in ("id", "beides") else 0)
    # v1: Top-20 2..5 bei Raum 2..8, also erneut an der Untergrenze. Die
    # Ablation hatte 4 vorn (0 Nachbarn kosten 4 Punkte, 12 kosten Parameter);
    # v1 zieht es weiter nach unten. Bereich auf 1..6 gesetzt - damit liegt
    # auch "genau ein Nachbar" im Raum, was nie gemessen wurde. 0 nicht: die
    # Ablation hat -4 Punkte dafuer gemessen.
    #
    # v3: Obergrenze 6 -> 10 (Entscheidung des Nutzers 2026-08-26). v2 hat
    # sie ausgereizt: sechs der zehn besten Trials nehmen 6, die uebrigen
    # vier nehmen 4, kein einziger liegt darunter. Die Achse ist damit nach
    # oben offen und nicht beantwortet.
    p["next_n_stations"] = (trial.suggest_int("next_n_stations", 1, 15)
                            if OFFEN["next_n_stations"] else 4)
    # Teuerste Achse: jeder Wert bedeutet einen eigenen Datensatzaufbau ueber
    # 204 Stationen. Von der Ablation entschieden, bleibt fest.
    p["window_len"] = (trial.suggest_categorical("window_len", [24, 48, 96])
                       if OFFEN["window_len"] else WINDOW_LEN)
    p["era5_merkmale_voll"] = (
        trial.suggest_categorical("era5_merkmale_voll", [False, True])
        if OFFEN["era5_merkmale"] else ERA5_MERKMALE_VOLL)
    return resolve_params(p)



def resolve_params(params: dict) -> dict:
    """Abgeleitete Groessen. Auch beim Zurueckladen aus der Study benutzt.

    Der head_dim-Zweig bleibt fuer v1-Trials: dort war hidden_dim das Produkt
    und stand nicht als eigener Parameter in der Study. Wer ein v1-Ergebnis
    zurueckliest, bekommt hier dasselbe hidden_dim wie damals.
    """
    p = dict(params)
    if "hidden_dim" not in p:                      # v1-Form
        p["hidden_dim"] = int(p["num_heads"]) * int(p["head_dim"])
    if int(p["hidden_dim"]) % int(p["num_heads"]):
        raise ValueError(
            f"hidden_dim {p['hidden_dim']} ist nicht durch num_heads "
            f"{p['num_heads']} teilbar - die Attention wuerde stumm eine "
            "andere Modelldimension benutzen.")
    return p


def merkmale_fuer(cfg: dict, p: dict) -> list[str]:
    """Merkmalsliste aus dem gezogenen Schalter. EINE Stelle dafuer, damit der
    Datensatz-Cacheschluessel und der tatsaechliche Aufbau nicht auseinander
    laufen koennen."""
    return (list(cfg["features"]["era5"]) if p["era5_merkmale_voll"]
            else list(ERA5_MERKMALE_KURZ))
