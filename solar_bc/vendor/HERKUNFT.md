# Fremdcode, unveraendert uebernommen

## `tft_forecasting.py`

| | |
|---|---|
| Quelle | `~/Work/forecasting_framework/utils/models.py` |
| Commit | `4f832ec` |
| Kopiert am | 2026-08-13 |
| MD5 | `97da86dc90c26ed97deffa01d5aa0ffc` |

**Diese Datei wird nicht bearbeitet.** Sie ist byteidentisch mit der Quelle,
damit ein `diff` gegen `forecasting_framework` jederzeit aussagekraeftig
bleibt. Anpassungen fuer die Imputation stehen ausschliesslich in
`solar_bc/tft_imputer.py`.

Umgekehrt gilt dasselbe: an `forecasting_framework` wird von hier aus nichts
geaendert. Dort laufen produktive HPO-Studien (DCRNN, MTGNN, WaveNet), die
nicht durch Aenderungen an gemeinsam genutzten Modulen gestoert werden duerfen.

### Was daraus benutzt wird

| Baustein | Zeile | Rolle bei uns |
|---|---|---|
| `GLU` | 251 | unveraendert |
| `GRN` | 273 | unveraendert |
| `VariableSelectionNetwork` | 450 | unveraendert, aber auf EINEN Strom angewandt |
| `InterpretableMultiHeadAttention` | 344 | unveraendert, jedoch ohne kausale Maske |
| `TFT` | 547 | **nicht** benutzt - ersetzt durch `TFTImputer` |

### Warum `TFT` selbst nicht passt

Die Vorlage trennt `observed` (nur Vergangenheit, Laenge `lookback`) von
`known` (Vergangenheit + Zukunft, Laenge `lookback + horizon`) und sagt die
`horizon` Schritte *nach* dem Lookback vorher. Das ist Forecasting.

Bei Imputation gibt es diese Trennung nicht: das gesamte Zeitfenster ist
beobachtet, die Luecken sind maskiert, und die Zielstunden liegen *innerhalb*
des Fensters statt dahinter. Messwerte vor UND nach der Luecke sind legitim
verfuegbar - nachgemessen ist genau das der groesste Hebel (Experiment 2:
bei einer 6-h-Luecke R2 0.887 mit Messkontext gegen 0.870 ohne).

Deshalb ein eigener Kopf und ein eigener Encoder, aber dieselben Bausteine.

---

## `mtgnn_forecasting.py`

| | |
|---|---|
| Quelle | `~/Work/forecasting_framework/geostatistics/mtgnn/model.py` |
| Commit | `4f832ec` |
| Kopiert am | 2026-08-13 |
| MD5 | `353f0187e6215a1e338da4404770d887` |

**Liegt als Referenz, wird NICHT importiert.** Die Datei importiert auf
Modulebene `geostatistics.shared.nwp_gat` und `geostatistics.homo_sampler`,
die es hier nicht gibt - ein `import` scheitert also schon beim Laden.

Die drei benoetigten Bausteine sind in `solar_bc/gnn_imputer.py` nachgeschrieben,
mit Zuschreibung an dieser Stelle. Das war ohnehin noetig, weil
`DilatedInception` fuer Imputation geaendert werden muss:

    Forecasting:  F.pad(x, (pad, 0))            strikt kausal, links gepolstert
    Imputation:   F.pad(x, (pad//2, pad-pad//2)) symmetrisch, zweiseitig

Das ist das exakte Gegenstueck zu `attn_mask=None` beim TFT: Ein
Imputationsmodell darf und soll die Zukunft sehen, weil sie im Betrieb
vorliegt. Nachgemessen kostet Kausalitaet beim TFT 8 Skillpunkte bei einer
1-h-Luecke (results/exp_tft_ablation.csv, Variante "kausal").

Nicht uebernommen: `HomoNWPAttentionLayer` (GATv2 NWP->Station) und die
Kurrikulum-/Horizont-Logik. Erstere waere interessant - sie ist die bessere
Struktur fuer die ERA5-Gitterpunkte als unsere flachen Kanaele -, haengt aber
am Sampler des anderen Projekts.
