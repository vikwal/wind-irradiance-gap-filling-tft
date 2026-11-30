"""wind_bc - Lueckenfuellung der DWD-Windgeschwindigkeit aus ERA5.

Vorlage ist `solar_bc` im selben Repo; die Disziplin ist dieselbe wie dort
gegenueber `era5_bc`: jede Abweichung wird dokumentiert, mit Begruendung und
mit der Messung, die sie stuetzt (wind/docs/).

Was aus solar_bc UNVERAENDERT wiederverwendet wird, statt kopiert zu werden:

  solar_bc.folds        Faltenzuordnung ueber (Station, Tag)-Hash. Bewusst
                        DIESELBE Funktion und derselbe Seed wie bei Solar,
                        damit eine Station in beiden Projekten in derselben
                        Falte liegt und die Ergebnisse Station fuer Station
                        vergleichbar sind.
  solar_bc.tft_imputer  TFTImputer ist bereits ueber `n_targets` und `kausal`
                        parametrisiert und enthaelt nichts Strahlungsspezifisches.
                        Der Konsistenzterm in imputations_loss (dhi <= ghi)
                        ist durch `pred.shape[-1] >= 2` und w_konsistenz=0
                        inert. Eine Kopie wuerde nur auseinanderdriften.
  solar_bc.vendor       TFT-Bausteine, unveraendert (siehe HERKUNFT.md dort).

Eigen ist alles, was die Zielgroesse beruehrt: `config`, `data`, `windows`.
"""
