"""Rohdaten -> tidy Stundenframe je Station, plus Qualitaetspruefung.

Analogon zu era5_bc/data.py, andere Zielgroesse. Kein Trainings-/
Evaluationssplit (docs/offene_punkte.md Abschnitt 1): Norm-Stats werden ueber
den vollen Zeitraum gefittet, nicht nur auf einem Trainingsfenster.

Reihenfolge je Station (docs/plan.md WP1):
    1. Messung: to_numeric, * unit_factor, resample(label=right, closed=right)
    2. Solarcache: k_c, f_dir, dhi_era5, lw_cre ableiten
    3. Met-Cache (falls wind_features): dew_dep ableiten
    4. Tagmaske ghi_clear > day_mask_ghi_clear_min
    5. Zielspalten fuer ALLE Zielformen (die HPO waehlt spaeter)
    6. y_valid_ghi / y_valid_dhi = Messung vorhanden UND Tagmaske UND
       Plausibilitaet

dhi_era5 = ghi - bhi wird UNVERAENDERT nach Spezifikation berechnet, ohne
Guard. Das ist bewusst so belassen, weil data/baseline_93.csv (die
Referenz fuer das Abnahmekriterium) exakt so gerechnet ist - siehe die
Anmerkung zu n_dhi_era5_negative in _station_quality(). f_dir hat dagegen
einen Clip, weil das explizit in docs/plan.md Punkt 2 steht.
"""

import os

import numpy as np
import pandas as pd

from .config import (
    full_index,
    resolution,
    resolution_td,
    station_cams_path,
    station_era5_met_path,
    station_era5_solar_path,
    station_obs_path,
)

# Wie eine ERA5-Spalte auf ein feineres Raster kommt. Nach Semantik, nicht
# pauschal (docs/aufloesung_30min.md §3):
#
#   INTERVALL  Mittel ueber [t-1h, t]. Der Stundenwert IST das Mittel der
#              Haelften und damit ohne Zusatzwissen auch die beste Schaetzung
#              jeder einzelnen -> auf beide Haelften wiederholen. Lineares
#              Interpolieren waere hier falsch: es verschoebe den Tagesgang
#              und braeche die Energieerhaltung.
#   MOMENT     Wert ZUM Zeitpunkt t -> linear dazwischen.
#
# Unbekannte Spalten sind ein Fehler, kein Sonderfall: eine neue Kovariate
# soll nicht stillschweigend die falsche Regel erben.
ERA5_INTERVALL = {"ghi", "bhi", "ghi_clear", "bhi_clear", "toa", "lw_down",
                  "lw_down_clear", "dhi_era5", "lw_cre", "k_c", "f_dir"}
ERA5_MOMENT = {"albedo", "cloud_total", "cloud_low", "cloud_mid", "cloud_high",
               "water_vapour", "temp_2m", "pressure", "dew_point_2m", "dew_dep"}


def load_obs(cfg: dict, sid: str) -> pd.DataFrame:
    """ghi_obs/dhi_obs in W/m2 auf dem konfigurierten Raster.

    Fallstricke 1-3 aus docs/daten.md: Einheit, Intervallende, object-dtype.
    Bei 30 Minuten ist ein Zielwert das Mittel aus DREI 10-Minuten-Werten,
    bei einer Stunde aus sechs -- in beiden Faellen exakt, weil 10 min beide
    Raster teilt.

    Mitgefuehrt wird `n_obs_ghi`/`n_obs_dhi`: wie viele 10-Minuten-Werte
    tatsaechlich beigetragen haben. Gemittelt wird ueber die VORHANDENEN,
    nicht nur ueber vollstaendige Intervalle -- so war es vor dem Umbau, und
    davon haengt die Reproduktion von data/baseline_93.csv ab. docs/daten.md
    behauptet an einer Stelle, eine Stunde gelte nur bei allen sechs Werten
    als gueltig; der Code tat das nie. Die Zaehlspalte macht die Entscheidung
    nachtraeglich moeglich, ohne den Datensatz neu zu bauen.
    """
    raw = pd.read_parquet(station_obs_path(cfg, sid), columns=["ghi", "dhi"])
    obs = cfg["observations"]
    factor = obs["unit_factor"]
    ghi = pd.to_numeric(raw["ghi"], errors="coerce") * factor
    dhi = pd.to_numeric(raw["dhi"], errors="coerce") * factor
    kw = dict(label=obs["resample_label"], closed=obs["resample_closed"])
    freq = resolution(cfg)
    r_ghi, r_dhi = ghi.resample(freq, **kw), dhi.resample(freq, **kw)
    return pd.DataFrame({
        "ghi_obs": r_ghi.mean(),
        "dhi_obs": r_dhi.mean(),
        "n_obs_ghi": r_ghi.count().astype("int16"),
        "n_obs_dhi": r_dhi.count().astype("int16"),
    })


# Altname, damit vorhandene Aufrufer nicht brechen.
load_obs_hourly = load_obs


def load_cams(cfg: dict, sid: str) -> pd.DataFrame:
    """CAMS auf dem Zielraster, Praefix `cams_`. Leer, wenn die Datei fehlt.

    Der Rohbestand liegt in 15 Minuten. Weil die Parquet-Spalten bereits
    mittlere Leistung in W/m2 sind (nicht Wh je Intervall), ist die
    Aggregation auf 30 Minuten das MITTEL der beiden Viertelstunden, nicht
    ihre Summe -- beide Intervalle sind gleich lang. Verlangt werden alle
    Teilintervalle; ein halbes Intervall waere ein zu kleiner Wert und damit
    schlimmer als eine Luecke.
    """
    pfad = station_cams_path(cfg, sid)
    if not os.path.exists(pfad):
        return pd.DataFrame()
    return cams_auf_raster(pd.read_parquet(pfad), cfg).add_prefix("cams_")


def cams_auf_raster(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """15-Minuten-CAMS auf das Zielraster, OHNE Praefix.

    Herausgeloest aus load_cams (2026-08-20), damit die Ringpunkte des
    Nachbarschaftsversuchs (CAMS/ingest/extract_cams_punkte_parquet.py)
    dieselbe Umsetzung benutzen statt einer zweiten Abschrift. Die
    Rasterumsetzung ist genau die Sorte Dreizeiler, die in diesem Projekt
    schon einmal dreifach dastand und dabei auseinanderlief
    (docs/auftrag_runde2.md R2, lueckendatei).

    Verhalten unveraendert: Mittel statt Summe, weil die Parquet-Spalten
    bereits mittlere Leistung in W/m2 sind; alle Teilintervalle werden
    verlangt, ein halbes waere ein zu kleiner Wert und damit schlimmer als
    eine Luecke.
    """
    quelle = pd.Timedelta("15min")
    ziel = resolution_td(cfg)
    if ziel < quelle:
        raise ValueError(f"resolution {resolution(cfg)} ist feiner als CAMS")
    n_soll = int(ziel / quelle)
    if n_soll > 1:
        r = df.resample(resolution(cfg), label="right", closed="right")
        df = r.mean().where(r.count() == n_soll)
    return df


def auf_raster(df: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Stundenframe auf ein feineres Raster, spaltenweise nach Semantik.

    Bei gleichem Raster ist das ein blosses reindex und damit bitgleich zum
    Stand vor dem Umbau.

    Oeffentlich (kein Unterstrich), weil solar_bc.windows dieselbe Funktion
    fuer den ERA5-Gittercache wiederverwendet (docs/auftrag_windows_30min.md
    Aufgabe B2) - eine zweite Variante war explizit nicht gewollt.
    """
    unbekannt = set(df.columns) - ERA5_INTERVALL - ERA5_MOMENT
    if unbekannt:
        raise ValueError(
            f"Kovariaten ohne Regel fuer die Rasterumsetzung: "
            f"{sorted(unbekannt)}. In ERA5_INTERVALL oder ERA5_MOMENT "
            f"eintragen, siehe docs/aufloesung_30min.md §3.")
    if df.index.equals(idx):
        return df

    teile = []
    intervall = [c for c in df.columns if c in ERA5_INTERVALL]
    if intervall:
        # Rechtsbuendige Zeitstempel: 10:30 liegt im Stundenintervall (10, 11],
        # das auf 11:00 lautet. ceil trifft genau das.
        t = df[intervall].reindex(idx.ceil("1h"))
        t.index = idx
        teile.append(t)
    moment = [c for c in df.columns if c in ERA5_MOMENT]
    if moment:
        vereint = df[moment].reindex(df.index.union(idx))
        t = vereint.interpolate(method="time", limit_area="inside").reindex(idx)
        teile.append(t)
    return pd.concat(teile, axis=1)[list(df.columns)]


# Altname, damit vorhandene Aufrufer nicht brechen.
_auf_raster = auf_raster


def load_era5_solar(cfg: dict, sid: str) -> pd.DataFrame:
    """Solarcache plus abgeleitete Groessen (docs/plan.md Punkt 2,
    docs/modell.md Abschnitt 5)."""
    df = pd.read_parquet(station_era5_solar_path(cfg, sid))
    df["k_c"] = np.where(df["ghi_clear"] > 0, df["ghi"] / df["ghi_clear"], np.nan)
    f_dir = np.where(df["ghi"] > 0, df["bhi"] / df["ghi"], np.nan)
    df["f_dir"] = np.clip(f_dir, 0.0, 1.0)
    df["dhi_era5"] = df["ghi"] - df["bhi"]
    df["lw_cre"] = df["lw_down"] - df["lw_down_clear"]
    return df


def load_era5_met(cfg: dict, sid: str) -> pd.DataFrame:
    """Met-Cache plus Taupunktdifferenz. Nur wenn
    dynamic_covariates.wind_features true ist."""
    df = pd.read_parquet(
        station_era5_met_path(cfg, sid),
        columns=["temp_2m", "pressure", "dew_point_2m"],
    )
    df["dew_dep"] = df["temp_2m"] - df["dew_point_2m"]
    return df


def bsrn_limits(cfg: dict, toa: pd.Series, doy: np.ndarray,
                key: str) -> np.ndarray:
    """Grenzwert nach BSRN / Long & Shi (2006):  a * E0n * mu0**1.2 + b.

    Referenz ist die Astronomie, nicht ERA5 - das ist der ganze Punkt. Die
    frueheren max_clearsky_index: 1.2 haben gegen ERA5s ghi_clear geprueft und
    damit dessen Modellunsicherheit (31 km, klimatologisches Aerosol) in den
    Massstab geholt; sie stammten ausserdem aus einer Nebenbemerkung und waren
    nie nachgemessen. Nachgemessen verwarfen sie 2.69 % der Tagstunden, davon
    waren 0.18 % tatsaechlich auffaellig.

    mu0 kommt gratis aus dem Cache: toa = E0n * mu0.
    """
    qc = cfg["qc"]
    a, b = qc[key]
    e0n = qc["solar_constant"] * (1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0))
    mu0 = np.clip(toa.to_numpy(float) / e0n, 0.0, 1.0)
    return a * e0n * mu0 ** 1.2 + b


def record_window(obs: pd.Series) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Erste und letzte tatsaechliche Messung. Alles ausserhalb ist kein Ziel:
    die Station war noch nicht in Betrieb bzw. bereits stillgelegt, dort gibt
    es nichts zu imputieren. Nachgemessen sind das 42 Randbloecke mit 202 486
    Stunden - 80 % alles Fehlenden - gegen 1043 echte innere Luecken mit
    49 054 Stunden."""
    da = obs.dropna()
    if da.empty:
        return None, None
    return da.index[0], da.index[-1]


def build_station_frame(cfg: dict, sid: str) -> tuple[pd.DataFrame, dict]:
    """Tidy Stundenframe ueber den vollen Zeitraum aus config.yaml, plus
    Qualitaetskennzahlen (dict, eine Zeile fuer results/wp1_quality_report.csv).
    """
    full = full_index(cfg)
    df = load_obs(cfg, sid).reindex(full).join(
        _auf_raster(load_era5_solar(cfg, sid), full)
    )
    df.index.name = "timestamp"
    df.insert(0, "station_id", sid)

    if cfg["dynamic_covariates"]["wind_features"]:
        df = df.join(_auf_raster(load_era5_met(cfg, sid), full))

    cams = load_cams(cfg, sid)
    if not cams.empty:
        df = df.join(cams.reindex(full))

    tgt = cfg["target"]
    # Tagmaske und QC-Schranken aus CAMS, wo vorhanden. Beide haengen an der
    # Astronomie bzw. am klaren Himmel und sind damit die zwei Stellen, an
    # denen das Stundenraster von ERA5 auf 30 Minuten wirklich schadet: als
    # Treppe schneiden sie die Auf- und Untergangshalbstunden falsch. CAMS
    # liefert ghi_clear und toa selbst in 15 Minuten, also echt aufgeloest.
    hat_cams = "cams_ghi_clear" in df.columns
    clear_ref = df["cams_ghi_clear"] if hat_cams else df["ghi_clear"]
    toa_ref = df["cams_toa"] if hat_cams else df["toa"]
    df["clear_ref"] = clear_ref
    df["toa_ref"] = toa_ref
    day_mask = clear_ref > tgt["day_mask_ghi_clear_min"]
    has_ghi_obs = df["ghi_obs"].notna()
    has_dhi_obs = df["dhi_obs"].notna()

    # --- Aufzeichnungsfenster: ausserhalb ist kein Ziel (config record_window)
    t0, t1 = record_window(df["ghi_obs"])
    if cfg.get("record_window", {}).get("enabled", True) and t0 is not None:
        im_fenster = (df.index >= t0) & (df.index <= t1)
    else:
        im_fenster = np.ones(len(df), dtype=bool)
    df["in_record_window"] = im_fenster

    # --- QC nach BSRN / Long & Shi (2006), Referenz ist die Astronomie
    doy = df.index.dayofyear.to_numpy()
    lim_ghi_rare = bsrn_limits(cfg, toa_ref, doy, "ghi_extremely_rare")
    lim_ghi_phys = bsrn_limits(cfg, toa_ref, doy, "ghi_physical_max")
    lim_dhi_rare = bsrn_limits(cfg, toa_ref, doy, "dhi_extremely_rare")
    lim_dhi_phys = bsrn_limits(cfg, toa_ref, doy, "dhi_physical_max")

    viol_ghi_qc = has_ghi_obs & (df["ghi_obs"] > lim_ghi_rare)
    viol_ghi_phys = has_ghi_obs & (df["ghi_obs"] > lim_ghi_phys)
    viol_dhi_qc = has_dhi_obs & (df["dhi_obs"] > lim_dhi_rare)
    viol_dhi_phys = has_dhi_obs & (df["dhi_obs"] > lim_dhi_phys)

    if tgt["enforce_dhi_le_ghi"]:
        viol_dhi_le_ghi = has_dhi_obs & has_ghi_obs & (df["dhi_obs"] > df["ghi_obs"])
    else:
        viol_dhi_le_ghi = pd.Series(False, index=full)

    df["day_mask"] = day_mask
    df["y_valid_ghi"] = (has_ghi_obs & day_mask & im_fenster & ~viol_ghi_qc)
    df["y_valid_dhi"] = (has_dhi_obs & day_mask & im_fenster
                         & ~viol_dhi_qc & ~viol_dhi_le_ghi)

    # Zielspalten fuer ALLE Zielformen (docs/modell.md Abschnitt 2) - die HPO
    # waehlt spaeter, deshalb muessen alle im Frame liegen. Rohe Ratios /
    # Differenzen, kein Clip (Gueltigkeit laeuft ueber die Masken, analog
    # era5_bc/data.py: "raw ratio; validity handled via mask").
    min_era5 = tgt["min_era5_ghi"]
    df["y_ghi_clearsky_index"] = np.where(
        df["ghi_clear"] > 0, df["ghi_obs"] / df["ghi_clear"], np.nan)
    df["y_ghi_scaling_factor"] = np.where(
        df["ghi"] >= min_era5, df["ghi_obs"] / df["ghi"], np.nan)
    df["y_ghi_residual"] = df["ghi_obs"] - df["ghi"]

    df["y_dhi_kd"] = np.where(
        df["ghi_obs"] > 0, df["dhi_obs"] / df["ghi_obs"], np.nan)
    df["y_dhi_direct_clearsky_index"] = np.where(
        df["ghi_clear"] > 0, df["dhi_obs"] / df["ghi_clear"], np.nan)
    df["y_dhi_direct_scaling_factor"] = np.where(
        df["dhi_era5"] >= min_era5, df["dhi_obs"] / df["dhi_era5"], np.nan)
    df["y_dhi_direct_residual"] = df["dhi_obs"] - df["dhi_era5"]
    # Vierte Zielform: absolut, ohne Skip-Verbindung auf ERA5. Gegenprobe zu
    # der Frage, ob die Reparametrisierung ueberhaupt etwas beitraegt - die
    # Kennlinienmessung (docs/status.md) legt nahe, dass ERA5s Beitrag nicht
    # in der Amplitude steckt.
    df["y_ghi_absolute"] = df["ghi_obs"]
    df["y_dhi_direct_absolute"] = df["dhi_obs"]

    quality = _station_quality(df, viol_ghi_qc, viol_ghi_phys, viol_dhi_qc,
                               viol_dhi_phys, viol_dhi_le_ghi, t0, t1)
    return df, quality


def has_measurements(df: pd.DataFrame) -> bool:
    """Stationsschnitt aus docs/daten.md: nur Stationen mit eigenen
    Messwerten sind Ziel (config stations.require_observations)."""
    return bool(df["ghi_obs"].notna().any())


def _baseline_metrics(prefix: str, obs: np.ndarray, pred: np.ndarray) -> dict:
    """RMSE/MAE/Bias/R2 wie era5_bc/metrics.py; bias = mean(pred - obs),
    positiv = Ueberschaetzung durch ERA5 (Konvention aus docs/validierung.md)."""
    if len(obs) < 2:
        return {f"{prefix}_n": len(obs), f"{prefix}_rmse": np.nan,
                f"{prefix}_mae": np.nan, f"{prefix}_bias": np.nan,
                f"{prefix}_r2": np.nan}
    resid = pred - obs
    ss_res = np.sum((obs - pred) ** 2)
    ss_tot = np.sum((obs - obs.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {
        f"{prefix}_n": int(len(obs)),
        f"{prefix}_rmse": float(np.sqrt(np.mean(resid ** 2))),
        f"{prefix}_mae": float(np.mean(np.abs(resid))),
        f"{prefix}_bias": float(np.mean(resid)),
        f"{prefix}_r2": float(r2),
    }


def _station_quality(df: pd.DataFrame, viol_ghi_qc: pd.Series,
                      viol_ghi_phys: pd.Series, viol_dhi_qc: pd.Series,
                      viol_dhi_phys: pd.Series, viol_dhi_le_ghi: pd.Series,
                      t0, t1) -> dict:
    """Eine Zeile fuer results/wp1_quality_report.csv: Abdeckung, verworfene
    Stunden je Regel, Baseline-Metriken (rohes ERA5 gegen Messung).

    Die Baseline-Metriken werden GENAUSO berechnet wie in data/baseline_93.csv
    (Tagstunden + vorhandene Messung, KEINE Plausibilitaetsfilterung,
    docs/validierung.md Abschnitt 3) - das ist die Referenz fuer das
    Abnahmekriterium und darf durch die neuen Plausibilitaetsregeln nicht
    verschoben werden.
    """
    n_hours = len(df)
    has_ghi_obs = df["ghi_obs"].notna()
    has_dhi_obs = df["dhi_obs"].notna()
    day_mask = df["day_mask"]

    # ERA5-seitige Auffaelligkeit, unabhaengig von der Messung: docs/daten.md
    # behauptet "bhi > ghi kommt in keiner einzigen Stunde vor" - nachgemessen
    # falsch bei seltenen Einzelstunden (GRIB-Interpolationsartefakt in fdir
    # bei tiefem Sonnenstand, siehe Abschlussbericht). Nur gezaehlt, nicht
    # gefiltert - dhi_era5 bleibt roh, s. Moduldoc oben.
    n_dhi_era5_negative = int((df["dhi_era5"] < 0).sum())

    base_ghi = df.loc[day_mask & has_ghi_obs, ["ghi_obs", "ghi"]].dropna()
    base_dhi = df.loc[day_mask & has_dhi_obs, ["dhi_obs", "dhi_era5"]].dropna()
    hat_cams = "cams_ghi" in df.columns

    out = {
        "station_id": df["station_id"].iloc[0],
        "n_hours": n_hours,
        "n_day_hours": int(day_mask.sum()),
        "coverage_ghi": float(has_ghi_obs.sum() / n_hours),
        "coverage_dhi": float(has_dhi_obs.sum() / n_hours),
        "n_ghi_obs": int(has_ghi_obs.sum()),
        "n_dhi_obs": int(has_dhi_obs.sum()),
        "record_start": None if t0 is None else str(t0),
        "record_end": None if t1 is None else str(t1),
        "n_in_record_window": int(df["in_record_window"].sum()),
        "n_viol_bsrn_ghi_rare": int(viol_ghi_qc.sum()),
        "n_viol_bsrn_ghi_physical": int(viol_ghi_phys.sum()),
        "n_viol_bsrn_dhi_rare": int(viol_dhi_qc.sum()),
        "n_viol_bsrn_dhi_physical": int(viol_dhi_phys.sum()),
        "n_viol_dhi_le_ghi": int(viol_dhi_le_ghi.sum()),
        "n_dhi_era5_negative": n_dhi_era5_negative,
        "n_valid_ghi": int(df["y_valid_ghi"].sum()),
        "n_valid_dhi": int(df["y_valid_dhi"].sum()),
    }
    out.update(_baseline_metrics("ghi", base_ghi["ghi_obs"].to_numpy(),
                                  base_ghi["ghi"].to_numpy()))
    out.update(_baseline_metrics("dhi", base_dhi["dhi_obs"].to_numpy(),
                                  base_dhi["dhi_era5"].to_numpy()))
    # CAMS als zweite Referenz. Seit 2026-08-18 ist es die Messlatte fuer den
    # Skill: es ist der beste frei verfuegbare Schaetzer, den man ohne unser
    # Modell haette. ERA5 laeuft als historische Anbindung weiter mit.
    if hat_cams:
        for ziel, spalte in (("ghi", "cams_ghi"), ("dhi", "cams_dhi")):
            b = df.loc[day_mask & df[f"{ziel}_obs"].notna(),
                       [f"{ziel}_obs", spalte]].dropna()
            out.update(_baseline_metrics(
                f"cams_{ziel}", b[f"{ziel}_obs"].to_numpy(),
                b[spalte].to_numpy()))
    return out


def compute_norm_stats(df: pd.DataFrame, cfg: dict) -> dict:
    """Mittelwert/Std je zu standardisierendem Feature (dynamic_covariates
    .scaled + met_scaled), ueber den VOLLEN Zeitraum - kein Trainings-/Eval-
    Split (docs/offene_punkte.md Abschnitt 1). Dimensionslose Groessen
    (unscaled) bleiben unangetastet, s. docs/modell.md Abschnitt 5."""
    feats = list(cfg["dynamic_covariates"]["scaled"])
    if cfg["dynamic_covariates"]["wind_features"]:
        feats += list(cfg["dynamic_covariates"]["met_scaled"])
    stats = {}
    for f in feats:
        s = df[f].dropna()
        assert len(s) > 0, f"{f}: keine Werte fuer Norm-Stats"
        stats[f] = {"mean": float(s.mean()), "std": float(s.std())}
    return stats
