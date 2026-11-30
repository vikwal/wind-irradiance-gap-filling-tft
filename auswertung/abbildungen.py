"""Stufe 2a: die Abbildungen des Papiers.

Jede Abbildung beantwortet genau eine Frage; steht keine Frage dahinter, ist
sie eine Tabelle. Die Reihenfolge folgt der Beweisfuehrung:

    fig01  Bricht der Stand der Praxis wirklich weg, und faengt das Modell ihn?
    fig02  Woher kommt der Gewinn - wie zerfaellt er mit dem Abstand zum Rand?
    fig03  Wo steht das Modell gut und wo schlecht? (Karte)
    fig04  Haelt es auch in den Klassen, in denen Regressionen brechen?
    fig05  Trifft es die Verteilung, nicht nur den Erwartungswert?

Regeln, die durchgaengig gelten: eine Achse (nie zwei y-Skalen), Farbe fest je
Verfahren und zusaetzlich Strichart und Marker, Legende bei mehr als einer
Serie, Gitter zurueckhaltend, Text nie in Seriefarbe.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import kennzahlen as kz
from . import stil
from .sammeln import _stationsmerkmale
from .spezifikation import Spezifikation
from .tabellen import STRATUM_ORDNUNG, _lade


def _x_stratum(strata: list[str], fenster: int) -> np.ndarray:
    """`voll` als Punkt hinter der laengsten Schicht auftragen."""
    return np.array([fenster if s == "voll" else float(s) for s in strata])


def _hoehenklassen_titel(spec: Spezifikation) -> dict[str, str]:
    """Label der Hoehenklasse -> Label MIT Schwelle.

    "lowland", "hills", "summits" sind im Papier nirgends definiert; die
    Schwellen stehen nur in der Spezifikation. Wer die Tafel ohne den Text
    liest, muss sie an der Tafel finden.
    """
    # Ausgeschrieben statt mit Relationszeichen: "--" waere in einer
    # Matplotlib-Beschriftung ein doppelter Bindestrich und kein Halbgeviert,
    # und die Wortform deckt sich mit der Stationskarte ("below 700 m",
    # "at 700 m and above").
    aus = {}
    for unten, oben, label in spec.hoehenklassen:
        if unten <= 0:
            aus[label] = f"{label} (below {oben:g} m)"
        elif oben >= 4000:
            aus[label] = f"{label} ({unten:g} m and above)"
        else:
            aus[label] = f"{label} ({unten:g} to {oben:g} m)"
    return aus


def _speichere(fig, ausgabe: str, name: str, gemacht: list[str]) -> None:
    ziel = os.path.join(ausgabe, "pictures")
    os.makedirs(ziel, exist_ok=True)
    pfad = os.path.join(ziel, f"{name}.pdf")
    fig.savefig(pfad)
    plt.close(fig)
    gemacht.append(f"  {os.path.relpath(pfad, ausgabe)}")


# ---------------------------------------------------------------------------
def fig_skill(spec: Spezifikation, zwischen: str):
    """Skill gegen Lueckenlaenge, Median ueber Stationen mit Quartilsband.

    Die Aussage steht in den Steigungen: die punktweisen Verfahren sind flach,
    weil sie nur den Wert derselben Stunde sehen; Interpolation und Persistenz
    stuerzen ab; das Modell faellt langsam. Der Schnittpunkt von Interpolation
    und Modell ist die Lueckenlaenge, ab der der Stand der Praxis nicht mehr
    traegt.
    """
    st = _lade(zwischen, "kennzahlen_station")
    md = kz.median_ueber_stationen(st, ["stratum"], spec.referenz)
    strata = [s for s in STRATUM_ORDNUNG if s in set(md["stratum"])]
    x = _x_stratum(strata, spec.fenster_stunden)

    fig, ax = plt.subplots(figsize=(stil.BREITE["zweidrittel"], 2.6))
    ax.axhline(0.0, color=stil.GRAU, lw=1.0, ls=(0, (1, 2)), zorder=1)
    ax.annotate(f"uncorrected {spec.referenz}", (x[0], 0.0),
                xytext=(1, 4), textcoords="offset points",
                ha="left", va="bottom", color=stil.GRAU, fontsize=7)
    for v in spec.verfahren_reihenfolge:
        if v == spec.referenz:
            continue
        d = md[md["verfahren"] == v].set_index("stratum")
        if d.empty:
            continue
        y = np.array([d["skill"].get(s, np.nan) for s in strata])
        lo = np.array([d["skill_q25"].get(s, np.nan) for s in strata])
        hi = np.array([d["skill_q75"].get(s, np.nan) for s in strata])
        s = stil.kurvenstil(v)
        gut = np.isfinite(y)
        # Quartilsband nur fuer das Modell. Vier ueberlagerte Baender waeren
        # Matsch, und die Streuung ueber Stationen ist genau dort die Frage.
        if v == "Model":
            ax.fill_between(x[gut], lo[gut], hi[gut], color=s["color"],
                            alpha=0.15, lw=0, zorder=2,
                            label="Model, interquartile range over stations")
        ax.plot(x[gut], y[gut], label=v, zorder=3, **s)
        # Direktbeschriftung am rechten Ende der jeweils laengsten Schicht.
        j = np.where(gut)[0]
        if len(j):
            ax.annotate(v, (x[j[-1]], y[j[-1]]), xytext=(4, 0),
                        textcoords="offset points", va="center",
                        fontsize=7, color=stil.TINTE)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([s if s != "voll" else "full" for s in strata])
    ax.minorticks_off()
    ax.set_xlabel("gap length (h)")
    ax.set_ylabel(f"skill against {spec.referenz}")
    ax.set_xlim(x[0] * 0.9, x[-1] * 3.4)
    # Keine Legende: jede Kurve traegt ihre Beschriftung direkt, dazu eine
    # eigene Strichart. Identitaet haengt damit nicht an der Farbe, und die
    # kleine Flaeche bleibt lesbar.
    fig.tight_layout()
    return fig


def fig_rand(spec: Spezifikation, zwischen: str):
    """Skill gegen den Abstand zur naechsten beobachteten Kante.

    Das ist die Abbildung, die nur dieser Aufbau liefern kann: `pos_in_luecke`
    steht in den Reihen, also laesst sich messen, WIE der Kontext zerfaellt
    statt nur DASS er zerfaellt. Der Wert am rechten Rand ist der
    kontextfreie Boden - alles, was die Kovariaten allein tragen.
    """
    ps = _lade(zwischen, "kennzahlen_position")
    d = kz.kennzahlen(ps)
    d = kz.mit_skill(d, spec.referenz, ["stratum", "rand_abstand"])
    strata = [s for s in ["6", "12", "24"] if s in set(d["stratum"])]
    if not strata:
        raise ValueError("keine passenden Strata fuer fig_rand")

    fig, ax = plt.subplots(figsize=(stil.BREITE["zweidrittel"], 2.6))
    # Keine Nulllinie: diese Abbildung fragt nach der Zerfallsform, nicht
    # danach, ob die Referenz geschlagen wird. Das steht in fig01.
    # Eine Kurve je Schicht, nur fuer das Modell. Mehr Verfahren in derselben
    # Achse waeren nicht lesbar; die Baselines stehen in fig01.
    toene = plt.get_cmap(stil.SEQUENTIELL)(np.linspace(0.45, 0.9, len(strata)))
    for farbe, s in zip(toene, strata):
        g = d[(d["stratum"] == s) & (d["verfahren"] == "Model")]
        g = g.sort_values("rand_abstand")
        stunden = (g["rand_abstand"] + 1) * spec.schritt_min / 60.0
        ax.plot(stunden, g["skill"], color=farbe, marker="o",
                ms=3, label=f"$L$ = {s} h", zorder=3)
    boden = np.nan
    voll = d[(d["stratum"] == "voll") & (d["verfahren"] == "Model")]
    if not voll.empty:
        boden = float(kz.mit_skill(
            kz.kennzahlen(kz.summiere(
                _lade(zwischen, "kennzahlen_position").query("stratum=='voll'"),
                ["stratum", "verfahren"])),
            spec.referenz, ["stratum"]).query("verfahren=='Model'")["skill"].iloc[0])
        ax.axhline(boden, color=stil.GRAU, lw=1.0, ls="--", zorder=2)
        ax.annotate("context-free floor (fully masked window)",
                    (spec.schritt_min / 60.0, boden), xytext=(2, 3),
                    textcoords="offset points", fontsize=7, color=stil.GRAU)
    ax.set_xlabel("distance to the nearest observed step (h)")
    ax.set_ylabel(f"skill against {spec.referenz}")
    ax.legend(loc="upper right", title="gap length")
    werte = d[(d["verfahren"] == "Model") & (d["stratum"].isin(strata))]["skill"]
    unten, oben = float(werte.min()), float(werte.max())
    ax.set_ylim(min(unten, boden) - 0.03, oben + 0.03)
    fig.tight_layout()
    return fig


def fig_karte(spec: Spezifikation, zwischen: str, stratum: str = "6"):
    """Skill je Station im Raum, plus die Abhaengigkeit von der Hoehe.

    Zwei Felder, eine Achse je Feld. Links wo, rechts warum: bei Wind faellt
    der Skill mit der Stationshoehe zusammen, weil der ERA5-Fehler dort am
    groessten und am systematischsten ist.
    """
    st = _lade(zwischen, "kennzahlen_station")
    st = st[st["stratum"] == stratum]
    d = kz.mit_skill(kz.kennzahlen(st), spec.referenz, ["stratum", "station_id"])
    d = d[d["verfahren"] == "Model"]
    m = _stationsmerkmale(spec)
    d = d.join(m, on="station_id")

    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(stil.BREITE["zwei"], 2.9),
        gridspec_kw={"width_ratios": [1.0, 0.85]})
    p = a1.scatter(d["lon"], d["lat"], c=d["skill"], cmap=stil.SEQUENTIELL,
                   s=14, edgecolor="white", linewidth=0.3,
                   vmin=np.nanpercentile(d["skill"], 2),
                   vmax=np.nanpercentile(d["skill"], 98), zorder=3)
    a1.set_xlabel("longitude ($^\\circ$E)")
    a1.set_ylabel("latitude ($^\\circ$N)")
    a1.set_aspect(1 / np.cos(np.deg2rad(float(d["lat"].mean()))))
    cb = fig.colorbar(p, ax=a1, fraction=0.046, pad=0.02)
    cb.set_label(f"skill, $L$ = {stratum} h")
    cb.outline.set_visible(False)

    a2.scatter(d["hoehe"], d["skill"], s=12, color=stil.FARBEN["Model"],
               alpha=0.75, edgecolor="white", linewidth=0.3, zorder=3)
    a2.set_xlabel("station elevation (m)")
    a2.set_ylabel(f"skill against {spec.referenz}")
    a2.set_xscale("symlog", linthresh=100)
    fig.tight_layout()
    return fig


def fig_klassen(spec: Spezifikation, zwischen: str, stratum: str = "6",
                breite=None, hoehe: float = 2.6, legende: bool = True):
    """Skill nach Werteklasse, getrennt nach Hoehenlage.

    Die Frage dahinter ist die Varianzdeflation: eine Kleinste-Quadrate-
    Abbildung verliert systematisch Varianz und faellt an den Raendern der
    Verteilung zurueck. Wenn der Kontext das aufhebt, muss das Modell auch in
    der obersten Klasse vorn liegen - und zwar im Flachland, wo der Effekt
    ueberhaupt sichtbar ist.
    """
    kl = _lade(zwischen, "kennzahlen_klasse")
    kl = kl[kl["stratum"] == stratum]
    d = kz.kennzahlen(kz.summiere(kl, ["hoehenklasse", "wertklasse", "verfahren"]))
    d = kz.mit_skill(d, spec.referenz, ["hoehenklasse", "wertklasse"])
    hk = [k[2] for k in spec.hoehenklassen]
    wk = [k[2] for k in spec.wertklassen]
    serien = [v for v in spec.verfahren_reihenfolge if v != spec.referenz]

    schwelle = _hoehenklassen_titel(spec)

    fig, achsen = plt.subplots(1, len(hk), sharey=True,
                               figsize=(breite or stil.BREITE["zwei"], hoehe))
    x = np.arange(len(wk))
    balken = 0.8 / len(serien)
    for ax, h in zip(np.atleast_1d(achsen), hk):
        g = d[d["hoehenklasse"] == h]
        for i, v in enumerate(serien):
            gg = g[g["verfahren"] == v].set_index("wertklasse")
            y = [gg["skill"].get(w, np.nan) for w in wk]
            # Ohne diesen Test bekommt ein Verfahren, das fuer diese Klassen
            # gar nicht gerechnet wurde, einen Legendeneintrag ohne Balken.
            if not np.any(np.isfinite(y)):
                continue
            ax.bar(x + (i - (len(serien) - 1) / 2) * balken, y, balken * 0.88,
                   color=stil.FARBEN.get(v, stil.GRAU), label=v, zorder=3)
        ax.axhline(0.0, color=stil.GRAU, lw=0.8, zorder=2)
        ax.set_title(schwelle.get(h, h), fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(wk, rotation=0)
        ax.set_xlabel(f"{(spec.klassen_titel or spec.titel).lower()} "
                      f"({spec.klassen_einheit or spec.einheit})")
    np.atleast_1d(achsen)[0].set_ylabel(f"skill against {spec.referenz}")
    if legende:
        griffe, namen = np.atleast_1d(achsen)[0].get_legend_handles_labels()
        fig.legend(griffe, namen, loc="upper center", ncol=len(namen),
                   bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(rect=(0, 0, 1, 0.93))
    else:
        # Ohne eigene Legende: die Farbkonvention gilt im ganzen Paper und
        # steht schon unter der Skillabbildung. Zwei identische Legenden auf
        # zwei Abbildungen kosten Seitenhoehe und sagen dasselbe.
        fig.tight_layout()
    return fig


def fig_verteilung(spec: Spezifikation, zwischen: str, stratum: str = "6"):
    """Verteilungstreue: Vorhersageverteilung gegen Messverteilung.

    RMSE und Verteilung sind zwei verschiedene Fragen. Ein Verfahren kann im
    Mittel genau sein und die Verteilung trotzdem stauchen; im Ertrag zaehlt
    aber die Verteilung. Links die Dichten, rechts der Perkins Skill Score
    ueber die Schichten.
    """
    v = _lade(zwischen, "verteilung")
    kanten = pd.read_csv(os.path.join(zwischen, "bins.csv"))["kante"].to_numpy()
    mitte = 0.5 * (kanten[:-1] + kanten[1:])
    # Dichten gepoolt ueber Stationen (Anschauung), PSS je Station (Metrik).
    g = (v[v["stratum"] == stratum]
         .groupby(["verfahren", "bin"], observed=True)[["n_modell", "n_obs"]]
         .sum().reset_index())

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(stil.BREITE["zwei"], 2.5),
                                 gridspec_kw={"width_ratios": [1.15, 1.0]})
    obs = (g[g["verfahren"] == "Model"].set_index("bin")
           .reindex(range(len(mitte))).fillna(0.0))
    a1.fill_between(mitte, obs["n_obs"] / max(obs["n_obs"].sum(), 1), color=stil.GRAU,
                    alpha=0.25, lw=0, zorder=2, label="Measurement")
    for vf in spec.verfahren_reihenfolge:
        if vf == spec.referenz:
            continue
        gg = (g[g["verfahren"] == vf].set_index("bin")
              .reindex(range(len(mitte))).fillna(0.0))
        if gg["n_modell"].sum() == 0:
            continue
        s = stil.kurvenstil(vf)
        s.pop("marker", None)
        a1.plot(mitte, gg["n_modell"] / gg["n_modell"].sum(), label=vf,
                zorder=3, **s)
    # Die Bins reichen bis zur Obergrenze der letzten Werteklasse, die Daten
    # nicht. Ohne Beschnitt waere die Dichte ein Strich am linken Rand.
    anteil = np.cumsum(obs["n_obs"].to_numpy(float))
    anteil /= max(anteil[-1], 1.0)
    a1.set_xlim(kanten[0], float(mitte[np.searchsorted(anteil, 0.9995)]))
    a1.set_xlabel(f"{spec.titel.lower()} ({spec.einheit})")
    a1.set_ylabel("relative frequency")
    a1.legend(loc="upper right")

    p = kz.perkins_median(v, ["stratum", "verfahren"])
    strata = [s for s in STRATUM_ORDNUNG if s in set(p["stratum"])]
    x = np.arange(len(strata))
    for vf in spec.verfahren_reihenfolge:
        if vf == spec.referenz:
            continue
        pp = p[p["verfahren"] == vf].set_index("stratum")
        y = [pp["pss"].get(s, np.nan) for s in strata]
        st = stil.kurvenstil(vf)
        a2.plot(x, y, label=vf, zorder=3, **st)
    a2.set_xticks(x)
    a2.set_xticklabels([s if s != "voll" else "full" for s in strata])
    a2.set_xlabel("gap length (h)")
    a2.set_ylabel("Perkins skill score")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
def alle(spec: Spezifikation, zwischen: str, ausgabe: str, modus: str,
         fenster: int | None = None) -> list[str]:
    stil.setze_stil()
    gemacht: list[str] = []
    bauer = [("fig01", lambda: fig_skill(spec, zwischen)),
             ("fig02", lambda: fig_rand(spec, zwischen)),
             ("fig03", lambda: fig_karte(spec, zwischen)),
             ("fig04", lambda: fig_klassen(spec, zwischen)),
             ("fig05", lambda: fig_verteilung(spec, zwischen))]
    for kurz, f in bauer:
        try:
            _speichere(f(), ausgabe, f"{kurz}{spec.name}{modus}", gemacht)
        except Exception as e:                    # eine Abbildung darf nicht
            gemacht.append(f"  {kurz}: FEHLER {type(e).__name__}: {e}")
    return [f"{spec.name} / {modus}: Abbildungen"] + gemacht
