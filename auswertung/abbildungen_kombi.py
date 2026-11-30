"""Kombinierte Abbildungen: eine Datei, ein Feld je Ressource.

Die AMS-Vorgabe "eine Abbildung je Datei" heisst: das Nebeneinander von Wind
und Solar muss IN der PDF passieren, nicht per LaTeX-Minipage. Jede Funktion
hier nimmt mehrere (Spezifikation, Zwischenstand)-Paare und zeichnet je
Ressource ein Feld — gleiche y-Achse (Skill ist dimensionslos), eigener
Nenner je Feld im Titel, damit niemand Wind- gegen Solarzahlen liest, als
waeren sie gegen dieselbe Referenz gerechnet.

Regeln wie in abbildungen.py: eine Achse je Feld, Farbe fest je Verfahren
plus Strichart und Marker, Text nie in Seriefarbe.
"""

from __future__ import annotations

import os



def _legende(ax, **kw):
    """Legende des Feldes, ab sechs Eintraegen zweispaltig.

    Siehe Kommentar in scripts/legende_zweispaltig.py: mit acht Verfahren
    verdeckt ein einspaltiger Kasten im Perkins-Bild genau die Kurven, die er
    benennt.
    """
    griffe, namen = ax.get_legend_handles_labels()
    if not namen:
        return None
    kw.setdefault("fontsize", 7)
    if len(namen) >= 6:
        kw["ncol"] = 2
        kw.setdefault("columnspacing", 1.0)
        kw.setdefault("handlelength", 1.4)
    return ax.legend(griffe, namen, **kw)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import kennzahlen as kz
from . import stil
from .sammeln import _stationsmerkmale
from . import karten
from .tabellen import STRATUM_ORDNUNG, _lade


def _kurzname(spec) -> str:
    return {"Wind speed": "Wind speed", "Global horizontal irradiance": "GHI",
            "Diffuse horizontal irradiance": "DHI"}.get(spec.titel, spec.titel)


def _panel_titel(spec) -> str:
    return f"{_kurzname(spec)} (skill vs. {spec.referenz})"


def _titel(spec, spalten: int) -> str:
    """Ab vier Feldern IN EINER REIHE nur der Kurzname, sonst der volle Titel.

    Massgeblich ist die Spaltenzahl, nicht die Feldzahl: im 2x2-Raster ist
    jedes Feld halb so breit wie die Seite und traegt den Nenner problemlos.
    """
    return _kurzname(spec) if spalten > 3 else _panel_titel(spec)


def _raster(n: int, hoehe_eine: float, hoehe_zwei: float):
    """(Zeilen, Spalten, Bildhoehe) fuer n Felder.

    Vier Felder kommen als 2x2, alles andere in eine Reihe. Vier Felder
    nebeneinander lassen jedem ein Viertel der Seitenbreite; das reicht
    weder fuer den Titel noch fuer eine eigene Legende.
    """
    zeilen = 2 if n == 4 else 1
    spalten = int(np.ceil(n / zeilen))
    return zeilen, spalten, (hoehe_eine if zeilen == 1 else hoehe_zwei)


def _graue_direkt_beschriften(ax, spec, x_letzte, y_letzte) -> None:
    """Serien ohne Farbslot (die graue Referenzlinie, bei Solar rohes ERA5)
    stehen nicht in der Legende und brauchen eine Direktbeschriftung."""
    ax.annotate(f"raw ERA5", (x_letzte, y_letzte), xytext=(0, -8),
                textcoords="offset points", ha="right", va="top",
                fontsize=7, color=stil.GRAU)


def _x_stratum(strata, fenster_stunden):
    return np.array([fenster_stunden if s == "voll" else float(s)
                     for s in strata])


# ---------------------------------------------------------------------------
def kombi_skill(paare, breite=None, hoehe_eine=2.6, legenden=None):
    """Skill gegen Lueckenlaenge, ein Feld je Ressource, gemeinsame y-Achse.

    `breite` und `hoehe_eine` setzen die Bildmasse, `legenden` erlaubt je
    Ressource eine feste Legendenecke. Ohne diese Argumente ist das Ergebnis
    bitgleich zum bisherigen Stand.
    """
    zeilen, spalten, hoehe = _raster(len(paare), hoehe_eine, 5.0)
    fig, achsen = plt.subplots(zeilen, spalten, sharey=True,
                               figsize=(breite or stil.BREITE["zwei"], hoehe))
    achsen = np.atleast_1d(achsen).ravel()
    for k, (ax, (spec, zwischen)) in enumerate(zip(achsen, paare)):
        st = _lade(zwischen, "kennzahlen_station")
        md = kz.median_ueber_stationen(st, ["stratum"], spec.referenz)
        strata = [s for s in STRATUM_ORDNUNG if s in set(md["stratum"])]
        x = _x_stratum(strata, spec.fenster_stunden)
        ax.axhline(0.0, color=stil.GRAU, lw=0.9, ls=(0, (1, 2)), zorder=1)
        for v in spec.verfahren_reihenfolge:
            if v == spec.referenz:
                continue
            d = md[md["verfahren"] == v].set_index("stratum")
            if d.empty:
                continue
            y = np.array([d["skill"].get(s, np.nan) for s in strata])
            lo = np.array([d["skill_q25"].get(s, np.nan) for s in strata])
            hi = np.array([d["skill_q75"].get(s, np.nan) for s in strata])
            stl = stil.kurvenstil(v)
            gut = np.isfinite(y)
            if v == "Model":
                ax.fill_between(x[gut], lo[gut], hi[gut], color=stl["color"],
                                alpha=0.15, lw=0, zorder=2)
            ax.plot(x[gut], y[gut], label=v, zorder=3, ms=2.8, **stl)
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([s if s != "voll" else "full" for s in strata])
        ax.minorticks_off()
        ax.set_xlim(x[0] * 0.8, x[-1] * 1.6)
        ax.set_title(_titel(spec, spalten), fontsize=7.5)
        if k // spalten == zeilen - 1:
            ax.set_xlabel("gap length (h)")
        if k % spalten == 0:
            ax.set_ylabel("skill")
        # EIGENE Legende je Feld. Die Verfahren heissen je Ressource anders -
        # Boosting gegen Nachbar-KNN, lineare gegen Bogeninterpolation -, und
        # eine gemeinsame Legende benennte die Kurven der uebrigen Felder
        # falsch.
        # Schriftgroesse: die Tafel wird mit 33 pc = 396 pt eingebunden und
        # ist 396 pt breit gezeichnet, laeuft also 1:1 in den Satz. Was hier
        # steht, steht auch im Druck - unter 7 pt ist es dort nicht mehr
        # lesbar, und 5.5 pt waren es nicht.
        # "best" deckte im GHI-Feld genau den Absturz der Interpolation zu,
        # also den Befund des Felds. Wer eine feste Ecke uebergibt, umgeht das.
        _legende(ax, loc=(legenden or {}).get(spec.name, "best"))
    fig.tight_layout()
    return fig


def kombi_rand(paare):
    """Skill gegen Randabstand, ein Feld je Ressource.

    Die Frage hinter dem Nebeneinander: reicht der eigene Messkanal bei
    Strahlung anders weit als bei Wind? Der Tagesgang setzt die Nachtstunden
    auf null zurueck, die Autokorrelation ist eine andere — hier steht der
    gemessene Unterschied.
    """
    zeilen, spalten, hoehe = _raster(len(paare), 2.6, 5.0)
    fig, achsen = plt.subplots(zeilen, spalten, sharey=False,
                               figsize=(stil.BREITE["zwei"], hoehe))
    achsen = np.atleast_1d(achsen).ravel()
    erstes = True
    for k, (ax, (spec, zwischen)) in enumerate(zip(achsen, paare)):
        ps = _lade(zwischen, "kennzahlen_position")
        d = kz.kennzahlen(ps)
        d = kz.mit_skill(d, spec.referenz, ["stratum", "rand_abstand"])
        strata = [s for s in ["6", "12", "24"] if s in set(d["stratum"])]
        toene = plt.get_cmap(stil.SEQUENTIELL)(
            np.linspace(0.45, 0.9, len(strata)))
        werte = []
        for farbe, sx in zip(toene, strata):
            g = d[(d["stratum"] == sx) & (d["verfahren"] == "Model")]
            g = g.sort_values("rand_abstand")
            stunden = (g["rand_abstand"] + 1) * spec.schritt_min / 60.0
            ax.plot(stunden, g["skill"], color=farbe, marker="o", ms=2.6,
                    label=f"$L$ = {sx} h", zorder=3)
            werte.append(g["skill"])
        voll = d[(d["stratum"] == "voll") & (d["verfahren"] == "Model")]
        boden = np.nan
        if not voll.empty:
            boden = float(kz.mit_skill(
                kz.kennzahlen(kz.summiere(
                    ps.query("stratum=='voll'"), ["stratum", "verfahren"])),
                spec.referenz, ["stratum"])
                .query("verfahren=='Model'")["skill"].iloc[0])
            ax.axhline(boden, color=stil.GRAU, lw=0.9, ls="--", zorder=2)
            if erstes:
                ax.annotate("context-free floor", (0.97, boden),
                            xycoords=("axes fraction", "data"),
                            xytext=(0, -7), textcoords="offset points",
                            ha="right", fontsize=7, color=stil.GRAU)
                erstes = False
        alle = pd.concat(werte)
        unten = min(float(alle.min()), boden if np.isfinite(boden) else np.inf)
        ax.set_ylim(unten - 0.02, float(alle.max()) + 0.02)
        ax.set_title(_titel(spec, spalten), fontsize=7.5)
        if k // spalten == zeilen - 1:
            ax.set_xlabel("distance to nearest observed step (h)")
        if k % spalten == 0:
            ax.set_ylabel("skill")
        _legende(ax, loc="upper right", title=None)
    fig.tight_layout()
    return fig


def kombi_karte(paare, stratum: str = "6"):
    """Skill je Station im Raum, ein Feld je Ressource, eigene Farbskala.

    Eigene Skala je Feld ist Absicht: die Nenner unterscheiden sich, eine
    gemeinsame Skala wuerde Vergleichbarkeit vorspiegeln, die es zwischen
    den Ressourcen nicht gibt. Sequentiell, ein Farbton, hell -> dunkel.
    """
    # Ab vier Ressourcen zwei Reihen: eine Deutschlandkarte ist hoeher als
    # breit, in einem Viertel der Seitenbreite bleibt von ihr nichts uebrig.
    zeilen, spalten, hoehe = _raster(len(paare), 3.1, 6.3)
    fig, achsen = plt.subplots(zeilen, spalten,
                               figsize=(stil.BREITE["zwei"], hoehe))
    achsen = np.atleast_1d(achsen).ravel()
    ringe = karten.deutschland()
    for k, (ax, (spec, zwischen)) in enumerate(zip(achsen, paare)):
        karten.zeichne_umriss(ax, ringe)
        st = _lade(zwischen, "kennzahlen_station")
        st = st[st["stratum"] == stratum]
        d = kz.mit_skill(kz.kennzahlen(st), spec.referenz,
                         ["stratum", "station_id"])
        d = d[d["verfahren"] == "Model"].join(
            karten.ergaenze_koordinaten(_stationsmerkmale(spec)),
            on="station_id")
        # ECHTE Spannweite, nicht das 2/98-Perzentil. Die Perzentilgrenzen
        # klemmten die Enden ab, und die Skala widersprach damit den im Text
        # genannten Stationsextremen (Wind 0.33 bis 0.84 gegen einen Balken
        # von 0.35 bis 0.78). Wer clippt, muss es an den Balken schreiben -
        # billiger ist, nicht zu clippen.
        vmin = float(np.nanmin(d["skill"]))
        vmax = float(np.nanmax(d["skill"]))
        # Rampe erst ab hellem Blau: bei Weiss beginnend verschwanden die
        # schwaechsten Stationen im Papier innerhalb des Landesumrisses.
        # Grauer statt weisser Rand: er trennt die Punkte weiterhin, macht
        # aber auch den hellsten noch als Punkt sichtbar.
        farbskala = stil.sequentiell(0.28)
        hoch = d["hoehe"].to_numpy(float) >= 700.0
        p = ax.scatter(d.loc[~hoch, "lon"], d.loc[~hoch, "lat"],
                       c=d.loc[~hoch, "skill"], cmap=farbskala, s=10,
                       edgecolor=stil.GRAU, linewidth=0.2,
                       vmin=vmin, vmax=vmax, zorder=3)
        # Gipfelstationen als Dreieck, dasselbe Symbol wie in der
        # Stationskarte. Der Text betrachtet sie eigens; ohne Symbol war in
        # der Ergebniskarte nicht zu sehen, welche Punkte gemeint sind.
        if hoch.any():
            ax.scatter(d.loc[hoch, "lon"], d.loc[hoch, "lat"],
                       c=d.loc[hoch, "skill"], cmap=farbskala, s=22,
                       marker="^", edgecolor=stil.GRAU, linewidth=0.3,
                       vmin=vmin, vmax=vmax, zorder=4)
        ax.set_aspect(1 / np.cos(np.deg2rad(float(d["lat"].mean()))))
        # Fester Ausschnitt: sonst richtet sich jedes Feld nach seinen
        # eigenen Stationen, und die vier Karten haetten verschiedene
        # Massstaebe, obwohl sie dasselbe Land zeigen.
        ax.set_xlim(5.4, 15.6)
        ax.set_ylim(47.0, 55.4)
        # Im 2x2-Raster ist wieder Platz fuer den Nenner im Titel.
        ax.set_title(_titel(spec, spalten), fontsize=7.5)
        if k // spalten == zeilen - 1:
            ax.set_xlabel("longitude ($^\\circ$E)")
        if k % spalten == 0:
            ax.set_ylabel("latitude ($^\\circ$N)")
        if hoch.any():
            # Eigener Griff in Neutralgrau: der Legendeneintrag eines
            # farbkodierten scatter erbt sonst den Farbwert des ersten
            # Punktes und war bei GHI fast weiss.
            griff = plt.Line2D([], [], marker="^", ls="none", ms=4,
                               color=stil.GRAU, mec=stil.GRAU)
            ax.legend([griff], ["station at 700 m and above"],
                      loc="upper left", fontsize=7, handletextpad=0.2,
                      borderpad=0.3)
        cb = fig.colorbar(p, ax=ax, fraction=0.05, pad=0.03)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7)
        # Der Balken deckt jetzt die volle Stationsspannweite ab, und das
        # steht auch dran - sonst bleibt offen, ob die Enden geklemmt sind.
        cb.set_label("skill, $L$ = %s h (full station range)" % stratum,
                     fontsize=7)
    fig.tight_layout()
    return fig


def kombi_pss(paare, breite=None, hoehe_eine=2.4, legenden=None):
    """Perkins Skill Score (je Station, Median) gegen Lueckenlaenge."""
    zeilen, spalten, hoehe = _raster(len(paare), hoehe_eine, 5.0)
    fig, achsen = plt.subplots(zeilen, spalten, sharey=True,
                               figsize=(breite or stil.BREITE["zwei"], hoehe))
    achsen = np.atleast_1d(achsen).ravel()
    for k, (ax, (spec, zwischen)) in enumerate(zip(achsen, paare)):
        v = _lade(zwischen, "verteilung")
        p = kz.perkins_median(v, ["stratum", "verfahren"])
        strata = [s for s in STRATUM_ORDNUNG if s in set(p["stratum"])]
        x = np.arange(len(strata))
        # Anders als beim Skill bleibt die Referenzquelle hier drin: der
        # Perkins-Wert misst keine Verbesserung GEGEN sie, sondern die
        # Verteilungstreue jeder Reihe fuer sich. Die Tabelle fuehrt sie
        # ohnehin.
        for vf in spec.verfahren_reihenfolge:
            pp = p[p["verfahren"] == vf].set_index("stratum")
            if pp.empty:
                continue
            y = [pp["pss"].get(s, np.nan) for s in strata]
            stl = stil.kurvenstil(vf)
            ax.plot(x, y, label=vf, zorder=3, ms=2.8, **stl)
        ax.set_xticks(x)
        ax.set_xticklabels([s if s != "voll" else "full" for s in strata])
        ax.set_title(_kurzname(spec), fontsize=7.5)
        if k // spalten == zeilen - 1:
            ax.set_xlabel("gap length (h)")
        if k % spalten == 0:
            ax.set_ylabel("Perkins skill score")
        # Deckender Kasten (stil.setze_stil) und feste Ecke: mit loc="best"
        # landete die Legende der DHI-Tafel genau auf der ERA5-Bezugslinie,
        # die dann quer durch den Eintrag "Model" lief.
        # "best" statt einer festen Ecke: mit acht Verfahren ist der
        # Kasten so gross, dass jede feste Ecke im Perkins-Bild eine
        # Kurve verdeckt; matplotlib sucht die am wenigsten belegte.
        _legende(ax, loc=(legenden or {}).get(spec.name, "best"))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
GRUPPENFARBE = {"Wind": "#0072B2", "Irradiance": "#C1272D"}


def _gruppe(spec) -> str:
    return "Wind" if spec.name.startswith("wind") else "Irradiance"


def stationskarte(paare):
    """Das Messnetz je Ressource, ein Feld je Stationsmenge.

    Nicht die Ergebniskarte - die zeigt den Skill je Station -, sondern die
    Ausgangslage: wo ueberhaupt gemessen wird. Ressourcen mit identischer
    Stationsmenge, Geschwindigkeit und Richtung sowie GHI und DHI, teilen
    sich ein Feld; sonst stuende dieselbe Punktwolke zweimal da.
    """
    gesehen, felder = [], []
    for spec, zwischen in paare:
        ids = frozenset(_lade(zwischen, "kennzahlen_station")["station_id"])
        if ids in gesehen:
            continue
        gesehen.append(ids)
        felder.append((spec, sorted(ids)))

    ringe = karten.deutschland()
    fig, achsen = plt.subplots(1, len(felder),
                               figsize=(stil.BREITE["zwei"], 3.4))
    for ax, (spec, ids) in zip(np.atleast_1d(achsen), felder):
        m = karten.ergaenze_koordinaten(_stationsmerkmale(spec).reindex(ids))
        m = m.dropna(subset=["lat", "lon"])
        gr = _gruppe(spec)
        karten.zeichne_umriss(ax, ringe)
        hoch = m["hoehe"] >= 700.0
        ax.scatter(m.loc[~hoch, "lon"], m.loc[~hoch, "lat"], s=7,
                   color=GRUPPENFARBE[gr], edgecolor="white", linewidth=0.2,
                   zorder=3, label="%d below 700 m" % int((~hoch).sum()))
        if hoch.any():
            # Die Gipfelstationen tragen den Terrainfehler der Reanalyse und
            # werden im Text mehrfach eigens betrachtet; sie bekommen deshalb
            # ein eigenes Symbol statt einer eigenen Farbe.
            ax.scatter(m.loc[hoch, "lon"], m.loc[hoch, "lat"], s=16,
                       marker="^", color=GRUPPENFARBE[gr], edgecolor="white",
                       linewidth=0.3, zorder=4,
                       label="%d at 700 m and above" % int(hoch.sum()))
        ax.set_aspect(1 / np.cos(np.deg2rad(float(m["lat"].mean()))))
        titel = "Wind" if gr == "Wind" else "Irradiance"
        ax.set_title("%s, %d stations" % (titel, len(m)), fontsize=7.5)
        ax.set_xlabel("longitude ($^\\circ$E)")
        ax.set_xlim(5.4, 15.6)
        ax.set_ylim(47.0, 55.4)
        # Oben links liegt die Nordsee, also leere Flaeche. Unten links lag
        # die Legende ueber Schwarzwald und Alpenrand - genau ueber den
        # Gipfelstationen, die sie erklaert.
        ax.legend(loc="upper left", fontsize=7, handletextpad=0.3,
                  borderpad=0.3)
    np.atleast_1d(achsen)[0].set_ylabel("latitude ($^\\circ$N)")
    fig.tight_layout()
    return fig


def richtung(spec, zwischen, stratum_rose: str = "voll",
             stratum_klasse: str = "6"):
    """Windrichtung: Sektorhaeufigkeit und Winkelfehler nach Windklasse.

    Links die Richtungsverteilung ueber alle Stationen im voll maskierten
    Fenster - dort ist keine eigene Messung sichtbar, die Verteilung stammt
    also allein aus den Kovariaten. Rechts der Fehler dort, wo er zaehlt:
    nach Windgeschwindigkeit geschnitten, denn ein Winkelfehler bei Flaute
    kostet nichts und bei Starkwind alles.
    """
    fig = plt.figure(figsize=(stil.BREITE["zwei"], 3.1))
    axp = fig.add_subplot(1, 2, 1, projection="polar")
    axb = fig.add_subplot(1, 2, 2)

    v = _lade(zwischen, "verteilung")
    v = v[v["stratum"] == stratum_rose]
    n_bins = int(v["bin"].max()) + 1
    theta = np.deg2rad((np.arange(n_bins) + 0.5) * 360.0 / n_bins)
    zu = np.r_[np.arange(n_bins), 0]          # Kreis schliessen

    beob = v[v["verfahren"] == "Model"].groupby("bin")["n_obs"].sum()
    beob = (beob / beob.sum()).reindex(range(n_bins), fill_value=0.0).to_numpy()
    axp.set_theta_zero_location("N")
    axp.set_theta_direction(-1)
    axp.fill(theta[zu], beob[zu], color=stil.HELLGRAU, zorder=1,
             label="Measured")
    gezeigt = [beob]
    for vf in ("Model", "ERA5"):
        g = v[v["verfahren"] == vf].groupby("bin")["n_modell"].sum()
        if g.empty:
            continue
        y = (g / g.sum()).reindex(range(n_bins), fill_value=0.0).to_numpy()
        gezeigt.append(y)
        stl = stil.kurvenstil(vf)
        axp.plot(theta[zu], y[zu], lw=1.1, zorder=3, label=vf,
                 color=stl["color"], linestyle=stl["linestyle"])
    # Radiale Skala MIT Zahlen. Ohne sie war aus der Rose keine Haeufigkeit
    # abzulesen, sie zeigte nur noch eine Form; aufgetragen ist der Anteil
    # der Positionen je 22.5-Grad-Sektor, gleichverteilt waeren 6.25 %.
    spitze = float(np.nanmax(np.concatenate(gezeigt))) * 100.0
    obergrenze = spitze * 1.06
    # Schrittweite so, dass drei bis vier Ringe herauskommen: fest 4 % hatte
    # bei einer Spitze von 12.0 % auf 16 % aufgerundet, und die Rose sass
    # dann als kleiner Fleck in einem viel zu weiten Kreis.
    schritt = next(x for x in (1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0)
                   if obergrenze / x <= 4.5)
    ringe_pz = np.arange(schritt, obergrenze + 1e-9, schritt)
    axp.set_rlim(0.0, obergrenze / 100.0)
    axp.set_yticks(ringe_pz / 100.0)
    axp.set_yticklabels(["%g%%" % r for r in ringe_pz], fontsize=7)
    # Nordost ist der leerste Sektor dieser Verteilung; dort stoeren die
    # Radiuszahlen keine Kurve.
    axp.set_rlabel_position(45)
    axp.set_xticks(np.deg2rad([0, 90, 180, 270]))
    axp.set_xticklabels(["N", "E", "S", "W"], fontsize=7)
    axp.grid(color=stil.HELLGRAU, lw=0.4)
    axp.legend(loc="lower left", bbox_to_anchor=(-0.30, -0.14), fontsize=7,
               handletextpad=0.4)

    kl = _lade(zwischen, "kennzahlen_klasse")
    kl = kl[kl["stratum"] == stratum_klasse]
    d = kz.kennzahlen(kz.summiere(kl, ["wertklasse", "verfahren"]))
    labels = [k[2] for k in spec.wertklassen]
    reihen = [vf for vf in spec.verfahren_reihenfolge
              if vf in set(d["verfahren"])]
    x = np.arange(len(labels))
    breite = 0.8 / max(len(reihen), 1)
    for i, vf in enumerate(reihen):
        g = d[d["verfahren"] == vf].set_index("wertklasse")["rmse"]
        y = [g.get(l, np.nan) for l in labels]
        axb.bar(x + (i - (len(reihen) - 1) / 2) * breite, y, breite * 0.92,
                label=vf, color=stil.FARBEN.get(vf, stil.GRAU),
                edgecolor="white", linewidth=0.3, zorder=3)
    axb.set_xticks(x)
    axb.set_xticklabels(labels, fontsize=7)
    axb.set_xlabel("wind speed (m s$^{-1}$)")
    axb.set_ylabel("angular RMSE ($^\\circ$)")
    axb.legend(fontsize=7, handlelength=1.2, handletextpad=0.4)

    # Der Kopfraum muss die zweizeilige Ueberschrift UND das aeussere
    # Richtungslabel "N" der Polarachse fassen.
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    # Ueberschriften ERST NACH dem Layout und in Figurkoordinaten. Eine
    # Polarachse ist hoeher als eine kartesische; ax.set_title haengt an der
    # jeweiligen Achsenbox, und die beiden Ueberschriften standen deshalb
    # sichtbar verschieden hoch.
    oben = max(a.get_position().y1 for a in (axp, axb))
    for a, t in ((axp, "Direction frequency,\nfully masked window"),
                 (axb, "Error by wind class,\n%s h gap" % stratum_klasse)):
        b = a.get_position()
        fig.text(0.5 * (b.x0 + b.x1), oben + 0.12, t, ha="center",
                 va="bottom", fontsize=8)
    return fig


def alle(paare, ausgabe: str, modus: str) -> list[str]:
    stil.setze_stil()
    gemacht: list[str] = []
    ziel = os.path.join(ausgabe, "pictures")
    os.makedirs(ziel, exist_ok=True)
    # Seit dem 2x2-Raster traegt jedes Feld seine eigene Legende, und die
    # Windrichtung laeuft ueberall mit. Vorher war sie aus Skill- und
    # Verteilungsabbildung ausgeschlossen, weil eine gemeinsame Legende ihre
    # Kurven falsch benannt haette.
    aufgaben = [("fig00karte", lambda: stationskarte(paare)),
                ("fig01kombi", lambda: kombi_skill(paare)),
                ("fig02kombi", lambda: kombi_rand(paare)),
                ("fig03kombi", lambda: kombi_karte(paare)),
                ("fig05kombi", lambda: kombi_pss(paare))]
    for spec, zwischen in paare:
        if spec.name == "wind_dir":
            aufgaben.append(("fig06richtung",
                             lambda s=spec, z=zwischen: richtung(s, z)))
            break
    for kurz, f in aufgaben:
        try:
            fig = f()
            pfad = os.path.join(ziel, "%s%s.pdf" % (kurz, modus))
            fig.savefig(pfad)
            plt.close(fig)
            gemacht.append("  %s" % os.path.relpath(pfad, ausgabe))
        except Exception as e:
            gemacht.append("  %s: FEHLER %s: %s" % (kurz, type(e).__name__, e))
    return ["kombi / " + modus + ":"] + gemacht
