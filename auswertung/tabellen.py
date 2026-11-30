"""Stufe 2b: LaTeX-Fragmente fuer das Paper.

Geschrieben werden reine `tabular`-Umgebungen ohne `\\begin{table}`, damit
Bildunterschrift und Platzierung im Manuskript stehen und nicht hier. Die
Dateien gehen unveraendert nach `Renewables_Imputation/tables/`.

AMS-Vorgabe: keine Farbe, keine Schattierung, keine Unterstreichung.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import kennzahlen as kz
from .spezifikation import Spezifikation

STRATUM_ORDNUNG = ["1", "3", "6", "12", "24", "voll"]


def _lade(zwischen: str, name: str) -> pd.DataFrame:
    return pd.read_parquet(os.path.join(zwischen, f"{name}.parquet"))


def _sortiere(d: pd.DataFrame, spec: Spezifikation) -> pd.DataFrame:
    d = d.copy()
    d["_s"] = pd.Categorical(d["stratum"], STRATUM_ORDNUNG, ordered=True)
    d["_v"] = pd.Categorical(d["verfahren"], spec.verfahren_reihenfolge,
                             ordered=True)
    return d.sort_values(["_v", "_s"]).drop(columns=["_s", "_v"])


def _zahl(x: float, nk: int = 3) -> str:
    return "---" if not np.isfinite(x) else f"{x:.{nk}f}"


def tab_skill(spec: Spezifikation, zwischen: str) -> str:
    """Skill je Lueckenlaenge und Verfahren, beide Aggregationen.

    Die Kernaussage des Papiers steht in dieser Tabelle: die punktweisen
    Verfahren sind ueber die Lueckenlaenge flach, die kontextabhaengigen
    brechen weg, und das Modell faellt langsam ab statt zu kippen.
    """
    st = _lade(zwischen, "kennzahlen_station")
    gp = kz.gepoolt(st, ["stratum"], spec.referenz)
    md = kz.median_ueber_stationen(st, ["stratum"], spec.referenz)
    gp = _sortiere(gp, spec).set_index(["verfahren", "stratum"])["skill"]
    md = _sortiere(md, spec).set_index(["verfahren", "stratum"])["skill"]

    strata = [s for s in STRATUM_ORDNUNG
              if s in st["stratum"].unique()]
    kopf = " & ".join(["$L$ (h)"] + [s if s != "voll" else "full"
                                     for s in strata])
    zeilen = [r"\begin{tabular}{l" + "r" * len(strata) + "}", r"\toprule",
              kopf + r" \\", r"\midrule",
              r"\multicolumn{%d}{l}{\emph{Median over stations}} \\"
              % (len(strata) + 1)]
    for block, quelle in ((r"\emph{Median over stations}", md),
                          (r"\emph{Pooled over positions}", gp)):
        if block.endswith(r"Pooled over positions}"):
            zeilen += [r"\midrule",
                       r"\multicolumn{%d}{l}{%s} \\" % (len(strata) + 1, block)]
        for v in spec.verfahren_reihenfolge:
            if v == spec.referenz:
                continue
            werte = [_zahl(quelle.get((v, s), np.nan)) for s in strata]
            zeilen.append(f"{v} & " + " & ".join(werte) + r" \\")
    zeilen += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(zeilen)


def tab_klassen(spec: Spezifikation, zwischen: str, stratum: str = "6") -> str:
    """Skill nach Werteklasse und Hoehenlage.

    Der Grund fuer die Kreuzung: der Rangfolgenwechsel der punktweisen
    Verfahren bei Starkwind sitzt ausschliesslich im Flachland. Wer ueber
    alle Stationen aggregiert, sieht ihn nicht.
    """
    kl = _lade(zwischen, "kennzahlen_klasse")
    kl = kl[kl["stratum"] == stratum]
    # refklasse wird hier wegsummiert; der Gegenschnitt steht in
    # tab_klassen_ref (forecaster's dilemma, Review 2.2).
    d = kz.kennzahlen(kz.summiere(kl, ["hoehenklasse", "wertklasse", "verfahren"]))
    d = kz.mit_skill(d, spec.referenz, ["hoehenklasse", "wertklasse"])
    hk = [k[2] for k in spec.hoehenklassen]
    wk = [k[2] for k in spec.wertklassen]
    p = d.pivot_table(index="verfahren", columns=["hoehenklasse", "wertklasse"],
                      values="skill", observed=True)

    zeilen = [r"\begin{tabular}{l" + "r" * (len(hk) * len(wk)) + "}",
              r"\toprule"]
    kopf1 = ["", ] + [r"\multicolumn{%d}{c}{%s}" % (len(wk), h) for h in hk]
    zeilen.append(" & ".join(kopf1) + r" \\")
    zeilen.append(" ".join(r"\cmidrule(lr){%d-%d}" % (2 + i * len(wk),
                                                      1 + (i + 1) * len(wk))
                           for i in range(len(hk))))
    zeilen.append(" & ".join([(spec.klassen_titel or spec.titel).split()[0]]
                             + wk * len(hk)) + r" \\")
    zeilen.append(r"\midrule")
    for v in spec.verfahren_reihenfolge:
        if v == spec.referenz or v not in p.index:
            continue
        werte = [_zahl(p.loc[v].get((h, w), np.nan), 3) for h in hk for w in wk]
        zeilen.append(f"{v} & " + " & ".join(werte) + r" \\")
    zeilen += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(zeilen)


def tab_klassen_ref(spec: Spezifikation, zwischen: str,
                    stratum: str = "6") -> str:
    """Wie tab_klassen, aber nach der REFERENZKLASSE geschnitten.

    Der Schnitt nach der Beobachtung beguenstigt in Extremklassen, wer
    ueberschaetzt (Lerch et al. 2017). Die Referenzquelle ist immer
    verfuegbar; steht die Rangfolge in beiden Schnitten, ist der Einwand
    erledigt."""
    kl = _lade(zwischen, "kennzahlen_klasse")
    kl = kl[kl["stratum"] == stratum]
    d = kz.kennzahlen(kz.summiere(kl, ["hoehenklasse", "refklasse", "verfahren"]))
    d = kz.mit_skill(d, spec.referenz, ["hoehenklasse", "refklasse"])
    hk = [k[2] for k in spec.hoehenklassen]
    wk = [k[2] for k in spec.wertklassen]
    p = d.pivot_table(index="verfahren", columns=["hoehenklasse", "refklasse"],
                      values="skill", observed=True)
    zeilen = [r"\begin{tabular}{l" + "r" * (len(hk) * len(wk)) + "}",
              r"\toprule"]
    kopf1 = ["", ] + [r"\multicolumn{%d}{c}{%s}" % (len(wk), h) for h in hk]
    zeilen.append(" & ".join(kopf1) + r" \\")
    zeilen.append(" ".join(r"\cmidrule(lr){%d-%d}" % (2 + i * len(wk),
                                                      1 + (i + 1) * len(wk))
                           for i in range(len(hk))))
    zeilen.append(" & ".join([spec.referenz + " class"] + wk * len(hk)) + r" \\")
    zeilen.append(r"\midrule")
    for v in spec.verfahren_reihenfolge:
        if v == spec.referenz or v not in p.index:
            continue
        werte = [_zahl(p.loc[v].get((h, w), np.nan), 3) for h in hk for w in wk]
        zeilen.append(f"{v} & " + " & ".join(werte) + r" \\")
    zeilen += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(zeilen)


def tab_mbe(spec: Spezifikation, zwischen: str) -> str:
    """MBE je Schicht, Median ueber Stationen — der Denhard-Check: waechst
    der Bias mit der Lueckenlaenge?"""
    st = _lade(zwischen, "kennzahlen_station")
    md = kz.median_ueber_stationen(st, ["stratum"], spec.referenz)
    strata = [s for s in STRATUM_ORDNUNG if s in set(md["stratum"])]
    pv = md.pivot_table(index="verfahren", columns="stratum", values="mbe")
    zeilen = [r"\begin{tabular}{l" + "r" * len(strata) + "}", r"\toprule",
              " & ".join(["$L$ (h)"] + [s if s != "voll" else "full"
                                        for s in strata]) + r" \\",
              r"\midrule"]
    for vf in spec.verfahren_reihenfolge:
        if vf == spec.referenz or vf not in pv.index:
            continue
        zeilen.append(f"{vf} & " + " & ".join(
            _zahl(pv.loc[vf].get(s, np.nan), 2) for s in strata) + r" \\")
    zeilen += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(zeilen)


def tab_pss(spec: Spezifikation, zwischen: str) -> str:
    """Perkins Skill Score je Schicht, je Station gerechnet, Median."""
    v = _lade(zwischen, "verteilung")
    p = kz.perkins_median(v, ["stratum", "verfahren"])
    strata = [s for s in STRATUM_ORDNUNG if s in p["stratum"].unique()]
    pv = p.pivot_table(index="verfahren", columns="stratum", values="pss")
    zeilen = [r"\begin{tabular}{l" + "r" * len(strata) + "}", r"\toprule",
              " & ".join(["$L$ (h)"] + [s if s != "voll" else "full"
                                        for s in strata]) + r" \\",
              r"\midrule"]
    for vf in spec.verfahren_reihenfolge:
        if vf not in pv.index:
            continue
        zeilen.append(f"{vf} & " + " & ".join(
            _zahl(pv.loc[vf].get(s, np.nan)) for s in strata) + r" \\")
    zeilen += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(zeilen)


def tab_ablation(spec_a: Spezifikation, zwischen_a: str,
                 spec_b: Spezifikation, zwischen_b: str,
                 name_a: str = "Speed and direction targets",
                 name_b: str = "Speed target only") -> str:
    """Ein Verfahren ("Model") aus zwei Laeufen nebeneinander.

    Gedacht fuer die Richtungs-Ablation: dasselbe Modell mit und ohne die
    Richtung als zweites Ziel, beide Aggregationen, plus Differenz. Beide
    Laeufe muessen denselben Skill-Nenner haben, sonst ist die Differenz
    keine. Die Faltenstreuung steht NICHT hier (die Zwischentabellen sind
    ueber Falten summiert), sondern in den metriken-Dateien der Laeufe.
    """
    if spec_a.referenz != spec_b.referenz:
        raise SystemExit("Ablation: verschiedene Skill-Nenner "
                         f"({spec_a.referenz} gegen {spec_b.referenz})")
    reihen = {}
    strata = None
    for key, spec, zw in (("a", spec_a, zwischen_a), ("b", spec_b, zwischen_b)):
        st = _lade(zw, "kennzahlen_station")
        gp = kz.gepoolt(st, ["stratum"], spec.referenz)
        md = kz.median_ueber_stationen(st, ["stratum"], spec.referenz)
        reihen[key] = (
            md[md["verfahren"] == "Model"].set_index("stratum")["skill"],
            gp[gp["verfahren"] == "Model"].set_index("stratum")["skill"])
        s_ = [s for s in STRATUM_ORDNUNG if s in set(st["stratum"])]
        strata = s_ if strata is None else [s for s in strata if s in s_]
    kopf = " & ".join(["$L$ (h)"] + [s if s != "voll" else "full"
                                     for s in strata])
    zeilen = [r"\begin{tabular}{l" + "r" * len(strata) + "}", r"\toprule",
              kopf + r" \\", r"\midrule"]
    for i, block in enumerate((r"\emph{Median over stations}",
                               r"\emph{Pooled over positions}")):
        if i:
            zeilen.append(r"\midrule")
        zeilen.append(r"\multicolumn{%d}{l}{%s} \\" % (len(strata) + 1, block))
        a, b = reihen["a"][i], reihen["b"][i]
        zeilen.append(f"{name_a} & " + " & ".join(
            _zahl(a.get(s, np.nan)) for s in strata) + r" \\")
        zeilen.append(f"{name_b} & " + " & ".join(
            _zahl(b.get(s, np.nan)) for s in strata) + r" \\")
        diff = []
        for s in strata:
            d = a.get(s, np.nan) - b.get(s, np.nan)
            diff.append("---" if not np.isfinite(d) else f"{d:+.3f}")
        zeilen.append("Difference & " + " & ".join(diff) + r" \\")
    zeilen += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(zeilen)


def alle(spec: Spezifikation, zwischen: str, ausgabe: str,
         modus: str) -> list[str]:
    ziel = os.path.join(ausgabe, "tables")
    os.makedirs(ziel, exist_ok=True)
    gemacht = []
    for kurz, bauer in (("skill", tab_skill), ("klassen", tab_klassen),
                        ("klassenref", tab_klassen_ref), ("mbe", tab_mbe),
                        ("pss", tab_pss)):
        pfad = os.path.join(ziel, f"tab_{kurz}_{spec.name}_{modus}.tex")
        with open(pfad, "w") as f:
            f.write(bauer(spec, zwischen) + "\n")
        gemacht.append(f"  {os.path.relpath(pfad, ausgabe)}")
    return [f"{spec.name} / {modus}: Tabellen"] + gemacht
