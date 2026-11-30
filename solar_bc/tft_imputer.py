"""TFT fuer Imputation: zentriertes Fenster, maskierte Luecken.

Bausteine (GLU, GRN, VariableSelectionNetwork, InterpretableMultiHeadAttention)
kommen unveraendert aus solar_bc/vendor/tft_forecasting.py - siehe
solar_bc/vendor/HERKUNFT.md. Die Vorlage selbst (Klasse `TFT`) wird NICHT
benutzt und der Fremdcode NICHT bearbeitet.

Der Unterschied zur Vorlage in einem Satz: dort gibt es `observed`
(Vergangenheit) und `known` (Vergangenheit + Zukunft) und vorhergesagt werden
die `horizon` Schritte *danach*; hier ist das **gesamte Fenster beobachtet**,
die Luecken sind maskiert, und die Zielstunden liegen *innerhalb* des Fensters.

Daraus folgen drei konkrete Aenderungen:

1. **Ein Eingangsstrom statt zwei.** Alle Kovariaten - ERA5-Nachbarschaft,
   maskierte Messung, Maskenkanal, Zeitmerkmale - laufen durch dasselbe
   Variable-Selection-Netz. Die Trennung known/observed ergibt bei Imputation
   keinen Sinn mehr: ERA5 liegt ueberall vor, die Messung ueberall dort, wo
   keine Luecke ist.

2. **Bidirektionaler Encoder, Attention ohne kausale Maske.** Messwerte NACH
   der Luecke sind legitim verfuegbar und sind nachgemessen der groesste
   Hebel: bei einer 6-h-Luecke R2 0.887 mit Messkontext gegen 0.870 ohne
   (Experiment 2, results/exp_context.csv). Ein kausales Modell wuerde die
   Haelfte davon wegwerfen. Entspricht GRIN (Cini et al., ICLR 2022), wo
   dieselbe Beobachtung die Architektur traegt.

3. **Ausgabe an jeder Fensterposition**, nicht nur am Ende. Der Loss laeuft
   ueber die maskierten UND gueltigen Positionen; alles andere ist egal.

Der Maskenkanal ist nicht optional: er unterscheidet "hier ist wirklich nichts
gemessen worden" von "hier ist der Wert 0 W/m2". Ohne ihn kann das Modell
Nacht nicht von Luecke unterscheiden.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .vendor.tft_forecasting import (
    GRN,
    InterpretableMultiHeadAttention,
    VariableSelectionNetwork,
)


class AddNorm(nn.Module):
    """Gate + Residual + LayerNorm, wie in der TFT-Vorlage nach jedem Block."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        a, b = self.fc(self.dropout(x)).chunk(2, dim=-1)
        return self.norm(a * torch.sigmoid(b) + skip)


class TFTImputer(nn.Module):
    """Zentriertes Fenster, volle Attention, Ausgabe je Zeitschritt.

    Parameter
    ---------
    n_vars        Anzahl dynamischer Kovariaten je Zeitschritt (inkl. der
                  maskierten Messung und des Maskenkanals)
    hidden_dim    Modelldimension
    num_heads     Attention-Koepfe (hidden_dim muss teilbar sein)
    n_stations    > 0 aktiviert ein Stations-Embedding (docs: nachgemessen
                  reicht die blosse ID - eine kategoriale Spalte schlaegt die
                  neun Topo-Merkmale, results/exp_pooled.csv)
    static_dim    Dimension zusaetzlicher statischer Merkmale (Topo), 0 = keine
    n_targets     1 = nur GHI, 2 = GHI und DHI gemeinsam

    Eingabe
    -------
    x       (B, T, n_vars)   float, bereits standardisiert
    station (B,)             long, Index fuers Embedding (oder None)
    static  (B, static_dim)  float (oder None)

    Ausgabe
    -------
    (B, T, n_targets)  Vorhersage an JEDER Fensterposition. Welche davon in den
                       Loss eingehen, entscheidet die Maske ausserhalb.
    """

    def __init__(self, n_vars: int, hidden_dim: int = 64, num_heads: int = 4,
                 n_stations: int = 0, static_dim: int = 0,
                 station_embedding_dim: int = 16, dropout: float = 0.1,
                 num_rnn_layers: int = 1, rnn_type: str = "lstm",
                 n_targets: int = 1, kausal: bool = False):
        super().__init__()
        self.n_vars = n_vars
        self.hidden_dim = hidden_dim
        self.n_targets = n_targets
        # kausal=True ist ausschliesslich die Vergleichsvariante fuer die
        # Ablation: unidirektionaler Encoder und kausale Attention, also das
        # Forecasting-Verhalten der Vorlage. Fuer Imputation ist das die
        # falsche Wahl - die Ablation soll zeigen, WIE falsch.
        self.kausal = kausal

        # --- statischer Zweig -------------------------------------------------
        self.station_emb = (nn.Embedding(n_stations, station_embedding_dim)
                            if n_stations > 0 else None)
        stat_in = (station_embedding_dim if n_stations > 0 else 0) + static_dim
        self.stat_in = stat_in
        if stat_in > 0:
            # Vier getrennte Kontexte wie in der Vorlage: Variablenauswahl,
            # Anreicherung, und der Anfangszustand des RNN (h und c).
            self.ctx_selection = GRN(stat_in, hidden_dim, hidden_dim, dropout)
            self.ctx_enrichment = GRN(stat_in, hidden_dim, hidden_dim, dropout)
            self.ctx_h = GRN(stat_in, hidden_dim, hidden_dim, dropout)
            self.ctx_c = GRN(stat_in, hidden_dim, hidden_dim, dropout)

        # --- Variablen einzeln einbetten, dann auswaehlen ---------------------
        # Eine eigene Projektion je Kovariate, damit das Auswahlnetz sie
        # unterscheiden kann - genau wie in der Vorlage.
        self.var_embed = nn.ModuleList(
            [nn.Linear(1, hidden_dim) for _ in range(n_vars)])
        self.vsn = VariableSelectionNetwork(
            input_size=hidden_dim, num_inputs=n_vars, hidden_size=hidden_dim,
            dropout=dropout, context_size=hidden_dim if stat_in else None)

        # --- bidirektionaler Encoder ------------------------------------------
        # Zwei Richtungen, danach auf hidden_dim zurueckprojiziert, damit die
        # Restverbindung passt.
        rnn = nn.LSTM if rnn_type.lower() == "lstm" else nn.GRU
        self.rnn_type = rnn_type.lower()
        self.rnn = rnn(hidden_dim, hidden_dim, num_layers=num_rnn_layers,
                       batch_first=True, bidirectional=not kausal,
                       dropout=dropout if num_rnn_layers > 1 else 0.0)
        self.rnn_proj = nn.Linear(hidden_dim * (1 if kausal else 2), hidden_dim)
        self.num_rnn_layers = num_rnn_layers
        self.post_rnn = AddNorm(hidden_dim, dropout)

        # --- statische Anreicherung, Attention, Positionsnetz ------------------
        self.enrich = GRN(hidden_dim, hidden_dim, hidden_dim, dropout,
                          context_size=hidden_dim if stat_in else None)
        self.attn = InterpretableMultiHeadAttention(num_heads, hidden_dim, dropout)
        self.post_attn = AddNorm(hidden_dim, dropout)
        self.ff = GRN(hidden_dim, hidden_dim, hidden_dim, dropout)
        self.post_ff = AddNorm(hidden_dim, dropout)
        self.head = nn.Linear(hidden_dim, n_targets)

    # ------------------------------------------------------------------ static
    def _static(self, station, static):
        teile = []
        if self.station_emb is not None:
            if station is None:
                raise ValueError("n_stations > 0, aber station=None uebergeben")
            teile.append(self.station_emb(station))
        if static is not None and static.numel() > 0:
            teile.append(static)
        if not teile:
            return None
        return torch.cat(teile, dim=-1)

    # ----------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor, station: Optional[torch.Tensor] = None,
                static: Optional[torch.Tensor] = None,
                return_attention: bool = False):
        B, T, V = x.shape
        if V != self.n_vars:
            raise ValueError(f"x hat {V} Kovariaten, erwartet {self.n_vars}")

        s = self._static(station, static)
        if s is not None:
            c_sel = self.ctx_selection(s).unsqueeze(1)      # (B, 1, H)
            c_enr = self.ctx_enrichment(s).unsqueeze(1)
            c_h, c_c = self.ctx_h(s), self.ctx_c(s)
        else:
            c_sel = c_enr = None

        # (B, T, V, H)
        emb = torch.stack([self.var_embed[i](x[..., i:i + 1])
                           for i in range(V)], dim=2)
        sel, sel_w = self.vsn(emb, c_sel.expand(-1, T, -1) if c_sel is not None
                              else None)                     # (B, T, H)

        # Bidirektionaler Encoder. Der statische Kontext initialisiert BEIDE
        # Richtungen mit demselben Zustand.
        if s is not None:
            n = self.num_rnn_layers * (1 if self.kausal else 2)
            h0 = c_h.unsqueeze(0).repeat(n, 1, 1).contiguous()
            state = ((h0, c_c.unsqueeze(0).repeat(n, 1, 1).contiguous())
                     if self.rnn_type == "lstm" else h0)
            enc, _ = self.rnn(sel, state)
        else:
            enc, _ = self.rnn(sel)
        enc = self.post_rnn(self.rnn_proj(enc), sel)

        enr = self.enrich(enc, c_enr.expand(-1, T, -1)
                          if c_enr is not None else None)

        # attn_mask=None -> volle bidirektionale Attention. Das ist der
        # eigentliche Bruch mit der Forecasting-Vorlage; dort ist sie kausal.
        if self.kausal:
            # True = maskiert; obere Dreiecksmatrix sperrt die Zukunft.
            m = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                      device=x.device), diagonal=1)
        else:
            m = None
        att, att_w = self.attn(enr, enr, enr, attn_mask=m)
        h = self.post_attn(att, enr)
        h = self.post_ff(self.ff(h), h)
        out = self.head(h)                                   # (B, T, n_targets)

        if return_attention:
            return out, {"attention": att_w, "variable_selection": sel_w}
        return out


def imputations_loss(pred: torch.Tensor, ziel: torch.Tensor,
                     maske: torch.Tensor, rekon: torch.Tensor,
                     delta: float = 50.0, w_rekon: float = 0.1,
                     w_konsistenz: float = 0.1) -> tuple:
    """Gesamtverlust aus drei Teilen. Gibt (gesamt, teile-dict) zurueck.

    1. **Imputationsverlust** auf den maskierten Zielstunden - das ist die
       Aufgabe.

    2. **Rekonstruktionsverlust** auf den sichtbaren Stunden, klein gewichtet.
       Die Ausgaben dort werden ohnehin berechnet und sonst weggeworfen. Das
       Modell muss ERA5 -> Messung auch dort abbilden, wo es die Antwort im
       Eingang sieht; das stuetzt die Repraesentation, ohne die Zielmetrik zu
       beruehren. Ein reines Durchreichen des Messkanals reicht dafuer nicht,
       weil derselbe Kopf beide Faelle bedienen muss.

    3. **Konsistenzstrafe** fuer dhi > ghi. Physikalisch kann der Diffusanteil
       die Globalstrahlung nicht uebersteigen; nachgemessen verletzen das nur
       27 von 1.1 Mio. Tagstunden in der MESSUNG, das Modell soll es gar nicht
       erst lernen. Einseitig - dhi < ghi wird nicht bestraft.

    Alle drei Teile geben 0 zurueck, wenn ihre Maske leer ist. Ein Batch ohne
    gueltige Stunde wuerde sonst NaN-Gradienten erzeugen und den HPO-Trial
    still toeten.
    """
    def huber(d):
        ad = d.abs()
        quad = torch.clamp(ad, max=delta)
        return (0.5 * quad ** 2 + delta * (ad - quad)).mean()

    teile = {}
    verlust = pred.sum() * 0.0
    if maske.any():
        teile["imputation"] = huber((pred - ziel)[maske])
        verlust = verlust + teile["imputation"]
    if w_rekon > 0 and rekon.any():
        teile["rekonstruktion"] = huber((pred - ziel)[rekon])
        verlust = verlust + w_rekon * teile["rekonstruktion"]
    if w_konsistenz > 0 and pred.shape[-1] >= 2:
        ueber = torch.clamp(pred[..., 1] - pred[..., 0], min=0.0)
        gilt = maske[..., 0] | maske[..., 1]
        if gilt.any():
            teile["konsistenz"] = ueber[gilt].mean()
            verlust = verlust + w_konsistenz * teile["konsistenz"]
    return verlust, {k: float(v) for k, v in teile.items()}


def masked_huber(pred: torch.Tensor, ziel: torch.Tensor, maske: torch.Tensor,
                 delta: float = 1.0) -> torch.Tensor:
    """Huber nur auf den Positionen, die zaehlen.

    pred, ziel : (B, T, n_targets)
    maske      : (B, T, n_targets) bool - True = geht in den Loss ein
                 (also: kuenstlich maskierte Stunde UND Messwert vorhanden
                 UND Tagstunde UND QC bestanden)

    Gibt 0 zurueck, wenn kein einziges Element gueltig ist - sonst wuerde ein
    Batch ohne gueltige Stunde NaN-Gradienten erzeugen und den ganzen
    HPO-Trial still toeten.
    """
    if maske.sum() == 0:
        return pred.sum() * 0.0
    d = (pred - ziel)[maske]
    ad = d.abs()
    quad = torch.clamp(ad, max=delta)
    return (0.5 * quad ** 2 + delta * (ad - quad)).mean()
