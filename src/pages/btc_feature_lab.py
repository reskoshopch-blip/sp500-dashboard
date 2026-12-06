"""Merkmal-Labor: neue Kandidaten (Aufmerksamkeit, Liquidität, Volatilität, Makro) streng prüfen."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.config import get_settings
from src.crypto import btc_ml as ml
from src.crypto import feature_lab as fl
from src.visualization.charts import base_layout

N3 = st.column_config.NumberColumn(format="%.3f")


@st.cache_data(ttl=12 * 3600, max_entries=1, show_spinner=False)
def _raw(day: int, v: int = 3):
    return fl.fetch_all()


@st.cache_data(ttl=12 * 3600, max_entries=2, show_spinner=False)
def _base(bt_mtime: float) -> pd.DataFrame:
    bt = pd.read_parquet(get_settings().data_dir / "geo" / "btc_boden_top.parquet").set_index("d")
    cm = pd.DataFrame(np.nan, index=bt.index, columns=["PriceUSD", "FlowInExNtv", "FlowOutExNtv", "SplyExNtv"])
    return ml.features(cm, bt)


@st.cache_data(ttl=12 * 3600, max_entries=4, show_spinner=False)
def _wf(d: pd.DataFrame, feats: pd.DataFrame, cols: tuple, h: int) -> pd.DataFrame:
    return fl.walk_forward_gain(d, feats, list(cols), h)


def page() -> None:
    st.title("Merkmal-Labor")
    st.caption("Jeder neue Kandidat muss beweisen, dass er etwas bringt, bevor er ins ML-Modell darf: gleiche "
               "Richtung in beiden Hälften der Daten und Zugewinn im Walk-Forward. Was kippt oder nichts bringt, ist "
               "Rauschen und fliegt raus.")
    p = get_settings().data_dir / "geo" / "btc_boden_top.parquet"
    if not p.exists():
        st.info("Boden-&-Top-Tabelle fehlt (auf dem PC `btc_boden.bat` laufen lassen).")
        return
    with st.spinner("Lade Wikipedia, Stablecoins, FRED (inkl. M2 und Net Liquidity) … (erstes Laden bis ~1 Min.)"):
        raw, err = _raw(int(time.time() // 86400))
        d = _base(p.stat().st_mtime)
    if err:
        st.warning("Nicht ladbar: " + " · ".join(f"{k}: {v}" for k, v in err.items()))
    if raw.empty:
        st.error("Keine Kandidaten-Daten.")
        return
    feats = fl.transform(raw, d.index)
    tg = fl.targets(d["close"])

    st.markdown("##### Datenquellen")
    src = []
    for k in raw.columns:
        s = raw[k].dropna()
        src.append({"Kandidat": fl.CANDIDATES[k][0], "Begründung": fl.CANDIDATES[k][1], "von": s.index.min().date(),
                    "bis": s.index.max().date(), "Werte": len(s)})
    st.dataframe(pd.DataFrame(src), hide_index=True, width="stretch", key="fl_src")

    st.markdown("##### 1 · Ist der Zusammenhang stabil? (Rangkorrelation, beide Hälften getrennt)")
    ev = fl.evaluate(feats, tg)
    if ev.empty:
        st.info("Zu wenig Daten.")
        return
    show = ev.drop(columns=["col", "Begründung"]).copy()
    st.dataframe(show, hide_index=True, width="stretch", key="fl_ev",
                 column_config={c: N3 for c in show.columns if c.startswith(("IC ", "p Zufall"))})
    st.caption("IC = Rangkorrelation zwischen Merkmal und dem, was danach kam (nicht überlappend). Positiv = hoher "
               "Wert → eher höher bzw. mehr Risiko. ✅ stabil = gleiches Vorzeichen und |IC| ≥ 0,05 in BEIDEN Hälften UND "
               "Zufalls-Test p < 0,005 (Merkmal 1000× zeitlich verschoben – so fallen Schein-Zusammenhänge zweier Trends "
               "raus). 🟡 = nur die Hälften passen, der Zufalls-Test nicht. Gemessen mit erfundenen Zufallsreihen: nur "
               "«beide Hälften» liess 20,6 % Rauschen durch, mit p < 0,005 noch 0,8 %. "
               "«Risiko 30 T.» = Schwankung der nächsten 30 Tage (nicht die Richtung). Es werden 8 Kandidaten × 2 "
               "Formen × 3 Ziele (M2/Net Liquidity zusätzlich mit 70-T.-Vorlauf) ≈ 50 Tests gerechnet – ein, zwei «stabile» können Zufall sein.")

    passed = ev.loc[ev["Besteht"], "col"].tolist()
    st.markdown("##### 2 · Bringt es dem Modell etwas? (Walk-Forward, Prognose «höher in 30 Tagen»)")
    if not passed:
        st.warning("Kein Kandidat besteht (beide Hälften + Zufalls-Test) → nichts kommt ins Modell. Das ist ein Ergebnis, kein Fehler.")
    else:
        h = st.radio("Horizont", [7, 30], index=1, horizontal=True, key="fl_h", format_func=lambda x: f"{x} Tage")
        with st.spinner("Walk-Forward …"):
            wf = _wf(d, feats, tuple(passed), h)
        st.dataframe(wf, hide_index=True, width="stretch", key="fl_wf",
                     column_config={"AUC": N3, "Zugewinn": N3})
        st.caption("Gleiches Verfahren wie im BTC-ML-Modell (alle 90 Tage neu trainiert, mit Purge). Zugewinn ≥ +0,02 "
                   "wäre spürbar; die Basis selbst liegt nahe 0,50 – ein Kandidat muss sie klar heben. «Risiko»-Treffer "
                   "helfen hier nicht direkt (das Ziel ist die Richtung), wären aber für Positionsgrösse nützlich.")

    st.markdown("##### 3 · Ansehen")
    col = st.selectbox("Merkmal", list(feats.columns), key="fl_sel",
                       format_func=lambda c: f"{fl.CANDIDATES[c.rsplit('_', 1)[0]][0]} – "
                                             + {"niveau": "Niveau", "chg30": "Veränderung 30 T.",
                                                "lead70": "Wachstum 90 T., 70 T. Vorlauf"}[c.rsplit('_', 1)[1]])
    plot(chart(d, feats[col], col, theme_mode()), key="fl_chart")
    with st.expander("YouTube-Klicks und Influencer-Prognosen"):
        st.markdown(
            "- **YouTube**: Die API liefert nur die *heutigen* Aufrufzahlen, keine Historie → testbar erst, wenn wir ab "
            "jetzt täglich mitschreiben (braucht einen YouTube-API-Schlüssel in den Secrets und einen dauerhaften "
            "Speicher, z. B. Supabase).\n"
            "- **Influencer-Prognosen**: kein sauberer Datensatz; man sieht meist nur die Treffer (Survivorship). "
            "Wikipedia-Aufrufe messen dasselbe (Retail-Aufmerksamkeit) mit 10 Jahren Historie – darum hier zuerst.")
    st.caption("Ich bin kein Finanzberater – statistische Prüfung, keine Empfehlung.")


def chart(d: pd.DataFrame, f: pd.Series, col: str, mode: str) -> go.Figure:
    f = f.dropna()
    dd = d.loc[f.index.min():] if len(f) else d
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.6, 0.4])
    fig.add_trace(go.Scatter(x=dd.index, y=dd["close"], name="BTC", line=dict(color="#e8e8e8", width=1.3)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=f.index, y=f, name=col, line=dict(color="#4a90e2", width=1.3)), row=2, col=1)
    fig.add_hline(y=0, line=dict(color="#888", dash="dot"), row=2, col=1)
    fig.update_yaxes(type="log", row=1, col=1)
    base_layout(fig, mode, "BTC und Merkmal", height=520)
    return fig
