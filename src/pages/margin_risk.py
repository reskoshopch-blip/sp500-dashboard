"""Rohstoffe → Margin-Risiko: Frühwarnung für mögliche CME-Margin-Erhöhungen (Gold, Silber, WTI, Brent, Kupfer, Erdgas)."""
from __future__ import annotations

import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.commodity import margin_risk as mr
from src.components.ui import plot, theme_mode
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")
NUM = st.column_config.NumberColumn(format="%.0f")
BAND = {"🟢": "#1baf7a", "🟡": "#ffd54f", "🟠": "#fab219", "🔴": "#e34948", "🚨": "#b71c1c"}


@st.cache_data(ttl=6 * 3600, max_entries=2, show_spinner=False)
def _load(bucket: int, v: int = 1):
    info, px, iv, cot = {}, {}, {}, None
    try:
        px = mr.fetch_prices()
    except Exception as exc:  # noqa: BLE001
        info["Kurse (Yahoo)"] = str(exc)[:200]
    try:
        iv = mr.fetch_iv()
    except Exception as exc:  # noqa: BLE001
        info["Implizite Vola (FRED)"] = str(exc)[:200]
    try:
        cot = mr.fetch_cot()
    except Exception as exc:  # noqa: BLE001
        info["COT (CFTC)"] = str(exc)[:200]
    if not px:
        raise RuntimeError(f"Keine Kursdaten: {info}")
    margins = mr.load_margins()
    return mr.build(px, iv, cot, margins), margins, info


def page() -> None:
    st.title("Margin-Risiko (Rohstoffe)")
    st.caption("Frühwarnung: Wann werden gehebelte Rohstoff-Futures anfällig für Margin-Erhöhungen und erzwungene "
               "Positionsabbauten? Ausgewertet werden nur beobachtbare Risikofaktoren (Volatilität, Positionierung, "
               "Liquidität, Margin-Deckung) – keine Vermutungen über Absichten der Börse. Statistische Warnungen "
               "und offiziell bestätigte CME-Änderungen werden getrennt gezeigt.")
    with st.spinner("Lade Kurse, implizite Vola und COT …"):
        try:
            res, margins, info = _load(int(time.time() // (6 * 3600)))
        except Exception as exc:  # noqa: BLE001
            st.error("Daten nicht abrufbar.")
            with st.expander("Details (für Claude)"):
                st.code(str(exc)[:2000])
            return
    if info:
        with st.expander("⚠️ Nicht alle Quellen geladen"):
            st.json(info)
    events = mr.margin_events(margins)
    if margins.empty:
        st.info("**Stufe 1: regelbasierter Score.** Die CME-Margin-Historie fehlt noch – darum ohne Teil «Margin-"
                "Deckung» (umgewichtet) und noch ohne Test gegen echte Erhöhungen. Kommt, sobald die PDFs eingelesen "
                "sind.")

    st.markdown("##### Rangliste")
    rk = mr.ranking(res)
    st.dataframe(rk.drop(columns=["code"]), hide_index=True, width="stretch", key="mr_rank",
                 column_config={"Score": NUM, "Volatilität": NUM, "Positionierung": NUM, "Liquidität": NUM,
                                "Margin-Deckung": NUM, "RV10": PCT,
                                "Δ Score 5 T.": st.column_config.NumberColumn(format="%+.0f")})
    st.caption("Score 0–100: 0–20 tief · 21–40 moderat · 41–60 erhöht · 61–80 hoch · 81–100 kritisch. "
               "Teil-Scores = Perzentil gegen die eigenen letzten 3 Jahre (100 = höchstes Risiko).")

    code = st.selectbox("Rohstoff", list(rk["code"]), format_func=lambda c: mr.MARKETS[c]["name"], key="mr_code")
    d = res[code]
    r = d.iloc[-1]
    c = st.columns(4)
    c[0].metric("Margin-Risiko-Score", f"{r['score']:.0f}", f"{r['score'] - d['score'].iloc[-6]:+.0f} in 5 T.",
                delta_color="inverse")
    c[1].metric("Stufe", mr.level(r["score"]))
    c[2].metric("Realisierte Vola 10 T.", f"{r['rv10']:.0%}")
    c[3].metric("Stand", f"{d.index[-1]:%d.%m.%Y}")

    w = mr.warnings(d)
    st.markdown("**Statistische Warnungen** (Modell, keine Ankündigung)")
    if w:
        for x in w:
            st.warning(x)
    else:
        st.caption("Keine.")
    st.markdown("**Offiziell bestätigt (CME)**")
    ev = events[events["code"] == code]
    recent = ev[ev["date"] >= d.index[-1] - pd.Timedelta(days=30)]
    if len(recent):
        for _, e in recent.iloc[::-1].iterrows():
            st.info(f"📢 {e['date']:%d.%m.%Y}: Maintenance-Margin {e['typ']} {e['change']:+.0%} "
                    f"auf {e['maintenance']:,.0f} $".replace(",", "'"))
    else:
        st.caption("Keine Änderung in den letzten 30 Tagen." if len(margins) else
                   "Noch keine CME-Margin-Daten eingelesen.")

    span = st.radio("Zeitraum", ["6 Monate", "1 Jahr", "3 Jahre", "Alles"], index=1, horizontal=True, key="mr_span")
    n = {"6 Monate": 126, "1 Jahr": 252, "3 Jahre": 756, "Alles": 100_000}[span]
    plot(chart(d.iloc[-n:], ev, code, theme_mode()), key="mr_chart")

    st.markdown("##### Test gegen echte Margin-Erhöhungen")
    if events.empty:
        st.caption("Wartet auf die CME-Margin-Historie. Dann: Sagt der Score Erhöhungen in 5/10/20 Handelstagen "
                   "voraus (PR-AUC, Präzision, Lift gegen die Basisrate)? Und was passiert danach mit Kurs, Vola und "
                   "Open Interest?")
    else:
        t = mr.evaluate(res, events)
        st.dataframe(t, hide_index=True, width="stretch", key="mr_eval",
                     column_config={"Basisrate": PCT, "Präzision bei Score ≥ 61": PCT, "Anteil Tage ≥ 61": PCT,
                                    "PR-AUC": st.column_config.NumberColumn(format="%.3f"),
                                    "ROC-AUC": st.column_config.NumberColumn(format="%.2f"),
                                    "Lift": st.column_config.NumberColumn(format="%.1f×")})
        st.caption("PR-AUC über der Basisrate und Lift > 1 = der Score findet Erhöhungen besser als Zufall. "
                   "Score vorher festgelegt, nicht an diese Ereignisse angepasst.")
        es = mr.event_study(res, events)
        if len(es):
            st.markdown("**Was passierte nach bestätigten Erhöhungen?** (10 Handelstage)")
            st.dataframe(es.iloc[::-1], hide_index=True, width="stretch", key="mr_es",
                         column_config={c_: PCT for c_ in es.columns if c_ not in ("Datum", "Rohstoff",
                                                                                   "Score am Vortag")}
                         | {"Score am Vortag": NUM})
            st.caption("Open Interest aus dem wöchentlichen COT – grob. Börsen-Margins und Broker-Margins sind "
                       "verschieden: Broker verlangen oft mehr und können unabhängig von der CME erhöhen.")
    with st.expander("Regeln (fest, vorher definiert)"):
        st.markdown("- **Volatilität 40 %:** RV10, Vola-Beschleunigung RV5/RV20, ATR-Ausdehnung ATR14/ATR60, "
                    "Sprung der impliziten Vola (Gold: GVZ, Öl: OVX)\n"
                    "- **Positionierung 20 %:** |Open-Interest-Änderung 4 Wochen|, Extremität Spekulanten-Netto (COT)\n"
                    "- **Liquidität 20 %:** Spread-Schätzung aus Hoch/Tief (Corwin-Schultz), Volumen-Anomalie, "
                    "Kurslücken\n"
                    "- **Margin-Deckung 20 %:** Maintenance-Margin ÷ (Kontraktwert × 99-%-Bewegung über 3 Tage); "
                    "fehlt die Margin-Historie, wird umgewichtet\n"
                    "- Brent: Margins setzt die ICE, nicht die CME – dort nur Volatilität/Positionierung/Liquidität.")
    st.caption("Ich bin kein Finanzberater – statistische Frühwarnung, keine Empfehlung.")


def chart(d: pd.DataFrame, ev: pd.DataFrame, code: str, mode: str) -> go.Figure:
    has_m = "margin" in d and d["margin"].notna().any()
    rows = 5 if has_m else 4
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.36, 0.16, 0.16, 0.16, 0.16][:rows])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name=mr.MARKETS[code]["name"], increasing_line_color="#1baf7a",
                                 decreasing_line_color="#e34948"), row=1, col=1)
    if has_m:
        fig.add_trace(go.Scatter(x=d.index, y=d["margin"], name="Maintenance-Margin $",
                                 line=dict(color="#5b8def", shape="hv")), row=5, col=1)
    cols = [BAND.get(mr.level(v)[:1], "#888") if pd.notna(v) else "#888" for v in d["score"]]
    fig.add_trace(go.Bar(x=d.index, y=d["score"], name="Score", marker_color=cols), row=2, col=1)
    for y in (20, 40, 60, 80):
        fig.add_hline(y=y, line=dict(color="#666", dash="dot", width=1), row=2, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["rv5"], name="RV5", line=dict(color="#fab219")), row=3, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["rv20"], name="RV20", line=dict(color="#9a9a9a")), row=3, col=1)
    if "iv" in d:
        fig.add_trace(go.Scatter(x=d.index, y=d["iv"] / 100, name="Implizite Vola",
                                 line=dict(color="#ab47bc", dash="dot")), row=3, col=1)
    if "net_spec" in d:
        fig.add_trace(go.Scatter(x=d.index, y=d["net_spec"], name="Spekulanten netto / OI",
                                 line=dict(color="#26c6da", shape="hv")), row=4, col=1)
    shapes = []
    for _, e in ev[(ev["date"] >= d.index[0]) & (ev["date"] <= d.index[-1])].iterrows():
        shapes.append(dict(type="rect", xref="x", yref="paper", x0=e["date"], x1=e["date"] + pd.Timedelta(days=2),
                           y0=0, y1=1, fillcolor="#e34948" if e["typ"] == "Erhöhung" else "#1baf7a", opacity=0.35,
                           line_width=0, layer="below"))
    base_layout(fig, mode, f"{mr.MARKETS[code]['name']} – Score, Volatilität, Positionierung "
                           "(rote Bänder = bestätigte CME-Erhöhung)", height=880 if has_m else 780)
    fig.update_layout(xaxis_rangeslider_visible=False, bargap=0, shapes=shapes)
    fig.update_yaxes(tickformat=".0%", row=3, col=1)
    fig.update_yaxes(tickformat=".0%", row=4, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    return fig
