"""Wal-Regime: Wer dominiert – Wale oder Retail? Als Regime-Filter über 2 Jahre getestet."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.replay import global_replay
from src.components.ui import plot, theme_mode
from src.crypto import whale_regime as wr
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")
GREEN, RED = "#1baf7a", "#e34948"


@st.cache_data(ttl=12 * 3600, max_entries=1, show_spinner=False)
def _load(day: int):
    try:
        df, info = wr.fetch(730)
        return wr.regimes(df), info, None
    except Exception as exc:  # noqa: BLE001
        return None, {}, str(exc)[:300]


def page() -> None:
    st.title("Wal-Regime")
    st.caption("Wer dominiert – Wale oder Retail? Hyblock «Whale vs Retail Delta» (und Whale Position Dominance), "
               "über 3 Tage geglättet: Grün = Wale dominieren, Rot = Retail dominiert. Getestet als Regime-Filter auf "
               "4h-Kerzen über 2 Jahre, gegen Buy & Hold und die 200-Tage-Trendregel. Regeln vorher festgelegt.")
    with st.spinner("Lade 2 Jahre 4h-Kurse und Hyblock-Dominanz … (erstes Laden ~1 Min., danach 12 Std. gespeichert)"):
        d, info, err = _load(int(time.time() // 86400))
    if err or d is None:
        st.error(f"Daten nicht abrufbar: {err}")
        return
    variants = [v for v in wr.VARIANTS if f"green_{v}" in d and d[f"green_{v}"].notna().sum() > 100]
    if not variants:
        st.error("Hyblock lieferte weder «Whale vs Retail Delta» noch «Whale Position Dominance». "
                 f"Versuche: {info}")
        return
    rp, cut, fut = global_replay("wr", "⏪ Replay (gleicher Zeitpunkt wie auf den anderen BTC-Seiten)",
                                 step=pd.Timedelta(hours=4), step_label="1 Kerze (4 Std.)", time_step=4 * 3600)
    full = d
    if rp and cut is not None:
        d = full[full.index <= cut]
        if d.empty:
            st.warning("Keine Daten für diesen Zeitpunkt.")
            return
    v = st.radio("Indikator", variants, horizontal=True, format_func=lambda x: wr.VARIANTS[x], key="wr_var")
    col = f"green_{v}"
    st.caption("Quelle: " + " · ".join(f"{k.replace('_path', '')}: {p}" for k, p in info.items() if k.endswith("_path")))
    if "wvr" in d and "wpd" in d:
        both = d[["wvr", "wpd"]].dropna()
        if len(both) > 50:
            same = float((both["wvr"] - both["wpd"]).abs().max())
            corr = float(both["wvr"].corr(both["wpd"]))
            if same < 1e-9:
                st.warning("⚠️ «Whale vs Retail Delta» und «Whale Position Dominance» sind exakt dieselben Zahlen – "
                           "Hyblock hat für beide denselben Endpunkt geliefert. Nur einer der beiden ist echt.")
            else:
                st.caption(f"Die beiden Reihen sind verschieden, laufen aber zu {corr:.0%} gleich (beide hängen an den "
                           "Top-Trader-Positionen von Binance).")

    cur = wr.current(d, col)
    if cur:
        (st.success if cur["green"] else st.error)(
            f"**{'🟢 Wale dominieren' if cur['green'] else '🔴 Retail dominiert'}** – seit "
            f"{cur['since'].tz_convert('Europe/Zurich'):%d.%m.%Y %H:%M} · "
            + ("Longs erlaubt (Regime-Filter)." if cur["green"] else "Keine Longs bzw. eher Short (Regime-Filter)."))

    span = st.radio("Zeitraum", ["6 Monate", "1 Jahr", "2 Jahre"], index=2, horizontal=True, key="wr_span")
    n = {"6 Monate": 182, "1 Jahr": 365, "2 Jahre": 730}[span] * 6
    future = full[(full.index > d.index[-1]) & (full.index <= d.index[-1] + pd.Timedelta(days=7))] \
        if rp and fut and cut is not None else None
    plot(chart(d.iloc[-n:], v, theme_mode(), future), key="wr_chart")

    st.markdown("##### 1 · Als Strategie (2 Jahre, mit Kosten)")
    eq = wr.strategies(d)
    rows = []
    for c in eq.columns:
        rows.append({"Strategie": c, **wr.perf(eq[c])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", key="wr_perf",
                 column_config={"Rendite": PCT, "Rendite p.a.": PCT, "Max. Drawdown": PCT,
                                "Sharpe": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Long/flat = long bei Grün, sonst Cash. Long/Short = long bei Grün, short bei Rot. Einstieg zur "
               "nächsten 4h-Kerze, 0,1 % Kosten je Wechsel, Funding 0,01 % je 8 h. Der Wal-Filter bringt nur etwas "
               "Neues, wenn er die 200-Tage-Trendregel schlägt.")
    fig = go.Figure()
    for c in eq.columns:
        if c.startswith(wr.VARIANTS[v]) or c in ("Buy & Hold", "Trend 200 T.: Long/flat"):
            fig.add_trace(go.Scatter(x=eq.index, y=(eq[c] - 1) * 100, name=c, mode="lines"))
    fig.add_hline(y=0, line=dict(color="#888", dash="dot"))
    base_layout(fig, theme_mode(), "Equity (%)", height=360)
    plot(fig, key="wr_eq")

    st.markdown("##### 2 · Was passierte in den 7 Tagen danach? (beide Hälften getrennt)")
    fw = wr.forward_by_regime(d, col)
    st.dataframe(fw, hide_index=True, width="stretch", key="wr_fw",
                 column_config={c: PCT for c in fw.columns if "höher" in c or "Ø" in c})

    st.markdown("##### 3 · Alle Phasen")
    ph = wr.phases(d, col)
    if len(ph):
        n_fk = int(ph["Fehl-Kipper"].sum())
        st.caption(f"{len(ph)} Phasen · davon {n_fk} Fehl-Kipper (kürzer als {wr.SHORT_PHASE_DAYS} Tage) · "
                   f"Rote Phasen im Schnitt {ph.loc[ph['Regime'].str.startswith('🔴'), 'BTC Veränderung'].mean():+.1%}, "
                   f"grüne {ph.loc[ph['Regime'].str.startswith('🟢'), 'BTC Veränderung'].mean():+.1%}")
        z = lambda s_: s_.dt.tz_convert("Europe/Zurich").dt.strftime("%d.%m.%y %H:%M")  # noqa: E731
        show = ph.assign(von=z(ph["von"]), bis=z(ph["bis"]))
        st.dataframe(show.iloc[::-1], hide_index=True, width="stretch", key="wr_ph",
                     column_config={"BTC Veränderung": PCT, "BTC Start": st.column_config.NumberColumn(format="%.0f"),
                                    "BTC Ende": st.column_config.NumberColumn(format="%.0f")})
    st.caption("Ich bin kein Finanzberater – statistische Auswertung, keine Empfehlung.")


def chart(d: pd.DataFrame, v: str, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    col = f"green_{v}"
    cut = d.index[-1]
    dd = pd.concat([d, future[["open", "high", "low", "close"]]]) if future is not None and len(future) else d
    rows = [r for r in ("wvr", "wpd") if f"{r}_s" in d]
    fig = make_subplots(rows=1 + len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.6] + [0.4 / max(len(rows), 1)] * len(rows))
    fig.add_trace(go.Candlestick(x=dd.index, open=dd["open"], high=dd["high"], low=dd["low"], close=dd["close"],
                                 name="BTC 4h", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    for i, r in enumerate(rows, start=2):
        y = d[f"{r}_s"]
        fig.add_trace(go.Bar(x=d.index, y=y, name=wr.VARIANTS[r] + " (3 T.)",
                             marker_color=np.where(y > 0, "#3ec43e", "#ff5a1f")), row=i, col=1)
        fig.add_hline(y=0, line=dict(color="#888", width=1), row=i, col=1)
    g = d[col].dropna().astype(bool)
    grp = (g != g.shift()).cumsum()
    shapes = []
    for _, s in g.groupby(grp):
        if not s.iloc[0]:
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=s.index[0], x1=s.index[-1], y0=0, y1=1,
                               fillcolor=RED, opacity=0.13, line_width=0, layer="below"))
    if future is not None and len(future):
        shapes.append(dict(type="line", xref="x", yref="paper", x0=cut, x1=cut, y0=0, y1=1,
                           line=dict(color="#fab219", width=2, dash="dash")))
    fig.update_yaxes(type="log", row=1, col=1)
    base_layout(fig, mode, "BTC 4h – Rot hinterlegt = Retail dominiert", height=720)
    fig.update_layout(xaxis_rangeslider_visible=False, bargap=0, shapes=shapes)
    return fig
