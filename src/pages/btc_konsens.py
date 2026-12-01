"""BTC Modell-Konsens (neu): je Zeiteinheit 5 feste Modelle, Mehrheitsentscheid. Startet mit Modell 1 (1h)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.crypto import hyblock_api as hb
from src.crypto import konsens as ks
from src.visualization.charts import PALETTE, base_layout

GREEN, RED = "#1baf7a", "#e34948"
PCT = st.column_config.NumberColumn(format="percent")


def _guard(fn, *a):
    try:
        return fn(*a), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)[:240]


@st.cache_data(ttl=300, max_entries=6, show_spinner=False)
def _klines(tf: str, days: int, bucket: int):
    from src.crypto.btc_signal import fetch_klines
    return _guard(fetch_klines, "BTCUSDT", days, None, None, tf)


@st.cache_data(ttl=300, max_entries=6, show_spinner=False)
def _inputs(tf: str, bars: int, bucket: int):
    return _guard(ks.hyblock_inputs, tf, bars)


def page() -> None:
    st.title("BTC Modell-Konsens")
    st.caption("Pro Zeiteinheit 5 feste Modelle (Indikator-Kombinationen). Jedes stimmt bullish oder bärisch. "
               "**Regel A (deine):** ab 3 von 5 bullish = bullish, sonst bärisch. **Regel B (Vergleich):** 4–5 "
               "bullish, 0–1 bärisch, dazwischen neutral. Jedes Modell wird zuerst einzeln getestet.")
    tabs = st.tabs([f"{tf}  ({len(ks.models_for(tf))}/5)" for tf in ks.SLOTS])
    for tab, tf in zip(tabs, ks.SLOTS):
        with tab:
            timeframe_tab(tf)


def timeframe_tab(tf: str) -> None:
    models = ks.models_for(tf)
    votes: list[int | None] = []
    rows = []
    for i in range(ks.SLOTS[tf]):
        m = models[i] if i < len(models) else None
        rows.append({"Modell": f"{i + 1}", "Name": m.name if m else "– noch offen –",
                     "Richtung": m.side if m else "", "Regel": m.rule if m else ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if not models:
        st.info("Für diese Zeiteinheit sind noch keine Modelle eingetragen.")
        return
    for m in models:
        if m.key == "kapitulation_1h":
            v = kapitulation_view(m)
            votes.append(v)
    votes += [None] * (ks.SLOTS[tf] - len(votes))
    c = st.columns(2)
    c[0].metric("Konsens Regel A", ks.vote(votes, "A"))
    c[1].metric("Konsens Regel B", ks.vote(votes, "B"))


def kapitulation_view(m: ks.Model) -> int | None:
    st.subheader(f"Modell 1 · {m.name} ({m.side})")
    st.caption(m.rule)
    if not hb.api_key():
        st.info("Braucht den Hyblock-Schlüssel (HYBLOCK_API_KEY in den Streamlit-Secrets).")
        return None
    bucket = int(time.time() // 300)
    with st.spinner("Lade Open Interest, Volume-Delta und Liquidationen …"):
        kl, e1 = _klines("1h", 100, bucket)
        inp, e2 = _inputs("1h", 1500, bucket)
    if e1 or kl is None or kl.empty:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return None
    if e2 or inp is None or inp.empty:
        st.error(f"Hyblock-Daten nicht abrufbar: {e2}")
        return None
    need = {"oi_delta", "vol_delta", "liq_long"}
    if not need <= set(inp.columns):
        st.warning(f"Es fehlen Hyblock-Reihen: {sorted(need - set(inp.columns))} (geliefert: {list(inp.columns)})")
        return None
    d = ks.kapitulation(inp)
    px = kl.copy()
    px["ts"] = pd.to_datetime(px["ts"], utc=True)
    px = px.set_index("ts")[["open", "high", "low", "close"]]
    d = d.join(px, how="inner")
    if d.empty:
        st.warning("Kurse und Hyblock-Daten passen zeitlich nicht zusammen.")
        return None
    last = d.iloc[-1]
    active = bool(d["sig_long"].tail(3).any())
    recent = d.index[d["sig_long"]].max() if d["sig_long"].any() else None
    (st.success if active else st.info)(
        f"**{'🟢 Kapitulations-Boden AKTIV' if active else '⚪ Kein Kapitulations-Signal'}** · "
        f"Perzentile (30 T): OI-Delta {last['p_oi']:.0f} · Volume-Delta {last['p_vd']:.0f} · Long-Liqs "
        f"{last['p_ll']:.0f}" + (f"  \nLetztes Signal: {recent.tz_convert('Europe/Zurich'):%d.%m. %H:%M}"
                                  if recent is not None else ""))
    span = st.radio("Zeitraum", ["7 Tage", "30 Tage", "Alles"], index=1, horizontal=True, key="ks_span")
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=int(span.split()[0]))]
    plot(chart(view, theme_mode()), key="ks_kap_chart")
    st.markdown("##### Test")
    st.caption("**Hyblock, 2 Jahre:** " + m.tested)
    ev = pd.DataFrame(ks.evaluate(d["sig_long"], d["close"], d["high"], d["low"]))
    st.dataframe(ev, hide_index=True, width="stretch",
                 column_config={k: PCT for k in ev.columns if k not in ("Horizont", "Signale")})
    st.caption(f"Geladene Daten ({len(d)} Stunden ≈ {len(d) / 24:.0f} Tage). Signale innerhalb von 4 Stunden zählen "
               "als eines. Nutzen: schneller Bounce nach Kapitulation – Einstieg mit Regime-Wechsel, Ziel kurz "
               "(Stunden bis 1 Tag), nicht als Trend-Boden halten.")
    if "sig_top" in d and d["sig_top"].any():
        st.caption(f"Gespiegelte Top-Variante (Short-Squeeze): {int(d['sig_top'].sum())} Std. im Ausschnitt – im "
                   "2-Jahres-Test ohne Vorteil, daher nicht als Short gezählt.")
    return 1 if active else None


def chart(d: pd.DataFrame, mode: str) -> go.Figure:
    p = PALETTE[mode]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.46, 0.18, 0.18, 0.18])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    s = d[d["sig_long"]]
    if len(s):
        fig.add_trace(go.Scatter(x=s.index, y=s["low"] * 0.993, mode="markers", name="Kapitulations-Boden",
                                 marker=dict(symbol="star", size=15, color=GREEN, line=dict(width=1, color="white"))),
                      row=1, col=1)
    for row, col, nm, colfun in ((2, "oi_delta", "OI-Delta", lambda v: GREEN if v >= 0 else RED),
                                 (3, "vol_delta", "Volume-Delta", lambda v: GREEN if v >= 0 else RED),
                                 (4, "liq_long", "Long-Liquidationen", lambda v: "#3d8bfd")):
        fig.add_trace(go.Bar(x=d.index, y=d[col] / 1e6, name=nm, marker_color=[colfun(v) for v in d[col].fillna(0)],
                             hovertemplate="%{y:,.1f} Mio.<extra>" + nm + "</extra>"), row=row, col=1)
        fig.update_yaxes(title_text=f"{nm} (Mio.)", row=row, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1h – Sterne = Kapitulations-Boden (alle drei Extreme gleichzeitig)", height=820)
    fig.update_layout(legend=dict(orientation="h", y=-0.06), bargap=0)
    return fig
