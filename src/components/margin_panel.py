"""Anzeige Margin Lending Ratio (konträre Positionierung) für Tages-Konsens und Boden-&-Top-Finder."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.crypto import margin_lending as ml
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")


@st.cache_data(ttl=6 * 3600, max_entries=1, show_spinner=False)
def _data(bucket: int, v: int = 3):
    try:
        mlr, close, info = ml.fetch()
        return mlr, close, info, None
    except Exception as exc:  # noqa: BLE001
        return None, None, {}, str(exc)[:3000]


def render(key: str, cut: pd.Timestamp | None = None, chart_days: int = 730) -> None:
    st.markdown("##### ⚖️ Margin Lending Ratio (Positionierung, konträr)")
    mlr, close, info, err = _data(int(time.time() // (6 * 3600)))
    if err or mlr is None:
        st.caption("Margin Lending Ratio nicht abrufbar.")
        with st.expander("Details (für Claude)"):
            st.code(err or "keine Daten")
        return
    d = ml.build(mlr, close)
    if cut is not None:
        d = d[d.index <= pd.Timestamp(cut).tz_localize(None).normalize()]
    s = ml.status(d)
    if not s:
        st.caption("Zu wenig Daten.")
        return
    name, meaning, _ = ml.ZONES[s["zone"]]
    box = st.success if s["zone"] == "tief" else st.error if s["zone"] == "hoch" else st.info
    box(f"**{name}** – {meaning}  \nPerzentil (365 T.) **{s['pct']:.0f}** · Wert {s['mlr']:.1f} · seit "
        f"{s['since']:%d.%m.%Y} · Stand {s['t']:%d.%m.%Y}")
    view = d.iloc[-chart_days:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.6, 0.4])
    fig.add_trace(go.Scatter(x=view.index, y=view["close"], name="BTC", line=dict(color="#e8e8e8", width=1.3)),
                  row=1, col=1)
    colors = np.where(view["pct"] < ml.LOW, "#1baf7a", np.where(view["pct"] > ml.HIGH, "#e34948", "#4a6a8a"))
    fig.add_trace(go.Bar(x=view.index, y=view["pct"], name="Perzentil 365 T.", marker_color=colors), row=2, col=1)
    for y, c in ((ml.LOW, "#1baf7a"), (ml.HIGH, "#e34948")):
        fig.add_hline(y=y, line=dict(color=c, dash="dash", width=1), row=2, col=1)
    shapes = []
    for z, c in (("tief", "#1baf7a"), ("hoch", "#e34948")):
        m = view["zone"].eq(z)
        grp = (m != m.shift()).cumsum()
        for _, g in view[m].groupby(grp[m]):
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=g.index[0], x1=g.index[-1] + pd.Timedelta(days=1),
                               y0=0, y1=1, fillcolor=c, opacity=0.14, line_width=0, layer="below"))
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    base_layout(fig, theme_mode(), "Grün = Shorts überfüllt (Rückenwind Long) · Rot = Longs überfüllt (Gefahr)",
                height=420)
    fig.update_layout(shapes=shapes, bargap=0)
    plot(fig, key=f"{key}_mlr_chart")
    with st.expander("Zahlen: Was passierte danach? (Regeln vorher festgelegt)"):
        tab = ml.stats(d)
        st.dataframe(tab, hide_index=True, width="stretch", key=f"{key}_mlr_tab",
                     column_config={c: PCT for c in tab.columns if c not in ("Zone", "Tage", "Episoden")})
        st.caption("Perzentil = wo der heutige Wert im Vergleich zu den letzten 365 Tagen steht (Wert vom Vortag). "
                   "«Tage» zählt jeden Tag in der Zone (überlappend), «Episoden» nur den ersten Tag nach 10 ruhigen "
                   "Tagen – die ehrlichere, aber kleinere Zahl. Wenige Episoden → als Kontext nutzen, nicht blind. "
                   f"Quelle: Hyblock «{info.get('path', '?')}». Kein Teil der eingefrorenen Konsens-Regeln.")
