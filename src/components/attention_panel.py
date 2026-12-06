"""Gemeinsame Anzeige der Aufmerksamkeits-Warnung (Wikipedia) für Tages-Konsens und Boden-&-Top-Finder."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.crypto import attention as at
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")


@st.cache_data(ttl=12 * 3600, max_entries=1, show_spinner=False)
def _wiki(day: int):
    try:
        return at.fetch_wiki(), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)[:200]


def render(close: pd.Series, key: str, cut: pd.Timestamp | None = None, chart_days: int = 365) -> None:
    st.markdown("##### 👀 Aufmerksamkeit (Wikipedia-Aufrufe «Bitcoin»)")
    wiki, err = _wiki(int(time.time() // 86400))
    if err or wiki is None:
        st.caption(f"Wikipedia nicht abrufbar: {err}")
        return
    d = at.build(wiki, close)
    if cut is not None:
        d = d[d.index <= pd.Timestamp(cut).tz_localize(None).normalize()]
    s = at.status(d)
    if not s:
        st.caption("Zu wenig Daten.")
        return
    if s["active"]:
        name, meaning, _ = at.CTX[s["ctx"]]
        box = st.error if s["ctx"] == "euphorie" else st.success if s["ctx"] == "panik" else st.warning
        box(f"**{name} – {meaning}** (z {s['wz']:+.1f}"
            + (f", seit {s['since']:%d.%m.}" if s["since"] is not None else "") + ")  \n"
            "Ungewöhnlich viele Leute schauen auf Bitcoin → eine grosse Bewegung ist wahrscheinlich. "
            "**Position kleiner / Stops enger.** Die Richtung kommt aus dem Kontext (Tabelle unten), nicht aus der "
            "Spitze selbst.")
    else:
        st.info(f"⚪ Keine Aufmerksamkeits-Spitze (z {s['wz']:+.1f}, Spitze ab +{at.Z_SPIKE:.0f}). Stand "
                f"{s['t']:%d.%m.%Y}")
    view = d.iloc[-chart_days:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.6, 0.4])
    fig.add_trace(go.Scatter(x=view.index, y=view["close"], name="BTC", line=dict(color="#e8e8e8", width=1.3)),
                  row=1, col=1)
    fig.add_trace(go.Bar(x=view.index, y=view["wz"], name="Aufmerksamkeit (z)",
                         marker_color=np.where(view["wz"] >= at.Z_SPIKE, "#fab219", "#4a6a8a")), row=2, col=1)
    fig.add_hline(y=at.Z_SPIKE, line=dict(color="#fab219", dash="dash", width=1), row=2, col=1)
    colors = {"euphorie": "#e34948", "panik": "#1baf7a", "neutral": "#fab219"}
    shapes = [dict(type="line", xref="x", yref="paper", x0=t, x1=t, y0=0, y1=1,
                   line=dict(color=colors[view.at[t, "ctx"]], width=1.5, dash="dot"), layer="below")
              for t in view.index[view["start"]]]
    fig.update_yaxes(type="log", row=1, col=1)
    base_layout(fig, theme_mode(), "Aufmerksamkeits-Spitzen: rot = nahe Hoch (Euphorie), grün = nach −15 % (Panik)",
                height=420)
    fig.update_layout(shapes=shapes, bargap=0)
    plot(fig, key=f"{key}_att_chart")
    with st.expander("Zahlen: Was passierte nach Aufmerksamkeits-Spitzen? (ab 2016, Regeln vorher festgelegt)"):
        tab = at.stats(d)
        st.dataframe(tab, hide_index=True, width="stretch", key=f"{key}_att_tab",
                     column_config={c: PCT for c in tab.columns if c not in ("Lage", "Bedeutung", "Fälle")})
        st.caption("Spitze = Wikipedia-Aufrufe (Vortag) ≥ 2 Standardabweichungen über dem Jahresschnitt, neue Episode "
                   "erst nach 10 ruhigen Tagen. Euphorie = Kurs ≤ 5 % unter dem 30-T.-Hoch, Panik = ≥ 15 % darunter. "
                   "«Bewegung 30 T.» = wie stark sich BTC danach bewegte (egal welche Richtung) – liegt sie über "
                   "«normal», bestätigt das die Risiko-Idee. Wenige Fälle → als Warnung nutzen, nicht als Signal. "
                   "Kein Teil der eingefrorenen Konsens-Regeln.")
