"""Rohstoffe & Inflationsdruck: Weizen, Mais, Soja, Öl, Benzin, Diesel, Gas, Kupfer u.a. als Inflations-Frühindikator."""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.config import get_settings
from src.visualization.charts import PALETTE, STATUS, base_layout

PCT = st.column_config.NumberColumn(format="percent")


def _g():
    return get_settings().data_dir / "geo"


@st.cache_data(show_spinner=False)
def load(version: float, data_dir: str):
    d = pd.read_parquet(_g() / "commodities_daily.parquet")
    d["d"] = pd.to_datetime(d["d"])
    return d.set_index("d"), pd.read_parquet(_g() / "commodities_table.parquet")


def page() -> None:
    st.title("Rohstoffe & Inflationsdruck")
    st.caption("Steigen Weizen, Mais, Soja, Öl, Benzin, Diesel oder Gas stark gegenüber dem Vorjahr, kommt das mit "
               "einigen Monaten Verzögerung in der Inflation an – und damit bei Zinsen, Gold und Aktien.")
    j = _g() / "commodities.json"
    if not j.exists():
        st.info("Noch keine Daten. Auf dem PC `rohstoffe.bat` ausführen (danach automatisch mit dem Update).")
        return
    meta = json.loads(j.read_text(encoding="utf-8"))
    d, table = load((_g() / "commodities_daily.parquet").stat().st_mtime, str(get_settings().data_dir))
    sc = meta.get("score")
    lvl = ("🔴 Hoher Inflationsdruck" if sc is not None and sc >= 80 else "🟡 Erhöht" if sc is not None and sc >= 60
           else "🟢 Tiefer Druck" if sc is not None and sc <= 20 else "⚪ Normal")
    c = st.columns(4)
    c[0].metric("Inflationsdruck-Index", f"{sc:.0f} / 100" if sc is not None else "–", lvl, delta_color="off",
                help="Perzentil der gewichteten Vorjahresveränderung (Energie 45 %, Nahrung 40 %, Kupfer 15 %) "
                     "gegenüber den letzten 10 Jahren.")
    for col, g in zip(c[1:], ("Energie", "Nahrung", "Industrie")):
        v = meta["groups"].get(g)
        col.metric(f"{g} (Vorjahr)", f"{v:+.0%}" if v is not None else "–")
    st.caption(f"Stand {meta['date']}" + (f" · nicht geladen: {', '.join(meta['failed'])}" if meta.get("failed")
                                         else ""))

    st.markdown("##### Einzelne Rohstoffe")
    t = table.sort_values("Vorjahr", ascending=False)
    st.dataframe(t.drop(columns="Ticker"), hide_index=True, width="stretch",
                 column_config={"Vorjahr": PCT, "3 Monate": PCT, "1 Woche": PCT,
                                "Kurs": st.column_config.NumberColumn(format="%.2f")})
    plot(chart(d, theme_mode()), "comm_chart")
    st.markdown("##### Was folgte auf hohen bzw. tiefen Druck? (Durchschnitt der nächsten 3 Monate)")
    bt = pd.DataFrame(meta["backtest"])
    st.dataframe(bt, hide_index=True, width="stretch",
                 column_config={c: (st.column_config.NumberColumn(format="%+.2f") if "Pp." in c else PCT)
                                for c in bt.columns if "3M" in c})
    st.caption("10J-Rendite in Prozentpunkten, Gold und S&P 500 in Prozent. Überlappende Zeiträume – eine Tendenz, "
               "kein Handelssignal. Wichtig für dich: hoher Druck = Zinsen eher hoch → Gegenwind für die erwartete "
               "Fed-Wende; fallender Druck (v.a. Energie) = Rückenwind dafür.")


def chart(d: pd.DataFrame, mode: str) -> go.Figure:
    p = PALETTE[mode]
    x = d.dropna(subset=["score"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=x.index, y=x["score"], name="Inflationsdruck (0–100)",
                             line=dict(color=p["series"][2], width=1.5),
                             hovertemplate="%{x|%d.%m.%Y}: %{y:.0f}<extra></extra>"), secondary_y=False)
    if "m_^TNX" in x:
        fig.add_trace(go.Scatter(x=x.index, y=x["m_^TNX"], name="10J-Rendite USA (%)",
                                 line=dict(color=p["series"][0], width=1.2),
                                 hovertemplate="%{y:.2f} %<extra>10J</extra>"), secondary_y=True)
    for y, col in ((80, STATUS["NA"]), (20, STATUS["ok"])):
        fig.add_hline(y=y, line=dict(color=col, dash="dash", width=1))
    fig.update_yaxes(title_text="Inflationsdruck", range=[0, 100], secondary_y=False)
    fig.update_yaxes(title_text="10J-Rendite %", secondary_y=True, showgrid=False)
    fig = base_layout(fig, mode, "Rohstoff-Inflationsdruck und 10-jährige US-Rendite", height=420)
    fig.update_layout(legend=dict(orientation="h", y=-0.15))
    return fig
