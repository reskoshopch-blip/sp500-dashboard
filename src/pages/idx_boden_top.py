"""Index Boden- & Top-Finder (Nasdaq 100, S&P 500): VIX-Laufzeitstruktur, Vola, Rückgang, CNN Fear & Greed."""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.cloud.pull import is_cloud
from src.components.ui import plot, theme_mode
from src.config import get_settings
from src.crypto.boden_top import episodes
from src.markets.idx_boden_top import CALM_TERM, MARKETS
from src.visualization.charts import PALETTE, STATUS, base_layout

PCT = st.column_config.NumberColumn(format="percent")
GREEN, RED = STATUS["ok"], STATUS["NA"]
HEAD = {"stark": "🟢🟢 Starkes Boden-Signal", "einstieg": "🟢 Panik vorbei – Einstiegszone", "boden": "🟢 Boden-Zone",
        "top": "🔴 Top-Warnung", "neutral": "⚪ Neutral"}


def _dir():
    return get_settings().data_dir / "markets"


@st.cache_data(show_spinner=False)
def load(key: str, version: float, data_dir: str) -> pd.DataFrame:
    d = pd.read_parquet(_dir() / f"idx_{key}.parquet")
    d["d"] = pd.to_datetime(d["d"])
    return d.set_index("d")


def page() -> None:
    st.title("Nasdaq & S&P 500: Boden- & Top-Finder")
    st.caption("Das Gegenstück zum BTC-Finder für Aktien: Panik misst hier die VIX-Laufzeitstruktur (VIX / VIX3M), "
               "Angst der VIX bzw. VXN und CNN Fear & Greed, dazu der Rückgang vom 52-Wochen-Hoch.")
    j = _dir() / "idx_boden_top.json"
    if not j.exists():
        if not is_cloud() and st.button("Jetzt berechnen", type="primary"):
            from src.markets.idx_boden_top import run
            with st.spinner("Lade Indizes, VIX und Fear & Greed …"):
                run()
            st.rerun()
        st.info("Noch keine Daten. Auf dem PC `index_boden.bat` ausführen (danach täglich mit dem Update).")
        return
    meta = json.loads(j.read_text(encoding="utf-8"))
    keys = [k for k in MARKETS if k in meta["markets"]]
    key = st.radio("Markt", keys, format_func=lambda k: MARKETS[k]["label"], horizontal=True, key="idx_mkt")
    m = meta["markets"][key]
    s = m["status"]
    upd = pd.Timestamp(meta["updated_at"]).tz_convert("Europe/Zurich")
    box = {"stark": st.success, "einstieg": st.success, "boden": st.success, "top": st.error,
           "neutral": st.info}[s["level"]]
    box(f"**{HEAD[s['level']]}** – {s['text']}  \nStand {s['date']} · aktualisiert {upd:%d.%m. %H:%M}")
    c = st.columns(5)
    c[0].metric(m["label"], f"{s['close']:,.0f}".replace(",", "'") if s["close"] else "–",
                f"{s['dd']:+.1%} vom Hoch" if s["dd"] is not None else None, delta_color="off")
    c[1].metric("VIX / VIX3M", f"{s['term']:.2f}" if s["term"] else "–",
                ("🟢 Panik > 1" if s["term"] > 1 else ("🔴 sorglos" if s["term"] < CALM_TERM else "normal"))
                if s["term"] else None, delta_color="off",
                help="Über 1: kurzfristige Absicherung teurer als 3 Monate = Panik. Unter 0,85: Sorglosigkeit.")
    c[2].metric("VIX", f"{s['vix']:.1f}" if s["vix"] else "–")
    c[3].metric("VXN" if key == "NDX" else "Vola-Index", f"{s['vol']:.1f}" if s["vol"] else "–",
                f"Angst > {s['vol_high']}" if s["vol"] and s["vol"] > s["vol_high"] else None, delta_color="off")
    c[4].metric("CNN Fear & Greed", f"{s['fg']:.0f}" if s["fg"] is not None else "–",
                ("🟢 Angst" if s["fg"] < 25 else ("🔴 Gier" if s["fg"] > 75 else "–")) if s["fg"] is not None else None,
                delta_color="off")
    if meta.get("errors"):
        st.caption("Nicht abrufbar: " + ", ".join(f"{k}" for k in meta["errors"]))

    d = load(key, (_dir() / f"idx_{key}.parquet").stat().st_mtime, str(get_settings().data_dir))
    span = st.radio("Zeitraum", ["2 Jahre", "5 Jahre", "Alles"], index=1, horizontal=True, key="idx_span")
    if span != "Alles":
        d = d[d.index >= d.index.max() - pd.DateOffset(years=int(span[0]))]
    plot(chart(d, m["label"], theme_mode()), f"idx_chart_{key}")

    st.markdown(f"##### Backtest {m['label']} (ab {m['since'][:4]})")
    bt = pd.DataFrame(m["backtest"])
    st.dataframe(bt, hide_index=True, width="stretch",
                 column_config={c: PCT for c in bt.columns if "höher" in c or c.startswith("Ø")})
    st.caption("Anteil der Signal-Tage, an denen der Index 1 bzw. 3 Monate später höher stand, im Vergleich zu "
               "jedem beliebigen Tag. Bei Top-Signalen ist ein tiefer Wert gut. VIX3M gibt es erst ab 2006, CNN Fear & "
               "Greed je nach Quelle ab 2011 – ältere Tage zählen nur für die Signale ohne diese Werte. Tage überlappen "
               "sich, Panikphasen gibt es nur wenige pro Jahrzehnt.")
    with st.expander("So nutzen"):
        st.markdown(
            "- **Boden-Zone = Zone, kein Einstieg.** In Crashs (2008, 2020, 2022) kam das Signal teils Wochen vor dem "
            "Tief. Der saubere Einstieg ist **«Panik vorbei»** (VIX-Kurve wieder normal) – das entspricht dem "
            "Regime-Wechsel nach dem Sweep.\n"
            "- **Top-Warnung = absichern, nicht shorten.** Sorglosigkeit kann monatelang dauern (z.B. 2017, 2021).\n"
            "- Mit deinen anderen Seiten kombinieren: Markt-Terminal (Trend), Top-Warnung (ML), COT Nasdaq "
            "(bewährte Long-Signale) und GEX.")


def chart(d: pd.DataFrame, label: str, mode: str) -> go.Figure:
    p = PALETTE[mode]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], name=label, line=dict(color=p["text"], width=1.3),
                             hovertemplate="%{x|%d.%m.%Y}: %{y:,.0f}<extra></extra>"), row=1, col=1)
    for col, color in (("boden", GREEN), ("top", RED)):
        for a, b in episodes(d, col, gap=5):
            fig.add_vrect(x0=a, x1=b + pd.Timedelta(days=1), fillcolor=color, opacity=0.16, line_width=0, row=1, col=1)
    pv = d[d["panik_vorbei"].fillna(False).astype(bool)]
    first = pv[~pv.index.to_series().diff().dt.days.fillna(99).lt(10)]
    fig.add_trace(go.Scatter(x=first.index, y=first["close"] * 0.96, mode="markers", name="Panik vorbei (Einstieg)",
                             marker=dict(symbol="triangle-up", size=10, color=GREEN),
                             hovertemplate="%{x|%d.%m.%Y}<extra>Panik vorbei</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["term"], name="VIX / VIX3M", line=dict(color=p["series"][1], width=1),
                             hovertemplate="%{y:.2f}<extra>VIX/VIX3M</extra>"), row=2, col=1)
    fig.add_hline(y=1, line=dict(color=GREEN, dash="dash", width=1), row=2, col=1)
    fig.add_hline(y=CALM_TERM, line=dict(color=RED, dash="dash", width=1), row=2, col=1)
    fig.update_yaxes(type="log", title_text=f"{label} (log.)", row=1, col=1)
    fig.update_yaxes(title_text="VIX/VIX3M", row=2, col=1)
    fig = base_layout(fig, mode, "Grün = Boden-Zone, rot = Sorglosigkeit/Gier, Dreiecke = Panik vorbei", height=560)
    fig.update_layout(legend=dict(orientation="h", y=-0.12))
    return fig
