"""Coin-Screener (Spaghetti): alle Coins normiert auf 100, die besten nach CVD hervorgehoben – mit Replay."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.components.replay import global_replay
from src.components.ui import plot, theme_mode
from src.crypto import coin_cvd as cc
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")
TOP_COLORS = ["#1baf7a", "#26d9b0", "#7cb342", "#4a90e2", "#90caf9"]


@st.cache_data(ttl=12 * 3600, max_entries=1, show_spinner=False)
def _load(day: int):
    return cc.fetch(365)


@st.cache_data(ttl=12 * 3600, max_entries=6, show_spinner=False)
def _panel(day: int, lookback: int):
    data, _ = _load(day)
    return cc.panel(data, lookback)


def page() -> None:
    st.title("Coin-Screener nach CVD")
    st.caption("Welche Coins kaufen die Wale, während Retail verkauft? Score = (Wal-CVD 100k–10M − Retail-CVD 0–10k) "
               "der letzten Tage geteilt durch das Handelsvolumen. Spaghetti-Chart: alle Coins auf 100 gesetzt, die "
               "besten nach Score farbig. Mit dem Replay siehst du, wie die damals besten Coins danach liefen.")
    day = int(time.time() // 86400)
    with st.spinner("Lade 1 Jahr 4h-Daten für ~24 Coins (Kurse + Wal-/Retail-CVD) … erstes Laden 1–3 Min., "
                    "danach 12 Std. gespeichert"):
        data, err = _load(day)
    if not data:
        st.error(f"Keine Coin-Daten: {err}")
        return
    if err:
        st.caption("Nicht verfügbar: " + ", ".join(f"{c} ({e[:40]})" for c, e in err.items()))
    c = st.columns(3)
    lookback = c[0].select_slider("Rückblick für den Score", [3, 7, 14], value=7, key="cs_lb",
                                  format_func=lambda x: f"{x} Tage")
    top_n = c[1].select_slider("Top-Coins", [3, 5], value=3, key="cs_n")
    h_days = c[2].select_slider("Danach anschauen", [3, 7, 14], value=7, key="cs_h", format_func=lambda x: f"{x} Tage")
    if (lookback, top_n, h_days) != (7, 3, 7):
        st.caption("⚠️ Standard ist 7 Tage / Top 3 / 7 Tage (vorher festgelegt). Andere Einstellungen sind zum "
                   "Erkunden – wer lange dreht, findet zufällig eine, die gut aussieht.")
    p = _panel(day, lookback)

    rp, cut, fut = global_replay("cs", "⏪ Replay – Rangliste zu einem früheren Zeitpunkt (gleicher Zeitpunkt wie auf "
                                       "den anderen BTC-Seiten)", step=pd.Timedelta(hours=4),
                                 step_label="1 Kerze (4 Std.)", time_step=4 * 3600)
    ix = p["score"].dropna(how="all").index
    t = ix[-1] if not (rp and cut is not None) else ix[ix <= cut][-1] if (ix <= cut).any() else ix[0]
    rk = ranking(p, t, top_n)
    if rk.empty:
        st.info("Zu wenig Daten für eine Rangliste zu diesem Zeitpunkt.")
        return
    h = h_days * cc.BARS_DAY
    show_future = bool(rp and fut)
    fwd = cc.forward(p, t, h) if show_future else pd.Series(dtype=float)
    st.markdown(f"##### Rangliste am {t.tz_convert('Europe/Zurich'):%d.%m.%Y %H:%M}")
    plot(spaghetti(p, t, rk, top_n, lookback, h if show_future else 0, theme_mode()), key="cs_chart")

    tab = rk.copy()
    if len(fwd):
        tab[f"Danach {h_days} T."] = fwd.reindex(tab.index)
    tab = tab.reset_index(names="Coin")
    st.dataframe(tab, hide_index=True, width="stretch", key="cs_rank",
                 column_config={k: PCT for k in tab.columns if k not in ("Rang", "Coin", "Score")}
                 | {"Score": st.column_config.NumberColumn(format="%.3f")})
    if len(fwd):
        top = rk.index[:top_n]
        bot = rk.index[-top_n:]
        st.caption(f"Danach {h_days} Tage: Top {top_n} Ø {fwd.reindex(top).mean():+.1%} · alle Ø {fwd.mean():+.1%} · "
                   f"Bottom {top_n} Ø {fwd.reindex(bot).mean():+.1%} (ohne Kosten)")

    st.markdown(f"##### Test über 1 Jahr: Top {top_n} nach Score, alle {h_days} Tage neu gewählt")
    bt = cc.backtest(p, top_n, h_days)
    if bt.empty:
        st.info("Zu wenig Daten für den Test.")
        return
    if rp and cut is not None:
        bt = bt[bt.index + pd.Timedelta(days=h_days) <= cut]                 # nur, was damals schon bekannt war
    sm = cc.summary(bt)
    st.dataframe(sm, hide_index=True, width="stretch", key="cs_sum",
                 column_config={k: PCT for k in ("Ø Top", "Ø Alle", "Ø Bottom", "Top − Alle", "Top schlägt Alle")}
                 | {"t-Wert": st.column_config.NumberColumn(format="%.2f")})
    st.caption(f"Je Periode: Top {top_n} gleich gewichtet gekauft, {h_days} Tage gehalten, 0,2 % Kosten. «Top − Alle» "
               "= wie viel besser die Auswahl war als einfach alle Coins zu kaufen. t-Wert über 2 ≈ kaum Zufall. "
               "Beide Hälften sollten positiv sein. Coins mit fehlenden Daten fallen raus (Survivorship gering, da "
               "nur grosse Coins).")
    eq = (1 + bt[["Top", "Alle", "Bottom", "BTC"]].fillna(0)).cumprod()
    fig = go.Figure()
    for col, color in (("Top", "#1baf7a"), ("Alle", "#e8e8e8"), ("Bottom", "#e34948"), ("BTC", "#fab219")):
        fig.add_trace(go.Scatter(x=eq.index, y=(eq[col] - 1) * 100, name=col, line=dict(color=color, width=1.6)))
    fig.add_hline(y=0, line=dict(color="#888", dash="dot"))
    base_layout(fig, theme_mode(), "Equity: Top gegen alle Coins (%)", height=340)
    plot(fig, key="cs_eq")
    with st.expander("Alle Perioden"):
        z = bt.reset_index()
        z["t"] = z["t"].dt.tz_convert("Europe/Zurich").dt.strftime("%d.%m.%y")
        st.dataframe(z.iloc[::-1], hide_index=True, width="stretch", key="cs_bt",
                     column_config={k: PCT for k in ("Top", "Alle", "Bottom", "BTC")})
    st.caption("Ich bin kein Finanzberater – statistische Auswertung, keine Empfehlung.")


def ranking(p: dict, t: pd.Timestamp, top_n: int) -> pd.DataFrame:
    return cc.ranking(p, t)


def spaghetti(p: dict, t: pd.Timestamp, rk: pd.DataFrame, top_n: int, lookback: int, fut_bars: int,
              mode: str) -> go.Figure:
    close = p["close"]
    i = close.index.get_indexer([t])[0]
    a = max(0, i - lookback * cc.BARS_DAY)
    b = min(len(close) - 1, i + fut_bars)
    w = close.iloc[a:b + 1]
    norm = w / w.loc[t] * 100
    top = list(rk.index[:top_n])
    bot = list(rk.index[-top_n:])
    fig = go.Figure()
    for coin in norm.columns:
        if coin in top or coin in bot or norm[coin].isna().all():
            continue
        fig.add_trace(go.Scatter(x=norm.index, y=norm[coin], name=coin, mode="lines", showlegend=False,
                                 line=dict(color="rgba(160,160,160,0.35)", width=1),
                                 hovertemplate=f"{coin}: %{{y:.1f}}<extra></extra>"))
    for coin in bot:
        fig.add_trace(go.Scatter(x=norm.index, y=norm[coin], name=f"↓ {coin}", mode="lines",
                                 line=dict(color="#e34948", width=1.4, dash="dot"),
                                 hovertemplate=f"{coin}: %{{y:.1f}}<extra></extra>"))
    for k, coin in enumerate(top):
        fig.add_trace(go.Scatter(x=norm.index, y=norm[coin], name=f"★ {coin}", mode="lines",
                                 line=dict(color=TOP_COLORS[k % len(TOP_COLORS)], width=2.8),
                                 hovertemplate=f"{coin}: %{{y:.1f}}<extra></extra>"))
    fig.add_hline(y=100, line=dict(color="#888", dash="dot"))
    shapes = [dict(type="line", xref="x", yref="paper", x0=t, x1=t, y0=0, y1=1,
                   line=dict(color="#fab219", width=2, dash="dash"))]
    if fut_bars:
        shapes.append(dict(type="rect", xref="x", yref="paper", x0=t, x1=norm.index[-1], y0=0, y1=1,
                           fillcolor="#888", opacity=0.08, line_width=0, layer="below"))
    base_layout(fig, mode, f"Alle Coins = 100 am Stichtag · ★ Top {top_n} nach CVD-Score · ↓ schlechteste {top_n}"
                + (" · grau = danach" if fut_bars else ""), height=520)
    fig.update_layout(shapes=shapes, yaxis_title="Kurs (Stichtag = 100)")
    return fig


__all__ = ["page", "np"]
