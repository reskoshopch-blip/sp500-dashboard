"""Eigene Sektion «Positionierung»: Top-Trader-Setups (15m), mit keiner anderen Seite verbunden."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.crypto import positioning as ps
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")
GREEN, RED = "#1baf7a", "#e34948"


@st.cache_data(ttl=6 * 3600, max_entries=3, show_spinner=False)
def _cached(days: int, bucket: int, v: int = 2):
    df, info = ps.fetch(days)
    if any(k not in df or df[k].notna().sum() < 500 for k in ("pos", "acc")) and \
            any("429" in str(x) for x in info.values()):
        raise RuntimeError(f"Hyblock-Anfragelimit (429) – unvollständig, nicht gespeichert: {info}")
    return ps.build(df), info


def _load(days: int, bucket: int):
    """Fehler und vom Rate-Limit abgeschnittene Daten werden NICHT gespeichert (sonst 6 Std. kaputt)."""
    try:
        d, info = _cached(days, bucket)
        return d, info, None
    except Exception as exc:  # noqa: BLE001
        return None, {}, str(exc)[:2000]


def page() -> None:
    st.title("Top-Trader-Setups (15m)")
    st.caption("Binance Top Trader **Positions** (kapitalgewichtet, «Wale») und **Accounts** (Anzahl Konten): "
               "Veränderung des Long-Anteils über 12 Stunden gegen den Kurs. Vier feste Setups, vorher festgelegt, "
               "mit Einzeltrades, Kosten, Zufallsvergleich und beiden Hälften getestet. Eigenständig – mit keiner "
               "anderen Seite verbunden.")
    days = st.radio("Testzeitraum", [180, 365, 730], index=0, horizontal=True, key="ps_days",
                    format_func=lambda x: {180: "6 Monate", 365: "1 Jahr", 730: "2 Jahre"}[x],
                    help="2 Jahre lädt rund 70 000 Kerzen je Reihe – erstes Laden dauert länger.")
    with st.spinner("Lade 15-Minuten-Kerzen und Top-Trader-Daten … (erstes Laden 1–3 Min., danach 6 Std. gespeichert)"):
        d, info, err = _load(days, int(time.time() // (6 * 3600)))
    if err or d is None:
        st.error("Daten nicht abrufbar." + (" Hyblock-Anfragelimit (429): 1–2 Minuten warten, dann neu laden."
                                            if err and "429" in err else ""))
        if st.button("🔄 Neu laden", key="ps_reload"):
            st.rerun()
        with st.expander("Details (für Claude)"):
            st.code(err or "keine Daten")
        return
    miss = [n for k, n in (("pos", "Positions"), ("acc", "Accounts")) if k not in d or d[k].notna().sum() < 500]
    if miss:
        st.warning(f"Hyblock lieferte keine Daten für: {', '.join(miss)}. Die betroffenen Setups bleiben leer.")
        with st.expander("Details (für Claude)"):
            st.json(info)

    full = d
    cut, fut = _replay(full)
    if cut is not None:
        d = full[full.index <= cut]
        if len(d) < 200:
            st.warning("Zu wenig Daten vor diesem Zeitpunkt.")
            return
    s = ps.status(d)
    if s:
        act = [ps.SETUPS[k][0] for k, t in s["active"].items() if t is not None]
        f = lambda x, u: "–" if x is None or pd.isna(x) else f"{x:+.2f}{u}"  # noqa: E731
        c = st.columns(4)
        c[0].metric("Kurs 12 h", f(s["ret12"], " %"))
        c[1].metric("Positions 12 h", f(s["pos12"], " Pkt."),
                    help=f"Long-Anteil jetzt {s['pos']:.1f} %" if pd.notna(s.get("pos")) else None)
        c[2].metric("Accounts 12 h", f(s["acc12"], " Pkt."),
                    help=f"Long-Anteil jetzt {s['acc']:.1f} %" if pd.notna(s.get("acc")) else None)
        c[3].metric("Stand", f"{s['t'].tz_convert('Europe/Zurich'):%d.%m. %H:%M}")
        if act:
            st.error("**Aktiv (letzte 4 Std.):** " + " · ".join(act)) if any("🔴" in a or "⚠️" in a for a in act) \
                else st.success("**Aktiv (letzte 4 Std.):** " + " · ".join(act))
        else:
            st.info("Gerade ist kein Setup aktiv.")

    span = st.radio("Chart", ["3 Tage", "2 Wochen", "1 Monat", "3 Monate"], index=1, horizontal=True, key="ps_span")
    n = {"3 Tage": 3, "2 Wochen": 14, "1 Monat": 30, "3 Monate": 90}[span] * 96
    show = st.multiselect("Setups im Chart", list(ps.SETUPS), default=["short_pos", "long_acc"],
                          format_func=lambda k: ps.SETUPS[k][0], key="ps_show")
    future = full[(full.index > d.index[-1]) & (full.index <= d.index[-1] + pd.Timedelta(days=3))] \
        if cut is not None and fut else None
    plot(chart(d.iloc[-n:], show, theme_mode(), future), key="ps_chart")
    st.caption("Hintergrund = Setup aktiv (rot = Short-Setups, grün = Long-Setups). Unten: Veränderung des "
               "Long-Anteils über 12 Stunden in Prozentpunkten.")

    st.markdown("##### Was passierte danach? (Einzeltrades, mit Kosten)")
    if cut is not None:
        st.caption("Die Statistik nutzt immer den ganzen Testzeitraum – das Replay betrifft Status und Chart.")
    tab = ps.stats(full)
    if tab.empty:
        st.info("Zu wenig Daten.")
        return
    st.dataframe(tab.drop(columns=["key"]), hide_index=True, width="stretch", key="ps_stats",
                 column_config={c: PCT for c in ("Treffer", "KI 95 % von", "KI 95 % bis", "Ø netto", "Ø Zufall",
                                                 "1. Hälfte Ø", "2. Hälfte Ø", "Max. Drawdown")}
                 | {"p vs. Zufall": st.column_config.NumberColumn(format="%.3f"),
                    "Profit Factor": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Einstieg zur Eröffnung der nächsten 15m-Kerze, feste Haltedauer, eine Position je Setup, neue "
               "Episode frühestens 1 Tag nach dem letzten Signal. Kosten: 0,05 % Gebühr + 0,02 % Slippage je Seite, "
               "Funding 0,01 % je 8 h. «Ø Zufall» = gleich viele Einstiege an zufälligen Kerzen, p = wie oft Zufall "
               "mindestens so gut war. ✅ nur mit ≥ 20 Trades, p < 0,05 und beiden Hälften positiv.")

    k = st.selectbox("Einzeltrades anzeigen", list(ps.SETUPS), format_func=lambda x: ps.SETUPS[x][0], key="ps_tr")
    tr = ps.trades(full, k)
    if len(tr):
        z = lambda s_: pd.to_datetime(s_, utc=True).dt.tz_convert("Europe/Zurich").dt.strftime("%d.%m.%y %H:%M")  # noqa: E731
        view = tr.assign(**{c: z(tr[c]) for c in ("Signal", "Einstieg", "Ausstieg") if c in tr})
        st.dataframe(view.iloc[::-1], hide_index=True, width="stretch", key="ps_trades",
                     column_config={"brutto": PCT, "netto": PCT})
    else:
        st.caption("Keine Trades in diesem Zeitraum.")

    with st.expander("Regeln (fest, vorher definiert) und Quelle"):
        for key, (name, side, hold, rule) in ps.SETUPS.items():
            st.markdown(f"**{name}** – {rule}")
        st.caption(" · ".join(f"{k.replace('_quelle', '')}: {v}" for k, v in info.items() if k.endswith("_quelle")))
    st.caption("Ich bin kein Finanzberater – statistische Auswertung, keine Empfehlung.")


def _shift(delta: pd.Timedelta) -> None:
    ss = st.session_state
    t = pd.Timestamp.combine(ss["ps_rp_date"], ss["ps_rp_time"]) + delta
    ss["ps_rp_date"], ss["ps_rp_time"] = t.date(), t.time()


def _replay(full: pd.DataFrame) -> tuple[pd.Timestamp | None, bool]:
    """Eigenes Replay nur für diese Seite (nicht mit den anderen BTC-Seiten verbunden)."""
    ss = st.session_state
    if not st.toggle("⏪ Replay", key="ps_replay", help="Nur für diese Seite – zeigt Status und Chart zu einem "
                                                       "früheren Zeitpunkt, so als wäre jetzt dieser Moment."):
        return None, True
    last = full.index[-1].tz_convert("Europe/Zurich")
    if "ps_rp_date" not in ss:
        t0 = last - pd.Timedelta(days=7)
        ss["ps_rp_date"], ss["ps_rp_time"] = t0.date(), t0.floor("15min").time()
    c = st.columns([2, 2, 1, 1, 1, 1, 1, 1])
    c[0].date_input("Datum", key="ps_rp_date", max_value=last.date(),
                    min_value=full.index[0].tz_convert("Europe/Zurich").date())
    c[1].time_input("Uhrzeit (Zürich)", key="ps_rp_time", step=900)
    for col, (lab, dl, k) in zip(c[2:], (("◀◀", -pd.Timedelta(days=1), "b1"), ("◀ 4h", -pd.Timedelta(hours=4), "b2"),
                                         ("◀", -pd.Timedelta(minutes=15), "b3"), ("▶", pd.Timedelta(minutes=15), "b4"),
                                         ("4h ▶", pd.Timedelta(hours=4), "b5"), ("▶▶", pd.Timedelta(days=1), "b6"))):
        col.button(lab, key=f"ps_{k}", on_click=_shift, args=(dl,), width="stretch")
    fut = st.checkbox("Zeigen, was danach passierte (3 Tage)", key="ps_rp_future")
    t = pd.Timestamp.combine(ss["ps_rp_date"], ss["ps_rp_time"]).tz_localize("Europe/Zurich").tz_convert("UTC")
    return t, bool(fut)


def chart(d: pd.DataFrame, show: list[str], mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.65, 0.35])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTC 15m", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach", increasing_line_color="#9a9a9a",
                                     decreasing_line_color="#5a5a5a", opacity=0.6), row=1, col=1)
    for col, nm, c in (("pos12", "Positions 12 h", "#3ec43e"), ("acc12", "Accounts 12 h", "#5b8def")):
        if col in d and d[col].notna().any():
            fig.add_trace(go.Scatter(x=d.index, y=d[col], name=nm, line=dict(color=c, width=1.3)), row=2, col=1)
    for y, c in ((2, "#888"), (-2, "#888"), (-3, "#5b8def")):
        fig.add_hline(y=y, line=dict(color=c, dash="dot", width=1), row=2, col=1)
    fig.add_hline(y=0, line=dict(color="#666", width=1), row=2, col=1)
    shapes = []
    for k in show:
        m = d[f"sig_{k}"]
        if not m.any():
            continue
        color = RED if ps.SETUPS[k][1] == "Short" else GREEN
        grp = (m != m.shift()).cumsum()
        for _, g in d[m].groupby(grp[m]):
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=g.index[0],
                               x1=g.index[-1] + pd.Timedelta(minutes=15), y0=0, y1=1, fillcolor=color,
                               opacity=0.18, line_width=0, layer="below"))
    if future is not None and len(future):
        shapes.append(dict(type="line", xref="x", yref="paper", x0=d.index[-1], x1=d.index[-1], y0=0, y1=1,
                           line=dict(color="#fab219", width=2, dash="dash")))
    base_layout(fig, mode, "BTC 15m – Top-Trader-Positionierung", height=680)
    fig.update_layout(xaxis_rangeslider_visible=False, shapes=shapes)
    return fig
