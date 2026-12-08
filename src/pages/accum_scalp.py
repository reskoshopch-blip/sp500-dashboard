"""Akkumulations-Scalps (15m) – eigene Seite in «Positionierung», mit keiner anderen Seite verbunden."""
from __future__ import annotations

import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.crypto import accum_scalp as az
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")
GREEN = "#1baf7a"
COL = {"bids": "#5b8def", "wale": "#26c6da", "beide": "#ffd54f"}


@st.cache_data(ttl=3 * 3600, max_entries=2, show_spinner=False)
def _cached(days: int, bucket: int, v: int = 1):
    df, info = az.fetch(days)
    if any("429" in str(x) for x in info.values()):
        raise RuntimeError(f"Hyblock-Anfragelimit (429) – unvollständig, nicht gespeichert: {info}")
    return az.build(df), info


def page() -> None:
    st.title("Akkumulations-Scalps (15m)")
    st.caption("Kurze Long-Trades (1–4 Std.), wenn der Kurs fällt, aber Käufer ihn auffangen: viele Bids im Spot-"
               "Orderbuch oder Wale, die Positionen aufbauen. Regeln vorher festgelegt, Einzeltrades mit Kosten. "
               "Wichtig: die Bewegungen sind klein – entscheidend ist «Ø netto» (nach Kosten). Am besten als "
               "Einstiegs-Timing zusammen mit einem Long-Rahmen (4h-Kombi im Long-Finder). Mit keiner anderen Seite "
               "verbunden.")
    days = st.radio("Testzeitraum", [90, 180, 365], index=1, horizontal=True, key="as_days",
                    format_func=lambda x: {90: "3 Monate", 180: "6 Monate", 365: "1 Jahr"}[x])
    with st.spinner("Lade 15m-Kerzen, Top-Trader-Positions und Orderbuch … (erstes Laden 1–2 Min.)"):
        try:
            d, info = _cached(days, int(time.time() // (3 * 3600)))
        except Exception as exc:  # noqa: BLE001
            st.error("Daten nicht abrufbar." + (" Hyblock-Anfragelimit: 1–2 Min. warten, dann neu laden."
                                                if "429" in str(exc) else ""))
            with st.expander("Details (für Claude)"):
                st.code(str(exc)[:2000])
            if st.button("🔄 Neu laden", key="as_reload"):
                st.rerun()
            return
    miss = [n for c, n in (("pos", "Positions"), ("ba_ratio", "Bid/Ask")) if c not in d or d[c].notna().sum() < 500]
    if miss:
        st.warning("Keine Daten für: " + ", ".join(miss))
        with st.expander("Details (für Claude)"):
            st.json(info)

    full = d
    cut, fut = _replay(full)
    if cut is not None:
        d = full[full.index <= cut]
    calm = st.toggle("Nur in ruhiger Phase", value=True, key="as_calm", help=az.RUHIG_RULE)
    s = az.status(d, calm)
    r = s["row"]
    c = st.columns(5)
    f = lambda x, u="", m=1: "–" if pd.isna(x) else f"{x * m:+.2f}{u}"  # noqa: E731
    c[0].metric("Kurs 4 h", f(r.get("ret4h"), " %", 100))
    c[1].metric("Bid/Ask 0–2 % (4 h)", f(r.get("ba16")))
    c[2].metric("Positions 12 h", f(r.get("pos12"), " Pkt."))
    c[3].metric("Markt", "ruhig" if s["ruhig"] else "volatil")
    c[4].metric("Stand", f"{s['t'].tz_convert('Europe/Zurich'):%d.%m. %H:%M}")
    act = [az.SETUPS[k] for k, on in s["active"].items() if on]
    (st.success if act else st.info)(("**Aktiv (letzte Stunde):** " + " · ".join(act)) if act
                                     else "Gerade kein Akkumulations-Scalp aktiv.")

    span = st.radio("Chart", ["1 Tag", "3 Tage", "1 Woche", "2 Wochen"], index=1, horizontal=True, key="as_span")
    n = {"1 Tag": 1, "3 Tage": 3, "1 Woche": 7, "2 Wochen": 14}[span] * 96
    future = full[(full.index > d.index[-1]) & (full.index <= d.index[-1] + pd.Timedelta(hours=8))] \
        if cut is not None and fut else None
    plot(chart(d.iloc[-n:], theme_mode(), future, calm), key="as_chart")

    st.markdown("##### Was passierte danach? (Einzeltrades, Long)")
    tab = az.stats(full)
    if not tab.empty:
        st.dataframe(tab.drop(columns=["key"]), hide_index=True, width="stretch", key="as_stats",
                     column_config={k: PCT for k in ("Treffer", "Ø brutto", "Ø netto", "Ø Zufall", "1. Hälfte Ø",
                                                     "2. Hälfte Ø")}
                     | {"p vs. Zufall": st.column_config.NumberColumn(format="%.3f"),
                        "Profit Factor": st.column_config.NumberColumn(format="%.2f")})
        st.caption("«nur ruhig» = Signale nur, wenn die 24 Std. vor dem Fall ruhiger waren als der 30-Tage-Median. "
                   "«ohne Filter» zum Vergleich: so siehst du, ob der Filter wirklich etwas bringt.")
        st.caption("Einstieg Eröffnung der nächsten 15m-Kerze, feste Haltedauer, neue Episode frühestens 4 Std. nach "
                   "dem letzten Signal. «Ø brutto» ohne Kosten, «Ø netto» mit 0,05 % Gebühr + 0,02 % Slippage je "
                   "Seite. Mit Limit-Orders (Maker) wären die Kosten kleiner. ✅ nur mit ≥ 20 Trades, p < 0,05 und "
                   "beiden Hälften positiv.")
    k = st.selectbox("Einzeltrades (4 Std.)", list(az.SETUPS), format_func=az.SETUPS.get, key="as_tr")
    tr = az.trades(full, k, ruhig=calm)
    if len(tr):
        z = lambda s_: pd.to_datetime(s_, utc=True).dt.tz_convert("Europe/Zurich").dt.strftime("%d.%m.%y %H:%M")  # noqa: E731
        st.dataframe(tr.assign(**{c_: z(tr[c_]) for c_ in ("Signal", "Einstieg", "Ausstieg")}).iloc[::-1],
                     hide_index=True, width="stretch", key="as_trades", column_config={"brutto": PCT, "netto": PCT})
    from src.crypto import forward as fw
    trs = {name: az.trades(full, k, 16, True) for k, name in az.FWD_MODELS.items()}
    _forward([fw.summary(m, t) for m, t in trs.items()], trs, fw.rule_hash(az.build, az.HOLDS), az.FWD_HASH, "as")
    with st.expander("Regeln (fest, vorher definiert)"):
        for kk, name in az.SETUPS.items():
            st.markdown(f"**{name}** – {az.RULES[kk]}")
        st.markdown(f"**Filter ruhige Phase** – {az.RUHIG_RULE}")
        st.caption("Vortest (Hyblock, 15m, 2 Jahre): A 4 h danach 56 % höher (Basis 50 %), Median +0,13 %; "
                   "B 1–4 h 54–57 % höher, danach kein Vorteil mehr.")
    st.caption("Ich bin kein Finanzberater – statistische Auswertung, keine Empfehlung.")


def _forward(rows: list, trs: dict, cur_hash: str, frozen: str, key: str) -> None:
    from src.crypto import forward as fw
    st.markdown("##### 🔒 Forward-Test (läuft automatisch)")
    frz = fw.FREEZE.tz_convert("Europe/Zurich").strftime("%d.%m.%Y %H:%M")
    if cur_hash == frozen:
        st.caption(f"Regeln eingefroren seit {frz} (Fingerabdruck {frozen}). Jedes Signal danach ist echter "
                   "Out-of-Sample-Test – wird bei jedem Laden automatisch aus den Hyblock-Daten nachgerechnet.")
    else:
        st.error(f"Regel-Code geändert (Fingerabdruck {cur_hash} ≠ {frozen}) – Forward-Test nicht mehr sauber.")
    tab = pd.DataFrame(rows)
    st.dataframe(tab, hide_index=True, width="stretch", key=f"{key}_fwd",
                 column_config={c: PCT for c in ("Backtest Treffer", "Backtest Ø netto", "Forward Treffer",
                                                 "Forward Ø netto", "Forward Summe")})
    new = pd.concat([fw.last_signals(t).assign(Modell=m) for m, t in trs.items()]) if trs else pd.DataFrame()
    if len(new):
        z = lambda s_: pd.to_datetime(s_, utc=True).dt.tz_convert("Europe/Zurich").dt.strftime("%d.%m.%y %H:%M")  # noqa: E731
        st.dataframe(new.assign(**{c: z(new[c]) for c in ("Signal", "Einstieg", "Ausstieg")}), hide_index=True,
                     width="stretch", key=f"{key}_fwd_tr", column_config={"brutto": PCT, "netto": PCT})
    st.caption("Ab ca. 10 Forward-Trades pro Modell lässt sich sagen, ob es hält. Statistik ersetzt keine eigene "
               "technische Analyse – das Modell liefert die Zone, dein Chart den Einstieg.")


def _shift(delta: pd.Timedelta) -> None:
    ss = st.session_state
    t = pd.Timestamp.combine(ss["as_rp_date"], ss["as_rp_time"]) + delta
    ss["as_rp_date"], ss["as_rp_time"] = t.date(), t.time()


def _replay(full: pd.DataFrame):
    ss = st.session_state
    if not st.toggle("⏪ Replay", key="as_replay", help="Nur für diese Seite."):
        return None, True
    last = full.index[-1].tz_convert("Europe/Zurich")
    if "as_rp_date" not in ss:
        t0 = last - pd.Timedelta(days=3)
        ss["as_rp_date"], ss["as_rp_time"] = t0.date(), t0.floor("15min").time()
    c = st.columns([2, 2, 1, 1, 1, 1, 1, 1])
    c[0].date_input("Datum", key="as_rp_date", max_value=last.date(),
                    min_value=full.index[0].tz_convert("Europe/Zurich").date())
    c[1].time_input("Uhrzeit (Zürich)", key="as_rp_time", step=900)
    for col, (lab, dl, k) in zip(c[2:], (("◀◀ 1T", -pd.Timedelta(days=1), "b1"), ("◀ 1h", -pd.Timedelta(hours=1), "b2"),
                                         ("◀", -pd.Timedelta(minutes=15), "b3"), ("▶", pd.Timedelta(minutes=15), "b4"),
                                         ("1h ▶", pd.Timedelta(hours=1), "b5"), ("1T ▶▶", pd.Timedelta(days=1), "b6"))):
        col.button(lab, key=f"as_{k}", on_click=_shift, args=(dl,), width="stretch")
    fut = st.checkbox("Zeigen, was danach passierte (8 Std.)", key="as_rp_future")
    t = pd.Timestamp.combine(ss["as_rp_date"], ss["as_rp_time"]).tz_localize("Europe/Zurich").tz_convert("UTC")
    return t, bool(fut)


def chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None, calm: bool = True) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.6, 0.2, 0.2])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTC 15m", increasing_line_color=GREEN, decreasing_line_color="#e34948"),
                  row=1, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach", increasing_line_color="#9a9a9a",
                                     decreasing_line_color="#5a5a5a", opacity=0.6), row=1, col=1)
    if "ba16" in d:
        fig.add_trace(go.Bar(x=d.index, y=d["ba16"], name="Bid/Ask 0–2 % (4 h)",
                             marker_color=["#5b8def" if v >= 0 else "#e34948" for v in d["ba16"].fillna(0)]),
                      row=2, col=1)
        fig.add_hline(y=0.15, line=dict(color="#888", dash="dot", width=1), row=2, col=1)
    if "pos_anchor" in d:
        fig.add_trace(go.Bar(x=d.index, y=d["pos_anchor"], name="Positions seit 00:00 UTC (wie Hyblock Anchored Daily)",
                             marker_color="rgba(76,175,80,0.45)"), row=3, col=1)
    if "pos12" in d:
        fig.add_trace(go.Scatter(x=d.index, y=d["pos12"], name="Positions 12 h", line=dict(color="#26c6da")),
                      row=3, col=1)
        fig.add_hline(y=2, line=dict(color="#888", dash="dot", width=1), row=3, col=1)
    shapes = []
    for k in az.SETUPS:
        m = d[f"sig_{k}{'_r' if calm else ''}"]
        grp = (m != m.shift()).cumsum()
        for _, g in d[m].groupby(grp[m]):
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=g.index[0],
                               x1=g.index[-1] + pd.Timedelta(minutes=15), y0=0.42, y1=1, fillcolor=COL[k],
                               opacity=0.25, line_width=0, layer="below"))
    if future is not None and len(future):
        shapes.append(dict(type="line", xref="x", yref="paper", x0=d.index[-1], x1=d.index[-1], y0=0, y1=1,
                           line=dict(color="#fab219", width=2, dash="dash")))
    if calm and "ruhig" in d:
        v = ~d["ruhig"]
        grp = (v != v.shift()).cumsum()
        for _, g in d[v].groupby(grp[v]):
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=g.index[0],
                               x1=g.index[-1] + pd.Timedelta(minutes=15), y0=0.97, y1=1, fillcolor="#e34948",
                               opacity=0.5, line_width=0))
    base_layout(fig, mode, "BTC 15m – Akkumulation (blau = Bids, türkis = Wale, gelb = beides; roter Streifen oben = volatil)", height=700)
    fig.update_layout(xaxis_rangeslider_visible=False, bargap=0, shapes=shapes)
    return fig
