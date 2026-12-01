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


@st.cache_data(ttl=3600, max_entries=20, show_spinner=False)
def _klines_end(tf: str, days: int, end_ms: int):
    from src.crypto.btc_signal import fetch_klines
    return _guard(fetch_klines, "BTCUSDT", days, None, end_ms, tf)


@st.cache_data(ttl=3600, max_entries=20, show_spinner=False)
def _inputs_end(tf: str, bars: int, end_s: int):
    return _guard(ks.hyblock_inputs, tf, bars, None, end_s)


@st.cache_data(ttl=300, max_entries=6, show_spinner=False)
def _ob(tf: str, bars: int, bucket: int):
    return _guard(ks.orderbook_inputs, tf, bars)


@st.cache_data(ttl=3600, max_entries=20, show_spinner=False)
def _ob_end(tf: str, bars: int, end_s: int):
    return _guard(ks.orderbook_inputs, tf, bars, None, end_s)


def _rp_shift(delta: pd.Timedelta) -> None:
    cur = pd.Timestamp.combine(st.session_state["ks_rp_date"], st.session_state["ks_rp_time"])
    new = min(cur + delta, pd.Timestamp.now(tz="Europe/Zurich").tz_localize(None))
    st.session_state["ks_rp_date"] = new.date()
    st.session_state["ks_rp_time"] = new.time().replace(second=0, microsecond=0)


def replay_controls() -> tuple[pd.Timestamp, bool]:
    if "ks_rp_date" not in st.session_state:
        t0 = (pd.Timestamp.now(tz="Europe/Zurich") - pd.Timedelta(days=3)).tz_localize(None).floor("h")
        st.session_state["ks_rp_date"], st.session_state["ks_rp_time"] = t0.date(), t0.time()
    c = st.columns([2, 2, 1, 1, 1, 1])
    c[0].date_input("Datum", key="ks_rp_date", max_value=pd.Timestamp.now(tz="Europe/Zurich").date(),
                    min_value=(pd.Timestamp.now() - pd.Timedelta(days=1000)).date())
    c[1].time_input("Uhrzeit (Zürich)", key="ks_rp_time", step=3600)
    c[2].button("◀◀", key="ks_b1", on_click=_rp_shift, args=(-pd.Timedelta(days=1),), help="1 Tag zurück", width="stretch")
    c[3].button("◀", key="ks_b2", on_click=_rp_shift, args=(-pd.Timedelta(hours=1),), help="1 Stunde zurück", width="stretch")
    c[4].button("▶", key="ks_b3", on_click=_rp_shift, args=(pd.Timedelta(hours=1),), help="1 Stunde vor", width="stretch")
    c[5].button("▶▶", key="ks_b4", on_click=_rp_shift, args=(pd.Timedelta(days=1),), help="1 Tag vor", width="stretch")
    fut = st.checkbox("Zeigen, was danach passierte", value=True, key="ks_rp_future")
    end = pd.Timestamp.combine(st.session_state["ks_rp_date"], st.session_state["ks_rp_time"])
    return end.tz_localize("Europe/Zurich").tz_convert("UTC").floor("h"), fut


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
    ctx = {"replay": False, "cut": None, "future": True}
    if tf == "1h":
        ctx["replay"] = st.toggle("⏪ Replay – zurück in die Vergangenheit (gilt für alle Modelle unten)",
                                  key="ks_replay")
        if ctx["replay"]:
            ctx["cut"], ctx["future"] = replay_controls()
    for m in models:
        if m.key == "kapitulation_1h":
            votes.append(kapitulation_view(m, ctx))
        elif m.key == "orderbuch_1h":
            st.divider()
            votes.append(orderbuch_view(m, ctx))
    votes += [None] * (ks.SLOTS[tf] - len(votes))
    c = st.columns(2)
    c[0].metric("Konsens Regel A", ks.vote(votes, "A"))
    c[1].metric("Konsens Regel B", ks.vote(votes, "B"))


def kapitulation_view(m: ks.Model, ctx: dict) -> int | None:
    st.subheader(f"Modell 1 · {m.name} ({m.side})")
    st.caption(m.rule)
    if not hb.api_key():
        st.info("Braucht den Hyblock-Schlüssel (HYBLOCK_API_KEY in den Streamlit-Secrets).")
        return None
    replay, cut, show_future = ctx["replay"], ctx["cut"], ctx["future"]
    bucket = int(time.time() // 300)
    with st.spinner("Lade Open Interest, Volume-Delta und Liquidationen …"):
        if replay:
            fut_h = 72
            end_s = min(int(cut.timestamp()) + fut_h * 3600, int(time.time()))
            kl, e1 = _klines_end("1h", 100, end_s * 1000)
            inp, e2 = _inputs_end("1h", 1500, end_s)
        else:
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
    full = d
    future = pd.DataFrame()
    if replay:
        future = d[d.index > cut]
        d = d[d.index <= cut]
        if d.empty:
            st.warning("Für diesen Zeitpunkt gibt es keine Daten.")
            return None
    last = d.iloc[-1]
    active = bool(d["sig_long"].tail(3).any())
    recent = d.index[d["sig_long"]].max() if d["sig_long"].any() else None
    (st.success if active else st.info)(
        f"**{'🟢 Kapitulations-Boden AKTIV' if active else '⚪ Kein Kapitulations-Signal'}** · "
        f"Perzentile (30 T): OI-Delta {last['p_oi']:.0f} · Volume-Delta {last['p_vd']:.0f} · Long-Liqs "
        f"{last['p_ll']:.0f}" + (f"  \nLetztes Signal: {recent.tz_convert('Europe/Zurich'):%d.%m. %H:%M}"
                                  if recent is not None else ""))
    if replay:
        st.caption(f"Stand {cut.tz_convert('Europe/Zurich'):%d.%m.%Y %H:%M} · BTC {last['close']:,.0f} $".replace(",", "'"))
        if len(future) >= 24 and show_future:
            c0 = last["close"]
            parts = []
            for h_ in (1, 4, 24):
                f = future.iloc[:h_]
                parts.append(f"{h_} h: {f['close'].iloc[-1] / c0 - 1:+.2%} (hoch {f['high'].max() / c0 - 1:+.2%}, "
                             f"tief {f['low'].min() / c0 - 1:+.2%})")
            st.markdown("**Was danach passierte:** " + " · ".join(parts))
    span = st.radio("Zeitraum", ["7 Tage", "30 Tage", "Alles"], index=1, horizontal=True, key="ks_span")
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=int(span.split()[0]))]
    plot(chart(view, theme_mode(), future.head(48) if (replay and show_future) else None), key="ks_kap_chart")
    if replay:
        signal_table(full, d, cut, show_future, "sig_long", "Long", "ks_t1")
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


def _episodes(sig: pd.Series, gap: int = 4) -> pd.Series:
    """Nur den ersten Treffer einer Serie markieren (für Balken und Tabelle)."""
    s = sig.fillna(False).astype(bool)
    start = s & ~s.shift(1, fill_value=False).rolling(gap, min_periods=1).max().astype(bool)
    return start


def orderbuch_view(m: ks.Model, ctx: dict) -> int | None:
    st.subheader(f"Modell 2 · {m.name}")
    st.caption(m.rule)
    if not hb.api_key():
        st.info("Braucht den Hyblock-Schlüssel.")
        return None
    replay, cut, show_future = ctx["replay"], ctx["cut"], ctx["future"]
    bucket = int(time.time() // 300)
    with st.spinner("Lade Orderbuch-Ratio, Bot-Tracker und Slippage …"):
        if replay:
            end_s = min(int(cut.timestamp()) + 72 * 3600, int(time.time()))
            kl, e1 = _klines_end("1h", 100, end_s * 1000)
            ob, e2 = _ob_end("1h", 1500, end_s)
        else:
            kl, e1 = _klines("1h", 100, bucket)
            ob, e2 = _ob("1h", 1500, bucket)
    if e1 or kl is None or kl.empty:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return None
    if e2 or ob is None or ob.empty or "ba_ratio" not in ob:
        st.error(f"Hyblock-Orderbuch nicht abrufbar: {e2 or (list(ob.columns) if ob is not None else '')}")
        return None
    d = ks.orderbuch(ob)
    px = kl.copy()
    px["ts"] = pd.to_datetime(px["ts"], utc=True)
    d = d.join(px.set_index("ts")[["open", "high", "low", "close"]], how="inner")
    full, future = d, pd.DataFrame()
    if replay:
        future, d = d[d.index > cut], d[d.index <= cut]
        if d.empty:
            st.warning("Für diesen Zeitpunkt gibt es keine Daten.")
            return None
    last = d.iloc[-1]
    vote = 1 if last["sig_long"] else (-1 if last["sig_short"] else None)
    box = st.success if vote == 1 else st.error if vote == -1 else st.info
    box(f"**{'🟢 LONG – Bids dominieren' if vote == 1 else '🔴 SHORT – Asks dominieren' if vote == -1 else '⚪ Neutral'}**"
        f" · Bid/Ask-Ratio {last['ba_ratio']:+.2f}"
        + (f" · Bot-Delta {last['bot_delta']:+.0f}" if "bot_delta" in d and pd.notna(last.get("bot_delta")) else "")
        + (f" · Slippage max {last['slippage']:.0f}" if "slippage" in d and pd.notna(last.get("slippage")) else ""))
    span = st.radio("Zeitraum", ["7 Tage", "30 Tage", "Alles"], index=1, horizontal=True, key="ks_span2")
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=int(span.split()[0]))]
    plot(ob_chart(view, theme_mode(), future.head(48) if (replay and show_future) else None), key="ks_ob_chart")
    st.markdown("##### Test")
    st.caption("**Hyblock, 2 Jahre:** " + m.tested)
    rows = []
    for col, side in (("sig_long", "Long"), ("sig_short", "Short")):
        for r in ks.evaluate(_episodes(d[col]), d["close"], d["high"], d["low"], side=side):
            rows.append({"Richtung": side, **r})
    ev = pd.DataFrame(rows)
    st.dataframe(ev, hide_index=True, width="stretch", key="ks_ob_ev",
                 column_config={k: PCT for k in ev.columns if k not in ("Richtung", "Horizont", "Signale")})
    if replay:
        dd = d.assign(sl=_episodes(d["sig_long"]), ss=_episodes(d["sig_short"]))
        ff = full.assign(sl=_episodes(full["sig_long"]), ss=_episodes(full["sig_short"]))
        signal_table(ff, dd, cut, show_future, "sl", "Long", "ks_t2")
        signal_table(ff, dd, cut, show_future, "ss", "Short", "ks_t3")
    return vote


def ob_chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.46, 0.2, 0.17, 0.17])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    for col, color in (("sig_long", GREEN), ("sig_short", RED)):
        for t in d.index[_episodes(d[col])]:
            fig.add_vrect(x0=t - pd.Timedelta(minutes=30), x1=t + pd.Timedelta(minutes=30), fillcolor=color,
                          opacity=0.45, line_width=0, row="all", col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["ba_ratio"], name="Bid/Ask-Ratio Spot 0–2 %",
                         marker_color=["#8fa3d6" if v >= 0 else RED for v in d["ba_ratio"].fillna(0)]), row=2, col=1)
    for y in (0.4, -0.4):
        fig.add_hline(y=y, line=dict(color=GREEN if y > 0 else RED, dash="dash", width=1), row=2, col=1)
    if "bot_delta" in d:
        fig.add_trace(go.Bar(x=d.index, y=d["bot_delta"], name="Bot-Tracker-Delta",
                             marker_color=[GREEN if v >= 0 else RED for v in d["bot_delta"].fillna(0)]), row=3, col=1)
    if "slippage" in d:
        fig.add_trace(go.Bar(x=d.index, y=d["slippage"], name="Slippage max", marker_color="#b39ddb"), row=4, col=1)
        fig.add_hline(y=145, line=dict(color="#fab219", dash="dot", width=1), row=4, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.45,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    for r, nm in ((2, "Ratio"), (3, "Bot-Delta"), (4, "Slippage")):
        fig.update_yaxes(title_text=nm, row=r, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1h – grün = Bids dominieren (> +0,4), rot = Asks dominieren (< −0,4)", height=820)
    fig.update_layout(legend=dict(orientation="h", y=-0.06), bargap=0)
    return fig


def signal_table(full: pd.DataFrame, past: pd.DataFrame, cut: pd.Timestamp, show_future: bool,
                 col: str = "sig_long", side: str = "Long", key: str = "ks_t") -> None:
    """Alle Signale im Ausschnitt mit Ergebnis nach 4 h und 24 h (Ergebnisse nach dem Zeitpunkt optional verdeckt)."""
    st.markdown("##### Signale bis zum gewählten Zeitpunkt – und was daraus wurde")
    sig = past.index[past[col].fillna(False).astype(bool)]
    if side == "Short" or col != "sig_long":
        st.caption(f"{side}-Signale")
    sig = sig[sig >= past.index.max() - pd.Timedelta(days=30)]
    if not len(sig):
        st.caption(f"Keine {side}-Signale in den 30 Tagen davor.")
        return
    c = full["close"]
    rows = []
    for t in sig:
        i = c.index.get_loc(t)
        row = {"Zeit": t.tz_convert("Europe/Zurich").strftime("%d.%m. %H:%M"), "Kurs": float(c.iloc[i])}
        for h_ in (4, 24):
            j = i + h_
            hidden = (not show_future) and (t + pd.Timedelta(hours=h_) > cut)
            if j < len(c) and not hidden:
                r = (c.iloc[j] / c.iloc[i] - 1) * (1 if side == "Long" else -1)
                row[f"nach {h_} h"] = r
                row[f"{h_} h"] = "✅" if r > 0 else "❌"
            else:
                row[f"nach {h_} h"] = np.nan
                row[f"{h_} h"] = "🙈" if hidden else "⏳"
        rows.append(row)
    t_ = pd.DataFrame(rows)
    done = t_[t_["24 h"].isin(["✅", "❌"])]
    if len(done):
        st.caption(f"Nach 24 h richtig ({side}): {int((done['24 h'] == '✅').sum())} von {len(done)} · "
                   f"Ø {done['nach 24 h'].mean():+.2%}")
    st.dataframe(t_.iloc[::-1], hide_index=True, width="stretch", key=key,
                 column_config={"nach 4 h": PCT, "nach 24 h": PCT, "Kurs": st.column_config.NumberColumn(format="%.0f")})


def chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    p = PALETTE[mode]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.46, 0.18, 0.18, 0.18])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    s = d[d["sig_long"]]
    for t in s.index:      # grüner Balken über alle Panels, eine Kerze breit
        fig.add_vrect(x0=t - pd.Timedelta(minutes=30), x1=t + pd.Timedelta(minutes=30), fillcolor=GREEN,
                      opacity=0.45, line_width=0, row="all", col=1)
    if len(s):
        fig.add_trace(go.Scatter(x=[s.index[0]], y=[s["close"].iloc[0]], mode="markers", name="Kapitulations-Boden",
                                 marker=dict(symbol="square", size=10, color=GREEN), visible="legendonly"),
                      row=1, col=1)
    for row, col, nm, colfun in ((2, "oi_delta", "OI-Delta", lambda v: GREEN if v >= 0 else RED),
                                 (3, "vol_delta", "Volume-Delta", lambda v: GREEN if v >= 0 else RED),
                                 (4, "liq_long", "Long-Liquidationen", lambda v: "#3d8bfd")):
        fig.add_trace(go.Bar(x=d.index, y=d[col] / 1e6, name=nm, marker_color=[colfun(v) for v in d[col].fillna(0)],
                             hovertemplate="%{y:,.1f} Mio.<extra>" + nm + "</extra>"), row=row, col=1)
        fig.update_yaxes(title_text=f"{nm} (Mio.)", row=row, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.45,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1h – grüne Balken = Kapitulations-Boden (alle drei Extreme gleichzeitig)", height=820)
    fig.update_layout(legend=dict(orientation="h", y=-0.06), bargap=0)
    return fig
