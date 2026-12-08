"""Long-Finder: alle Long-Signale an einem Ort (BTC 4h). Eigene Sektion, mit keiner anderen Seite verbunden."""
from __future__ import annotations

import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.crypto import long_finder as lf
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")
GREEN = "#1baf7a"
SIG_COLORS = {"cvd_div": "#1baf7a", "fund_drop": "#5b8def", "crowd_short": "#b06cff", "acc_drop": "#26c6da",
              "mlr_low": "#fab219", "fg_fund": "#ff8a65", "combo": "#ffffff"}


@st.cache_data(ttl=6 * 3600, max_entries=1, show_spinner=False)
def _cached(bucket: int, v: int = 1):
    df, info = lf.fetch(730)
    if any("429" in str(x) for x in info.values()):
        raise RuntimeError(f"Hyblock-Anfragelimit (429) – unvollständig, nicht gespeichert: {info}")
    return lf.build(df), info


def _load(bucket: int):
    try:
        d, info = _cached(bucket)
        return d, info, None
    except Exception as exc:  # noqa: BLE001
        return None, {}, str(exc)[:2000]


def page() -> None:
    st.title("Long-Finder")
    st.caption("Alle bisher gefundenen Long-Signale an einem Ort (BTC 4h, 2 Jahre): Orderflow, Funding, "
               "Positionierung der Masse, Margin Lending und Angst. Jedes Signal mit festen Regeln, Einzeltrades, "
               "Kosten, Zufallsvergleich und beiden Hälften geprüft. Schlagen mehrere gleichzeitig an, ist das das "
               "stärkste Long-Setup. Eigenständig – mit keiner anderen Seite verbunden.")
    with st.spinner("Lade 2 Jahre 4h-Kerzen, Hyblock, Margin Lending und Fear & Greed … (erstes Laden ~1–2 Min.)"):
        d, info, err = _load(int(time.time() // (6 * 3600)))
    if err or d is None:
        st.error("Daten nicht abrufbar." + (" Hyblock-Anfragelimit (429): 1–2 Minuten warten, dann neu laden."
                                            if err and "429" in err else ""))
        with st.expander("Details (für Claude)"):
            st.code(err or "keine Daten")
        if st.button("🔄 Neu laden", key="lf_reload"):
            st.rerun()
        return

    full = d
    cut, fut = _replay(full)
    if cut is not None:
        d = full[full.index <= cut]
        if len(d) < 100:
            st.warning("Zu wenig Daten vor diesem Zeitpunkt.")
            return
    s = lf.status(d)
    missing = [lf.SIGNALS[k][0] for k, ok in s["available"].items() if not ok]
    if missing:
        st.warning("Keine Daten für: " + " · ".join(missing) + " – diese Signale bleiben aus.")
        with st.expander("Details (für Claude)"):
            st.json(info)

    sc = s["score"]
    (st.success if sc >= 2 else st.info if sc == 1 else st.caption)(
        f"**{sc} von {len(lf.SIGNALS)} Long-Signalen aktiv (letzte 24 h)**"
        + (" – ⭐ Kombi-Setup!" if sc >= 2 else "") + f" · Stand {s['t'].tz_convert('Europe/Zurich'):%d.%m. %H:%M}")
    cols = st.columns(3)
    r = s["row"]
    detail = {
        "cvd_div": f"Kurs 24 h {r['ret24']:+.1%} · Wal-CVD 24 h {r.get('whale24', float('nan')) / 1e6:+.0f} M",
        "fund_drop": f"Funding {r.get('fund', float('nan')):+.4f} · Kurs 24 h {r['ret24']:+.1%}",
        "crowd_short": f"Global Accounts Perzentil {r.get('glob_pct', float('nan')):.0f}",
        "acc_drop": f"Accounts 12 h {r.get('acc12', float('nan')):+.1f} Pkt. · Kurs 12 h {r['ret12']:+.1%}",
        "mlr_low": f"Margin Lending Perzentil {r.get('mlr_pct', float('nan')):.0f}",
        "fg_fund": f"Fear & Greed {r.get('fg', float('nan')):.0f}",
    }
    for i, (k, (name, *_x)) in enumerate(lf.SIGNALS.items()):
        on = s["active"][k] is not None
        with cols[i % 3].container(border=True):
            st.markdown(f"{'🟢' if on else '⚪'} **{name}**")
            st.caption(detail[k].replace("nan", "–"))

    span = st.radio("Chart", ["1 Monat", "3 Monate", "1 Jahr", "2 Jahre"], index=1, horizontal=True, key="lf_span")
    n = {"1 Monat": 30, "3 Monate": 90, "1 Jahr": 365, "2 Jahre": 730}[span] * lf.BAR_DAY
    show = st.multiselect("Signale im Chart", list(lf.SIGNALS) + ["combo"], default=["combo", "cvd_div", "fund_drop"],
                          format_func=lambda k: lf.COMBO[0] if k == "combo" else lf.SIGNALS[k][0], key="lf_show")
    future = full[(full.index > d.index[-1]) & (full.index <= d.index[-1] + pd.Timedelta(days=14))] \
        if cut is not None and fut else None
    plot(chart(d.iloc[-n:], show, theme_mode(), future), key="lf_chart")
    st.caption("Farbige Streifen = Signal aktiv (jede Farbe ein Signal, weiss = Kombi). Unten: Anzahl gleichzeitig "
               "aktiver Long-Signale (letzte 24 h).")

    st.markdown("##### Was passierte danach? (Einzeltrades, Long, mit Kosten)")
    if cut is not None:
        st.caption("Die Statistik nutzt immer den ganzen Zeitraum – das Replay betrifft Status und Chart.")
    tab = lf.stats(full)
    if not tab.empty:
        st.dataframe(tab.drop(columns=["key"]), hide_index=True, width="stretch", key="lf_stats",
                     column_config={c: PCT for c in ("Treffer", "KI 95 % von", "KI 95 % bis", "Ø netto", "Ø Zufall",
                                                     "1. Hälfte Ø", "2. Hälfte Ø", "Max. Drawdown")}
                     | {"p vs. Zufall": st.column_config.NumberColumn(format="%.3f"),
                        "Profit Factor": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Einstieg Eröffnung der nächsten 4h-Kerze, feste Haltedauer, eine Position je Signal. Kosten 0,05 % "
                   "Gebühr + 0,02 % Slippage je Seite, Funding 0,01 % je 8 h. «Ø Zufall» = gleich viele Longs an "
                   "zufälligen Kerzen mit derselben Haltedauer – wichtig, weil die 2 Jahre eher fallend waren. ✅ nur "
                   "mit ≥ 15 Trades, p < 0,05 und beiden Hälften positiv. Lange Haltedauern (14–30 Tage) ergeben "
                   "zwangsläufig wenige Trades.")

    k = st.selectbox("Einzeltrades anzeigen", list(lf.SIGNALS) + ["combo"],
                     format_func=lambda x: lf.COMBO[0] if x == "combo" else lf.SIGNALS[x][0], key="lf_tr")
    tr = lf.trades(full, k)
    if len(tr):
        z = lambda s_: pd.to_datetime(s_, utc=True).dt.tz_convert("Europe/Zurich").dt.strftime("%d.%m.%y %H:%M")  # noqa: E731
        st.dataframe(tr.assign(**{c: z(tr[c]) for c in ("Signal", "Einstieg", "Ausstieg")}).iloc[::-1],
                     hide_index=True, width="stretch", key="lf_trades", column_config={"brutto": PCT, "netto": PCT})
    else:
        st.caption("Keine Trades in diesem Zeitraum.")

    from src.crypto import forward as fw
    trs = {lf.COMBO[0] + " · 3 Tage": lf.trades(full, "combo")}
    _forward([fw.summary(m, t) for m, t in trs.items()], trs, fw.rule_hash(lf.build, lf.SIGNALS, lf.COMBO),
             lf.FWD_HASH, "lf")

    _htf_section(cut)

    with st.expander("Regeln (fest, vorher definiert) und Quellen"):
        for name, hold, rule, pre in lf.SIGNALS.values():
            st.markdown(f"**{name}** – {rule}  \n_Vortest: {pre}_")
        st.markdown(f"**{lf.COMBO[0]}** – {lf.COMBO[2]}")
        st.caption(" · ".join(f"{k.replace('_quelle', '')}: {v}" for k, v in info.items() if k.endswith("_quelle")))
    st.caption("Ich bin kein Finanzberater – statistische Auswertung, keine Empfehlung.")


@st.cache_data(ttl=6 * 3600, max_entries=1, show_spinner=False)
def _htf_cached(bucket: int, v: int = 1):
    return lf.build_htf(lf.fetch_htf(730))


def _htf_section(cut) -> None:
    """Höherer Zeitrahmen: Bid/Ask-Ratio Spot 0–10 % im Tageschart – eigene Anzeige, zählt NICHT zur Kombi."""
    st.markdown("##### Höherer Zeitrahmen (Tageschart): Bid/Ask-Ratio Spot 0–10 %")
    st.caption("Dein Hyblock-Filter: > 0,6 = viele Kaufaufträge im Orderbuch (Long-Kontext), < −0,45 = viele "
               "Verkaufsaufträge (Vorsicht). Nur als Rahmen für die 4h-Signale – zählt nicht zur Kombi oben, damit "
               "deren Test unverändert bleibt.")
    try:
        h = _htf_cached(int(time.time() // (6 * 3600)))
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Tages-Orderbuch nicht abrufbar: {str(exc)[:200]}")
        return
    if cut is not None:
        h_view = h[h.index < cut.floor("D")]
    else:
        h_view = h
    if h_view.empty or h_view["ba_ratio"].dropna().empty:
        st.info("Keine Orderbuch-Daten.")
        return
    lastv = h_view["ba_ratio"].dropna()
    v, t = lastv.iloc[-1], lastv.index[-1]
    if v > lf.HTF["long"][2]:
        st.success(f"**🟢 Tages-Orderbuch stark bullisch** · Ratio {v:+.2f} (Tag {t:%d.%m.})")
    elif v < lf.HTF["short"][2]:
        st.error(f"**🔴 Tages-Orderbuch stark bärisch** · Ratio {v:+.2f} (Tag {t:%d.%m.})")
    elif v > lf.HTF["long_w"][2]:
        st.success(f"**🟩 Tages-Orderbuch leicht bullisch (kleines Signal)** · Ratio {v:+.2f} (Tag {t:%d.%m.})")
    elif v < lf.HTF["short_w"][2]:
        st.warning(f"**🟥 Tages-Orderbuch leicht bärisch (kleines Signal)** · Ratio {v:+.2f} (Tag {t:%d.%m.})")
    else:
        st.info(f"**⚪ Tages-Orderbuch neutral** · Ratio {v:+.2f} (Tag {t:%d.%m.})")
    last_l = h_view.index[h_view["htf_long"]]
    last_s = h_view.index[h_view["htf_short"]]
    st.caption((f"Letztes 🟢 {last_l[-1]:%d.%m.%y}" if len(last_l) else "Noch kein 🟢") + " · "
               + (f"letztes 🔴 {last_s[-1]:%d.%m.%y}" if len(last_s) else "noch kein 🔴")
               + f" · stark: {int(h_view['htf_long'].sum())} grüne / {int(h_view['htf_short'].sum())} rote Tage · "
               f"klein: {int(h_view['htf_long_w'].sum())} grüne / {int(h_view['htf_short_w'].sum())} rote Tage")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.6, 0.4])
    fig.add_trace(go.Candlestick(x=h_view.index, open=h_view["open"], high=h_view["high"], low=h_view["low"],
                                 close=h_view["close"], name="BTC 1D", increasing_line_color=GREEN,
                                 decreasing_line_color="#e34948"), row=1, col=1)
    r = h_view["ba_ratio"]
    fig.add_trace(go.Bar(x=h_view.index, y=r, name="Bid/Ask 0–10 %",
                         marker_color=["#1baf7a" if x > 0.6 else "#e34948" if x < -0.45 else
                                       ("#7f8fd6" if x >= 0 else "#a04545") for x in r.fillna(0)]), row=2, col=1)
    for y, dsh in ((0.6, "dash"), (-0.45, "dash"), (0.4, "dot"), (-0.2, "dot")):
        fig.add_hline(y=y, line=dict(color="#888", dash=dsh, width=1), row=2, col=1)
    show_small = st.checkbox("Kleine Signale anzeigen (> 0,4 / < −0,2)", value=True, key="lf_htf_small")
    lines = [("htf_long", GREEN, 2.0, 1.0), ("htf_short", "#e34948", 2.0, 1.0)]
    if show_small:
        lines = [("htf_long_w", GREEN, 1.0, 0.35), ("htf_short_w", "#e34948", 1.0, 0.35)] + lines
    shapes = [dict(type="line", xref="x", yref="paper", x0=t_, x1=t_, y0=0.42, y1=1, opacity=op,
                   line=dict(color=c, width=w)) for col, c, w, op in lines
              for t_ in h_view.index[h_view[col] & ~(h_view.get("htf_long", False) & col.endswith("_w"))
                                     & ~(h_view.get("htf_short", False) & col.endswith("_w"))]]
    fig.update_yaxes(type="log", row=1, col=1)
    base_layout(fig, theme_mode(), "BTC 1D – Bid/Ask-Ratio Spot 0–10 % (grün > 0,6 · rot < −0,45)", height=560)
    fig.update_layout(xaxis_rangeslider_visible=False, bargap=0, shapes=shapes)
    plot(fig, key="lf_htf_chart")
    tab = lf.htf_stats(h)
    if not tab.empty:
        st.dataframe(tab, hide_index=True, width="stretch", key="lf_htf_stats",
                     column_config={"Treffer": PCT, "Ø netto": PCT, "Ø Zufall": PCT,
                                    "p vs. Zufall": st.column_config.NumberColumn(format="%.3f")})
        st.caption("Test über 2 Jahre mit Tageskerzen: Einstieg am nächsten Tag, Kosten wie oben. Vortest (Hyblock, "
                   "Binance Spot): stark nur 12 grüne und 1 roter Tag in 2 Jahren. «Klein» = die schwächeren Schwellen "
                   "aus dem Tages-Konsens (0,4 / −0,2) – mehr Fälle, dafür schwächer. Dünne, blasse Linien im Chart.")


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
    t = pd.Timestamp.combine(ss["lf_rp_date"], ss["lf_rp_time"]) + delta
    ss["lf_rp_date"], ss["lf_rp_time"] = t.date(), t.time()


def _replay(full: pd.DataFrame) -> tuple[pd.Timestamp | None, bool]:
    """Eigenes Replay nur für diese Seite."""
    ss = st.session_state
    if not st.toggle("⏪ Replay", key="lf_replay", help="Nur für diese Seite – Status und Chart zu einem früheren "
                                                       "Zeitpunkt, so als wäre jetzt dieser Moment."):
        return None, True
    last = full.index[-1].tz_convert("Europe/Zurich")
    if "lf_rp_date" not in ss:
        t0 = last - pd.Timedelta(days=30)
        ss["lf_rp_date"], ss["lf_rp_time"] = t0.date(), t0.floor("4h").time()
    c = st.columns([2, 2, 1, 1, 1, 1, 1, 1])
    c[0].date_input("Datum", key="lf_rp_date", max_value=last.date(),
                    min_value=full.index[0].tz_convert("Europe/Zurich").date())
    c[1].time_input("Uhrzeit (Zürich)", key="lf_rp_time", step=3600)
    for col, (lab, dl, k) in zip(c[2:], (("◀◀ 1W", -pd.Timedelta(days=7), "b1"), ("◀ 1T", -pd.Timedelta(days=1), "b2"),
                                         ("◀ 4h", -pd.Timedelta(hours=4), "b3"), ("4h ▶", pd.Timedelta(hours=4), "b4"),
                                         ("1T ▶", pd.Timedelta(days=1), "b5"), ("1W ▶▶", pd.Timedelta(days=7), "b6"))):
        col.button(lab, key=f"lf_{k}", on_click=_shift, args=(dl,), width="stretch")
    fut = st.checkbox("Zeigen, was danach passierte (14 Tage)", key="lf_rp_future")
    t = pd.Timestamp.combine(ss["lf_rp_date"], ss["lf_rp_time"]).tz_localize("Europe/Zurich").tz_convert("UTC")
    return t, bool(fut)


def chart(d: pd.DataFrame, show: list[str], mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.75, 0.25])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTC 4h", increasing_line_color=GREEN, decreasing_line_color="#e34948"),
                  row=1, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach", increasing_line_color="#9a9a9a",
                                     decreasing_line_color="#5a5a5a", opacity=0.6), row=1, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["score"], name="aktive Long-Signale",
                         marker_color=["#1baf7a" if v >= 2 else "#4a6a8a" if v == 1 else "#333" for v in d["score"]]),
                  row=2, col=1)
    fig.add_hline(y=2, line=dict(color=GREEN, dash="dash", width=1), row=2, col=1)
    shapes = []
    for k in show:
        m = d[f"sig_{k}"]
        if not m.any():
            continue
        grp = (m != m.shift()).cumsum()
        for _, g in d[m].groupby(grp[m]):
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=g.index[0],
                               x1=g.index[-1] + pd.Timedelta(hours=4), y0=0.27, y1=1, fillcolor=SIG_COLORS[k],
                               opacity=0.22 if k != "combo" else 0.15, line_width=0, layer="below"))
    if future is not None and len(future):
        shapes.append(dict(type="line", xref="x", yref="paper", x0=d.index[-1], x1=d.index[-1], y0=0, y1=1,
                           line=dict(color="#fab219", width=2, dash="dash")))
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(title_text="Signale", dtick=1, row=2, col=1)
    base_layout(fig, mode, "BTC 4h – Long-Signale", height=680)
    fig.update_layout(xaxis_rangeslider_visible=False, bargap=0, shapes=shapes)
    return fig
