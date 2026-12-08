"""BTC Modell-Konsens (neu): je Zeiteinheit 5 feste Modelle, Mehrheitsentscheid. Startet mit Modell 1 (1h)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.components.replay import global_replay
from plotly.subplots import make_subplots

from src.components.ui import plot as _ui_plot
from src.components.ui import theme_mode
from src.config import get_settings
from src.crypto import hyblock_api as hb
from src.crypto import konsens as ks
from src.visualization.charts import PALETTE, base_layout

GREEN, RED = "#1baf7a", "#e34948"
def plot(fig: go.Figure, key: str | None = None) -> None:
    """Handytauglich: kein Ziehen im Chart (sonst blockiert er das Wischen/Scrollen), Höhe begrenzt."""
    h = fig.layout.height or 600
    fig.update_layout(dragmode=False, height=min(h, 720), margin=dict(l=8, r=8, t=90, b=8),
                      legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", font=dict(size=10)),
                      title=dict(y=0.995, yanchor="top", font=dict(size=13)))
    _ui_plot(fig, key=key)


SWIPE_JS = """
<script>
(function () {
  const doc = window.parent.document;
  if (doc.__ksSwipe) return;
  doc.__ksSwipe = true;
  let x0 = null, y0 = null, t0 = 0;
  doc.addEventListener('touchstart', function (e) {
    const t = e.touches[0]; x0 = t.clientX; y0 = t.clientY; t0 = Date.now();
  }, {passive: true, capture: true});
  doc.addEventListener('touchend', function (e) {
    if (x0 === null) return;
    const t = e.changedTouches[0], dx = t.clientX - x0, dy = t.clientY - y0; x0 = null;
    if (Math.abs(dx) < 70 || Math.abs(dx) < 2 * Math.abs(dy) || Date.now() - t0 > 900) return;
    const lists = Array.from(doc.querySelectorAll('[role="tablist"]'))
      .filter(l => l.offsetParent !== null && l.innerText.indexOf('Konsens') >= 0);
    if (!lists.length) return;
    const list = lists[lists.length - 1];
    const tabs = Array.from(list.querySelectorAll('[role="tab"]'));
    const i = tabs.findIndex(b => b.getAttribute('aria-selected') === 'true');
    const j = dx < 0 ? i + 1 : i - 1;
    if (j < 0 || j >= tabs.length) return;
    tabs[j].click();
    tabs[j].scrollIntoView({behavior: 'smooth', inline: 'center', block: 'nearest'});
    const top = list.getBoundingClientRect().top;
    if (top < 0) window.parent.scrollBy({top: top - 70, behavior: 'smooth'});
  }, {passive: true, capture: true});
})();
</script>
"""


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


def _vbars(fig: go.Figure, times, color: str, op: float = 0.45, half: pd.Timedelta = pd.Timedelta(minutes=30),
           ends=None) -> None:
    """Senkrechte Balken über alle Panels – als eine Liste gesetzt (add_vrect je Balken ist sehr langsam)."""
    times = list(times)
    if not times:
        return
    ends = list(ends) if ends is not None else times
    new = [dict(type="rect", xref="x", yref="paper", x0=a - half, x1=b + half, y0=0, y1=1, fillcolor=color,
                opacity=op, line_width=0, layer="below") for a, b in zip(times, ends)]
    fig.update_layout(shapes=list(fig.layout.shapes) + new)


def _rp_end(cut: pd.Timestamp, future_h: int = 72, block_days: int = 10) -> int:
    """Replay: Ende des Datenfensters auf feste 10-Tage-Blöcke runden. Solange man innerhalb eines Blocks vor- und
    zurückspringt, bleibt der Cache-Schlüssel gleich → keine neuen Abrufe, nur lokal abschneiden (flüssig).
    Das Fenster reicht immer mindestens `future_h` Stunden über den Zeitpunkt hinaus (für «was danach passierte»)."""
    block = block_days * 86400
    need = int(cut.timestamp()) + future_h * 3600
    end = -(-need // block) * block                     # aufrunden auf Blockgrenze
    now_h = int(time.time()) // 3600 * 3600             # nie in die Zukunft; stündlich neu
    return min(end, now_h)


@st.cache_data(ttl=6 * 3600, max_entries=60, show_spinner=False)
def _klines_end(tf: str, days: int, end_ms: int):
    from src.crypto.btc_signal import fetch_klines
    return _guard(fetch_klines, "BTCUSDT", days, None, end_ms, tf)


@st.cache_data(ttl=6 * 3600, max_entries=60, show_spinner=False)
def _inputs_end(tf: str, bars: int, end_s: int):
    return _guard(ks.hyblock_inputs, tf, bars, None, end_s)


@st.cache_data(ttl=300, max_entries=6, show_spinner=False)
def _ob(tf: str, bars: int, bucket: int):
    return _guard(ks.orderbook_inputs, tf, bars)


@st.cache_data(ttl=6 * 3600, max_entries=60, show_spinner=False)
def _ob_end(tf: str, bars: int, end_s: int):
    return _guard(ks.orderbook_inputs, tf, bars, None, end_s)


@st.cache_data(ttl=300, max_entries=6, show_spinner=False)
def _cvd(tf: str, bars: int, bucket: int):
    return _guard(_cvd_raw, tf, bars, None)


@st.cache_data(ttl=6 * 3600, max_entries=60, show_spinner=False)
def _cvd_end(tf: str, bars: int, end_s: int):
    return _guard(_cvd_raw, tf, bars, end_s)


def _cvd_raw(tf: str, bars: int, end_s: int | None):
    d = ks.cvd_inputs(tf, bars, None, end_s)
    return d, dict(d.attrs)       # attrs gehen beim Cachen verloren → separat zurückgeben


@st.cache_data(ttl=1800, max_entries=4, show_spinner=False)
def _ob_day(bars: int, bucket: int):
    return _guard(ks.orderbook_inputs, "1d", bars, None, None, "0,10", False)


def _liq_raw(tf: str, bars: int, end_s: int | None):
    d = ks.liqlevel_inputs(tf, bars, None, end_s)
    return d, dict(d.attrs)


@st.cache_data(ttl=300, max_entries=6, show_spinner=False)
def _liq(tf: str, bars: int, bucket: int):
    return _guard(_liq_raw, tf, bars, None)


@st.cache_data(ttl=6 * 3600, max_entries=60, show_spinner=False)
def _liq_end(tf: str, bars: int, end_s: int):
    return _guard(_liq_raw, tf, bars, end_s)


def _rp_shift(delta: pd.Timedelta, pre: str = "ks") -> None:
    cur = pd.Timestamp.combine(st.session_state[f"{pre}_rp_date"], st.session_state[f"{pre}_rp_time"])
    new = min(cur + delta, pd.Timestamp.now(tz="Europe/Zurich").tz_localize(None))
    st.session_state[f"{pre}_rp_date"] = new.date()
    st.session_state[f"{pre}_rp_time"] = new.time().replace(second=0, microsecond=0)


def replay_controls(pre: str = "ks") -> tuple[pd.Timestamp, bool]:
    if f"{pre}_rp_date" not in st.session_state:
        t0 = (pd.Timestamp.now(tz="Europe/Zurich") - pd.Timedelta(days=3)).tz_localize(None).floor("h")
        st.session_state[f"{pre}_rp_date"], st.session_state[f"{pre}_rp_time"] = t0.date(), t0.time()
    c = st.columns([2, 2, 1, 1, 1, 1])
    c[0].date_input("Datum", key=f"{pre}_rp_date", max_value=pd.Timestamp.now(tz="Europe/Zurich").date(),
                    min_value=(pd.Timestamp.now() - pd.Timedelta(days=1000)).date())
    c[1].time_input("Uhrzeit (Zürich)", key=f"{pre}_rp_time", step=3600)
    for col, (lab, dl, hlp, k) in zip(c[2:], (("◀◀", -pd.Timedelta(days=1), "1 Tag zurück", "b1"),
                                              ("◀", -pd.Timedelta(hours=1), "1 Stunde zurück", "b2"),
                                              ("▶", pd.Timedelta(hours=1), "1 Stunde vor", "b3"),
                                              ("▶▶", pd.Timedelta(days=1), "1 Tag vor", "b4"))):
        col.button(lab, key=f"{pre}_{k}", on_click=_rp_shift, args=(dl, pre), help=hlp, width="stretch")
    fut = st.checkbox("Zeigen, was danach passierte", value=True, key=f"{pre}_rp_future")
    end = pd.Timestamp.combine(st.session_state[f"{pre}_rp_date"], st.session_state[f"{pre}_rp_time"])
    return end.tz_localize("Europe/Zurich").tz_convert("UTC").floor("h"), fut


def page() -> None:
    st.title("BTC Modell-Konsens")
    st.caption("Konsens aus getesteten Modellen · grün ab +3, rot ab −3, mind. 2 Modelle einig · "
               "📱 wischen = nächstes/voriges Modell")
    st.iframe(SWIPE_JS, height=1)        # Wisch-Steuerung (läuft im selben Ursprung wie die App)
    rp, cut, fut = global_replay("ks", "⏪ Replay – ALLE BTC-Modelle gleichzeitig in die Vergangenheit "
                                       "(Safe Trades, 1h, 4h, 1d · gilt auch für BTC Multi-Timeframe und CVD-Muster)")
    cut = cut.floor("h") if cut is not None else None
    st.session_state["_ks_rp"] = {"replay": rp, "cut": cut, "future": fut}
    if rp:
        st.caption(f"⏪ Alle Reiter zeigen den Stand vom {cut.tz_convert('Europe/Zurich'):%d.%m.%Y %H:%M} (Zürich). "
                   "Innerhalb von 10 Tagen wird nichts neu geladen → flüssiges Durchklicken.")
    st.session_state["_ks_audit"] = {}          # Daten der Reiter für den Audit-Reiter (dieser Durchlauf)
    tabs = st.tabs(["🛡️ Safe Trades"] + [f"{tf}  ({len(ks.models_for(tf))}/{ks.SLOTS[tf]})" for tf in ks.SLOTS]
                   + ["🔬 Audit"])
    with tabs[0]:
        safe_tab()
    for tab, tf in zip(tabs[1:-1], ks.SLOTS):
        with tab:
            timeframe_tab(tf)
    with tabs[-1]:
        from src.pages.btc_audit import audit_tab
        audit_tab()


def safe_tab() -> None:
    st.subheader("🛡️ Safe Trades")
    st.caption("Nur die Kombinationen mit der höchsten Trefferquote im Hyblock-Test (BTC 1h, 2 Jahre). Gemeinsamer "
               "Kern: die Wale handeln GEGEN die Kursbewegung. Selten, dafür mit gutem Einstieg. "
               "Long hält eher 1 Tag, Short eher 3 Tage.")
    if not hb.api_key():
        st.info("Braucht den Hyblock-Schlüssel.")
        return
    g = st.session_state.get("_ks_rp", {"replay": False, "cut": None, "future": True})
    replay, cut, show_future = g["replay"], g["cut"], g["future"]
    bucket = int(time.time() // 300)
    with st.spinner("Lade Kurse, Wal-CVD und Liquidation-Levels …"):
        px, e1 = _hourly_px(replay, cut)
        if replay:
            end_s = _rp_end(cut)
            res, e2 = _cvd_end("1h", 1500, end_s)
            lq, e3 = _liq_end("1h", 1500, end_s)
        else:
            res, e2 = _cvd("1h", 1500, bucket)
            lq, e3 = _liq("1h", 1500, bucket)
    if e1 or px is None:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return
    if e2 or res is None or res[0].empty:
        st.error(f"Hyblock-CVD nicht abrufbar: {e2}")
        return
    liq = lq[0] if (lq is not None and not e3) else None
    if liq is None:
        st.caption("⚠️ Liquidation-Levels nicht abrufbar – Short A kann nicht anschlagen.")
    bp = get_settings().data_dir / "geo" / "btc_boden_top.parquet"
    bt = _boden_table(bp.stat().st_mtime) if bp.exists() else None
    if bt is None:
        st.caption("⚠️ Boden-&-Top-Tabelle fehlt (auf dem PC `btc_boden.bat` laufen lassen).")
    full = ks.safe_trades(res[0], px[["open", "high", "low", "close"]], liq, bt)
    if full.empty:
        st.warning("Kurse und Hyblock-Daten passen zeitlich nicht zusammen.")
        return
    d, future = _cut(full, replay, cut)
    if d.empty:
        st.warning("Für diesen Zeitpunkt gibt es keine Daten.")
        return
    st.session_state.setdefault("_ks_audit", {})["safe"] = d
    if replay:
        st.caption(f"Stand {cut.tz_convert('Europe/Zurich'):%d.%m.%Y %H:%M} (Zürich) – alles danach ist "
                   + ("grau dargestellt." if show_future else "verdeckt."))
    last = d.iloc[-1]
    n_long = sum(1 for x in ks.SAFE if x[1] == "Long")
    cols = list(st.columns(n_long)) + list(st.columns(len(ks.SAFE) - n_long))   # Reihe 1: Long · Reihe 2: Short
    for c, (key, side, name, rule, test, hold) in zip(cols, ks.SAFE):
        on = bool(d[key].tail(hold // 2).any())
        when = d.index[d[key]].max() if d[key].any() else None
        c.markdown(f"**{name}**")
        if on:
            (c.success if side == "Long" else c.error)("AKTIV")
        else:
            c.info("–")
        c.caption((f"Zuletzt {when.tz_convert('Europe/Zurich'):%d.%m. %H:%M}" if when is not None else "Noch nie im Zeitraum"))
    if pd.notna(last.get("boden_score")):
        st.caption(f"Boden & Top (Vortag): Boden-Score {last['boden_score']:.0f}/5 · Top-Hitze {last['top_hitze']:.0f}/5"
                   + (" → Boden-Zone aktiv: Long-Signale bekommen jetzt einen ⭐" if last["safe_boden"] else
                      " → Top-Zone aktiv: Short-Signale bekommen jetzt einen ⭐" if last["safe_top"] else ""))
    st.caption(f"Jetzt: Kurs 24 h {last['ret24']:+.1%} · Wal-CVD 24 h {last['whale24'] / 1e6:+.1f} Mio. · "
               f"Liq-Level-Perzentil {last['p_liq']:.0f}" if pd.notna(last["p_liq"]) else
               f"Jetzt: Kurs 24 h {last['ret24']:+.1%} · Wal-CVD 24 h {last['whale24'] / 1e6:+.1f} Mio.")
    span = st.radio("Zeitraum", ["7 Tage", "30 Tage", "Alles"], index=2, horizontal=True, key="ks_span_safe")
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=int(span.split()[0]))]
    plot(safe_chart(view, theme_mode(), future.head(72) if (replay and show_future) else None), key="ks_safe_chart")
    st.markdown("##### Regeln und Hyblock-Test (2 Jahre)")
    st.dataframe(pd.DataFrame([{"Signal": n, "Regel": r, "Test": t} for _, _, n, r, t, _ in ks.SAFE]),
                 hide_index=True, width="stretch", key="ks_safe_rules")
    st.markdown("##### Alle Signale im geladenen Zeitraum – und was daraus wurde")
    rows = []
    for key, side, name, *_ in ks.SAFE:
        sgn = 1 if side == "Long" else -1
        for t in d.index[_episodes(d[key], 12)]:
            src = full if (not replay or show_future) else d     # verdeckt: nur Daten bis zum Zeitpunkt
            i = src.index.get_loc(t)
            p0 = src["close"].iloc[i]
            nxt = src.iloc[i + 1:i + 25]
            zone = ""
            if key not in ("safe_boden", "safe_top"):
                if side == "Long" and bool(src["safe_boden"].iloc[i]):
                    zone = "⭐ in Boden-Zone"
                elif side == "Short" and bool(src["safe_top"].iloc[i]):
                    zone = "⭐ in Top-Zone"
            r = {"Zeit (Zürich)": t.tz_convert("Europe/Zurich").strftime("%d.%m.%Y %H:%M"), "Signal": name,
                 "Boden/Top": zone, "Kurs": round(p0)}
            for h in (24, 72):
                r[f"nach {h // 24} T."] = (src["close"].iloc[i + h] / p0 - 1) * sgn if i + h < len(src) else np.nan
            if len(nxt):
                fav = (nxt["high"].max() / p0 - 1) if sgn == 1 else (1 - nxt["low"].min() / p0)
                adv = (nxt["low"].min() / p0 - 1) if sgn == 1 else (1 - nxt["high"].max() / p0)
                r["beste Bew. 24 h"], r["Gegenbew. 24 h"] = fav, adv
            rows.append(r)
    if rows:
        tab = pd.DataFrame(rows).sort_values("Zeit (Zürich)", ascending=False)
        st.dataframe(tab, hide_index=True, width="stretch", key="ks_safe_tab",
                     column_config={k: PCT for k in ("nach 1 T.", "nach 3 T.", "beste Bew. 24 h", "Gegenbew. 24 h")})
        done = tab.dropna(subset=["nach 1 T."])
        if len(done):
            st.caption(f"Live-Bilanz im Zeitraum: {int((done['nach 1 T.'] > 0).sum())} von {len(done)} Signalen nach "
                       f"1 Tag im Plus · Renditen in Trade-Richtung (Short: positiv = Kurs gefallen).")
    else:
        st.info("Im geladenen Zeitraum gab es noch kein Safe-Trade-Signal – sie sind bewusst selten.")
    st.caption("Ich bin kein Finanzberater – das sind Testergebnisse, keine Empfehlung. Kosten sind nicht abgezogen; "
               "Signale liegen zeitlich gehäuft, live eher 60–70 % erwarten.")


def safe_chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.72, 0.28])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.45,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    style = {"safe_long_a": (GREEN, 0.6), "safe_long_b": (GREEN, 0.3),
             "safe_short_a": (RED, 0.6), "safe_short_b": (RED, 0.38), "safe_short_c": ("#ff8a65", 0.35)}
    shapes = []
    for key, col in (("safe_boden", "#26d9b0"), ("safe_top", "#8e24aa")):     # Zonen als breite, blasse Flächen
        if key in d and d[key].any():
            shapes += [dict(sh, fillcolor=col, opacity=0.12) for sh in
                       _state_shapes(d.index, d[key].astype(int), pd.Timedelta(minutes=30), 0.12)]
    for key, side, name, *_ in ks.SAFE:                  # Balken im Hintergrund: kräftig = A, hell = B
        if key in ("safe_boden", "safe_top"):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name, marker=dict(
                symbol="square", size=11, color="#26d9b0" if key == "safe_boden" else "#8e24aa", opacity=0.4)),
                row=1, col=1)
            continue
        col, op = style[key]
        for t in d.index[_episodes(d[key], 12)]:
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=t - pd.Timedelta(minutes=40),
                               x1=t + pd.Timedelta(minutes=40), y0=0, y1=1, fillcolor=col, opacity=op,
                               line_width=0, layer="below"))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name,         # nur für die Legende
                                 marker=dict(symbol="square", size=11, color=col, opacity=op + 0.2)), row=1, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["whale24"] / 1e6, name="Wal-CVD 24 h (Mio.)",
                         marker_color=np.where(d["whale24"] > 0, GREEN, RED)), row=2, col=1)
    fig.update_yaxes(title_text="Wale", row=2, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1h – Safe Trades: grün = Long, rot = Short (kräftig = A, hell = B, orange = C) · Flächen = Boden-/Top-Zone", height=640)
    fig.update_layout(bargap=0, shapes=list(fig.layout.shapes) + shapes)
    return fig


SHORT = {"kapitulation_1h": "Kapitulation", "orderbuch_1h": "Orderbuch", "cvd_div_1h": "CVD-Div.",
         "liqlevels_1h": "Liq-Levels", "umr_1h": "Regime", "cvdrsi_1h": "CVD-RSI", "orderbuch_1d": "Orderbuch",
         "boden_1d": "Boden-Zone", "bodentop_1h": "Boden & Top", "liqheat_1h": "Heatmap", "flush_1h": "Flush", "p2p_4h": "P2P-Prämie", "funding_4h": "Funding", "liqcount_4h": "Liq-Anzahl", "ob510_4h": "Orderbuch 5–10 %"}
VIEWS = {"kapitulation_1h": lambda m, c: kapitulation_view(m, c), "orderbuch_1h": lambda m, c: orderbuch_view(m, c),
         "cvd_div_1h": lambda m, c: cvd_view(m, c), "liqlevels_1h": lambda m, c: liqlevel_view(m, c),
         "umr_1h": lambda m, c: umr_view(m, c), "cvdrsi_1h": lambda m, c: cvdrsi_view(m, c),
         "orderbuch_1d": lambda m, c: orderbuch_day_view(m, c), "boden_1d": lambda m, c: boden_view(m, c),
         "bodentop_1h": lambda m, c: bodentop_view(m, c), "liqheat_1h": lambda m, c: heatmap_view(m, c),
         "flush_1h": lambda m, c: flush_view(m, c),
         **{k: (lambda m, c: view_4h(m, c)) for k in ("p2p_4h", "funding_4h", "liqcount_4h", "ob510_4h")}}


def timeframe_tab(tf: str) -> None:
    models = ks.models_for(tf)
    rows = []
    for i in range(ks.SLOTS[tf]):
        m = models[i] if i < len(models) else None
        rows.append({"Modell": f"{i + 1}", "Name": m.name if m else "– noch offen –",
                     "Richtung": m.side if m else "", "Regel": m.rule if m else ""})
    if not models:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.info("Für diese Zeiteinheit sind noch keine Modelle eingetragen.")
        return
    ctx = dict(st.session_state.get("_ks_rp", {"replay": False, "cut": None, "future": True}))   # globales Replay
    # Reiter: Konsens + ein Reiter je Modell → am Handy nach links/rechts wischen
    tabs = st.tabs(["🧭 Konsens"] + [f"{i + 1} · {SHORT.get(m.key, m.name)}" for i, m in enumerate(models)])
    for tab, m in zip(tabs[1:], models):
        with tab:
            VIEWS[m.key](m, ctx)
    st.session_state.setdefault("_ks_audit", {})[tf] = ctx
    with tabs[0]:
        if len(models) >= 2:
            konsens_view(ctx, tf)
        else:
            st.caption("Konsens ab 2 Modellen in dieser Zeiteinheit.")
        if tf == "1d":
            _attention_daily(ctx)
        with st.expander("Alle Modelle dieser Zeiteinheit"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _attention_daily(ctx: dict) -> None:
    """Aufmerksamkeits-Warnung (Wikipedia) im Tages-Konsens – Info, keine Stimme (Regeln bleiben eingefroren)."""
    from src.components.attention_panel import render as attention
    from src.config import get_settings
    p = get_settings().data_dir / "geo" / "btc_boden_top.parquet"
    if not p.exists():
        return
    bt = pd.read_parquet(p)
    close = pd.Series(bt["close"].to_numpy(), index=pd.to_datetime(bt["d"]))
    st.divider()
    attention(close, "ks1d", ctx.get("cut") if ctx.get("replay") else None)
    from src.components.margin_panel import render as margin
    st.divider()
    margin("ks1d", ctx.get("cut") if ctx.get("replay") else None)


def konsens_view(ctx: dict, tf: str = "1h") -> None:
    daily = tf == "1d"
    st.subheader("🧭 Konsens")
    filt = False
    if tf == "1h":
        filt = st.toggle("Long-Filter: ab +4 Punkten UND Kurs bestätigt (kein neues 24-Std.-Tief seit 3 Std., "
                         "über 12-Std.-EMA)", value=True, key="ks_long_filter")
    thr = ks.THRESHOLD_4H if tf == "4h" else ks.THRESHOLD
    d = ks.konsens_score(ctx.get("series", {}), ctx.get("liq_green", False), threshold=thr,
                         long_threshold=ks.LONG_THRESHOLD_1H if filt else None, confirm_long=filt)
    if d.empty or "close" not in d:
        st.info("Noch keine Modell-Daten für den Konsens.")
        st.divider()
        return
    last = d.iloc[-1]
    parts = []
    names = {m.key: m.name.split(" (")[0] for m in ks.MODELS}
    for k in ks.WEIGHTS:
        if f"p_{k}" in d:
            v = last[f"p_{k}"]
            parts.append(f"{names.get(k, k)}: {'+' if v > 0 else ''}{v:g}" if v else f"{names.get(k, k)}: 0")
    head = (f"🟢 KONSENS LONG · Punkte {last['score']:+g}" if last["kons_long"] else
            f"🔴 KONSENS SHORT · Punkte {last['score']:+g}" if last["kons_short"] else
            f"⚪ Kein Konsens · Punkte {last['score']:+g}")
    rule = (f"Long ab +{ks.LONG_THRESHOLD_1H} + Kurs-Bestätigung, Short ab −{thr}" if filt
            else f"ab ±{thr}")
    wait = (" · ⏳ Punkte reichen, aber der Kurs bestätigt noch nicht" if filt and not last["kons_long"]
            and last["score"] >= ks.LONG_THRESHOLD_1H and last["n_long"] >= ks.MIN_MODELS else "")
    (st.success if last["kons_long"] else st.error if last["kons_short"] else st.info)(
        f"**{head}** ({rule}, mind. {ks.MIN_MODELS} Modelle einig){wait}  \n" + " · ".join(parts))
    if daily:
        st.caption("Punkte: Orderbuch-Tagesratio ±1 (14 Tage aktiv) · Boden-Zone +2 (30 Tage). Grün braucht beide "
                   "(≥ +3, 2 Modelle) – Rot ist im Tag noch nicht möglich, weil es kein getestetes Short-Modell gibt.")
    elif tf == "4h":
        st.caption("Punkte (4h): USDC-P2P-Prämie +1 (24 h) · Funding negativ +1 (3 Tage) · Liq-Levels Anzahl "
                   "±1 (24 h) · Orderbuch 5–10 % −1 (3 Tage). Konsens ab ±2 mit mind. zwei Modellen.")
    else:
      st.caption("Punkte: Kapitulation +1 (12 h aktiv) · Orderbuch ±1 (4 h) · CVD-Divergenz ±2 (24 h) · "
               "Liquidation-Levels rot −1 / grün +1 nur wenn eingeschaltet (24 h ab Beginn einer Phase) · "
               "Momentum-Regime ±1 beim Wechsel (12 h) · CVD-RSI Kleine/Wale −1 nur Short (12 h ab Phasenbeginn) · "
               "Boden & Top +2 solange Boden-Score ≥ 4, −1 solange Top-Hitze ≥ 4 · Liquidations-Flush +2 (12 h) · Heatmap-Magnet ±1 (12 h ab Phasenbeginn). Neutral = 0. "
               "Kein Modell erreicht allein ±3 – es braucht immer mindestens zwei.")
    opts = ["1 Jahr", "3 Jahre", "Alles"] if daily else ["7 Tage", "30 Tage", "Alles"]
    span = st.radio("Zeitraum", opts, index=2 if daily else 1, horizontal=True, key=f"ks_span_k_{tf}")
    days = (365 * int(span[0])) if (daily and span != "Alles") else (int(span.split()[0]) if span != "Alles" else 0)
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=days)]
    plot(konsens_chart(view, theme_mode(), tf, ks.LONG_THRESHOLD_1H if filt else thr, thr),
         key=f"ks_kons_chart_{tf}")
    rows = []
    gap = 5 if daily else 12
    hz = (7, 30, 90) if daily else ((6, 18, 42) if tf == "4h" else (4, 24, 72))
    starts_l, starts_s = _episodes(d["kons_long"], gap), _episodes(d["kons_short"], gap)
    sets = [(starts_l, "Long", "🟢 Konsens Long" + (" (mit Filter)" if filt else ""))]
    if filt:
        sets.append((_episodes(d["kons_long_raw"], gap), "Long", "Konsens Long ohne Filter (alt, Vergleich)"))
    sets.append((starts_s, "Short", "🔴 Konsens Short"))
    for col, side, nm in sets:
        for r in ks.evaluate(col, d["close"], d["high"], d["low"], horizons=hz, side=side):
            rows.append({"Signal": nm, "Richtung": side, **r})
    ev = pd.DataFrame(rows)
    ev["Horizont"] = ev["Horizont"].str.replace(" Kerze(n)", " Tage" if daily else " Std.", regex=False)
    st.markdown("##### Test des Konsens")
    st.caption((f"Mit den geladenen Daten ({len(d)} Tage)" if daily else
                f"Mit den geladenen Daten ({len(d)} Std. ≈ {len(d) / 24:.0f} Tage)") +
               " – je Konsens-Phase ein Signal. Noch wenige Fälle → erst mit mehr Daten aussagekräftig.")
    st.dataframe(ev, hide_index=True, width="stretch", key=f"ks_kons_ev_{tf}",
                 column_config={k: PCT for k in ev.columns if k not in ("Signal", "Richtung", "Horizont", "Signale")})
    st.divider()


def konsens_chart(d: pd.DataFrame, mode: str, tf: str = "1h", long_line: float = ks.THRESHOLD,
                  short_line: float = ks.THRESHOLD) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.68, 0.32])
    if "open" in d:
        fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                     name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED),
                      row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=d.index, y=d["close"], name="BTC"), row=1, col=1)
    shapes = []
    for col, c in (("kons_long", GREEN), ("kons_short", RED)):     # zusammenhängende Phasen als Fläche
        s = d[col].fillna(False).astype(bool)
        grp = (s != s.shift()).cumsum()
        for _, g in d[s].groupby(grp[s]):
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=g.index[0] - pd.Timedelta(minutes=30),
                               x1=g.index[-1] + pd.Timedelta(minutes=30), y0=0, y1=1, fillcolor=c, opacity=0.22,
                               line_width=0, layer="below"))
    colors = {"kapitulation_1h": "#26d9b0", "orderbuch_1h": "#8fa3d6", "cvd_div_1h": "#fab219",
              "liqlevels_1h": "#ef5350", "umr_1h": "#c77dff", "cvdrsi_1h": "#4fc3f7",
              "orderbuch_1d": "#8fa3d6", "boden_1d": "#26d9b0", "bodentop_1h": "#26d9b0", "liqheat_1h": "#ff8a65", "flush_1h": "#00e5ff", "p2p_4h": "#26d9b0", "funding_4h": "#fab219", "liqcount_4h": "#e5534b", "ob510_4h": "#8fa3d6"}
    names = {m.key: m.name.split(" (")[0] for m in ks.MODELS}
    for k in ks.WEIGHTS:                                     # gestapelt: wer liefert die Punkte?
        if f"p_{k}" in d:
            fig.add_trace(go.Bar(x=d.index, y=d[f"p_{k}"].fillna(0), name=names.get(k, k),
                                 marker_color=colors.get(k, "#8a8a8a")), row=2, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["score"], name="Summe",
                             line=dict(color="#ffffff" if mode == "dark" else "#333333", width=1.2)), row=2, col=1)
    for y in (long_line, -short_line):
        fig.add_hline(y=y, line=dict(color=GREEN if y > 0 else RED, dash="dash", width=1), row=2, col=1)
    fig.update_yaxes(title_text="Punkte", row=2, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    if tf == "1d":
        fig.update_yaxes(type="log", row=1, col=1)
    base_layout(fig, mode, f"BTC {tf} – Konsens: grün = Long, rot = Short", height=620)
    fig.update_layout(legend=dict(orientation="h", y=-0.08), bargap=0, barmode="relative",
                      shapes=list(fig.layout.shapes) + shapes)
    return fig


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
            end_s = _rp_end(cut, fut_h)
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
    px = kl.copy()
    px["ts"] = pd.to_datetime(px["ts"], utc=True)
    px = px.set_index("ts")[["open", "high", "low", "close"]]
    d = ks.kapitulation(inp.join(px, how="inner"))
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
    ctx.setdefault("series", {})[m.key] = d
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
            end_s = _rp_end(cut)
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
    ctx.setdefault("series", {})[m.key] = d
    return vote


CVD_VARIANTS = {
    "A · Kurs vs. Wal-CVD 24 h (zählt, getestet)": ("sig_long", "sig_short"),
    "B · Swing-Divergenz (neues 48-h-Hoch/Tief, Wal-CVD bestätigt nicht)": ("sw_long", "sw_short"),
    "C · Wale gegen Kleine (nur Info)": ("wr_long", "wr_short"),
    "D · CVD-RSI: Spot vs. Gesamtmarkt (70/30)": ("rd_long", "rd_short"),
    "E · CVD-RSI Kleine vs. Wale (Short = Modell 6, nur Anzeige)": ("re_long", "re_short"),
}


def cvd_view(m: ks.Model, ctx: dict) -> int | None:
    st.subheader(f"Modell 3 · {m.name}")
    st.caption(m.rule)
    if not hb.api_key():
        st.info("Braucht den Hyblock-Schlüssel.")
        return None
    replay, cut, show_future = ctx["replay"], ctx["cut"], ctx["future"]
    bucket = int(time.time() // 300)
    with st.spinner("Lade CVD je Ordergrösse …"):
        if replay:
            end_s = _rp_end(cut)
            kl, e1 = _klines_end("1h", 100, end_s * 1000)
            res, e2 = _cvd_end("1h", 1500, end_s)
        else:
            kl, e1 = _klines("1h", 100, bucket)
            res, e2 = _cvd("1h", 1500, bucket)
    if e1 or kl is None or kl.empty:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return None
    if e2 or res is None or res[0].empty:
        st.error(f"Hyblock-CVD nicht abrufbar: {e2}")
        return None
    raw, meta = res
    if meta.get("fallback"):
        st.warning("Die Grössen-Filter (0–10k / 100k–10M) liefert die API nicht – Ersatz: Gesamt-CVD Binance Perp. "
                   "Die Hyblock-Testwerte gelten dann nur eingeschränkt.")
    px = kl.copy()
    px["ts"] = pd.to_datetime(px["ts"], utc=True)
    px = px.set_index("ts")[["open", "high", "low", "close"]]
    raw = raw.join(px, how="inner")
    d = ks.cvd_divergenz(raw, raw["close"], raw["low"], raw["high"])
    full, future = d, pd.DataFrame()
    if replay:
        future, d = d[d.index > cut], d[d.index <= cut]
        if d.empty:
            st.warning("Für diesen Zeitpunkt gibt es keine Daten.")
            return None
    last = d.iloc[-1]
    cnt = st.multiselect("Zusätzlich im Konsens mitzählen (ohne Langzeit-Test · D weicht vom Hyblock-CVD-RSI ab)",
                         [n for n in ("D · Spot vs. Gesamtmarkt",) if "rd_long" in d], key="ks_cvd_extra")
    for n in cnt:
        a, b = ("rd_long", "rd_short") if n.startswith("D") else ("re_long", "re_short")
        d = d.assign(sig_long=d["sig_long"] | d[a], sig_short=d["sig_short"] | d[b])
    last = d.iloc[-1]
    vote = 1 if last["sig_long"] else (-1 if last["sig_short"] else None)
    box = st.success if vote == 1 else st.error if vote == -1 else st.info
    wtxt = f"Wal-CVD 24 h {last['whale24'] / 1e6:+.1f} Mio." if pd.notna(last["whale24"]) else ""
    rtxt = f" · Kleine 24 h {last['retail24'] / 1e6:+.1f} Mio." if "retail24" in d and pd.notna(last["retail24"]) else ""
    box(f"**{'🟢 LONG – bullische Divergenz: Kurs fällt, Wale kaufen' if vote == 1 else '🔴 SHORT – bärische Divergenz: Kurs steigt, Wale verkaufen' if vote == -1 else '⚪ Keine Divergenz'}**"
        f" · Kurs 24 h {last['ret24']:+.1%} · {wtxt}{rtxt}")
    act = [n for n, (a, b) in CVD_VARIANTS.items() if a in d and (bool(last.get(a)) or bool(last.get(b)))]
    if act:
        st.caption("Gerade aktiv: " + " · ".join(a.split(" (")[0] for a in act))
    variants = {k: v for k, v in CVD_VARIANTS.items() if v[0] in d}
    c1, c2 = st.columns([3, 2])
    var = c1.radio("Divergenz-Art im Chart", list(variants), key="ks_cvd_var")
    span = c2.radio("Zeitraum", ["7 Tage", "30 Tage", "Alles"], index=1, horizontal=True, key="ks_span3")
    cl, cs = variants[var]
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=int(span.split()[0]))]
    plot(cvd_chart(view, theme_mode(), cl, cs, future.head(48) if (replay and show_future) else None),
         key="ks_cvd_chart")
    st.markdown("##### Test")
    st.caption("**Hyblock, 2 Jahre (Art A):** " + m.tested)
    rows = []
    for name, (a, b) in variants.items():
        for col, side in ((a, "Long"), (b, "Short")):
            for r in ks.evaluate(d[col], d["close"], d["high"], d["low"], side=side):
                rows.append({"Art": name.split(" (")[0], "Richtung": side, **r})
    ev = pd.DataFrame(rows)
    st.caption("Mit den geladenen Daten (ca. 2 Monate) – Episoden: Wiederholungen innerhalb von 4 Std. zählen einmal.")
    st.dataframe(ev, hide_index=True, width="stretch", key="ks_cvd_ev",
                 column_config={k: PCT for k in ev.columns if k not in ("Art", "Richtung", "Horizont", "Signale")})
    if replay:
        dd = d.assign(sl=_episodes(d[cl]), ss=_episodes(d[cs]))
        ff = full.assign(sl=_episodes(full[cl]), ss=_episodes(full[cs]))
        signal_table(ff, dd, cut, show_future, "sl", "Long", "ks_t4")
        signal_table(ff, dd, cut, show_future, "ss", "Short", "ks_t5")
    ctx.setdefault("series", {})[m.key] = d
    return vote


def cvd_chart(d: pd.DataFrame, mode: str, cl: str, cs: str, future: pd.DataFrame | None = None) -> go.Figure:
    has_r = "acvd_retail" in d
    has_rsi = "rsi_spot" in d
    has_rsi2 = "rsi_retail" in d
    rows = (4 if has_r else 3) + int(has_rsi) + int(has_rsi2)
    heights = [0.42] + [0.58 / (rows - 1)] * (rows - 1)
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=heights)
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    for col, color in ((cl, GREEN), (cs, RED)):
        _vbars(fig, d.index[_episodes(d[col])], color)
    r = 2
    panels = ([("acvd_retail", "Anchored CVD Daily 0–10k (Kleine)")] if has_r else []) + \
             [("acvd_whale", "Anchored CVD Daily 100k–10M (Wale)"), ("whale24", "Wal-CVD 24 h")]
    for col, nm in panels:
        v = d[col].fillna(0)
        fig.add_trace(go.Bar(x=d.index, y=v, name=nm, marker_color=["#26d9b0" if x >= 0 else "#ef5350" for x in v]),
                      row=r, col=1)
        fig.update_yaxes(title_text=nm.split(" (")[0].replace("Anchored CVD Daily ", "CVD "), row=r, col=1)
        r += 1
    if has_rsi:
        fig.add_trace(go.Scatter(x=d.index, y=d["rsi_spot"], name="CVD-RSI Spot (alle Grössen)",
                                 line=dict(color="#b388ff", width=1.2)), row=r, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=d["rsi_all"], name="CVD-RSI Gesamt (Spot + Perp)",
                                 line=dict(color="#fab219", width=1.2)), row=r, col=1)
        fig.add_hrect(y0=30, y1=70, fillcolor="#ef5350", opacity=0.08, line_width=0, row=r, col=1)
        for y in (70, 30):
            fig.add_hline(y=y, line=dict(color="#8a8a8a", dash="dash", width=1), row=r, col=1)
        fig.update_yaxes(title_text="RSI Spot/Ges.", range=[0, 100], row=r, col=1)
        r += 1
    if has_rsi2:
        fig.add_trace(go.Scatter(x=d.index, y=d["rsi_retail"], name="CVD-RSI Kleine 0–10k",
                                 line=dict(color="#4fc3f7", width=1.2)), row=r, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=d["rsi_whale"], name="CVD-RSI Wale 100k–10M",
                                 line=dict(color="#ff8a65", width=1.2)), row=r, col=1)
        fig.add_hrect(y0=30, y1=70, fillcolor="#ef5350", opacity=0.08, line_width=0, row=r, col=1)
        for y in (70, 30):
            fig.add_hline(y=y, line=dict(color="#8a8a8a", dash="dash", width=1), row=r, col=1)
        fig.update_yaxes(title_text="RSI Kl./Wale", range=[0, 100], row=r, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.45,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1h – grün = bullische Divergenz, rot = bärische Divergenz", height=820 + 160 * (int(has_rsi) + int(has_rsi2)))
    fig.update_layout(legend=dict(orientation="h", y=-0.06), bargap=0)
    return fig


LIQ_GAP = 12      # Stunden: eine überlongte Phase = ein Signal


def liqlevel_view(m: ks.Model, ctx: dict) -> int | None:
    st.subheader(f"Modell 4 · {m.name}")
    st.caption(m.rule)
    if not hb.api_key():
        st.info("Braucht den Hyblock-Schlüssel.")
        return None
    replay, cut, show_future = ctx["replay"], ctx["cut"], ctx["future"]
    bucket = int(time.time() // 300)
    with st.spinner("Lade Liquidation-Levels …"):
        if replay:
            end_s = _rp_end(cut)
            kl, e1 = _klines_end("1h", 100, end_s * 1000)
            res, e2 = _liq_end("1h", 1500, end_s)
        else:
            kl, e1 = _klines("1h", 100, bucket)
            res, e2 = _liq("1h", 1500, bucket)
    if e1 or kl is None or kl.empty:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return None
    if e2 or res is None or res[0].empty:
        st.error(f"Hyblock-Liquidation-Levels nicht abrufbar: {e2}")
        return None
    raw, meta = res
    px = kl.copy()
    px["ts"] = pd.to_datetime(px["ts"], utc=True)
    d = ks.liqlevels(raw).join(px.set_index("ts")[["open", "high", "low", "close"]], how="inner")
    d["sig_red"] = _episodes(d["sig_short"], LIQ_GAP)
    d["sig_green"] = _episodes(d["sig_long"], LIQ_GAP)
    if "size_delta" not in d:
        st.warning("Grössen-Delta nicht verfügbar – Ersatz: Anzahl-Delta.")
    full, future = d, pd.DataFrame()
    if replay:
        future, d = d[d.index > cut], d[d.index <= cut]
        if d.empty:
            st.warning("Für diesen Zeitpunkt gibt es keine Daten.")
            return None
    last = d.iloc[-1]
    green_counts = st.toggle("Grün (übershortet) im Konsens mitzählen – im Test ohne Vorteil", key="ks_liq_green")
    vote = -1 if last["sig_short"] else (1 if (last["sig_long"] and green_counts) else None)
    ptxt = f"Grössen-Delta-Perzentil {last['p_liq']:.0f}" if pd.notna(last["p_liq"]) else ""
    if last["sig_short"]:
        st.error(f"**🔴 SHORT – Markt stark überlongt** (viele Long-Liquidationen unter dem Kurs) · {ptxt}")
    elif last["sig_long"]:
        st.success(f"**🟢 LONG – Markt stark übershortet** (viele Short-Liquidationen über dem Kurs) · {ptxt}"
                   + ("" if green_counts else " · zählt nicht im Konsens"))
    else:
        st.info(f"**⚪ Kein Signal** · {ptxt}")
    span = st.radio("Zeitraum", ["7 Tage", "30 Tage", "Alles"], index=1, horizontal=True, key="ks_span4")
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=int(span.split()[0]))]
    plot(liq_chart(view, theme_mode(), future.head(48) if (replay and show_future) else None), key="ks_liq_chart")
    st.markdown("##### Test")
    st.caption("**Hyblock, 2 Jahre:** " + m.tested)
    rows = []
    for col, side, nm in (("sig_red", "Short", "🔴 überlongt"), ("sig_green", "Long", "🟢 übershortet")):
        for r in ks.evaluate(d[col], d["close"], d["high"], d["low"], side=side):
            rows.append({"Zustand": nm, "Richtung": side, **r})
    ev = pd.DataFrame(rows)
    st.caption("Mit den geladenen Daten (ca. 2 Monate), je Phase ein Signal.")
    st.dataframe(ev, hide_index=True, width="stretch", key="ks_liq_ev",
                 column_config={k: PCT for k in ev.columns if k not in ("Zustand", "Richtung", "Horizont", "Signale")})
    if replay:
        signal_table(full, d, cut, show_future, "sig_red", "Short", "ks_t6")
        signal_table(full, d, cut, show_future, "sig_green", "Long", "ks_t7")
    with st.expander("Datenquelle"):
        st.write(meta.get("info", {}))
    ctx.setdefault("series", {})[m.key] = d
    ctx["liq_green"] = green_counts
    return vote


def liq_chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    panels = [c for c in ("size_delta", "count_delta") if c in d]
    rows = 2 + len(panels)
    heights = [0.5] + [0.5 / (rows - 1)] * (rows - 1)
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=heights)
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    shapes = [dict(type="rect", xref="x", yref="paper", x0=t - pd.Timedelta(minutes=40),
                   x1=t + pd.Timedelta(minutes=40), y0=0, y1=1, fillcolor=c, opacity=0.55, line_width=0,
                   layer="below") for col, c in (("sig_red", RED), ("sig_green", GREEN)) for t in d.index[d[col]]]
    r = 2
    for col in panels:
        v = d[col].fillna(0)
        nm = "Grössen-Delta (Long − Short)" if col == "size_delta" else "Anzahl-Delta (Long − Short)"
        fig.add_trace(go.Bar(x=d.index, y=v, name=nm, marker_color=[GREEN if x >= 0 else RED for x in v]), row=r, col=1)
        fig.update_yaxes(title_text="Grösse Δ" if col == "size_delta" else "Anzahl Δ", row=r, col=1)
        r += 1
    fig.add_trace(go.Scatter(x=d.index, y=d["p_liq"], name="Grössen-Delta-Perzentil (30 T)",
                             line=dict(color="#fab219")), row=r, col=1)
    fig.add_hline(y=95, line=dict(color=RED, dash="dash", width=1), row=r, col=1)
    fig.add_hline(y=5, line=dict(color=GREEN, dash="dash", width=1), row=r, col=1)
    fig.update_yaxes(title_text="Perz.", range=[0, 100], row=r, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.45,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1h – rot = stark überlongt (Short), grün = stark übershortet (Long), eine Phase = ein Balken", height=820)
    fig.update_layout(legend=dict(orientation="h", y=-0.06), bargap=0, shapes=list(fig.layout.shapes) + shapes)
    return fig


def umr_view(m: ks.Model, ctx: dict) -> int | None:
    st.subheader(f"Modell 5 · {m.name}")
    st.caption(m.rule)
    replay, cut, show_future = ctx["replay"], ctx["cut"], ctx["future"]
    bucket = int(time.time() // 300)
    with st.spinner("Lade Kerzen …"):
        if replay:
            end_s = _rp_end(cut)
            kl, e1 = _klines_end("1h", 100, end_s * 1000)
        else:
            kl, e1 = _klines("1h", 100, bucket)
    if e1 or kl is None or kl.empty:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return None
    px = kl.copy()
    px["ts"] = pd.to_datetime(px["ts"], utc=True)
    d = ks.umr(px.set_index("ts")[["open", "high", "low", "close"]])
    full, future = d, pd.DataFrame()
    if replay:
        future, d = d[d.index > cut], d[d.index <= cut]
        if d.empty:
            st.warning("Für diesen Zeitpunkt gibt es keine Daten.")
            return None
    last = d.iloc[-1]
    fresh = d["change"].tail(12).any()
    vote = (1 if last["regime"] == 1 else -1) if fresh and last["regime"] != 0 else None
    txt = {1: "🟢 Regime GRÜN", -1: "🔴 Regime ROT", 0: "⚪ Noch kein Regime"}[int(last["regime"])]
    age = int(last["regime_age"])
    box = st.success if last["regime"] == 1 else st.error if last["regime"] == -1 else st.info
    box(f"**{txt}** seit {age} Std." + (" · **frischer Wechsel → zählt im Konsens**" if vote else
                                         " · zählt erst wieder beim nächsten Wechsel"))
    span = st.radio("Zeitraum", ["7 Tage", "30 Tage", "Alles"], index=1, horizontal=True, key="ks_span5")
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=int(span.split()[0]))]
    plot(umr_chart(view, theme_mode(), future.head(48) if (replay and show_future) else None), key="ks_umr_chart")
    st.markdown("##### Test")
    st.caption(m.tested)
    rows = []
    for col, side, nm in (("sig_long", "Long", "🟢 kippt auf Grün"), ("sig_short", "Short", "🔴 kippt auf Rot")):
        for r in ks.evaluate(d[col], d["close"], d["high"], d["low"], horizons=(4, 12, 24), side=side):
            rows.append({"Wechsel": nm, "Richtung": side, **r})
    ev = pd.DataFrame(rows)
    st.caption(f"Mit den geladenen Daten ({len(d)} Std. ≈ {len(d) / 24:.0f} Tage).")
    st.dataframe(ev, hide_index=True, width="stretch", key="ks_umr_ev",
                 column_config={k: PCT for k in ev.columns if k not in ("Wechsel", "Richtung", "Horizont", "Signale")})
    if replay:
        signal_table(full, d, cut, show_future, "sig_long", "Long", "ks_t8")
        signal_table(full, d, cut, show_future, "sig_short", "Short", "ks_t9")
    ctx.setdefault("series", {})[m.key] = d
    return vote


def umr_chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    """Kerzen eingefärbt wie im TradingView-Indikator: grün/rot nach Regime, gelb beim Wechsel."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.8, 0.2])
    groups = (("Regime grün", (d["regime"] == 1) & ~d["change"], "#26a69a"),
              ("Regime rot", (d["regime"] == -1) & ~d["change"], "#ef5350"),
              ("Wechsel", d["change"], "#fab219"),
              ("kein Regime", d["regime"] == 0, "#8a8a8a"))
    for nm, mask, col in groups:
        x = d.where(mask)
        if not mask.any():
            continue
        fig.add_trace(go.Candlestick(x=d.index, open=x["open"], high=x["high"], low=x["low"], close=x["close"],
                                     name=nm, increasing=dict(line=dict(color=col), fillcolor=col),
                                     decreasing=dict(line=dict(color=col), fillcolor=col)), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["regime"], name="Regime", line=dict(color="#c77dff", shape="hv")),
                  row=2, col=1)
    fig.update_yaxes(title_text="Regime", range=[-1.3, 1.3], tickvals=[-1, 0, 1], row=2, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.45,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1h – Universal Momentum Regime: grün/rot = Regime, gelb = Wechsel", height=640)
    fig.update_layout(legend=dict(orientation="h", y=-0.08))
    return fig


def cvdrsi_view(m: ks.Model, ctx: dict) -> int | None:
    st.subheader(f"Modell 6 · {m.name}")
    st.caption(m.rule)
    if not hb.api_key():
        st.info("Braucht den Hyblock-Schlüssel.")
        return None
    replay, cut, show_future = ctx["replay"], ctx["cut"], ctx["future"]
    bucket = int(time.time() // 300)
    with st.spinner("Lade CVD je Ordergrösse …"):
        if replay:
            end_s = _rp_end(cut)
            kl, e1 = _klines_end("1h", 100, end_s * 1000)
            res, e2 = _cvd_end("1h", 1500, end_s)
        else:
            kl, e1 = _klines("1h", 100, bucket)
            res, e2 = _cvd("1h", 1500, bucket)
    if e1 or kl is None or kl.empty:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return None
    if e2 or res is None or res[0].empty:
        st.error(f"Hyblock-CVD nicht abrufbar: {e2}")
        return None
    raw, meta = res
    if "vd_retail" not in raw or "vd_whale" not in raw:
        st.warning("Die Grössen-Gruppen 0–10k / 100k–10M liefert die API gerade nicht – Modell 6 braucht beide. "
                   "Drück unten auf «Diagnose» und schick mir einen Screenshot vom Ergebnis.")
        if st.button("🔍 Diagnose Ordergrössen", key="ks_diag_buckets"):
            res_d, err_d = _guard(hb.diagnose_buckets)
            if err_d:
                st.error(err_d)
            else:
                st.json(res_d)
        return None
    px = kl.copy()
    px["ts"] = pd.to_datetime(px["ts"], utc=True)
    raw = raw.join(px.set_index("ts")[["open", "high", "low", "close"]], how="inner")
    d = ks.cvd_divergenz(raw, raw["close"], raw["low"], raw["high"])
    d = d.assign(sig_short=d["re_short"], sig_long=False)
    d["sig_red"] = _episodes(d["sig_short"], 12)
    full, future = d, pd.DataFrame()
    if replay:
        future, d = d[d.index > cut], d[d.index <= cut]
        if d.empty:
            st.warning("Für diesen Zeitpunkt gibt es keine Daten.")
            return None
    last = d.iloc[-1]
    vote = -1 if last["sig_short"] else None
    rtxt = f"RSI Kleine {last['rsi_retail']:.0f} · RSI Wale {last['rsi_whale']:.0f}"
    if vote == -1:
        st.error(f"**🔴 SHORT – Kleine RSI tief, Wale RSI hoch** · {rtxt}")
    else:
        st.info(f"**⚪ Kein Signal** · {rtxt}")
    span = st.radio("Zeitraum", ["7 Tage", "30 Tage", "Alles"], index=1, horizontal=True, key="ks_span6")
    has_hb = all(c in d for c in ("vd_spot", "vd_all", "acvd_retail"))
    if has_hb:   # nur Anzeige: Hyblock-Rechenweg (SMA-RSI), die eingefrorene Regel bleibt beim Wilder-RSI
        full = full.assign(rsi_spot_hb=hb.rsi_sma(full["vd_spot"].fillna(0).cumsum()),
                           rsi_all_hb=hb.rsi_sma((full["vd_spot"].fillna(0) + full["vd_all"].fillna(0)).cumsum()))
        d = d.assign(**{c: full.loc[d.index, c] for c in ("rsi_spot_hb", "rsi_all_hb")})
        if len(future):
            future = future.assign(**{c: full.loc[future.index, c] for c in ("rsi_spot_hb", "rsi_all_hb")})
        last = d.iloc[-1]
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=int(span.split()[0]))]
    vw = st.radio("Ansicht", ["Kleine vs. Wale (zählt im Konsens)", "Wie dein Hyblock-Chart: Spot · Anchored 0–10k · Gesamt"],
                  horizontal=True, key="ks_cvdrsi_view", index=0) if has_hb else "Kleine"
    fut6 = future.head(48) if (replay and show_future) else None
    if vw.startswith("Wie"):
        plot(cvdrsi_hb_chart(view, theme_mode(), fut6), key="ks_cvdrsi_hb_chart")
        st.caption(f"Letzte Werte (zum Vergleich mit Hyblock): Spot-RSI {last['rsi_spot_hb']:.1f} · Gesamt-RSI "
                   f"{last['rsi_all_hb']:.1f} · Anchored 0–10k {last['acvd_retail'] / 1e6:+.1f} M · Stand "
                   f"{d.index[-1].tz_convert('Europe/Zurich'):%d.%m. %H:%M}. Rot hinterlegt = Spot-RSI > 70 und "
                   "Gesamt-RSI < 30 (dein Short-Setup). Nur Anzeige – die Konsens-Regel oben bleibt eingefroren.")
    else:
        plot(cvdrsi_chart(view, theme_mode(), fut6), key="ks_cvdrsi_chart")
        st.caption("Diese Ansicht zeigt RSI der Kleinen (0–10k) gegen die Wale (100k–10M), nur Binance-Perp. Das ist "
                   "NICHT dasselbe wie Hyblocks «Cumulative CVD RSI Spot / All» – dafür die zweite Ansicht wählen.")
    st.markdown("##### Test")
    st.caption(m.tested)
    rows = []
    for col, side, nm in (("sig_red", "Short", "🔴 Short"),):
        for r in ks.evaluate(d[col], d["close"], d["high"], d["low"], horizons=(4, 12, 24, 72), side=side):
            rows.append({"Signal": nm, **r})
    ev = pd.DataFrame(rows)
    st.caption(f"Mit den geladenen Daten ({len(d)} Std. ≈ {len(d) / 24:.0f} Tage), je Phase ein Signal.")
    st.dataframe(ev, hide_index=True, width="stretch", key="ks_cvdrsi_ev",
                 column_config={k: PCT for k in ev.columns if k not in ("Signal", "Horizont", "Signale")})
    if replay:
        signal_table(full, d, cut, show_future, "sig_red", "Short", "ks_t10")
    ctx.setdefault("series", {})[m.key] = d
    return vote


def _hourly_px(replay: bool, cut, days: int = 100) -> tuple[pd.DataFrame | None, str | None]:
    bucket = int(time.time() // 300)
    if replay:
        end_s = _rp_end(cut)
        kl, e = _klines_end("1h", days, end_s * 1000)
    else:
        kl, e = _klines("1h", days, bucket)
    if e or kl is None or kl.empty:
        return None, e or "keine Daten"
    px = kl.copy()
    px["ts"] = pd.to_datetime(px["ts"], utc=True)
    return px.set_index("ts")[["open", "high", "low", "close", "quote_volume"]], None


def _cut(d: pd.DataFrame, replay: bool, cut) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not replay:
        return d, pd.DataFrame()
    return d[d.index <= cut], d[d.index > cut]


def _state_shapes(idx: pd.DatetimeIndex, state: pd.Series, half: pd.Timedelta, op: float = 0.12) -> list[dict]:
    shapes = []
    for val, c in ((1, GREEN), (-1, RED)):
        s = (state == val)
        grp = (s != s.shift()).cumsum()
        for _, g in state[s].groupby(grp[s]):
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=g.index[0] - half, x1=g.index[-1] + half,
                               y0=0, y1=1, fillcolor=c, opacity=op, line_width=0, layer="below"))
    return shapes


def bodentop_view(m: ks.Model, ctx: dict) -> int | None:
    st.subheader(f"Modell 7 · {m.name}")
    st.caption(m.rule)
    p = get_settings().data_dir / "geo" / "btc_boden_top.parquet"
    if not p.exists():
        st.info("Noch keine Boden-&-Top-Daten – auf dem PC `btc_boden.bat` laufen lassen, dann erscheinen sie nach "
                "dem Cloud-Sync hier.")
        return None
    replay, cut, show_future = ctx["replay"], ctx["cut"], ctx["future"]
    px, e1 = _hourly_px(replay, cut)
    if e1 or px is None:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return None
    bt = _boden_table(p.stat().st_mtime)
    d = ks.bodentop_hourly(px[["open", "high", "low", "close"]], bt)
    full = d
    d, future = _cut(d, replay, cut)
    if d.empty:
        st.warning("Für diesen Zeitpunkt gibt es keine Daten.")
        return None
    last = d.iloc[-1]
    vote = 1 if last["sig_long"] else (-1 if last["sig_short"] else None)
    sc, th = last.get("boden_score"), last.get("top_hitze")
    fg = last.get("fg")
    txt = (f"Boden-Score {sc:.0f}/5 · Top-Hitze {th:.0f}/5" if pd.notna(sc) and pd.notna(th) else "keine Werte") + \
          (f" · Fear & Greed {fg:.0f}" if pd.notna(fg) else "") + f" · Tabelle bis {bt.index[-1]:%d.%m.%Y}"
    if vote == 1:
        st.success(f"**🟢 BODEN-BEREICH → +2 im Konsens** · {txt}")
    elif vote == -1:
        st.error(f"**🔴 TOP-BEREICH → −1 im Konsens** (Achtung: historisch oft Momentum) · {txt}")
    else:
        st.info(f"**⚪ Kein Boden-Signal** · {txt}")
    if last["stale_days"] >= 2:
        st.caption(f"⚠️ Die Boden-&-Top-Tabelle ist {int(last['stale_days']) + 1} Tage alt – auf dem PC "
                   "`btc_boden.bat` laufen lassen, damit sie aktuell bleibt.")
    span = st.radio("Zeitraum", ["6 Monate", "1 Jahr", "3 Jahre", "Alles"], index=0, horizontal=True,
                    key="ks_span7")
    days = {"6 Monate": 183, "1 Jahr": 365, "3 Jahre": 1095}.get(span)
    b = ks.boden_zone(bt if not replay else bt[bt.index <= cut])
    view = b if days is None else b[b.index >= b.index.max() - pd.Timedelta(days=days)]
    plot(boden_chart(view, theme_mode()), key="ks_bt_chart")
    hv = d.tail(24 * 30)
    plot(bodentop_hour_chart(hv, theme_mode(), future.head(48) if (replay and show_future) else None),
         key="ks_bt_hour_chart")
    st.markdown("##### Test")
    st.caption("**Seit 2018:** " + m.tested)
    c = bt["close"]
    rows = []
    for nm, mask in (("🟢 Boden-Score ≥ 4 (zählt)", bt["boden_score"] >= 4), ("Boden-Score ≥ 5", bt["boden_score"] >= 5),
                     ("🔴 Top-Hitze ≥ 4 (zählt −1)", bt["top_hitze"] >= 4), ("Top-Hitze ≥ 5", bt["top_hitze"] >= 5),
                     ("alle Tage", c.notna())):
        row = {"Signal": nm, "Tage": int(mask.sum())}
        for h in (7, 30, 90):
            fwd = (c.shift(-h) / c - 1)[mask.fillna(False)].dropna()
            row[f"{h} T. höher"] = float((fwd > 0).mean()) if len(fwd) else np.nan
            row[f"Ø {h} T."] = float(fwd.mean()) if len(fwd) else np.nan
        rows.append(row)
    ev = pd.DataFrame(rows)
    st.caption(f"Mit der Boden-&-Top-Tabelle ({len(bt)} Tage ab {bt.index[0]:%Y}), jeder Tag zählt.")
    st.dataframe(ev, hide_index=True, width="stretch", key="ks_bt_ev",
                 column_config={k: PCT for k in ev.columns if k not in ("Signal", "Tage")})
    if replay:
        signal_table(full, d, cut, show_future, "sig_long", "Long", "ks_t12")
    ctx.setdefault("series", {})[m.key] = d
    return vote


def bodentop_hour_chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.72, 0.28])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.45,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    fig.add_trace(go.Scatter(x=d.index, y=d["boden_score"], name="Boden-Score", line=dict(color=GREEN, width=2),
                             line_shape="hv"), row=2, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["top_hitze"], name="Top-Hitze", line=dict(color=RED, width=1.5),
                             line_shape="hv"), row=2, col=1)
    fig.add_hline(y=4, line=dict(color=GREEN, dash="dot", width=1), row=2, col=1)
    fig.update_yaxes(range=[0, 5.5], title_text="Score", row=2, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    st_ = d["sig_long"].astype(int) - d["sig_short"].astype(int)
    fig.add_hline(y=4, line=dict(color=RED, dash="dot", width=1), row=2, col=1)
    base_layout(fig, mode, "BTC 1h, letzte 30 Tage – grün = Boden-Score ≥ 4 (+2), rot = Top-Hitze ≥ 4 (−1)",
                height=520)
    fig.update_layout(shapes=list(fig.layout.shapes) + _state_shapes(d.index, st_, pd.Timedelta(minutes=30), 0.15))
    return fig


def flush_view(m: ks.Model, ctx: dict) -> int | None:
    st.subheader(f"Modell 9 · {m.name}")
    st.caption(m.rule)
    if not hb.api_key():
        st.info("Braucht den Hyblock-Schlüssel.")
        return None
    replay, cut, show_future = ctx["replay"], ctx["cut"], ctx["future"]
    with st.spinner("Lade Liquidationen und Market Orders …"):
        px, e1 = _hourly_px(replay, cut)
        if replay:
            inp, e2 = _inputs_end("1h", 1500, _rp_end(cut))
        else:
            inp, e2 = _inputs("1h", 1500, int(time.time() // 300))
    if e1 or px is None:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return None
    if e2 or inp is None or inp.empty or "liq_long" not in inp:
        st.error(f"Hyblock-Liquidationen nicht abrufbar: {e2}")
        return None
    if "mo_total" not in inp:
        st.warning("Die Market-Order-Anzahl liefert die Hyblock-API gerade nicht (Endpunkt-Name unbekannt) – "
                   "Modell 9 zählt erst, wenn sie da ist. Schick mir einen Screenshot davon.")
        return None
    d = ks.flush(inp.join(px[["open", "high", "low", "close"]], how="inner"))
    full = d
    d, future = _cut(d, replay, cut)
    if d.empty:
        st.warning("Für diesen Zeitpunkt gibt es keine Daten.")
        return None
    d["sig_green"] = _episodes(d["sig_long"], 12)
    last = d.iloc[-1]
    active = bool(d["sig_long"].tail(12).any())
    vote = 1 if active else None
    txt = (f"Perzentile (30 T): Long-Liqs {last['p_ll']:.0f} · Market Orders {last['p_mo']:.0f} · "
           f"Kurs 24 h {last['ret24']:+.1%}")
    (st.success if active else st.info)(f"**{'🟢 FLUSH – Panik-Ausverkauf (zählt +2, 12 Std.)' if active else '⚪ Kein Flush'}** · {txt}")
    span = st.radio("Zeitraum", ["7 Tage", "30 Tage", "Alles"], index=1, horizontal=True, key="ks_span9")
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=int(span.split()[0]))]
    plot(flush_chart(view, theme_mode(), future.head(48) if (replay and show_future) else None), key="ks_flush_chart")
    st.markdown("##### Test")
    st.caption("**Hyblock, 2 Jahre:** " + m.tested)
    rows = [{"Signal": "🟢 Flush", **r} for r in ks.evaluate(d["sig_green"], d["close"], d["high"], d["low"],
                                                            horizons=(4, 24, 72), side="Long")]
    ev = pd.DataFrame(rows)
    st.caption(f"Mit den geladenen Daten ({len(d)} Std. ≈ {len(d) / 24:.0f} Tage), je Phase ein Signal.")
    st.dataframe(ev, hide_index=True, width="stretch", key="ks_flush_ev",
                 column_config={k: PCT for k in ev.columns if k not in ("Signal", "Horizont", "Signale")})
    if replay:
        signal_table(full, d, cut, show_future, "sig_long", "Long", "ks_t15")
    ctx.setdefault("series", {})[m.key] = d
    return vote


def flush_chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.56, 0.22, 0.22])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.45,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    fig.add_trace(go.Bar(x=d.index, y=d["liq_long"], name="Long-Liquidationen", marker_color=RED), row=2, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["mo_total"], name="Market Orders (Anzahl)", marker_color="#00bcd4"),
                  row=3, col=1)
    shapes = [dict(type="rect", xref="x", yref="paper", x0=t - pd.Timedelta(minutes=40), x1=t + pd.Timedelta(minutes=40),
                   y0=0, y1=1, fillcolor=GREEN, opacity=0.55, line_width=0, layer="below") for t in d.index[d["sig_green"]]]
    fig.update_yaxes(title_text="Liqs", row=2, col=1)
    fig.update_yaxes(title_text="Orders", row=3, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1h – grün = Flush (Long-Liqs + Market Orders extrem, Kurs −3 % in 24 h)", height=680)
    fig.update_layout(bargap=0, shapes=list(fig.layout.shapes) + shapes)
    return fig


@st.cache_data(ttl=900, max_entries=4, show_spinner=False)
def _in4h7(bars: int, bucket: int):
    return _guard(ks.inputs_4h, bars, hb.api_key())


@st.cache_data(ttl=6 * 3600, max_entries=30, show_spinner=False)
def _in4h7_end(bars: int, end_s: int):
    return _guard(ks.inputs_4h, bars, hb.api_key(), end_s)


def view_4h(m: ks.Model, ctx: dict) -> int | None:
    idx = [x.key for x in ks.models_for("4h")].index(m.key) + 1
    st.subheader(f"4h · Modell {idx} · {m.name}")
    st.caption(m.rule)
    if not hb.api_key():
        st.info("Braucht den Hyblock-Schlüssel.")
        return None
    replay, cut, show_future = ctx["replay"], ctx["cut"], ctx["future"]
    with st.spinner("Lade 4h-Kerzen und Hyblock-Daten …"):
        if replay:
            end_s = _rp_end(cut, 7 * 24, block_days=21)
            kl, e1 = _klines_end("4h", 300, end_s * 1000)
            inp, e2 = _in4h7_end(1500, end_s)
        else:
            kl, e1 = _klines("4h", 300, int(time.time() // 900))
            inp, e2 = _in4h7(1500, int(time.time() // 900))
    if e1 or kl is None or kl.empty:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return None
    if e2 or inp is None:
        st.error(f"Hyblock nicht abrufbar: {e2}")
        return None
    px = kl.copy()
    px["ts"] = pd.to_datetime(px["ts"], utc=True)
    px = px.set_index("ts")[["open", "high", "low", "close"]]
    full = ks.signals_4h(m.key, px.join(inp, how="left"))
    if full["val"].isna().all():
        info = getattr(inp, "attrs", {}).get("info", {}) or {}
        pref = m.key.split("_")[0]
        rel = {k: v for k, v in info.items() if k.startswith(pref)} or info
        st.warning("Diese Hyblock-Daten liefert die API gerade nicht. Schick mir einen Screenshot der Details:")
        with st.expander("Details (für Claude)"):
            st.code("\n\n".join(f"{k}:\n{v}" for k, v in list(rel.items())[:14]) or "keine Infos")
        return None
    d, future = _cut(full, replay, cut)
    if d.empty:
        st.warning("Für diesen Zeitpunkt gibt es keine Daten.")
        return None
    if m.key == "liqcount_4h":
        info = getattr(inp, "attrs", {}).get("info", {}) or {}
        if "count_cum_hb" in full and full["count_cum_hb"].notna().any():
            st.caption(f"✅ Hyblocks eigene Linie «Delta Cumulative»: {info.get('liqcum', '')}")
        else:
            eich = info.get("liqcum_eich", "")
            st.caption("Hyblock bietet «Delta Cumulative» nicht als Zeitreihe an → Summe des Liq-Level-Anzahl-Deltas, "
                       + (f"an deinem Chart {eich}." if eich else "noch nicht geeicht (Bezugskerze fehlt)."))
            with st.expander("Details (für Claude)"):
                st.code("\n\n".join(f"{k}:\n{v}" for k, v in info.items() if k.startswith("liqcum"))[:3000]
                        or "keine Infos")
    hold = ks.WEIGHTS[m.key][2]
    lon, sho = bool(d["sig_long"].tail(hold).any()), bool(d["sig_short"].tail(hold).any())
    vote = 1 if lon else (-1 if sho else None)
    last = d["val"].dropna().iloc[-1] if d["val"].notna().any() else np.nan
    txt = f"Wert jetzt {last:.4g} · Stand {d.index[-1].tz_convert('Europe/Zurich'):%d.%m. %H:%M}"
    if vote == 1:
        st.success(f"**🟢 LONG (zählt +1)** · {txt}")
    elif vote == -1:
        st.error(f"**🔴 SHORT (zählt −1)** · {txt}")
    elif "info_long" in d and bool(d["info_long"].iloc[-1]):
        st.info(f"**⚪ Viele Bids (> 0,67) – nur Info, zählt nicht** · {txt}")
    else:
        st.info(f"**⚪ Neutral** · {txt}")
    span = st.radio("Zeitraum", ["30 Tage", "90 Tage", "Alles"], index=1, horizontal=True, key=f"ks4_span_{m.key}")
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=int(span.split()[0]))]
    plot(chart_4h(view, m, theme_mode(), future.head(42) if (replay and show_future) else None),
         key=f"ks4_chart_{m.key}")
    st.markdown("##### Test")
    st.caption("**Hyblock, 2 Jahre:** " + m.tested)
    rows = []
    for col, side, nm in (("sig_long", "Long", "🟢 Long"), ("sig_short", "Short", "🔴 Short")):
        if d[col].any():
            for r in ks.evaluate(d[col], d["close"], d["high"], d["low"], horizons=(6, 18, 42), side=side):
                rows.append({"Signal": nm, **r})
    if rows:
        ev = pd.DataFrame(rows)
        ev["Horizont"] = ev["Horizont"].map({"6 Kerze(n)": "1 Tag", "18 Kerze(n)": "3 Tage",
                                             "42 Kerze(n)": "7 Tage"}).fillna(ev["Horizont"])
        st.caption(f"Mit den geladenen Daten ({len(d)} Kerzen ≈ {len(d) / 6:.0f} Tage), Horizont in 4h-Kerzen: "
                   "6 = 1 Tag, 18 = 3 Tage, 42 = 7 Tage.")
        st.dataframe(ev, hide_index=True, width="stretch", key=f"ks4_ev_{m.key}",
                     column_config={k: PCT for k in ev.columns if k not in ("Signal", "Horizont", "Signale")})
    else:
        st.caption("Im geladenen Zeitraum kein Signal.")
    ctx.setdefault("series", {})[m.key] = d
    return vote


def chart_4h(d: pd.DataFrame, m: ks.Model, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.62, 0.38])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.45,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    v = d["val"]
    fig.add_trace(go.Bar(x=d.index, y=v, name=SHORT.get(m.key, m.name),
                         marker_color=np.where(v >= 0, "#7fd8b0", "#f19a99")), row=2, col=1)
    cmap = {"green": GREEN, "red": RED, "gray": "#9e9e9e"}
    for y, c in ks.LINES_4H.get(m.key, ()):
        fig.add_hline(y=y, line=dict(color=cmap[c], dash="dash", width=1.2), row=2, col=1)
    shapes = []
    for col, c, op in (("sig_long", GREEN, 0.35), ("sig_short", RED, 0.35), ("info_long", GREEN, 0.18)):
        if col not in d:
            continue
        for t in d.index[d[col].fillna(False).astype(bool)]:
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=t - pd.Timedelta(hours=2),
                               x1=t + pd.Timedelta(hours=2), y0=0, y1=1, fillcolor=c, opacity=op,
                               line_width=0, layer="below"))
    fig.update_xaxes(rangeslider_visible=False)
    extra = " · hellgrün = Bids > 0,67 (nur Info)" if "info_long" in d else ""
    base_layout(fig, mode, f"BTC 4h – {m.name}: grün = Long, rot = Short{extra} (gestrichelt = deine Schwellen)",
                height=620)
    fig.update_layout(bargap=0, shapes=list(fig.layout.shapes) + shapes)
    return fig


@st.cache_data(ttl=600, max_entries=4, show_spinner=False)
def _hb_heat(bucket: int):
    return _guard(hb.liquidation_heatmap, "7d")


HEAT_SCALE = [[0, "rgba(14,11,30,0)"], [0.15, "#2b0f54"], [0.4, "#3b528b"], [0.65, "#21918c"],
              [0.85, "#5ec962"], [1, "#fde725"]]


def heatmap_view(m: ks.Model, ctx: dict) -> int | None:
    st.subheader(f"Modell 8 · {m.name}")
    st.caption(m.rule)
    replay, cut, show_future = ctx["replay"], ctx["cut"], ctx["future"]
    with st.spinner("Lade Kerzen und baue die Heatmap …"):
        px, e1 = _hourly_px(replay, cut)
    if e1 or px is None:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return None
    if replay:                      # Heatmap nur aus der Vergangenheit bauen (sonst sähe sie, was danach abgeholt wurde)
        future_px = px[px.index > cut]
        px = px[px.index <= cut]
    if len(px) < 300:
        st.warning("Zu wenig Kerzen für die Heatmap.")
        return None
    hm = ks.liq_heatmap(px)
    d = ks.heatmap_signal(hm["frame"])
    future = future_px if replay else pd.DataFrame()
    d["sig_green"] = _episodes(d["sig_long"], 12)
    d["sig_red"] = _episodes(d["sig_short"], 12)
    last = d.iloc[-1]
    vote = 1 if last["sig_long"] else (-1 if last["sig_short"] else None)
    edges, n = hm["edges"], len(d)
    mids = np.sqrt(edges[:-1] * edges[1:])
    col_l, col_s = hm["long"][:, -1], hm["short"][:, -1]

    def top(col, mask, k=3):
        i = np.argsort(col * mask)[::-1][:k]
        return [f"{mids[j]:,.0f}".replace(",", "'") for j in sorted(i, key=lambda j: -mids[j]) if col[j] > 0]
    px_now = last["close"]
    above, below = top(col_s, mids > px_now), top(col_l, mids < px_now)
    txt = (f"oben (Short-Liqs) {last['liq_above'] / 1e9:.1f} · unten (Long-Liqs) {last['liq_below'] / 1e9:.1f} "
           f"(je ±5 %, Mrd. geschätzt) · Perzentil {last['p_imb']:.0f}" if pd.notna(last["p_imb"]) else "Heatmap baut sich auf")
    if vote == 1:
        st.success(f"**🟢 MAGNET NACH OBEN** · {txt}")
    elif vote == -1:
        st.error(f"**🔴 MAGNET NACH UNTEN** · {txt}")
    else:
        st.info(f"**⚪ Ausgeglichen** · {txt}")
    st.caption(f"Grösste Cluster über dem Kurs: {', '.join(above) or '–'} · unter dem Kurs: {', '.join(below) or '–'}")
    span = st.radio("Zeitraum", ["3 Tage", "7 Tage", "30 Tage"], index=1, horizontal=True, key="ks_span8")
    days = int(span.split()[0])
    k0 = max(0, n - days * 24)
    plot(heatmap_chart(d.iloc[k0:], hm, k0, theme_mode(), future.head(48) if (replay and show_future) else None),
         key="ks_heat_chart")
    if hb.api_key() and not replay:
        hh, eh = _hb_heat(int(time.time() // 600))
        if hh is not None and len(hh):
            hh = hh.assign(mid=(hh["startingPrice"] + hh["endingPrice"]) / 2)
            up = hh[hh["mid"] > px_now].nlargest(3, "size")["mid"].sort_values(ascending=False)
            dn = hh[hh["mid"] < px_now].nlargest(3, "size")["mid"].sort_values(ascending=False)
            fmt = lambda s: ", ".join(f"{v:,.0f}".replace(",", "'") for v in s) or "–"
            st.caption(f"Zum Vergleich Hyblock-Heatmap (7 Tage, jetzt): oben {fmt(up)} · unten {fmt(dn)}")
    st.markdown("##### Test")
    st.caption(m.tested)
    rows = []
    for col, side, nm in (("sig_green", "Long", "🟢 Magnet oben"), ("sig_red", "Short", "🔴 Magnet unten")):
        for r in ks.evaluate(d[col], d["close"], d["high"], d["low"], horizons=(4, 12, 24, 72), side=side):
            rows.append({"Signal": nm, **r})
    ev = pd.DataFrame(rows)
    st.caption(f"Mit den geladenen Daten ({len(d)} Std. ≈ {len(d) / 24:.0f} Tage, die ersten 10 Tage ohne Signal), "
               "je Phase ein Signal.")
    st.dataframe(ev, hide_index=True, width="stretch", key="ks_heat_ev",
                 column_config={k: PCT for k in ev.columns if k not in ("Signal", "Horizont", "Signale")})
    if replay:
        full = pd.concat([d, ks.heatmap_signal(ks.liq_heatmap(pd.concat([px, future_px]))["frame"])
                          .loc[lambda x: x.index > cut]]) if len(future_px) else d
        signal_table(full, d, cut, show_future, "sig_long", "Long", "ks_t13")
        signal_table(full, d, cut, show_future, "sig_short", "Short", "ks_t14")
    ctx.setdefault("series", {})[m.key] = d
    return vote


def heatmap_chart(d: pd.DataFrame, hm: dict, k0: int, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.78, 0.22])
    edges = hm["edges"]
    mids = np.sqrt(edges[:-1] * edges[1:])
    lo, hi = d["low"].min() * 0.9, d["high"].max() * 1.1
    if future is not None and len(future):
        lo, hi = min(lo, future["low"].min() * 0.97), max(hi, future["high"].max() * 1.03)
    rows = (mids > lo) & (mids < hi)
    z = (hm["long"] + hm["short"])[rows][:, k0:k0 + len(d)]
    step = max(1, len(d) // 400)                       # Handy: höchstens ~400 Spalten
    z, x = z[:, ::step], d.index[::step]
    z = np.clip(z, 0, None)
    zmax = np.nanpercentile(z[z > 0], 99.5) if (z > 0).any() else 1
    fig.add_trace(go.Heatmap(x=x, y=mids[rows], z=z, zmin=0, zmax=zmax, colorscale=HEAT_SCALE,
                             showscale=False, name="Liquidationen", hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color="#e0e0e0", decreasing_line_color="#ff5c5c",
                                 increasing_fillcolor="#e0e0e0", decreasing_fillcolor="#ff5c5c"), row=1, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.5,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    colors = np.where(d["sig_long"], GREEN, np.where(d["sig_short"], RED, "#8a8a8a"))
    fig.add_trace(go.Bar(x=d.index, y=d["p_imb"] - 50, base=50, marker_color=colors, name="Ungleichgewicht (Perz.)"),
                  row=2, col=1)
    for y in (90, 10):
        fig.add_hline(y=y, line=dict(color=GREEN if y > 50 else RED, dash="dash", width=1), row=2, col=1)
    fig.update_yaxes(range=[lo, hi], row=1, col=1)
    fig.update_yaxes(range=[0, 100], title_text="Perz.", row=2, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1h – Liquidations-Heatmap (hell = viel Liquidität), unten: Magnet oben/unten",
                height=680)
    fig.update_layout(bargap=0, plot_bgcolor="#0e0b1e")
    return fig


def cvdrsi_chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.5, 0.25, 0.25])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    shapes = [dict(type="rect", xref="x", yref="paper", x0=t - pd.Timedelta(minutes=40),
                   x1=t + pd.Timedelta(minutes=40), y0=0, y1=1, fillcolor=c, opacity=0.55, line_width=0,
                   layer="below") for col, c in (("sig_red", RED),) for t in d.index[d[col]]]
    for r, col, nm, c in ((2, "rsi_retail", "CVD-RSI Kleine 0–10k", "#4fc3f7"),
                          (3, "rsi_whale", "CVD-RSI Wale 100k–10M", "#ff8a65")):
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=nm, line=dict(color=c, width=1.2)), row=r, col=1)
        fig.add_hrect(y0=30, y1=70, fillcolor="#ef5350", opacity=0.08, line_width=0, row=r, col=1)
        for y in (70, 30):
            fig.add_hline(y=y, line=dict(color="#8a8a8a", dash="dash", width=1), row=r, col=1)
        fig.update_yaxes(title_text="Kleine" if r == 2 else "Wale", range=[0, 100], row=r, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.45,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1h – rot = Kleine RSI < 30 & Wale RSI > 70 (Short)", height=820)
    fig.update_layout(legend=dict(orientation="h", y=-0.06), shapes=list(fig.layout.shapes) + shapes)
    return fig


def cvdrsi_hb_chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    """Wie Jonas' Hyblock-Layout: Cumulative CVD RSI Spot 14 · Anchored CVD Daily 0–10k · Cumulative CVD RSI All 14."""
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=[0.4, 0.2, 0.2, 0.2])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    for r, col, nm in ((2, "rsi_spot_hb", "Cumulative CVD RSI Spot 14"), (4, "rsi_all_hb", "Cumulative CVD RSI All 14")):
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=nm, line=dict(color="#8e6cf0", width=1.2)), row=r, col=1)
        fig.add_hrect(y0=30, y1=70, fillcolor="#ef5350", opacity=0.08, line_width=0, row=r, col=1)
        for y in (70, 50, 30):
            fig.add_hline(y=y, line=dict(color="#8a8a8a", dash="dash", width=1), row=r, col=1)
        fig.update_yaxes(title_text="Spot" if r == 2 else "Gesamt", range=[0, 100], row=r, col=1)
    a = d["acvd_retail"]
    fig.add_trace(go.Bar(x=d.index, y=a, name="Anchored CVD Daily 0–10k",
                         marker_color=np.where(a >= 0, "#26c6a0", "#ef5350")), row=3, col=1)
    fig.update_yaxes(title_text="0–10k", row=3, col=1)
    sig = (d["rsi_spot_hb"] > 70) & (d["rsi_all_hb"] < 30)
    shapes = [dict(type="rect", xref="x", yref="paper", x0=t - pd.Timedelta(minutes=30),
                   x1=t + pd.Timedelta(minutes=30), y0=0, y1=1, fillcolor=RED, opacity=0.5, line_width=0,
                   layer="below") for t in d.index[sig.fillna(False)]]
    if future is not None and len(future):
        fig.add_trace(go.Candlestick(x=future.index, open=future["open"], high=future["high"], low=future["low"],
                                     close=future["close"], name="danach (Zukunft)", opacity=0.45,
                                     increasing_line_color="#8a8a8a", decreasing_line_color="#5a5a5a"), row=1, col=1)
        fig.add_vline(x=d.index[-1], line=dict(color="#fab219", width=2, dash="dash"))
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1h – wie Hyblock: Spot-RSI · Anchored 0–10k · Gesamt-RSI (rot = Spot > 70 & Gesamt < 30)",
                height=900)
    fig.update_layout(bargap=0, legend=dict(orientation="h", y=-0.05), shapes=list(fig.layout.shapes) + shapes)
    return fig


def _day_cut(d: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    """Replay für Tagesdaten: nur Tage, die zum Zeitpunkt schon abgeschlossen waren."""
    if not ctx.get("replay") or ctx.get("cut") is None or d.empty:
        return d
    idx = d.index if d.index.tz is not None else d.index.tz_localize("UTC")
    return d[(idx + pd.Timedelta(days=1)) <= ctx["cut"]]


def orderbuch_day_view(m: ks.Model, ctx: dict) -> int | None:
    st.subheader(f"Modell 1 · {m.name}")
    st.caption(m.rule)
    if not hb.api_key():
        st.info("Braucht den Hyblock-Schlüssel.")
        return None
    bucket = int(time.time() // 1800)
    with st.spinner("Lade Tageskerzen und Orderbuch-Ratio …"):
        kl, e1 = _klines("1d", 1090, bucket)
        ob, e2 = _ob_day(1090, bucket)
    if e1 or kl is None or kl.empty:
        st.error(f"Binance-Kurse nicht abrufbar: {e1}")
        return None
    if e2 or ob is None or ob.empty or "ba_ratio" not in ob:
        st.error(f"Hyblock-Orderbuch nicht abrufbar: {e2}")
        return None
    px = kl.copy()
    px["ts"] = pd.to_datetime(px["ts"], utc=True).dt.floor("D")
    o = ob.copy()
    o.index = o.index.floor("D")
    d = ks.orderbuch_tag(o[~o.index.duplicated(keep="last")]).join(
        px.set_index("ts")[["open", "high", "low", "close"]], how="inner")
    d = _day_cut(d, ctx)
    if d.empty:
        st.error("Kurse und Orderbuch-Daten passen zeitlich nicht zusammen.")
        return None
    last = d.iloc[-1]
    vote = 1 if last["sig_long"] else (-1 if last["sig_short"] else None)
    strong = " (stark, dein Filter)" if (last["strong_long"] or last["strong_short"]) else ""
    box = st.success if vote == 1 else st.error if vote == -1 else st.info
    box(f"**{'🟢 LONG – Bids dominieren' if vote == 1 else '🔴 SHORT – Asks dominieren' if vote == -1 else '⚪ Neutral'}{strong}**"
        f" · Ratio heute {last['ba_ratio']:+.2f} · 90-Tage-Perzentil {last['p90']:.0f} · Stand {d.index[-1]:%d.%m.%Y}")
    span = st.radio("Zeitraum", ["1 Jahr", "2 Jahre", "Alles"], index=2, horizontal=True, key="ks_span_d1")
    view = d if span == "Alles" else d[d.index >= d.index.max() - pd.Timedelta(days=365 * int(span[0]))]
    plot(day_chart(view, theme_mode()), key="ks_day_chart")
    st.markdown("##### Test")
    st.caption("**Hyblock, 2 Jahre:** " + m.tested)
    rows = []
    for col, side, nm in (("strong_long", "Long", "> +0,6"), ("sig_long", "Long", "> +0,4"),
                          ("strong_short", "Short", "< −0,45"), ("abs_short", "Short", "< −0,2 (alt)"),
                          ("sig_short", "Short", "< −0,2 & Perz. < 10 (zählt)")):
        for r in ks.evaluate(d[col], d["close"], d["high"], d["low"], horizons=(1, 7, 14, 30), side=side):
            rows.append({"Schwelle": nm, "Richtung": side, **r})
    ev = pd.DataFrame(rows)
    ev["Horizont"] = ev["Horizont"].str.replace(" Kerze(n)", " Tag(e)", regex=False)
    st.caption("Mit den geladenen Daten – Episoden: Wiederholungen innerhalb von 4 Tagen zählen einmal.")
    st.dataframe(ev, hide_index=True, width="stretch", key="ks_day_ev",
                 column_config={k: PCT for k in ev.columns if k not in ("Schwelle", "Richtung", "Horizont", "Signale")})
    ctx.setdefault("series", {})[m.key] = d
    return vote


@st.cache_data(show_spinner=False)
def _boden_table(mtime: float) -> pd.DataFrame:
    d = pd.read_parquet(get_settings().data_dir / "geo" / "btc_boden_top.parquet")
    d["d"] = pd.to_datetime(d["d"])
    d = d.set_index("d").sort_index()
    d.index = d.index.tz_localize("UTC") if d.index.tz is None else d.index.tz_convert("UTC")
    return d


def boden_view(m: ks.Model, ctx: dict) -> int | None:
    st.subheader(f"Modell 2 · {m.name}")
    st.caption(m.rule)
    p = get_settings().data_dir / "geo" / "btc_boden_top.parquet"
    if not p.exists():
        st.info("Noch keine Tagesdaten – auf dem PC `pizza.bat` bzw. `btc_boden.bat` laufen lassen, dann erscheinen "
                "sie nach dem Cloud-Sync hier.")
        return None
    d = _day_cut(ks.boden_zone(_boden_table(p.stat().st_mtime)), ctx)
    if d.empty:
        st.warning("Für diesen Zeitpunkt gibt es keine Tagesdaten.")
        return None
    last = d.iloc[-1]
    recent = d["sig_long"].tail(30).any()
    vote = 1 if last["sig_long"] else (-1 if last["sig_short"] else None)
    fg = last.get("fg")
    fgt = f" · Fear & Greed {fg:.0f}" if pd.notna(fg) else ""
    if last["sig_long"]:
        st.success(f"**🟢 BODEN-ZONE** ({'starkes Signal' if last.get('boden_stark') else 'Angst + Funding/WPD'}){fgt}"
                   f" · Stand {d.index[-1]:%d.%m.%Y}")
    elif last.get("top_gier"):
        st.warning(f"**🟠 Gier (F&G > 75)** – nur Info, historisch kein Short-Signal{fgt} · Stand {d.index[-1]:%d.%m.%Y}")
    else:
        st.info(f"**⚪ Keine Boden-Zone**{fgt}" + (" · Boden-Zone in den letzten 30 Tagen (zählt im Konsens)" if recent
                                                  else "") + f" · Stand {d.index[-1]:%d.%m.%Y}")
    span = st.radio("Zeitraum", ["6 Monate", "1 Jahr", "3 Jahre", "Alles"], index=0, horizontal=True,
                    key="ks_span_b1")
    days = {"6 Monate": 183, "1 Jahr": 365, "3 Jahre": 1095}.get(span)
    view = d if days is None else d[d.index >= d.index.max() - pd.Timedelta(days=days)]
    plot(boden_chart(view, theme_mode()), key="ks_boden_chart")
    st.markdown("##### Test")
    st.caption("**Seit 2018:** " + m.tested)
    hi = d["close"]
    rows = []
    for col, nm in (("sig_long", "🟢 Boden-Zone"), ("boden_stark", "▲ starkes Signal")):
        if col in d:
            for r in ks.evaluate(d[col].fillna(False), d["close"], hi, hi, horizons=(7, 30, 90), side="Long"):
                rows.append({"Signal": nm, **r})
    if "top_gier" in d:
        for r in ks.evaluate(d["top_gier"].fillna(False), d["close"], hi, hi, horizons=(7, 30, 90), side="Short"):
            rows.append({"Signal": "🟠 Gier als Short (zum Vergleich)", **r})
    ev = pd.DataFrame(rows).drop(columns=["Ø beste Bewegung", "Ø schlechteste"], errors="ignore")
    ev["Horizont"] = ev["Horizont"].str.replace(" Kerze(n)", " Tage", regex=False)
    st.dataframe(ev, hide_index=True, width="stretch", key="ks_boden_ev",
                 column_config={k: PCT for k in ev.columns if k not in ("Signal", "Horizont", "Signale")})
    ctx.setdefault("series", {})[m.key] = d
    return vote


def boden_chart(d: pd.DataFrame, mode: str) -> go.Figure:
    """Wie auf «BTC Boden & Top»: Kurs mit Boden-Zone/Gier, darunter Boden-Score/Top-Hitze und Fear & Greed."""
    pal = PALETTE[mode]
    has_score = "boden_score" in d and d["boden_score"].notna().any()
    rows = 3 if has_score else 2
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.035,
                        row_heights=[0.6, 0.2, 0.2] if has_score else [0.7, 0.3])
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], name="BTC", line=dict(color=pal["text"], width=1.5),
                             hovertemplate="%{x|%d.%m.%Y}: %{y:,.0f} $<extra></extra>"), row=1, col=1)
    for col, c, op in (("sig_long", GREEN, 0.2), ("top_gier", RED, 0.15)):
        if col not in d:
            continue
        from src.crypto.boden_top import episodes            # wie auf «BTC Boden & Top»: Lücken ≤ 10 Tage = eine Zone
        eps = list(episodes(d, col))
        _vbars(fig, [a for a, _ in eps], c, op, pd.Timedelta(hours=12), [b for _, b in eps])
        for a, b in eps:
            if col == "sig_long":                       # Kurs am ersten Tag der Zone
                px0 = d.loc[a, "close"]
                fig.add_annotation(x=a, y=np.log10(d.loc[a:b, "high"].max() if "high" in d else d.loc[a:b, "close"].max()),
                                   text=f"Start {px0 / 1e3:.1f}k", showarrow=False, yshift=16, xanchor="left",
                                   font=dict(size=10, color=GREEN), row=1, col=1)
    if "boden_stark" in d and d["boden_stark"].fillna(False).any():
        st_ = d[d["boden_stark"].fillna(False).astype(bool)]
        fig.add_trace(go.Scatter(x=st_.index, y=st_["close"] * 0.95, mode="markers", name="Starkes Boden-Signal",
                                 marker=dict(symbol="triangle-up", size=11, color=GREEN),
                                 hovertemplate="%{x|%d.%m.%Y}<extra>starkes Signal</extra>"), row=1, col=1)
    r_fg = 2
    if has_score:
        r_fg = 3
        fig.add_trace(go.Bar(x=d.index, y=d["boden_score"].fillna(0), name="Boden-Score", marker_color=GREEN,
                             hovertemplate="Boden-Score %{y:.0f}<extra></extra>"), row=2, col=1)
        if "top_hitze" in d:
            fig.add_trace(go.Bar(x=d.index, y=-d["top_hitze"].fillna(0), name="Top-Hitze", marker_color=RED,
                                 customdata=d["top_hitze"].fillna(0),
                                 hovertemplate="Top-Hitze %{customdata:.0f}<extra></extra>"), row=2, col=1)
        fig.add_hline(y=4, line=dict(color=GREEN, dash="dot", width=1), row=2, col=1)
        fig.update_yaxes(title_text="Score", row=2, col=1)
    if "fg" in d:
        fig.add_trace(go.Scatter(x=d.index, y=d["fg"], name="Fear & Greed", line=dict(color="#ff7043", width=1.2),
                                 hovertemplate="F&G %{y:.0f}<extra></extra>"), row=r_fg, col=1)
        for y, c in ((75, RED), (20, GREEN)):
            fig.add_hline(y=y, line=dict(color=c, dash="dash", width=1), row=r_fg, col=1)
        fig.update_yaxes(title_text="F&G", range=[0, 100], row=r_fg, col=1)
    fig.update_yaxes(type="log", title_text="BTC (log.)", row=1, col=1)
    base_layout(fig, mode, "BTC Tag – grün = Boden-Zone (zählt), rot = Gier (nur Info), ▲ = starkes Signal",
                height=700)
    fig.update_layout(hovermode="x unified", bargap=0, barmode="relative")
    return fig


def day_chart(d: pd.DataFrame, mode: str) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.68, 0.32])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    shapes = []                       # gesammelt statt add_vrect je Tag (viel schneller)
    for col, color, op in (("sig_long", GREEN, 0.18), ("sig_short", RED, 0.18),
                           ("strong_long", GREEN, 0.6), ("strong_short", RED, 0.6)):
        for t in d.index[d[col].fillna(False).astype(bool)]:
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=t - pd.Timedelta(hours=12),
                               x1=t + pd.Timedelta(hours=12), y0=0, y1=1, fillcolor=color, opacity=op,
                               line_width=0, layer="below"))
    fig.add_trace(go.Bar(x=d.index, y=d["ba_ratio"], name="Bid/Ask-Ratio Spot 0–10 %",
                         marker_color=["#8fa3d6" if v >= 0 else RED for v in d["ba_ratio"].fillna(0)]), row=2, col=1)
    for y, c, dash in ((0.6, GREEN, "solid"), (0.4, GREEN, "dot"), (-0.2, RED, "dot"), (-0.45, RED, "solid")):
        fig.add_hline(y=y, line=dict(color=c, dash=dash, width=1), row=2, col=1)
    fig.update_yaxes(title_text="Ratio", row=2, col=1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    base_layout(fig, mode, "BTC 1D – kräftig = dein Filter (±0,6/−0,45), hell = getestete Schwelle (+0,4/−0,2)",
                height=720)
    fig.update_layout(legend=dict(orientation="h", y=-0.08), bargap=0, shapes=list(fig.layout.shapes) + shapes)
    return fig


def ob_chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.46, 0.2, 0.17, 0.17])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    for col, color in (("sig_long", GREEN), ("sig_short", RED)):
        _vbars(fig, d.index[_episodes(d[col])], color)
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
    _vbars(fig, s.index, GREEN)          # grüner Balken über alle Panels, eine Kerze breit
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
