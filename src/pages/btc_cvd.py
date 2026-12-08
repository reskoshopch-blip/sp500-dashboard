"""CVD-Muster: erkennt Orderflow-Muster (Verteilung, Akkumulation, Wal-Falle, Kapitulation …) und zeigt Zahlen."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.replay import global_replay
from src.components.ui import plot, theme_mode
from src.crypto import audit as au
from src.crypto import cvd_patterns as cp
from src.crypto import konsens as ks
from src.visualization.charts import base_layout

GREEN, RED = "#1baf7a", "#e34948"
PCT = st.column_config.NumberColumn(format="percent")
COLORS = {"verteilung": "#fab219", "akkumulation": "#4a90e2", "verteilung_lang": "#ffd54f",
          "akkumulation_lang": "#90caf9", "falle": RED, "falle_bear": "#26d9b0",
          "kapitulation": "#b06cff", "trend_ok": "#7cb342", "spot_perp": "#7fd1ff", "perp_spot": "#ff8a65",
          "cvd_div": "#e040fb"}


@st.cache_data(ttl=12 * 3600, max_entries=1, show_spinner=False)
def _load(day: int):
    try:
        df, err = cp.load(730)
        return cp.detect(df), err, None
    except Exception as exc:  # noqa: BLE001
        return None, {}, str(exc)[:300]


def page() -> None:
    st.title("CVD-Muster")
    st.caption("Erkennt Orderflow-Muster aus dem CVD (Wale 100k–10M gegen Retail 0–10k, Spot gegen Perp), Open "
               "Interest, Liquidationen und Market Orders – und zeigt in Zahlen, was in den letzten 2 Jahren danach "
               "passiert ist. Regeln vorher festgelegt, Einstieg zur nächsten Kerze, mit Kosten.")
    with st.spinner("Lade 2 Jahre 1h-Kurse und Hyblock-Orderflow … (erstes Laden 1–3 Min., danach 12 Std. gespeichert)"):
        d, err, fatal = _load(int(time.time() // 86400))
    if fatal or d is None:
        st.error(f"Daten nicht abrufbar: {fatal}")
        return
    if err:
        st.warning("Nicht alles ladbar: " + " · ".join(f"{k}: {v}" for k, v in err.items()))
        if any("429" in str(v) for v in err.values()):
            st.caption("429 = Hyblock-Anfragelimit kurz überschritten (zu viele Seiten gleichzeitig geladen). "
                       "1–2 Minuten warten, dann neu laden.")
        if st.button("🔄 Neu laden", key="cv_reload"):
            _load.clear()
            st.rerun()
    rp, cut, fut = global_replay("cv", "⏪ Replay – zurück in die Vergangenheit (gleicher Zeitpunkt wie auf den "
                                       "anderen BTC-Seiten)")
    future = None
    if rp and cut is not None:
        cut = cut.floor("h")
        full = d
        d = full[full.index <= cut]
        if d.empty:
            st.warning("Für diesen Zeitpunkt gibt es keine Daten (2-Jahres-Fenster).")
            return
        future = full[(full.index > cut) & (full.index <= cut + pd.Timedelta(hours=72))] if fut else None
        st.caption(f"Stand {cut.tz_convert('Europe/Zurich'):%d.%m.%Y %H:%M} (Zürich) – Status, Muster und Zahlen "
                   "nur mit Daten bis zu diesem Zeitpunkt" + (" · grau = die 72 Std. danach" if fut else ""))

    # ── Live ──
    act = cp.active(d)
    st.markdown("##### Jetzt (letzte 6 Stunden)")
    on = {k: t for k, t in act.items() if t is not None}
    if not on:
        st.info("Kein Muster aktiv.")
    with st.expander("Kosten-Annahmen"):
        c = st.columns(3)
        fee = c[0].number_input("Gebühr je Seite %", 0.0, 0.5, au.FEE * 100, 0.01, key="cv_fee") / 100
        slip = c[1].number_input("Slippage je Seite %", 0.0, 0.5, au.SLIP * 100, 0.01, key="cv_slip") / 100
        fund = c[2].number_input("Funding je 8 Std. %", 0.0, 0.2, au.FUND_8H * 100, 0.005, key="cv_fund",
                                 format="%.3f") / 100
    kw = dict(fee=fee, slip=slip, fund8h=fund)
    tab = cp.stats(d, kw)
    for k, t in on.items():
        name, side, hold, desc = cp.PATTERNS[k]
        row = tab[tab["key"] == k].iloc[0]
        txt = (f"**{name}** ({side}, {hold} h) – seit {t.tz_convert('Europe/Zurich'):%d.%m. %H:%M}  \n{desc}  \n"
               f"Historisch: {row['Trades']} Trades · Treffer {row.get('Treffer', np.nan):.0%} · "
               f"Ø netto {row.get('Ø netto', np.nan):+.2%} · {row['Urteil']}")
        (st.success if row["Urteil"].startswith("✅") else st.warning if row["Urteil"].startswith("🟡")
         else st.info)(txt)

    span = st.radio("Zeitraum", ["7 Tage", "30 Tage", "90 Tage"], index=1, horizontal=True, key="cv_span")
    n = {"7 Tage": 7, "30 Tage": 30, "90 Tage": 90}[span] * 24
    shown = st.multiselect("Muster im Chart", list(cp.PATTERNS), default=[k for k in ("verteilung_lang", "akkumulation_lang", "verteilung", "akkumulation", "kapitulation")
                                    if f"sig_{k}" in d],
                           format_func=lambda k: cp.PATTERNS[k][0], key="cv_show")
    plot(chart(d.iloc[-n:], shown, theme_mode(), future), key="cv_chart")

    # ── Zahlen ──
    st.markdown("##### Zahlen je Muster (2 Jahre)")
    days = tab.attrs.get("days", 0)
    st.caption(f"Datenbasis: {d.index[0]:%d.%m.%Y} – {d.index[-1]:%d.%m.%Y} (≈ {days:.0f} Tage, 1h-Kerzen). "
               "«1./2. Hälfte» = erste und zweite Hälfte des Zeitraums getrennt – ✅ nur, wenn in beiden positiv UND "
               "p vs. Zufall < 0,05 bei mindestens 20 Trades.")
    st.dataframe(tab.drop(columns=["key"]), hide_index=True, width="stretch", key="cv_tab",
                 column_config={k: PCT for k in ("Treffer", "KI 95 % von", "KI 95 % bis", "Ø netto", "Ø Zufall",
                                                 "1. Hälfte Ø", "2. Hälfte Ø", "Max. Drawdown")}
                 | {"p vs. Zufall": st.column_config.NumberColumn(format="%.3f"),
                    "Profit Factor": st.column_config.NumberColumn(format="%.2f")})
    with st.expander("Regeln der Muster"):
        for k, (name, side, hold, desc) in cp.PATTERNS.items():
            st.markdown(f"- **{name}** ({side}, {hold} h): {desc}")
        st.caption("z = wie aussergewöhnlich ein Wert gegenüber den letzten 30 Tagen ist (z 2 ≈ seltenste 2–3 %). "
                   "Wal-CVD = Binance Perp 100k–10M, Retail = 0–10k, Spot = Binance Spot alle Grössen.")

    keys = [k for k in cp.PATTERNS if f"sig_{k}" in d]
    if keys:
        st.markdown("##### Trades")
        sel = st.selectbox("Trades ansehen", ["alle", *keys], key="cv_sel",
                           format_func=lambda k: "Alle Muster (Long und Short)" if k == "alle" else
                           f"{cp.PATTERNS[k][0]} ({cp.PATTERNS[k][1]})")
        parts = []
        for k in (keys if sel == "alle" else [sel]):
            t = cp.trades(d, k, kw)
            if len(t):
                parts.append(t.assign(Muster=cp.PATTERNS[k][0]))
        tr = pd.concat(parts).sort_values("Signal") if parts else pd.DataFrame()
        if len(tr):
            fig = go.Figure()
            groups = [("Alle", tr)] if sel != "alle" else [("Long", tr[tr["Richtung"] == "Long"]),
                                                           ("Short", tr[tr["Richtung"] == "Short"])]
            for nm, g in groups:
                if len(g):
                    fig.add_trace(go.Scatter(x=g["Ausstieg"], y=(np.cumprod(1 + g["netto"].to_numpy()) - 1) * 100,
                                             mode="lines+markers", name=f"{nm} (netto)",
                                             line=dict(color=COLORS.get(sel) if sel != "alle" else
                                                       (GREEN if nm == "Long" else RED))))
            fig.add_hline(y=0, line=dict(color="#888", dash="dot"))
            title = "Alle Muster" if sel == "alle" else cp.PATTERNS[sel][0]
            base_layout(fig, theme_mode(), f"{title} – Equity (netto, %)", height=320)
            plot(fig, key="cv_eq")
            if sel == "alle":
                st.caption("Hinweis: Die Equity «alle» zählt jeden Trade jedes Musters – Muster können gleichzeitig "
                           "laufen, das ist keine handelbare Gesamtstrategie, nur eine Übersicht.")
            z = lambda s_: s_.dt.tz_convert("Europe/Zurich").dt.strftime("%d.%m.%y %H:%M")  # noqa: E731
            show = tr.assign(Signal=z(tr["Signal"]), Einstieg=z(tr["Einstieg"]), Ausstieg=z(tr["Ausstieg"]))
            show = show[["Signal", "Muster", "Richtung", "Einstieg", "Ausstieg", "brutto", "netto"]]
            st.dataframe(show.iloc[::-1], hide_index=True, width="stretch", key="cv_trades",
                         column_config={"brutto": PCT, "netto": PCT})
        else:
            st.caption("Keine Trades.")
    st.caption("Ich bin kein Finanzberater – statistische Auswertung, keine Empfehlung. Orderflow kann kurzfristig "
               "gezielt verzerrt werden (Pump & Ausstieg) – einzelne Spikes nie blind folgen.")


def chart(d: pd.DataFrame, shown: list[str], mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    cut = d.index[-1]
    if future is not None and len(future):
        d = pd.concat([d, future.drop(columns=[c for c in future.columns if c.startswith("sig_")])])
    rows = [("Kurs", 0.34)]
    if "vd_retail" in d:
        rows.append(("Anchored CVD Retail 0–10k", 0.13))
    if "vd_whale" in d:
        rows.append(("Anchored CVD Wale 100k–10M", 0.13))
    if "vd_whale" in d and "vd_retail" in d:
        rows.append(("Wale − Retail 24 h", 0.1))
    if "oi_delta" in d:
        rows.append(("OI-Delta", 0.1))
    if "liq_long" in d:
        rows.append(("Liquidationen", 0.1))
    if "mo_total" in d:
        rows.append(("Market Orders", 0.1))
    fig = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.015,
                        row_heights=[h for _, h in rows])
    r = 1
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTC", increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)

    def bars(y, name, row, colors=None):
        fig.add_trace(go.Bar(x=d.index, y=y, name=name, showlegend=False,
                             marker_color=colors if colors is not None else np.where(y >= 0, "#26d9b0", RED)),
                      row=row, col=1)
        fig.update_yaxes(title_text=name, title_font=dict(size=9), row=row, col=1)

    names = [n for n, _ in rows]
    if "vd_retail" in d:
        bars(ks.anchored(d["vd_retail"]), "Retail", names.index("Anchored CVD Retail 0–10k") + 1)
    if "vd_whale" in d:
        bars(ks.anchored(d["vd_whale"]), "Wale", names.index("Anchored CVD Wale 100k–10M") + 1)
    if "Wale − Retail 24 h" in names:
        x = (d["vd_whale"].fillna(0) - d["vd_retail"].fillna(0)).rolling(24).sum()
        bars(x, "W−R 24h", names.index("Wale − Retail 24 h") + 1, np.where(x >= 0, "#3ec43e", "#ff5a1f"))
    if "oi_delta" in d:
        bars(d["oi_delta"], "OI Δ", names.index("OI-Delta") + 1)
    if "liq_long" in d:
        rr = names.index("Liquidationen") + 1
        fig.add_trace(go.Bar(x=d.index, y=d["liq_long"], marker_color=RED, name="Long-Liqs", showlegend=False),
                      row=rr, col=1)
        if "liq_short" in d:
            fig.add_trace(go.Bar(x=d.index, y=d["liq_short"], marker_color="#4aa8ff", name="Short-Liqs",
                                 showlegend=False), row=rr, col=1)
        fig.update_yaxes(title_text="Liqs", title_font=dict(size=9), row=rr, col=1)
    if "mo_total" in d:
        bars(d["mo_total"], "MO", names.index("Market Orders") + 1, "#9aa0d6")
    shapes = []
    for k in shown:
        col = f"sig_{k}"
        if col not in d:
            continue
        s = d[col].fillna(False).astype(bool)
        grp = (s != s.shift()).cumsum()
        for _, g in d[s].groupby(grp[s]):
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=g.index[0], x1=g.index[-1] + pd.Timedelta(hours=1),
                               y0=0, y1=1, fillcolor=COLORS.get(k, "#888"), opacity=0.22, line_width=0, layer="below"))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=cp.PATTERNS[k][0],
                                 marker=dict(symbol="square", size=10, color=COLORS.get(k, "#888"), opacity=0.7)),
                      row=1, col=1)
    if future is not None and len(future):
        shapes.append(dict(type="rect", xref="x", yref="paper", x0=cut, x1=d.index[-1], y0=0, y1=1,
                           fillcolor="#888", opacity=0.12, line_width=0, layer="below"))
        shapes.append(dict(type="line", xref="x", yref="paper", x0=cut, x1=cut, y0=0, y1=1,
                           line=dict(color="#fab219", width=2, dash="dash")))
    base_layout(fig, mode, "BTC 1h – CVD-Muster (Hintergrund = erkanntes Muster)", height=980)
    fig.update_layout(xaxis_rangeslider_visible=False, bargap=0, barmode="relative", shapes=shapes)
    return fig
