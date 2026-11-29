"""BTC Multi-Timeframe: Wahrscheinlichkeit je Zeiteinheit (5m–1d), Indikator-Check und Live-Chart mit Regime."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.crypto import mtf_prob as mp
from src.visualization.charts import PALETTE, base_layout

COLORS = {"bullish": "#0ca30c", "bärisch": "#d03b3b", "neutral": "#fab219", "–": "#898781"}
ICON = {"bullish": "🟢", "bärisch": "🔴", "neutral": "🟡", "–": "⚪"}


@st.cache_data(ttl=900, max_entries=40, show_spinner=False)
def _run(tf_key: str, bucket: int) -> dict:
    """`bucket` wechselt alle `ttl` Sekunden der Zeiteinheit – so lädt 5m alle 30 s neu, 1d nur alle 15 Min."""
    tf = mp.TFS[tf_key]
    return mp.analyze(mp.load(tf), tf)


def _cached(tf_key: str) -> dict:
    return _run(tf_key, int(time.time() // mp.TFS[tf_key].ttl))


def _pct(v) -> str:
    return "–" if v is None or v != v else f"{v * 100:.0f} %"


def _card(col, r: dict) -> None:
    tf, ev, p = r["tf"], r["eval"], r["prob"]
    lab = r["label"]
    color = COLORS[lab] if ev["edge"] else COLORS["–"]
    note = (f"Test: AUC {ev['auc']:.2f} · Treffer bei «bullish» {_pct(ev['bull_hit'])} (n={ev['bull_n']})"
            if ev["edge"] else f"⚠️ kein verlässlicher Vorteil im Test (AUC {ev['auc']:.2f})")
    col.markdown(
        f"""<div style="border:2px solid {color};border-radius:12px;padding:10px 12px;text-align:center">
        <div style="font-size:.8rem;opacity:.8">{tf.label} · Horizont {tf.horizon_label}</div>
        <div style="font-size:1.9rem;font-weight:700;color:{color}">{_pct(p)}</div>
        <div style="font-size:.85rem">{ICON[lab]} {lab}</div>
        <div style="font-size:.7rem;opacity:.7;margin-top:4px">{note}</div></div>""",
        unsafe_allow_html=True)


def _chart(r: dict, mode: str) -> go.Figure:
    tf = r["tf"]
    d = r["frame"].tail(tf.view_bars).reset_index(drop=True)
    p = PALETTE[mode]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
    # Hintergrund: Regime aus den Out-of-Sample-Wahrscheinlichkeiten (ehrlich: so hätte es live ausgesehen)
    lab = d["p_oos"].map(mp.label)
    lab.iloc[-1] = r["label"]
    grp = (lab != lab.shift()).cumsum()
    bar = d["ts"].diff().median()
    for _, g in d.groupby(grp):
        l_ = lab.loc[g.index[0]]
        if l_ in ("bullish", "bärisch"):
            fig.add_vrect(x0=g["ts"].iloc[0], x1=g["ts"].iloc[-1] + bar, fillcolor=COLORS[l_], opacity=0.10,
                          line_width=0, row=1, col=1)
    fig.add_trace(go.Candlestick(x=d["ts"], open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTCUSDT", increasing_line_color="#1baf7a", decreasing_line_color="#e34948"),
                  row=1, col=1)
    for n, c in ((20, p["series"][0]), (50, p["series"][3]), (200, p["series"][6])):
        fig.add_trace(go.Scatter(x=d["ts"], y=d[f"ema{n}"], name=f"EMA {n}", line=dict(width=1.2, color=c)),
                      row=1, col=1)
    # Spot-CVD: intraday täglich verankert, sonst fortlaufend
    if tf.key in ("5m", "15m", "1h"):
        cvd = d.groupby(d["ts"].dt.floor("D"))["delta"].cumsum()
        name = "Spot-CVD (täglich verankert)"
    else:
        cvd = d["delta"].cumsum()
        name = "Spot-CVD (kumuliert)"
    fig.add_trace(go.Bar(x=d["ts"], y=cvd / 1e6, name=name,
                         marker_color=np.where(cvd >= 0, "#1baf7a", "#e34948")), row=2, col=1)
    fig.add_trace(go.Scatter(x=d["ts"], y=d["p_oos"] * 100, name="Wahrscheinlichkeit (Test)",
                             line=dict(color=p["series"][0], width=1.4)), row=3, col=1)
    for y, c in ((mp.BULL * 100, COLORS["bullish"]), (mp.BEAR * 100, COLORS["bärisch"])):
        fig.add_hline(y=y, line=dict(color=c, dash="dot", width=1), row=3, col=1)
    base_layout(fig, mode, f"BTCUSDT {tf.label} – Hintergrund grün/rot = Modell bullish/bärisch", height=720)
    fig.update_layout(xaxis_rangeslider_visible=False, showlegend=True)
    fig.update_yaxes(title_text="Preis $", row=1, col=1)
    fig.update_yaxes(title_text="Mio. $", row=2, col=1)
    fig.update_yaxes(title_text="% auf", range=[0, 100], row=3, col=1)
    return fig


def page() -> None:
    st.title("BTC Multi-Timeframe")
    st.caption("Wahrscheinlichkeit, dass BTC nach dem jeweiligen Horizont höher steht – geschätzt aus 15 Indikatoren "
               "(Trend, Momentum, Spot-CVD, Range, Volumen, Volatilität, Regime) mit einer logistischen Regression. "
               "Daten: Binance BTCUSDT Spot, aktualisiert alle 30 Sekunden.")
    mode = theme_mode()
    sel = st.segmented_control("Chart-Zeiteinheit", list(mp.TFS), default="15m", key="mtf_tf",
                               format_func=lambda k: mp.TFS[k].label) or "15m"

    @st.fragment(run_every="30s")
    def live() -> None:
        results, errors = {}, []
        for k in mp.TFS:
            try:
                results[k] = _cached(k)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{mp.TFS[k].label}: {exc}")
        if errors:
            st.error("Binance-Daten konnten nicht geladen werden – " + " · ".join(errors))
        if not results:
            return
        any_r = results.get(sel) or next(iter(results.values()))
        price = float(any_r["frame"]["close"].iloc[-1])
        amp, txt = mp.summary(results)
        (st.success if amp == "bullish" else st.error if amp == "bärisch" else st.warning)(
            f"**BTC {price:,.0f} $ · Gesamtbild: {ICON[amp]} {amp}** – {txt}".replace(",", "'"))

        cols = st.columns(len(mp.TFS))
        for col, k in zip(cols, mp.TFS):
            if k in results:
                _card(col, results[k])

        if sel in results:
            plot(_chart(results[sel], mode), key="mtf_chart")

        st.subheader("Indikator-Check je Zeiteinheit")
        rows = {}
        for k, r in results.items():
            for c in r["checks"]:
                rows.setdefault(c["Indikator"], {})[mp.TFS[k].label] = f"{ICON[c['Zustand']]} {c['Wert']}"
        st.dataframe(pd.DataFrame(rows).T, width="stretch")
        st.caption(f"Stand {pd.Timestamp.now(tz='Europe/Zurich'):%d.%m.%Y %H:%M:%S}")

    live()

    with st.expander("Wie gut ist das Modell? (Walk-Forward-Test)"):
        tab = []
        for k in mp.TFS:
            try:
                r = _cached(k)
            except Exception:  # noqa: BLE001
                continue
            e = r["eval"]
            tab.append({"Zeiteinheit": r["tf"].label, "Horizont": r["tf"].horizon_label, "Test-Kerzen": e["n"],
                        "AUC": e["auc"], "Trefferquote": e["acc"], "Anteil «höher» (Basis)": e["base"],
                        "«bullish» → stieg": e["bull_hit"], "n bullish": e["bull_n"],
                        "«bärisch» → fiel": e["bear_hit"], "n bärisch": e["bear_n"],
                        "Vorteil": "ja" if e["edge"] else "nein"})
        if tab:
            pct = st.column_config.NumberColumn(format="percent")
            st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch",
                         column_config={"AUC": st.column_config.NumberColumn(format="%.3f"), "Trefferquote": pct,
                                        "Anteil «höher» (Basis)": pct, "«bullish» → stieg": pct,
                                        "«bärisch» → fiel": pct})
        st.markdown(
            "- **AUC** 0.50 = Münzwurf, ab ~0.53 ein kleiner, ab 0.56 ein brauchbarer Vorteil. Kurzfristige "
            "Timeframes liegen fast immer nahe 0.50 – das ist normal, Rauschen dominiert.\n"
            "- **Trefferquote** immer mit der **Basis** vergleichen: Wenn BTC in 53 % der Fälle steigt, sind 54 % "
            "Treffer kein Kunststück.\n"
            "- Getestet wird nur auf Daten, die das Modell beim Training nicht gesehen hat (zweite Hälfte, 5 Blöcke, "
            "mit Abstand = Horizont).\n"
            "- **Nicht enthalten:** Wal-/Retail-CVD nach Ordergrösse, Liquidation-Levels, Funding – dafür braucht es "
            "den Hyblock-API-Key im Backend. Nutze das Tool als Richtungsfilter, den Einstieg weiter über "
            "Sweep + Regime-Wechsel.")
