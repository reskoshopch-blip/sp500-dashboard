"""BTC Multi-Timeframe: Wahrscheinlichkeit je Zeiteinheit (5m–1d), Indikator-Check und Live-Chart mit Regime."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.crypto import hyblock_api as hb
from src.crypto import mtf_prob as mp
from src.visualization.charts import PALETTE, base_layout

COLORS = {"bullish": "#0ca30c", "bärisch": "#d03b3b", "neutral": "#fab219", "–": "#898781"}
ICON = {"bullish": "🟢", "bärisch": "🔴", "neutral": "🟡", "–": "⚪"}


def _guard(fn, *a):
    """Fehler mitcachen: sonst würde jede Aktualisierung die langsame/fehlerhafte Abfrage wiederholen."""
    try:
        return fn(*a), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)[:200]


@st.cache_data(ttl=300, max_entries=10, show_spinner=False)
def _orderflow(tf_key: str, bucket: int):
    return _guard(hb.orderflow, tf_key, 500)


@st.cache_data(ttl=600, max_entries=4, show_spinner=False)
def _heatmap(lookback: str, bucket: int):
    return _guard(hb.liquidation_heatmap, lookback)


@st.cache_data(ttl=60, max_entries=4, show_spinner=False)
def _walls(price_round: int):
    return _guard(hb.orderbook_walls, float(price_round))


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
    rg = r.get("range") or {}
    reg = {1: "🟢 Aufwärtstrend", -1: "🔴 Abwärtstrend"}.get(int(r["last"]["regime"]), "🟡 Seitwärts")
    em = rg.get("exp_move")
    price = float(r["last"]["close"])
    if ev["edge"]:
        color = COLORS[lab]
        big, sub = _pct(p), f"{ICON[lab]} {lab}"
        note = f"Test: AUC {ev['auc']:.2f} · Treffer bei «bullish» {_pct(ev['bull_hit'])} (n={ev['bull_n']})"
    else:   # Richtung = Münzwurf → stattdessen das, was sich vorhersagen lässt: die Spanne
        color = COLORS["–"]
        big = f"± {em * 100:.1f} %" if em == em and em is not None else "–"
        lo_, hi_ = (price * np.exp(-em), price * np.exp(em)) if em == em and em is not None else (np.nan, np.nan)
        sub = f"{reg} · Spanne {lo_:,.0f}–{hi_:,.0f}".replace(",", "'")
        note = (f"Richtung nicht vorhersagbar (AUC {ev['auc']:.2f}) – gezeigt: erwartete Spanne. "
                f"Vola-Prognose getestet: Korr. {rg.get('vol_corr', float('nan')):.2f}, "
                f"{_pct(rg.get('inside_1s'))} der Schlüsse lagen in der Spanne")
    col.markdown(
        f"""<div style="border:2px solid {color};border-radius:12px;padding:10px 12px;text-align:center">
        <div style="font-size:.8rem;opacity:.8">{tf.label} · Horizont {tf.horizon_label}</div>
        <div style="font-size:1.9rem;font-weight:700;color:{color}">{big}</div>
        <div style="font-size:.85rem">{sub}</div>
        <div style="font-size:.7rem;opacity:.7;margin-top:4px">{note}</div></div>""",
        unsafe_allow_html=True)


def _liquidity(fig: go.Figure, d: pd.DataFrame, liq: dict, mode: str) -> None:
    """Liquidität im Kurschart: offene Hochs/Tiefs, Orderbuch-Wände, Hyblock-Liquidations-Heatmap."""
    x0, x1 = d["ts"].iloc[0], d["ts"].iloc[-1]
    lo, hi = d["low"].min(), d["high"].max()
    pad = (hi - lo) * 0.15
    heat = liq.get("heat")
    if heat is not None and len(heat):
        h = heat[(heat["endingPrice"] > lo - pad) & (heat["startingPrice"] < hi + pad)]
        if len(h):
            mx = h["size"].max()
            for _, row in h.iterrows():
                op = 0.06 + 0.5 * (row["size"] / mx) ** 0.7
                col = "#e34948" if str(row["side"]).lower().startswith("short") else "#f2a33a"
                fig.add_shape(type="rect", x0=x0, x1=x1, y0=row["startingPrice"], y1=row["endingPrice"],
                              fillcolor=col, opacity=min(op, 0.55), line_width=0, layer="below", row=1, col=1)
    pools = liq.get("pools")
    if pools is not None and len(pools):
        for _, p in pools[~pools["swept"]].iterrows():
            col = "#e34948" if p["kind"] == "hoch" else "#1baf7a"
            fig.add_shape(type="line", x0=p["ts"], x1=x1, y0=p["price"], y1=p["price"],
                          line=dict(color=col, width=2.2 if p["touches"] >= 2 else 1, dash="dot"), row=1, col=1)
        top = pools[~pools["swept"]].sort_values("touches", ascending=False).head(6)
        fig.add_trace(go.Scatter(x=[x1] * len(top), y=top["price"], mode="text", showlegend=False,
                                 text=[("= " if t >= 2 else "") + ("Stops über Hoch" if k == "hoch" else "Stops unter Tief")
                                       for k, t in zip(top["kind"], top["touches"])],
                                 textposition="middle left", textfont=dict(size=9)), row=1, col=1)
    walls = liq.get("walls")
    if walls is not None and len(walls):
        span = (x1 - x0) * 0.08
        mx = walls["usd"].max()
        for _, w in walls.iterrows():
            if not (lo - pad < w["bin"] < hi + pad):
                continue
            col = "#1baf7a" if w["side"] == "bid" else "#e34948"
            fig.add_shape(type="rect", x0=x1 - span * (0.2 + w["usd"] / mx), x1=x1, y0=w["bin"] * 0.9995,
                          y1=w["bin"] * 1.0005, fillcolor=col, opacity=0.8, line_width=0, row=1, col=1)


def _chart(r: dict, mode: str, liq: dict | None = None) -> go.Figure:
    tf = r["tf"]
    d = r["frame"].tail(tf.view_bars).reset_index(drop=True)
    p = PALETTE[mode]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, row_heights=[0.5, 0.18, 0.16, 0.16],
                        vertical_spacing=0.03)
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
    if "vwap" in d and d["vwap"].notna().any():
        fig.add_trace(go.Scatter(x=d["ts"], y=d["vwap"], name="VWAP", line=dict(width=1, dash="dot",
                                 color=p["muted"] if "muted" in p else p["text"])), row=1, col=1)
    # Setup-Marker: rote Dreiecke = Short-Setups, grüne = Long-Setups (A+ grösser)
    for side, col_, sym, y, keys in (("Short", COLORS["bärisch"], "triangle-down", d["high"] * 1.004,
                                      ["short_rsi", "short_div", "short_sweep"]),
                                     ("Long", COLORS["bullish"], "triangle-up", d["low"] * 0.996,
                                      ["long_rsi", "long_div", "long_sweep"])):
        m = d[[f"s_{k}" for k in keys if f"s_{k}" in d]].any(axis=1)
        ap = d.get(f"s_{side.lower()}_aplus", pd.Series(False, index=d.index)).astype(bool)
        for mask, size, nm in ((m & ~ap, 8, f"{side}-Setup"), (ap, 14, f"A+ {side}")):
            if mask.any():
                fig.add_trace(go.Scatter(x=d.loc[mask, "ts"], y=y[mask], mode="markers", name=nm,
                                         marker=dict(symbol=sym, size=size, color=col_,
                                                     line=dict(width=1, color="white") if size > 10 else None)),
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
    fig.add_trace(go.Scatter(x=d["ts"], y=d["rsi"], name="RSI 14", line=dict(color=p["series"][4], width=1.3)),
                  row=3, col=1)
    fig.add_trace(go.Scatter(x=d["ts"], y=d["stoch_rsi"] * 100, name="Stoch-RSI", opacity=0.5,
                             line=dict(color=p["series"][1], width=1)), row=3, col=1)
    for y, c in ((mp.RSI_HI, COLORS["bärisch"]), (mp.RSI_LO, COLORS["bullish"])):
        fig.add_hline(y=y, line=dict(color=c, dash="dot", width=1), row=3, col=1)
    for col_name, c, y in (("div_bear", COLORS["bärisch"], d["rsi"] + 4), ("div_bull", COLORS["bullish"], d["rsi"] - 4)):
        m = d[col_name] > 0
        if m.any():
            fig.add_trace(go.Scatter(x=d.loc[m, "ts"], y=y[m], mode="markers", showlegend=False,
                                     marker=dict(symbol="diamond", size=6, color=c),
                                     hovertemplate="RSI-Divergenz<extra></extra>"), row=3, col=1)
    fig.add_trace(go.Scatter(x=d["ts"], y=d["p_oos"] * 100, name="Wahrscheinlichkeit (Test)",
                             line=dict(color=p["series"][0], width=1.4)), row=4, col=1)
    for y, c in ((mp.BULL * 100, COLORS["bullish"]), (mp.BEAR * 100, COLORS["bärisch"])):
        fig.add_hline(y=y, line=dict(color=c, dash="dot", width=1), row=4, col=1)
    if liq:
        _liquidity(fig, d, liq, mode)
    base_layout(fig, mode, f"BTCUSDT {tf.label} – Dreiecke = Setups (gross = A+), Hintergrund = Modell", height=860)
    fig.update_layout(xaxis_rangeslider_visible=False, showlegend=True)
    fig.update_yaxes(title_text="Preis $", row=1, col=1)
    fig.update_yaxes(title_text="Mio. $", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
    fig.update_yaxes(title_text="% auf", range=[0, 100], row=4, col=1)
    return fig


def radar(results: dict) -> None:
    """Short-/Long-Radar: aktive Setups (letzte 3 Kerzen) je Zeiteinheit mit ihrer Trefferquote in der Historie."""
    st.subheader("🎯 Short- & Long-Radar (RSI, Divergenz, Sweep)")
    rows, hist = [], []
    for k, r in results.items():
        stats = {x["key"]: x for x in r.get("setup_stats", [])}
        for key in r.get("active", []):
            x = stats.get(key, {})
            rows.append({"Zeiteinheit": mp.TFS[k].label, "Richtung": ("🔴 " if x.get("Richtung") == "Short" else "🟢 ")
                         + x.get("Richtung", ""), "Setup": x.get("Setup", key), "Treffer früher": x.get("Treffer"),
                         "Basis": x.get("Basis"), "Signale": x.get("Signale"),
                         "Bewährt": "✅" if x.get("Vorteil") else "–", "Modell": r["label"]})
        for x in r.get("setup_stats", []):
            hist.append({"Zeiteinheit": mp.TFS[k].label, "Horizont": mp.TFS[k].horizon_label, **{
                c: x[c] for c in ("Richtung", "Setup", "Signale", "Treffer", "Basis", "Ø Bewegung", "Chance/Risiko")},
                "Bewährt": "✅" if x["Vorteil"] else "–"})
    pct = st.column_config.NumberColumn(format="percent")
    if rows:
        best = [r_ for r_ in rows if r_["Bewährt"] == "✅"]
        if best:
            st.success("**Bewährte Setups aktiv:** " + " · ".join(f"{b['Richtung']} {b['Zeiteinheit']}: {b['Setup']} "
                                                              f"({b['Treffer früher']:.0%} Treffer)" for b in best))
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Treffer früher": pct, "Basis": pct})
    else:
        st.info("Gerade kein Setup aktiv (letzte 3 Kerzen) auf keiner Zeiteinheit.")
    with st.expander("Wie gut waren die Setups bisher? (je Zeiteinheit, geladene Historie)"):
        if hist:
            h = pd.DataFrame(hist)
            side = st.radio("Richtung", ["Short", "Long", "Alle"], horizontal=True, key="mtf_side")
            if side != "Alle":
                h = h[h["Richtung"] == side]
            st.dataframe(h, hide_index=True, width="stretch",
                         column_config={"Treffer": pct, "Basis": pct, "Ø Bewegung": pct,
                                        "Chance/Risiko": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Treffer = Kurs nach dem Horizont in Setup-Richtung; Basis = wie oft das bei jeder beliebigen Kerze "
                   "so war. Chance/Risiko = Ø beste ÷ Ø schlechteste Zwischenbewegung (über 1 = mehr Luft als "
                   "Gegenwind). Signale = unabhängige Episoden (Wiederholungen innerhalb eines Horizonts zählen einmal). «Bewährt» = mind. 20 Episoden und Treffer statistisch klar über der Basis (≈ 2 Standardfehler, mind. 5 Prozentpunkte). Kurze Zeiteinheiten "
                   "haben wenig Historie – dort schwanken die Zahlen stark.")


def orderflow_section(tf_key: str, r: dict | None, mode: str, has_hb: bool) -> None:
    """Hyblock-Orderflow: CVD-RSI Spot vs. Perp, CVD Retail vs. Wale, CVD-Divergenz-Short mit Test."""
    st.subheader("🐋 Orderflow (Hyblock)")
    if not has_hb:
        st.info("Für CVD nach Ordergrösse und CVD-RSI den Hyblock-API-Schlüssel als `HYBLOCK_API_KEY` eintragen "
                "(Streamlit: Settings → Secrets, PC: .env).")
        return
    of, err = _orderflow(tf_key, int(time.time() // 300))
    if err or not of or of.get("frame") is None or of["frame"].empty:
        st.warning(f"Hyblock-Daten nicht abrufbar: {err or of.get('errors') if of else err}")
        return
    df = of["frame"]
    if of.get("errors"):
        st.caption("Teilweise nicht abrufbar: " + ", ".join(f"{k} ({v})" for k, v in of["errors"].items()))
    sig = pd.Series(False, index=df.index)
    if {"cvdrsi_spot", "cvdrsi_perp"} <= set(df):
        sig = (df["cvdrsi_spot"] > 70) & (df["cvdrsi_perp"] < 30)
        last = df.iloc[-1]
        active = bool(sig.tail(3).any())
        (st.error if active else st.info)(
            f"**CVD-Divergenz-Short {'AKTIV' if active else 'nicht aktiv'}** – CVD-RSI Spot {last['cvdrsi_spot']:.0f} · "
            f"Perp {last['cvdrsi_perp']:.0f} (Signal: Spot > 70 und Perp < 30 = Spot-Käufe werden von Futures-Verkäufen "
            "geschluckt).")
        if r is not None:
            px = r["frame"].set_index("ts")["close"]
            px.index = pd.to_datetime(px.index, utc=True)
            px = px.reindex(df.index, method="nearest", tolerance=pd.Timedelta(seconds=hb.TF_SECONDS[tf_key]))
            hz = r["tf"].horizon
            fwd = px.shift(-hz) / px - 1
            pos = np.flatnonzero(sig.to_numpy())
            keep, lst = [], -10**9
            for i in pos:
                if i - lst >= hz:
                    keep.append(i)
                    lst = i
            ev = fwd.iloc[keep].dropna()
            base = fwd.dropna()
            if len(ev):
                st.caption(f"Test auf den geladenen {len(df)} Kerzen ({r['tf'].label}, Horizont {r['tf'].horizon_label}): "
                           f"{len(ev)} Signale · danach tiefer in {(ev < 0).mean():.0%} (Basis {(base < 0).mean():.0%}) · "
                           f"Ø {ev.mean():+.2%} (Basis {base.mean():+.2%}). Wenige Fälle = nur ein Hinweis.")
    p = PALETTE[mode]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.5, 0.5],
                        subplot_titles=("CVD-RSI 14: Spot vs. Futures (Binance)",
                                        f"CVD Spot nach Ordergrösse: Retail ({of.get('retail_bucket')}) vs. Wale "
                                        f"({of.get('whale_bucket')})"))
    for col, name, c in (("cvdrsi_spot", "CVD-RSI Spot", p["series"][4]), ("cvdrsi_perp", "CVD-RSI Futures",
                                                                           p["series"][0])):
        if col in df:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=name, line=dict(color=c, width=1.4)), row=1, col=1)
    for y, c in ((70, "#e34948"), (30, "#1baf7a")):
        fig.add_hline(y=y, line=dict(color=c, dash="dot", width=1), row=1, col=1)
    sx = df.index[sig.to_numpy()]
    if len(sx):
        fig.add_trace(go.Scatter(x=sx, y=[95] * len(sx), mode="markers", name="CVD-Divergenz-Short",
                                 marker=dict(symbol="triangle-down", color="#e34948", size=9)), row=1, col=1)
    for col, name, c in (("cvd_retail", "CVD Retail", p["series"][1]), ("cvd_whale", "CVD Wale", p["series"][3])):
        if col in df:
            fig.add_trace(go.Scatter(x=df.index, y=df[col] / 1e6, name=name, line=dict(color=c, width=1.4)),
                          row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=1, col=1)
    fig.update_yaxes(title_text="Mio. $", row=2, col=1)
    base_layout(fig, mode, "", height=520)
    fig.update_layout(legend=dict(orientation="h", y=-0.1))
    plot(fig, key="mtf_orderflow")
    if not of.get("whale_bucket"):
        st.caption(f"Ordergrössen-Buckets laut Hyblock: {of.get('buckets') or 'nicht gemeldet'} – Retail/Wale "
                   "konnten nicht zugeordnet werden.")


def page() -> None:
    st.title("BTC Multi-Timeframe")
    st.caption("Wahrscheinlichkeit, dass BTC nach dem jeweiligen Horizont höher steht – geschätzt aus 27 Indikatoren "
               "(Trend, RSI, Stoch-RSI, MACD, Bollinger, VWAP, OBV, Spot-CVD, Divergenzen, Sweeps, Dochte, Volumen, "
               "Volatilität, Regime) mit einer logistischen Regression. "
               "Daten: Binance BTCUSDT Spot, aktualisiert jede Minute (Hyblock-Orderflow alle 5 Minuten).")
    mode = theme_mode()
    sel = st.segmented_control("Chart-Zeiteinheit", list(mp.TFS), default="15m", key="mtf_tf",
                               format_func=lambda k: mp.TFS[k].label) or "15m"
    has_hb = bool(hb.api_key())
    show = st.pills("Liquidität einzeichnen", ["Offene Hochs/Tiefs", "Orderbuch-Wände", "Liquidations-Heatmap"],
                    selection_mode="multi", default=["Offene Hochs/Tiefs", "Orderbuch-Wände"]
                    + (["Liquidations-Heatmap"] if has_hb else []), key="mtf_liq") or []

    @st.fragment(run_every="60s")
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
            r_ = results[sel]
            view = r_["frame"].tail(r_["tf"].view_bars).reset_index(drop=True)
            liq, notes = {}, []
            if "Offene Hochs/Tiefs" in show:
                liq["pools"] = hb.liquidity_pools(view)
            if "Orderbuch-Wände" in show:
                liq["walls"], e = _walls(int(round(price, -2)))
                if e:
                    notes.append(f"Orderbuch: {e}")
            if "Liquidations-Heatmap" in show:
                if not has_hb:
                    notes.append("Liquidations-Heatmap braucht HYBLOCK_API_KEY.")
                else:
                    lb = {"5m": "12h", "15m": "1d", "1h": "7d", "4h": "1m", "1d": "1y"}.get(sel, "7d")
                    liq["heat"], e = _heatmap(lb, int(time.time() // 600))
                    if e:
                        notes.append(f"Heatmap: {e}")
            plot(_chart(r_, mode, liq), key="mtf_chart")
            st.caption("Gepunktete Linien = offene Hochs (rot) / Tiefs (grün) – dort liegen Stops (dick = gleich hohe "
                       "Punkte). Balken rechts = grösste Bid-/Ask-Wände im Binance-Spot-Orderbuch. Farbbänder = "
                       "Hyblock-Liquidations-Heatmap (rot = Short-Liquidationen darüber, orange = Long-Liquidationen)."
                       + (" · " + " · ".join(notes) if notes else ""))

        radar(results)

        st.subheader("Indikator-Check je Zeiteinheit")
        rows = {}
        for k, r in results.items():
            for c in r["checks"]:
                rows.setdefault(c["Indikator"], {})[mp.TFS[k].label] = f"{ICON[c['Zustand']]} {c['Wert']}"
        st.dataframe(pd.DataFrame(rows).T, width="stretch")
        st.caption(f"Stand {pd.Timestamp.now(tz='Europe/Zurich'):%d.%m.%Y %H:%M:%S}")

    live()

    @st.fragment(run_every="300s")
    def flow() -> None:
        try:
            r_sel = _cached(sel)
        except Exception:  # noqa: BLE001
            r_sel = None
        orderflow_section(sel, r_sel, mode, has_hb)

    flow()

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
