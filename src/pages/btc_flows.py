"""BTC Börsenflüsse (On-Chain): Exchange Reserve, Netto-Fluss und Abfluss-Spikes von Coin Metrics."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot
from src.components.ui import theme_mode
from src.crypto import exflow as ex
from src.visualization.charts import base_layout

GREEN, RED = "#1baf7a", "#e34948"
PCT = st.column_config.NumberColumn(format="percent")


@st.cache_data(ttl=6 * 3600, max_entries=2, show_spinner=False)
def _load(bucket: int):
    try:
        d, src = ex.fetch()
        return d, src, None
    except Exception as exc:  # noqa: BLE001
        return None, "", str(exc)[:300]


def _extra(f: pd.DataFrame) -> pd.DataFrame:
    """Nur Anzeige: 30 Tage danach, tiefster Punkt in 30 Tagen, Zufluss-Spikes (kein Signal)."""
    f = f.copy()
    p = f["PriceUSD"]
    f["f30"] = p.shift(-31) / p.shift(-1) - 1
    low = p[::-1].rolling(30, min_periods=30).min()[::-1].shift(-1)
    f["dd30"] = low / p.shift(-1) - 1
    sig = f["netz"] >= -ex.Z_OUT
    f["start_in"] = sig & ~sig.shift(1, fill_value=False).rolling(ex.GAP, min_periods=1).max().astype(bool)
    b = f["netz"] <= Z_BODEN                        # streng: nur sehr starke Abflüsse (Boden-Hinweis)
    f["start_boden"] = b & ~b.shift(1, fill_value=False).rolling(ex.GAP, min_periods=1).max().astype(bool)
    # NUR zur Auswertung (nutzt die Zukunft): liegt der Tag innerhalb ±10 T. des Tiefs eines 90-Tage-Fensters?
    lo90 = p.rolling(91, center=True).min()
    f["near_bot"] = p.rolling(21, center=True).min() <= lo90 * 1.001
    return f


Z_BODEN = -3.0     # getestet 2018–21 / 2022–26: 30 % / 31 % nahe 90-T.-Tief (normal 13 % / 18 %); Tops: kein Muster


def page() -> None:
    st.title("BTC Börsenflüsse")
    st.caption("On-Chain-Tageswerte von Coin Metrics (kostenlos): wie viele BTC auf Börsen liegen (Exchange Reserve) "
               "und wie viele täglich hinein- und hinausfliessen. Eigenes Modell – nicht Teil des Modell-Konsens.")
    with st.spinner("Lade Coin-Metrics-Daten …"):
        d, src, err = _load(int(time.time() // (6 * 3600)))
    if err or d is None or d.empty:
        st.error(f"Coin Metrics nicht abrufbar: {err}")
        return
    f = _extra(ex.features(d))
    f = f[f["SplyExNtv"].notna() | f["net"].notna()]
    last_t = f["net"].last_valid_index()
    age = (pd.Timestamp.now().normalize() - last_t).days
    st.caption(f"Quelle: {src} · letzter Wert {last_t:%d.%m.%Y}" + (f" · ⚠️ {age} Tage alt" if age > 3 else ""))

    last = f.loc[last_t]
    since = f.index[f["start_out"]].max() if f["start_out"].any() else None
    active = bool(f.loc[:last_t, "active_out"].iloc[-1])
    (st.success if active else st.info)(
        (f"**🟢 ABFLUSS-SPIKE AKTIV** (seit {since:%d.%m.%Y}) – grosse Mengen BTC verlassen die Börsen. Historisch war "
         "die Woche danach in ~68 % der Fälle höher." if active else "**⚪ Kein Abfluss-Spike**")
        + f"  \nNetto-Fluss {last['net']:+,.0f} BTC (z {last['netz']:+.1f}) · Reserve "
        f"{last['SplyExNtv'] / 1e6:.3f} Mio. BTC · 7 T. {last['res7']:+.2%} · 30 T. {last['res30']:+.2%}".replace(",", "'"))

    strict = st.toggle("🎯 Streng: nur Boden-Hinweise (sehr starker Abfluss, z ≤ −3)", value=True, key="fl_strict")
    span = st.radio("Zeitraum", ["1 Jahr", "3 Jahre", "Alles (ab 2018)"], index=1, horizontal=True, key="fl_span")
    yrs = {"1 Jahr": 1, "3 Jahre": 3}.get(span)
    view = f.loc["2018":] if yrs is None else f[f.index >= f.index.max() - pd.DateOffset(years=yrs)]
    plot(chart(view, theme_mode(), strict), key="fl_chart")
    if strict:
        _boden_test(f)

    st.markdown("##### Test (Regel vorher festgelegt, je Hälfte getrennt)")
    rows = []
    for nm, a, b in (("2018–2021", "2018", "2021"), ("2022–heute", "2022", None), ("alles", "2018", None)):
        s_ = f.loc[a:b] if b else f.loc[a:]
        e30 = s_.loc[s_["start_out"], "f30"].dropna()
        rows.append({"Zeitraum": nm, **ex.evaluate(f, a, b), "30 T. höher": (e30 > 0).mean() if len(e30) else np.nan,
                     "Ø 30 T.": e30.mean() if len(e30) else np.nan,
                     "Normal 30 T. höher": (s_["f30"].dropna() > 0).mean()})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", key="fl_test",
                 column_config={k: PCT for k in ("7 T. höher", "Ø 7 T.", "Normal höher", "Ø normal",
                                                 "30 T. höher", "Ø 30 T.", "Normal 30 T. höher")})
    st.warning("⚠️ Nur für die nächsten 7 Tage. Über 30 Tage kein Vorteil – 2025/26 kamen Abfluss-Spikes mehrmals kurz "
               "vor grossen Abstürzen (z. B. 15.10.2025, 14.01.2026). Abfluss heisst nicht zwingend Kauf: auch "
               "ETF-Verwahrer, OTC-Desks oder Wallet-Umschichtungen der Börsen.")
    st.caption("Regel: Netto-Fluss (Zufluss − Abfluss) mindestens 2 Standardabweichungen unter seinem 365-Tage-Schnitt → "
               "Signal, 7 Tage aktiv, neue Episode erst nach 10 ruhigen Tagen. Einstieg am Folgetag, Rendite über 7 Tage, "
               "ohne Kosten. Getestet wurden auch: Reserve ±1 % in 30 Tagen, Reserve-Perzentil ≥ 90 / ≤ 10, Zufluss-Spike "
               "als Kapitulation, 30–90-Tage-Horizonte → alle drehen zwischen den Hälften, deshalb kein Signal.")

    st.markdown("##### Forward-Test (ab Freeze)")
    h = ex.rules_hash()
    if h == ex.FREEZE_HASH:
        st.caption(f"🧊 Regel eingefroren seit {ex.FREEZE:%d.%m.%Y} (Fingerabdruck {h}). Alles danach ist echter Test.")
    else:
        st.warning(f"⚠️ Regel seit dem Freeze geändert ({h} ≠ {ex.FREEZE_HASH}) → Forward-Test neu starten.")
    fw = f.loc[ex.FREEZE:]
    e = fw.loc[fw["start_out"]]
    if len(e):
        st.dataframe(pd.DataFrame({"Signal": e.index.strftime("%d.%m.%Y"), "Kurs": e["PriceUSD"].round(0),
                                   "Netto-Fluss z": e["netz"].round(2), "7 T. danach": e["f7"]}),
                     hide_index=True, width="stretch", key="fl_fw", column_config={"7 T. danach": PCT})
    else:
        st.caption("Noch kein Signal seit dem Freeze. Ab ~30 Signalen ist das Ergebnis aussagekräftig (≈ 3–4 pro Jahr "
                   "→ das dauert Jahre; darum zusätzlich in deinem Journal mitführen).")

    st.markdown("##### Alle grossen Flüsse im Zeitraum")
    e = view.loc[view["start_out"] | view["start_in"]]
    tab = pd.DataFrame({"Datum": e.index.strftime("%d.%m.%Y"),
                        "Art": np.where(e["start_out"], "🟢 Abfluss-Spike (Signal)", "🔴 Zufluss-Spike (nur Info)"),
                        "Kurs": e["PriceUSD"].round(0), "Zufluss BTC": e["FlowInExNtv"].round(0),
                        "Abfluss BTC": e["FlowOutExNtv"].round(0), "Netto BTC": e["net"].round(0),
                        "z": e["netz"].round(2), "7 T. danach": e["f7"], "30 T. danach": e["f30"],
                        "tiefster Punkt 30 T.": e["dd30"]}).iloc[::-1]
    st.dataframe(tab, hide_index=True, width="stretch", key="fl_list",
                 column_config={k: PCT for k in ("7 T. danach", "30 T. danach", "tiefster Punkt 30 T.")})
    st.caption("Vorsicht: Coin Metrics nimmt immer wieder neue Börsen auf und Börsen schichten Wallets um – das kann "
               "Sprünge erzeugen, die keine echten Käufe/Verkäufe sind. Tageswerte: als Kontext für die Woche gedacht, "
               "nicht als Einstiegszeitpunkt. Ich bin kein Finanzberater.")


def _boden_test(f: pd.DataFrame) -> None:
    st.markdown("##### Streng – wie oft war es wirklich ein Boden?")
    rows = []
    for nm, a, b in (("2018–2021", "2018", "2021"), ("2022–heute", "2022", None), ("alles", "2018", None)):
        s_ = f.loc[a:b] if b else f.loc[a:]
        s_ = s_[s_["near_bot"].notna() & s_["PriceUSD"].rolling(91, center=True).min().notna()]
        e = s_.loc[s_["start_boden"]]
        rows.append({"Zeitraum": nm, "Hinweise": len(e), "nahe 90-T.-Tief": e["near_bot"].mean() if len(e) else np.nan,
                     "normal": s_["near_bot"].mean(), "7 T. höher": (e["f7"].dropna() > 0).mean() if len(e) else np.nan,
                     "30 T. höher": (e["f30"].dropna() > 0).mean() if len(e) else np.nan,
                     "tiefster Punkt 30 T. (Ø)": e["dd30"].mean() if len(e) else np.nan})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", key="fl_boden",
                 column_config={k: PCT for k in ("nahe 90-T.-Tief", "normal", "7 T. höher", "30 T. höher",
                                                 "tiefster Punkt 30 T. (Ø)")})
    st.caption("«Nahe 90-T.-Tief» = das tiefste Tief eines 90-Tage-Fensters liegt höchstens 10 Tage vor oder NACH dem "
               "Hinweis – der Boden kann also auch erst noch kommen. Rund 2× häufiger als zufällig, aber 7 von 10 "
               "Hinweisen sind trotzdem kein Boden. **Tops lassen sich mit Börsenflüssen nicht erkennen** (getestet: "
               "Abfluss- und Zufluss-Spikes lagen nie öfter als normal an Hochs) – darum zeigt der strenge Modus nur Böden.")


def chart(d: pd.DataFrame, mode: str, strict: bool = False) -> go.Figure:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.4, 0.18, 0.24, 0.18])
    fig.add_trace(go.Scatter(x=d.index, y=d["PriceUSD"], name="BTC (USD)", line=dict(color="#e8e8e8", width=1.4)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["SplyExNtv"] / 1e6, name="Exchange Reserve (Mio. BTC)",
                             line=dict(color="#6c5ce7", width=1.6)), row=2, col=1)
    net = d["net"] / 1e3
    fig.add_trace(go.Bar(x=d.index, y=net, name="Delta = Zufluss − Abfluss (Tsd. BTC)",
                         marker_color=np.where(net < 0, GREEN, RED), opacity=0.85), row=3, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["net"].rolling(7).sum() / 1e3, name="Delta 7 T. (Tsd. BTC)",
                             line=dict(color="#fab219", width=1.6)), row=3, col=1)
    z = d["netz"]
    fig.add_trace(go.Bar(x=d.index, y=z, name="Netto-Fluss (z, 365 T.)",
                         marker_color=np.where(z <= ex.Z_OUT, GREEN, np.where(z >= -ex.Z_OUT, RED,
                                                                               np.where(z > 0, "#9e5a5a", "#5a7a6a")))),
                  row=4, col=1)
    fig.add_hline(y=ex.Z_OUT, line=dict(color=GREEN, dash="dash", width=1), row=4, col=1)
    fig.add_hline(y=-ex.Z_OUT, line=dict(color=RED, dash="dash", width=1), row=4, col=1)
    if strict and "start_boden" in d:
        fig.add_hline(y=Z_BODEN, line=dict(color="#26d9b0", dash="dot", width=1.5), row=4, col=1)
        shapes = [dict(type="rect", xref="x", yref="paper", x0=t - pd.Timedelta(days=10), x1=t + pd.Timedelta(days=10),
                       y0=0, y1=1, fillcolor="#26d9b0", opacity=0.22, line_width=0, layer="below")
                  for t in d.index[d["start_boden"]]]
        shapes += [dict(type="line", xref="x", yref="paper", x0=t, x1=t, y0=0, y1=1,
                        line=dict(color="#26d9b0", width=2), layer="below") for t in d.index[d["start_boden"]]]
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Boden-Hinweis (±10 Tage)",
                                 marker=dict(symbol="square", size=11, color="#26d9b0", opacity=0.6)), row=1, col=1)
        fig.update_yaxes(type="log", title_text="BTC", row=1, col=1)
        fig.update_yaxes(title_text="Reserve", row=2, col=1)
        fig.update_yaxes(title_text="Delta", row=3, col=1)
        fig.update_yaxes(title_text="Fluss z", row=4, col=1)
        base_layout(fig, mode, "BTC – Börsenflüsse, streng: Linie = sehr starker Abfluss, Fläche = ±10 Tage "
                    "Boden-Zone", height=820)
        fig.update_layout(bargap=0, shapes=list(fig.layout.shapes) + shapes)
        return fig
    starts = d.index[d["start_out"]]
    shapes = [dict(type="rect", xref="x", yref="paper", x0=t, x1=t + pd.Timedelta(days=ex.HOLD), y0=0, y1=1,
                   fillcolor=GREEN, opacity=0.35, line_width=0, layer="below") for t in starts]
    if "start_in" in d:
        shapes += [dict(type="rect", xref="x", yref="paper", x0=t, x1=t + pd.Timedelta(days=2), y0=0, y1=1,
                        fillcolor=RED, opacity=0.3, line_width=0, layer="below") for t in d.index[d["start_in"]]]
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Abfluss-Spike (Signal, 7 Tage)",
                             marker=dict(symbol="square", size=11, color=GREEN, opacity=0.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Zufluss-Spike (nur Info)",
                             marker=dict(symbol="square", size=11, color=RED, opacity=0.5)), row=1, col=1)
    fig.update_yaxes(type="log", title_text="BTC", row=1, col=1)
    fig.update_yaxes(title_text="Reserve", row=2, col=1)
    fig.update_yaxes(title_text="Delta", row=3, col=1)
    fig.update_yaxes(title_text="Fluss z", row=4, col=1)
    base_layout(fig, mode, "BTC – Börsenflüsse: grün = grosser Abfluss, rot = grosser Zufluss · Delta: rot = mehr hinein, "
                "grün = mehr hinaus", height=820)
    fig.update_layout(bargap=0, barmode="relative", shapes=list(fig.layout.shapes) + shapes)
    return fig
