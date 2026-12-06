"""BTC Regime-Lab: aktuelles Marktregime + welche Tools in genau diesem Regime getestet funktionieren."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.components.ui import plot, theme_mode
from src.config import get_settings
from src.crypto import regime_lab as rl
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")
ICON = {"Akkumulation": "🟦", "Verteilung": "🟧", "Aufwärtstrend": "🟩", "Abwärtstrend": "🟥"}
EXPLAIN = {
    "Akkumulation": "Seitwärts unter dem 200-Tage-Schnitt – nach einem Fall wird eine Range gebaut.",
    "Verteilung": "Seitwärts über dem 200-Tage-Schnitt – oben wird eine Range gebaut.",
    "Aufwärtstrend": "Kein Seitwärts, Kurs über dem 200-Tage-Schnitt.",
    "Abwärtstrend": "Kein Seitwärts, Kurs unter dem 200-Tage-Schnitt.",
}


@st.cache_data(ttl=6 * 3600, max_entries=2, show_spinner=False)
def _data(bucket: int, bt_mtime: float):
    bt = pd.read_parquet(get_settings().data_dir / "geo" / "btc_boden_top.parquet").set_index("d")
    cm, src = None, "ohne Börsenflüsse"
    try:
        from src.pages.btc_flows import _load
        cm, src, err = _load(bucket)
        if err:
            cm, src = None, f"ohne Börsenflüsse ({err[:60]})"
    except Exception as exc:  # noqa: BLE001
        src = f"ohne Börsenflüsse ({str(exc)[:60]})"
    d = rl.build(bt, cm).loc["2018":]
    return d, rl.matrix(d), src


def page() -> None:
    st.title("BTC Regime-Lab")
    st.caption("Nicht jedes Tool funktioniert immer. Hier wird zuerst das Marktregime bestimmt und dann jedes getestete "
               "Tool getrennt pro Regime geprüft – gegen die normale Entwicklung IM GLEICHEN Regime und getrennt in "
               "zwei Hälften (2018–21 / 2022–heute). «✅ funktioniert» nur, wenn es in beiden Hälften besser war.")
    p = get_settings().data_dir / "geo" / "btc_boden_top.parquet"
    if not p.exists():
        st.info("Boden-&-Top-Tabelle fehlt (auf dem PC `btc_boden.bat` laufen lassen).")
        return
    with st.spinner("Rechne Regime und Tools …"):
        d, m, src = _data(int(time.time() // (6 * 3600)), p.stat().st_mtime)
    nw = rl.now(d)
    rg = nw["regime"]
    st.caption(f"Tagesdaten bis {nw['t']:%d.%m.%Y} · Fear & Greed, Funding, Spot-CVD (Boden-&-Top-Tabelle) · "
               f"Börsenflüsse: {src}")

    c = st.columns([1, 2])
    c[0].metric("Aktuelles Regime", f"{ICON.get(rg, '')} {rg}", f"seit {nw['since']:%d.%m.%Y}", delta_color="off")
    c[1].info(EXPLAIN.get(rg, ""))

    here = m[m["Regime"].eq(rg)]
    good = here[here["Urteil"].str.startswith("✅")]
    st.markdown(f"##### Was im Regime «{rg}» funktioniert")
    if good.empty:
        st.warning(f"In «{rg}» hat **kein** Tool in beiden Hälften einen Vorteil gezeigt (oder es gibt zu wenig Fälle). "
                   "Heisst: In diesem Regime keinem Signal blind vertrauen – nur Struktur/TA und kleine Positionen.")
    for _, r in good.iterrows():
        act = nw["active"].get(r["key"], False)
        (st.success if act else st.info)(
            f"{'🔔 **AKTIV** – ' if act else ''}**{r['Signal']}** ({r['Richtung']}, {r['Horizont']}): "
            f"{r['Fälle']} Fälle · Treffer {r['Treffer']:.0%} statt {r['Treffer normal']:.0%} normal")
    allok = m[m["Regime"].eq("alle") & m["Urteil"].str.startswith("✅")]
    if len(allok):
        st.caption("Unabhängig vom Regime funktioniert: " + " · ".join(
            f"{r['Signal']} ({r['Treffer']:.0%} statt {r['Treffer normal']:.0%}, {r['Fälle']} Fälle)"
            for _, r in allok.iterrows()))
    act = [rl.SIGNALS[k][0] for k, v in nw["active"].items() if v]
    st.caption("Gerade aktiv (letzte 10 Tage): " + (" · ".join(act) if act else "keins"))

    plot(chart(d, theme_mode()), key="rl_chart")

    st.markdown("##### Wie verhält sich BTC normal in jedem Regime? (30 Tage danach)")
    base = []
    for r_ in rl.REGIMES:
        x = d.loc[d["regime"].eq(r_), "f30"].dropna()
        base.append({"Regime": f"{ICON[r_]} {r_}", "Tage": len(x), "30 T. höher": (x > 0).mean(),
                     "Ø 30 T.": x.mean(), "Median 30 T.": x.median()})
    st.dataframe(pd.DataFrame(base), hide_index=True, width="stretch", key="rl_base",
                 column_config={k: PCT for k in ("30 T. höher", "Ø 30 T.", "Median 30 T.")})

    st.markdown("##### Alle Tools × alle Regime")
    sel = st.multiselect("Regime", ["alle", *rl.REGIMES], default=[rg, "alle"], key="rl_sel")
    only = st.toggle("Nur ✅ funktioniert", value=False, key="rl_only")
    t = m[m["Regime"].isin(sel)] if sel else m
    if only:
        t = t[t["Urteil"].str.startswith("✅")]
    st.dataframe(t.drop(columns=["key"]), hide_index=True, width="stretch", key="rl_matrix",
                 column_config={k: PCT for k in ("Treffer", "Treffer normal", "Ø in Richtung", "Ø normal",
                                                 "Vorteil 2018–21", "Vorteil 2022–heute")})
    st.caption("Short-Signale: Treffer = Kurs danach tiefer; «Ø in Richtung» ist bei Short umgedreht (positiv = Short "
               "verdient). «Vorteil» = Ø in Richtung minus normal im gleichen Regime. Episoden: neues Signal erst nach "
               "10 Tagen Pause, Einstieg am Folgetag, ohne Kosten.")
    with st.expander("Was die Tabelle bisher zeigt (Stand Test 12/2026)"):
        st.markdown(
            "- **Pro Regime gibt es meist unter 8 Fälle** → die meisten Felder sind «zu wenig Fälle». Das ist die "
            "ehrliche Grenze von Tagesdaten seit 2018.\n"
            "- **«Kurs fällt, Käufer kaufen» (Spot-CVD) funktioniert im Aufwärtstrend** (Dip-Kauf im Trend), im "
            "Abwärtstrend und in der Akkumulation nicht.\n"
            "- **Gier-/Funding-Shorts versagen im Aufwärtstrend**: hohe Gier und hohes Funding laufen im Trend weiter.\n"
            "- **Fear & Greed < 20 + negatives Funding**: pro *Episode* gezählt nur 50 % (früher 71 %, weil Tage "
            "statt Episoden gezählt wurden – viele Tage gehörten zum gleichen Ereignis).\n"
            "- Regel-Schwellen (45 Tage, 25 %, 200-T.-Schnitt) wurden VOR dem Test festgelegt, nicht optimiert.")
    st.caption("Ich bin kein Finanzberater – statistische Auswertung, keine Empfehlung.")


def chart(d: pd.DataFrame, mode: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], name="BTC", line=dict(color="#e8e8e8", width=1.3)))
    fig.add_trace(go.Scatter(x=d.index, y=d["close"].rolling(200, min_periods=150).mean(), name="200-T.-Schnitt",
                             line=dict(color="#888", width=1, dash="dot")))
    r = d["regime"]
    grp = (r != r.shift()).cumsum()
    shapes = []
    for _, g in d.groupby(grp):
        name = g["regime"].iloc[0]
        if not name:
            continue
        shapes.append(dict(type="rect", xref="x", yref="paper", x0=g.index[0], x1=g.index[-1] + pd.Timedelta(days=1),
                           y0=0, y1=1, fillcolor=rl.REGIME_COLOR[name], opacity=0.16, line_width=0, layer="below"))
    for name in rl.REGIMES:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name,
                                 marker=dict(symbol="square", size=11, color=rl.REGIME_COLOR[name], opacity=0.6)))
    fig.update_yaxes(type="log")
    base_layout(fig, mode, "BTC – Marktregime (Hintergrund)", height=460)
    fig.update_layout(shapes=shapes)
    return fig


__all__ = ["page", "np"]
