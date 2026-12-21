"""Strasse-von-Hormus-Tracker: Nachrichtenlage, Öl-Volatilität, Brent-Prämie, Tanker und Gold als Spannungs-Score."""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.config import get_settings
from src.visualization.charts import PALETTE, STATUS, base_layout

ICON = {"kritisch": "🔴", "angespannt": "🟠", "erhöht": "🟡", "ruhig": "🟢", "unbekannt": "⚪"}


def _g():
    return get_settings().data_dir / "geo"


@st.cache_data(show_spinner=False)
def load(version: float, data_dir: str) -> pd.DataFrame:
    d = pd.read_parquet(_g() / "hormuz_daily.parquet")
    d["d"] = pd.to_datetime(d["d"])
    return d.set_index("d")


@st.cache_data(ttl=20 * 60, max_entries=2, show_spinner=False)
def _incidents(bucket: int):
    from src.geo import incidents as inc
    return inc.fetch("7d", 100)


def _ticker() -> None:
    import time as _t

    from src.geo import incidents as inc
    st.markdown("##### 🚨 Vorfälle: Tanker, Huthi, Beschlagnahmungen (live, letzte 7 Tage)")
    try:
        df = _incidents(int(_t.time() // (20 * 60)))
    except Exception as exc:  # noqa: BLE001
        st.warning("Nachrichten gerade nicht abrufbar (GDELT drosselt manchmal) – in ein paar Minuten neu laden.")
        with st.expander("Details (für Claude)"):
            st.code(str(exc)[:500])
        return
    if df.empty:
        st.caption("Keine passenden Meldungen in den letzten 7 Tagen.")
        return
    s = inc.summary(df, 24)
    c = st.columns(4)
    c[0].metric("Angriffs-Meldungen 24 h", s["angriffe"])
    c[1].metric("Beschlagnahmungen 24 h", s["beschlagnahmt"])
    c[2].metric("Huthi-Meldungen 24 h", s["huthi"])
    la = s.get("letzter_angriff")
    c[3].metric("Letzte Angriffs-Meldung", f"{la.tz_convert('Europe/Zurich'):%d.%m. %H:%M}" if pd.notna(la) else "–")
    cats = [x for x, _ in inc.CATS] + ["⚪ Sonstiges"]
    f = st.columns([3, 1, 1])
    sel = f[0].multiselect("Art", cats, default=cats[:3], key="hz_inc_cat")
    huthi = f[1].toggle("Nur Huthi", key="hz_inc_huthi")
    span = f[2].selectbox("Zeitraum", ["24 Std.", "3 Tage", "7 Tage"], index=1, key="hz_inc_span")
    hrs = {"24 Std.": 24, "3 Tage": 72, "7 Tage": 168}[span]
    v = df[df["kategorie"].isin(sel) & (df["zeit"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hrs))]
    if huthi:
        v = v[v["huthi"]]
    if v.empty:
        st.caption("Keine Meldungen für diese Auswahl.")
    for _, r in v.head(25).iterrows():
        when = f"{r['zeit'].tz_convert('Europe/Zurich'):%d.%m. %H:%M}" if pd.notna(r["zeit"]) else ""
        st.markdown(f"{r['kategorie'].split(' ')[0]} [{r['titel'][:140]}]({r['url']})  \n"
                    f"<small>{r['kategorie']}{' · Huthi' if r['huthi'] else ''} · {r['quelle']} · {when}</small>",
                    unsafe_allow_html=True)
    st.caption("Medienberichte (GDELT, alle 20 Min. neu), automatisch nach Stichwörtern im Titel eingeordnet – "
               "können doppelt, ungenau oder alt sein. Offizielle Warnungen für die Schifffahrt: "
               f"[UKMTO]({inc.UKMTO}).")


def page() -> None:
    st.title("Strasse von Hormus")
    st.caption("Rund ein Fünftel des weltweiten Öls fährt durch die Meerenge zwischen Iran und Oman. Der Tracker "
               "misst die Lage über Nachrichten (GDELT), Öl-Volatilität, Brent-Prämie, Tanker-Aktien und Gold.")
    _ticker()
    st.divider()
    j = _g() / "hormuz.json"
    if not j.exists():
        st.info("Noch keine Daten. Auf dem PC `hormus.bat` ausführen (danach alle 30 Min. mit `pizza.bat`).")
        return
    m = json.loads(j.read_text(encoding="utf-8"))
    upd = pd.Timestamp(m["updated_at"]).tz_convert("Europe/Zurich")
    lvl = m["level"]
    box = {"kritisch": st.error, "angespannt": st.warning, "erhöht": st.warning}.get(lvl, st.success)
    box(f"**{ICON.get(lvl, '')} Lage: {lvl}** – Hormus-Score {m['score']:.0f} / 100  \n"
        f"Stand {m['date']} · aktualisiert {upd:%d.%m. %H:%M}")
    c = st.columns(4)
    c[0].metric("Hormus-Score", f"{m['score']:.0f}", lvl, delta_color="off",
                help="Schnitt der Bausteine (je Perzentil ihrer Historie, Nachrichten doppelt gewichtet). "
                     "< 40 ruhig, 40–65 erhöht, 65–80 angespannt, ≥ 80 kritisch.")
    c[1].metric("Brent", f"{m['brent']:.2f} $", f"{m['brent_5d']:+.1%} in 5 Tagen", delta_color="inverse")
    c[2].metric("Öl-Volatilität (OVX)", f"{m['ovx']:.1f}" if m.get("ovx") else "–")
    c[3].metric("Artikel/Tag (7T-Schnitt)", f"{m['news7']:.0f}" if m.get("news7") else "–",
                help="GDELT: weltweite Online-Artikel, die die Strasse von Hormus erwähnen.")
    if m.get("errors"):
        st.caption("Nicht abrufbar: " + ", ".join(m["errors"]))

    left, right = st.columns([2, 3])
    with left:
        st.markdown("##### Bausteine (0 = ruhig, 100 = Extrem)")
        comp = pd.Series(m["components"]).sort_values()
        fig = go.Figure(go.Bar(x=comp.values, y=comp.index, orientation="h",
                               marker=dict(color=[STATUS["NA"] if v >= 80 else STATUS["teilweise"] if v >= 60
                                                  else STATUS["ok"] for v in comp.values], cornerradius=4),
                               text=[f"{v:.0f}" for v in comp.values], textposition="outside",
                               hovertemplate="%{y}: %{x:.0f}<extra></extra>"))
        fig.update_xaxes(range=[0, 110])
        plot(base_layout(fig, theme_mode(), "", height=320), "hz_comp")
    with right:
        st.markdown("##### Neueste Schlagzeilen (letzte 3 Tage)")
        heads = m.get("headlines") or []
        if not heads:
            st.caption("Keine Schlagzeilen abrufbar.")
        for h in heads[:10]:
            t = pd.to_datetime(h.get("zeit"), format="%Y%m%dT%H%M%SZ", errors="coerce")
            when = f"{t:%d.%m. %H:%M}" if pd.notna(t) else ""
            st.markdown(f"- [{h['titel'][:120]}]({h['url']})  \n  <small>{h['quelle']} · {when}</small>",
                        unsafe_allow_html=True)

    d = load((_g() / "hormuz_daily.parquet").stat().st_mtime, str(get_settings().data_dir))
    span = st.radio("Zeitraum", ["3 Monate", "1 Jahr", "5 Jahre"], index=1, horizontal=True, key="hz_span")
    days = {"3 Monate": 92, "1 Jahr": 365, "5 Jahre": 1826}[span]
    plot(chart(d[d.index >= d.index.max() - pd.Timedelta(days=days)], theme_mode()), "hz_chart")
    with st.expander("Wie zuverlässig ist das?"):
        st.markdown(
            "- Marktdaten (OVX, Brent, Tanker, Gold) reichen bis 2012 zurück; die Nachrichtenmenge liefert GDELT nur "
            "für 3 Monate – der Verlauf wächst ab jetzt mit jedem Lauf.\n"
            "- Der Score zeigt **Spannung**, nicht ob tatsächlich Schiffe blockiert sind. Echte Schiffsverfolgung (AIS) "
            "ist nicht frei verfügbar.\n"
            "- Öl- und Gold-Ausschläge können auch andere Gründe haben (OPEC, Konjunktur). Erst wenn Nachrichten **und** "
            "Märkte gleichzeitig anschlagen, ist es ein klares Signal.\n"
            "- Zusammen mit dem Pizza-Index (Militär) und dem Rohstoff-Inflationsdruck lesen.")


def chart(d: pd.DataFrame, mode: str) -> go.Figure:
    p = PALETTE[mode]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=d.index, y=d["score"], name="Hormus-Score", line=dict(color=p["series"][2], width=1.6),
                             hovertemplate="%{x|%d.%m.%Y}: %{y:.0f}<extra></extra>"), row=1, col=1)
    for y, col in ((80, STATUS["NA"]), (65, STATUS["teilweise"]), (40, STATUS["ok"])):
        fig.add_hline(y=y, line=dict(color=col, dash="dot", width=1), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["BZ=F"], name="Brent ($)", line=dict(color=p["text"], width=1.2),
                             hovertemplate="%{y:.2f} $<extra>Brent</extra>"), row=2, col=1)
    fig.update_yaxes(title_text="Score", range=[0, 100], row=1, col=1)
    fig.update_yaxes(title_text="Brent $", row=2, col=1)
    fig = base_layout(fig, mode, "Hormus-Score und Brent", height=480)
    fig.update_layout(legend=dict(orientation="h", y=-0.12))
    return fig
