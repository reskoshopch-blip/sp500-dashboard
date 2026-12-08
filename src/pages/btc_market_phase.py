"""Marktphasen (ML): Kapitulation, bullische Akkumulation, Verteilung an Retail, Trend – mit Zahlen-Prüfung."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.replay import global_replay
from src.components.ui import plot, theme_mode
from src.crypto import market_phase as mp
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")
P3 = st.column_config.NumberColumn(format="%.3f")


@st.cache_data(ttl=12 * 3600, max_entries=1, show_spinner=False)
def _load(day: int, v: int = 1):
    try:
        df, err = mp.fetch()
        d = mp.phases(mp.features(df))
        return d, err, None
    except Exception as exc:  # noqa: BLE001
        return None, {}, str(exc)[:500]


@st.cache_data(ttl=12 * 3600, max_entries=2, show_spinner=False)
def _eval(day: int, d: pd.DataFrame):
    pr = mp.walk_forward(d)
    return mp.evaluate(d), pr, mp.ml_scores(d, pr), mp.ml_weights(d), mp.ml_placebo(pr)


def page() -> None:
    st.title("Marktphasen (ML)")
    st.caption("Ordnet jeden Tag einer Phase zu: Kapitulation · bullische Akkumulation · Verteilung an Retail · "
               "Aufwärtstrend (keine Shorts) · Abwärtstrend (keine Longs). Daten: BTC-Tageskerzen + Hyblock (Wal- "
               "und Retail-CVD, Open Interest, Liquidationen, Margin Lending, Whale vs Retail), ~3 Jahre. Regeln vorher "
               "festgelegt, danach mit Zahlen geprüft. Ein ML-Modell versucht zusätzlich, «BTC in 30 Tagen höher?» "
               "vorherzusagen – es zählt nur, wenn es die einfache 200-Tage-Regel schlägt.")
    day = int(time.time() // 86400)
    with st.spinner("Lade 3 Jahre Tagesdaten von Hyblock … (erstes Laden ~1 Min., danach 12 Std. gespeichert)"):
        full, err, fatal = _load(day)
    if fatal or full is None:
        st.error(f"Daten nicht abrufbar: {fatal}")
        return
    missing = {k: v for k, v in err.items() if not k.startswith("_")}
    if missing:
        with st.expander(f"⚠️ {len(missing)} Datenquelle(n) fehlen – Phasen laufen mit dem Rest", expanded=False):
            st.json(missing)

    rp, cut, fut = global_replay("mp", "⏪ Replay (gleicher Zeitpunkt wie auf den anderen BTC-Seiten)",
                                 step=pd.Timedelta(days=1), step_label="1 Tag", time_step=3600)
    d = full
    if rp and cut is not None:
        d = full[full.index <= cut.tz_localize(None).normalize() - pd.Timedelta(days=1)]
        if len(d) < 250:
            st.warning("Zu wenig Daten vor diesem Zeitpunkt (200-Tage-Schnitt braucht Vorlauf).")
            return
    # Zukunftswerte (f7…f60) dürfen im Replay nicht sichtbar sein → für die Anzeige abschneiden
    cur = mp.current(d)
    if cur:
        name, sign, rule, color, _t = mp.PHASES[cur["key"]]
        r = cur["row"]
        box = st.success if sign > 0 and cur["key"] != "trend_auf" else st.error if sign < 0 else st.info
        extra = f"  \nGleichzeitig erfüllt: {', '.join(cur['also'])}" if cur["also"] else ""
        bits = [f"Abstand 90-T.-Hoch {r['dd90']:+.0%}", f"200-T.-Schnitt {r['ma200_dist']:+.0%}"]
        for k, lab, fmt in (("wz", "Wal-CVD z", "{:+.1f}"), ("rz", "Retail-CVD z", "{:+.1f}"),
                            ("mlr_pct", "Margin Lending Pz.", "{:.0f}")):
            if pd.notna(r.get(k)):
                bits.append(f"{lab} {fmt.format(r[k])}")
        box(f"**{name}** – {rule}  \nseit {cur['since']:%d.%m.%Y} · Stand {cur['t']:%d.%m.%Y} (Tagesschluss)  \n"
            + " · ".join(bits) + extra)

    span = st.radio("Zeitraum", ["6 Monate", "1 Jahr", "Alles"], index=2, horizontal=True, key="mp_span")
    n = {"6 Monate": 182, "1 Jahr": 365, "Alles": len(d)}[span]
    future = full[(full.index > d.index[-1]) & (full.index <= d.index[-1] + pd.Timedelta(days=60))] \
        if rp and fut else None
    plot(chart(d.iloc[-n:], theme_mode(), future), key="mp_chart")
    st.caption("Hintergrund = Phase des Tages (Vorrang: Kapitulation > Akkumulation > Verteilung > Trend). "
               + " · ".join(f"{v[0]}" for v in mp.PHASES.values()))

    ev, pr, sc, wts, plc = _eval(day, full)
    st.markdown("##### 1 · Was passierte danach? (Regeln vorher festgelegt, ~3 Jahre)")
    if ev.empty:
        st.info("Zu wenig Daten für die Auswertung.")
    else:
        show = ev.drop(columns=["key"])
        st.dataframe(show, hide_index=True, width="stretch", key="mp_ev",
                     column_config={**{c: PCT for c in show.columns if "höher" in c or "Ø" in c or "Vorsprung" in c
                                       or "Hälfte" in c}, "p (Placebo)": P3})
        st.caption(f"Gemessen ab dem Schluss des Folgetags. «Vorsprung» = Ø 30 T. in der Phase minus Ø aller Tage. "
                   f"Hälften = derselbe Vorsprung in der 1. und 2. Hälfte der Daten getrennt – beide müssen in die "
                   f"erwartete Richtung zeigen (Kapitulation/Akkumulation/Aufwärtstrend rauf, Verteilung/Abwärtstrend "
                   f"runter). Placebo: Phasen-Tage {mp.N_SHIFT}× kreisförmig verschoben (erhält Trends); ✅ nur bei "
                   f"p < {mp.P_MAX}. Tage überlappen – die Zahl der Episoden ist die ehrlichere Fallzahl.")

    st.markdown("##### 2 · ML-Modell: «BTC in 30 Tagen höher?» (Walk-Forward, nur Vergangenheit)")
    if sc.get("AUC ML") is None:
        st.info(f"Zu wenig Testtage für das ML-Modell ({sc.get('Tage', 0)}).")
    else:
        good = sc["Urteil"].startswith("✅")
        c = st.columns(4)
        c[0].metric("AUC ML (Test)", f"{sc['AUC ML']:.2f}", help="0,5 = Münzwurf · 0,6 = brauchbar")
        c[1].metric("AUC 200-T.-Regel", f"{sc['AUC 200-T.-Abstand']:.2f}")
        c[2].metric("Treffer ML", f"{sc['Treffer ML']:.0%}")
        c[3].metric("Treffer 200-T.-Regel", f"{sc['Treffer 200-T.-Regel']:.0%}")
        (st.success if good else st.warning)(
            f"**{sc['Urteil']}** · AUC 1. Hälfte {sc['AUC 1. Hälfte']:.2f} · 2. Hälfte {sc['AUC 2. Hälfte']:.2f} · "
            f"{sc['Tage']} Testtage")
        if plc:
            st.info(f"🧪 **Placebo-Test (nur Prüfung, ändert das Urteil nicht):** Vorhersagen {mp.N_SHIFT}× zeitlich "
                    f"gegen die Ergebnisse verschoben. Zufall erreicht im Schnitt AUC {plc['Zufall Ø']:.2f}, in 95 % "
                    f"der Fälle höchstens {plc['Zufall 95 %']:.2f}. Echt: {plc['AUC']:.2f} → **p = {plc['p']:.3f}** "
                    + ("– hält (p < 0,01)." if plc["p"] < 0.01 else "– schwach (0,01–0,05)." if plc["p"] < 0.05
                       else "– hält NICHT, 0,63 kann Zufall sein."))
        if not rp:
            p_now = mp.ml_latest(full)
            if p_now is not None:
                st.caption(f"Heute: ML schätzt **{p_now:.0%}** Wahrscheinlichkeit, dass BTC in 30 Tagen höher steht"
                           + ("" if good else " – aber das Modell hat sich im Test nicht bewährt, also nicht darauf "
                                              "verlassen."))
        if len(pr):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=pr.index, y=pr["p"], name="ML: P(höher in 30 T.)",
                                     line=dict(color="#5b8def", width=1.4)))
            fig.add_hline(y=0.5, line=dict(color="#888", dash="dot"))
            base_layout(fig, theme_mode(), "ML-Wahrscheinlichkeit (aus der Stichprobe, Walk-Forward)", height=260)
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            plot(fig, key="mp_ml")
        if len(wts):
            with st.expander("Welche Merkmale nutzt das Modell? (Gewichte, standardisiert)"):
                st.dataframe(wts, hide_index=True, width="stretch", key="mp_w",
                             column_config={"Gewicht": st.column_config.NumberColumn(format="%+.2f")})

    st.markdown("##### 3 · Alle Phasen-Abschnitte")
    et = mp.episodes_table(d)
    if len(et):
        et = et[et["key"] != "neutral"]
        if rp:
            et = et.assign(**{"30 T. nach Start": np.where(
                et["von"] + pd.Timedelta(days=31) <= d.index[-1], et["30 T. nach Start"], np.nan)})
        show = et.drop(columns=["key"]).assign(von=et["von"].dt.strftime("%d.%m.%y"),
                                               bis=et["bis"].dt.strftime("%d.%m.%y"))
        st.dataframe(show.iloc[::-1], hide_index=True, width="stretch", key="mp_et",
                     column_config={"In der Phase": PCT, "30 T. nach Start": PCT,
                                    "BTC Start": st.column_config.NumberColumn(format="%.0f"),
                                    "BTC Ende": st.column_config.NumberColumn(format="%.0f")})

    _setup_section(full)

    with st.expander("Regeln (fest, vorher definiert)"):
        for k in mp.ORDER:
            name, _s, rule, _c, txt = mp.PHASES[k]
            st.markdown(f"**{name}** – {txt}  \n→ {rule}")
        st.markdown("z-Werte rollend über 365 Tage. Fehlt eine Datenquelle, gilt die betroffene Bedingung als nicht "
                    "erfüllt. Margin Lending stammt von OKX (Hyblock), CVD von Binance-Perp.")
        if err.get("_mlr_quelle"):
            st.caption(f"Margin Lending Quelle: {err['_mlr_quelle']}")
    st.caption("Ich bin kein Finanzberater – statistische Auswertung, keine Empfehlung.")


@st.cache_data(ttl=6 * 3600, max_entries=1, show_spinner=False)
def _setup_raw(bucket: int, v: int = 1):
    from src.crypto import phase_setup as pz
    df, info = pz.fetch(730)
    if any("429" in str(x) for x in info.values()):
        raise RuntimeError(f"Hyblock-Anfragelimit (429) – unvollständig, nicht gespeichert: {info}")
    return df, info


def _setup_section(full: pd.DataFrame) -> None:
    """Akkumulations-Muster (1h) nur in der Phase «Bullische Akkumulation» – Test mit Einzeltrades."""
    from src.crypto import phase_setup as pz
    st.markdown("##### 4 · Setup in der Phase: Akkumulation + Orderflow (1h)")
    st.caption("Dein Muster im Stundenchart – Kurs 12 h ≤ −0,5 %, Wale (Top Trader Positions) 12 h ≥ +1,5, Bid/Ask Spot "
               "0–2 % im 6-h-Schnitt ≥ +0,1 – aber NUR, wenn die Tages-Marktphase vom Vortag «Bullische Akkumulation» "
               "ist. Regeln vorher festgelegt. Ohne Phasen-Filter war das Muster im Vortest ein Münzwurf (~50 %).")
    if not st.toggle("Laden (1h-Daten, 2 Jahre – ca. 1 Min.)", key="mp_setup_on"):
        return
    with st.spinner("Lade 1h-Kerzen, Top-Trader-Positions und Orderbuch …"):
        try:
            df, info = _setup_raw(int(time.time() // (6 * 3600)))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Nicht ladbar: {str(exc)[:300]}")
            if st.button("🔄 Neu laden", key="mp_setup_reload"):
                st.rerun()
            return
    miss = [c for c in ("pos", "ba_ratio") if c not in df or df[c].notna().sum() < 200]
    if miss:
        st.warning(f"Fehlende Daten: {', '.join(miss)}")
        with st.expander("Details (für Claude)"):
            st.json(info)
        return
    d = pz.build(df, full["phase"].dropna())
    n_days = int(full["phase"].eq("akkumulation").sum())
    st.caption(f"Tage in der Phase Akkumulation (ganzer Zeitraum): {n_days} · Muster-Stunden gesamt: "
               f"{int(d['sig_muster'].sum())} · davon in Akkumulation: {int(d['sig_akku'].sum())}")
    now = d.iloc[-6:]
    if now["sig_akku"].any():
        st.success("**🟢 Setup aktiv:** Akkumulations-Phase + Muster in den letzten 6 Stunden.")
    elif now["sig_muster"].any():
        st.info(f"Muster aktiv, aber Phase vom Vortag ist «{d['phase_prev'].iloc[-1]}» – kein Setup.")
    tab = pz.stats(d)
    if not tab.empty:
        st.dataframe(tab.drop(columns=["key"]), hide_index=True, width="stretch", key="mp_setup_tab",
                     column_config={"Treffer": PCT, "Ø netto": PCT, "Ø Zufall": PCT,
                                    "p vs. Zufall": P3, "Profit Factor": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Einzeltrades: Einstieg nächste 1h-Kerze, feste Haltedauer, eine Position, Kosten wie im Audit. "
                   "«Ø Zufall» = gleich viele Longs zu zufälligen Stunden.")
    tr = pz.trades(d, "akku", 72)
    if len(tr):
        with st.expander(f"Einzeltrades «Muster + Akkumulation», 3 Tage ({len(tr)})"):
            z = lambda s_: pd.to_datetime(s_, utc=True).dt.tz_convert("Europe/Zurich").dt.strftime("%d.%m.%y %H:%M")  # noqa: E731
            st.dataframe(tr.assign(**{c: z(tr[c]) for c in ("Signal", "Einstieg", "Ausstieg")}).iloc[::-1],
                         hide_index=True, width="stretch", key="mp_setup_tr",
                         column_config={"brutto": PCT, "netto": PCT})


def chart(d: pd.DataFrame, mode: str, future: pd.DataFrame | None = None) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.6, 0.2, 0.2])
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], name="BTC", line=dict(color="#e8e8e8", width=1.4)),
                  row=1, col=1)
    if future is not None and len(future):
        fig.add_trace(go.Scatter(x=future.index, y=future["close"], name="danach",
                                 line=dict(color="#fab219", width=1.4, dash="dot")), row=1, col=1)
    for col, nm, c in (("wz", "Wal-CVD 14 T. (z)", "#3ec43e"), ("rz", "Retail-CVD 14 T. (z)", "#ff5a1f")):
        if d[col].notna().any():
            fig.add_trace(go.Scatter(x=d.index, y=d[col], name=nm, line=dict(color=c, width=1.2)), row=2, col=1)
    fig.add_hline(y=0, line=dict(color="#888", width=1), row=2, col=1)
    if d["mlr_pct"].notna().any():
        fig.add_trace(go.Bar(x=d.index, y=d["mlr_pct"], name="Margin Lending Pz.",
                             marker_color=np.where(d["mlr_pct"] < 10, "#1baf7a",
                                                   np.where(d["mlr_pct"] > 90, "#e34948", "#4a6a8a"))), row=3, col=1)
    shapes = []
    ph = d["phase"]
    grp = (ph != ph.shift()).cumsum()
    for _, g in d.groupby(grp):
        k = g["phase"].iloc[0]
        if k is None or k == "neutral" or (isinstance(k, float) and np.isnan(k)):
            continue
        shapes.append(dict(type="rect", xref="x", yref="paper", x0=g.index[0],
                           x1=g.index[-1] + pd.Timedelta(days=1), y0=0, y1=1, fillcolor=mp.PHASES[k][3],
                           opacity=0.38 if k in ("kapitulation", "akkumulation", "verteilung") else 0.12,
                           line_width=0, layer="below"))
    if future is not None and len(future):
        shapes.append(dict(type="line", xref="x", yref="paper", x0=d.index[-1], x1=d.index[-1], y0=0, y1=1,
                           line=dict(color="#fab219", width=2, dash="dash")))
    fig.update_yaxes(type="log", row=1, col=1)
    base_layout(fig, mode, "BTC täglich – Hintergrund = Marktphase", height=720)
    fig.update_layout(bargap=0, shapes=shapes)
    return fig
