"""Signal-Zentrale – zählt, wie viele Modelle gerade bullish sind; dieselbe Rechnung schickt den Telegram-Alarm."""
from __future__ import annotations

import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.components.ui import plot, theme_mode
from src.crypto import signal_hub as sh
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")
RAW = "https://raw.githubusercontent.com/reskoshopch-blip/sp500-dashboard/data/"


@st.cache_data(ttl=600, max_entries=2, show_spinner=False)
def _published(bucket: int):
    """Vorgerechnete Daten aus dem stündlichen GitHub-Lauf (Branch «data») → lädt in Sekunden."""
    import io
    import json

    import httpx
    parts, meta = [], {}
    try:
        with httpx.Client(timeout=20, follow_redirects=True) as c:
            for name in ("365", "live"):
                r = c.get(f"{RAW}signal_hub_{name}.parquet")
                if r.status_code == 200:
                    parts.append(pd.read_parquet(io.BytesIO(r.content)))
                    m = c.get(f"{RAW}meta_{name}.json")
                    meta[name] = json.loads(m.text) if m.status_code == 200 else {}
    except Exception:  # noqa: BLE001
        return None, {}
    if not parts:
        return None, {}
    d = pd.concat(parts)
    d = d[~d.index.duplicated(keep="last")].sort_index()     # stündliche Werte ersetzen ältere
    return d, meta


@st.cache_data(ttl=3 * 3600, max_entries=2, show_spinner=False)
def _cached(days: int, bucket: int, v: int = 1):
    d, info = sh.collect(days)
    if any("429" in str(x) for x in info.values()):
        raise RuntimeError(f"Hyblock-Anfragelimit (429) – unvollständig, nicht gespeichert: {info}")
    return d, info


def page() -> None:
    st.title("Signal-Zentrale")
    st.caption(f"Zählt jede Stunde, wie viele von {len(sh.VOTES)} Modellen bullish sind. Ab {sh.ALARM_MIN} kommt eine "
               "Telegram-Nachricht (stündlich über GitHub Actions, gleiche Rechnung wie hier). Regel vorher "
               "festgelegt, jede Stimme 1 Punkt, nichts angepasst. Das Modell sagt «Zone», deine TA den Einstieg.")
    days = st.radio("Testzeitraum", [180, 365], index=0, horizontal=True, key="sh_days",
                    format_func=lambda x: {180: "6 Monate", 365: "1 Jahr"}[x])
    live = st.toggle("Live neu rechnen (langsam, 2–4 Min.)", value=False, key="sh_live",
                     help="Normal lädt die Seite die Daten, die GitHub jede Stunde vorrechnet – in Sekunden.")
    pub, meta = (None, {}) if live else _published(int(time.time() // 600))
    if pub is not None:
        d = pub[pub.index >= pub.index[-1] - pd.Timedelta(days=days)]
        info = {k: v for m in meta.values() for k, v in (m.get("info") or {}).items()}
        up = {k: pd.Timestamp(v["updated"]).tz_convert("Europe/Zurich") for k, v in meta.items() if v.get("updated")}
        st.caption("Daten von GitHub, vorgerechnet: " + " · ".join(
            f"{'1 Jahr' if k == '365' else 'stündlich'} {t:%d.%m. %H:%M}" for k, t in up.items()))
        if "365" not in meta and days > 120:
            st.info("Die Jahres-Daten werden täglich um 05:37 gerechnet – bis dahin nur die letzten 120 Tage.")
        _body(d, info)
        return
    if not live:
        st.info("Noch keine vorgerechneten Daten (GitHub-Lauf noch nicht eingerichtet) – rechne live.")
    with st.spinner("Lade alle Modelle (1h, 4h, 15m, Tag) … erstes Laden 2–4 Min."):
        try:
            d, info = _cached(days, int(time.time() // (3 * 3600)))
        except Exception as exc:  # noqa: BLE001
            st.error("Daten nicht vollständig abrufbar." + (" Hyblock-Anfragelimit: 1–2 Min. warten, dann neu laden."
                                                            if "429" in str(exc) else ""))
            with st.expander("Details (für Claude)"):
                st.code(str(exc)[:2000])
            if st.button("🔄 Neu laden", key="sh_reload"):
                st.rerun()
            return
    _body(d, info)


def _body(d: pd.DataFrame, info: dict) -> None:
    if info:
        with st.expander("⚠️ Hinweise beim Laden"):
            st.json(info)

    s = sh.latest(d)
    c = st.columns(3)
    c[0].metric("Bullish", f"{s['bull']} / {len(sh.VOTES)}")
    c[1].metric("Bearish (Info)", f"{s['bear']} / {len(sh.BEAR)}")
    c[2].metric("Stand", f"{(s['t'] + pd.Timedelta(hours=1)).tz_convert('Europe/Zurich'):%d.%m. %H:%M}")
    if s["bull"] >= sh.ALARM_MIN:
        st.success(f"**🟢 Alarm aktiv – {s['bull']} Modelle bullish:** " + " · ".join(s["on"]))
    else:
        st.info("Kein Alarm. Bullish gerade: " + (" · ".join(s["on"]) if s["on"] else "keins"))
    if s["bear_on"]:
        st.caption("Dagegen: " + " · ".join(s["bear_on"]))

    span = st.radio("Chart", ["14 Tage", "30 Tage", "90 Tage", "Alles"], index=1, horizontal=True, key="sh_span")
    n = {"14 Tage": 14, "30 Tage": 30, "90 Tage": 90, "Alles": 10_000}[span] * 24
    plot(chart(d.iloc[-n:], theme_mode()), key="sh_chart")

    st.markdown("##### Jetzt: welches Modell sagt was?")
    st.dataframe(sh.vote_stats(d), hide_index=True, width="stretch", key="sh_votes",
                 column_config={"Treffer (3 T.)": PCT, "Ø netto (3 T.)": PCT, "Anteil Zeit aktiv": PCT})

    st.markdown("##### Test: was passierte nach dem Alarm? (Long, mit Kosten)")
    tab = sh.stats(d)
    if not tab.empty:
        st.dataframe(tab, hide_index=True, width="stretch", key="sh_stats",
                     column_config={k: PCT for k in ("Treffer", "Ø netto", "Ø Zufall", "1. Hälfte Ø", "2. Hälfte Ø",
                                                     "Max. Drawdown")}
                     | {"p vs. Zufall": st.column_config.NumberColumn(format="%.3f"),
                        "Profit Factor": st.column_config.NumberColumn(format="%.2f")})
        st.caption(f"Festgelegt ist nur «≥ {sh.ALARM_MIN}» – die anderen Zeilen sind Info, nicht zum Aussuchen. "
                   "Einstieg Eröffnung der nächsten Stunde, neue Episode frühestens 24 Std. nach der letzten. "
                   "Kosten 0,05 % Gebühr + 0,02 % Slippage je Seite. Die Modelle überlappen (z. B. Konsens und "
                   "Kapitulation) – 3 Stimmen sind darum nicht 3 unabhängige Beweise.")
    tr = sh.trades(d)
    if len(tr):
        z = lambda s_: pd.to_datetime(s_, utc=True).dt.tz_convert("Europe/Zurich").dt.strftime("%d.%m.%y %H:%M")  # noqa: E731
        st.dataframe(tr.assign(**{c_: z(tr[c_]) for c_ in ("Signal", "Einstieg", "Ausstieg")}).iloc[::-1],
                     hide_index=True, width="stretch", key="sh_trades", column_config={"brutto": PCT, "netto": PCT})

    with st.expander("📲 Telegram einrichten (einmalig, 5 Min.)"):
        st.markdown(
            "1. In Telegram **@BotFather** öffnen → `/newbot` → Namen wählen → du bekommst einen **Token**.\n"
            "2. Deinem neuen Bot eine Nachricht schicken (z. B. «hallo»).\n"
            "3. Im Browser `https://api.telegram.org/bot<TOKEN>/getUpdates` öffnen → bei `\"chat\":{\"id\":…}` "
            "steht deine **Chat-ID**.\n"
            "4. GitHub → Repo **sp500-dashboard** → Settings → Secrets and variables → Actions → *New repository "
            "secret*, drei Einträge: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `HYBLOCK_API_KEY` (derselbe wie in "
            "Streamlit).\n"
            "5. GitHub → Actions → **Signal-Alarm (Telegram)** → *Run workflow* mit Haken «Nur Testnachricht». "
            "Kommt die Nachricht an, läuft der Alarm ab jetzt jede Stunde.\n\n"
            "Token und Schlüssel nie in den Chat oder in den Code kopieren – nur in die GitHub-Secrets.")
    with st.expander("Regeln (fest, vorher definiert)"):
        for name in sh.VOTES.values():
            st.markdown(f"- {name}")
        st.caption("Konsens 1h hier ohne das Tagesmodell «Boden & Top» (dessen Daten kommen vom PC und fehlen im "
                   "stündlichen Cloud-Lauf) – so rechnen Seite und Telegram-Alarm exakt gleich.")
    st.caption("Ich bin kein Finanzberater – statistische Auswertung, keine Empfehlung.")


def chart(d: pd.DataFrame, mode: str) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.7, 0.3])
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="BTC 1h", increasing_line_color="#1baf7a", decreasing_line_color="#e34948"),
                  row=1, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["bull"], name="bullish", marker_color="#1baf7a"), row=2, col=1)
    fig.add_trace(go.Bar(x=d.index, y=-d["bear"], name="bearish", marker_color="#e34948"), row=2, col=1)
    fig.add_hline(y=sh.ALARM_MIN, line=dict(color="#888", dash="dot", width=1), row=2, col=1)
    shapes = []
    m = d["alarm"]
    grp = (m != m.shift()).cumsum()
    for _, g in d[m].groupby(grp[m]):
        shapes.append(dict(type="rect", xref="x", yref="paper", x0=g.index[0], x1=g.index[-1] + pd.Timedelta(hours=1),
                           y0=0.32, y1=1, fillcolor="#1baf7a", opacity=0.18, line_width=0, layer="below"))
    base_layout(fig, mode, f"BTC 1h – grün = Alarm (≥ {sh.ALARM_MIN} Modelle bullish)", height=620)
    fig.update_layout(xaxis_rangeslider_visible=False, bargap=0, barmode="relative", shapes=shapes)
    return fig
