"""BTC Boden- & Top-Finder: Fear & Greed, Funding, Whale Position Dominance und Spot-CVD als Ampel + Backtest."""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.cloud.pull import is_cloud
from src.components.ui import plot, theme_mode
from src.config import get_settings
from src.crypto.boden_top import FG_HIGH, FG_LOW, HYBLOCK_REF, WPD_LOW, episodes
from src.visualization.charts import PALETTE, STATUS, base_layout

PCT = st.column_config.NumberColumn(format="percent")
GREEN, RED = STATUS["ok"], STATUS["NA"]


def _gdir():
    return get_settings().data_dir / "geo"


@st.cache_data(show_spinner=False)
def load(version: float, data_dir: str) -> pd.DataFrame:
    d = pd.read_parquet(_gdir() / "btc_boden_top.parquet")
    d["d"] = pd.to_datetime(d["d"])
    return d.set_index("d")


def page() -> None:
    st.title("BTC Boden- & Top-Finder")
    st.caption("Aus den Hyblock-Tests: extreme Angst plus negatives Funding oder bärisch positionierte Kleinkonten "
               "(Whale Position Dominance) markierten Böden, extreme Gier markierte Tops. Tageswerte, BTCUSDT Binance.")
    p, j = _gdir() / "btc_boden_top.parquet", _gdir() / "btc_boden_top.json"
    if not (p.exists() and j.exists()):
        if not is_cloud() and st.button("Jetzt berechnen", type="primary"):
            from src.crypto.boden_top import run
            with st.spinner("Lade Fear & Greed, Funding, Wal-Positionen und Kurse …"):
                run()
            st.rerun()
        st.info("Noch keine Daten. Auf dem PC `pizza.bat` oder `btc_boden.bat` ausführen (läuft danach automatisch "
                "mit), dann erscheint es nach dem Cloud-Sync auch auf dem iPad.")
        return
    meta = json.loads(j.read_text(encoding="utf-8"))
    d = load(p.stat().st_mtime, str(get_settings().data_dir))
    s = meta["status"]
    upd = pd.Timestamp(meta["updated_at"]).tz_convert("Europe/Zurich")

    # ───── Ampel ─────
    box = {"stark": st.success, "boden": st.success, "top": st.error, "neutral": st.info}[s["level"]]
    box(f"**{ {'stark': '🟢🟢 Starkes Boden-Signal', 'boden': '🟢 Boden-Zone', 'top': '🔴 Top-Warnung', 'neutral': '⚪ Neutral'}[s['level']] }** – "
        f"{s['text']}  \n{s['n_boden']} von 4 Boden-Kriterien erfüllt · Stand {s['date']} (Tagesschluss), "
        f"aktualisiert {upd:%d.%m. %H:%M}")
    c = st.columns(5)
    c[0].metric("BTC", f"{s['close']:,.0f} $".replace(",", "'"))
    c[1].metric("Fear & Greed", f"{s['fg']:.0f}", "✅ < 20" if s["fg"] < FG_LOW else ("🔴 > 75" if s["fg"] > FG_HIGH
                                                                                     else "–"), delta_color="off")
    f = s.get("funding")
    c[2].metric("Funding (Ø Tag)", f"{f:+.4f} %" if f is not None else "–",
                ("✅ negativ" if f < 0 else "❌ positiv") if f is not None else None, delta_color="off")
    w = s.get("wpd")
    c[3].metric("Whale Position Dominance", f"{w:+.1f}" if w is not None else "–",
                ("✅ < −8" if w < WPD_LOW else "❌ ≥ −8") if w is not None else None, delta_color="off",
                help="Top-Trader-Long-Anteil nach Position minus nach Konten (Binance). Tief = bullisch.")
    c[4].metric("Spot-CVD 14 Tage", f"{s['cvd14'] / 1e9:+.2f} Mrd. $",
                "✅ Käufer" if s["cvd14"] > 0 else "❌ Verkäufer", delta_color="off",
                help="Binance Spot, alle Ordergrössen (Hyblock testete Wale 100k–10M).")
    if meta.get("errors"):
        st.caption("Nicht abrufbar: " + ", ".join(f"{k} ({v})" for k, v in meta["errors"].items()))

    if meta.get("confluence"):
        best_signals(meta["confluence"], d)
    plot(chart(d, theme_mode()), "bt_chart")
    from src.components.attention_panel import render as attention
    attention(d["close"], "bt")
    from src.components.margin_panel import render as margin
    margin("bt")

    st.markdown("##### Backtest über die ganze Historie (ab " + meta["since"][:4] + ")")
    bt = pd.DataFrame(meta["backtest"])
    st.dataframe(bt, hide_index=True, width="stretch",
                 column_config={"7T höher": PCT, "30T höher": PCT, "Ø 30T": PCT})
    st.caption("Anteil der Signal-Tage, an denen BTC 7 bzw. 30 Tage später höher stand. Bei Top-Signalen ist ein "
               "tiefer Wert gut. Tage überlappen sich (Phasen dauern oft Wochen) – die Zahl der Phasen ist kleiner "
               "als die der Tage. Whale Position Dominance hat erst ab Start der Aufzeichnung eine Historie und fehlt "
               "deshalb im Langzeit-Backtest.")
    with st.expander("Hyblock-Tests (Nov. 2024 – Nov. 2026, inkl. Whale Position Dominance und Wal-CVD)"):
        st.dataframe(pd.DataFrame(HYBLOCK_REF), hide_index=True, width="stretch",
                     column_config={"30T höher": PCT, "Ø 30T": PCT})
        st.caption("Basis in diesem Zeitraum: 49 % höher nach 30 Tagen, Ø −0,7 %.")
    with st.expander("So nutzen"):
        st.markdown(
            "- **Boden-Zone = Zone, kein Einstieg.** Der erste Signal-Tag ist selten das Tief (Feb. 2026: Signal bei "
            "78,7k, Tief 3 Tage später bei 62,9k). Einstieg über Liquiditäts-Sweep + Regime-Wechsel.\n"
            "- **Grosse Long-Liquidationen und RSI < 30 sind kein Boden** – danach ging es im Test meist weiter runter.\n"
            "- **Top-Warnung = Gewinne sichern.** Am Anfang starker Bullenmärkte bleibt die Gier lange hoch "
            "(Okt.–Nov. 2024: 39 Tage F&G > 75, BTC 72k → 100k+). Short nur nach Trendbruch.\n"
            "- Ideal für den Boden: Sweep unter das letzte Tief, grosse Spot-Limit-Käufe (Absorption), fallendes "
            "Open Interest, dann Regime-Wechsel.")


def chart(d: pd.DataFrame, mode: str) -> go.Figure:
    p = PALETTE[mode]
    x = d.dropna(subset=["fg"])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=x.index, y=x["close"], name="BTC", line=dict(color=p["text"], width=1.3),
                             hovertemplate="%{x|%d.%m.%Y}: %{y:,.0f} $<extra></extra>"), row=1, col=1)
    for col, color in (("boden", GREEN), ("top_gier", RED)):
        for a, b in episodes(x, col):
            fig.add_vrect(x0=a, x1=b + pd.Timedelta(days=1), fillcolor=color, opacity=0.18, line_width=0, row=1, col=1)
    for col, sym, color, name in (("boden_stark", "triangle-up", GREEN, "Starkes Boden-Signal"),):
        m = x[x[col].fillna(False).astype(bool)]
        fig.add_trace(go.Scatter(x=m.index, y=m["close"] * 0.95, mode="markers", name=name,
                                 marker=dict(symbol=sym, size=9, color=color),
                                 hovertemplate="%{x|%d.%m.%Y}<extra>" + name + "</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x.index, y=x["fg"], name="Fear & Greed", line=dict(color=p["series"][1], width=1),
                             hovertemplate="F&G %{y:.0f}<extra></extra>"), row=2, col=1)
    fig.add_hline(y=FG_LOW, line=dict(color=GREEN, dash="dash", width=1), row=2, col=1)
    fig.add_hline(y=FG_HIGH, line=dict(color=RED, dash="dash", width=1), row=2, col=1)
    fig.update_yaxes(type="log", title_text="BTC (log.)", row=1, col=1)
    fig.update_yaxes(title_text="F&G", range=[0, 100], row=2, col=1)
    fig = base_layout(fig, mode, "Grün = Boden-Zone, rot = Gier (F&G > 75), Dreiecke = starkes Boden-Signal", height=560)
    fig.update_layout(legend=dict(orientation="h", y=-0.12))
    return fig


def best_signals(cf: dict, d: pd.DataFrame) -> None:
    """Nur die besten Signale: fester Konfluenz-Score (ML wurde getestet und war nicht besser)."""
    s = cf["status"]
    st.markdown("##### ⭐ Nur die besten Signale")
    box = {"sehr_stark": st.success, "best": st.success, "hitze": st.warning}.get(s["level"], st.info)
    head = {"sehr_stark": "🟢🟢 Sehr starkes Boden-Signal", "best": "🟢 Bestes Boden-Signal",
            "hitze": "🟠 Überhitzt", "keins": "⚪ Kein Top-Signal"}[s["level"]]
    since = ""
    if "boden_score" in d and s["boden_score"] >= 4:
        on = d["boden_score"] >= 4
        start = on[~on].index.max()
        first = on[on.index > start].index.min() if pd.notna(start) else on[on].index.min()
        if pd.notna(first):
            px0 = d.loc[first, "close"]
            since = f" · aktiv seit {first:%d.%m.%Y} (BTC damals {px0:,.0f} $, seither {d['close'].iloc[-1] / px0 - 1:+.1%})".replace(",", "'")
    box(f"**{head}** – {s['text']}  \nBoden-Score **{s['boden_score']}/6** · Top-Hitze {s['top_hitze']}/6{since}")
    l, r = st.columns(2)
    with l:
        st.caption("Boden-Kriterien (ab 4 = Signal)")
        st.markdown("  \n".join(f"{'✅' if v else '▫️'} {k}" for k, v in s["boden_checks"].items()))
    with r:
        st.caption("Top-Hitze (ab 4 = überhitzt, kein Short)")
        st.markdown("  \n".join(f"{'🔥' if v else '▫️'} {k}" for k, v in s["top_checks"].items()))
    bt = pd.DataFrame(cf["backtest"])
    st.dataframe(bt, hide_index=True, width="stretch",
                 column_config={k: PCT for k in bt.columns if k not in ("Zustand", "Tage")})
    ml = cf.get("ml") or {}
    st.caption("Tageswerte ab 2018. Wichtig: Seit Mitte 2022 war das beste Boden-Signal schwächer (Ø +4,6 % statt "
               "+13,9 % nach 30 Tagen) – Einstieg trotzdem erst mit Regime-Wechsel/Sweep, nicht blind. "
               "Hohe Top-Hitze war historisch KEIN Short-Signal: BTC lief danach meist weiter (Momentum)."
               + (f" Ein gelerntes ML-Modell (Walk-Forward ab {ml['since']}, nur Vergangenheit) erreichte AUC "
                  f"{ml['ml_auc']:.2f} – kaum besser als Zufall (0,50), deshalb der feste Score." if ml else ""))
