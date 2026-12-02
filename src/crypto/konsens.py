"""BTC Modell-Konsens: pro Zeiteinheit 5 feste Modelle (Indikator-Kombinationen), jedes stimmt bullish/bärisch.

Regel (Jonas): ab 3 von 5 bullish = bullish, sonst bärisch. Zum Vergleich Variante B mit Puffer (4–5 bullish,
0–1 bärisch, sonst neutral). Modelle werden einzeln eingetragen und einzeln getestet, bevor sie zählen.

Modell 1 (1h, Long) – «Kapitulations-Boden»: Open-Interest-Delta extrem negativ (Positionen werden geschlossen),
Volume-Delta extrem negativ (aggressive Verkäufe) und Long-Liquidationen extrem hoch – alle drei gleichzeitig,
gemessen als Perzentil der letzten 30 Tage (720 Stunden). Hyblock-Test (BTC, 2 Jahre, Binance): 131 Stunden;
kurzfristiger Rebound (nach 1 h Ø beste Bewegung +1,8 % vs. schlechteste −1,1 %, Ø +0,26 % nach 1 Tag vs.
−0,04 % normal), nach 7 Tagen aber kein Vorteil (−1,05 %) → Signal für einen schnellen Bounce, kein Trend-Boden.
Gespiegelt als Top (OI-Delta tief, Volume-Delta hoch, Short-Liquidationen hoch) funktionierte es NICHT.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.crypto import hyblock_api as hb

PCT_WIN = 720
MAX_HISTORY_DAYS = 1090


@dataclass
class Model:
    key: str
    tf: str
    name: str
    side: str            # "Long", "Short" oder "Beide"
    rule: str
    tested: str = ""
    needs_hyblock: bool = True
    ready: bool = True


SLOTS = {"15m": 5, "1h": 9, "4h": 5, "1d": 5}
MODELS: list[Model] = [
    Model("kapitulation_1h", "1h", "Kapitulations-Boden", "Long",
          "OI-Delta < 3. Perzentil · Volume-Delta < 3. Perzentil · Long-Liquidationen > 97. Perzentil (je 30 Tage) · "
          "Kurs in 4 Std. ≥ 1 % gefallen",
          "Hyblock 2 J. mit Kurs-Filter (≥ 1 % Rückgang in 4 Std.): 100 Std. · 1 h danach beste Bewegung Ø +1,9 % vs. "
          "schlechteste −1,2 % · 4 Std. danach 57 % höher · nach 1 Tag Ø +0,35 %, nach 3 Tagen Ø +0,54 % (normal "
          "−0,04 % / −0,12 %) · nach 7 Tagen kein Vorteil → schneller Bounce, kein Trend-Boden. Ohne Kurs-Filter: "
          "131 Std., 1 Tag Ø +0,26 %, mit Fehlsignalen in ruhigen Phasen. Gespiegelt als Top: kein Vorteil."),
    Model("orderbuch_1h", "1h", "Orderbuch-Ungleichgewicht (Spot 0–2 %)", "Beide",
          "Bid/Ask-Ratio Binance Spot (0–2 % Tiefe) > +0,4 = Long (Bids dominieren) · < −0,4 = Short (Asks dominieren). "
          "Bot-Tracker-Delta und Slippage als Zusatzinfo.",
          "Hyblock 2 J.: Ratio > +0,4 (1204 Std.): 1 h bis 1 Tag danach in 56 % der Fälle höher (normal 50 %), "
          "beste vs. schlechteste Bewegung in 1 h Ø +0,82 % vs. −0,62 %. Ratio < −0,4 (1261 Std.): 1 h danach in "
          "54 % tiefer, nach 7 Tagen Ø −1,0 % (normal −0,3 %). Schwacher, aber zweiseitiger Vorteil für Stunden."),
    Model("cvd_div_1h", "1h", "CVD-Divergenz (Wale vs. Kurs)", "Beide",
          "Kurs 24 h ≤ −2 % aber Wal-CVD (100k–10M, Binance Perp) 24 h netto gekauft = Long (Wale absorbieren). "
          "Kurs 24 h ≥ +2 % aber Wal-CVD 24 h netto verkauft = Short (Wale verteilen in die Stärke).",
          "Hyblock 2 J.: Bullische Divergenz (69 Std.): 1 Tag danach in 81 % höher, Ø +1,6 % (alle Stunden −0,04 %, "
          "nur −2 % Rückgang ohne Wal-Kauf: 52 %, −0,07 %), nach 7 Tagen Ø +1,2 %. Bärische Divergenz (236 Std.): "
          "1 Tag danach in 66 % tiefer, Ø −0,66 %, nach 3 Tagen 73 % tiefer, Ø −1,6 % (nur +2 % Anstieg: −0,22 %). "
          "Wale gegen Kleine ohne Kursbedingung: kein Vorteil. Wenige, gehäufte Fälle → mit Vorsicht."),
    Model("liqlevels_1h", "1h", "Liquidation-Level-Delta (überlongt / übershortet)", "Beide",
          "Delta = Long-Levels − Short-Levels (Binance Perp), Grössen-Delta als Perzentil der letzten 30 Tage. "
          "Rot: > 95. Perzentil = stark überlongt (viele Long-Liquidationen unter dem Kurs) → Short. Grün: < 5. "
          "Perzentil = stark übershortet (viele Short-Liquidationen über dem Kurs) → Long. Pro Phase ein Signal.",
          "Hyblock 2 J.: ROT (1235 Std.): 1 Tag danach nur 44 % höher, Ø −0,42 % (normal −0,04 %), nach 7 Tagen "
          "Ø −1,1 %, nach 14 Tagen Ø −1,9 % → funktioniert. Nur Long-Level-Grösse > 95. Perz.: gleich (14 Tage nur 35 % "
          "höher). GRÜN (1458 Std.): 1 Tag danach 53 % höher, aber Ø −0,10 %, nach 7 Tagen Ø −1,1 %; nur Short-Level-"
          "Grösse > 95. Perz.: 7 Tage nur 42 % höher, Ø −1,6 % → in diesen 2 Jahren KEIN Long-Vorteil (viele Shorts "
          "entstanden meist im Abwärtstrend). Grün zählt im Konsens nur, wenn du es einschaltest."),
    Model("umr_1h", "1h", "Momentum-Regime (UMR v2.3)", "Beide",
          "Dein TradingView-Indikator «Universal Momentum Regime Detector v2.3», 1:1 nachgebaut: Regime kippt nur bei "
          "hoher Dynamik (True Range > 1,5 × Ø der letzten 20 Kerzen) und einer Richtungskerze gegen das aktuelle Regime. "
          "Kippt auf Grün = Long, kippt auf Rot = Short (gelbe Kerze = Wechsel).",
          "Noch kein 2-Jahres-Test: Hyblock kann den Indikator nicht berechnen und lange Binance-Kerzen sind von hier aus "
          "nicht abrufbar. Test-Tabelle unten mit den geladenen ~100 Tagen. Früherer Test auf der alten Seite: als "
          "Einstieg zusammen mit einem Liquiditäts-Sweep Long +0,27 R, Short mit Trendfilter +0,41 R je Trade (2R-Ziel)."),
    Model("cvdrsi_1h", "1h", "CVD-RSI Kleine vs. Wale", "Short",
          "RSI(14) des kumulierten Volume Delta (Binance Perp). 🔴 Short: Kleine 0–10k < 30 UND Wale 100k–10M > 70 "
          "(so an den Hochs auf deinem Chart). Nur Short – die Long-Seite sass meist mitten im Abwärtstrend. "
          "Pro Phase ein Signal (12 Std. Pause).",
          "Eigene Berechnung aus dem Hyblock-Volume-Delta – nicht identisch mit Hyblocks «Cumulative CVD RSI» (dessen "
          "Formel ist nicht offen). Noch kein Langzeit-Test (Hyblocks Backtest kann den RSI nicht auf den kumulierten "
          "CVD legen) → zählt nur 1 Punkt. Test-Tabelle unten mit den geladenen ~2 Monaten."),
    Model("bodentop_1h", "1h", "Boden & Top (langfristig)", "Beide",
          "Die Tages-Werte von «BTC Boden & Top» im Stundenchart: Boden-Score ≥ 4 (bestes Signal: Angst, Funding, "
          "Wal-Positionen, Spot-CVD) → +2, solange er gilt. Top-Hitze ≥ 4 (Gier, Top-CVD …) → −1, solange sie gilt "
          "(auf deinen Wunsch – im Test war das kein Short, deshalb nur 1 Punkt). Wert vom Vortag (abgeschlossener Tag).",
          "Seit 2018 (Tagesdaten, 3300 Tage): Boden-Score ≥ 4 (295 Tage): 7 Tage danach 61 % höher, Ø +2,2 %; 30 Tage "
          "66 % höher, Ø +6,7 % (alle Tage 53 %, Ø +3,6 %). Boden-Score ≥ 5 (57 Tage): 30 Tage Ø +7,5 %. Top-Hitze ≥ 5 "
          "(83 Tage): 30 Tage danach 78 % HÖHER, Ø +17,7 %; Top-Hitze ≥ 4 (213 Tage): 70 % höher, Ø +18,4 % → als Short "
          "historisch falsch, zählt trotzdem −1 (Gegengewicht im Konsens). Gesucht, aber nicht gefunden: ein "
          "Short aus diesen Daten (Top-Hitze fällt, Gier + Top-CVD, Gier kühlt ab – alles ohne Vorteil). "
          "90 Tage nach Boden-Score ≥ 4 nur Ø +5,7 % → wirkt über Wochen, nicht Monate."),
    Model("liqheat_1h", "1h", "Liquidations-Heatmap (Magnet)", "Beide",
          "Eigene Heatmap wie bei Hyblock: jede Stunde wird ihr Volumen auf die Liquidationspreise von 100×/50×/25×/"
          "10×/5× verteilt (halb Long unter, halb Short über dem Kurs) und bleibt stehen, bis der Kurs hindurchläuft "
          "(max. 30 Tage). Ungleichgewicht = Short-Levels in +5 % gegen Long-Levels in −5 %, als 14-Tage-Perzentil. "
          "> 90 = viel mehr Liquidität oben → Magnet nach oben (Long) · < 10 = Liquidität unten → nach unten (Short). "
          "Pro Phase ein Signal.",
          "Noch kein Langzeit-Test: Hyblock bietet die Heatmap nicht als Backtest-Indikator, lange Binance-Kerzen sind "
          "von hier aus nicht abrufbar → zählt nur 1 Punkt. Test-Tabelle unten mit den geladenen ~100 Tagen. "
          "Grössen sind eine Schätzung (wie Hyblocks eigenes Mass, keine Dollar)."),
    Model("flush_1h", "1h", "Liquidations-Flush (Long-Liqs + Market Orders)", "Long",
          "Long-Liquidationen > 97. Perzentil UND Anzahl Market Orders > 97. Perzentil (je 30 Tage, Binance Perp) UND "
          "Kurs in 24 Std. ≥ 3 % gefallen = Panik-Ausverkauf, gehebelte Longs werden rausgespült → Long (+2, 12 Std.). "
          "Zusammen mit Boden & Top (+2) reicht es für Konsens Long – sobald der Kurs bestätigt.",
          "Hyblock 2 J. (1h): 103 Std. · 4 Std. danach 58 % höher, Ø +0,21 % · 1 Tag danach 59 % höher, Ø +0,78 % · "
          "3 Tage 61 % höher, Ø +0,55 % (alle Stunden: 50 % / −0,04 % / −0,13 %) · nach 7 Tagen kein Vorteil (47 %, "
          "Ø −1,5 %) → Bounce-Signal für 1–3 Tage, kein Trendwechsel. Ohne den 3-%-Kursfilter (205 Std.): 1 Tag nur "
          "55 %, Ø +0,36 %. Mit Kauf-Überhang der Market Orders statt Gesamtzahl: kein Vorteil."),
    # ── 4h: Jonas' Hyblock-Chart, jeder Indikator ein eigenes Modell ──
    Model("p2p_4h", "4h", "USDC P2P-Prämie (OKX)", "Long",
          "Stablecoin-P2P-Prämie USDC: Aufpreis, den Leute lokal für USDC zahlen. > 2,52 = hohe Nachfrage nach "
          "Stablecoins (Kapitalflucht/Kaufkraft wartet) → Long (+1, 24 Std.).",
          "Hyblock 2 J. (4h): 66 Kerzen · 1 Tag danach 65 % höher, Ø +0,73 % · 3 Tage 58 %, Ø +1,2 % · 7 Tage 58 %, "
          "Ø +1,2 % (alle Kerzen: 51 % / −0,04 % · 49 % / −0,13 % · 48 % / −0,31 %)."),
    Model("funding_4h", "4h", "Funding Rate negativ", "Long",
          "Funding (Binance Perp, vorhergesagt) < −0,005 % = Shorts zahlen Longs, Markt ist übershortet → Long "
          "(+1, 3 Tage). Wirkt langsam: eher Tage als Stunden.",
          "Hyblock 2 J. (4h): < −0,005 (172 Kerzen) · 1 Tag danach 49 % höher (kein Vorteil) · 3 Tage 60 %, Ø +0,6 % · "
          "7 Tage 66 % höher, Ø +1,4 % · 14 Tage 69 %, Ø +1,8 % (alle: 48 % / −0,3 % nach 7 Tagen). Deine alte "
          "Schwelle −0,0125 kam in 2 Jahren nur 12-mal vor."),
    Model("liqcount_4h", "4h", "Liq-Levels Anzahl (kumuliert)", "Beide",
          "Liquidation-Level-Anzahl Delta (Long − Short, Binance Perp), aufsummiert über den geladenen Zeitraum wie "
          "in deinem Chart. > 110 = überlongt → Short · < −56 = übershortet → Long (je 1 Punkt, 24 Std.).",
          "Noch kein sauberer Test: Hyblock kann die kumulierte Linie nicht backtesten; das rohe Delta (> 110 / < −56) "
          "hatte keinen Vorteil (48–52 %). Der Startpunkt der Summe ändert die Höhe der Linie – vergleiche mit deinem "
          "Chart. Test-Tabelle unten mit den geladenen Daten."),
    Model("ob510_4h", "4h", "Orderbuch 5–10 % (Spot)", "Short",
          "Bid/Ask-Ratio Binance Spot, Tiefe 5–10 % vom Kurs. < −0,45 = viel mehr Verkaufsorders weiter weg → Short "
          "(−1, 3 Tage). > 0,67 wird angezeigt, zählt aber nicht (im Test kein Long-Vorteil).",
          "Hyblock 2 J. (4h): < −0,45 (87 Kerzen) · 1 Tag danach 57 % tiefer, Ø −0,6 % · 7 Tage 66 % tiefer, Ø −2,0 % "
          "(alle: 52 % / −0,3 %) · > 0,67 (214 Kerzen): 1 Tag nur 43 % höher → kein Long-Signal."),
    Model("orderbuch_1d", "1d", "Orderbuch Tages-Ratio (Spot 0–10 %)", "Beide",
          "Bid/Ask-Ratio Binance Spot (0–10 % Tiefe), Tageskerze. Dein Filter: > +0,6 = starkes Long, < −0,45 = starkes "
          "Short. Gezählt wird ab > +0,4 (Long) bzw. < −0,2 (Short) UND zusätzlich 90-Tage-Perzentil < 10 – "
          "sonst war die Ratio z. B. 2024 monatelang «Short», weil sie damals dauernd negativ war.",
          "Hyblock 2 J. (Tage): > +0,6 nur 11 Tage, < −0,45 nur 1 Tag – zu selten für eine Aussage. > +0,4 (67 Tage): "
          "nach 14 Tagen 67 % höher, Ø +2,1 % (normal −0,6 %), nach 30 Tagen 81 % höher, Ø +4,5 % (normal −0,9 %). "
          "< −0,2 (79 Tage): 1 Tag danach 59 % tiefer, nach 30 Tagen 66 % tiefer, Ø −2,8 %. Bids-Überhang = Kaufzone "
          "über Wochen; Asks-Überhang schwächer bärisch. NEU Short mit Perzentil-Filter (< −0,2 UND 90-Tage-"
          "Perzentil < 10): 36 Tage · 7 Tage danach nur 31 % höher, Ø −3,0 % (alte Regel: 49 %, Ø −1,6 %; normal "
          "48 %, Ø −0,3 %) · 30 Tage 36 % höher, Ø −3,2 % (alt 35 %, Ø −2,8 %) → weniger, aber bessere Shorts."),
    Model("boden_1d", "1d", "Boden-Zone (Angst + Funding / Wal-Positionen)", "Long",
          "Tageskerze: Fear & Greed < 20 UND (Funding negativ ODER Kleinkonten bärisch positioniert / WPD tief) = "
          "Boden-Zone → Long. Dreieck = starkes Signal (zusätzlich Spot-CVD 14 Tage positiv). Gier (F&G > 75) wird "
          "nur angezeigt – kein Short-Signal.",
          "Seit 2018 (Tagesdaten): Boden-Zone 106 Tage in 15 Phasen – 30 Tage danach in 76 % höher, Ø +11,9 % (alle "
          "Tage: 53 %, Ø +3,6 %), 90 Tage Ø +17,6 %. Gier F&G > 75 (282 Tage): danach Ø +13 % in 30 Tagen, +40 % in "
          "90 Tagen → KEIN Top-Signal, eher Momentum."),
]


def models_for(tf: str) -> list[Model]:
    return [m for m in MODELS if m.tf == tf]


def _pct(s: pd.Series, win: int = PCT_WIN) -> pd.Series:
    """Perzentil (0–100) des aktuellen Werts innerhalb der letzten `win` Kerzen (nur Vergangenheit + jetzt)."""
    def f(a):
        h, x = a[:-1], a[-1]
        h = h[~np.isnan(h)]
        return float((h < x).mean() * 100 + (h == x).mean() * 50) if len(h) >= 50 else np.nan
    return s.rolling(win, min_periods=60).apply(f, raw=True)


def _paged(h: hb.Hyblock, path: str, tf: str, start: int, end: int, **params) -> pd.DataFrame:
    """Holt eine Zeitreihe seitenweise (max. 1000 Kerzen je Abfrage)."""
    step = hb.TF_SECONDS[tf]
    start = max(start, int(time.time()) - MAX_HISTORY_DAYS * 86400)   # Hyblock: höchstens ~1095 Tage zurück
    frames, cur = [], start
    while cur < end:
        q = dict(coin="BTC", timeframe=tf, limit=1000, sort="asc", startTime=cur, endTime=min(end, cur + step * 1000))
        q.update(params)                                   # Parameter überschreibbar, None = weglassen
        js = h.get(path, **{k: v for k, v in q.items() if v is not None})
        d = hb._frame(js)
        if d.empty:
            cur += step * 1000
            continue
        frames.append(d)
        last = int(d.index.max().timestamp())
        if last <= cur:
            break
        cur = last + step
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames)
    return out[~out.index.duplicated(keep="last")].sort_index()


def _num(d: pd.DataFrame, names: tuple[str, ...]) -> pd.Series | None:
    for n in names:
        if n in d:
            return pd.to_numeric(d[n], errors="coerce")
    num = d.select_dtypes("number")
    return num.iloc[:, 0] if num.shape[1] else None


def hyblock_inputs(tf: str = "1h", bars: int = 1500, key: str | None = None, end: int | None = None) -> pd.DataFrame:
    """OI-Delta, Volume-Delta (alle Grössen) und Long-/Short-Liquidationen von Binance-Perp als ein DataFrame."""
    h = hb.Hyblock(key)
    end = end or int(time.time())
    start = end - hb.TF_SECONDS[tf] * (bars + PCT_WIN)
    try:
        out = {}
        try:
            d = _paged(h, "openInterestDelta", tf, start, end, exchange=hb.PERP_EX)
            s = _num(d, ("openInterestDelta", "delta", "oiDelta", "value"))
        except Exception:  # noqa: BLE001
            s = None
        if s is None or s.dropna().empty:            # Ausweichen: Open Interest laden und selbst differenzieren
            d = _paged(h, "openInterest", tf, start, end, exchange=hb.PERP_EX)
            oi = _num(d, ("close", "openInterest", "oi", "value", "total"))
            s = oi.diff() if oi is not None else None
        if s is not None:
            out["oi_delta"] = s
        d = _paged(h, "volumeDelta", tf, start, end, exchange=hb.PERP_EX, bucket="all", advanceFilter="none")
        v = _num(d, ("volumeDelta", "delta", "value"))
        if v is not None:
            out["vol_delta"] = v
        d = _paged(h, "liquidation", tf, start, end, exchange=hb.PERP_EX, bucket="all", marketTypes="all",
                   advanceFilter="none")
        if "longLiquidation" in d:
            out["liq_long"] = pd.to_numeric(d["longLiquidation"], errors="coerce")
        if "shortLiquidation" in d:
            out["liq_short"] = pd.to_numeric(d["shortLiquidation"], errors="coerce")
        mo = market_orders(h, tf, start, end)
        if mo is not None:
            out["mo_total"] = mo
        df = pd.DataFrame(out).sort_index()
        df.attrs["mo_info"] = getattr(market_orders, "last_info", "")
        return df
    finally:
        h.close()


MO_PATHS = ("marketOrderCount", "marketOrder", "marketOrders", "marketOrdersCount")


def market_orders(h: hb.Hyblock, tf: str, start: int, end: int) -> pd.Series | None:
    """Anzahl Market Orders (alle Grössen, Binance Perp). Endpunkt-Name wird probiert; Ergebnis in last_info."""
    info = {}
    for path in MO_PATHS:
        try:
            d = _paged(h, path, tf, start, end, exchange=hb.PERP_EX, bucket="all")
        except Exception as exc:  # noqa: BLE001
            info[path] = str(exc)[:80]
            continue
        if d.empty:
            info[path] = "leer"
            continue
        num = d.apply(pd.to_numeric, errors="coerce")
        cols = [c for c in num.columns if num[c].notna().any()]
        tot = [c for c in cols if c.lower() in ("total", "count", "totalcount", "marketorder", "marketordercount")]
        buy = [c for c in cols if "buy" in c.lower()]
        sell = [c for c in cols if "sell" in c.lower()]
        if tot:
            s_ = num[tot[0]]
        elif buy and sell:
            s_ = num[buy[0]] + num[sell[0]]
        else:
            info[path] = f"Felder: {cols[:6]}"
            continue
        market_orders.last_info = f"{path}: ok"
        return s_
    market_orders.last_info = str(info)
    return None


market_orders.last_info = ""


# ── Safe Trades: die Kombinationen mit der höchsten Trefferquote (Hyblock, 2 J., 1h) ──
SAFE = [
    # key, Richtung, Name, Regel, Hyblock-Test, Halten (Std.)
    ("safe_long_a", "Long", "🟢 Long A · Kurs −3 % + Wale kaufen",
     "Kurs in 24 Std. ≥ 3 % gefallen UND Wal-CVD (100k–10M, Binance Perp) 24 Std. netto gekauft",
     "17 Std. · 1 Tag danach 17/17 höher, Ø +3,1 % · 3 Tage 76 %, Ø +2,3 % · am 1. Tag Ø +3,9 % dafür / −1,4 % "
     "dagegen. Nur 3–4 Ereignisse → 100 % ist Glück.", 24),
    ("safe_long_b", "Long", "🟢 Long B · Kurs −2 % + Wale kaufen",
     "Kurs in 24 Std. ≥ 2 % gefallen UND Wal-CVD 24 Std. netto gekauft (= Modell 3)",
     "69 Std. · 1 Tag danach 81 % höher, Ø +1,6 % · 3 Tage 67 %, Ø +1,2 % · am 1. Tag Ø +3,2 % dafür / −1,9 % "
     "dagegen.", 24),
    ("safe_boden", "Long", "🟢 Boden · Boden-Score ≥ 4",
     "Tageswert von «BTC Boden & Top» (Vortag): Boden-Score ≥ 4 – Angst, Funding, Wal-Positionen, Spot-CVD. "
     "Langfristige Zone, kein Einstiegszeitpunkt: zusammen mit Long A/B ist es die stärkste Kombination (⭐).",
     "Seit 2018 (Tage): 295 Tage · 7 Tage danach 61 % höher, Ø +2,2 % · 30 Tage 66 % höher, Ø +6,7 % (alle Tage "
     "53 %, +3,6 %). Wirkt über Wochen.", 2),
    ("safe_short_a", "Short", "🔴 Short A · Kurs +2 % + Wale verkaufen + überlongt",
     "Kurs in 24 Std. ≥ 2 % gestiegen UND Wal-CVD 24 Std. netto verkauft UND Liquidation-Level-Delta > 95. "
     "Perzentil (30 Tage, viele Longs offen)",
     "30 Std. · 1 Tag danach 67 % tiefer, Ø −1,2 % · 3 Tage 93 % tiefer, Ø −1,9 % · am 1. Tag Ø +2,3 % dafür / "
     "−1,0 % dagegen.", 72),
    ("safe_short_b", "Short", "🔴 Short B · Kurs +3 % + Wale verkaufen",
     "Kurs in 24 Std. ≥ 3 % gestiegen UND Wal-CVD 24 Std. netto verkauft",
     "100 Std. · 1 Tag danach 66 % tiefer, Ø −0,8 % · 3 Tage 79 % tiefer, Ø −1,8 % · am 1. Tag Ø +2,2 % dafür / "
     "−1,3 % dagegen.", 72),
    ("safe_short_c", "Short", "🔴 Short C · Kurs +2 % + überlongt",
     "Kurs in 24 Std. ≥ 2 % gestiegen UND Liquidation-Level-Delta > 95. Perzentil (30 Tage) – egal was die Wale tun "
     "(an vielen Hochs kaufen sie sogar mit)",
     "593 Std. · 1 Tag danach 62 % tiefer, Ø −0,65 % (normal 50 % / −0,04 %) · am 1. Tag Ø +2,4 % dafür / −1,8 % "
     "dagegen · nach 3 Tagen kein Vorteil mehr (52 %) → kurzer Short für Stunden bis 1 Tag. Mit +3 % statt +2 %: "
     "gleich (61 %). Zum Vergleich: Kurs +2 % und Wale KAUFEN = kein Vorteil (52 %).", 24),
    ("safe_top", "Short", "🔴 Top · Top-Hitze ≥ 4",
     "Tageswert von «BTC Boden & Top» (Vortag): Top-Hitze ≥ 4 – Gier, Top-CVD. Zone, kein Einstieg: zusammen mit "
     "Short A/B/C markiert (⭐).",
     "Seit 2018 (Tage): 213 Tage · ACHTUNG: als Short historisch FALSCH – 30 Tage danach 70 % höher, Ø +18 % "
     "(Momentum). Nur als Warnzone gedacht, nicht als eigener Trade.", 2),
]


P2P_PATHS = ("stablecoinPremiumP2P", "stablecoinP2PPremium", "p2pPremium", "stablecoinPremium", "usdcPremium")
FUNDING_PATHS = ("fundingRate", "fundingRates", "predictedFundingRate")


def _catalog_find(h: hb.Hyblock, pattern: str) -> list[str]:
    import re
    try:
        js = h.get("catalog")
    except Exception:  # noqa: BLE001
        return []
    found: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str) and len(o) < 60:
            name = o.strip("/").split("/")[-1].split("?")[0]
            if re.search(pattern, name, re.I):
                found.append(name)
    walk(js)
    return list(dict.fromkeys(found))


def _first_num(d: pd.DataFrame, prefer: tuple[str, ...]) -> pd.Series | None:
    if d is None or d.empty:
        return None
    for n in prefer:
        if n in d:
            return pd.to_numeric(d[n], errors="coerce")
    for n in prefer:                                   # Teil-Treffer, z. B. "usdcPremium" für "usdc"
        hit = next((c for c in d.columns if n.lower() in str(c).lower()), None)
        if hit is not None:
            return pd.to_numeric(d[hit], errors="coerce")
    num = d.apply(pd.to_numeric, errors="coerce")
    cols = [c for c in num.columns if num[c].notna().any()]
    return num[cols[0]] if len(cols) == 1 else None


def _p2p_param_sets(h: hb.Hyblock, path: str) -> list[dict]:
    """Parameter-Varianten für die P2P-Prämie: zuerst aus /endpointInfo (Parameter mit 'usdc' als erlaubtem Wert),
    dann typische Namen. coin=None heisst: coin=BTC weglassen."""
    sets: list[dict] = [{"coin": None}]        # laut API: nur timeframe/limit/startTime/endTime/sort erlaubt
    info = h.endpoint_info(path)
    names: set[str] = set()

    def walk(o, key=None):
        if isinstance(o, dict):
            n = o.get("name") or o.get("param") or o.get("parameter")
            if isinstance(n, str):
                names.add(n)
            for k, v in o.items():
                if isinstance(k, str) and isinstance(v, (dict, list)):
                    names.add(k)
                walk(v, k)
        elif isinstance(o, list):
            for v in o:
                walk(v, key)
    walk(info)
    for n in sorted(names):
        vals = h.allowed(path, n)
        hit = next((v for v in vals if v.lower() == "usdc"), None)
        if hit:
            sets += [{n: hit}, {n: hit, "coin": None}]
    for n in ("stablecoin", "stableCoin", "dataType", "type", "asset", "currency", "coin", "coinType"):
        for v in ("usdc", "USDC"):
            sets += [{n: v}, {n: v, "coin": None}] if n != "coin" else [{n: v}]
    sets += [{"coin": None}, {}]
    out, seen = [], set()
    for d in sets:
        k = tuple(sorted(d.items(), key=lambda x: x[0]))
        if k not in seen:
            seen.add(k)
            out.append(d)
    return out


CUM_PATHS = ()   # getestet: cumulativeLiqLevel ist nur eine Momentaufnahme (keine Zeitreihe), Rest gibt es nicht
CUM_REFS = (("2026-09-21 20:00", 117.68), ("2026-11-21 04:00", -58.0))   # Ablesungen aus Jonas' Hyblock-Chart (UTC)
CUM_ANCHOR = None   # None = so weit zurück wie Hyblock erlaubt (~3 Jahre); Hyblocks «Lookback 0» summiert ab Datenbeginn


def inputs_4h(bars: int = 1500, key: str | None = None, end: int | None = None) -> pd.DataFrame:
    """4h-Daten für Jonas' Chart: USDC-P2P-Prämie, Funding, Bid/Ask 5–10 % Spot, Liq-Level-Anzahl-Delta.
    Jedes Feld ist optional; attrs['info'] sagt, was gefunden wurde."""
    h = hb.Hyblock(key)
    end = end or int(time.time())
    start = end - hb.TF_SECONDS["4h"] * bars
    out, info = {}, {}
    try:
        p2p_paths = list(dict.fromkeys(_catalog_find(h, r"p2p") + list(P2P_PATHS)))
        p2p_params = _p2p_param_sets(h, p2p_paths[0]) if p2p_paths else []
        tries = [
            ("p2p", p2p_paths, p2p_params, ("usdc", "USDC", "premium", "value", "p2pPremium")),
            ("funding", list(FUNDING_PATHS), [dict(exchange=hb.PERP_EX), {}],
             ("fundingRate", "predicted", "predictedFundingRate", "value", "rate")),
        ]
        for name, paths, plist, prefer in tries:
            for path in paths:
                for params in plist:
                    try:
                        d = _paged(h, path, "4h", start, end, **params)
                    except Exception as exc:  # noqa: BLE001
                        info[f"{name}:{path}:{params}"] = str(exc)[:220]
                        continue
                    v = _first_num(d, prefer)
                    if v is not None and v.notna().any():
                        out[name] = v
                        info[name] = f"{path} {params}"
                        break
                    info[f"{name}:{path}"] = f"Felder: {list(d.columns)[:6]}"
                if name in out:
                    break
        try:
            d = _paged(h, "bidAskRatio", "4h", start, end, exchange=hb.SPOT_EX, depth="5,10", marketTypes="all",
                       advanceFilter="none")
            v = _num(d, ("bidAskRatio", "ratio", "value"))
            if v is not None:
                out["ba510"] = v
        except Exception as exc:  # noqa: BLE001
            info["ba510"] = str(exc)[:80]
    finally:
        h.close()
    # Hyblocks eigener Indikator «LiqLevelsCount – Delta Cumulative» (Lookback 0) – erst den echten Endpunkt probieren
    h = hb.Hyblock(key)
    try:
        paths = list(dict.fromkeys(_catalog_find(h, r"cumul") + list(CUM_PATHS)))
        for path in paths:
            lb = [v for n in ("lookback", "lookbackPeriod", "period") for v in h.allowed(path, n)]
            psets = [dict(exchange=hb.PERP_EX, lookback="0"), dict(exchange=hb.PERP_EX), {},
                     dict(exchange=hb.PERP_EX, lookbackPeriod="0")]
            if lb:
                psets.insert(0, dict(exchange=hb.PERP_EX, lookback=lb[0]))
            for params in psets:
                try:
                    d = _paged(h, path, "4h", start, end, **params)
                except Exception as exc:  # noqa: BLE001
                    info[f"liqcum:{path}:{params}"] = str(exc)[:220]
                    continue
                if d.empty:
                    info[f"liqcum:{path}:{params}"] = "leer"
                    continue
                cols = [c for c in d.columns if "delta" in str(c).lower()]
                pick = next((c for c in cols if "count" in str(c).lower()), cols[0] if cols else None)
                v = pd.to_numeric(d[pick], errors="coerce") if pick is not None else _delta_col(d)
                info[f"liqcum:{path}:{params}"] = f"ok {pick} · Felder {list(d.columns)[:8]}" if v is not None \
                    else f"Felder {list(d.columns)[:8]}"
                if v is not None and v.notna().any():
                    out["count_cum_hb"] = v
                    info["liqcum"] = f"{path} {params} Feld {pick}"
                    break
            if "count_cum_hb" in out:
                break
    finally:
        h.close()
    try:
        anchor = int(time.time()) - MAX_HISTORY_DAYS * 86400 if CUM_ANCHOR is None else \
            int(pd.Timestamp(CUM_ANCHOR, tz="UTC").timestamp())
        need = max(bars, int((end - anchor) / hb.TF_SECONDS["4h"]) + 10)
        lq = liqlevel_inputs("4h", need, key, end)
        if "count_delta" in lq:
            cd = lq["count_delta"]
            out["count_delta"] = cd
            cum = cd[cd.index >= pd.Timestamp(anchor, unit="s", tz="UTC")].fillna(0).cumsum()
            # Hyblock summiert ab seinem Datenbeginn (vor unserem 3-Jahres-Fenster) → konstanter Versatz.
            # Einmal an Jonas' Chart geeicht: Wert CUM_REF_VALUE zum Zeitpunkt CUM_REF_TIME.
            refs = [(pd.Timestamp(t, tz="UTC"), v) for t, v in CUM_REFS if pd.Timestamp(t, tz="UTC") in cum.index]
            if len(refs) >= 2:                 # zwei Ablesungen → Versatz und Massstab (a sollte ≈ 1 sein)
                (t1, v1), (t2, v2) = refs[0], refs[1]
                c1, c2 = cum.loc[t1], cum.loc[t2]
                a = (v1 - v2) / (c1 - c2) if c1 != c2 else 1.0
                if not 0.2 < abs(a) < 5:       # unplausibel → nur Versatz
                    a = 1.0
                b = v1 - a * c1
                cum = a * cum + b
                info["liqcum_eich"] = (f"geeicht an {len(refs)} Ablesungen ({', '.join(f'{v:g} am {t:%d.%m. %H:%M}' for t, v in refs)} UTC)"
                                       f" · Massstab {a:.2f}")
            elif refs:
                t1, v1 = refs[0]
                cum = cum + (v1 - cum.loc[t1])
                info["liqcum_eich"] = f"geeicht: {v1:g} am {t1:%d.%m. %H:%M} UTC"
            out["count_cum"] = cum
    except Exception as exc:  # noqa: BLE001
        info["liq"] = str(exc)[:80]
    df = pd.DataFrame(out).sort_index()
    df.attrs["info"] = info
    return df


def signals_4h(key: str, d: pd.DataFrame) -> pd.DataFrame:
    """Signale der vier 4h-Modelle. Erwartet die Spalten aus inputs_4h (+ Kurse)."""
    d = d.copy()
    d["sig_long"], d["sig_short"] = False, False
    if key == "p2p_4h" and "p2p" in d:
        d["val"] = d["p2p"]
        d["sig_long"] = d["p2p"] > 2.52
    elif key == "funding_4h" and "funding" in d:
        d["val"] = d["funding"]
        d["sig_long"] = d["funding"] < -0.005
    elif key == "liqcount_4h" and ("count_cum_hb" in d or "count_cum" in d or "count_delta" in d):
        if "count_cum_hb" in d and d["count_cum_hb"].notna().any():
            d["val"] = d["count_cum_hb"].ffill()            # Hyblocks eigene kumulierte Linie
        else:
            d["val"] = d["count_cum"] if "count_cum" in d else d["count_delta"].fillna(0).cumsum()
        d["sig_short"] = d["val"] > 110
        d["sig_long"] = d["val"] < -56
    elif key == "ob510_4h" and "ba510" in d:
        d["val"] = d["ba510"]
        d["sig_short"] = d["ba510"] < -0.45
        d["info_long"] = d["ba510"] > 0.67
    else:
        d["val"] = np.nan
    return d


LINES_4H = {"p2p_4h": ((2.52, "green"),), "funding_4h": ((-0.005, "green"),),
            "liqcount_4h": ((110, "red"), (-56, "green")), "ob510_4h": ((0.67, "gray"), (-0.45, "red"))}


def safe_trades(cvd: pd.DataFrame, px: pd.DataFrame, liq: pd.DataFrame | None = None,
                bt: pd.DataFrame | None = None) -> pd.DataFrame:
    """cvd: vd_whale (sonst vd_all), px: open/high/low/close, liq: size_delta/count_delta (optional, für Short A)."""
    d = px.join(cvd, how="inner")
    w = d["vd_whale"] if "vd_whale" in d else d["vd_all"]
    d["whale24"] = w.rolling(24, min_periods=24).sum()
    d["ret24"] = d["close"] / d["close"].shift(24) - 1
    if liq is not None and len(liq):
        base = "size_delta" if "size_delta" in liq else "count_delta"
        d["p_liq"] = _pct(liq[base]).reindex(d.index)
    else:
        d["p_liq"] = np.nan
    d["safe_long_a"] = (d["ret24"] <= -0.03) & (d["whale24"] > 0)
    d["safe_long_b"] = (d["ret24"] <= -0.02) & (d["whale24"] > 0) & ~d["safe_long_a"]
    d["safe_short_a"] = (d["ret24"] >= 0.02) & (d["whale24"] < 0) & (d["p_liq"] > 95)
    d["safe_short_b"] = (d["ret24"] >= 0.03) & (d["whale24"] < 0) & ~d["safe_short_a"]
    d["safe_short_c"] = (d["ret24"] >= 0.02) & (d["p_liq"] > 95) & ~d["safe_short_a"] & ~d["safe_short_b"]
    if bt is not None and len(bt):           # Boden & Top (Tageswerte vom Vortag)
        b = bodentop_hourly(d[["close"]], bt)
        d["boden_score"], d["top_hitze"] = b["boden_score"], b["top_hitze"]
        d["safe_boden"] = d["boden_score"].fillna(0) >= 4
        d["safe_top"] = (d["top_hitze"].fillna(0) >= 4) & ~d["safe_boden"]
    else:
        d["boden_score"] = d["top_hitze"] = np.nan
        d["safe_boden"] = d["safe_top"] = False
    return d


def flush(df: pd.DataFrame, hi: float = 97, drop: float = -0.03, bars: int = 24) -> pd.DataFrame:
    """Modell 9 (1h): Liquidations-Flush. Long-Liquidationen > 97. Perzentil UND Market Orders > 97. Perzentil
    (je 30 Tage) UND Kurs in 24 Std. ≥ 3 % gefallen → Ausverkauf mit Panik-Volumen → Bounce."""
    d = df.copy()
    d["p_ll"] = _pct(d["liq_long"].fillna(0))
    d["p_mo"] = _pct(d["mo_total"]) if "mo_total" in d else np.nan
    d["ret24"] = d["close"] / d["close"].shift(bars) - 1
    d["sig_long"] = (d["p_ll"] > hi) & (d["p_mo"] > hi) & (d["ret24"] <= drop)
    d["sig_short"] = False
    return d


def kapitulation(df: pd.DataFrame, lo: float = 3, hi: float = 97, drop: float = -0.01, drop_bars: int = 4) -> pd.DataFrame:
    """Modell 1 (1h): Kapitulations-Boden. df braucht oi_delta, vol_delta, liq_long (+ optional liq_short).
    Hat df eine Spalte close, muss der Kurs zusätzlich in den letzten `drop_bars` Kerzen um ≥ |drop| gefallen sein
    (sonst schlägt das Modell in ruhigen Phasen auf kleine Werte an)."""
    d = df.copy()
    d["p_oi"] = _pct(d["oi_delta"])
    d["p_vd"] = _pct(d["vol_delta"])
    d["p_ll"] = _pct(d["liq_long"].fillna(0))
    d["sig_long"] = (d["p_oi"] < lo) & (d["p_vd"] < lo) & (d["p_ll"] > hi)
    if "close" in d:
        d["ret4"] = d["close"] / d["close"].shift(drop_bars) - 1
        d["sig_long"] &= d["ret4"] <= drop
    if "liq_short" in d:   # gespiegelte Top-Variante – nur zur Anzeige, getestet ohne Vorteil
        d["p_ls"] = _pct(d["liq_short"].fillna(0))
        d["sig_top"] = (d["p_oi"] < lo) & (d["p_vd"] > hi) & (d["p_ls"] > hi)
    return d


def evaluate(sig: pd.Series, close: pd.Series, high: pd.Series, low: pd.Series,
             horizons=(1, 4, 24), side: str = "Long") -> list[dict]:
    """Was folgte auf das Signal? Episoden (Wiederholungen innerhalb von 4 Kerzen = eine), je Horizont:
    Anteil richtig, Ø Rendite, Ø beste und schlechteste Zwischenbewegung – verglichen mit jeder beliebigen Kerze."""
    sign = 1 if side == "Long" else -1
    s = sig.reindex(close.index).fillna(False).astype(bool).to_numpy()
    idx, last = [], -10**9
    for i in np.flatnonzero(s):
        if i - last >= 4:
            idx.append(i)
        last = i
    rows = []
    for hzn in horizons:
        fwd = (close.shift(-hzn) / close - 1) * sign
        best = ((high[::-1].rolling(hzn, min_periods=1).max()[::-1].shift(-1) / close - 1) if side == "Long"
                else -(low[::-1].rolling(hzn, min_periods=1).min()[::-1].shift(-1) / close - 1))
        worst = ((low[::-1].rolling(hzn, min_periods=1).min()[::-1].shift(-1) / close - 1) if side == "Long"
                 else -(high[::-1].rolling(hzn, min_periods=1).max()[::-1].shift(-1) / close - 1))
        e = fwd.iloc[idx].dropna()
        rows.append({"Horizont": f"{hzn} Kerze(n)", "Signale": int(len(e)),
                     "Richtig": float((e > 0).mean()) if len(e) else np.nan,
                     "Basis richtig": float((fwd.dropna() > 0).mean()),
                     "Ø Rendite": float(e.mean()) if len(e) else np.nan, "Ø Basis": float(fwd.mean()),
                     "Ø beste Bewegung": float(best.iloc[idx].mean()) if len(idx) else np.nan,
                     "Ø schlechteste": float(worst.iloc[idx].mean()) if len(idx) else np.nan})
    return rows


def vote(votes: list[int | None], rule: str = "A") -> str:
    """votes: 1 bullish, -1 bärisch, None = Modell noch nicht vorhanden/keine Aussage.
    A (Jonas): ab 3 bullish = bullish, sonst bärisch. B: 4–5 bullish, 0–1 bärisch (bullish gezählt), sonst neutral."""
    bulls = sum(1 for v in votes if v == 1)
    have = sum(1 for v in votes if v is not None)
    if have < 5:
        return f"unvollständig ({have}/5 Modelle)"
    if rule == "A":
        return "bullish" if bulls >= 3 else "bärisch"
    return "bullish" if bulls >= 4 else ("bärisch" if bulls <= 1 else "neutral")


def orderbook_inputs(tf: str = "1h", bars: int = 1500, key: str | None = None, end: int | None = None,
                     depth: str = "0,2", extras: bool = True) -> pd.DataFrame:
    """Bid/Ask-Ratio (Binance Spot, Tiefe `depth`, z. B. "0,2" = 0–2 %), optional Bot-Tracker-Delta und Slippage."""
    h = hb.Hyblock(key)
    end = end or int(time.time())
    start = end - hb.TF_SECONDS[tf] * bars
    out = {}
    try:
        for name, path, field, params in (
                ("ba_ratio", "bidAskRatio", ("bidAskRatio", "ratio", "value"),
                 dict(exchange=hb.SPOT_EX, depth=depth, marketTypes="all", advanceFilter="none")),
                ("bot_delta", "botTracker", ("delta",), dict(exchange=hb.PERP_EX, marketTypes="all",
                                                            advanceFilter="none")),
                ("slippage", "slippage", ("max", "averageMax"), dict(exchange=hb.PERP_EX, marketTypes="all",
                                                                     tradeType="all", advanceFilter="none"))):
            if not extras and name != "ba_ratio":
                continue
            try:
                d = _paged(h, path, tf, start, end, **params)
                v = _num(d, field)
                if v is not None:
                    out[name] = v
            except Exception:  # noqa: BLE001
                if name == "ba_ratio":
                    raise
        return pd.DataFrame(out).sort_index()
    finally:
        h.close()


def orderbuch(df: pd.DataFrame, thr: float = 0.4) -> pd.DataFrame:
    """Modell 2 (1h): Bid/Ask-Ratio > +thr = Long, < −thr = Short."""
    d = df.copy()
    d["sig_long"] = d["ba_ratio"] > thr
    d["sig_short"] = d["ba_ratio"] < -thr
    return d


def cvd_inputs(tf: str = "1h", bars: int = 1500, key: str | None = None, end: int | None = None) -> pd.DataFrame:
    """Volume Delta je Ordergrösse (Binance Perp): Kleine 0–10k, Wale 100k–10M und Gesamt.
    Findet die API die Grössen-Buckets nicht, bleibt nur «Gesamt» (attrs['fallback'] = True)."""
    h = hb.Hyblock(key)
    end = end or int(time.time())
    start = end - hb.TF_SECONDS[tf] * (bars + 48)
    try:
        retail, whale = hb.RETAIL_BUCKET, hb.WHALE_BUCKET      # 1,2,3 = 0–10k · 5,6 = 100k–10M
        out = {}
        for name, b, ex in (("vd_all", "all", hb.PERP_EX), ("vd_retail", retail, hb.PERP_EX),
                            ("vd_whale", whale, hb.PERP_EX), ("vd_spot", "all", hb.SPOT_EX)):
            if not b:
                continue
            try:
                d = _paged(h, "volumeDelta", tf, start, end, exchange=ex, bucket=b, advanceFilter="none")
                v = _num(d, ("volumeDelta", "delta", "value"))
                if v is not None:
                    out[name] = v
            except Exception:  # noqa: BLE001
                if name == "vd_all":
                    raise
        df = pd.DataFrame(out).sort_index()
        df.attrs.update(retail_bucket=retail, whale_bucket=whale, fallback="vd_whale" not in df)
        return df
    finally:
        h.close()


def anchored(s: pd.Series) -> pd.Series:
    """Anchored CVD Daily: kumuliert, Neustart jeden Tag 00:00 UTC."""
    return s.fillna(0).groupby(s.index.floor("D")).cumsum()


def cvd_divergenz(df: pd.DataFrame, close: pd.Series, low: pd.Series, high: pd.Series,
                  thr: float = 0.02, win: int = 24, swing: int = 48, rsi_len: int = 14,
                  rsi_hi: float = 70, rsi_lo: float = 30) -> pd.DataFrame:
    """Modell 3 (1h) – drei Lesarten der CVD-Divergenz:
    A (zählt im Konsens, Hyblock-getestet): Kurs 24 h ≤ −thr & Wal-CVD 24 h > 0 → Long; Kurs ≥ +thr & Wal-CVD < 0 → Short.
    B Swing-Divergenz: Kurs macht neues 48-h-Tief, Wal-CVD 24 h aber kein neues Tief (höheres Tief) → Long; spiegelbildlich Short.
    C Wale gegen Kleine: Wale kaufen, Kleine verkaufen (24 h) → Long; umgekehrt Short (ohne Kursbedingung kein Vorteil).
    D CVD-RSI-Divergenz: RSI(14) des kumulierten CVD (alle Grössen) – Spot > 70 & Gesamt (Spot+Perp) < 30 → Short;
      Spot < 30 & Gesamt > 70 → Long.
    E CVD-RSI nach Ordergrösse: Kleine (0–10k) > 70 & Wale (100k–10M) < 30 → Long; Kleine < 30 & Wale > 70 → Short."""
    d = df.copy()
    w = d["vd_whale"] if "vd_whale" in d else d["vd_all"]
    d["whale24"] = w.rolling(win, min_periods=win).sum()
    if "vd_retail" in d:
        d["retail24"] = d["vd_retail"].rolling(win, min_periods=win).sum()
    d["ret24"] = close.reindex(d.index) / close.reindex(d.index).shift(win) - 1
    d["acvd_whale"] = anchored(w)
    if "vd_retail" in d:
        d["acvd_retail"] = anchored(d["vd_retail"])
    d["sig_long"] = (d["ret24"] <= -thr) & (d["whale24"] > 0)
    d["sig_short"] = (d["ret24"] >= thr) & (d["whale24"] < 0)
    lo, hi = low.reindex(d.index), high.reindex(d.index)
    new_low = lo <= lo.rolling(swing, min_periods=swing).min()
    new_high = hi >= hi.rolling(swing, min_periods=swing).max()
    prev_min = d["whale24"].shift(1).rolling(swing - 1, min_periods=swing // 2).min()
    prev_max = d["whale24"].shift(1).rolling(swing - 1, min_periods=swing // 2).max()
    d["sw_long"] = new_low & (d["whale24"] > prev_min)
    d["sw_short"] = new_high & (d["whale24"] < prev_max)
    if "retail24" in d:
        d["wr_long"] = (d["whale24"] > 0) & (d["retail24"] < 0)
        d["wr_short"] = (d["whale24"] < 0) & (d["retail24"] > 0)
    if "vd_spot" in d:   # D: CVD-RSI-Divergenz wie Hyblock «Cumulative CVD RSI 14» (alle Ordergrössen)
        d["rsi_spot"] = hb.rsi(d["vd_spot"].fillna(0).cumsum(), rsi_len)
        d["rsi_all"] = hb.rsi((d["vd_spot"].fillna(0) + d["vd_all"].fillna(0)).cumsum(), rsi_len)
        d["rd_short"] = (d["rsi_spot"] > rsi_hi) & (d["rsi_all"] < rsi_lo)   # Spot kauft, Gesamtmarkt (Perps) verkauft
        d["rd_long"] = (d["rsi_spot"] < rsi_lo) & (d["rsi_all"] > rsi_hi)    # Spot verkauft, Gesamtmarkt kauft
    if "vd_retail" in d and "vd_whale" in d:   # E: CVD-RSI nach Ordergrösse – Kleine 0–10k vs. Wale 100k–10M
        d["rsi_retail"] = hb.rsi(d["vd_retail"].fillna(0).cumsum(), rsi_len)
        d["rsi_whale"] = hb.rsi(d["vd_whale"].fillna(0).cumsum(), rsi_len)
        # Auf Jonas' Chart: an Hochs ist der RSI der Kleinen tief und der Wale hoch → Short; umgekehrt Long
        d["re_long"] = (d["rsi_retail"] > rsi_hi) & (d["rsi_whale"] < rsi_lo)
        d["re_short"] = (d["rsi_retail"] < rsi_lo) & (d["rsi_whale"] > rsi_hi)
    return d


def orderbuch_tag(df: pd.DataFrame, strong=(0.6, -0.45), weak=(0.4, -0.2), pct_lo: float = 10,
                  pct_win: int = 90) -> pd.DataFrame:
    """Modell 1d: starke Signale (Jonas' Filter) und die getesteten Schwellen (zählen im Konsens).
    Short braucht zusätzlich ein 90-Tage-Perzentil < 10: in Phasen, in denen die Ratio dauernd negativ ist
    (z. B. 2024), wäre < −0,2 sonst wochenlang Short, obwohl das für diese Zeit normal war."""
    d = df.copy()
    r = d["ba_ratio"]
    d["p90"] = _pct(r, pct_win)
    d["strong_long"], d["strong_short"] = r > strong[0], r < strong[1]
    d["abs_short"] = r < weak[1]                       # alte Regel, nur noch zum Vergleich
    d["sig_long"] = r > weak[0]
    d["sig_short"] = d["abs_short"] & (d["p90"] < pct_lo)
    return d


# ── Modell 7 (1h): Langfrist-Trend ──
TREND_SPAN = 147        # 21 Wochen in Tagen (≈ «Bull Market Support Band»)
TREND_BAND = 0.01       # ±1 % Puffer um die Linie gegen Hin-und-her


def trend_state(close: pd.Series, ema: pd.Series, band: float = TREND_BAND) -> pd.Series:
    st_ = pd.Series(np.nan, index=close.index)
    st_[close > ema * (1 + band)] = 1
    st_[close < ema * (1 - band)] = -1
    return st_.ffill().fillna(0)


def langfrist_trend(px: pd.DataFrame, daily: pd.DataFrame, span: int = TREND_SPAN,
                    band: float = TREND_BAND) -> pd.DataFrame:
    """px: Stundenkerzen (Index UTC), daily: Tageskerzen (Index UTC-Tag, Spalte close).
    Linie = EMA der Tagesschlusskurse über `span` Tage, nur aus abgeschlossenen Tagen (kein Blick in die Zukunft).
    Kurs > Linie + 1 % = Aufwärtstrend (Long), < Linie − 1 % = Abwärtstrend (Short), dazwischen bleibt der alte Zustand."""
    dc = daily["close"].sort_index()
    ema_d = dc.ewm(span=span, adjust=False, min_periods=span // 2).mean().shift(1)
    sma_d = dc.rolling(200, min_periods=150).mean().shift(1)
    d = px.copy()
    day = d.index.floor("D")
    d["ema"] = ema_d.reindex(day).to_numpy()
    d["sma200"] = sma_d.reindex(day).to_numpy()
    d["dist"] = d["close"] / d["ema"] - 1
    d["trend"] = trend_state(d["close"], d["ema"], band).where(d["ema"].notna(), 0)
    d["sig_long"], d["sig_short"] = d["trend"] == 1, d["trend"] == -1
    d["trend_age"] = d["trend"].groupby((d["trend"] != d["trend"].shift()).cumsum()).cumcount()
    return d


def bodentop_hourly(px: pd.DataFrame, bt: pd.DataFrame, min_score: int = 4, top_min: int = 4) -> pd.DataFrame:
    """Modell 7 (1h): Boden-&-Top-Tageswerte auf Stunden. Jeder Tag bekommt den Wert des Vortags (abgeschlossen).
    Nach dem letzten Tag der Tabelle wird weitergetragen (Daten kommen vom PC) – `stale_days` zeigt das Alter."""
    b = bt.sort_index().copy()
    b.index = b.index.floor("D")
    cols = [c for c in ("boden_score", "top_hitze", "boden", "boden_stark", "top_gier", "fg") if c in b]
    prev = b[cols].shift(1)
    prev.loc[b.index[-1] + pd.Timedelta(days=1)] = b[cols].iloc[-1]      # heute = Wert von gestern
    d = px.copy()
    day = d.index.floor("D")
    m = prev.reindex(prev.index.union(day.unique())).ffill().reindex(day)
    for c in cols:
        d[c] = m[c].to_numpy()
    d["stale_days"] = np.clip((day - (b.index[-1] + pd.Timedelta(days=1))).days.to_numpy(), 0, None)
    d["sig_long"] = d["boden_score"].fillna(0) >= min_score
    d["sig_short"] = (d["top_hitze"].fillna(0) >= top_min) & ~d["sig_long"]
    return d


def trend_daily(daily: pd.DataFrame, span: int = TREND_SPAN, band: float = TREND_BAND) -> pd.DataFrame:
    """Gleiche Regel auf Tageskerzen – für den Langzeit-Test im Modell."""
    d = daily.copy()
    d["ema"] = d["close"].ewm(span=span, adjust=False, min_periods=span // 2).mean().shift(1)
    d["trend"] = trend_state(d["close"], d["ema"], band).where(d["ema"].notna(), 0)
    d["sig_long"], d["sig_short"] = d["trend"] == 1, d["trend"] == -1
    return d


# ── Modell 8 (1h): Liquidations-Heatmap (eigene Schätzung aus Volumen, wie Hyblock sie beschreibt) ──
LEVERAGES = ((100, 0.10), (50, 0.20), (25, 0.30), (10, 0.25), (5, 0.15))   # Hebel, Anteil am Volumen
MAINT = 0.005           # Wartungsmarge → Liquidation etwas vor 1/Hebel


def liq_heatmap(px: pd.DataFrame, lookback: int = 720, bin_pct: float = 0.0025, near: float = 0.05,
                levs=LEVERAGES) -> dict:
    """Jede Stunde wird ihr Volumen (halb Long, halb Short) auf die Liquidationspreise der Hebel verteilt.
    Ein Level bleibt, bis der Kurs hindurchläuft (dann ist es «abgeholt») oder älter als `lookback` Stunden ist.
    Gibt Gitter (Preis × Zeit) für Long- und Short-Levels zurück und je Stunde die Summe in ±`near` um den Kurs."""
    close = px["close"].to_numpy(float)
    high, low = px["high"].to_numpy(float), px["low"].to_numpy(float)
    vol = (px["quote_volume"] if "quote_volume" in px else px["close"] * 0 + 1).to_numpy(float)
    n = len(close)
    lo_p, hi_p = np.nanmin(low) * 0.75, np.nanmax(high) * 1.35
    step = np.log1p(bin_pct)
    edges = np.exp(np.arange(np.log(lo_p), np.log(hi_p) + step, step))
    nb = len(edges) - 1
    grids = {}
    for side in ("long", "short"):
        g = np.zeros((nb, n + 1))
        for i in range(n - 1):
            fut = low[i + 1:] if side == "long" else high[i + 1:]
            run = np.minimum.accumulate(fut) if side == "long" else np.maximum.accumulate(fut)
            for lev, w in levs:
                price = close[i] * ((1 - 1 / lev + MAINT) if side == "long" else (1 + 1 / lev - MAINT))
                k = (np.searchsorted(-run, -price, side="left") if side == "long"
                     else np.searchsorted(run, price, side="left"))
                end = min(i + 1 + k, i + 1 + lookback, n)
                b = np.searchsorted(edges, price) - 1
                if 0 <= b < nb and end > i + 1:
                    size = vol[i] * w * 0.5
                    g[b, i + 1] += size
                    g[b, end] -= size
        grids[side] = np.cumsum(g, axis=1)[:, :n]
    cs_s = np.vstack([np.zeros(n), np.cumsum(grids["short"], axis=0)])
    cs_l = np.vstack([np.zeros(n), np.cumsum(grids["long"], axis=0)])
    t = np.arange(n)
    a = np.clip(np.searchsorted(edges, close) - 1, 0, nb)
    up = np.clip(np.searchsorted(edges, close * (1 + near)) - 1, 0, nb)
    dn = np.clip(np.searchsorted(edges, close * (1 - near)) - 1, 0, nb)
    above = cs_s[up, t] - cs_s[a, t]
    below = cs_l[a, t] - cs_l[dn, t]
    out = px.copy()
    out["liq_above"], out["liq_below"] = above, below
    tot = above + below
    out["imb"] = np.where(tot > 0, (above - below) / np.where(tot > 0, tot, 1), np.nan)
    return {"frame": out, "edges": edges, "long": grids["long"], "short": grids["short"]}


def heatmap_signal(d: pd.DataFrame, hi: float = 90, lo: float = 10, win: int = 336, warmup: int = 240) -> pd.DataFrame:
    """Ungleichgewicht (Short-Levels über – Long-Levels unter dem Kurs, je ±5 %) als 14-Tage-Perzentil.
    > 90 = deutlich mehr Short-Liquidität darüber → Kurs wird nach oben gezogen (Long). < 10 = Long-Liquidität
    darunter dominiert → nach unten (Short). Die ersten 10 Tage fehlen (Heatmap baut sich erst auf)."""
    out = d.copy()
    imb = out["imb"].copy()
    imb.iloc[:warmup] = np.nan
    out["p_imb"] = _pct(imb, win)
    out["sig_long"] = out["p_imb"] > hi
    out["sig_short"] = out["p_imb"] < lo
    return out


LIQ_PATHS = {"size": ("liqLevelsSize", "liquidationLevelsSize", "liqLevelSize", "liquidationLevelSize"),
             "count": ("liqLevelsCount", "liquidationLevelsCount", "liqLevelCount", "liquidationLevelCount")}


def _catalog_paths(h: hb.Hyblock, kind: str) -> list[str]:
    """Endpunkt-Namen aus /catalog, die nach Liquidation-Levels (size/count) aussehen."""
    import re
    try:
        js = h.get("catalog")
    except Exception:  # noqa: BLE001
        return []
    found: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str) and len(o) < 60:
            name = o.strip("/").split("/")[-1].split("?")[0]
            if re.search(r"liq\w*level", name, re.I) and kind in name.lower() and "heat" not in name.lower():
                found.append(name)
    walk(js)
    return list(dict.fromkeys(found))


def _delta_col(d: pd.DataFrame) -> pd.Series | None:
    """Delta = Long − Short aus der Antwort (Feld 'delta' oder aus Long-/Short-Feldern berechnet)."""
    if d.empty:
        return None
    for n in ("delta", "levelDelta", "sizeDelta", "countDelta"):
        if n in d:
            return pd.to_numeric(d[n], errors="coerce")
    lc = next((c for c in d.columns if "long" in c.lower()), None)
    sc = next((c for c in d.columns if "short" in c.lower()), None)
    if lc and sc:
        return pd.to_numeric(d[lc], errors="coerce") - pd.to_numeric(d[sc], errors="coerce")
    return None


def liqlevel_inputs(tf: str = "1h", bars: int = 1500, key: str | None = None, end: int | None = None) -> pd.DataFrame:
    """Liquidation-Level-Delta (Grösse und Anzahl), Binance Perp. attrs['info'] beschreibt, was gefunden wurde."""
    h = hb.Hyblock(key)
    end = end or int(time.time())
    start = end - hb.TF_SECONDS[tf] * (bars + PCT_WIN)
    out, info = {}, {}
    try:
        cat: dict[str, list[str]] = {}
        for kind, paths in LIQ_PATHS.items():
            cat[kind] = _catalog_paths(h, kind)
            for path in list(dict.fromkeys(cat[kind] + list(paths))):
                try:
                    d = _paged(h, path, tf, start, end, exchange=hb.PERP_EX)
                except Exception as exc:  # noqa: BLE001
                    info[path] = str(exc)[:120]
                    continue
                s = _delta_col(d)
                info[path] = f"Felder: {list(d.columns)[:8]}" if s is None else "ok"
                if s is not None:
                    out[f"{kind}_delta"] = s
                    break
        if not out:
            raise RuntimeError(f"Liquidation-Levels nicht abrufbar. Katalog: {cat} · Versuche: {info}")
        df = pd.DataFrame(out).sort_index()
        df.attrs["info"] = info
        return df
    finally:
        h.close()


def liqlevels(df: pd.DataFrame, hi: float = 95, lo: float = 5) -> pd.DataFrame:
    """Modell 4 (1h): Grössen-Delta (sonst Anzahl-Delta) als 30-Tage-Perzentil.
    > hi = überlongt → Short (rot, getestet); < lo = übershortet → Long (grün, getestet ohne Vorteil)."""
    d = df.copy()
    base = "size_delta" if "size_delta" in d else "count_delta"
    d["p_liq"] = _pct(d[base])
    d["sig_short"] = d["p_liq"] > hi
    d["sig_long"] = d["p_liq"] < lo
    return d


# ── Konsens (Punkte) ──
# je Modell: Gewicht Long, Gewicht Short, wie lange ein Signal aktiv bleibt (Stunden) – nach dem Test-Vorteil gewählt
WEIGHTS: dict[str, tuple[float, float, int]] = {
    "kapitulation_1h": (1, 0, 12),    # schneller Bounce, Stunden bis 1 Tag
    "orderbuch_1h": (1, 1, 4),        # schwacher Vorteil über Stunden
    "cvd_div_1h": (2, 2, 24),         # stärkstes Modell, 1–3 Tage
    "liqlevels_1h": (1, 1, 24),
    "umr_1h": (1, 1, 12),
    "cvdrsi_1h": (0, 1, 12),
    "bodentop_1h": (2, 1, 1),         # Dauer-Zustand (Tageswert): Boden +2, Top −1 (Top im Test ohne Vorteil)
    "liqheat_1h": (1, 1, 12),
    "flush_1h": (2, 0, 12),
    "p2p_4h": (1, 0, 6),              # 4h: hold in 4h-Kerzen (6 = 24 Std.)
    "funding_4h": (1, 0, 18),
    "liqcount_4h": (1, 1, 6),
    "ob510_4h": (0, 1, 18),           # Panik-Ausverkauf → Bounce 1–3 Tage         # eigene Schätzung, noch ohne Langzeit-Test → 1 Punkt          # eigene Berechnung, noch ohne Langzeit-Test → 1 Punkt
    # Tag (Haltedauer in Tagen)
    "orderbuch_1d": (1, 1, 14),       # Bid/Ask-Ratio > +0,4 / < −0,2, Vorteil über Wochen
    "boden_1d": (2, 0, 30),           # Boden-Zone, stärkster Tages-Befund          # nur Short, noch ohne Langzeit-Test → 1 Punkt             # Regime-Wechsel; noch ohne Langzeit-Test → 1 Punkt       # Rot (Grün nur wenn eingeschaltet); hält lange an → nur 1 Punkt
}
EPISODIC = {"liqlevels_1h": 12, "cvdrsi_1h": 12, "liqheat_1h": 12}   # neue Phase erst nach 12 Std. ohne Signal
THRESHOLD = 3          # kein Modell allein erreicht 3 Punkte → es braucht immer mindestens zwei Modelle
THRESHOLD_4H = 2       # 4h hat nur vier 1-Punkt-Modelle → ±2 mit mind. zwei Modellen
LONG_THRESHOLD_1H = 4  # Long im 1h braucht mehr (Long schlug im fallenden Markt zu früh zu)
MIN_MODELS = 2


def _starts(s: pd.Series, gap: int) -> pd.Series:
    b = s.astype(bool)
    return (b & ~b.shift(1, fill_value=False).rolling(gap, min_periods=1).max().astype(bool)).astype(float)


def long_confirm(d: pd.DataFrame, look: int = 24, min_age: int = 3, ema: int = 12) -> pd.Series:
    """Kurs-Bestätigung für Long: kein neues 24-Std.-Tief in den letzten `min_age` Stunden UND Schlusskurs über
    der 12-Std.-EMA. Verhindert Longs ins fallende Messer – der Kurs muss erst aufhören zu fallen."""
    low = d["low"] if "low" in d else d["close"]
    new_low = low <= low.rolling(look, min_periods=1).min()
    age = new_low.groupby(new_low.cumsum()).cumcount()          # Stunden seit dem letzten neuen Tief
    above = d["close"] > d["close"].ewm(span=ema, adjust=False).mean()
    return (age >= min_age) & above


def konsens_score(series: dict[str, pd.DataFrame], liq_green: bool = False,
                  threshold: float = THRESHOLD, long_threshold: float | None = None,
                  confirm_long: bool = False) -> pd.DataFrame:
    """Punkte-Konsens: jedes Modell gibt +Gewicht (Long aktiv), −Gewicht (Short aktiv) oder 0.
    Ein Signal bleibt `hold` Stunden aktiv. Grün: Summe ≥ +threshold UND mind. MIN_MODELS Modelle long;
    rot spiegelbildlich."""
    frames = {k: v for k, v in series.items() if k in WEIGHTS and v is not None and len(v)}
    if not frames:
        return pd.DataFrame()
    idx = pd.DatetimeIndex(sorted(set().union(*[f.index for f in frames.values()])))
    # nur dort rechnen, wo ALLE Modelle Daten haben – sonst zählt z. B. die Boden-Zone allein (vor Hyblock-Start)
    start = max(f.index.min() for f in frames.values())
    end = min(f.index.max() for f in frames.values())
    idx = idx[(idx >= start) & (idx <= end)]
    out = pd.DataFrame(index=idx)
    for c in ("open", "high", "low", "close"):
        for f in frames.values():
            if c in f:
                out[c] = f[c].reindex(idx) if c not in out else out[c].fillna(f[c].reindex(idx))
    out["score"] = 0.0
    out["n_long"] = 0
    out["n_short"] = 0
    for k, f in frames.items():
        wl, ws, hold = WEIGHTS[k]
        if k == "liqlevels_1h" and not liq_green:
            wl = 0
        sl = f["sig_long"].reindex(idx).fillna(False).astype(float) if "sig_long" in f else pd.Series(0.0, index=idx)
        ss = f["sig_short"].reindex(idx).fillna(False).astype(float) if "sig_short" in f else pd.Series(0.0, index=idx)
        if k in EPISODIC:              # Zustands-Signal: nur ab Beginn einer Phase zählen, nicht die ganze Dauer
            sl, ss = _starts(sl, EPISODIC[k]), _starts(ss, EPISODIC[k])
        al = sl.rolling(hold, min_periods=1).max()
        as_ = ss.rolling(hold, min_periods=1).max()
        out[f"p_{k}"] = wl * al - ws * as_
        out["score"] += out[f"p_{k}"]
        out["n_long"] += (out[f"p_{k}"] > 0).astype(int)
        out["n_short"] += (out[f"p_{k}"] < 0).astype(int)
    lt = threshold if long_threshold is None else long_threshold
    out["kons_long_raw"] = (out["score"] >= threshold) & (out["n_long"] >= MIN_MODELS)
    out["kons_long"] = (out["score"] >= lt) & (out["n_long"] >= MIN_MODELS)
    if confirm_long and "close" in out:
        out["long_ok"] = long_confirm(out)
        out["kons_long"] &= out["long_ok"]
    out["kons_short"] = (out["score"] <= -threshold) & (out["n_short"] >= MIN_MODELS)
    return out


def umr(px: pd.DataFrame) -> pd.DataFrame:
    """Modell 5 (1h): Universal Momentum Regime. px braucht open/high/low/close."""
    from src.crypto.mtf_prob import momentum_regime
    d = px.copy()
    reg, ch = momentum_regime(d)
    d["regime"], d["change"] = reg, ch
    d["sig_long"] = ch & (reg == 1)
    d["sig_short"] = ch & (reg == -1)
    d["regime_age"] = reg.groupby((reg != reg.shift()).cumsum()).cumcount()
    return d


def boden_zone(d: pd.DataFrame) -> pd.DataFrame:
    """Modell 2 (1d): Boden-Zone aus der Boden-&-Top-Tabelle (Spalten boden, boden_stark, top_gier, close, fg)."""
    out = d.copy()
    out["sig_long"] = out["boden"].fillna(False).astype(bool)
    out["sig_short"] = False
    return out
