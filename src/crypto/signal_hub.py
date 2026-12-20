"""Signal-Zentrale: sammelt den Long-Zustand ALLER Modelle auf einem Stunden-Raster und zählt, wie viele bullish sind.

Regel VOR dem Test festgelegt (Jonas, 08.12.2026: «immer wenn viele Modelle bullish sind → Telegram-Nachricht»):
  7 Stimmen (je 1 Punkt, keine Gewichte – nichts angepasst):
    k1h   Konsens 1h grün (Long-Filter an: ≥ +4 Punkte, mind. 2 Modelle, Kurs bestätigt)
    k4h   Konsens 4h grün (≥ +2 Punkte, mind. 2 Modelle)
    lf    Long-Finder 4h-Kombi (≥ 2 Long-Signale in 24 h)
    bids  Akkumulations-Scalp «Bids fangen den Fall», ruhige Phase (in den letzten 4 h)
    wale  Akkumulations-Scalp «Wale kaufen den Dip», ruhige Phase (in den letzten 4 h)
    acc   Top-Trader-Setup «Kurs ↓ · Konten shorten» (in den letzten 24 h)
    phase Marktphase (Vortag) = Kapitulation oder bullische Akkumulation
  ALARM: mindestens 3 der 7 Stimmen bullish. Neue Episode frühestens 24 h nach der letzten.
  Test: Long ab der nächsten Stunde, 24 h bzw. 3 Tage halten, mit Kosten, gegen Zufall, beide Hälften.
Ergänzt 08.12.2026 (Jonas: «die besten Sachen sollen bullish oder bärisch Nachricht schicken»), ebenfalls vorher fixiert:
  BÄRISCH-ALARM: mindestens 3 der 5 bärischen Stimmen (Konsens 1h rot, Konsens 4h rot, Kurs ↑ · Wale verkaufen,
    Kurs ↓ · Wale steigen aus, Marktphase Verteilung/Abwärtstrend). Test: Short 24 h / 3 Tage.
  TOP-SIGNALE: sofortige Nachricht, sobald ein Modell neu anschlägt, das im eigenen Backtest ✅ bestanden hat
    (Long-Finder 4h-Kombi: p 0,001, beide Hälften +; Bids fangen den Fall ruhig 4 h: p 0,006, beide Hälften +).
    Short-Modelle kommen erst dazu, wenn sie im Test auf dieser Seite ✅ zeigen.
Ohne Blick in die Zukunft: eine 4h-Kerze zählt erst ab ihrem Schluss, ein Tageswert erst ab dem Folgetag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.crypto import audit as au

VOTES = {
    "k1h": "Konsens 1h grün",
    "k4h": "Konsens 4h grün",
    "lf": "Long-Finder 4h-Kombi",
    "bids": "Bids fangen den Fall (ruhig)",
    "wale": "Wale kaufen den Dip (ruhig)",
    "acc": "Kurs ↓ · Konten shorten",
    "phase": "Marktphase Kapitulation/Akkumulation",
}
BEAR = {"k1h_s": "Konsens 1h rot", "k4h_s": "Konsens 4h rot", "pos_s": "Kurs ↑ · Wale verkaufen",
        "flush_s": "Kurs ↓ · Wale steigen aus", "phase_s": "Marktphase Verteilung/Abwärtstrend"}
BEAR_MIN = 3
TOP = {"v_lf": ("🟢 LONG", "Long-Finder 4h-Kombi", "✅ Backtest: 67 % Treffer, Ø +2,0 % in 3 Tagen nach Kosten"),
       "v_bids": ("🟢 LONG-SCALP", "Bids fangen den Fall (ruhig)", "✅ Backtest: 52 % Treffer, Ø +0,04 % in 4 Std. "
                  "nach Kosten – dünn, nur mit Limit-Order")}
ALARM_MIN = 3
GAP = 24
HOLDS = (24, 72)


def _hourly(sig: pd.Series, grid: pd.DatetimeIndex, bar: pd.Timedelta, active_h: int = 1) -> pd.Series:
    """Signal beliebiger Kerzenlänge → Stunden-Raster. Gilt ab Kerzenschluss, bleibt `active_h` Stunden aktiv."""
    if sig is None or not len(sig):
        return pd.Series(False, index=grid)
    s = sig.fillna(False).astype(bool)
    idx = pd.DatetimeIndex(s.index)
    s.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")   # Tageswerte kommen ohne Zeitzone
    s.index = s.index + bar - pd.Timedelta(1, "ns")            # Stunde, in der die Kerze schliesst
    s = s.groupby(s.index.floor("h")).max()
    s = s.reindex(s.index.union(grid)).sort_index()
    if active_h > 1:
        s = s.fillna(False).astype(float).rolling(f"{active_h}h", min_periods=1).max().astype(bool)
    else:
        s = s.ffill().fillna(False).astype(bool)
    return s.reindex(grid).fillna(False).astype(bool)


def collect(days: int = 365, key: str | None = None, bt: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Lädt alle Modelle und gibt (Stunden-Tabelle mit v_*-Spalten, Infos/Fehler)."""
    from src.crypto import accum_scalp as az
    from src.crypto import audit_data as ad
    from src.crypto import konsens as ks
    from src.crypto import long_finder as lf
    from src.crypto import market_phase as mp
    from src.crypto import positioning as ps
    info: dict = {}
    r1 = ad.build_1h(days, key, bt)
    info.update({f"1h · {k}": v for k, v in r1["errors"].items()})
    px = r1["px"]
    px = px[px.index + pd.Timedelta(hours=1) <= pd.Timestamp.now(tz="UTC")]   # nur geschlossene Stunden-Kerzen
    grid = px.index
    out = px.copy()
    H, H4, D = pd.Timedelta(hours=1), pd.Timedelta(hours=4), pd.Timedelta(days=1)

    _models(out, r1["series"], grid, H)
    k1 = ks.konsens_score(r1["series"], False, threshold=ks.THRESHOLD, long_threshold=ks.LONG_THRESHOLD_1H,
                          confirm_long=True)
    out["v_k1h"] = _hourly(k1["kons_long"], grid, H) if len(k1) else False
    out["b_k1h_s"] = _hourly(k1["kons_short"], grid, H) if len(k1) else False

    def safe(name, fn):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            info[name] = str(exc)[:200]
            return None

    r4 = safe("4h-Konsens", lambda: ad.build_4h(days, key))
    k4 = ks.konsens_score(r4["series"], False, threshold=ks.THRESHOLD_4H) if r4 else pd.DataFrame()
    if r4:
        _models(out, r4["series"], grid, H4)
    out["v_k4h"] = _hourly(k4["kons_long"], grid, H4) if len(k4) else False
    out["b_k4h_s"] = _hourly(k4["kons_short"], grid, H4) if len(k4) else False

    lfd = safe("Long-Finder", lambda: lf.build(lf.fetch(days, key)[0]))
    out["v_lf"] = _hourly(lfd["sig_combo"], grid, H4) if lfd is not None else False

    def _m15():
        df, inf = az.fetch(days, key)
        info.update({f"15m · {k}": v for k, v in inf.items() if "429" in str(v) or k == "bid_ask"})
        return df
    m15 = safe("15m-Daten", _m15)
    Q = pd.Timedelta(minutes=15)
    if m15 is not None:
        a = az.build(m15)
        p = ps.build(m15)
        out["v_bids"] = _hourly(a["sig_bids_r"], grid, Q, 4)
        out["v_wale"] = _hourly(a["sig_wale_r"], grid, Q, 4)
        out["v_acc"] = _hourly(p["sig_long_acc"], grid, Q, 24)
        out["b_pos_s"] = _hourly(p["sig_short_pos"], grid, Q, 24)
        out["b_flush_s"] = _hourly(p["sig_flush"], grid, Q, 24)
    else:
        for c in ("v_bids", "v_wale", "v_acc", "b_pos_s", "b_flush_s"):
            out[c] = False

    def _phase():
        df, _e = mp.fetch(max(days + 400, 700), key)
        return mp.phases(mp.features(df))
    ph = safe("Marktphasen", _phase)
    if ph is not None:
        out["v_phase"] = _hourly(ph["phase"].isin(["kapitulation", "akkumulation"]), grid, D)
        out["b_phase_s"] = _hourly(ph["phase"].isin(["verteilung", "trend_ab"]), grid, D)
    else:
        out["v_phase"] = out["b_phase_s"] = False
    return score(out), info


def _models(out: pd.DataFrame, series: dict, grid: pd.DatetimeIndex, bar: pd.Timedelta) -> None:
    """Zustand jedes Einzelmodells (Long/Short aktiv inkl. Haltedauer wie im Konsens) → Spalten m_<key>_l / m_<key>_s."""
    from src.crypto import konsens as ks
    for key, f in series.items():
        hold = ks.WEIGHTS.get(key, (1, 1, 1))[2]
        for side, col in (("l", "sig_long"), ("s", "sig_short")):
            if col not in f:
                continue
            act = f[col].fillna(False).astype(float).rolling(max(hold, 1), min_periods=1).max().astype(bool)
            out[f"m_{key}_{side}"] = _hourly(act, grid, bar)


def model_names() -> dict[str, str]:
    from src.crypto import konsens as ks
    return {m.key: f"{m.name} ({m.tf})" for m in ks.MODELS}


def model_states(d: pd.DataFrame) -> dict[str, str]:
    """Aktueller Zustand JEDES Modells: 'long' / 'short' / 'neutral' (Einzelmodelle + Zentrale-Stimmen)."""
    last = d.iloc[-1]
    names = model_names()
    out: dict[str, str] = {}
    keys = sorted({c[2:-2] for c in d.columns if c.startswith("m_") and c[-2:] in ("_l", "_s")})
    for k in keys:
        lg, sh_ = bool(last.get(f"m_{k}_l", False)), bool(last.get(f"m_{k}_s", False))
        out[names.get(k, k)] = "long" if lg and not sh_ else "short" if sh_ and not lg else "neutral"
    extra = {"v_lf": VOTES["lf"], "v_bids": VOTES["bids"], "v_wale": VOTES["wale"], "v_acc": VOTES["acc"],
             "b_pos_s": BEAR["pos_s"], "b_flush_s": BEAR["flush_s"]}
    for c, name in extra.items():
        if c in d:
            out[name] = ("long" if c.startswith("v_") else "short") if bool(last[c]) else "neutral"
    if "v_phase" in d and "b_phase_s" in d:
        out["Marktphase (Tag)"] = "long" if bool(last["v_phase"]) else "short" if bool(last["b_phase_s"]) else \
            "neutral"
    out["Konsens 1h"] = "long" if bool(last.get("v_k1h", False)) else "short" if bool(last.get("b_k1h_s", False)) \
        else "neutral"
    out["Konsens 4h"] = "long" if bool(last.get("v_k4h", False)) else "short" if bool(last.get("b_k4h_s", False)) \
        else "neutral"
    return out


ICON = {"long": "🟢 LONG", "short": "🔴 SHORT", "neutral": "⚪ neutral"}


def flips(prev: dict[str, str], cur: dict[str, str]) -> list[tuple[str, str, str]]:
    """Welche Modelle haben seit dem letzten Lauf gewechselt? (Name, vorher, jetzt) – erster Lauf: keine."""
    if not prev:
        return []
    return [(n, prev.get(n, "neutral"), st) for n, st in cur.items() if st != prev.get(n, "neutral")]


def message_flips(s: dict, fl: list[tuple[str, str, str]]) -> str:
    order = {"long": 0, "short": 1, "neutral": 2}
    fl = sorted(fl, key=lambda x: order[x[2]])
    lines = [f"🔄 {len(fl)} Modell{'e' if len(fl) > 1 else ''} gewechselt", _head(s), ""]
    lines += [f"{ICON[now]}  {name}  (vorher {ICON[before].split(' ')[-1]})" for name, before, now in fl]
    lines += ["", f"Gesamt: {s['bull']}/{len(VOTES)} bullish · {s['bear']}/{len(BEAR)} bärisch",
              "Kein Finanzrat."]
    return "\n".join(lines)


def score(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for k in VOTES:
        d[f"v_{k}"] = d.get(f"v_{k}", False)
        d[f"v_{k}"] = d[f"v_{k}"].astype(bool) if isinstance(d[f"v_{k}"], pd.Series) else False
    for k in BEAR:
        if f"b_{k}" not in d:
            d[f"b_{k}"] = False
    d["bull"] = d[[f"v_{k}" for k in VOTES]].sum(axis=1).astype(int)
    d["bear"] = d[[f"b_{k}" for k in BEAR]].sum(axis=1).astype(int)
    d["alarm"] = d["bull"] >= ALARM_MIN
    d["alarm_bear"] = d["bear"] >= BEAR_MIN
    return d


def stats(d: pd.DataFrame) -> pd.DataFrame:
    px = d[["open", "high", "low", "close"]].dropna()
    if len(px) < 200:
        return pd.DataFrame()
    days = (px.index[-1] - px.index[0]) / pd.Timedelta(days=1)
    mid = px.index[0] + (px.index[-1] - px.index[0]) / 2
    rows = []
    cases = [("Long", "bull", lvl, len(VOTES), ALARM_MIN) for lvl in (2, ALARM_MIN, 4)] + \
            [("Short", "bear", lvl, len(BEAR), BEAR_MIN) for lvl in (2, BEAR_MIN, 4)]
    for side, col, lvl, tot, amin in cases:
        sig = (d[col] >= lvl).reindex(px.index).fillna(False)
        for hold in HOLDS:
            tr = au.trades(sig, px, side, hold, gap=GAP)
            r = au.metrics(tr, days)
            n, avg = r["Trades"], r.get("Ø netto", np.nan)
            p, z = au.random_p(px, side, hold, n, avg)
            h1 = tr.loc[tr["Signal"] < mid, "netto"] if n else pd.Series(dtype=float)
            h2 = tr.loc[tr["Signal"] >= mid, "netto"] if n else pd.Series(dtype=float)
            both = len(h1) >= 3 and len(h2) >= 3 and h1.mean() > 0 and h2.mean() > 0
            verdict = ("– zu wenig Fälle" if n < 10 else
                       "✅ funktioniert" if both and np.isfinite(p) and p < 0.05 and avg > 0 else
                       "🟡 positiv, nicht signifikant" if avg > 0 else "❌ kein Vorteil")
            rows.append({"Regel": f"≥ {lvl} von {tot} {'bullish' if side == 'Long' else 'bärisch'}" +
                         (" (Alarm)" if lvl == amin else " (nur Info)"), "Richtung": side,
                         "Halten": "1 Tag" if hold == 24 else "3 Tage", "Trades": n,
                         "Treffer": r.get("Trefferquote"), "Ø netto": avg, "Ø Zufall": z, "p vs. Zufall": p,
                         "1. Hälfte Ø": h1.mean() if len(h1) else np.nan,
                         "2. Hälfte Ø": h2.mean() if len(h2) else np.nan,
                         "Profit Factor": r.get("Profit Factor"), "Max. Drawdown": r.get("Max. Drawdown"),
                         "Urteil": verdict})
    return pd.DataFrame(rows)


def vote_stats(d: pd.DataFrame, hold: int = 72) -> pd.DataFrame:
    """Jede Stimme einzeln (zur Einordnung, gleiche Testlogik)."""
    px = d[["open", "high", "low", "close"]].dropna()
    days = (px.index[-1] - px.index[0]) / pd.Timedelta(days=1)
    rows = []
    items = [(f"v_{k}", n, "Long") for k, n in VOTES.items()] + [(f"b_{k}", n, "Short") for k, n in BEAR.items()]
    for c, name, side in items:
        tr = au.trades(d[c].reindex(px.index).fillna(False), px, side, hold, gap=GAP)
        r = au.metrics(tr, days)
        n, avg = r["Trades"], r.get("Ø netto", np.nan)
        p, z = au.random_p(px, side, hold, n, avg) if n else (np.nan, np.nan)
        rows.append({"Modell": name, "Richtung": side, "Episoden": n, "Treffer (3 T.)": r.get("Trefferquote"),
                     "Ø netto (3 T.)": avg, "Ø Zufall": z, "p vs. Zufall": p,
                     "Top-Signal": "📲" if c in TOP else "",
                     "jetzt": ("🟢" if side == "Long" else "🔴") if bool(d[c].iloc[-1]) else "–",
                     "Anteil Zeit aktiv": float(d[c].mean())})
    return pd.DataFrame(rows)


def trades(d: pd.DataFrame, hold: int = 72, lvl: int = ALARM_MIN, side: str = "Long") -> pd.DataFrame:
    px = d[["open", "high", "low", "close"]].dropna()
    col = "bull" if side == "Long" else "bear"
    return au.trades((d[col] >= lvl).reindex(px.index).fillna(False), px, side, hold, gap=GAP)


def latest(d: pd.DataFrame) -> dict:
    last = d.iloc[-1]
    return {"t": d.index[-1], "close": float(last["close"]), "bull": int(last["bull"]), "bear": int(last["bear"]),
            "on": [VOTES[k] for k in VOTES if bool(last[f"v_{k}"])],
            "bear_on": [BEAR[k] for k in BEAR if bool(last[f"b_{k}"])],
            "top": [c for c in TOP if bool(last[c])]}


def _head(s: dict) -> str:
    t = s["t"].tz_convert("Europe/Zurich") + pd.Timedelta(hours=1)
    return f"Kurs {s['close']:,.0f} $ · Stand {t:%d.%m. %H:%M} (Zürich)".replace(",", "'")


FOOT = "→ Chart prüfen (deine TA entscheidet). Kein Finanzrat."


def message(s: dict) -> str:
    lines = [f"🟢 BULLISH: {s['bull']} von {len(VOTES)} Modellen", _head(s), ""]
    lines += [f"✅ {x}" for x in s["on"]]
    if s["bear_on"]:
        lines += ["", "Dagegen:"] + [f"🔴 {x}" for x in s["bear_on"]]
    return "\n".join(lines + ["", FOOT])


def message_bear(s: dict) -> str:
    lines = [f"🔴 BÄRISCH: {s['bear']} von {len(BEAR)} Modellen", _head(s), ""]
    lines += [f"🔻 {x}" for x in s["bear_on"]]
    if s["on"]:
        lines += ["", "Dagegen:"] + [f"🟢 {x}" for x in s["on"]]
    return "\n".join(lines + ["", "→ keine neuen Longs / Short-Setups prüfen. Kein Finanzrat."])


def message_top(s: dict, col: str) -> str:
    tag, name, proof = TOP[col]
    return "\n".join([f"{tag} · Top-Signal: {name}", _head(s), proof,
                      f"Gesamt: {s['bull']}/{len(VOTES)} bullish · {s['bear']}/{len(BEAR)} bärisch", "", FOOT])
