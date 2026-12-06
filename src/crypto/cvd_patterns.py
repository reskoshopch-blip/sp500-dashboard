"""CVD-Muster (1h): erkennt Orderflow-Muster aus Hyblock-Daten und prüft, was danach passiert ist.

Alle Regeln sind VOR dem Test festgelegt (aus den Chart-Beispielen), nur Vergangenheit, z-Werte rollend über 30 Tage.
Einstieg zur Eröffnung der nächsten Kerze, feste Haltedauer, Kosten wie im Audit, Vergleich gegen Zufall.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.crypto import audit as au

ZWIN = 720          # 30 Tage
GAP_DEFAULT = 24

# key: (Name, Richtung, Haltedauer h, Beschreibung)
PATTERNS = {
    "verteilung": ("Verteilung", "Short", 72,
                   "Wale verkaufen 72 h (z ≤ −1), Retail kauft, Kurs hält sich oben (≤ 3 % unter 7-T.-Hoch)"),
    "akkumulation": ("Akkumulation", "Long", 72,
                     "Wale kaufen 72 h (z ≥ 1), Retail verkauft, Kurs unten (≤ 3 % über 7-T.-Tief)"),
    "verteilung_lang": ("Verteilung lang (Ausdauer)", "Short", 72,
                        "Wale verkaufen 7 Tage netto UND in ≥ 70 % der Stunden ist ihr 24-h-CVD negativ, Retail kauft "
                        "7 Tage netto, Kurs seitwärts (7-T.-Spanne ≤ 10 %) und ≤ 5 % unter dem 30-T.-Hoch"),
    "akkumulation_lang": ("Akkumulation lang (Ausdauer)", "Long", 72,
                          "Spiegelbild: Wale kaufen 7 Tage netto und in ≥ 70 % der Stunden, Retail verkauft, Kurs "
                          "seitwärts (≤ 10 %) und ≤ 5 % über dem 30-T.-Tief"),
    "falle": ("Wal-Falle (Pump & Ausstieg)", "Short", 24,
              "In den letzten 18 h Wal-Kaufschub (6 h z ≥ 2) mit Kurs +1,5 %, jetzt verkaufen Wale (6 h z ≤ −1,5)"),
    "falle_bear": ("Wal-Falle unten (Dump & Einstieg)", "Long", 24,
                   "In den letzten 18 h Wal-Verkaufsschub (6 h z ≤ −2) mit Kurs −1,5 %, jetzt kaufen Wale (z ≥ 1,5)"),
    "kapitulation": ("Kapitulation", "Long", 72,
                     "OI bricht ein (6 h z ≤ −2,5), Long-Liquidationen (z ≥ 2,5), Market Orders (z ≥ 2), Kurs 24 h ≤ −5 %"),
    "trend_ok": ("Trend mit Walen", "Long", 24,
                 "Wale kaufen 24 h (z ≥ 1), OI steigt, Kurs 24 h ≥ +2 %"),
    "spot_perp": ("Spot kauft, Perp verkauft", "Long", 24,
                  "Spot-CVD 24 h z ≥ 1,5 und Perp-CVD (alle) z ≤ −1"),
    "perp_spot": ("Perp kauft, Spot verkauft", "Short", 24,
                  "Perp-CVD 24 h z ≥ 1,5 und Spot-CVD z ≤ −1"),
    "cvd_div": ("CVD-Divergenz (Audit-Gewinner)", "Long", 24,
                "Kurs 24 h ≤ −2 % und Wal-CVD 24 h > 0 – das einzige Modell, das das Audit überstanden hat"),
}


def _z(s: pd.Series) -> pd.Series:
    r = s.rolling(ZWIN, min_periods=240)
    return (s - r.mean()) / r.std()


def detect(df: pd.DataFrame) -> pd.DataFrame:
    """df (1h): open, high, low, close, vd_whale, vd_retail, vd_all, vd_spot, oi_delta, liq_long, mo_total."""
    d = df.copy()
    c = d["close"]
    has = lambda *cols: all(x in d and d[x].notna().any() for x in cols)  # noqa: E731
    s = {}
    if has("vd_whale"):
        w = d["vd_whale"].fillna(0)
        d["w6z"] = _z(w.rolling(6).sum())
        d["w24"] = w.rolling(24).sum()
        d["w24z"] = _z(d["w24"])
        d["w72z"] = _z(w.rolling(72).sum())
        d["ret6"] = c / c.shift(6) - 1
        d["ret24"] = c / c.shift(24) - 1
        hi7, lo7 = d["high"].rolling(168).max(), d["low"].rolling(168).min()
        if has("vd_retail"):
            r72 = d["vd_retail"].fillna(0).rolling(72).sum()
            s["verteilung"] = (d["w72z"] <= -1) & (r72 > 0) & (c >= hi7 * 0.97)
            s["akkumulation"] = (d["w72z"] >= 1) & (r72 < 0) & (c <= lo7 * 1.03)
        if has("vd_retail"):
            r168 = d["vd_retail"].fillna(0).rolling(168).sum()
            w168 = w.rolling(168).sum()
            neg_share = (d["w24"] < 0).astype(float).rolling(168).mean()
            span7 = hi7 / lo7 - 1
            hi30, lo30 = d["high"].rolling(720).max(), d["low"].rolling(720).min()
            s["verteilung_lang"] = (w168 < 0) & (neg_share >= 0.7) & (r168 > 0) & (span7 <= 0.10) & \
                                   (c >= hi30 * 0.95)
            s["akkumulation_lang"] = (w168 > 0) & (neg_share <= 0.3) & (r168 < 0) & (span7 <= 0.10) & \
                                     (c <= lo30 * 1.05)
        burst_up = ((d["w6z"] >= 2) & (d["ret6"] >= 0.015)).astype(float).rolling(18).max().shift(1) > 0
        burst_dn = ((d["w6z"] <= -2) & (d["ret6"] <= -0.015)).astype(float).rolling(18).max().shift(1) > 0
        s["falle"] = burst_up & (d["w6z"] <= -1.5)
        s["falle_bear"] = burst_dn & (d["w6z"] >= 1.5)
        s["cvd_div"] = (d["ret24"] <= -0.02) & (d["w24"] > 0)
        if has("oi_delta"):
            s["trend_ok"] = (d["w24z"] >= 1) & (d["oi_delta"].rolling(24).sum() > 0) & (d["ret24"] >= 0.02)
    if has("oi_delta", "liq_long", "mo_total"):
        d["oi6z"] = _z(d["oi_delta"].fillna(0).rolling(6).sum())
        d["liq6z"] = _z(d["liq_long"].fillna(0).rolling(6).sum())
        d["mo6z"] = _z(d["mo_total"].fillna(0).rolling(6).sum())
        s["kapitulation"] = (d["oi6z"] <= -2.5) & (d["liq6z"] >= 2.5) & (d["mo6z"] >= 2) & \
                            (c / c.shift(24) - 1 <= -0.05)
    if has("vd_spot", "vd_all"):
        sz = _z(d["vd_spot"].fillna(0).rolling(24).sum())
        pz = _z(d["vd_all"].fillna(0).rolling(24).sum())
        s["spot_perp"] = (sz >= 1.5) & (pz <= -1)
        s["perp_spot"] = (pz >= 1.5) & (sz <= -1)
    for k, v in s.items():
        d[f"sig_{k}"] = v.fillna(False).astype(bool)
    return d


def stats(d: pd.DataFrame, kw: dict | None = None) -> pd.DataFrame:
    """Zahlentabelle je Muster: Trades, Treffer + KI, Ø netto, p vs. Zufall, beide Hälften, Urteil."""
    kw = kw or {}
    px = d[["open", "high", "low", "close"]].dropna()
    days = (px.index[-1] - px.index[0]) / pd.Timedelta(days=1) if len(px) > 1 else 0
    mid = px.index[0] + (px.index[-1] - px.index[0]) / 2
    rows = []
    for k, (name, side, hold, _desc) in PATTERNS.items():
        if f"sig_{k}" not in d:
            rows.append({"Muster": name, "Richtung": side, "Haltedauer": f"{hold} h", "Trades": 0,
                         "Urteil": "– Daten fehlen", "key": k})
            continue
        r, tr = au.evaluate(name, d[f"sig_{k}"].reindex(px.index), px, side, hold, **kw)
        h1 = tr[tr["Signal"] < mid]["netto"] if len(tr) else pd.Series(dtype=float)
        h2 = tr[tr["Signal"] >= mid]["netto"] if len(tr) else pd.Series(dtype=float)
        n, p, avg = r["Trades"], r.get("p vs. Zufall", np.nan), r.get("Ø netto", np.nan)
        both = len(h1) >= 5 and len(h2) >= 5 and h1.mean() > 0 and h2.mean() > 0
        if n < 20:
            verdict = "– zu wenig Fälle"
        elif both and np.isfinite(p) and p < 0.05 and avg > 0:
            verdict = "✅ funktioniert"
        elif both and avg > 0:
            verdict = "🟡 positiv, nicht signifikant"
        else:
            verdict = "❌ kein Vorteil"
        rows.append({"Muster": name, "Richtung": side, "Haltedauer": f"{hold} h", "Trades": n,
                     "Treffer": r.get("Trefferquote"), "KI 95 % von": r.get("KI 95 % von"),
                     "KI 95 % bis": r.get("KI 95 % bis"), "Ø netto": avg, "Ø Zufall": r.get("Ø Zufall"),
                     "p vs. Zufall": p, "1. Hälfte Ø": h1.mean() if len(h1) else np.nan,
                     "2. Hälfte Ø": h2.mean() if len(h2) else np.nan, "Profit Factor": r.get("Profit Factor"),
                     "Max. Drawdown": r.get("Max. Drawdown"), "Urteil": verdict, "key": k})
    out = pd.DataFrame(rows)
    out.attrs["days"] = days
    return out


def trades(d: pd.DataFrame, key: str, kw: dict | None = None) -> pd.DataFrame:
    name, side, hold, _ = PATTERNS[key]
    px = d[["open", "high", "low", "close"]].dropna()
    return au.trades(d[f"sig_{key}"].reindex(px.index), px, side, hold, **(kw or {}))


def active(d: pd.DataFrame, look: int = 6) -> dict[str, pd.Timestamp | None]:
    out = {}
    for k in PATTERNS:
        col = f"sig_{k}"
        if col not in d:
            continue
        rec = d[col].iloc[-look:]
        out[k] = rec[rec].index[-1] if rec.any() else None
    return out


def load(days: int = 730, key: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Lädt 1h-Kurse + Hyblock-Orderflow über `days` Tage (für die App; hier im Container nicht erreichbar)."""
    from src.crypto import konsens as ks
    from src.crypto.audit_data import _px
    err: dict = {}
    px = _px("1h", days)[["open", "high", "low", "close"]]
    bars = days * 24
    parts = [px]
    for nm, fn in (("CVD", lambda: ks.cvd_inputs("1h", bars, key)),
                   ("OI/Liqs/Market Orders", lambda: ks.hyblock_inputs("1h", bars, key))):
        try:
            parts.append(fn())
        except Exception as exc:  # noqa: BLE001
            err[nm] = str(exc)[:200]
    df = pd.concat(parts, axis=1).loc[px.index]
    return df, err
