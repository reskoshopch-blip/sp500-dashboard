"""Margin Lending Ratio (Hyblock) als konträrer Positionierungs-Indikator.

Idee: Hoch = Margin-Trader leihen Dollar, um BTC zu kaufen (Longs überfüllt) → Gefahr.
      Tief = sie leihen BTC, um zu shorten (Shorts überfüllt) → Rückenwind für Longs.
Regeln VORHER festgelegt: Perzentil der letzten 365 Tage, Wert vom Vortag (nur Vergangenheit),
tief < 10 · hoch > 90. Hyblock-Test 12/2026 (2 J., Tage): tief → 30 T. 78 % höher (normal 49 %),
hoch → 30 T. 19 % höher. Liegt bewusst NICHT in konsens.py (Freeze bleibt gleich).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

LOW, HIGH = 10, 90
WIN = 365
GAP = 10
PATHS = ("marginLendingRatio", "marginLending", "margin_lending_ratio")
# exchange=None / coin=None heisst: Parameter weglassen (die API lehnt unbekannte Parameter mit 422 ab)
EXCHANGES = ("okx_spot", "okx_margin", "okx_perp_stable", "okx_perp_coin", "okex", "binance_spot",
             "binance_perp_stable", "binance_margin", "bitfinex", "bitfinex_spot")
PARAM_SETS = ({"exchange": None},)
ZONES = {"tief": ("🟢 Tief – Shorts überfüllt", "Rückenwind für Longs", "Long"),
         "hoch": ("🔴 Hoch – Longs überfüllt", "Gefahr, keine neuen Longs", "Short"),
         "neutral": ("⚪ Neutral", "kein Extrem", None)}


def fetch(days: int = 1090, key: str | None = None) -> tuple[pd.Series, pd.Series, dict]:
    """Margin Lending Ratio (täglich) + BTC-Tagesschluss. Für die App (im Container nicht erreichbar)."""
    from src.crypto import hyblock_api as hb
    from src.crypto import konsens as ks
    from src.crypto.btc_signal import fetch_klines
    info: dict = {}
    h = hb.Hyblock(key)
    end = int(time.time())
    start = end - days * 86400
    mlr = None
    try:
        for path in list(dict.fromkeys(list(PATHS) + ks._catalog_find(h, r"margin"))):
            # Hyblock verlangt exchange + coin. Erlaubte Börsen aus /endpointInfo, OKX-Varianten zuerst.
            try:
                allowed = h.allowed(path, "exchange")
            except Exception:  # noqa: BLE001
                allowed = []
            info["erlaubte_boersen"] = allowed
            exs = sorted(dict.fromkeys(list(allowed) + list(EXCHANGES)), key=lambda e: (0 if "okx" in e.lower() else 1))
            sets = [{"exchange": e} for e in exs] + list(PARAM_SETS)
            for extra in sets:
                try:
                    d = ks._paged(h, path, "1d", start, end, **extra)
                except Exception as exc:  # noqa: BLE001
                    msg = str(exc)
                    info.setdefault("versuche", []).append(f"{path} {extra}: {msg[:90]}")
                    if "404" in msg:
                        break                              # Pfad gibt es nicht → keine weiteren Varianten
                    if "Exchange i" not in msg and "Invalid ex" not in msg and "exchange" not in msg.lower():
                        info.setdefault("andere_fehler", []).append(msg[:300])
                    continue
                s = ks._first_num(d, ("marginLendingRatio", "ratio", "value"))
                if s is not None and s.notna().sum() > 100:
                    mlr, info["path"] = s, f"{path} {extra or ''}".strip()
                    break
            if mlr is not None:
                break
    finally:
        h.close()
    if mlr is None:
        raise ValueError(f"Margin Lending Ratio nicht gefunden. Erlaubte Börsen laut Hyblock: "
                         f"{info.get('erlaubte_boersen')} · andere Fehler: {info.get('andere_fehler')} · "
                         f"alle Versuche: {info.get('versuche')}")
    mlr.index = _days(mlr.index)
    kl = fetch_klines("BTCUSDT", days, None, None, "1d")
    close = pd.Series(kl["close"].to_numpy(float), index=_days(kl["ts"]))
    return mlr.groupby(level=0).last().sort_index(), close.groupby(level=0).last().sort_index(), info


def _days(x) -> pd.DatetimeIndex:
    """Beliebige Zeitangaben (Index, Spalte, ms/s-Zahlen) → Tagesdatum ohne Zeitzone."""
    v = pd.Series(x) if not isinstance(x, pd.Series) else x
    if pd.api.types.is_numeric_dtype(v):
        unit = "ms" if v.dropna().abs().max() > 1e11 else "s"
        dt = pd.to_datetime(v, unit=unit, utc=True)
    else:
        dt = pd.to_datetime(v, utc=True)
    return pd.DatetimeIndex(dt.dt.tz_localize(None).dt.normalize())


def build(mlr: pd.Series, close: pd.Series) -> pd.DataFrame:
    d = pd.DataFrame({"close": close})
    v = mlr.reindex(d.index).ffill(limit=3).shift(1)                       # Vortag
    d["mlr"] = v
    d["pct"] = v.rolling(WIN, min_periods=180).rank(pct=True) * 100
    d["zone"] = np.select([d["pct"] < LOW, d["pct"] > HIGH], ["tief", "hoch"], "neutral")
    d.loc[d["pct"].isna(), "zone"] = None
    for z in ("tief", "hoch"):
        s = d["zone"].eq(z)
        d[f"start_{z}"] = s & ~s.shift(1, fill_value=False).rolling(GAP, min_periods=1).max().astype(bool)
    for n in (7, 14, 30):
        d[f"f{n}"] = close.shift(-1 - n) / close.shift(-1) - 1           # Einstieg am Folgetag
    return d


def stats(d: pd.DataFrame) -> pd.DataFrame:
    s = d.dropna(subset=["pct"])
    if s.empty:
        return pd.DataFrame()
    mid = s.index[0] + (s.index[-1] - s.index[0]) / 2
    rows = []
    for z in ("tief", "hoch"):
        name, meaning, side = ZONES[z]
        days_ = s[s["zone"].eq(z)]
        ep = s[s[f"start_{z}"]]
        row = {"Zone": name, "Tage": len(days_), "Episoden": len(ep)}
        for n in (7, 14, 30):
            x = days_[f"f{n}"].dropna()
            row[f"{n} T. höher (Tage)"] = (x > 0).mean() if len(x) else np.nan
            row[f"Ø {n} T."] = x.mean() if len(x) else np.nan
        e30 = ep["f30"].dropna()
        row["Episoden 30 T. höher"] = (e30 > 0).mean() if len(e30) else np.nan
        h1 = days_[days_.index < mid]["f30"].dropna()
        h2 = days_[days_.index >= mid]["f30"].dropna()
        row["1. Hälfte Ø 30 T."] = h1.mean() if len(h1) else np.nan
        row["2. Hälfte Ø 30 T."] = h2.mean() if len(h2) else np.nan
        rows.append(row)
    b = s.dropna(subset=["f30"])
    base = {"Zone": "Alle Tage (Basis)", "Tage": len(b), "Episoden": np.nan}
    for n in (7, 14, 30):
        x = s[f"f{n}"].dropna()
        base[f"{n} T. höher (Tage)"] = (x > 0).mean()
        base[f"Ø {n} T."] = x.mean()
    rows.append(base)
    return pd.DataFrame(rows)


def status(d: pd.DataFrame) -> dict:
    s = d.dropna(subset=["pct"])
    if s.empty:
        return {}
    t = s.index[-1]
    z = s["zone"].iloc[-1]
    chg = s["zone"].ne(z)
    since = s.index[chg.to_numpy().nonzero()[0][-1] + 1] if chg.any() else s.index[0]
    return {"t": t, "zone": z, "pct": float(s["pct"].iloc[-1]), "mlr": float(s["mlr"].iloc[-1]), "since": since}
