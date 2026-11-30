"""GEX-Historie S&P 500 seit 2011: python -m src.gex.history

AnalyticsFX liefert nur den aktuellen Stand. Für die Vergangenheit nutzt das Dashboard die frei verfügbare
Tagesreihe von SqueezeMetrics (S&P-500-Schluss, DIX = Dark-Pool-Index, GEX = Gamma der Market Maker in $).
Sie wird bei jedem Lauf ergänzt und lokal fortgeschrieben (falls die Quelle einmal ausfällt, bleibt die Historie).

Auswertung: Was folgte auf negatives bzw. extrem hohes GEX (Vola der nächsten 5 Tage, Rendite 5/21/63 Tage)?
Ergebnis: data/gex/spx_history.parquet und spx_history.json.
"""
from __future__ import annotations

import io
import json
import sys
import time
from datetime import datetime, timezone

import httpx
import numpy as np
import pandas as pd

from src.config import get_settings
from src.utils import atomic_write_text

URL = "https://squeezemetrics.com/monitor/static/DIX.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/130.0 Safari/537.36", "Accept": "text/csv,*/*"}
PCT_WIN = 756          # 3 Jahre für das Perzentil


def gex_dir():
    d = get_settings().data_dir / "gex"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(client: httpx.Client | None = None) -> pd.DataFrame:
    own = client is None
    client = client or httpx.Client(timeout=40, headers=HEADERS, follow_redirects=True)
    try:
        r = client.get(URL, params={"_t": int(time.time() * 1000)})
        r.raise_for_status()
    finally:
        if own:
            client.close()
    d = pd.read_csv(io.StringIO(r.text))
    d.columns = [c.strip().lower() for c in d.columns]
    if not {"date", "price", "gex"} <= set(d.columns):
        raise RuntimeError(f"Unerwartetes Format: {list(d.columns)}")
    d["date"] = pd.to_datetime(d["date"])
    keep = [c for c in ("price", "dix", "gex") if c in d]
    return d.set_index("date")[keep].astype(float).sort_index()


def merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    d = pd.concat([old, new])
    return d[~d.index.duplicated(keep="last")].sort_index()


def _pct(a: np.ndarray) -> float:
    h, x = a[:-1], a[-1]
    return float((h < x).mean() * 100) if len(h) else np.nan


def build(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    p = d["price"]
    r = np.log(p).diff()
    d["fvol5"] = r[::-1].rolling(5).std()[::-1].shift(-1) * np.sqrt(252)   # Vola der nächsten 5 Tage
    for h in (5, 21, 63):
        d[f"f{h}"] = p.shift(-h) / p - 1
    d["gex_bn"] = d["gex"] / 1e9
    d["pct"] = d["gex"].rolling(PCT_WIN, min_periods=252).apply(_pct, raw=True)
    d["neg"] = d["gex"] < 0
    d["flip_neg"] = d["neg"] & ~d["neg"].shift(1, fill_value=False)
    d["flip_pos"] = ~d["neg"] & d["neg"].shift(1, fill_value=False)
    return d


ZONES = {
    "GEX positiv (Market Maker dämpfen)": lambda d: d["gex"] > 0,
    "GEX negativ (Market Maker verstärken)": lambda d: d["gex"] < 0,
    "Flip auf negativ (1. Tag)": lambda d: d["flip_neg"],
    "Flip zurück auf positiv (1. Tag)": lambda d: d["flip_pos"],
    "GEX extrem hoch (oberste 10 %)": lambda d: d["pct"] > 90,
    "DIX hoch (> 45 %, Dark Pools kaufen)": lambda d: d["dix"] > 0.45 if "dix" in d else d["gex"] != d["gex"],
    "Alle Tage": lambda d: d["gex"].notna(),
}


def backtest(d: pd.DataFrame) -> list[dict]:
    rows = []
    for name, f in ZONES.items():
        m = f(d).fillna(False).astype(bool)
        x = d[m]
        if not len(x):
            continue
        rows.append({"Zustand": name, "Tage": int(m.sum()), "Vola nächste 5T": float(x["fvol5"].mean()),
                     "5T höher": float((x["f5"].dropna() > 0).mean()), "Ø 21T": float(x["f21"].mean()),
                     "21T höher": float((x["f21"].dropna() > 0).mean()), "Ø 63T": float(x["f63"].mean()),
                     "63T höher": float((x["f63"].dropna() > 0).mean())})
    return rows


def status(d: pd.DataFrame) -> dict:
    last = d.dropna(subset=["gex"]).iloc[-1]
    neg = bool(last["gex"] < 0)
    run = d["neg"].iloc[::-1]
    streak = int((run == run.iloc[0]).cumprod().sum())
    pct = None if pd.isna(last["pct"]) else float(last["pct"])
    if neg:
        text = (f"GEX negativ seit {streak} Tag(en): Market Maker verstärken Bewegungen – Vola historisch etwa doppelt "
                "so hoch. Danach lief der S&P im Schnitt aber besser als üblich (Panik = oft Kaufzone).")
    elif pct is not None and pct > 90:
        text = "GEX extrem hoch: sehr ruhiger, gedämpfter Markt – danach im Schnitt die schwächsten Renditen (Sorglosigkeit)."
    else:
        text = "GEX positiv: Market Maker dämpfen Bewegungen, Rücksetzer werden eher gekauft."
    return {"date": f"{last.name:%Y-%m-%d}", "price": float(last["price"]), "gex_bn": float(last["gex_bn"]),
            "dix": float(last["dix"]) if "dix" in d and pd.notna(last.get("dix")) else None, "pct": pct,
            "negative": neg, "streak": streak, "text": text}


def run(client: httpx.Client | None = None) -> dict:
    gd = gex_dir()
    p = gd / "spx_history.parquet"
    old = pd.read_parquet(p)[["date", "price", "dix", "gex"]].set_index("date") if p.exists() else pd.DataFrame()
    err = None
    try:
        new = fetch(client)
    except Exception as exc:  # noqa: BLE001
        err = str(exc)[:160]
        new = pd.DataFrame()
    raw = merge(old, new) if len(old) else new
    if raw.empty:
        raise RuntimeError(f"Keine GEX-Historie verfügbar ({err})")
    d = build(raw)
    d.rename_axis("date").reset_index().to_parquet(p, index=False)
    meta = {"updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": "SqueezeMetrics",
            "since": f"{d.index.min():%Y-%m-%d}", "status": status(d), "backtest": backtest(d), "error": err}
    atomic_write_text(gd / "spx_history.json", json.dumps(meta, ensure_ascii=False, default=float))
    return meta


def main() -> int:
    try:
        m = run()
    except Exception as exc:  # noqa: BLE001
        atomic_write_text(gex_dir() / "spx_history_error.txt", f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} {exc}")
        print(f"GEX-Historie fehlgeschlagen: {exc}", file=sys.stderr)
        return 1
    s = m["status"]
    print(f"GEX-Historie seit {m['since']} bis {s['date']}: GEX {s['gex_bn']:+.2f} Mrd. $, "
          f"{'negativ' if s['negative'] else 'positiv'} ({s['streak']} T). Fehler: {m['error'] or 'keine'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
