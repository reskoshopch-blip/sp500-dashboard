"""BTC Boden- & Top-Finder (aus den Hyblock-Tests vom 27.11.2026): python -m src.crypto.boden_top

Bausteine (Tageswerte):
* Fear & Greed Index (alternative.me, ab 2018)
* Funding Rate BTCUSDT, Binance Perp (abgerechnet, Tagesschnitt in %; ab 2019)
* Whale Position Dominance = Top-Trader-Long-Anteil nach Position − nach Konten (Binance, in Prozentpunkten).
  Binance liefert nur die letzten 30 Tage → der Verlauf wird mit jedem Lauf fortgeschrieben.
* Spot-CVD 14 Tage (Binance Spot, Taker-Kauf − Taker-Verkauf, alle Ordergrössen). Hyblock testete den Wal-CVD
  (100k–10M); der Gesamt-CVD ist ein Ersatz, weil die Grössenaufteilung frei nicht verfügbar ist.

Signale:
* Boden-Zone: F&G < 20 und (Funding < 0 oder Whale Position Dominance < −8)
* Stark: zusätzlich Spot-CVD 14T > 0 (Käufer kehren zurück)
* Gier-Warnung: F&G > 75 · Top-Warnung: F&G > 70 und Spot-CVD 14T < 0 (Verkäufer in der Gier)

Der PC ruft die Daten ab (Binance-Futures ist von Streamlit Cloud aus gesperrt), speichert sie in data/geo/ und
der Cloud-Sync lädt sie hoch. Backtest über die ganze verfügbare Historie: Anteil der Tage, nach denen BTC 7 bzw. 30
Tage später höher stand, im Vergleich zu allen Tagen.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import httpx
import pandas as pd

from src.config import get_settings
from src.crypto.btc_signal import fetch_klines
from src.utils import atomic_write_text

FNG_URL = "https://api.alternative.me/fng/"
FAPI = "https://fapi.binance.com"
FG_LOW, FG_HIGH, FG_TOP2 = 20, 75, 70
WPD_LOW = -8.0
HEADERS = {"User-Agent": "Mozilla/5.0 (dashboard; daily BTC sentiment)"}

# Ergebnisse der Hyblock-Tests (BTC 1d, Nov. 2024 – Nov. 2026). Basis: 30T später 49 % höher, Ø −0,7 %.
HYBLOCK_REF = [
    {"Signal": "Fear & Greed < 20 + Whale Position Dominance < −8", "Tage": 79, "30T höher": 0.73, "Ø 30T": 0.042},
    {"Signal": "Fear & Greed < 20 + Funding negativ", "Tage": 48, "30T höher": 0.71, "Ø 30T": 0.044},
    {"Signal": "… + Wal-Spot-CVD (100k–10M, 14T) positiv", "Tage": 5, "30T höher": 1.00, "Ø 30T": 0.115},
    {"Signal": "Fear & Greed < 20 allein", "Tage": 115, "30T höher": 0.70, "Ø 30T": 0.041},
    {"Signal": "Fear & Greed > 75 (Top)", "Tage": 30, "30T höher": 0.17, "Ø 30T": -0.035},
    {"Signal": "Fear & Greed > 70 + Wal-CVD 14T negativ (Top)", "Tage": 98, "30T höher": 0.35, "Ø 30T": -0.023},
    {"Signal": "Long-Liquidationen > 95. Perzentil (kein Boden!)", "Tage": 49, "30T höher": 0.31, "Ø 30T": -0.053},
    {"Signal": "RSI(14) < 30 (kein Boden!)", "Tage": 26, "30T höher": 0.46, "Ø 30T": -0.012},
]


def geo_dir():
    d = get_settings().data_dir / "geo"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ───────────────────────────── Abruf ─────────────────────────────
def fetch_fng(client: httpx.Client) -> pd.Series:
    r = client.get(FNG_URL, params={"limit": 0, "format": "json"})
    r.raise_for_status()
    rows = r.json().get("data", [])
    s = pd.Series({pd.to_datetime(int(x["timestamp"]), unit="s").normalize(): float(x["value"]) for x in rows})
    return s.sort_index().rename("fg")


def fetch_funding(client: httpx.Client, start_ms: int = 1567296000000) -> pd.Series:
    """Abgerechnete Funding Rates (alle 8 h) → Tagesschnitt in Prozent (0.01 = 0,01 %)."""
    rows, cur = [], start_ms
    while True:
        r = client.get(f"{FAPI}/fapi/v1/fundingRate", params={"symbol": "BTCUSDT", "startTime": cur, "limit": 1000})
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += batch
        cur = int(batch[-1]["fundingTime"]) + 1
        if len(batch) < 1000:
            break
        time.sleep(0.2)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.Series(dtype=float, name="funding")
    df["d"] = pd.to_datetime(df["fundingTime"].astype("int64"), unit="ms").dt.normalize()
    return (df.groupby("d")["fundingRate"].apply(lambda x: x.astype(float).mean()) * 100).rename("funding")


def fetch_wpd(client: httpx.Client) -> pd.Series:
    """Whale Position Dominance der letzten 30 Tage: Top-Trader long% nach Position − nach Konten."""
    out = {}
    for name, path in (("pos", "topLongShortPositionRatio"), ("acc", "topLongShortAccountRatio")):
        r = client.get(f"{FAPI}/futures/data/{path}", params={"symbol": "BTCUSDT", "period": "1d", "limit": 30})
        r.raise_for_status()
        out[name] = pd.Series({pd.to_datetime(int(x["timestamp"]), unit="ms").normalize(): float(x["longAccount"])
                               for x in r.json()})
    return ((out["pos"] - out["acc"]) * 100).dropna().rename("wpd")


def fetch_price(days: int = 3300) -> pd.DataFrame:
    k = fetch_klines("BTCUSDT", days=days, interval="1d")
    k = k[k["closed"]].copy()
    k["d"] = k["ts"].dt.tz_localize(None).dt.normalize()
    return k.set_index("d")[["close", "delta"]]


# ───────────────────────────── Signale ─────────────────────────────
def build(price: pd.DataFrame, fg: pd.Series, funding: pd.Series, wpd: pd.Series) -> pd.DataFrame:
    d = price.join([fg, funding, wpd], how="left")
    d["cvd14"] = d["delta"].rolling(14, min_periods=10).sum()
    fg_ok = d["fg"].notna()
    d["b_fg"] = fg_ok & (d["fg"] < FG_LOW)
    d["b_fund"] = d["funding"] < 0
    d["b_wpd"] = d["wpd"] < WPD_LOW
    d["b_cvd"] = d["cvd14"] > 0
    d["boden"] = d["b_fg"] & (d["b_fund"] | d["b_wpd"])
    d["boden_fund"] = d["b_fg"] & d["b_fund"]
    d["boden_stark"] = d["boden"] & d["b_cvd"]
    d["top_gier"] = fg_ok & (d["fg"] > FG_HIGH)
    d["top_cvd"] = fg_ok & (d["fg"] > FG_TOP2) & (d["cvd14"] < 0)
    for h in (7, 30):
        d[f"fwd{h}"] = d["close"].shift(-h) / d["close"] - 1
    return d


RULES = {"boden_fund": ("Fear & Greed < 20 + Funding negativ", 1), "b_fg": ("Fear & Greed < 20 allein", 1),
         "boden_stark": ("Boden + Spot-CVD 14T positiv", 1), "top_gier": ("Fear & Greed > 75 (Top)", -1),
         "top_cvd": ("Fear & Greed > 70 + Spot-CVD 14T negativ (Top)", -1)}


def backtest(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = d["fwd30"].dropna()
    rows.append({"Signal": "Basis (jeder Tag)", "Richtung": "–", "Tage": int(len(base)),
                 "7T höher": float((d["fwd7"].dropna() > 0).mean()), "30T höher": float((base > 0).mean()),
                 "Ø 30T": float(base.mean())})
    for col, (name, side) in RULES.items():
        m = d[col].fillna(False).astype(bool)
        r30, r7 = d.loc[m, "fwd30"].dropna(), d.loc[m, "fwd7"].dropna()
        rows.append({"Signal": name, "Richtung": "Long" if side > 0 else "Short/Absichern", "Tage": int(len(r30)),
                     "7T höher": float((r7 > 0).mean()) if len(r7) else None,
                     "30T höher": float((r30 > 0).mean()) if len(r30) else None,
                     "Ø 30T": float(r30.mean()) if len(r30) else None})
    return pd.DataFrame(rows)


def status(d: pd.DataFrame) -> dict:
    last = d.dropna(subset=["fg"]).iloc[-1]
    wpd_last = d["wpd"].dropna()
    fund_last = d["funding"].dropna()
    n = int(bool(last["b_fg"])) + int(bool(last["b_fund"])) + int(bool(last["b_wpd"])) + int(bool(last["b_cvd"]))
    if last["boden_stark"]:
        lvl, txt = "stark", "Angst, Hebel bzw. Wale bullisch und Spot-Käufer kehren zurück."
    elif last["boden"]:
        lvl, txt = "boden", "Extreme Angst plus negatives Funding oder Wal-Positionierung. Einstieg über Sweep + Regime-Wechsel."
    elif last["top_gier"] or last["top_cvd"]:
        lvl, txt = "top", "Gier im Markt" + (" und Spot-Verkäufer dominieren." if last["top_cvd"] else ". Gewinne sichern, Short nur nach Trendbruch.")
    else:
        lvl, txt = "neutral", "Kein Extrem – weder Boden- noch Top-Zone."
    return {"date": f"{last.name:%Y-%m-%d}", "close": float(last["close"]), "fg": float(last["fg"]),
            "funding": float(fund_last.iloc[-1]) if len(fund_last) else None,
            "wpd": float(wpd_last.iloc[-1]) if len(wpd_last) else None, "cvd14": float(last["cvd14"]),
            "n_boden": n, "level": lvl, "text": txt}


def episodes(d: pd.DataFrame, col: str, gap: int = 10) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    idx = d.index[d[col].fillna(False).astype(bool)]
    out: list[list] = []
    for t in idx:
        if out and (t - out[-1][1]).days <= gap:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [(a, b) for a, b in out]


# ───────────────────────────── Lauf ─────────────────────────────
def run(client: httpx.Client | None = None, price: pd.DataFrame | None = None) -> dict:
    gd = geo_dir()
    own = client is None
    client = client or httpx.Client(timeout=30, headers=HEADERS)
    errors = {}
    try:
        fg = fetch_fng(client)
        try:
            funding = fetch_funding(client)
        except Exception as exc:  # noqa: BLE001
            errors["funding"] = str(exc)[:120]
            funding = pd.Series(dtype=float, name="funding")
        try:
            wpd_new = fetch_wpd(client)
        except Exception as exc:  # noqa: BLE001
            errors["wpd"] = str(exc)[:120]
            wpd_new = pd.Series(dtype=float, name="wpd")
    finally:
        if own:
            client.close()
    # WPD-Verlauf fortschreiben (Binance gibt nur 30 Tage)
    p = gd / "btc_wpd_history.parquet"
    old = pd.read_parquet(p)["wpd"] if p.exists() else pd.Series(dtype=float, name="wpd")
    wpd = pd.concat([old, wpd_new]).groupby(level=0).last().sort_index().rename("wpd")
    wpd.rename_axis("d").to_frame().to_parquet(p)
    price = price if price is not None else fetch_price()
    d = build(price, fg, funding, wpd)
    from src.crypto import btc_confluence as conf
    d = conf.add_scores(d)
    d.rename_axis("d").reset_index().to_parquet(gd / "btc_boden_top.parquet", index=False)
    st = status(d)
    meta = {"updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": st,
            "backtest": backtest(d).to_dict("records"), "since": f"{d.dropna(subset=['fg']).index.min():%Y-%m-%d}",
            "errors": errors,
            "confluence": {"status": conf.status(d), "backtest": conf.backtest(d), "ml": conf.ml_check(d)}}
    atomic_write_text(gd / "btc_boden_top.json", json.dumps(meta, ensure_ascii=False, default=float))
    return meta


def main() -> int:
    try:
        m = run()
    except Exception as exc:  # noqa: BLE001
        print(f"BTC Boden/Top nicht abrufbar: {exc}", file=sys.stderr)
        return 1
    s = m["status"]
    print(f"BTC Boden/Top {s['date']}: {s['level']} – F&G {s['fg']:.0f}, Funding {s['funding']}, WPD {s['wpd']}, "
          f"{s['n_boden']}/4 Boden-Kriterien. Fehler: {m['errors'] or 'keine'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
