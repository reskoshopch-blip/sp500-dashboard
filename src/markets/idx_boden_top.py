"""Boden- & Top-Finder für Aktienindizes (Nasdaq 100, S&P 500) – das Gegenstück zum BTC-Finder.

Bei BTC funktionierten Angst + Positionierung. Bei Aktien messen das:
* VIX-Laufzeitstruktur VIX / VIX3M: über 1 = kurzfristige Panik ist teurer als die 3-Monats-Absicherung
  (Backwardation, Kapitulation); unter ~0,85 = Sorglosigkeit.
* VIX-Höhe (VXN beim Nasdaq): > 30 bzw. > 35 = Angst.
* Rückgang vom 52-Wochen-Hoch.
* CNN Fear & Greed (Aktien), sofern abrufbar (ab 2011 bzw. so weit die Quelle reicht).
* «Panik vorbei»: VIX / VIX3M fällt nach einer Panikphase wieder unter 1 – der Index-Gegenpart zum
  Regime-Wechsel nach dem Sweep.

Signale (täglich):
* Boden-Zone: Rückgang ≥ 10 % und (VIX/VIX3M > 1 oder Fear & Greed < 25)
* Panik vorbei (Einstieg): VIX/VIX3M wieder < 1, nachdem es in den letzten 10 Tagen > 1 war, Rückgang ≥ 7 %
* Top-Warnung: VIX < 13 und VIX/VIX3M < 0,85 (Sorglosigkeit) oder Fear & Greed > 75
Backtest über die ganze Historie: Anteil der Tage, nach denen der Index 1 bzw. 3 Monate später höher stand.

Der PC lädt die Kurse (Yahoo Finance) und rechnet; Ergebnis in data/markets/, der Cloud-Sync lädt es hoch.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import httpx
import pandas as pd

from src.config import get_settings
from src.ml.prices import fetch_prices, load_prices
from src.utils import atomic_write_text

MARKETS = {"NDX": {"label": "Nasdaq 100", "ticker": "^NDX", "vol": "^VXN", "vol_high": 35},
           "SPX": {"label": "S&P 500", "ticker": "^GSPC", "vol": "^VIX", "vol_high": 30}}
VIX, VIX3M = "^VIX", "^VIX3M"
SUBDIR = "idx_prices"
START = "1998-01-01"
CNN_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata/{start}"
CNN_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                             "Chrome/130.0 Safari/537.36", "Accept": "application/json",
               "Referer": "https://edition.cnn.com/markets/fear-and-greed", "Origin": "https://edition.cnn.com"}
DD_BODEN, DD_EXIT, FG_LOW, FG_HIGH, CALM_VIX, CALM_TERM = -0.10, -0.07, 25, 75, 13, 0.85
H = {21: "1 Monat", 63: "3 Monate"}


def out_dir():
    d = get_settings().data_dir / "markets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch_cnn(client: httpx.Client | None = None, start: str = "2011-01-01") -> pd.Series:
    """CNN Fear & Greed (Aktien). Ohne offizielle Schnittstelle – bei Fehler leere Reihe."""
    own = client is None
    client = client or httpx.Client(timeout=30, headers=CNN_HEADERS)
    try:
        r = client.get(CNN_URL.format(start=start))
        r.raise_for_status()
        rows = (r.json().get("fear_and_greed_historical") or {}).get("data") or []
        s = pd.Series({pd.to_datetime(int(x["x"]), unit="ms").normalize(): float(x["y"]) for x in rows})
        return s.sort_index().rename("fg")
    finally:
        if own:
            client.close()


def build(close: pd.Series, vix: pd.Series, vix3m: pd.Series, vol: pd.Series, fg: pd.Series,
          vol_high: float) -> pd.DataFrame:
    d = pd.DataFrame({"close": close}).join([vix.rename("vix"), vix3m.rename("vix3m"), vol.rename("vol"), fg],
                                            how="left")
    d[["vix", "vix3m", "vol"]] = d[["vix", "vix3m", "vol"]].ffill(limit=3)
    d["fg"] = d["fg"].ffill(limit=3)
    d["term"] = d["vix"] / d["vix3m"]
    d["dd"] = d["close"] / d["close"].rolling(252, min_periods=60).max() - 1
    d["b_inv"] = d["term"] > 1
    d["b_vol"] = d["vol"] > vol_high
    d["b_dd"] = d["dd"] <= DD_BODEN
    d["b_fg"] = d["fg"] < FG_LOW
    d["boden"] = d["b_dd"] & (d["b_inv"] | d["b_fg"])
    d["boden_stark"] = d["boden"] & d["b_inv"] & (d["b_fg"] | d["b_vol"])
    was_inv = d["b_inv"].shift(1).rolling(10, min_periods=1).max().fillna(0).astype(bool)
    d["panik_vorbei"] = was_inv & (d["term"] < 1) & (d["dd"] <= DD_EXIT)
    d["top_calm"] = (d["vix"] < CALM_VIX) & (d["term"] < CALM_TERM)
    d["top_fg"] = d["fg"] > FG_HIGH
    d["top"] = d["top_calm"] | d["top_fg"]
    for h in H:
        d[f"fwd{h}"] = d["close"].shift(-h) / d["close"] - 1
    return d


RULES = {"boden": ("Boden-Zone (Rückgang ≥ 10 % + Panik oder Angst)", 1),
         "boden_stark": ("Starkes Boden-Signal (+ VIX-Inversion + Angst/hohe Vola)", 1),
         "panik_vorbei": ("Panik vorbei: VIX/VIX3M wieder < 1 (Einstieg)", 1),
         "b_inv": ("VIX/VIX3M > 1 allein", 1), "b_dd": ("Rückgang ≥ 10 % allein", 1),
         "top_calm": ("Sorglosigkeit: VIX < 13 + VIX/VIX3M < 0,85 (Top)", -1),
         "top_fg": ("Fear & Greed > 75 (Top)", -1)}


def backtest(d: pd.DataFrame) -> pd.DataFrame:
    def row(name, side, m):
        r = {"Signal": name, "Richtung": side, "Tage": int(d.loc[m, "fwd63"].notna().sum())}
        for h, lab in H.items():
            x = d.loc[m, f"fwd{h}"].dropna()
            r[f"{lab} höher"] = float((x > 0).mean()) if len(x) else None
            r[f"Ø {lab}"] = float(x.mean()) if len(x) else None
        return r
    rows = [row("Basis (jeder Tag)", "–", d["fwd63"].notna())]
    for col, (name, side) in RULES.items():
        m = d[col].fillna(False).astype(bool)
        if m.any():
            rows.append(row(name, "Long" if side > 0 else "Absichern", m))
    return pd.DataFrame(rows)


def status(d: pd.DataFrame, vol_high: float) -> dict:
    last = d.dropna(subset=["close"]).iloc[-1]
    if last["boden_stark"]:
        lvl, txt = "stark", "Kapitulation: VIX-Inversion, Angst und deutlicher Rückgang. Historisch starke Einstiegszone."
    elif last["panik_vorbei"]:
        lvl, txt = "einstieg", "Panik vorbei: Die VIX-Kurve hat sich normalisiert – der Index-Gegenpart zum Regime-Wechsel."
    elif last["boden"]:
        lvl, txt = "boden", "Boden-Zone: Rückgang plus Panik oder Angst. Auf Normalisierung der VIX-Kurve warten."
    elif last["top"]:
        lvl, txt = "top", "Sorglosigkeit/Gier: Gewinne absichern. Kein Short nur deswegen – Trends laufen oft weiter."
    else:
        lvl, txt = "neutral", "Kein Extrem."
    f = lambda k: None if pd.isna(last.get(k)) else float(last[k])  # noqa: E731
    return {"date": f"{last.name:%Y-%m-%d}", "close": f("close"), "vix": f("vix"), "term": f("term"), "vol": f("vol"),
            "dd": f("dd"), "fg": f("fg"), "level": lvl, "text": txt, "vol_high": vol_high}


def run(downloader=None, cnn_client: httpx.Client | None = None) -> dict:
    s = get_settings()
    tickers = sorted({m["ticker"] for m in MARKETS.values()} | {m["vol"] for m in MARKETS.values()} | {VIX, VIX3M})
    info = fetch_prices(s, tickers, start=START, subdir=SUBDIR, require_benchmark=False, downloader=downloader,
                        max_age_hours=12)
    px = load_prices(s, tickers, subdir=SUBDIR, include_benchmark=False)
    errors = {"kurse": info.get("failed")} if info.get("failed") else {}
    try:
        fg = fetch_cnn(cnn_client)
    except Exception as exc:  # noqa: BLE001
        errors["cnn_fear_greed"] = str(exc)[:120]
        fg = pd.Series(dtype=float, name="fg")
    empty = pd.Series(dtype=float)
    meta = {"updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "markets": {}, "errors": errors}
    od = out_dir()
    for key, m in MARKETS.items():
        if m["ticker"] not in px:
            continue
        d = build(px[m["ticker"]], px.get(VIX, empty), px.get(VIX3M, empty), px.get(m["vol"], empty), fg,
                  m["vol_high"])
        d.rename_axis("d").reset_index().to_parquet(od / f"idx_{key}.parquet", index=False)
        meta["markets"][key] = {"label": m["label"], "status": status(d, m["vol_high"]),
                                "backtest": backtest(d).to_dict("records"), "since": f"{d.index.min():%Y-%m-%d}"}
    if not meta["markets"]:
        raise RuntimeError("Keine Indexkurse geladen" + (f": {errors}" if errors else ""))
    atomic_write_text(od / "idx_boden_top.json", json.dumps(meta, ensure_ascii=False, default=float))
    return meta


def main() -> int:
    try:
        m = run()
    except Exception as exc:  # noqa: BLE001
        print(f"Index Boden/Top fehlgeschlagen: {exc}", file=sys.stderr)
        return 1
    for k, v in m["markets"].items():
        st = v["status"]
        print(f"{v['label']}: {st['level']} – VIX {st['vix']}, VIX/VIX3M {st['term']}, Rückgang {st['dd']}, F&G {st['fg']}")
    print("Fehler:", m["errors"] or "keine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
