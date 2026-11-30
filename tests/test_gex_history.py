import httpx
import numpy as np
import pandas as pd

from src.gex import history


def _csv(n=900):
    idx = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(0)
    price = 3000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    gex = rng.normal(3e9, 2e9, n)
    gex[400:430] = -1.5e9
    dix = rng.uniform(0.38, 0.48, n)
    rows = ["date,price,dix,gex"] + [f"{d:%Y-%m-%d},{p},{x},{g}" for d, p, x, g in zip(idx, price, dix, gex)]
    return "\n".join(rows)


def test_run_and_merge(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    from src.config import get_settings
    get_settings.cache_clear() if hasattr(get_settings, "cache_clear") else None
    monkeypatch.setattr(history, "gex_dir", lambda: tmp_path)
    text = _csv()
    ok = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=text)))
    m = history.run(ok)
    assert m["error"] is None and m["since"] == "2020-01-01"
    names = {r["Zustand"] for r in m["backtest"]}
    assert "GEX negativ (Market Maker verstärken)" in names and "Alle Tage" in names
    neg = next(r for r in m["backtest"] if r["Zustand"].startswith("GEX negativ"))
    assert neg["Tage"] >= 30
    # Quelle fällt aus → gespeicherte Historie bleibt
    bad = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    m2 = history.run(bad)
    assert m2["error"] and m2["status"]["date"] == m["status"]["date"]
    d = pd.read_parquet(tmp_path / "spx_history.parquet")
    assert len(d) == 900
