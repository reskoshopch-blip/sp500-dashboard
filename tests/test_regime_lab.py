import numpy as np
import pandas as pd

from src.crypto import regime_lab as rl


def _bt(n=1500, seed=4):
    ix = pd.date_range("2018-01-01", periods=n, freq="D")
    r = np.random.default_rng(seed)
    c = 10000 * np.exp(np.cumsum(r.normal(0.0005, 0.03, n)))
    return pd.DataFrame({"close": c, "delta": r.normal(0, 1e7, n), "fg": r.uniform(5, 95, n),
                         "funding": r.normal(0.01, 0.01, n)}, index=ix)


def test_regime_rules():
    ix = pd.date_range("2020-01-01", periods=400, freq="D")
    flat_low = pd.Series(np.r_[np.linspace(200, 100, 300), np.full(100, 100.0)], index=ix)
    assert rl.regime(flat_low).iloc[-1] == "Akkumulation"
    up = pd.Series(100 * np.exp(np.arange(400) * 0.01), index=ix)          # ~ +56 % in 45 Tagen
    assert rl.regime(up).iloc[-1] == "Aufwärtstrend"
    assert rl.regime(up).iloc[:149].eq("").all()                 # ohne 200-T.-Schnitt kein Regime


def test_matrix_and_now():
    d = rl.build(_bt())
    m = rl.matrix(d)
    assert set(m["Regime"]) == {"alle", *rl.REGIMES}
    assert m["Urteil"].str.contains("funktioniert|zu wenig|kein Vorteil").all()
    nw = rl.now(d)
    assert nw["regime"] in rl.REGIMES and nw["since"] <= nw["t"]
    # Einstieg am Folgetag
    c = d["close"]
    assert np.isclose(d["f7"].iloc[300], c.iloc[308] / c.iloc[301] - 1)
