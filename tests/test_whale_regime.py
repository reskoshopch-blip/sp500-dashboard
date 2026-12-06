import numpy as np
import pandas as pd

from src.crypto import whale_regime as wr


def _df(n=4400, seed=2, informative=False):
    ix = pd.date_range("2024-12-01", periods=n, freq="4h", tz="UTC")
    r = np.random.default_rng(seed)
    ret = r.normal(0, 0.01, n)
    c = 60000 * np.exp(np.cumsum(ret))
    wvr = np.cumsum(r.normal(0, 1, n)) * 0.3
    if informative:                                   # Wal-Wert läuft der Rendite voraus (Test, dass es erkannt wird)
        wvr = pd.Series(ret).shift(-1).rolling(18).sum().shift(-17).fillna(0).to_numpy() * 100
    return pd.DataFrame({"open": np.r_[c[0], c[:-1]], "high": c * 1.003, "low": c * 0.997, "close": c,
                         "wvr": wvr, "wpd": r.normal(0, 5, n)}, index=ix)


def test_regime_causal_and_next_bar_return():
    d = wr.regimes(_df())
    d2 = _df()
    d2.iloc[3000:, d2.columns.get_loc("wvr")] += 100                     # Zukunft ändern
    assert wr.regimes(d2)["green_wvr"].iloc[:3000].fillna(-1).equals(d["green_wvr"].iloc[:3000].fillna(-1))
    assert np.isclose(d["r_next"].iloc[100], d["close"].iloc[101] / d["open"].iloc[101] - 1)


def test_strategies_and_phases():
    d = wr.regimes(_df())
    eq = wr.strategies(d)
    assert {"Buy & Hold", "Trend 200 T.: Long/flat"} <= set(eq.columns)
    ph = wr.phases(d, "green_wvr")
    assert len(ph) > 1 and set(ph["Regime"]) == {"🟢 Wale dominieren", "🔴 Retail dominiert"}
    assert wr.current(d, "green_wvr")["since"] <= d.index[-1]


def test_informative_signal_beats_buy_and_hold():
    d = wr.regimes(_df(informative=True))
    eq = wr.strategies(d)
    assert eq["Whale vs Retail Delta: Long/flat"].iloc[-1] > eq["Buy & Hold"].iloc[-1]
