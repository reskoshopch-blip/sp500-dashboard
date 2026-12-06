import numpy as np
import pandas as pd

from src.crypto import feature_lab as fl


def test_transform_lags_one_day_and_fills_weekends():
    ix = pd.bdate_range("2020-01-01", periods=800)
    raw = pd.DataFrame({"dollar": np.arange(800, dtype=float)}, index=ix)
    days = pd.date_range("2020-01-01", ix[-1], freq="D")
    f = fl.transform(raw, days)
    sat = days[days.dayofweek == 5][-1]
    assert np.isfinite(f.loc[sat, "dollar_chg30"])                       # Wochenende gefüllt
    fri = sat - pd.Timedelta(days=1)
    full = raw.reindex(days).ffill()
    assert np.isclose(f.loc[fri, "dollar_chg30"], full.shift(1).loc[fri, "dollar"] - full.shift(1)["dollar"].shift(30).loc[fri])


def test_shift_p_detects_real_signal_and_not_noise():
    r = np.random.default_rng(1)
    ix = pd.date_range("2018-01-01", periods=2500, freq="D")
    y = pd.Series(r.normal(0, 1, 2500), index=ix)
    real = y + pd.Series(r.normal(0, 1, 2500), index=ix)                 # echter Zusammenhang
    noise = pd.Series(np.cumsum(r.normal(0, 1, 2500)), index=ix)         # trendiges Rauschen
    assert fl.shift_p(real, y, 7, n=200) < 0.01
    assert fl.shift_p(noise, y, 7, n=200) > 0.01
