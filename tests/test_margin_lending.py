import numpy as np
import pandas as pd

from src.crypto import margin_lending as ml


def _data(n=1100, seed=2):
    ix = pd.date_range("2024-01-01", periods=n, freq="D")
    r = np.random.default_rng(seed)
    close = pd.Series(40000 * np.exp(np.cumsum(r.normal(0, 0.03, n))), index=ix)
    mlr = pd.Series(50 + np.cumsum(r.normal(0, 1, n)), index=ix)
    return mlr, close


def test_uses_previous_day_and_zones():
    mlr, close = _data()
    mlr.iloc[900] = 1e6                                   # Extrem am Tag 900
    d = ml.build(mlr, close)
    assert d["mlr"].iloc[900] != 1e6                     # am Tag selbst noch nicht bekannt
    assert d["mlr"].iloc[901] == 1e6 and d["zone"].iloc[901] == "hoch"   # erst am Folgetag bekannt
    assert np.isclose(d["f7"].iloc[500], close.iloc[508] / close.iloc[501] - 1)


def test_stats_and_status():
    d = ml.build(*_data())
    t = ml.stats(d)
    assert list(t["Zone"])[-1] == "Alle Tage (Basis)" and len(t) == 3
    s = ml.status(d)
    assert s["zone"] in ml.ZONES and 0 <= s["pct"] <= 100


def test_days_handles_series_index_and_ms():
    idx = pd.DatetimeIndex(["2026-01-01 05:00", "2026-01-02 07:00"], tz="UTC")
    assert list(ml._days(idx)) == list(pd.DatetimeIndex(["2026-01-01", "2026-01-02"]))
    ser = pd.Series(pd.to_datetime(["2026-01-01 05:00"], utc=True))
    assert ml._days(ser)[0] == pd.Timestamp("2026-01-01")
    ms = pd.Series([1767225600000])                        # 2026-01-01 00:00 UTC in ms
    assert ml._days(ms)[0] == pd.Timestamp("2026-01-01")
