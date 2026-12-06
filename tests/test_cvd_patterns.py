import numpy as np
import pandas as pd

from src.crypto import cvd_patterns as cp


def _df(n=3000, seed=5):
    ix = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    r = np.random.default_rng(seed)
    c = 50000 * np.exp(np.cumsum(r.normal(0, 0.004, n)))
    return pd.DataFrame({"open": np.r_[c[0], c[:-1]], "high": c * 1.002, "low": c * 0.998, "close": c,
                         "vd_whale": r.normal(0, 1e7, n), "vd_retail": r.normal(0, 1e6, n),
                         "vd_all": r.normal(0, 2e7, n), "vd_spot": r.normal(0, 5e6, n),
                         "oi_delta": r.normal(0, 1e7, n), "liq_long": r.gamma(1, 1e5, n),
                         "liq_short": r.gamma(1, 1e5, n), "mo_total": r.gamma(2, 1e4, n)}, index=ix)


def test_distribution_detected_and_causal():
    df = _df()
    i = 2000
    df.iloc[i - 72:i, df.columns.get_loc("vd_whale")] = -3e7        # Wale verkaufen 3 Tage
    df.iloc[i - 72:i, df.columns.get_loc("vd_retail")] = 2e6         # Retail kauft
    lvl = df["close"].iloc[i - 168]
    for col, f in (("open", 1.0), ("close", 1.0), ("high", 1.002), ("low", 0.998)):
        df.iloc[i - 168:i, df.columns.get_loc(col)] = lvl * f           # Kurs seitwärts oben
    d = cp.detect(df)
    assert d["sig_verteilung"].iloc[i - 1]
    # Zukunft ändern ändert die Erkennung in der Vergangenheit nicht
    df2 = df.copy()
    df2.iloc[i + 10:, df2.columns.get_loc("vd_whale")] *= 10
    assert (cp.detect(df2)["sig_verteilung"].iloc[:i] == d["sig_verteilung"].iloc[:i]).all()


def test_trap_needs_prior_burst():
    df = _df()
    i = 2500
    df.iloc[i - 6:i, df.columns.get_loc("vd_whale")] = 8e7          # Kaufschub
    df.iloc[i - 6:i, df.columns.get_loc("close")] *= np.linspace(1.0, 1.03, 6)
    df.iloc[i + 4:i + 10, df.columns.get_loc("vd_whale")] = -8e7    # Ausstieg
    d = cp.detect(df)
    assert d["sig_falle"].iloc[i + 4:i + 12].any()
    assert not d["sig_falle"].iloc[i - 30:i - 6].any()


def test_stats_table_random_data_has_no_winner():
    d = cp.detect(_df(6000, 9))
    t = cp.stats(d)
    assert set(t["key"]) == set(cp.PATTERNS)
    assert not t["Urteil"].str.startswith("✅").any()


def test_long_distribution_catches_persistent_selling_that_z_misses():
    df = _df(4000, 11)
    i = 3500
    df.iloc[i - 600:i, df.columns.get_loc("vd_whale")] = -1.2e7 + np.random.default_rng(2).normal(0, 4e6, 600)
    df.iloc[i - 600:i, df.columns.get_loc("vd_retail")] = 1.5e6
    lvl = df["close"].iloc[i - 600]
    for col, f in (("open", 1.0), ("close", 1.0), ("high", 1.01), ("low", 0.99)):
        df.iloc[i - 600:i, df.columns.get_loc(col)] = lvl * f
    d = cp.detect(df)
    assert d["sig_verteilung_lang"].iloc[i - 1]                       # wochenlanges Verkaufen erkannt
    assert not d["sig_verteilung"].iloc[i - 100:i].any()              # alte z-Regel bleibt stumm (Normalfall)
