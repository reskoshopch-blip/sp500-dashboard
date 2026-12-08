import numpy as np
import pandas as pd

from src.crypto import market_phase as mp


def _df(n=900, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="D")
    c = 30000 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, n)))
    return pd.DataFrame({"close": c, "vd_whale": rng.normal(0, 1, n), "vd_retail": rng.normal(0, 1, n),
                         "oi_delta": rng.normal(0, 1, n), "liq_long": rng.gamma(1, 1, n),
                         "mlr": rng.uniform(5, 50, n), "wvr": rng.normal(0, 1, n)}, index=idx)


def test_features_no_lookahead():
    df = _df()
    a = mp.features(df)
    b = mp.features(df.iloc[:600])
    cols = [c for c in mp.FEATS]
    pd.testing.assert_frame_equal(a[cols].iloc[:600], b[cols])


def test_forward_starts_next_day():
    df = _df()
    d = mp.features(df)
    t = d.index[300]
    exp = df["close"].iloc[301 + 30] / df["close"].iloc[301] - 1
    assert abs(d.loc[t, "f30"] - exp) < 1e-12


def test_phase_priority_and_rules():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    d = pd.DataFrame({"dd90": [-0.3, -0.03, -0.2], "ret7": [-0.15, 0.0, 0.0], "ret30": [-0.3, 0.1, 0.0],
                      "ma200_dist": [-0.2, 0.1, -0.1], "slope50": [-0.1, 0.05, -0.01], "wz": [1, -1, 1],
                      "rz": [-2, 1, -1], "liqz": [0, 0, 0], "oiz": [0, 0, 0], "mlr_pct": [50, 50, 50],
                      "wvr_s": [0, 0, 0]}, index=idx)
    p = mp.phases(d)["phase"].tolist()
    assert p == ["kapitulation", "verteilung", "akkumulation"]


def test_missing_data_means_not_met():
    idx = pd.date_range("2024-01-01", periods=1, freq="D")
    d = pd.DataFrame({"dd90": [-0.03], "ret7": [0.0], "ret30": [0.1], "ma200_dist": [0.1], "slope50": [0.05],
                      "wz": [np.nan], "rz": [np.nan], "liqz": [np.nan], "oiz": [np.nan], "mlr_pct": [np.nan],
                      "wvr_s": [np.nan]}, index=idx)
    assert mp.phases(d)["phase"].iloc[0] == "trend_auf"


def test_evaluate_and_ml_run():
    d = mp.phases(mp.features(_df(1100)))
    ev = mp.evaluate(d, n_shift=50)
    assert {"Phase", "Urteil", "p (Placebo)"} <= set(ev.columns)
    assert ev["Tage"].iloc[:-1].sum() == ev["Tage"].iloc[-1]
    pr = mp.walk_forward(d)
    sc = mp.ml_scores(d, pr)
    assert sc["Tage"] > 100 and "Urteil" in sc
    assert 0 <= mp.ml_latest(d) <= 1
    cur = mp.current(d)
    assert cur["since"] <= cur["t"]


def test_placebo_detects_real_effect():
    rng = np.random.default_rng(0)
    n = 1000
    m = pd.Series(np.zeros(n, bool))
    for s in (40, 170, 260, 420, 515, 700, 790, 930):   # unregelmässig (sonst trifft jede 100er-Verschiebung)
        m[s:s + 10] = True
    f = pd.Series(rng.normal(0, 0.05, n)) + m * 0.08
    assert mp.placebo_p(m, f, +1, 300) < 0.01
    assert mp.placebo_p(pd.Series(np.roll(m, 37)), pd.Series(rng.normal(0, 0.05, n)), +1, 300) > 0.01


def test_ml_placebo():
    rng = np.random.default_rng(3)
    n = 600
    y = (rng.random(n) > 0.5).astype(float)
    good = pd.DataFrame({"p": y * 0.3 + rng.random(n) * 0.7, "y": y})
    noise = pd.DataFrame({"p": rng.random(n), "y": y})
    assert mp.ml_placebo(good, 200)["p"] < 0.01
    assert mp.ml_placebo(noise, 200)["p"] > 0.01
