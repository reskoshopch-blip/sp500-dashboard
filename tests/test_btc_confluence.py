import numpy as np
import pandas as pd

from src.crypto import btc_confluence as conf


def _frame(n=1500):
    idx = pd.date_range("2019-01-01", periods=n)
    rng = np.random.default_rng(1)
    close = 10000 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
    return pd.DataFrame({"close": close, "delta": rng.normal(0, 1e7, n), "fg": rng.uniform(5, 95, n),
                         "funding": rng.normal(0.005, 0.01, n)}, index=idx)


def test_scores_and_summary():
    d = conf.add_scores(_frame())
    assert d["boden_score"].between(0, 6).all() and d["top_hitze"].between(0, 6).all()
    s = conf.summary(_frame())
    assert s["status"]["level"] in {"sehr_stark", "best", "hitze", "keins"}
    assert len(s["status"]["boden_checks"]) == 6
    assert s["backtest"][0]["Zustand"] == "Alle Tage"
    assert "ml_auc" in s["ml"] and 0 <= s["ml"]["ml_auc"] <= 1
