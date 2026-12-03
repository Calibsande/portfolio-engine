"""Run:  python tests/test_risk.py   (or python -m pytest -q tests)"""
import sys, tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pe.data import load_csv, simulate_returns
from pe.evaluate import min_variance_weights, walk_forward
from pe.risk import MODELS, PCAFactorCov, risk_decomposition

R, SMAP = simulate_returns(n_days=600, seed=3)
W = R.iloc[-252:]


def test_every_model_gives_valid_covariance():
    for name, M in MODELS.items():
        C = M().fit(W).cov
        assert C.shape == (55, 55), name
        assert np.allclose(C, C.T, atol=1e-12), name
        assert np.linalg.eigvalsh(C).min() > 0, f"{name} not positive definite"


def test_risk_contributions_sum_to_volatility():
    C = MODELS["ledoit_wolf"]().fit(W).cov
    w = pd.Series(np.random.default_rng(0).dirichlet(np.ones(55)), index=R.columns)
    d = risk_decomposition(w, C, SMAP)
    assert abs(d["by_asset"]["ctr_ann"].sum() - d["vol_ann"]) < 1e-10
    assert abs(d["by_asset"]["pct_of_risk"].sum() - 1) < 1e-10
    assert abs(d["by_sector"]["pct_of_risk"].sum() - 1) < 1e-10


def test_min_variance_respects_constraints_and_beats_equal_weight():
    C = MODELS["sample"]().fit(W).cov
    w = min_variance_weights(C, 0.10)
    assert abs(w.sum() - 1) < 1e-9 and w.min() >= 0 and w.max() <= 0.10 + 1e-9
    eq = np.full(55, 1 / 55)
    assert w @ C @ w < eq @ C @ eq


def test_pca_finds_multiple_factors():
    assert PCAFactorCov().fit(W).k_ >= 5          # market + several sectors are detectable


def test_walk_forward_has_no_look_ahead():
    R2 = R.copy()
    R2.iloc[-100:] = R2.iloc[-100:] * 3 + 0.01    # tamper with the future
    a = walk_forward(R, models=["ledoit_wolf"], log=None)["daily"]
    b = walk_forward(R2, models=["ledoit_wolf"], log=None)["daily"]
    cutoff = R.index[-100]
    pd.testing.assert_frame_equal(a[a.index < cutoff], b[b.index < cutoff])


def test_csv_loader_roundtrip():
    px = (1 + R.iloc[:300, :5]).cumprod() * 100
    with tempfile.TemporaryDirectory() as tmp:
        px.to_csv(Path(tmp) / "p.csv")
        rets, smap = load_csv(Path(tmp) / "p.csv")
    np.testing.assert_allclose(rets.to_numpy(), R.iloc[1:300, :5].to_numpy(), rtol=1e-8)
    assert smap["AAPL"] == "Information Technology"


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
