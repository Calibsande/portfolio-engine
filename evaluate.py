"""Walk-forward evaluation of risk models (no look-ahead, ESL ch. 7).

Every `step` days: fit each model on the trailing `window` days, then score it ONLY on the
next `step` days, which it has never seen. Three scores:

1. Minimum-variance portfolio (long-only, weight cap): the realized volatility of the
   portfolio the optimizer builds from the model. The lowest realized vol wins. This is the
   test that matters for a PM, because optimizers exploit covariance errors.
2. Bias statistic: realized return / predicted volatility should have a standard deviation of 1.
   Above 1 means the model under-predicts risk. Reported for the min-variance portfolio and for
   random long-only portfolios.
3. Out-of-sample Gaussian log-likelihood of next-period returns (higher is better).
4. Stress test: realized vol of the UNCONSTRAINED (long-short) minimum-variance portfolio.
   Long-only limits act as shrinkage themselves (Jagannathan & Ma, 2003), which hides estimation
   error; without them, a poor covariance estimate shows up immediately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .risk import MODELS, gaussian_loglik


def min_variance_weights(cov: np.ndarray, max_weight: float = 0.10, w0: np.ndarray | None = None) -> np.ndarray:
    """Long-only minimum-variance portfolio: min w'Sw  s.t. sum w = 1, 0 <= w <= max_weight."""
    n = len(cov)
    w0 = np.full(n, 1 / n) if w0 is None else w0
    scale = 1 / np.mean(np.diag(cov))                       # better conditioning for SLSQP
    res = minimize(lambda w: scale * w @ cov @ w, w0, jac=lambda w: 2 * scale * cov @ w,
                   bounds=[(0, max_weight)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}],
                   method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, max_weight)
    return w / w.sum()


def perf_stats(r: pd.Series, ann: int = 252) -> dict:
    eq = (1 + r).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    vol = r.std() * np.sqrt(ann)
    ret = (1 + r).prod() ** (ann / len(r)) - 1
    return {"ann_return": ret, "ann_vol": vol, "sharpe_rf0": ret / vol if vol > 0 else np.nan, "max_drawdown": dd}


def walk_forward(rets: pd.DataFrame, models: list[str] | None = None, window: int = 252, step: int = 21,
                 max_weight: float = 0.10, n_random: int = 50, seed: int = 0, truth: dict | None = None,
                 log=print) -> dict:
    models = models or list(MODELS)
    inst = {m: MODELS[m]() for m in models}
    rng = np.random.default_rng(seed)
    n = rets.shape[1]
    rand_w = rng.dirichlet(np.ones(n), n_random)            # fixed random long-only portfolios
    keys = models + (["oracle"] if truth is not None else [])
    port = {k: [] for k in keys + ["equal_weight"]}
    port_ls = {k: [] for k in keys}                          # unconstrained long-short min-variance (stress test)
    zs_mv = {k: [] for k in keys}
    zs_rand = {k: [] for k in keys}
    ll = {k: [] for k in models}
    turnover = {k: [] for k in keys}
    prev_w = {k: None for k in keys}
    kpca, alphas = [], []
    starts = range(window, len(rets) - 1, step)
    for j, t in enumerate(starts):
        train, test = rets.iloc[t - window:t], rets.iloc[t:t + step]
        covs = {}
        for m in models:
            covs[m] = inst[m].fit(train).cov
            Xte = (test - train.mean()).to_numpy()
            ll[m].append(gaussian_loglik(Xte, covs[m]))
        if truth is not None:
            from .data import true_cov
            covs["oracle"] = true_cov(truth, train.index[-1])
        if "pca_factor" in inst:
            kpca.append(inst["pca_factor"].k_)
        if "graphical_lasso" in inst:
            alphas.append(inst["graphical_lasso"].alpha)
        T = test.to_numpy()
        for k in keys:
            w = min_variance_weights(covs[k], max_weight, prev_w[k])
            pred = np.sqrt(w @ covs[k] @ w)
            r = T @ w
            port[k].append(pd.Series(r, index=test.index))
            zs_mv[k].extend(r / pred)
            rp = T @ rand_w.T
            pv = np.sqrt(np.einsum("pi,ij,pj->p", rand_w, covs[k], rand_w))
            zs_rand[k].extend((rp / pv).ravel())
            inv1 = np.linalg.solve(covs[k], np.ones(n))
            w_ls = inv1 / inv1.sum()
            port_ls[k].append(pd.Series(T @ w_ls, index=test.index))
            turnover[k].append(np.abs(w - prev_w[k]).sum() if prev_w[k] is not None else np.nan)
            prev_w[k] = w
        port["equal_weight"].append(pd.Series(T.mean(1), index=test.index))
        if log and j % 24 == 0:
            log(f"  rebalance {j + 1}/{len(starts)}  {train.index[-1].date()}")

    daily = pd.DataFrame({k: pd.concat(v) for k, v in port.items()})
    rows = []
    for k in keys + ["equal_weight"]:
        s = perf_stats(daily[k])
        if k != "equal_weight":
            s.update(ls_minvar_vol=float(pd.concat(port_ls[k]).std() * np.sqrt(252)),
                     bias_minvar=float(np.std(zs_mv[k])), bias_random=float(np.std(zs_rand[k])),
                     turnover_per_rebal=float(np.nanmean(turnover[k])))
            if k in ll:
                s["oos_loglik"] = float(np.mean(ll[k]))
        rows.append({"model": k, **s})
    table = pd.DataFrame(rows).set_index("model").sort_values("ann_vol")
    return {"table": table, "daily": daily, "k_pca": kpca, "gl_alpha": alphas,
            "last_models": inst, "last_train": train}
