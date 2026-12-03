"""Covariance (risk) models and portfolio risk decomposition.

Why not just use the sample covariance? With N assets you estimate N(N+1)/2 numbers
(1,540 for 55 stocks) from a year of data (252 days). The smallest eigenvalues come out far
too small, and an optimizer piles into exactly those "riskless" directions, so its portfolios
are riskier than predicted. Each model below fixes that a different way:

    SampleCov        baseline, no correction
    EWMACov          RiskMetrics-style exponential weighting: reacts to volatility regimes
    LedoitWolfCov    shrinks toward a scaled identity, intensity chosen analytically (ESL 3.4 idea of shrinkage)
    PCAFactorCov     statistical factor model, B B' + D (ESL 14.5); K chosen on held-out data (ESL 7)
    GraphicalLassoCov  L1-penalised inverse covariance (ESL 17.3): sparse partial correlations;
                     the inverse is exactly what a mean-variance optimizer uses
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import GraphicalLasso, GraphicalLassoCV, LedoitWolf


def gaussian_loglik(R: np.ndarray, cov: np.ndarray) -> float:
    """Mean per-day Gaussian log-likelihood of demeaned returns R (T x N) under `cov`."""
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        return -np.inf
    inv = np.linalg.inv(cov)
    quad = np.einsum("ti,ij,tj->t", R, inv, R)
    return float(np.mean(-0.5 * (logdet + quad + R.shape[1] * np.log(2 * np.pi))))


class RiskModel:
    name = "base"

    def fit(self, R: pd.DataFrame) -> "RiskModel":
        raise NotImplementedError

    @property
    def cov(self) -> np.ndarray:
        return self.cov_


class SampleCov(RiskModel):
    name = "sample"

    def fit(self, R):
        self.cov_ = np.cov(R.to_numpy(), rowvar=False)
        return self


class EWMACov(RiskModel):
    name = "ewma"

    def __init__(self, halflife: int = 63):
        self.halflife = halflife

    def fit(self, R):
        X = R.to_numpy() - R.to_numpy().mean(0)
        w = 0.5 ** (np.arange(len(X))[::-1] / self.halflife)
        w /= w.sum()
        self.cov_ = (X * w[:, None]).T @ X
        return self


class LedoitWolfCov(RiskModel):
    name = "ledoit_wolf"

    def fit(self, R):
        lw = LedoitWolf().fit(R.to_numpy())
        self.cov_, self.shrinkage_ = lw.covariance_, lw.shrinkage_
        return self


class PCAFactorCov(RiskModel):
    """Statistical factor model: Sigma = B B' + D, B from the top-K principal components (ESL 14.5).

    How many factors? Eigenvalues of a pure-noise covariance spread up to the Marchenko-Pastur
    edge sigma^2 (1 + sqrt(N/T))^2, so only eigenvalues above it are signal:
      k="mp"       count eigenvalues above that edge (default)
      k="bai_ng"   Bai & Ng (2002) information criterion IC_p2
      k="holdout"  fit on the first 80% of the window, keep the K that best predicts the last 20% (ESL ch. 7)
      k=int        fixed
    """
    name = "pca_factor"

    def __init__(self, k: int | str = "mp", k_max: int = 15):
        self.k, self.k_max = k, k_max

    @staticmethod
    def _build(S: np.ndarray, k: int):
        vals, vecs = np.linalg.eigh(S)
        vals, vecs = vals[::-1], vecs[:, ::-1]
        B = vecs[:, :k] * np.sqrt(np.maximum(vals[:k], 0))
        spec = np.maximum(np.diag(S) - (B ** 2).sum(1), 0.05 * np.diag(S))   # floor specific variance
        return B, spec, vals, vecs

    def _choose_k(self, X: np.ndarray) -> int:
        T, N = X.shape
        S = np.cov(X, rowvar=False)
        vals, vecs = np.linalg.eigh(S)
        vals, vecs = vals[::-1], vecs[:, ::-1]
        if self.k == "mp":
            # Laloux et al. (1999): on the CORRELATION matrix, noise eigenvalues of a T x N sample lie below
            # (1 - lambda_1/N)(1 + sqrt(N/T))^2, where 1 - lambda_1/N removes the market's share of variance
            c = np.linalg.eigvalsh(np.corrcoef(X, rowvar=False))[::-1]
            edge = (1 - c[0] / N) * (1 + np.sqrt(N / T)) ** 2
            return int(np.clip((c > edge).sum(), 1, self.k_max))
        if self.k == "bai_ng":
            ic = []
            for k in range(1, self.k_max + 1):
                resid = X - X @ vecs[:, :k] @ vecs[:, :k].T
                ic.append(np.log((resid ** 2).mean()) + k * (N + T) / (N * T) * np.log(min(N, T)))
            return int(np.argmin(ic)) + 1
        if self.k == "holdout":
            cut = int(T * 0.8)
            S_tr = np.cov(X[:cut], rowvar=False)
            Xte = X[cut:] - X[:cut].mean(0)
            scores = []
            for k in range(1, self.k_max + 1):
                B, spec, *_ = self._build(S_tr, k)
                scores.append(gaussian_loglik(Xte, B @ B.T + np.diag(spec)))
            return int(np.argmax(scores)) + 1
        return int(self.k)

    def fit(self, R):
        X = R.to_numpy() - R.to_numpy().mean(0)
        self.k_ = self._choose_k(X)
        S = np.cov(X, rowvar=False)
        self.B_, self.spec_, self.eigvals_, self.eigvecs_ = self._build(S, self.k_)
        self.cov_ = self.B_ @ self.B_.T + np.diag(self.spec_)
        return self


class GraphicalLassoCov(RiskModel):
    """Sparse inverse correlation via the graphical lasso, rescaled to covariance.

    The penalty `alpha` is chosen by cross-validation (refreshed every `cv_every` fits to save time).
    """
    name = "graphical_lasso"

    def __init__(self, alpha: float | None = None, cv_every: int = 12):
        self.alpha, self.cv_every, self._n_fit = alpha, cv_every, 0
        self._auto = alpha is None

    def fit(self, R):
        X = R.to_numpy()
        sd = X.std(0, ddof=1)
        Z = (X - X.mean(0)) / sd
        if self._auto and (self.alpha is None or (self.cv_every and self._n_fit % self.cv_every == 0)):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cv = GraphicalLassoCV(alphas=np.logspace(-2.5, -0.5, 8), cv=3, max_iter=200).fit(Z)
            self.alpha = float(cv.alpha_)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # near-converged fits are fine for risk estimation
            gl = GraphicalLasso(alpha=self.alpha, max_iter=500, tol=1e-3).fit(Z)
        self._n_fit += 1
        self.precision_corr_ = gl.precision_
        self.cov_ = gl.covariance_ * np.outer(sd, sd)
        P = gl.precision_
        self.partial_corr_ = -P / np.sqrt(np.outer(np.diag(P), np.diag(P)))
        np.fill_diagonal(self.partial_corr_, 1.0)
        off = ~np.eye(len(P), dtype=bool)
        self.sparsity_ = float((np.abs(P[off]) < 1e-8).mean())
        return self


MODELS = {"sample": SampleCov, "ewma": EWMACov, "ledoit_wolf": LedoitWolfCov,
          "pca_factor": PCAFactorCov, "graphical_lasso": GraphicalLassoCov}


# --------------------------------------------------------------------------- decomposition
def risk_decomposition(w: pd.Series, cov: np.ndarray, sectors: dict | None = None,
                       annualize: int = 252) -> dict:
    """Who contributes the portfolio's risk.

    MCR_i = (Sigma w)_i / sigma   (marginal contribution: risk added per unit of weight)
    CTR_i = w_i * MCR_i           (contributions sum exactly to portfolio volatility)
    """
    wv = w.to_numpy()
    var = float(wv @ cov @ wv)
    vol = np.sqrt(var)
    mcr = cov @ wv / vol
    ctr = wv * mcr
    tab = pd.DataFrame({"weight": wv, "mcr_ann": mcr * np.sqrt(annualize),
                        "ctr_ann": ctr * np.sqrt(annualize), "pct_of_risk": ctr / vol}, index=w.index)
    out = {"vol_ann": vol * np.sqrt(annualize), "by_asset": tab.sort_values("pct_of_risk", ascending=False)}
    if sectors:
        out["by_sector"] = tab.groupby(pd.Series(sectors).reindex(w.index).fillna("Unknown"))[
            ["weight", "pct_of_risk"]].sum().sort_values("pct_of_risk", ascending=False)
    return out


def factor_specific_split(w: pd.Series, model: PCAFactorCov, annualize: int = 252) -> dict:
    """Share of variance from common factors vs stock-specific risk (PCA model)."""
    wv = w.to_numpy()
    fvar = float(np.sum((model.B_.T @ wv) ** 2))
    svar = float(np.sum(wv ** 2 * model.spec_))
    tot = fvar + svar
    return {"factor_share": fvar / tot, "specific_share": svar / tot,
            "vol_ann": np.sqrt(tot * annualize)}
