"""Price data: real (yfinance or CSV) and a simulator with a known factor structure.

All loaders return a DataFrame of DAILY SIMPLE RETURNS (rows = dates, columns = tickers)
plus a ticker -> sector map, so the rest of the engine never cares where data came from.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Liquid, long-history large caps across all 11 GICS sectors (5 each, 55 names).
US_UNIVERSE = {
    "Information Technology": ["AAPL", "MSFT", "NVDA", "ORCL", "CSCO"],
    "Health Care": ["JNJ", "UNH", "PFE", "MRK", "ABT"],
    "Financials": ["JPM", "BAC", "WFC", "GS", "BRK-B"],
    "Consumer Discretionary": ["AMZN", "HD", "MCD", "NKE", "LOW"],
    "Communication Services": ["GOOGL", "META", "VZ", "T", "DIS"],
    "Industrials": ["HON", "UNP", "CAT", "GE", "LMT"],
    "Consumer Staples": ["PG", "KO", "PEP", "WMT", "COST"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "EOG"],
    "Utilities": ["NEE", "DUK", "SO", "D", "AEP"],
    "Real Estate": ["PLD", "AMT", "SPG", "O", "PSA"],
    "Materials": ["LIN", "APD", "SHW", "NEM", "FCX"],
}
# Canadian large caps (TSX). Add or remove names to suit your coverage.
TSX_UNIVERSE = {
    "Financials": ["RY.TO", "TD.TO", "BNS.TO", "CM.TO", "MFC.TO", "SLF.TO"],
    "Energy": ["ENB.TO", "CNQ.TO", "SU.TO", "TRP.TO", "CVE.TO"],
    "Materials": ["NTR.TO", "ABX.TO", "AEM.TO", "FM.TO", "TECK-B.TO"],
    "Industrials": ["CNR.TO", "CP.TO", "WCN.TO", "TRI.TO"],
    "Information Technology": ["SHOP.TO", "CSU.TO", "OTEX.TO"],
    "Communication Services": ["BCE.TO", "T.TO", "RCI-B.TO"],
    "Consumer Staples": ["ATD.TO", "L.TO", "MRU.TO"],
    "Consumer Discretionary": ["DOL.TO", "QSR.TO", "MG.TO"],
    "Utilities": ["FTS.TO", "EMA.TO", "H.TO"],
    "Real Estate": ["REI-UN.TO", "CAR-UN.TO"],
}
UNIVERSES = {"us": US_UNIVERSE, "tsx": TSX_UNIVERSE}


def sector_map(universe: dict) -> dict:
    return {t: s for s, ts in universe.items() for t in ts}


def clean_prices(prices: pd.DataFrame, min_coverage: float = 0.95) -> pd.DataFrame:
    prices = prices.sort_index()
    keep = prices.notna().mean() >= min_coverage            # drop names with short history
    prices = prices.loc[:, keep].ffill(limit=5).dropna()
    rets = prices.pct_change().iloc[1:]
    return rets.clip(-0.5, 0.5)                              # guard against bad prints


def load_yfinance(universe: str = "us", start: str = "2014-01-01", end: str | None = None,
                  cache: str | Path = "data/prices.csv") -> tuple[pd.DataFrame, dict]:
    """Download adjusted closes with yfinance (works in Colab / locally with internet)."""
    import yfinance as yf
    uni = UNIVERSES[universe]
    tickers = [t for ts in uni.values() for t in ts]
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    px.to_csv(cache)
    rets = clean_prices(px)
    smap = {t: s for t, s in sector_map(uni).items() if t in rets.columns}
    return rets, smap


def load_csv(path: str | Path, sectors: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """CSV of prices: first column = date, one column per ticker. Optional sectors CSV: ticker,sector."""
    px = pd.read_csv(path, index_col=0, parse_dates=True)
    rets = clean_prices(px)
    smap = {}
    if sectors:
        s = pd.read_csv(sectors)
        smap = dict(zip(s.iloc[:, 0], s.iloc[:, 1]))
    smap = {t: smap.get(t, sector_map(US_UNIVERSE).get(t, sector_map(TSX_UNIVERSE).get(t, "Unknown")))
            for t in rets.columns}
    return rets, smap


# --------------------------------------------------------------------------- simulator
def simulate_returns(n_days: int = 2520, universe: dict = US_UNIVERSE, seed: int = 0,
                     return_truth: bool = False):
    """Daily returns from a known model: market + sector + 2 style factors + specific risk.

    Factor volatility moves in regimes (log-vol AR(1)) and shocks are fat-tailed (Student t, 5 df),
    like real equities. With return_truth=True also returns the true daily covariance per date,
    so estimators can be scored against the truth.
    """
    rng = np.random.default_rng(seed)
    tickers = [t for ts in universe.values() for t in ts]
    sectors = list(universe)
    smap = sector_map(universe)
    n, k_sec = len(tickers), len(sectors)
    k = 1 + k_sec + 2                                         # market, sectors, value, momentum

    B = np.zeros((n, k))
    B[:, 0] = rng.normal(1.0, 0.25, n)                        # market beta
    for i, t in enumerate(tickers):
        B[i, 1 + sectors.index(smap[t])] = rng.normal(1.0, 0.2)
    B[:, -2:] = rng.normal(0, 0.6, (n, 2))                    # style exposures
    f_vol = np.r_[0.010, np.full(k_sec, 0.008), 0.004, 0.004]  # daily factor vols
    spec_vol = rng.lognormal(np.log(0.010), 0.3, n)

    t_scale = np.sqrt(3 / 5)                                  # unit-variance t(5)
    logv = np.zeros(n_days)
    for d in range(1, n_days):
        logv[d] = 0.985 * logv[d - 1] + rng.normal(0, 0.06)   # volatility regimes
    regime = np.exp(logv - logv.var() / 2)

    F = rng.standard_t(5, (n_days, k)) * t_scale * f_vol * regime[:, None]
    E = rng.standard_t(5, (n_days, n)) * t_scale * spec_vol * np.sqrt(regime)[:, None]
    R = F @ B.T + E + 0.0003                                  # small positive drift
    dates = pd.bdate_range("2015-01-02", periods=n_days)
    rets = pd.DataFrame(R, index=dates, columns=tickers)
    if not return_truth:
        return rets, smap
    truth = {"B": B, "f_vol": f_vol, "spec_vol": spec_vol, "regime": pd.Series(regime, index=dates)}
    return rets, smap, truth


def true_cov(truth: dict, date) -> np.ndarray:
    r = truth["regime"].loc[date]
    return (truth["B"] * (truth["f_vol"] ** 2 * r ** 2)) @ truth["B"].T + np.diag(truth["spec_vol"] ** 2 * r)
