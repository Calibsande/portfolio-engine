"""Step 1 of the portfolio engine: build, compare and use risk models.

    python run_risk.py                                   # simulated market with a known truth (method check)
    python run_risk.py --source yfinance --universe us   # real US large caps (needs internet: Colab / local)
    python run_risk.py --source yfinance --universe tsx  # real Canadian large caps
    python run_risk.py --source csv --prices my_prices.csv [--sectors sectors.csv]

Outputs (in --out): model comparison table, charts, today's minimum-variance portfolio
and a risk decomposition of an equal-weight portfolio by stock and by sector.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pe.data import load_csv, load_yfinance, simulate_returns
from pe.evaluate import min_variance_weights, perf_stats, walk_forward
from pe.risk import MODELS, PCAFactorCov, factor_specific_split, risk_decomposition

LABELS = {"sample": "Sample", "ewma": "EWMA", "ledoit_wolf": "Ledoit-Wolf", "pca_factor": "PCA factor",
          "graphical_lasso": "Graphical lasso", "oracle": "True cov (oracle)", "equal_weight": "Equal weight"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "yfinance", "csv"], default="synthetic")
    ap.add_argument("--universe", choices=["us", "tsx"], default="us")
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--prices", help="CSV of prices for --source csv")
    ap.add_argument("--sectors", help="optional CSV ticker,sector")
    ap.add_argument("--window", type=int, default=252)
    ap.add_argument("--step", type=int, default=21)
    ap.add_argument("--max-weight", type=float, default=0.10)
    ap.add_argument("--out", default="output_risk")
    args, _unknown = ap.parse_known_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    lines = []
    def log(m):
        print(m, flush=True); lines.append(str(m))

    truth = None
    if args.source == "synthetic":
        rets, smap, truth = simulate_returns(seed=1, return_truth=True)
        label = "simulated market (known factor structure)"
    elif args.source == "yfinance":
        rets, smap = load_yfinance(args.universe, start=args.start, cache=out / "prices.csv")
        label = f"{args.universe.upper()} large caps, Yahoo Finance adjusted closes"
    else:
        rets, smap = load_csv(args.prices, args.sectors)
        label = f"prices from {args.prices}"
    log(f"[data] {label}: {rets.shape[1]} stocks, {len(rets)} days "
        f"({rets.index[0].date()} to {rets.index[-1].date()})")
    if len(rets) < args.window + 2 * args.step:
        raise SystemExit("not enough history for the walk-forward test; use an earlier --start")

    log(f"[walk-forward] fit on trailing {args.window} days, test on the next {args.step}, repeat")
    res = walk_forward(rets, window=args.window, step=args.step, max_weight=args.max_weight,
                       truth=truth, log=log)
    tab = res["table"]
    cols = ["ann_vol", "ls_minvar_vol", "bias_minvar", "bias_random", "oos_loglik",
            "turnover_per_rebal", "ann_return", "sharpe_rf0", "max_drawdown"]
    log("[results] out-of-sample, min-variance portfolios (lower vol = better risk model):\n"
        + tab[cols].round(3).to_string())
    cands = tab.drop(index=[i for i in ("oracle", "equal_weight") if i in tab.index])
    best = cands["ls_minvar_vol"].idxmin()
    log(f"[results] best risk model on the stress test: {LABELS[best]}")
    if res["k_pca"]:
        log(f"[results] PCA factors chosen per window: median {int(np.median(res['k_pca']))} "
            f"(range {min(res['k_pca'])}-{max(res['k_pca'])})")

    # ---- use the best model on the latest window: what a PM would look at today
    latest = rets.iloc[-args.window:]
    model = MODELS[best]().fit(latest)
    cov = model.cov
    w_mv = pd.Series(min_variance_weights(cov, args.max_weight), index=rets.columns)
    w_eq = pd.Series(1 / rets.shape[1], index=rets.columns)
    dec_eq = risk_decomposition(w_eq, cov, smap)
    dec_mv = risk_decomposition(w_mv, cov, smap)
    pca = PCAFactorCov().fit(latest)
    split = factor_specific_split(w_eq, pca)
    log(f"[today] equal-weight portfolio: predicted vol {dec_eq['vol_ann']:.1%}; "
        f"{split['factor_share']:.0%} of variance from common factors, {split['specific_share']:.0%} stock-specific")
    log("[today] equal-weight risk by sector (weight vs share of risk):\n"
        + dec_eq["by_sector"].round(3).to_string())
    log(f"[today] minimum-variance portfolio: predicted vol {dec_mv['vol_ann']:.1%}, "
        f"{(w_mv > 1e-4).sum()} holdings; top 10:\n" + w_mv.sort_values(ascending=False).head(10).round(3).to_string())

    # ---- save
    tab.to_csv(out / "model_comparison.csv")
    res["daily"].to_csv(out / "minvar_daily_returns.csv")
    w_mv.rename("weight").to_csv(out / "minvar_weights_today.csv")
    dec_eq["by_asset"].to_csv(out / "risk_decomposition_equal_weight.csv")
    dec_eq["by_sector"].to_csv(out / "risk_by_sector_equal_weight.csv")
    json.dump({"data": label, "best_model": best, "n_stocks": int(rets.shape[1]), "n_days": int(len(rets)),
               "table": tab.round(5).reset_index().to_dict(orient="records"),
               "pca_k_median": int(np.median(res["k_pca"])) if res["k_pca"] else None,
               "equal_weight_factor_share": split["factor_share"]},
              open(out / "metrics.json", "w"), indent=2, default=float)
    charts(rets, res, tab, model, best, pca, dec_eq, smap, label, out)
    (out / "run_log.txt").write_text("\n".join(lines))
    log(f"[done] outputs in {out}/")


def charts(rets, res, tab, model, best, pca, dec_eq, smap, label, out):
    grey, accent, ink = "#9aa0a6", "#2f6fdb", "#222"

    def tidy(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # 1. model comparison: realized vol of min-variance portfolios
    t = tab.drop(index="equal_weight", errors="ignore").sort_values("ls_minvar_vol")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, col, ttl in ((ax[0], "ls_minvar_vol", "Stress test: unconstrained min-variance"),
                        (ax[1], "ann_vol", "Long-only min-variance (10% cap)")):
        tt = t.sort_values(col)
        colors = [accent if i == best else grey for i in tt.index]
        a.barh([LABELS[i] for i in tt.index], tt[col] * 100, color=colors)
        for y, v in enumerate(tt[col] * 100):
            a.text(v + 0.1, y, f"{v:.1f}%", va="center", fontsize=9, color=ink)
        a.invert_yaxis(); a.set_title(ttl + "\nrealized annual vol, out of sample", fontsize=10)
        a.set_xlim(0, tt[col].max() * 100 * 1.18); tidy(a)
    fig.suptitle(f"{LABELS[best]} gives the lowest realized risk  ·  {label}", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "model_comparison.png", dpi=140); plt.close(fig)

    # 2. eigenvalue spectrum vs random-matrix noise edge
    X = rets.iloc[-len(res["last_train"]):].to_numpy()
    T, N = X.shape
    c = np.linalg.eigvalsh(np.corrcoef(X, rowvar=False))[::-1]
    edge = (1 - c[0] / N) * (1 + np.sqrt(N / T)) ** 2
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(np.arange(1, N + 1), c, color=[accent if v > edge else grey for v in c])
    ax.axhline(edge, color="#d1495b", ls="--", lw=1)
    ax.text(N * 0.6, edge * 1.15, f"noise edge {edge:.2f}: {int((c > edge).sum())} factors above it",
            color="#d1495b", fontsize=9)
    ax.set_yscale("log"); ax.set_xlabel("principal component"); ax.set_ylabel("eigenvalue (correlation, log)")
    ax.set_title(f"Most of the correlation matrix is noise: PC1 (market) explains {c[0] / N:.0%} of variance",
                 fontsize=10)
    tidy(ax); fig.tight_layout(); fig.savefig(out / "eigen_spectrum.png", dpi=140); plt.close(fig)

    # 3. where the risk of an equal-weight portfolio comes from, by sector
    bs = dec_eq["by_sector"].sort_values("pct_of_risk")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(bs))
    ax.barh(y - 0.2, bs["weight"] * 100, 0.4, color=grey, label="weight")
    ax.barh(y + 0.2, bs["pct_of_risk"] * 100, 0.4, color=accent, label="share of risk")
    ax.set_yticks(y, bs.index); ax.set_xlabel("%")
    top = bs.index[-1]
    ax.set_title(f"Equal weights are not equal risk: {top} is {bs.loc[top, 'weight']:.0%} of capital "
                 f"but {bs.loc[top, 'pct_of_risk']:.0%} of risk", fontsize=10)
    ax.legend(frameon=False, loc="lower right"); tidy(ax)
    fig.tight_layout(); fig.savefig(out / "risk_by_sector.png", dpi=140); plt.close(fig)

    # 4. growth of $1: best min-variance vs equal weight
    d = res["daily"]
    fig, ax = plt.subplots(figsize=(10, 4))
    for k, col in ((best, accent), ("equal_weight", grey)):
        s = perf_stats(d[k])
        ax.plot((1 + d[k]).cumprod(), color=col, lw=1.6,
                label=f"{LABELS[k]} {'min-variance' if k != 'equal_weight' else ''}: "
                      f"vol {s['ann_vol']:.1%}, max DD {s['max_drawdown']:.0%}")
    ax.set_ylabel("growth of $1"); ax.legend(frameon=False)
    ax.set_title("Out-of-sample growth of $1, rebalanced monthly (no trading costs yet)", fontsize=10)
    tidy(ax); fig.tight_layout(); fig.savefig(out / "growth_minvar_vs_equal.png", dpi=140); plt.close(fig)

    # 5. partial correlations (graphical lasso), ordered by sector
    gl = MODELS["graphical_lasso"]().fit(res["last_train"])
    order = sorted(rets.columns, key=lambda t: (smap.get(t, ""), t))
    idx = [list(rets.columns).index(t) for t in order]
    P = gl.partial_corr_[np.ix_(idx, idx)].copy()
    np.fill_diagonal(P, np.nan)
    fig, ax = plt.subplots(figsize=(8, 7))
    lim = np.nanpercentile(np.abs(P), 99)
    im = ax.imshow(P, cmap="RdBu_r", vmin=-lim, vmax=lim)
    secs = [smap.get(t, "") for t in order]
    bounds = [i for i in range(1, len(secs)) if secs[i] != secs[i - 1]]
    for b in bounds:
        ax.axhline(b - 0.5, color="#555", lw=0.5); ax.axvline(b - 0.5, color="#555", lw=0.5)
    starts = [0] + bounds
    ax.set_yticks([(s + e) / 2 for s, e in zip(starts, bounds + [len(secs)])],
                  [secs[s] for s in starts], fontsize=8)
    ax.set_xticks([])
    ax.set_title(f"Graphical lasso: {gl.sparsity_:.0%} of stock pairs have zero partial correlation;\n"
                 "the links that remain sit mostly inside sectors", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.7, label="partial correlation")
    fig.tight_layout(); fig.savefig(out / "partial_correlations.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
