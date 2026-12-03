"""Download the price data the notebooks need into data/.

    python scripts/download_prices.py

Writes:
  data/prices.csv  dividend- and split-adjusted closes (returns), 55 stocks + SPY
  data/close.csv   split-adjusted closes, NOT dividend-adjusted (market cap, Step 3)
"""
from pathlib import Path
import yfinance as yf

TICKERS = ["AAPL", "MSFT", "NVDA", "ORCL", "CSCO", "JNJ", "UNH", "PFE", "MRK", "ABT",
           "JPM", "BAC", "WFC", "GS", "BRK-B", "AMZN", "HD", "MCD", "NKE", "LOW",
           "GOOGL", "META", "VZ", "T", "DIS", "HON", "UNP", "CAT", "GE", "LMT",
           "PG", "KO", "PEP", "WMT", "COST", "XOM", "CVX", "COP", "SLB", "EOG",
           "NEE", "DUK", "SO", "D", "AEP", "PLD", "AMT", "SPG", "O", "PSA",
           "LIN", "APD", "SHW", "NEM", "FCX", "SPY"]
START, END = "2012-01-01", "2026-12-01"          # END is exclusive: last day used is 30 Nov 2026

out = Path(__file__).resolve().parents[1] / "data"
out.mkdir(exist_ok=True)
raw = yf.download(TICKERS, start=START, end=END, auto_adjust=False, progress=False)
raw["Adj Close"][TICKERS].to_csv(out / "prices.csv", float_format="%.6f")
raw["Close"][TICKERS].to_csv(out / "close.csv", float_format="%.6f")
print("saved", out / "prices.csv", "and", out / "close.csv", raw["Close"].shape)
