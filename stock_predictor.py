"""
Stock Price Predictor
---------------------
Predicts the NEXT trading day's closing price from historical data.

Models compared:
  1. Naive baseline      (tomorrow's close = today's close)
  2. Ridge regression    (linear model)
  3. Gradient Boosting   (non-linear model)

Usage:
  pip install yfinance pandas numpy scikit-learn matplotlib
  python stock_predictor.py --ticker AAPL --start 2015-01-01
  python stock_predictor.py --synthetic        # offline test, no internet needed

Key design choices (these matter more than the model):
  * We predict next-day RETURN, not raw price. Prices are non-stationary;
    returns are much better behaved. Predicted price = today's close * (1 + predicted return).
  * Train/test split is chronological (no shuffling) to avoid look-ahead leakage.
  * Features only use information available at the close of day t.
  * Every model is compared against the naive baseline. If you can't beat it,
    the model has learned nothing useful.
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------- data
def load_data(ticker: str, start: str, end: str | None, synthetic: bool) -> pd.DataFrame:
    if synthetic:
        return make_synthetic()
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise SystemExit(f"No data returned for {ticker}. Check ticker/dates/internet.")
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance versions
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def make_synthetic(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Geometric random walk with slight drift + volatility clustering."""
    rng = np.random.default_rng(seed)
    vol = 0.01 + 0.005 * np.abs(np.sin(np.linspace(0, 20, n)))
    rets = rng.normal(0.0004, vol)
    close = 100 * np.exp(np.cumsum(rets))
    idx = pd.bdate_range("2016-01-01", periods=n)
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.002, n)),
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n),
        },
        index=idx,
    )


# ------------------------------------------------------------ features
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-9))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    c = df["Close"]
    ret = c.pct_change()

    # Lagged returns (momentum / mean reversion signals)
    for lag in (1, 2, 3, 5, 10):
        f[f"ret_{lag}"] = c.pct_change(lag)

    # Trend: price relative to moving averages
    for w in (5, 10, 20, 50):
        f[f"sma_ratio_{w}"] = c / c.rolling(w).mean() - 1

    # Volatility and range
    f["vol_10"] = ret.rolling(10).std()
    f["vol_20"] = ret.rolling(20).std()
    f["hl_range"] = (df["High"] - df["Low"]) / c

    # Momentum oscillator and volume
    f["rsi_14"] = rsi(c)
    f["vol_chg"] = df["Volume"].pct_change().replace([np.inf, -np.inf], np.nan)

    # Target: next-day return (shift(-1) = tomorrow's value, aligned to today's row)
    f["target"] = c.pct_change().shift(-1)
    return f.dropna()


# ---------------------------------------------------------- evaluation
def evaluate(name, y_true_price, y_pred_price, prev_price):
    rmse = np.sqrt(mean_squared_error(y_true_price, y_pred_price))
    mae = mean_absolute_error(y_true_price, y_pred_price)
    mape = np.mean(np.abs((y_true_price - y_pred_price) / y_true_price)) * 100
    # Directional accuracy: did we call up/down correctly?
    dir_acc = np.mean(np.sign(y_true_price - prev_price) == np.sign(y_pred_price - prev_price)) * 100
    return {"Model": name, "RMSE": rmse, "MAE": mae, "MAPE %": mape, "Direction acc %": dir_acc}


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="AAPL")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--synthetic", action="store_true", help="use fake data (offline)")
    p.add_argument("--out", default="prediction_plot.png")
    args = p.parse_args()

    df = load_data(args.ticker, args.start, args.end, args.synthetic)
    feats = build_features(df)
    X, y = feats.drop(columns="target"), feats["target"]

    # Chronological split
    split = int(len(feats) * (1 - args.test_frac))
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y.iloc[:split], y.iloc[split:]

    # Prices aligned to the test rows
    close_today = df["Close"].loc[X_te.index]
    actual_next = close_today * (1 + y_te)  # = tomorrow's actual close

    models = {
        "Ridge (linear)": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0
        ),
    }

    results = [evaluate("Naive (tomorrow = today)", actual_next, close_today, close_today)]
    preds = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred_ret = model.predict(X_te)
        pred_price = close_today * (1 + pred_ret)
        preds[name] = pred_price
        results.append(evaluate(name, actual_next, pred_price, close_today))

    table = pd.DataFrame(results).set_index("Model").round(3)
    print(f"\nTicker: {'SYNTHETIC' if args.synthetic else args.ticker} | "
          f"train={len(X_tr)} days, test={len(X_te)} days\n")
    print(table.to_string())
    print("\nNote: if a model doesn't beat the naive baseline, it adds no real predictive value.")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(actual_next.index, actual_next, label="Actual", color="black", linewidth=1.5)
    for name, pr in preds.items():
        ax.plot(pr.index, pr, label=name, alpha=0.75)
    ax.set_title(f"Next-day close prediction — {'synthetic' if args.synthetic else args.ticker} (test set)")
    ax.set_ylabel("Price")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"\nSaved plot to {args.out}")

    # Feature importance from the boosting model
    gb = models["Gradient Boosting"]
    imp = pd.Series(gb.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTop features (Gradient Boosting):")
    print(imp.head(5).round(3).to_string())


if __name__ == "__main__":
    main()
