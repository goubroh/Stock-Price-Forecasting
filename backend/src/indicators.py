
import numpy as np
import pandas as pd


def calculate_indicators(df):

    df = df.copy()

    close = df["close"]

    # Moving averages
    df["SMA_20"] = close.rolling(20).mean()
    df["SMA_50"] = close.rolling(50).mean()
    df["SMA_200"] = close.rolling(200).mean()

    # Exponential moving average
    df["EMA_20"] = close.ewm(
        span=20, adjust=False
    ).mean()

    # RSI
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].mask(
        (avg_loss == 0) & (avg_gain > 0), 100
    ).fillna(50)

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_Signal"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    df["MACD_Histogram"] = (
        df["MACD"] - df["MACD_Signal"]
    )

    # Daily returns
    df["Daily_Return"] = close.pct_change()

    return df


def calculate_risk_metrics(df):

    returns = df["close"].pct_change().dropna()

    if len(returns) < 2:
        raise ValueError("Insufficient data for risk metrics")

    annual_volatility = (
        returns.std() * np.sqrt(252) * 100
    )

    prices = df["close"].astype(float)
    running_max = prices.cummax()
    drawdown = prices / running_max - 1

    max_drawdown = drawdown.min() * 100

    # Assumes a zero risk-free rate
    sharpe = (
        returns.mean() / returns.std() * np.sqrt(252)
        if returns.std() > 0 else 0
    )

    return {
        "annual_volatility": round(
            float(annual_volatility), 2
        ),
        "max_drawdown": round(
            float(max_drawdown), 2
        ),
        "sharpe_ratio": round(
            float(sharpe), 3
        )
    }
