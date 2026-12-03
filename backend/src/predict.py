
import os
import numpy as np
import pandas as pd
import joblib

from src.data_loader import load_stock_data
from src.train import train_model, MODEL_DIR, LOOKBACK


def predict_stock(ticker, days=30):

    ticker = ticker.upper().strip()

    days = int(days)

    if days < 1 or days > 60:
        raise ValueError("Forecast horizon must be 1–60 days")

    df = load_stock_data(ticker)

    model_path = os.path.join(
        MODEL_DIR, f"{ticker}.keras"
    )

    scaler_path = os.path.join(
        MODEL_DIR, f"{ticker}_scaler.pkl"
    )

    residual_path = os.path.join(
        MODEL_DIR, f"{ticker}_residuals.pkl"
    )

    # Train if the model does not exist
    if not all(os.path.isfile(path) and os.path.getsize(path) > 0 for path in [
        model_path, scaler_path, residual_path
    ]):
        train_model(ticker)

    try:
        from tensorflow.keras.models import load_model
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(
            "TensorFlow could not be loaded. Install the backend requirements "
            "in a supported Python environment before forecasting."
        ) from error

    model = load_model(model_path)

    scaler = joblib.load(scaler_path)

    residuals = joblib.load(residual_path)

    prices = df["close"].values.reshape(-1, 1)

    scaled = scaler.transform(prices)

    sequence = scaled[-LOOKBACK:].reshape(
        1, LOOKBACK, 1
    )

    predictions = []

    # Recursive forecasting
    for _ in range(days):

        prediction = model.predict(
            sequence, verbose=0
        )[0, 0]

        predictions.append(float(prediction))

        next_value = np.array(
            [[[prediction]]]
        )

        sequence = np.concatenate(
            [sequence[:, 1:, :], next_value],
            axis=1
        )

    predicted_prices = scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)
    ).flatten()

    # Empirical residual-based uncertainty bands
    lower_error = float(np.quantile(residuals, 0.025))
    upper_error = float(np.quantile(residuals, 0.975))

    lower = predicted_prices + lower_error
    upper = predicted_prices + upper_error

    # Avoid negative prices
    lower = np.maximum(lower, 0)

    last_date = pd.to_datetime(df["date"].iloc[-1])

    # Business days exclude weekends, not exchange holidays
    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1),
        periods=days
    )

    results = []

    for i in range(days):

        results.append({
            "date": future_dates[i].strftime("%Y-%m-%d"),
            "predicted": round(float(predicted_prices[i]), 2),
            "lower": round(float(lower[i]), 2),
            "upper": round(float(upper[i]), 2)
        })

    return results
