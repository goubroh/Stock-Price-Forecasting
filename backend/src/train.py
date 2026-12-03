
import json
import os
import numpy as np
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.data_loader import load_stock_data


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

LOOKBACK = 60


def train_model(ticker):

    ticker = ticker.upper().strip()

    print(f"Training LSTM for {ticker}")

    df = load_stock_data(ticker)

    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(
            "TensorFlow could not be loaded. Install the backend requirements "
            "in a supported Python environment before training."
        ) from error

    prices = df["close"].values.reshape(-1, 1)

    # Chronological split
    split = int(len(prices) * 0.80)

    if split <= LOOKBACK:
        raise ValueError("Not enough training data")

    # Fit scaler only on training observations
    scaler = MinMaxScaler(feature_range=(0, 1))

    scaler.fit(prices[:split])

    scaled = scaler.transform(prices)

    X_train, y_train = [], []
    X_val, y_val = [], []

    for i in range(LOOKBACK, len(scaled)):

        X_sequence = scaled[i-LOOKBACK:i]
        y_value = scaled[i]

        if i < split:
            X_train.append(X_sequence)
            y_train.append(y_value)
        else:
            X_val.append(X_sequence)
            y_val.append(y_value)

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    X_val = np.array(X_val)
    y_val = np.array(y_val)

    if len(X_val) == 0:
        raise ValueError("Validation dataset is empty")

    # LSTM architecture
    model = Sequential([

        LSTM(
            50,
            return_sequences=True,
            input_shape=(LOOKBACK, 1)
        ),

        Dropout(0.2),

        LSTM(
            50,
            return_sequences=False
        ),

        Dropout(0.2),

        Dense(25, activation="relu"),

        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error"
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    # Validation predictions
    predictions_scaled = model.predict(
        X_val, verbose=0
    )

    actual = scaler.inverse_transform(y_val)
    predicted = scaler.inverse_transform(
        predictions_scaled
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mae = mean_absolute_error(actual, predicted)

    r2 = r2_score(actual, predicted)

    # Save model and scaler separately per ticker
    model.save(
        os.path.join(MODEL_DIR, f"{ticker}.keras")
    )

    joblib.dump(
        scaler,
        os.path.join(MODEL_DIR, f"{ticker}_scaler.pkl")
    )

    # Save validation residuals for prediction intervals
    residuals = (actual - predicted).flatten()

    joblib.dump(
        residuals,
        os.path.join(MODEL_DIR, f"{ticker}_residuals.pkl")
    )

    metrics = {
        "ticker": ticker,
        "rmse": round(float(rmse), 4),
        "mae": round(float(mae), 4),
        "r2": round(float(r2), 4),
        "training_samples": len(X_train),
        "validation_samples": len(X_val),
        "epochs_completed": len(history.history["loss"])
    }

    with open(
        os.path.join(MODEL_DIR, f"{ticker}_metrics.json"),
        "w",
        encoding="utf-8"
    ) as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    print("Training completed:", metrics)

    return metrics


def load_model_metrics(ticker):
    metrics_path = os.path.join(
        MODEL_DIR, f"{ticker.upper()}_metrics.json"
    )
    if not os.path.isfile(metrics_path):
        return None

    with open(metrics_path, encoding="utf-8") as metrics_file:
        return json.load(metrics_file)
