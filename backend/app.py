import logging
import os

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from src.data_loader import get_available_tickers, load_stock_data
from src.indicators import calculate_indicators, calculate_risk_metrics
from src.predict import predict_stock
from src.train import load_model_metrics, train_model


FRONTEND_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "frontend")
)

app = Flask(
    __name__,
    static_folder=FRONTEND_DIR,
    static_url_path=""
)
CORS(app)
logging.basicConfig(level=logging.INFO)


def _error_response(error, status_code):
    if status_code >= 500:
        app.logger.exception("API request failed", exc_info=error)
    return jsonify({
        "status": "error",
        "message": str(error)
    }), status_code


@app.route("/", methods=["GET"])
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "success",
        "message": "Stock Forecasting API is running"
    })


@app.route("/api/tickers", methods=["GET"])
def tickers():
    try:
        return jsonify({
            "status": "success",
            "tickers": get_available_tickers()
        })
    except Exception as error:
        return _error_response(error, 500)


@app.route("/api/stock/<ticker>", methods=["GET"])
def stock_data(ticker):
    try:
        df = calculate_indicators(load_stock_data(ticker))
        df = df.tail(500).copy()
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.astype(object).where(df.notna(), None)

        return jsonify({
            "status": "success",
            "ticker": ticker.upper(),
            "data": df.to_dict(orient="records")
        })
    except (FileNotFoundError, ValueError) as error:
        return _error_response(error, 400)
    except Exception as error:
        return _error_response(error, 500)


@app.route("/api/risk/<ticker>", methods=["GET"])
def risk(ticker):
    try:
        return jsonify({
            "status": "success",
            "ticker": ticker.upper(),
            "risk": calculate_risk_metrics(load_stock_data(ticker))
        })
    except (FileNotFoundError, ValueError) as error:
        return _error_response(error, 400)
    except Exception as error:
        return _error_response(error, 500)


@app.route("/api/train/<ticker>", methods=["POST"])
def train(ticker):
    try:
        return jsonify({
            "status": "success",
            "metrics": train_model(ticker)
        })
    except (FileNotFoundError, ValueError) as error:
        return _error_response(error, 400)
    except Exception as error:
        return _error_response(error, 500)


@app.route("/api/predict/<ticker>", methods=["GET"])
def predict(ticker):
    raw_days = request.args.get("days", "30")
    try:
        days = int(raw_days)
        forecast = predict_stock(ticker, days)
        return jsonify({
            "status": "success",
            "ticker": ticker.upper(),
            "forecast": forecast,
            "risk": calculate_risk_metrics(load_stock_data(ticker)),
            "metrics": load_model_metrics(ticker)
        })
    except (FileNotFoundError, ValueError) as error:
        return _error_response(error, 400)
    except Exception as error:
        return _error_response(error, 500)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
