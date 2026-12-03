import csv
import os
import sys
import tempfile
import unittest
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)

import app
from src import data_loader
from src.train import MODEL_DIR


class StockDataLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        stock_dir = os.path.join(self.temp_dir.name, "stocks")
        os.makedirs(stock_dir)
        path = os.path.join(stock_dir, "sp500_stocks.csv")

        with open(path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["Date", "Symbol", "Adj Close", "Close"])
            start = date(2020, 1, 1)
            for index in range(110):
                writer.writerow([
                    start + timedelta(days=index),
                    "GOOD",
                    10 + index,
                    ""
                ])
            for index in range(50):
                writer.writerow([
                    start + timedelta(days=index),
                    "SHORT",
                    20 + index,
                    ""
                ])

        self.data_dir_patcher = patch.object(data_loader, "DATA_DIR", self.temp_dir.name)
        self.data_dir_patcher.start()
        data_loader._load_consolidated_data.cache_clear()

    def tearDown(self):
        data_loader._load_consolidated_data.cache_clear()
        self.data_dir_patcher.stop()
        self.temp_dir.cleanup()

    def test_loads_adjusted_prices_and_lists_only_sufficient_symbols(self):
        prices = data_loader.load_stock_data("good")

        self.assertEqual(len(prices), 110)
        self.assertEqual(prices["close"].iloc[0], 10)
        self.assertEqual(data_loader.get_available_tickers(), ["GOOD"])

    def test_rejects_path_characters_in_ticker(self):
        with self.assertRaisesRegex(ValueError, "Ticker may contain"):
            data_loader.load_stock_data("../GOOD")


class ModelArtifactPathTests(unittest.TestCase):
    def test_artifacts_are_saved_under_backend_models(self):
        self.assertEqual(MODEL_DIR, os.path.join(BACKEND_DIR, "models"))


class DashboardApiTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2020-01-01", periods=250, freq="B")
        prices = np.linspace(20, 100, len(dates)) + np.sin(np.arange(len(dates)))
        self.prices = pd.DataFrame({"date": dates, "close": prices})
        self.client = app.app.test_client()

    def test_dashboard_and_stock_analytics_are_served(self):
        with patch("app.load_stock_data", return_value=self.prices):
            page = self.client.get("/")
            response = self.client.get("/api/stock/TEST")
            risk = self.client.get("/api/risk/TEST")

        self.assertEqual(page.status_code, 200)
        self.assertIn(b"StockPulse", page.data)
        page.close()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json["data"]), 250)
        self.assertIn("RSI", response.json["data"][-1])
        self.assertEqual(risk.status_code, 200)
        self.assertIn("annual_volatility", risk.json["risk"])

    def test_forecast_horizon_validation_returns_client_error(self):
        response = self.client.get("/api/predict/TEST?days=0")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json["status"], "error")

    def test_forecast_response_includes_risk_and_saved_metrics(self):
        forecast = [{
            "date": "2021-01-01",
            "predicted": 100.0,
            "lower": 95.0,
            "upper": 105.0
        }]
        metrics = {"ticker": "TEST", "rmse": 1.2}
        with patch("app.predict_stock", return_value=forecast), \
                patch("app.load_stock_data", return_value=self.prices), \
                patch("app.load_model_metrics", return_value=metrics):
            response = self.client.get("/api/predict/TEST?days=1")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["forecast"], forecast)
        self.assertIn("max_drawdown", response.json["risk"])
        self.assertEqual(response.json["metrics"], metrics)

    def test_training_endpoint_requires_post_and_returns_metrics(self):
        metrics = {"ticker": "TEST", "rmse": 1.2}
        with patch("app.train_model", return_value=metrics):
            response = self.client.post("/api/train/TEST")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["metrics"], metrics)
        self.assertIn(
            self.client.get("/api/train/TEST").status_code, (404, 405)
        )


if __name__ == "__main__":
    unittest.main()
