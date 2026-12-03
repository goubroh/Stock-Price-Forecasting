# StockPulse

[![Python 3.10–3.11](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-REST%20API-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![TensorFlow 2.15.1](https://img.shields.io/badge/TensorFlow-2.15.1-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Plotly](https://img.shields.io/badge/Charts-Plotly.js-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/javascript/)
[![Project type](https://img.shields.io/badge/Project-Educational%20Demo-4C8C4A)](#limitations)

StockPulse is a local stock analytics and forecasting application. A Flask
backend serves the web interface and API, loads historical S&P 500 prices,
calculates technical and risk indicators, and trains ticker-specific LSTM
models to generate forecasts.

> **Disclaimer:** StockPulse is an educational project. Historical results and
> model forecasts are estimates, not investment advice or recommendations.

## Contents

- [Features](#features)
- [Technology stack](#technology-stack)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Analytics and indicators](#analytics-and-indicators)
- [Forecast model](#forecast-model)
- [Requirements](#requirements)
- [Setup and installation](#setup-and-installation)
- [Run StockPulse](#run-stockpulse)
- [Use the dashboard](#use-the-dashboard)
- [Model artifacts and retraining](#model-artifacts-and-retraining)
- [API reference](#api-reference)
- [Run the tests](#run-the-tests)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)

## Features

- Search supported tickers and view up to 500 recent historical sessions.
- Interactive price charts with 20-, 50-, and 200-session moving averages.
- Technical analysis charts for RSI and MACD.
- Risk statistics: annualized volatility, maximum drawdown, and Sharpe ratio.
- Configurable 5-, 10-, 20-, 30-, or 60-business-day LSTM forecasts.
- Approximate forecast intervals based on held-out model residuals.
- Model validation metrics: RMSE, MAE, and R-squared.
- Responsive home, about, and dashboard pages served by Flask.

## Technology stack

| Area | Technologies | Responsibility |
| --- | --- | --- |
| Web interface | HTML, CSS, JavaScript, Plotly.js | Navigation, interactive charts, dashboard controls, and API requests. |
| API server | Python, Flask, Flask-CORS | Serves the pages and exposes JSON endpoints. |
| Data and analytics | pandas, NumPy | CSV parsing, indicators, returns, and risk calculations. |
| Machine learning | TensorFlow/Keras, scikit-learn, Joblib | LSTM training, scaling, evaluation, and model artifact persistence. |
| Research notebook | Jupyter, Matplotlib, Seaborn | Exploratory analysis and model experimentation. |

## Architecture

```mermaid
flowchart LR
    Browser[Browser dashboard] -->|HTTP / JSON| Flask[Flask application]
    Flask --> Loader[Historical data loader]
    Loader --> CSV[(Local S&P 500 CSV)]
    Flask --> Analytics[Indicators and risk analytics]
    Flask --> Model[LSTM training and prediction]
    Model --> Artifacts[(Ticker model artifacts)]
    Flask -->|JSON responses| Browser
```

The frontend and API share the same local Flask origin. This avoids separate
frontend and backend startup commands and keeps browser API requests on the
same host and port.

## How it works

1. The data loader reads the local consolidated S&P 500 CSV (or individual
   ticker CSV files), normalizes columns, removes invalid rows, and sorts
   observations by date.
2. The dashboard requests the selected ticker's historical prices and
   indicators from the Flask API.
3. Annualized volatility and Sharpe ratio use historical daily returns;
   maximum drawdown is calculated from the price series.
4. On the first forecast for a ticker, StockPulse trains an LSTM using a
   chronological 80/20 training and validation split. The model uses a
   60-session lookback window and early stopping.
5. The trained model recursively predicts future prices. The dashboard plots
   the estimates with approximate residual-based intervals and validation
   metrics.

## Analytics and indicators

| Metric | Calculation | Dashboard use |
| --- | --- | --- |
| SMA 20 / 50 / 200 | Rolling arithmetic mean of the closing price over the stated number of sessions. | Historical price chart. |
| EMA 20 | Exponential moving average with a 20-session span. | Included in stock API data. |
| RSI 14 | Smoothed ratio of average gains to average losses, scaled from 0 to 100. | Momentum indicator; chart marks 30 and 70 reference levels. |
| MACD | 12-session EMA minus 26-session EMA; signal is a 9-session EMA of MACD. | MACD and signal chart lines. |
| Annualized volatility | Standard deviation of daily returns multiplied by the square root of 252, expressed as a percentage. | Risk summary. |
| Maximum drawdown | Largest peak-to-trough percentage decline in the observed closing-price series. | Risk summary. |
| Sharpe ratio | Mean daily return divided by its standard deviation, annualized using 252 sessions. Assumes a zero risk-free rate. | Risk-adjusted return summary. |

The stock endpoint also returns daily returns and the MACD histogram. Values
that are unavailable during an indicator's initial lookback period are returned
as JSON `null`.

## Forecast model

Each ticker has a separate univariate model. The input feature is the closing
price; the model does not use company fundamentals or news.

| Setting | Value |
| --- | --- |
| Input window | Previous 60 trading sessions |
| Training/validation split | Chronological 80% / 20% |
| Scaling | MinMaxScaler fitted on training prices only |
| Network | LSTM(50, sequences) → Dropout(0.2) → LSTM(50) → Dropout(0.2) → Dense(25, ReLU) → Dense(1) |
| Optimizer and loss | Adam and mean squared error |
| Training limit | Up to 30 epochs, batch size 32 |
| Early stopping | Monitors validation loss, patience 5, restores best weights |
| Reported metrics | RMSE, MAE, and R-squared on the held-out validation period |

Forecasts are recursive: each predicted price is fed into the next prediction's
input window. The lower and upper interval offsets are the 2.5th and 97.5th
percentiles of validation residuals. Those offsets are applied to each
forecasted price, so the band is an approximation rather than a
horizon-calibrated confidence interval.

## Requirements

- Windows with CPython 3.10 or 3.11. TensorFlow 2.15.1 is pinned for native
  Windows compatibility.
- The historical S&P 500 stocks CSV described below.
- Internet access to install Python packages. The charts load Plotly.js from
  its CDN, so an internet connection is also needed to render charts.

### Historical data

The historical dataset is not bundled with the project. Download the S&P 500
Stocks dataset from [Kaggle](https://www.kaggle.com/datasets/andrewmvd/sp-500-stocks)
and place the consolidated file here:

```text
data/
└── stocks/
    └── sp500_stocks.csv
```

The loader reads only the needed columns from the consolidated CSV. It
requires date, symbol, and closing-price columns. `Date`, `Symbol`, and `Close`
are the standard column names; column matching ignores capitalization and
spaces. `Adj Close` is used when a closing price is missing. Alternatively,
provide individual files such as `data/stocks/AMZN.csv`, each containing a
date and closing-price column.

| Column | Required? | Use |
| --- | --- | --- |
| `Date` (or `Datetime`) | Yes | Observation date; invalid dates are discarded. |
| `Symbol` (or `Ticker`) | Required in consolidated CSV | Selects the ticker's rows. |
| `Close` | `Close` or adjusted close is required | Forecast target and analytics input. |
| `Adj Close` | Optional | Fills rows where `Close` is missing. |

Only tickers with at least 100 valid price observations are offered by the
dashboard. Some symbols in the Kaggle file may have no usable prices and are
therefore omitted. Ticker history is de-duplicated by date, sorted
chronologically, and limited to positive, parseable prices.

## Setup and installation

Run these commands from the project root (the directory containing this
README).

### 1. Check your Python version

```powershell
python --version
```

Use Python 3.10 or 3.11. If multiple Python versions are installed, select the
appropriate interpreter when creating the virtual environment.

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, allow it for the current terminal only and
activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

TensorFlow is a large package, so its first installation may take several
minutes.

### 4. Add the historical dataset

Download and place `sp500_stocks.csv` at `data\stocks\sp500_stocks.csv` as
described in [Historical data](#historical-data). This external data file is
not distributed with the source project; keep your local copy out of source
control.

## Run StockPulse

From the project root, with the virtual environment active:

```powershell
python backend\app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in a browser. The Flask
terminal must remain open while using the site. Press **Ctrl+C** in that
terminal to stop the server.

The dashboard can also be opened directly at
[http://127.0.0.1:5000/dashboard.html](http://127.0.0.1:5000/dashboard.html).

### If you cannot activate the virtual environment

Run the environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe backend\app.py
```

## Use the dashboard

1. Start the Flask server and open the dashboard URL above.
2. Choose a ticker from the suggestions or enter a supported symbol, then
   select **Search**. StockPulse defaults to AMZN when it is available.
3. Review the latest available close and its observation date, RSI, annualized
   volatility, Sharpe ratio, and maximum drawdown.
4. Use the **History** selector to change the displayed historical window.
   The API provides up to the latest 500 sessions.
5. Choose a forecast horizon and select **Generate Forecast**. If that ticker
   has no saved model yet, the first request trains one and may take longer.
6. Review the forecast chart, approximate interval, and validation metrics.

Generated ticker-specific model files are stored in `backend/models/` and are
reused on later forecasts. The API's training endpoint can be called to train
the selected ticker again after changing its data.

## Model artifacts and retraining

The first forecast request checks for the selected ticker's model, scaler, and
validation residuals. If any of these artifacts are missing or empty, the API
trains a new model before returning the forecast.

| File | Purpose |
| --- | --- |
| `<TICKER>.keras` | Saved Keras LSTM model. |
| `<TICKER>_scaler.pkl` | MinMaxScaler fitted to that ticker's training prices. |
| `<TICKER>_residuals.pkl` | Validation residuals used to form the approximate forecast interval. |
| `<TICKER>_metrics.json` | Validation RMSE, MAE, R-squared, sample counts, and completed epoch count. |

All files are written to `backend/models/`. A `POST /api/train/<ticker>`
request always trains the model again; use it after replacing a ticker's CSV
with updated historical data. Training time depends on the available history
and computer hardware.

## API reference

All API responses are JSON. Invalid tickers or forecast horizons return a
client error with a `status` and explanatory `message`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Check that the Flask service is running. |
| `GET` | `/api/tickers` | List symbols with sufficient valid history. |
| `GET` | `/api/stock/<ticker>` | Return up to 500 prices and technical indicators. |
| `GET` | `/api/risk/<ticker>` | Return risk statistics without running a forecast. |
| `POST` | `/api/train/<ticker>` | Train or retrain a model and return validation metrics. |
| `GET` | `/api/predict/<ticker>?days=30` | Return a 1–60 business-day forecast, risk statistics, and saved metrics. |

### Response contents

| Endpoint | Response fields |
| --- | --- |
| `/api/tickers` | `tickers`: sorted symbols with at least 100 valid observations. |
| `/api/stock/<ticker>` | `ticker`; `data`: up to 500 chronological records with `date`, `close`, moving averages, RSI, MACD, and daily return. Missing indicator values are `null`. |
| `/api/risk/<ticker>` | `ticker`; `risk`: `annual_volatility`, `max_drawdown`, and `sharpe_ratio`. |
| `/api/train/<ticker>` | `metrics`: ticker, RMSE, MAE, R-squared, training/validation sample counts, and epochs completed. |
| `/api/predict/<ticker>` | `ticker`; `forecast`: records with `date`, `predicted`, `lower`, and `upper`; `risk`; and saved `metrics`. |

The `days` query parameter is optional, defaults to 30, and accepts integer
values from 1 through 60. Unsupported tickers and invalid horizons return
HTTP 400. Unexpected backend failures return HTTP 500 with a JSON error
message; check the terminal running Flask for the corresponding server log.

### PowerShell examples

Run these commands while the Flask server is running:

```powershell
$api = "http://127.0.0.1:5000/api"

# Check service status and list supported symbols
Invoke-RestMethod "$api/health"
(Invoke-RestMethod "$api/tickers").tickers

# Read historical data and risk statistics
(Invoke-RestMethod "$api/stock/AMZN").data[-1]
Invoke-RestMethod "$api/risk/AMZN"

# Generate a five-business-day forecast (trains the model if needed)
Invoke-RestMethod "$api/predict/AMZN?days=5"

# Explicitly train or retrain a model
Invoke-RestMethod -Method Post "$api/train/AMZN"
```

The forecast horizon accepted by the API is 1–60 days. The dashboard offers
5-, 10-, 20-, 30-, and 60-day choices. Business-day dates skip weekends but do
not account for exchange holidays.

## Run the tests

From the project root with the virtual environment active:

```powershell
python -m unittest discover -s backend\tests -v
```

The tests cover data loading, ticker validation, API responses, and the
dashboard route. They use sample data and do not require training a model.

## Project structure

```text
backend/
├── app.py                        Flask app, routes, and frontend serving
├── requirements.txt              Python dependencies
├── models/                        Generated per-ticker model artifacts
├── notebooks/
│   └── 01_eda_and_training.ipynb Exploratory analysis and training notebook
├── src/
│   ├── data_loader.py            Dataset loading and ticker discovery
│   ├── indicators.py             Technical indicators and risk metrics
│   ├── predict.py                Recursive forecast generation
│   └── train.py                  LSTM training and validation
└── tests/
    └── test_project.py           Focused backend and API tests
data/
└── stocks/                        Locally supplied historical CSV files
frontend/
├── index.html                    Home page
├── about.html                    Project information
├── dashboard.html                Analytics dashboard
├── css/
│   └── style.css                Shared responsive styles
└── js/
    ├── charts.js                 Plotly chart rendering
    ├── dashboard.js              API calls and dashboard interactions
    └── main.js                   Home page initialization
```

## Troubleshooting

### The dashboard says “Cannot connect to the StockPulse API”

Make sure the Flask server is running in a terminal and that the browser is
using `http://127.0.0.1:5000`. Check the service directly at
[http://127.0.0.1:5000/api/health](http://127.0.0.1:5000/api/health), then
refresh the dashboard.

### No tickers are available, or a ticker cannot be loaded

Confirm that the CSV is in `data\stocks\sp500_stocks.csv`, has date, symbol,
and close (or adjusted close) columns, and contains at least 100 valid price
observations for the ticker. Symbols without enough usable rows are excluded.

### TensorFlow fails to import

Use Python 3.10 or 3.11 and install dependencies inside the project's virtual
environment with `python -m pip install -r backend\requirements.txt`.

### The charts are blank

The charts use Plotly.js from a CDN. Check that the browser has internet
access and can load `cdn.plot.ly`.

## Limitations

- Forecasts are recursive estimates and can diverge from actual market prices.
- Prediction intervals are approximate and based on validation residuals;
  they are not calibrated guarantees.
- RMSE, MAE, and R-squared describe a historical validation split and do not
  imply future predictive performance.
- The dataset is historical, not a live market feed. The dashboard displays
  the date of the latest available observation.
- Sharpe ratio assumes a zero risk-free rate.
- The application is intended for local educational use, not production
  financial services.
