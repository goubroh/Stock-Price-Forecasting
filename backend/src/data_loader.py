import os
import re
from functools import lru_cache

import pandas as pd


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
DATA_DIR = os.path.join(BASE_DIR, "data")
MIN_OBSERVATIONS = 100


def _normalize_column(column):
    return str(column).strip().lower().replace(" ", "_")


def _find_column(columns, candidates):
    return next((column for column in candidates if column in columns), None)


@lru_cache(maxsize=1)
def _load_consolidated_data():
    paths = (
        os.path.join(DATA_DIR, "stocks", "sp500_stocks.csv"),
        os.path.join(DATA_DIR, "sp500_stocks.csv"),
    )
    path = next((candidate for candidate in paths if os.path.isfile(candidate)), None)

    if path is None:
        return None

    header = pd.read_csv(path, nrows=0)
    original_columns = {
        _normalize_column(column): column for column in header.columns
    }
    symbol_column = _find_column(
        original_columns, ("symbol", "ticker", "name")
    )
    date_column = _find_column(original_columns, ("date", "datetime"))
    close_column = _find_column(original_columns, ("close",))
    adjusted_close_column = _find_column(
        original_columns, ("adj_close", "adjusted_close")
    )

    if symbol_column is None or date_column is None:
        raise ValueError("Dataset must contain Symbol and Date columns")
    if close_column is None and adjusted_close_column is None:
        raise ValueError("Dataset must contain Close or Adj Close prices")

    selected_columns = [
        original_columns[symbol_column],
        original_columns[date_column]
    ]
    for column in (close_column, adjusted_close_column):
        if column is not None and original_columns[column] not in selected_columns:
            selected_columns.append(original_columns[column])

    data = pd.read_csv(
        path,
        usecols=selected_columns,
        dtype={original_columns[symbol_column]: "category"},
    )
    data.columns = [_normalize_column(column) for column in data.columns]
    data.rename(
        columns={
            symbol_column: "symbol",
            date_column: "date",
            **(
                {"adj_close": "adjusted_close"}
                if "adj_close" in data.columns else {}
            ),
        },
        inplace=True,
    )

    if symbol_column != "symbol":
        data.rename(columns={symbol_column: "symbol"}, inplace=True)
    if date_column != "date":
        data.rename(columns={date_column: "date"}, inplace=True)
    if close_column is not None and close_column != "close":
        data.rename(columns={close_column: "close"}, inplace=True)

    if "close" not in data.columns:
        data["close"] = pd.NA
    if "adjusted_close" in data.columns:
        data["close"] = data["close"].fillna(data["adjusted_close"])

    data["symbol"] = data["symbol"].astype("string").str.strip().str.upper()
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    return data[["symbol", "date", "close"]]


def _read_individual_data(path, ticker):
    header = pd.read_csv(path, nrows=0)
    original_columns = {
        _normalize_column(column): column for column in header.columns
    }
    date_column = _find_column(original_columns, ("date", "datetime"))
    close_column = _find_column(original_columns, ("close",))
    adjusted_close_column = _find_column(
        original_columns, ("adj_close", "adjusted_close")
    )

    if date_column is None:
        raise ValueError("Dataset must contain a Date column")
    if close_column is None and adjusted_close_column is None:
        raise ValueError("Dataset must contain Close or Adj Close prices")

    selected_columns = [original_columns[date_column]]
    for column in (close_column, adjusted_close_column):
        if column is not None and original_columns[column] not in selected_columns:
            selected_columns.append(original_columns[column])

    data = pd.read_csv(path, usecols=selected_columns)
    data.columns = [_normalize_column(column) for column in data.columns]
    if date_column != "date":
        data.rename(columns={date_column: "date"}, inplace=True)
    if close_column is not None and close_column != "close":
        data.rename(columns={close_column: "close"}, inplace=True)
    if "close" not in data.columns:
        data["close"] = pd.NA
    if "adj_close" in data.columns:
        data["close"] = data["close"].fillna(data["adj_close"])
    if "adjusted_close" in data.columns:
        data["close"] = data["close"].fillna(data["adjusted_close"])

    data["symbol"] = ticker
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    return data[["symbol", "date", "close"]]


def load_stock_data(ticker):
    ticker = str(ticker).upper().strip()
    if not ticker:
        raise ValueError("Ticker cannot be empty")
    if not re.fullmatch(r"[A-Z0-9.^-]{1,12}", ticker):
        raise ValueError("Ticker may contain only letters, numbers, '.', '^' or '-'")

    consolidated = _load_consolidated_data()
    if consolidated is not None:
        df = consolidated.loc[consolidated["symbol"] == ticker].copy()
    else:
        individual = os.path.join(DATA_DIR, "stocks", f"{ticker}.csv")
        if not os.path.isfile(individual):
            raise FileNotFoundError(
                "Dataset not found. Add data/stocks/sp500_stocks.csv "
                "or data/stocks/<TICKER>.csv"
            )
        df = _read_individual_data(individual, ticker)

    df.dropna(subset=["date", "close"], inplace=True)
    df = df[df["close"] > 0]
    df.sort_values("date", inplace=True)
    df.drop_duplicates(subset=["date"], keep="last", inplace=True)
    df.reset_index(drop=True, inplace=True)

    if len(df) < MIN_OBSERVATIONS:
        raise ValueError(
            f"{ticker} has fewer than {MIN_OBSERVATIONS} "
            "valid price observations"
        )

    return df


def get_available_tickers():
    consolidated = _load_consolidated_data()
    if consolidated is not None:
        usable = consolidated.dropna(subset=["symbol", "date", "close"])
        usable = usable[usable["close"] > 0].drop_duplicates(
            subset=["symbol", "date"], keep="last"
        )
        counts = usable.groupby("symbol", observed=True)["close"].count()
        return sorted(counts[counts >= MIN_OBSERVATIONS].index.tolist())

    stock_dir = os.path.join(DATA_DIR, "stocks")
    if not os.path.isdir(stock_dir):
        return []

    tickers = []
    for filename in os.listdir(stock_dir):
        if filename.lower().endswith(".csv"):
            ticker = filename[:-4].upper()
            try:
                load_stock_data(ticker)
            except (FileNotFoundError, ValueError):
                continue
            tickers.append(ticker)

    return sorted(tickers)
