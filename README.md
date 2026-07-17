# Stock Price Trend Predictor

A machine learning project that predicts next-day stock closing prices using historical market data and technical indicators.

## Overview

This project applies the same regression and evaluation methodology used in my [fraud-detection work](#) to financial market data — extending experience with Random Forest and Linear Regression from classification/regression tasks to time-series price forecasting.

## Approach

1. **Data**: Historical OHLCV (Open, High, Low, Close, Volume) data pulled via the `yfinance` API.
2. **Feature Engineering**:
   - Daily returns
   - Moving averages (5-day, 10-day, 20-day)
   - Rolling volatility (5-day)
   - RSI (14-day Relative Strength Index)
3. **Models**: Linear Regression and Random Forest Regressor, trained on a time-ordered 80/20 split (no shuffling, to avoid lookahead bias).
4. **Evaluation**: MAE, RMSE, R², and directional accuracy (did the model correctly predict up/down movement, independent of exact price).

## Results

_Fill in after running on your machine — e.g.:_
- Linear Regression: MAE = X, RMSE = X, R² = X
- Random Forest: MAE = X, RMSE = X, R² = X
- Directional accuracy: X%

## How to run

```bash
pip install -r requirements.txt
python stock_predictor.py
```

Change the `TICKER` variable in `stock_predictor.py` to any valid stock symbol (e.g. `"AAPL"`, `"TCS.NS"`, `"MSFT"`).

## Notes

Stock price prediction is inherently noisy and difficult — this project is meant to demonstrate applied ML methodology (feature engineering, time-series-safe evaluation, model comparison), not to serve as a trading signal.

## Author

Nallam Naga Koushik
