"""
Stock Price Trend Predictor
----------------------------
Predicts next-day closing price movement using historical stock data
and technical indicators. Built with yfinance, Pandas, and Scikit-learn.

Author: Nallam Naga Koushik
"""

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# -----------------------------
# 1. Fetch historical stock data
# -----------------------------
TICKER = "AAPL"          # change to any ticker, e.g. "TCS.NS", "INFY.NS", "MSFT"
PERIOD = "2y"             # 2 years of daily data
INTERVAL = "1d"

print(f"Fetching {PERIOD} of {INTERVAL} data for {TICKER}...")
df = yf.download(TICKER, period=PERIOD, interval=INTERVAL)
df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

# -----------------------------
# 2. Feature engineering (technical indicators)
# -----------------------------
def add_features(data):
    data = data.copy()

    # Daily return
    data["Return"] = data["Close"].pct_change()

    # Moving averages
    data["MA_5"] = data["Close"].rolling(window=5).mean()
    data["MA_10"] = data["Close"].rolling(window=10).mean()
    data["MA_20"] = data["Close"].rolling(window=20).mean()

    # Volatility (rolling std of returns)
    data["Volatility_5"] = data["Return"].rolling(window=5).std()

    # RSI (Relative Strength Index, 14-day)
    delta = data["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    data["RSI_14"] = 100 - (100 / (1 + rs))

    # Target: next day's closing price
    data["Target"] = data["Close"].shift(-1)

    return data.dropna()

df_feat = add_features(df)

FEATURES = ["Open", "High", "Low", "Close", "Volume",
            "Return", "MA_5", "MA_10", "MA_20", "Volatility_5", "RSI_14"]
X = df_feat[FEATURES]
y = df_feat["Target"]

# -----------------------------
# 3. Train/test split (time-ordered, no shuffling — important for time series)
# -----------------------------
split_idx = int(len(df_feat) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# -----------------------------
# 4. Train models
# -----------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42),
}

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    predictions[name] = preds

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    print(f"\n{name}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R2:   {r2:.4f}")

# -----------------------------
# 5. Directional accuracy (did we get up/down right, even if price is off?)
# -----------------------------
actual_direction = np.sign(y_test.values - X_test["Close"].values)
for name, preds in predictions.items():
    pred_direction = np.sign(preds - X_test["Close"].values)
    directional_accuracy = (actual_direction == pred_direction).mean()
    print(f"{name} directional accuracy: {directional_accuracy:.2%}")

# -----------------------------
# 6. Plot actual vs predicted (best model)
# -----------------------------
best_model_name = min(results, key=lambda k: results[k]["RMSE"])
plt.figure(figsize=(12, 6))
plt.plot(y_test.values, label="Actual Close Price", linewidth=2)
plt.plot(predictions[best_model_name], label=f"Predicted ({best_model_name})", linestyle="--")
plt.title(f"{TICKER} — Actual vs Predicted Closing Price")
plt.xlabel("Trading Days (Test Period)")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.savefig("prediction_plot.png", dpi=150)
print("\nSaved chart to prediction_plot.png")
