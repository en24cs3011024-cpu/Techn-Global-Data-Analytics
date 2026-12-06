# Predictive Analytics for Stock Market Movements

A machine learning classification pipeline built in Python to predict next-day stock price direction (`Up` vs. `Down`) using historical market data and technical indicators.

![Price & Moving Averages](price_moving_averages.png)

## 1. Project Overview & Methodology
* **Data Source:** 5 years of daily OHLCV stock data fetched via `yfinance`.
* **Feature Engineering:** Engineered momentum, trend, and volatility indicators including 20-day & 50-day Simple Moving Averages (`SMA_20`, `SMA_50`), `SMA_Ratio`, 14-day Relative Strength Index (`RSI_14`), daily returns, intraday price range, and 10-day rolling volatility.
* **Validation Strategy:** Applied a strict chronological **80/20 train-test split** (`shuffle=False`) to prevent look-ahead data leakage.

## 2. Model Evaluation & Findings
![Model Evaluation](model_evaluation.png)

* **Models Evaluated:** Logistic Regression vs. Random Forest Classifier (`n_estimators=200`, `max_depth=6`).
* **Key Findings:**
  * Momentum (`RSI_14`), short-term return patterns, and moving-average ratios carry the strongest predictive signal among technical features.
  * Daily stock price direction exhibits high stochastic noise; constraining tree depth (`max_depth=6`) reduces overfitting compared to unpruned trees.
* **Limitations & Future Work:** Technical indicators alone capture historical price action but miss macroeconomic news and earnings sentiment—future iterations can incorporate NLP sentiment scores and walk-forward cross-validation.

## Project Files
* `stock_market_prediction.ipynb` — Complete Python notebook (data extraction, EDA, feature engineering, modeling, and evaluation)
* `price_moving_averages.png` — 5-year closing price trend with 20-day and 50-day SMAs
* `model_evaluation.png` — Confusion matrix and feature importance chart
