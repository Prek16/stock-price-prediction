# Stock Price Prediction

A machine learning project that predicts stock prices using Linear Regression.

## Dataset

Tesla stock data with features:
- Date
- Open, High, Low, Close prices
- Adjusted Close
- Volume

## Features

- Data preprocessing and datetime conversion
- Feature engineering (Moving Averages, Price Change)
- Linear Regression model
- Model evaluation with RMSE, MAE, R² score
- Actual vs Predicted comparison

## Results

- **R² Score**: 0.9999 (99.99% variance explained)
- **RMSE**: 1.39
- **MAE**: 0.90
- **Mean Percentage Error**: 0.04%

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Project Structure

```
stock-prediction/
├── main.py
├── requirements.txt
├── README.md
├── stock_prediction.png
└── actual_vs_predicted.csv
```
