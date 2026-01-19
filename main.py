import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import yfinance as yf

# Load stock data
df = pd.read_csv('/home/prekshaagrawal/Downloads/datasetsandcodefilesstockmarketprediction/tesla.csv')

# Convert Date to datetime
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
df = df.sort_values('Date').reset_index(drop=True)

print("Dataset loaded and sorted")
print(df.head())

# Feature engineering
df['Days'] = np.arange(len(df))
df['MA_5'] = df['Close'].rolling(window=5).mean()
df['MA_20'] = df['Close'].rolling(window=20).mean()
df['Price_Change'] = df['Close'].diff()

# Drop NaN values
df = df.dropna()

print("\nFeatures created")
print(df.head())

# Prepare features and target
X = df[['Days', 'Open', 'High', 'Low', 'Volume', 'MA_5', 'MA_20', 'Price_Change']]
y = df['Close']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel trained successfully")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Evaluation:")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")
print(f"R² Score: {r2:.4f}")

# Visualization
plt.figure(figsize=(12, 6))
plt.plot(y_test.values, label='Actual', linewidth=2)
plt.plot(y_pred, label='Predicted', linewidth=2)
plt.xlabel('Test Samples')
plt.ylabel('Stock Price')
plt.title('Stock Price Prediction - Linear Regression')
plt.legend()
plt.grid(True)
plt.savefig('stock_prediction.png')
plt.show()

print("\nPrediction plot saved as 'stock_prediction.png'")

# Create comparison dataframe
comparison_df = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred,
    'Difference': y_test.values - y_pred,
    'Percentage_Error': ((y_test.values - y_pred) / y_test.values * 100)
})

print("\nComparison of Actual vs Predicted (First 20 samples):")
print(comparison_df.head(20))

print("\nComparison Statistics:")
print(f"Mean Difference: {comparison_df['Difference'].mean():.2f}")
print(f"Std Dev of Difference: {comparison_df['Difference'].std():.2f}")
print(f"Mean Percentage Error: {comparison_df['Percentage_Error'].mean():.2f}%")

# Save comparison to CSV
comparison_df.to_csv('actual_vs_predicted.csv', index=False)
print("\nComparison saved to 'actual_vs_predicted.csv'")
