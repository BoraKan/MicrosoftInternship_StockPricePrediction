import torch
import numpy as np
import matplotlib.pyplot as plt
from dataLoader import load_data, preprocess_data
from lstmModel import LSTMModel
from trainer import train_model
from tester import test_model
from metrics import calculate_metrics


# Hyperparams
WINDOW_SIZE = 20
EPOCHS = 100
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data
raw_data = load_data()
X, y, scaler = preprocess_data(raw_data, WINDOW_SIZE)

split = int(len(X) * 0.8)
X_train, y_train = X[:split], y[:split]
X_test, y_test = X[split:], y[split:]

X_train = torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).to(DEVICE)
X_test = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).to(DEVICE)

# Model
model = LSTMModel()
train_model(model, X_train, y_train, EPOCHS, LR, DEVICE)

# Test
pred, actual = test_model(model, X_test, y_test)

# Inverse scale
predicted_prices = scaler.inverse_transform(pred)
actual_prices = scaler.inverse_transform(actual)

# Metrics
mse, mae = calculate_metrics(actual_prices, predicted_prices)
print(f"\nTest MSE: {mse:.4f}, MAE: {mae:.4f}")

# Plot
plt.figure(figsize=(12, 6))
plt.plot(actual_prices, label="Gerçek")
plt.plot(predicted_prices, label="Tahmin")
plt.title("MSFT Hisse Senedi Tahmini")
plt.xlabel("Gün")
plt.ylabel("Fiyat ($)")
plt.legend()
plt.grid(True)
plt.show()
