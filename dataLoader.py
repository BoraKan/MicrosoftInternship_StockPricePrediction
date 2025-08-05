import yfinance as yf
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_data(ticker="MSFT", start="2012-01-01", end=None):
    import datetime
    if end is None:
        end = datetime.date.today().strftime('%Y-%m-%d')
    df = yf.download(ticker, start=start, end=end)
    data = df[['Close']].values.astype(float)
    return data

def preprocess_data(data, window_size=20):
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)

    X, y = [], []
    for i in range(len(data_scaled) - window_size):
        X.append(data_scaled[i:i+window_size])
        y.append(data_scaled[i+window_size])
    return np.array(X), np.array(y), scaler
