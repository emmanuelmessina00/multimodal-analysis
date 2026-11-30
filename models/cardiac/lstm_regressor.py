import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin


class LSTMRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, hidden_size: int = 64, dropout: float = 0.5, epochs: int = 150, lr: float = 1e-3, random_state: int = 42):
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(0)
        y_t = torch.tensor(y, dtype=torch.float32)

        self.lstm_ = nn.LSTM(X.shape[1], self.hidden_size, batch_first=True)
        self.head_ = nn.Sequential(nn.Dropout(self.dropout), nn.Linear(self.hidden_size, 1))
        opt = torch.optim.Adam(list(self.lstm_.parameters()) + list(self.head_.parameters()), lr=self.lr)

        self.lstm_.train()
        self.head_.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            out, _ = self.lstm_(X_t)
            pred = self.head_(out).squeeze(0).squeeze(-1)
            cov = torch.mean((y_t - y_t.mean()) * (pred - pred.mean()))
            ccc = (2.0 * cov) / (y_t.var(unbiased=False) + pred.var(unbiased=False) + (y_t.mean() - pred.mean()) ** 2 + 1e-8)
            (1.0 - ccc).backward()
            opt.step()
        return self

    def predict(self, X):
        self.lstm_.eval()
        self.head_.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(0)
            out, _ = self.lstm_(X_t)
            return self.head_(out).squeeze(0).squeeze(-1).numpy()