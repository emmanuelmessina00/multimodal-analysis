import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin


class ModelLevelLSTMRegressor(BaseEstimator, RegressorMixin):
    """
    Model-level Fusion (Patania et al):
    due rami LSTM unimodali paralleli (visivo e cardiaco), concatenazione
    degli stati nascosti, Dropout(0.5) e layer lineare finale ottimizzati
    congiuntamente con loss 1 - CCC.
    """

    def __init__(
        self,
        n_vis_features: int = 12,
        hidden_vis: int = 64,
        hidden_card: int = 64,
        dropout: float = 0.5,
        epochs: int = 150,
        lr: float = 1e-3,
        random_state: int = 42,
    ):
        self.n_vis_features = n_vis_features
        self.hidden_vis = hidden_vis
        self.hidden_card = hidden_card
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.random_state = random_state

    def _forward(self, X_vis: torch.Tensor, X_card: torch.Tensor) -> torch.Tensor:
        out_vis, _ = self.lstm_vis_(X_vis)
        out_card, _ = self.lstm_card_(X_card)
        fused = torch.cat([out_vis, out_card], dim=-1)
        return self.head_(fused).squeeze(0).squeeze(-1)

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        n_card_features = X.shape[1] - self.n_vis_features
        if n_card_features <= 0:
            raise ValueError(f"Attese piu' di {self.n_vis_features} feature totali, trovate {X.shape[1]}.")

        X_vis = torch.tensor(X[:, : self.n_vis_features], dtype=torch.float32).unsqueeze(0)
        X_card = torch.tensor(X[:, self.n_vis_features :], dtype=torch.float32).unsqueeze(0)
        y_t = torch.tensor(y, dtype=torch.float32)

        self.lstm_vis_ = nn.LSTM(self.n_vis_features, self.hidden_vis, batch_first=True)
        self.lstm_card_ = nn.LSTM(n_card_features, self.hidden_card, batch_first=True)
        self.head_ = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_vis + self.hidden_card, 1),
        )

        params = (
            list(self.lstm_vis_.parameters())
            + list(self.lstm_card_.parameters())
            + list(self.head_.parameters())
        )
        opt = torch.optim.Adam(params, lr=self.lr)

        self.lstm_vis_.train()
        self.lstm_card_.train()
        self.head_.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            pred = self._forward(X_vis, X_card)
            cov = torch.mean((y_t - y_t.mean()) * (pred - pred.mean()))
            ccc = (2.0 * cov) / (
                y_t.var(unbiased=False) + pred.var(unbiased=False) + (y_t.mean() - pred.mean()) ** 2 + 1e-8
            )
            (1.0 - ccc).backward()
            opt.step()
        return self

    def predict(self, X):
        self.lstm_vis_.eval()
        self.lstm_card_.eval()
        self.head_.eval()
        with torch.no_grad():
            X_vis = torch.tensor(X[:, : self.n_vis_features], dtype=torch.float32).unsqueeze(0)
            X_card = torch.tensor(X[:, self.n_vis_features :], dtype=torch.float32).unsqueeze(0)
            return self._forward(X_vis, X_card).numpy()