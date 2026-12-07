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

    @staticmethod
    def _compile_buckets(seq_ids):
        if seq_ids is None:
            return None
        groups = {}
        for i, sid in enumerate(seq_ids):
            groups.setdefault(sid, []).append(i)

        buckets = {}
        for idxs in groups.values():
            buckets.setdefault(len(idxs), []).append(idxs)

        compiled, idx_order = [], []
        for seq_len, list_of_idxs in buckets.items():
            flat_idx = np.array([i for idxs in list_of_idxs for i in idxs], dtype=np.int64)
            compiled.append((len(list_of_idxs), seq_len, flat_idx))
            idx_order.extend(flat_idx.tolist())

        inv_order = np.argsort(idx_order)
        return compiled, inv_order

    def _forward_compiled(self, X_t: torch.Tensor, compiled_info) -> torch.Tensor:
        if compiled_info is None:
            out, _ = self.lstm_(X_t.unsqueeze(0))
            return self.head_(out).squeeze(0).squeeze(-1)

        compiled, inv_order = compiled_info
        n_feat = X_t.shape[1]
        out_tensors = []
        for n_seq, seq_len, flat_idx in compiled:
            X_batch = X_t[flat_idx].reshape(n_seq, seq_len, n_feat)
            out, _ = self.lstm_(X_batch)
            out_tensors.append(self.head_(out).reshape(-1))

        all_preds = torch.cat(out_tensors, dim=0)
        return all_preds[inv_order]

    def fit(self, X, y, seq_ids=None):
        torch.manual_seed(self.random_state)
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        compiled_info = self._compile_buckets(seq_ids)

        self.lstm_ = nn.LSTM(X.shape[1], self.hidden_size, batch_first=True)
        self.head_ = nn.Sequential(nn.Dropout(self.dropout), nn.Linear(self.hidden_size, 1))
        opt = torch.optim.Adam(list(self.lstm_.parameters()) + list(self.head_.parameters()), lr=self.lr)

        self.lstm_.train()
        self.head_.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            pred = self._forward_compiled(X_t, compiled_info)
            cov = torch.mean((y_t - y_t.mean()) * (pred - pred.mean()))
            ccc = (2.0 * cov) / (y_t.var(unbiased=False) + pred.var(unbiased=False) + (y_t.mean() - pred.mean()) ** 2 + 1e-8)
            (1.0 - ccc).backward()
            opt.step()
        return self

    def predict(self, X, seq_ids=None):
        self.lstm_.eval()
        self.head_.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            compiled_info = self._compile_buckets(seq_ids)
            return self._forward_compiled(X_t, compiled_info).numpy()