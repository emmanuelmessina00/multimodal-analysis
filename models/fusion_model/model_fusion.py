import numpy as np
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
        max_context: int | None = 3,
        random_state: int = 42,
    ):
        self.n_vis_features = n_vis_features
        self.hidden_vis = hidden_vis
        self.hidden_card = hidden_card
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.max_context = max_context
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

    def _forward_batch(self, X_vis_b: torch.Tensor, X_card_b: torch.Tensor) -> torch.Tensor:
        out_vis, _ = self.lstm_vis_(X_vis_b)
        out_card, _ = self.lstm_card_(X_card_b)
        fused = torch.cat([out_vis, out_card], dim=-1)
        return self.head_(fused)

    def _forward_compiled(self, X_t: torch.Tensor, compiled_info, n_card_features: int) -> torch.Tensor:
        if compiled_info is None:
            xv = X_t[:, : self.n_vis_features].unsqueeze(0)
            xc = X_t[:, self.n_vis_features :].unsqueeze(0)
            return self._forward_batch(xv, xc).squeeze(0).squeeze(-1)

        compiled, inv_order = compiled_info
        out_tensors = []
        for n_seq, seq_len, flat_idx in compiled:
            xb = X_t[flat_idx]
            xv = xb[:, : self.n_vis_features].reshape(n_seq, seq_len, self.n_vis_features)
            xc = xb[:, self.n_vis_features :].reshape(n_seq, seq_len, n_card_features)
            out_tensors.append(self._forward_batch(xv, xc).reshape(-1))

        return torch.cat(out_tensors, dim=0)[inv_order]

    def _predict_single_seq(self, X_seq: torch.Tensor, n_card_features: int, max_context: int | None) -> torch.Tensor:
        L = X_seq.shape[0]
        if L == 0:
            return torch.empty(0, dtype=torch.float32)

        xv_full = X_seq[:, : self.n_vis_features]
        xc_full = X_seq[:, self.n_vis_features :]

        if max_context is None or L <= max_context:
            return self._forward_batch(xv_full.unsqueeze(0), xc_full.unsqueeze(0)).squeeze(0).squeeze(-1)

        pred_init = self._forward_batch(
            xv_full[:max_context].unsqueeze(0),
            xc_full[:max_context].unsqueeze(0),
        ).squeeze(0).squeeze(-1)

        wv = xv_full.unfold(0, max_context, 1).transpose(1, 2)[1:]
        wc = xc_full.unfold(0, max_context, 1).transpose(1, 2)[1:]
        pred_rest = self._forward_batch(wv, wc)[:, -1, :].squeeze(-1)

        return torch.cat([pred_init, pred_rest], dim=0)

    def fit(self, X, y, seq_ids=None):
        torch.manual_seed(self.random_state)
        n_card_features = X.shape[1] - self.n_vis_features
        if n_card_features <= 0:
            raise ValueError(f"Attese piu' di {self.n_vis_features} feature totali, trovate {X.shape[1]}.")

        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        compiled_info = self._compile_buckets(seq_ids)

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
            pred = self._forward_compiled(X_t, compiled_info, n_card_features)
            cov = torch.mean((y_t - y_t.mean()) * (pred - pred.mean()))
            ccc = (2.0 * cov) / (
                y_t.var(unbiased=False) + pred.var(unbiased=False) + (y_t.mean() - pred.mean()) ** 2 + 1e-8
            )
            (1.0 - ccc).backward()
            opt.step()
        return self

    def predict(self, X, seq_ids=None):
        self.lstm_vis_.eval()
        self.lstm_card_.eval()
        self.head_.eval()
        n_card_features = X.shape[1] - self.n_vis_features
        max_context = getattr(self, "max_context", 3)

        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            if seq_ids is None:
                return self._predict_single_seq(X_t, n_card_features, max_context).numpy()

            groups = {}
            for i, sid in enumerate(seq_ids):
                groups.setdefault(sid, []).append(i)

            preds = np.empty(len(X), dtype=np.float32)
            for idxs in groups.values():
                idx_arr = np.array(idxs, dtype=np.int64)
                preds[idx_arr] = self._predict_single_seq(X_t[idx_arr], n_card_features, max_context).numpy()
            return preds