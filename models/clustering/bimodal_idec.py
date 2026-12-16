import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
import pandas as pd
from models.clustering.baselines import evaluate_partition
from models.clustering.preprocessing import prepare_cluster_dataset

class BimodalAE(nn.Module):
    def __init__(self, card_dim: int = 6, vis_dim: int = 12, latent_dim: int = 6, dropout: float = 0.1):
        super(BimodalAE, self).__init__()
        self.card_dim = card_dim
        self.vis_dim = vis_dim
        self.latent_dim = latent_dim
        self.enc_card= nn.Sequential(
            nn.Linear(self.card_dim, 12),
            nn.LayerNorm(12),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(12, 8),
            nn.GELU())

        self.enc_vis = nn.Sequential(
            nn.Linear(self.vis_dim, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(16, 8),
            nn.GELU())

        self.fc_latent = nn.Linear(16, latent_dim)
        self.dec_shared= nn.Sequential(
            nn.Linear(self.latent_dim, 16),
            nn.GELU(),
        )
        self.dec_card= nn.Sequential(
            nn.Linear(16, 12),
            nn.GELU(),
            nn.Linear(12, card_dim),
        )
        self.dec_vis = nn.Sequential(
            nn.Linear(16, 16),
            nn.GELU(),
            nn.Linear(16, vis_dim),
        )

    def encode(self, x_card: torch.Tensor, x_vis: torch.Tensor) -> torch.Tensor:
        enc_vis= self.enc_vis(x_vis)
        enc_card= self.enc_card(x_card)
        z= self.fc_latent(torch.cat([enc_vis, enc_card], dim=1))
        return z

    def forward(self, x_card: torch.Tensor, x_vis: torch.Tensor):
        z = self.encode(x_card, x_vis)
        h= self.dec_shared(z)
        recon_card= self.dec_card(h)
        recon_vis= self.dec_vis(h)
        return z, recon_card, recon_vis

class BimodalIDEC(nn.Module):
    def __init__(self, ae: BimodalAE, n_clusters: int = 3, alpha: float = 1.0):
        super(BimodalIDEC, self).__init__()
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.ae = ae
        self.centers = nn.Parameter(torch.zeros(n_clusters, ae.latent_dim))

    def soft_assign(self,z: torch.Tensor)->torch.Tensor:
        dist_sq = torch.sum((z.unsqueeze(1) - self.centers.unsqueeze(0)) ** 2, dim=2)
        q = (1.0 + dist_sq / self.alpha) ** (-(self.alpha + 1.0) / 2.0)
        q = q / torch.sum(q, dim=1, keepdim=True)
        return q
    def forward(self, x_card: torch.Tensor, x_vis: torch.Tensor):
        z,recon_card,recon_vis = self.ae(x_card, x_vis)
        q=self.soft_assign(z)
        return z, recon_card, recon_vis,q

    @staticmethod
    def target_distribution(q: torch.Tensor)->torch.Tensor:
        weight = (q ** 2) / torch.sum(q, dim=0, keepdim=True)
        return weight / torch.sum(weight, dim=1, keepdim=True)



def train_bimodal_idec(
        X_card: np.ndarray,
        X_vis: np.ndarray,
        latent_dim: int = 6,
        n_clusters: int = 3,
        pretrain_epochs: int = 150,
        idec_epochs: int = 100,
        batch_size: int = 64,
        lr_pretrain: float = 1e-3,
        lr_idec: float = 5e-4,
        gamma: float = 0.1,
        update_interval: int = 5,
        tol: float = 0.01,
        seed: int = 42,

) -> dict:
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')

        X_card_t = torch.tensor(X_card, dtype=torch.float, device=device)
        X_vis_t = torch.tensor(X_vis, dtype=torch.float, device=device)

        tensor_dataset = TensorDataset(X_card_t, X_vis_t, torch.arange(len(X_card_t)))
        loader = DataLoader(tensor_dataset, batch_size=batch_size, shuffle=True)

        # Pretraining AutoEncoder
        ae = BimodalAE(card_dim=X_card.shape[1], vis_dim=X_vis.shape[1], latent_dim=latent_dim).to(device)
        optimizer = torch.optim.AdamW(ae.parameters(), lr=lr_pretrain, weight_decay=1e-4)
        mse = nn.MSELoss()

        ae.train()
        for epoch in range(pretrain_epochs):
            for xb_card, xb_vis, _ in loader:
                optimizer.zero_grad()
                _, rc, rv = ae(xb_card, xb_vis)
                loss = mse(rc, xb_card) + mse(rv, xb_vis)
                loss.backward()
                optimizer.step()

        #Inizializzazione centroidi di K-means
        ae.eval()

        with torch.no_grad():
            z_pre= ae.encode(X_card_t, X_vis_t).cpu().numpy()

        km= KMeans(n_clusters=n_clusters, n_init=30,random_state=seed).fit(z_pre)
        model=BimodalIDEC(ae,n_clusters=n_clusters).to(device)
        model.centers.data.copy_(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=device))
        y_pred_last=km.labels_.copy()

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_idec, weight_decay=1e-4)

        for epoch in range(idec_epochs):
            # 1. Ogni `update_interval` epoche aggiorna il target P su tutto il dataset
            if epoch % update_interval == 0:
                model.eval()
                with torch.no_grad():
                    _, _, _, q_all = model(X_card_t, X_vis_t)
                    p_all = BimodalIDEC.target_distribution(q_all)

                y_pred = q_all.argmax(dim=1).cpu().numpy()
                if epoch > 0 and np.mean(y_pred != y_pred_last) < tol:
                    break
                y_pred_last = y_pred

            # 2. Aggiornamento pesi sui mini-batch (ricostruzione + KL)
            model.train()
            for xb_card, xb_vis, idx in loader:
                optimizer.zero_grad()
                _, rc, rv, q = model(xb_card, xb_vis)
                loss_rec = mse(rc, xb_card) + mse(rv, xb_vis)
                loss_kl = F.kl_div(
                    torch.log(q.clamp(min=1e-10)),
                    p_all[idx],
                    reduction="batchmean",
                )
                loss = loss_rec + gamma * loss_kl
                loss.backward()
                optimizer.step()

            # Estrazione embedding e assegnazioni finali
        model.eval()
        with torch.no_grad():
            z_idec, _, _, q_idec = model(X_card_t, X_vis_t)

        return {
            "z_pre": z_pre,
            "labels_pre": km.labels_,
            "z_idec": z_idec.cpu().numpy(),
            "labels_idec": q_idec.argmax(dim=1).cpu().numpy(),
            "q_idec": q_idec.cpu().numpy(),
            "model": model,
        }

def run_bimodal_idec_experiments(
    df: pd.DataFrame,
    dataset_name: str = "all_691",
    latent_dims: list[int] = [4, 6],
    k_range: list[int] = [2, 3, 4, 5],
    within_participant: bool = True,
    gamma: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    X, meta_df, _, cardiac_idx, visual_idx, _ = prepare_cluster_dataset(
        df, within_participant=within_participant
    )
    X_card = X[:, cardiac_idx]
    X_vis = X[:, visual_idx]

    rows = []
    partitions = {}

    for d in latent_dims:
        for k in k_range:
            res = train_bimodal_idec(
                X_card,
                X_vis,
                latent_dim=d,
                n_clusters=k,
                gamma=gamma,
                seed=seed,
            )

            for level, algo, z, labs in [
                ("L3_BimodalAE", "KMeans", res["z_pre"], res["labels_pre"]),
                ("L3_BimodalAE_IDEC", "IDEC", res["z_idec"], res["labels_idec"]),
            ]:
                rows.append({
                    "dataset": dataset_name,
                    "level": level,
                    "algo": algo,
                    "latent_dim": d,
                    "k": k,
                    **evaluate_partition(z, labs, meta_df),
                })
                partitions[(level, algo, d, k)] = (z, labs, meta_df)

    return pd.DataFrame(rows), partitions