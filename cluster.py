import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from models.clustering import (
    DEFAULT_CSV_PATH,
    prepare_cluster_dataset,
    run_bimodal_idec_experiments,
    run_classical_baselines,
    run_scaling_ablation,
)
from models.clustering.plots import plot_ablation0, plot_clustering_summary


def run_baselines_stage(df, df_p1, X, kept_cols, args, plots_dir) -> None:
    # Ablation 0: Global vs Within-Participant
    ab0_df, contingencies = run_scaling_ablation(df, pca_dim=6, k_range=[3, 4], seed=args.seed)
    ab0_df.to_csv(os.path.join(args.out_dir, "ablation0_scaling.csv"), index=False)
    for (tag, k), ct in contingencies.items():
        ct.to_csv(os.path.join(args.out_dir, f"contingency_{tag}_k{k}.csv"))

    print("\n=== ABLATION 0: SCALING GLOBALE VS WITHIN-PARTICIPANT (PCA d=6) ===")
    print(ab0_df.round(3).to_string(index=False))

    # 2. Baseline L1 (2D) e L2 (PCA) su all_691 e partita1_586
    base_all, parts_all = run_classical_baselines(
        df, dataset_name="all_691", pca_dims=args.pca_dims, k_range=args.k_range, seed=args.seed
    )
    base_p1, _ = run_classical_baselines(
        df_p1, dataset_name="partita1_586", pca_dims=args.pca_dims, k_range=args.k_range, seed=args.seed
    )
    pd.concat([base_all, base_p1], ignore_index=True).to_csv(
        os.path.join(args.out_dir, "baselines_l1_l2.csv"), index=False
    )

    print("\n=== BASELINE L1 (2D) VS L2 (PCA) — ALL (691) ===")
    print(base_all.round(3).to_string(index=False))

    # Sessioni e plot di riferimento (PCA d=6, k=3)
    plot_ablation0(contingencies, plots_dir, k=3)
    if ("L2_PCA", "KMeans", 6, 3) in parts_all:
        Z_pca, pca_labs, meta_all = parts_all[("L2_PCA", "KMeans", 6, 3)]
        sess_ct = pd.crosstab(meta_all["session_id"], pca_labs, normalize="index")
        sess_ct.to_csv(os.path.join(args.out_dir, "baseline_pca_d6_k3_sessions.csv"))
        plot_clustering_summary(Z_pca, pca_labs, meta_all, X, kept_cols, plots_dir, name="pca_d6_k3")


def run_deep_stage(df, df_p1, X, kept_cols, args, plots_dir) -> None:
    #Bimodal AE + IDEC su all_691 e partita1_586
    deep_all, deep_parts = run_bimodal_idec_experiments(
        df, dataset_name="all_691", latent_dims=args.pca_dims, k_range=args.k_range, seed=args.seed
    )
    deep_p1, _ = run_bimodal_idec_experiments(
        df_p1, dataset_name="partita1_586", latent_dims=args.pca_dims, k_range=args.k_range, seed=args.seed
    )
    pd.concat([deep_all, deep_p1], ignore_index=True).to_csv(
        os.path.join(args.out_dir, "deep_bimodal_idec.csv"), index=False
    )

    print("\n=== L3 BIMODAL AE & IDEC — ALL (691) ===")
    print(deep_all.round(3).to_string(index=False))
    print("\n=== L3 BIMODAL AE & IDEC — PARTITA 1 (586) ===")
    print(deep_p1.round(3).to_string(index=False))

    # Sessioni e plot riassuntivi per d=4 e d=6 (k=3)
    for d in (4, 6):
        key = ("L3_BimodalAE_IDEC", "IDEC", d, 3)
        if key in deep_parts:
            Z_idec, idec_labs, meta_all = deep_parts[key]
            sess_ct = pd.crosstab(meta_all["session_id"], idec_labs, normalize="index")
            sess_ct.to_csv(os.path.join(args.out_dir, f"idec_d{d}_k3_sessions.csv"))
            print(f"\n=== DISTRIBUZIONE PER SESSIONE (IDEC, d={d}, k=3) ===")
            print(sess_ct.round(3).to_string())
            plot_clustering_summary(Z_idec, idec_labs, meta_all, X, kept_cols, plots_dir, name=f"idec_d{d}_k3")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline di Clustering Multimodale")
    parser.add_argument("--csv", default=DEFAULT_CSV_PATH, help="Percorso a late_fusion_all.csv")
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "data", "processed", "clustering"))
    parser.add_argument("--stage", choices=["baselines", "deep", "all"], default="baselines")
    parser.add_argument("--pca-dims", type=int, nargs="+", default=[4, 6])
    parser.add_argument("--k-range", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    plots_dir = os.path.join(args.out_dir, "plots")

    df = pd.read_csv(args.csv)
    df_p1 = df[df["match_id"] == "match_01"].reset_index(drop=True)
    X, _, kept_cols, _, _, _ = prepare_cluster_dataset(df, within_participant=True)

    if args.stage in ("baselines", "all"):
        run_baselines_stage(df, df_p1, X, kept_cols, args, plots_dir)
    if args.stage in ("deep", "all"):
        run_deep_stage(df, df_p1, X, kept_cols, args, plots_dir)


if __name__ == "__main__":
    main()