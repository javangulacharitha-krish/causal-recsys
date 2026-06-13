"""
Phase 5 — Evaluation: NDCG@K, Precision@K, HR@K, catalog coverage,
popularity bias, and CATE calibration plots.

All metrics are computed over the FULL item catalog (fair comparison):
  - MF models score all N movies via a single matrix multiply.
  - DR CATE ranker uses a pre-built full-catalog score table.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.models import MatrixFactorization


# ─── recommendation generation ────────────────────────────────────────────


def generate_recommendations_mf(
    model: MatrixFactorization,
    test_df: pd.DataFrame,
    k: int = 10,
    device: str = "cpu",
) -> Dict[int, List[int]]:
    """
    Generate top-k recommendations for every user in test_df.
    Uses a single (n_users × n_movies) matrix multiply — much faster
    than the previous per-user loop.
    Returns {user_idx: [movie_idx, ...]}.
    """
    model.eval()
    model = model.to(device)

    with torch.no_grad():
        # Full score matrix: (n_users, n_movies)
        scores = model.score_all_users(device=device)  # tensor on CPU

    scores_np = scores.numpy()  # (n_users, n_movies)

    user_idxs = test_df["user_idx"].unique()
    recommendations: Dict[int, List[int]] = {}

    for uid in user_idxs:
        top_k = np.argpartition(scores_np[uid], -k)[-k:]
        top_k = top_k[np.argsort(scores_np[uid][top_k])[::-1]].tolist()
        recommendations[uid] = top_k

    return recommendations


def generate_recommendations_cate(
    catalog_cate_df: pd.DataFrame,
    k: int = 10,
) -> Dict[int, List[int]]:
    """
    Generate top-k recommendations ranked by CATE score over the FULL catalog.

    catalog_cate_df must contain [user_idx, movie_idx, cate] for ALL
    (user, item) pairs — not just observed interactions.  This is produced by
    causal_model.build_full_catalog_cate().

    Returns {user_idx: [movie_idx, ...]}.
    """
    recommendations: Dict[int, List[int]] = {}
    for uid, group in catalog_cate_df.groupby("user_idx"):
        top_k = group.nlargest(k, "cate")["movie_idx"].tolist()
        recommendations[uid] = top_k
    return recommendations


def generate_recommendations_hybrid(
    model: MatrixFactorization,
    catalog_cate_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int = 10,
    alpha: float = 0.6,
    device: str = "cpu",
) -> Dict[int, List[int]]:
    """
    Hybrid ranker: combine MF logit (collaborative signal) with CATE
    (causal debiasing signal).

        final_score = alpha * norm(MF_logit) + (1 - alpha) * norm(CATE)

    Both scores are min-max normalised per user before combining so they
    are on the same scale.  alpha=1.0 → pure MF; alpha=0.0 → pure CATE.

    This is the recommended production approach: MF provides personalization,
    CATE provides causal debiasing of popularity.

    Returns {user_idx: [movie_idx, ...]}.
    """
    model.eval()
    model = model.to(device)

    with torch.no_grad():
        mf_scores = model.score_all_users(device=device).numpy()  # (n_users, n_movies)

    n_movies = model.movie_emb.num_embeddings

    # Build per-user CATE dict: {user_idx: {movie_idx: cate}} using groupby
    # (avoids a full 22M-row pivot which is slow to transpose)
    cate_by_user: Dict[int, Dict[int, float]] = {}
    for uid, grp in catalog_cate_df.groupby("user_idx"):
        cate_by_user[int(uid)] = dict(
            zip(grp["movie_idx"].astype(int), grp["cate"].astype(float))
        )

    def norm(x: np.ndarray) -> np.ndarray:
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + 1e-9)

    test_user_idxs = test_df["user_idx"].unique()
    recommendations: Dict[int, List[int]] = {}

    for uid in test_user_idxs:
        uid = int(uid)
        mf_row = mf_scores[uid]

        # Build CATE array for this user over all movie indices
        user_cate = cate_by_user.get(uid, {})
        cate_row = np.array([user_cate.get(mid, 0.0) for mid in range(n_movies)])

        combined = alpha * norm(mf_row) + (1.0 - alpha) * norm(cate_row)
        top_k = np.argpartition(combined, -k)[-k:]
        top_k = top_k[np.argsort(combined[top_k])[::-1]].tolist()
        recommendations[uid] = top_k

    return recommendations


# ─── metrics (vectorized) ─────────────────────────────────────────────────


def _build_liked_sets(test_df: pd.DataFrame) -> Dict[int, set]:
    """Build {user_idx: set(liked movie_idxs)} from test_df."""
    liked: Dict[int, set] = defaultdict(set)
    pos = test_df[test_df["liked"] == 1][["user_idx", "movie_idx"]]
    for uid, mid in zip(pos["user_idx"].values, pos["movie_idx"].values):
        liked[uid].add(int(mid))
    return liked


def ndcg_at_k(
    recommendations: Dict[int, List[int]],
    test_df: pd.DataFrame,
    k: int = 10,
) -> float:
    """Mean NDCG@k. Relevance = binary (liked=1)."""
    liked = _build_liked_sets(test_df)
    scores = []
    for uid, rec_list in recommendations.items():
        if uid not in liked or not liked[uid]:
            continue
        gains = [1.0 if mid in liked[uid] else 0.0 for mid in rec_list[:k]]
        dcg  = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
        n_rel = min(len(liked[uid]), k)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(n_rel))
        if idcg > 0:
            scores.append(dcg / idcg)
    return float(np.mean(scores)) if scores else 0.0


def precision_at_k(
    recommendations: Dict[int, List[int]],
    test_df: pd.DataFrame,
    k: int = 10,
) -> float:
    """Mean Precision@k — fraction of top-k that are actually liked."""
    liked = _build_liked_sets(test_df)
    scores = []
    for uid, rec_list in recommendations.items():
        if uid not in liked or not liked[uid]:
            continue
        hits = sum(1 for mid in rec_list[:k] if mid in liked[uid])
        scores.append(hits / k)
    return float(np.mean(scores)) if scores else 0.0


def hit_rate_at_k(
    recommendations: Dict[int, List[int]],
    test_df: pd.DataFrame,
    k: int = 10,
) -> float:
    """Fraction of users who have at least one liked item in top-k."""
    liked = _build_liked_sets(test_df)
    hits = sum(
        1
        for uid, recs in recommendations.items()
        if uid in liked and any(m in liked[uid] for m in recs[:k])
    )
    return hits / max(len(recommendations), 1)


def catalog_coverage(
    recommendations: Dict[int, List[int]],
    all_movie_idxs: List[int],
) -> float:
    """Fraction of item catalogue recommended at least once."""
    rec_items: set = set()
    for recs in recommendations.values():
        rec_items.update(recs)
    return len(rec_items) / len(all_movie_idxs)


def avg_popularity_bias(
    recommendations: Dict[int, List[int]],
    movie_pop: Dict[int, int],
) -> float:
    """
    Mean exposure count of recommended items.
    Lower = less biased toward popular items.
    """
    pops = [
        movie_pop.get(mid, 0)
        for recs in recommendations.values()
        for mid in recs
    ]
    return float(np.mean(pops)) if pops else 0.0


# ─── full comparison table ────────────────────────────────────────────────


def evaluate_all(
    systems: Dict[str, Dict[int, List[int]]],
    test_df: pd.DataFrame,
    all_movie_idxs: List[int],
    movie_pop_by_idx: Dict[int, int],
    k: int = 10,
) -> pd.DataFrame:
    rows = []
    for name, recs in systems.items():
        rows.append(
            {
                "Method":          name,
                f"NDCG@{k}":       round(ndcg_at_k(recs, test_df, k),       4),
                f"Precision@{k}":  round(precision_at_k(recs, test_df, k),  4),
                f"HR@{k}":         round(hit_rate_at_k(recs, test_df, k),   4),
                "Coverage":        round(catalog_coverage(recs, all_movie_idxs), 4),
                "Avg Popularity":  round(avg_popularity_bias(recs, movie_pop_by_idx), 1),
            }
        )
    return pd.DataFrame(rows).set_index("Method")


# ─── visualisations ───────────────────────────────────────────────────────


def plot_cate_analysis(df: pd.DataFrame, save_path: str = "causal_eval.png"):
    """
    Two-panel figure:
    Left  — CATE distribution (heterogeneity check)
    Right — Actual conversion rate by CATE quartile (calibration check)

    A well-calibrated causal model should show monotonically increasing
    conversion rates from Q1 → Q4.
    """
    if "cate" not in df.columns:
        print("No CATE column found — skipping plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Panel 1: CATE distribution
    axes[0].hist(df["cate"], bins=60, color="purple", alpha=0.75, edgecolor="white")
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1.5, label="Zero effect")
    axes[0].set_title("CATE Distribution", fontsize=13)
    axes[0].set_xlabel("Causal Effect Estimate")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    # Panel 2: Calibration — conversion rate by CATE quartile
    df = df.copy()
    df["cate_q"] = pd.qcut(df["cate"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    conv = df.groupby("cate_q", observed=True)["liked"].mean()
    bars = conv.plot(kind="bar", ax=axes[1], color="teal", edgecolor="white")
    axes[1].set_title("Conversion Rate by CATE Quartile", fontsize=13)
    axes[1].set_xlabel("CATE Quartile (Q1=lowest, Q4=highest)")
    axes[1].set_ylabel("Actual Like Rate")
    axes[1].set_xticklabels(["Q1 (low)", "Q2", "Q3", "Q4 (high)"], rotation=0)

    for bar in axes[1].patches:
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved CATE analysis plot → {save_path}")


def plot_training_curves(
    histories: Dict[str, list],
    save_path: str = "training_curves.png",
):
    """Plot loss curves for all trained models."""
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = {"Baseline CF": "steelblue", "IPS-corrected CF": "darkorange"}
    for name, hist in histories.items():
        ax.plot(
            range(1, len(hist) + 1), hist,
            label=name, color=colors.get(name),
            marker="o", markersize=4,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Curves")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved training curves → {save_path}")


def plot_metric_comparison(
    results_df: pd.DataFrame,
    save_path: str = "metric_comparison.png",
):
    """Bar chart comparing all methods across all metrics."""
    metrics = [c for c in results_df.columns if c != "Avg Popularity"]
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    colors = ["steelblue", "darkorange", "teal"]
    methods = results_df.index.tolist()

    for ax, metric in zip(axes, metrics):
        vals = results_df[metric].values
        bars = ax.bar(methods, vals, color=colors[: len(methods)], edgecolor="white")
        ax.set_title(metric, fontsize=11)
        ax.set_ylim(0, min(vals.max() * 1.25, 1.0))
        ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8,
            )

    plt.suptitle("Method Comparison — All Metrics", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved metric comparison → {save_path}")
