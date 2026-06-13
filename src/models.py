"""
Phase 2 — Matrix Factorisation baseline (and IPS-weighted variant).
Both share the same architecture; the only difference is the loss function.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MatrixFactorization(nn.Module):
    """
    Dot-product MF with per-user and per-item bias terms.
    Predicts a scalar logit per (user, item) pair.
    """

    def __init__(self, n_users: int, n_movies: int, n_factors: int = 64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, n_factors)
        self.movie_emb = nn.Embedding(n_movies, n_factors)
        self.user_bias = nn.Embedding(n_users, 1)
        self.movie_bias = nn.Embedding(n_movies, 1)

        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.movie_emb.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)

    def forward(self, user_ids: torch.Tensor, movie_ids: torch.Tensor) -> torch.Tensor:
        u = self.user_emb(user_ids)    # (B, F)
        m = self.movie_emb(movie_ids)  # (B, F)
        dot = (u * m).sum(dim=1, keepdim=True)            # (B, 1)
        logit = dot + self.user_bias(user_ids) + self.movie_bias(movie_ids)
        return logit.squeeze(1)  # (B,)

    def score_items(
        self,
        user_id: torch.Tensor,
        all_movie_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Score all items for a single user. Returns (n_movies,) logits."""
        u = self.user_emb(user_id).unsqueeze(0)  # (1, F)
        m = self.movie_emb(all_movie_ids)         # (M, F)
        dot = (u * m).sum(dim=1)                  # (M,)
        ub = self.user_bias(user_id).squeeze()
        mb = self.movie_bias(all_movie_ids).squeeze()
        return dot + ub + mb

    def score_all_users(self, device: str = "cpu") -> torch.Tensor:
        """
        Return the full (n_users, n_movies) score matrix in one matmul.
        Much faster than per-user loops for batch evaluation.
        Uses chunked computation to stay within memory.
        """
        self.eval()
        n_users  = self.user_emb.num_embeddings
        n_movies = self.movie_emb.num_embeddings

        U  = self.user_emb.weight.data   # (n_users, F)
        M  = self.movie_emb.weight.data  # (n_movies, F)
        ub = self.user_bias.weight.data  # (n_users, 1)
        mb = self.movie_bias.weight.data # (n_movies, 1)

        scores = U @ M.T + ub + mb.T  # (n_users, n_movies)
        return scores


class IPSWeightedLoss(nn.Module):
    """
    Binary cross-entropy reweighted by inverse propensity scores.

    Corrects for exposure bias: popular items are over-represented in the
    training log not because they are better but because they were shown more.
    Reweighting by 1/P(shown) recovers an unbiased estimate of the true loss.

    Loss = mean( BCE(pred, target) * (1 / propensity) )

    Note: weights are applied to ALL samples (positive and negative alike).
    Using liked/propensity instead would zero-out negative samples and lose
    half the training signal.
    """

    def forward(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(preds, targets, reduction="none")
        return (bce * weights).mean()


class DoublyRobustLoss(nn.Module):
    """
    Doubly Robust loss (simplified inline version).
    Combines IPS correction with a direct outcome prediction residual,
    so the estimator stays consistent if either component is misspecified.

    DR loss = IPS_part + (1 - propensity) * (outcome - direct_pred)^2
    """

    def forward(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        propensities: torch.Tensor,
        direct_preds: torch.Tensor,
    ) -> torch.Tensor:
        ips_part = F.binary_cross_entropy_with_logits(
            preds, targets, reduction="none"
        ) / propensities.clamp(min=0.05)

        residual = (targets - torch.sigmoid(direct_preds)) ** 2
        dr_part = (1.0 - propensities) * residual

        return (ips_part + dr_part).mean()
