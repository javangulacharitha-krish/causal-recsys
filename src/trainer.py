"""
Training utilities for the MF baseline and IPS-corrected MF.
"""

from __future__ import annotations

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import MatrixFactorization, IPSWeightedLoss


# ─── helpers ──────────────────────────────────────────────────────────────────

def df_to_tensors(df: pd.DataFrame):
    """Convert DataFrame rows to typed tensors."""
    users  = torch.tensor(df["user_idx"].values,  dtype=torch.long)
    movies = torch.tensor(df["movie_idx"].values, dtype=torch.long)
    labels = torch.tensor(df["liked"].values,     dtype=torch.float32)

    # Use the modelled propensity (prop_score_model) if available,
    # falling back to the raw popularity-normalised propensity.
    prop_col = "prop_score_model" if "prop_score_model" in df.columns else "propensity"
    propensities = torch.tensor(
        df[prop_col].clip(0.05, 0.95).values, dtype=torch.float32
    )

    # IPS weight = 1 / P(shown | features), clipped for stability.
    # Applied to ALL samples — not just positives.
    ips_weights = (1.0 / propensities).clamp(max=20.0)
    return users, movies, labels, propensities, ips_weights


def make_loader(df: pd.DataFrame, batch_size: int = 2048, shuffle: bool = True):
    users, movies, labels, propensities, ips_weights = df_to_tensors(df)
    dataset = TensorDataset(users, movies, labels, propensities, ips_weights)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


# ─── training loops ───────────────────────────────────────────────────────────

def train_baseline(
    model: MatrixFactorization,
    train_df: pd.DataFrame,
    epochs: int = 10,
    lr: float = 1e-3,
    batch_size: int = 2048,
    device: str = "cpu",
) -> list[float]:
    """Standard BCE training — the naive popularity-biased baseline."""
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = make_loader(train_df, batch_size=batch_size)
    history = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for users, movies, labels, *_ in loader:
            users  = users.to(device)
            movies = movies.to(device)
            labels = labels.to(device)
            preds = model(users, movies)
            loss = loss_fn(preds, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()

        avg = epoch_loss / len(loader)
        history.append(avg)
        print(f"  [Baseline] Epoch {epoch+1}/{epochs}  loss={avg:.4f}")

    return history


def train_ips(
    model: MatrixFactorization,
    train_df: pd.DataFrame,
    epochs: int = 10,
    lr: float = 1e-3,
    batch_size: int = 2048,
    device: str = "cpu",
) -> list[float]:
    """
    IPS-weighted BCE training — corrects for exposure/popularity bias.

    Each sample is weighted by 1/P(shown | features).  This upweights
    observations on items that were rarely shown (giving them more influence)
    and downweights ubiquitous popular items (reducing their dominance).
    """
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = IPSWeightedLoss()
    loader = make_loader(train_df, batch_size=batch_size)
    history = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for users, movies, labels, _, ips_weights in loader:
            users       = users.to(device)
            movies      = movies.to(device)
            labels      = labels.to(device)
            ips_weights = ips_weights.to(device)

            preds = model(users, movies)
            loss  = loss_fn(preds, labels, ips_weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()

        avg = epoch_loss / len(loader)
        history.append(avg)
        print(f"  [IPS-MF]   Epoch {epoch+1}/{epochs}  loss={avg:.4f}")

    return history
