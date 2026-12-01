"""Utilitaires : reproductibilité, métriques et analyse spectrale des embeddings."""
from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Fixe les graines Python, NumPy et PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """ROC-AUC, F1, précision, rappel et accuracy (classe positive = stress)."""
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob > threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def silhouette(embeddings, labels, n_max: int = 5000, seed: int = 42) -> float:
    """Silhouette sur un sous-échantillon (graine fixée pour un résultat reproductible)."""
    from sklearn.metrics import silhouette_score
    embeddings = np.asarray(embeddings)
    labels = np.asarray(labels)
    mask = labels != -1
    embeddings, labels = embeddings[mask], labels[mask]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(embeddings), min(n_max, len(embeddings)), replace=False)
    return float(silhouette_score(embeddings[idx], labels[idx]))


class SimilarityAnalyzer:
    """Décomposition spectrale de la matrice de similarité cosinus des embeddings (NB4)."""

    def __init__(self, n_eigenvectors: int = 3, max_samples: int = 3000, seed: int = 42):
        self.n_eigenvectors = n_eigenvectors
        self.max_samples = max_samples
        self.seed = seed
        self.eigenvectors_ = None
        self.eigenvalues_ = None
        self.X_train_norm_ = None

    def fit(self, embeddings: np.ndarray):
        from scipy.sparse.linalg import eigsh
        rng = np.random.default_rng(self.seed)
        x = embeddings
        if len(x) > self.max_samples:
            x = x[rng.choice(len(x), self.max_samples, replace=False)]
        self.X_train_norm_ = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        sim = self.X_train_norm_ @ self.X_train_norm_.T
        vals, vecs = eigsh(sim, k=self.n_eigenvectors, which="LM")
        order = np.argsort(-vals)
        self.eigenvalues_, self.eigenvectors_ = vals[order], vecs[:, order]
        return self

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        assert self.X_train_norm_ is not None, "Appeler fit() avant transform()"
        x = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
        return (x @ self.X_train_norm_.T) @ self.eigenvectors_ / (self.eigenvalues_ + 1e-8)
