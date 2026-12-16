from __future__ import annotations
import numpy as np
from sklearn.decomposition import PCA

def fit_pca(Z: np.ndarray, threshold: float = .95):
    model = PCA(svd_solver="full").fit(Z)
    k = min(len(model.explained_variance_ratio_), int(np.searchsorted(np.cumsum(model.explained_variance_ratio_), threshold))+1)
    return model, k

def reconstruct(model: PCA, Z: np.ndarray, k: int) -> np.ndarray:
    scores = model.transform(Z)[:, :k]
    return scores @ model.components_[:k] + model.mean_
