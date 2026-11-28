"""Per-point geometric saliency for point clouds.

Saliency is high at object boundaries, sharp edges and small structures, and low on
large flat surfaces (floors, walls, table tops), which dominate indoor scans.
"""
import numpy as np
from scipy.spatial import cKDTree


def surface_variation(points: np.ndarray, k: int = 16) -> np.ndarray:
    """Local PCA surface variation  lambda_min / (l1 + l2 + l3)  in [0, 1/3].

    ~0 on planes, larger on edges, corners and thin/small objects.
    """
    tree = cKDTree(points)
    _, idx = tree.query(points, k=k)
    nbrs = points[idx]                              # (N, k, 3)
    centered = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / k
    eig = np.linalg.eigvalsh(cov)                   # ascending, (N, 3)
    return eig[:, 0] / (eig.sum(axis=1) + 1e-12)


def geometric_saliency(points: np.ndarray, scales=(8, 16, 32)) -> np.ndarray:
    """Multi-scale surface variation, normalised to [0, 1]."""
    s = np.mean([surface_variation(points, k) for k in scales], axis=0)
    lo, hi = np.percentile(s, [1, 99])
    return np.clip((s - lo) / (hi - lo + 1e-12), 0.0, 1.0)
