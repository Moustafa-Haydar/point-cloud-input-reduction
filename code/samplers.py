"""Point cloud samplers. Every sampler returns indices of exactly `m` points."""
import numpy as np

from saliency import geometric_saliency


def random_sampling(points, m, rng=None):
    rng = np.random.default_rng(rng)
    return rng.choice(len(points), m, replace=False)


def voxel_sampling(points, m, rng=None, iters=30):
    """Voxel-grid downsampling; voxel size found by binary search to give >= m voxels,
    then trimmed at random to exactly m (one point kept per voxel)."""
    rng = np.random.default_rng(rng)
    extent = points.max(0) - points.min(0)
    lo, hi = 1e-4, float(extent.max())
    best = None
    for _ in range(iters):
        size = (lo + hi) / 2
        keys = np.floor((points - points.min(0)) / size).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        if len(first) >= m:
            best, lo = first, size
        else:
            hi = size
    if best is None:
        best = np.arange(len(points))
    return rng.choice(best, m, replace=False)


def farthest_point_sampling(points, m, rng=None):
    rng = np.random.default_rng(rng)
    n = len(points)
    idx = np.empty(m, dtype=np.int64)
    idx[0] = rng.integers(n)
    dist = np.full(n, np.inf)
    for i in range(1, m):
        dist = np.minimum(dist, np.sum((points - points[idx[i - 1]]) ** 2, axis=1))
        idx[i] = np.argmax(dist)
    return idx


def saliency_sampling(points, m, alpha=0.5, saliency=None, gamma=2.0, rng=None):
    """Proposed method.

    alpha     -- fraction of the budget drawn proportionally to saliency**gamma;
                 the rest is drawn uniformly to preserve scene coverage.
    saliency  -- precomputed per-point scores in [0, 1] (computed if None).
    """
    rng = np.random.default_rng(rng)
    if saliency is None:
        saliency = geometric_saliency(points)
    m_sal = int(round(alpha * m))
    w = saliency ** gamma + 1e-6
    sal_idx = rng.choice(len(points), m_sal, replace=False, p=w / w.sum())
    rest = np.setdiff1d(np.arange(len(points)), sal_idx, assume_unique=True)
    uni_idx = rng.choice(rest, m - m_sal, replace=False)
    return np.concatenate([sal_idx, uni_idx])


SAMPLERS = {
    "random": random_sampling,
    "voxel": voxel_sampling,
    "fps": farthest_point_sampling,
    "saliency": saliency_sampling,
}
