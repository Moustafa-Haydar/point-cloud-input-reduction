"""Test-time point samplers (paper experiments).

Every sampler sees the grid-sampled cloud (one point per 2 cm cell, what the network normally gets)
and keeps exactly m points. select() returns (indices, grid_coord_override); the override is None
except for grid_coarse, which changes the voxel grid the network sees.

Names
  random, voxel, grid_coarse, fps   no saliency
  cws_isprs                         ISPRS 2025 replica: top 70% by curvature + 30% random
  ours                              alpha = 0.2, gamma = 1, curvature saliency
  ours_sched                        alpha and gamma from schedule(budget), curvature saliency
  ours_gc, ours_gc_sched            same, saliency = mean rank of curvature and colour contrast
  ours_a<alpha>_g<gamma>            fixed values (curvature), e.g. ours_a0.1_g2
  ours_gc_a<alpha>_g<gamma>         fixed values (curvature + colour)

ours: a fraction alpha of the budget is drawn uniformly at random (coverage floor); the rest is drawn
without replacement with probability proportional to rank01(saliency)**gamma (Efraimidis-Spirakis
keys). It runs on the GPU when the saliency is a torch tensor.
"""
import math
import re

import numpy as np


def rank01_np(s):
    r = np.empty(len(s))
    r[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    return r / len(s)


def schedule(budget):
    """Concentrate harder as the budget shrinks (chosen on the S3DIS pilot, then frozen):
    budget >= 0.25 -> alpha 0.2, gamma 1;  budget <= 0.10 -> alpha 0, gamma 3;  log-linear between."""
    t = (math.log(budget) - math.log(0.10)) / (math.log(0.25) - math.log(0.10))
    t = min(max(t, 0.0), 1.0)
    return 0.2 * t, 3.0 - 2.0 * t


# --------------------------------------------------------------------------- baselines
def random_sampling(n, m, rng):
    return rng.choice(n, m, replace=False)


def _coarse_voxels(coord, m, rng, iters=18):
    """Largest voxel size whose occupied-voxel count is still >= m; one random point per voxel."""
    lo, hi = 0.02, 0.02 * (len(coord) / m) + 1e-6          # a surface needs ~sqrt(n/m) times bigger cells
    shift = coord.min(0)
    best = (np.arange(len(coord)), 0.02)
    perm = rng.permutation(len(coord))
    c = coord[perm] - shift
    for _ in range(iters):
        size = (lo + hi) / 2
        g = np.floor(c / size).astype(np.int64)
        dims = g.max(0) + 1
        _, first = np.unique((g[:, 0] * dims[1] + g[:, 1]) * dims[2] + g[:, 2], return_index=True)
        first = perm[first]
        if len(first) >= m:
            best, lo = (first, size), size
        else:
            hi = size
    return best


def voxel_sampling(n, m, rng, coord):
    """One random point per coarser voxel; the network still sees the original 2 cm grid (with holes)."""
    idx, _ = _coarse_voxels(coord, m, rng)
    return rng.choice(idx, m, replace=False)


def grid_coarse(n, m, rng, coord):
    """Standard 'bigger voxel' reduction: one point per coarser voxel AND the network sees that coarser
    grid (grid_coord = cell index at the larger size)."""
    idx, size = _coarse_voxels(coord, m, rng)
    keep = rng.choice(idx, m, replace=False)
    gc = np.floor((coord[keep] - coord.min(0)) / size).astype(np.int64)
    return keep, gc


def _cells(coord):
    """Integer index of each point's 2 cm cell (the network's own input grid)."""
    g = np.floor(np.asarray(coord, dtype=np.float64) / 0.02 + 1e-9).astype(np.int64)
    return g - g.min(0)


def _pick_np(coord, m, rng, sal, gamma, iters=16):
    """NumPy twin of grid_pick_torch (used for CPU tests). The coarse grid is built on the integer 2 cm cells:
    coarse index = floor(cell / r) with r >= 1, so r = 1 reproduces the input grid (n voxels, always >= m)."""
    n = len(coord)
    g0 = _cells(coord)

    def keys(r):
        g = np.floor(g0 / r).astype(np.int64)
        dims = g.max(0) + 1
        return (g[:, 0] * dims[1] + g[:, 1]) * dims[2] + g[:, 2], g

    lo, hi, best = 1.0, n / m + 1e-6, 1.0
    for _ in range(iters):
        r = (lo + hi) / 2
        if len(np.unique(keys(r)[0])) >= m:
            best, lo = r, r
        else:
            hi = r
    k, g = keys(best)
    _, inv = np.unique(k, return_inverse=True)
    w = rank01_np(sal) ** gamma if (sal is not None and gamma > 0) else np.ones(n)
    key = np.log(np.maximum(rng.random(n), 1e-12)) / w
    order = np.lexsort((key, inv))                       # sorted by voxel, then by key
    last = np.r_[inv[order][1:] != inv[order][:-1], True]
    keep = order[last]                                   # highest key in each voxel
    if len(keep) > m:
        keep = rng.choice(keep, m, replace=False)
    return keep, g[keep]


def grid_pick_torch(n, m, gen, coord, sal=None, gamma=0.0, iters=16):
    """Coarse-voxel reduction on the GPU, on the integer 2 cm grid: coarse index = floor(cell / r), r >= 1 the
    largest ratio that still leaves >= m occupied voxels (r = 1 is the input grid itself, n voxels). Each voxel
    keeps ONE representative: uniformly random (gamma = 0, the plain bigger-voxel baseline) or drawn with
    probability proportional to rank01(saliency)**gamma (Efraimidis-Spirakis max-key per voxel). The network
    sees the coarse grid (grid_coord = coarse index), so local input density is preserved. Trimmed at random to
    exactly m. Raises an informative error instead of returning a wrong number of points."""
    import torch
    from sal_gpu import rank01_torch
    dev = sal.device if sal is not None else torch.device("cuda")
    g0 = torch.as_tensor(_cells(coord), device=dev).double()

    def keys(r):
        g = torch.floor(g0 / r).long()
        dims = g.max(0).values + 1
        return (g[:, 0] * dims[1] + g[:, 1]) * dims[2] + g[:, 2], g

    lo, hi, best = 1.0, n / m + 1e-6, 1.0
    for _ in range(iters):
        r = (lo + hi) / 2
        if torch.unique(keys(r)[0]).numel() >= m:
            best, lo = r, r
        else:
            hi = r
    k, g = keys(best)
    uniq, inv = torch.unique(k, return_inverse=True)
    nv = uniq.numel()
    u = torch.rand(n, generator=gen, device=dev).clamp_(min=1e-12)
    w = rank01_torch(sal) ** gamma if (sal is not None and gamma > 0) else torch.ones(n, device=dev)
    key = torch.log(u) / w
    mx = torch.full((nv,), -float("inf"), device=dev).scatter_reduce(0, inv, key, "amax")
    rep = torch.nonzero(key >= mx[inv])[:, 0]
    owner = torch.full((nv,), n, dtype=torch.long, device=dev).scatter_reduce(0, inv[rep], rep, "amin")
    keep = owner[owner < n]
    if len(keep) < m:
        raise RuntimeError(f"grid_pick_torch: n={n} m={m} ratio={best:.4f} voxels={nv} reps={len(keep)} "
                           f"key_nan={int(torch.isnan(key).sum())} rep_total={len(rep)}")
    if len(keep) > m:
        keep = keep[torch.randperm(len(keep), generator=gen, device=dev)[:m]]
    return keep.cpu().numpy(), g[keep].cpu().numpy()


def fps_sampling(n, m, rng, coord):
    import fpsample
    start = int(rng.integers(n))
    return np.asarray(fpsample.bucket_fps_kdline_sampling(coord.astype(np.float32), m, h=7, start_idx=start),
                      dtype=np.int64)


def cws_sampling(n, m, rng, sal):
    k_top = int(np.floor(0.7 * m))
    top = np.argpartition(-sal, k_top)[:k_top] if k_top else np.empty(0, np.int64)
    rest = np.setdiff1d(np.arange(n), top, assume_unique=True)
    return np.concatenate([top, rng.choice(rest, m - k_top, replace=False)])


# --------------------------------------------------------------------------- ours
def ours_np(n, m, rng, sal, alpha, gamma):
    m_rand = int(round(alpha * m))
    rand_idx = rng.choice(n, m_rand, replace=False)
    keys = np.log(rng.random(n)) / (rank01_np(sal) ** gamma)
    keys[rand_idx] = -np.inf
    m_sal = m - m_rand
    sal_idx = np.argpartition(-keys, m_sal - 1)[:m_sal] if m_sal else np.empty(0, np.int64)
    return np.concatenate([rand_idx, sal_idx])


def ours_torch(n, m, gen, sal, alpha, gamma):
    import torch
    from sal_gpu import rank01_torch
    m_rand = int(round(alpha * m))
    rand_idx = torch.randperm(n, generator=gen, device=sal.device)[:m_rand]
    u = torch.rand(n, generator=gen, device=sal.device).clamp_(min=1e-12)
    keys = torch.log(u) / rank01_torch(sal) ** gamma
    keys[rand_idx] = -float("inf")
    sal_idx = torch.topk(keys, m - m_rand).indices if m > m_rand else rand_idx[:0]
    return torch.cat([rand_idx, sal_idx]).cpu().numpy()


# --------------------------------------------------------------------------- registry
_OURS = re.compile(r"^ours(_gc|_col)?(?:_a(\d*\.?\d+)_g(\d*\.?\d+)|(_sched))?$")  # _col = colour cue only (ablation)
_GRID = re.compile(r"^grid_(fast|sal|salgc)(?:_g(\d*\.?\d+))?$")
# voxel_fast       = same coarse-voxel points as grid_fast, but the network sees the ORIGINAL 2 cm grid
#                    (fast GPU version of `voxel`; isolates the effect of re-voxelising)
# grid_fast        = grid_coarse with a fast GPU implementation (uniformly random point per coarse voxel)
# grid_sal_g<g>    = coarse voxels, representative drawn with probability ~ rank(curvature)^g
# grid_salgc_g<g>  = same with curvature + colour-contrast saliency


def needs(name):
    """Which saliency maps a sampler needs: subset of {'curv', 'col'}."""
    if name == "cws_isprs":
        return {"curv"}
    mt = _GRID.match(name)
    if mt:
        return {"fast": set(), "sal": {"curv"}, "salgc": {"curv", "col"}}[mt.group(1)]
    mt = _OURS.match(name)
    if mt:
        return {"curv", "col"} if mt.group(1) else {"curv"}
    if name in ("random", "voxel", "voxel_fast", "grid_coarse", "fps", "full") or name.startswith("scale"):
        return set()
    raise KeyError(f"unknown sampler {name}")


def select(name, n, m, budget, rng, coord, sal, gen=None):
    """sal: dict with 'curv' and/or 'gc' (torch tensors on the GPU, or NumPy arrays)."""
    if name == "random":
        return random_sampling(n, m, rng), None
    if name == "voxel":
        return voxel_sampling(n, m, rng, coord), None
    if name == "grid_coarse":
        return grid_coarse(n, m, rng, coord)
    if name == "voxel_fast":
        keep, _ = grid_pick_torch(n, m, gen, coord) if gen is not None else _pick_np(coord, m, rng, None, 0.0)
        return keep, None
    if name == "fps":
        return fps_sampling(n, m, rng, coord), None
    if name == "cws_isprs":
        s = sal["curv"]
        s = s.cpu().numpy() if hasattr(s, "cpu") else s
        return cws_sampling(n, m, rng, s), None
    mg = _GRID.match(name)
    if mg:
        kind, g = mg.groups()
        gamma = 0.0 if kind == "fast" else (float(g) if g else 1.0)
        s = None if kind == "fast" else (sal["gc"] if kind == "salgc" else sal["curv"])
        if gen is not None:
            return grid_pick_torch(n, m, gen, coord, s, gamma)
        return _pick_np(coord, m, rng, s, gamma)
    mt = _OURS.match(name)
    if not mt:
        raise KeyError(name)
    gc_sal, a, g, sched = mt.groups()
    if a is not None:
        alpha, gamma = float(a), float(g)
    elif sched:
        alpha, gamma = schedule(budget)
    else:
        alpha, gamma = 0.2, 1.0
    s = sal["gc"] if gc_sal == "_gc" else (sal["col"] if gc_sal == "_col" else sal["curv"])
    if hasattr(s, "cpu"):
        return ours_torch(n, m, gen, s, alpha, gamma), None
    return ours_np(n, m, rng, s, alpha, gamma), None
