"""Fast saliency on the 2 cm grid, on the GPU (torch) with a NumPy reference for self-tests.

Neighbours come from hashing grid cells instead of a kNN search. The network input has at most one
point per 2 cm cell, so a point's neighbours are the occupied cells in a small ball of cells around it
(dx^2 + dy^2 + dz^2 <= R2, i.e. radius ~4.5 cm, about 20 neighbours on a surface; close to the
k = 16 kNN used by the ISPRS 2025 CWS baseline).

curvature : mean distance of the neighbours to the point's tangent plane (Pauly et al. 2002)
colour    : mean RGB distance to the neighbours (0..1), photometric saliency for flat but
            textured objects such as boards and pictures
"""
import numpy as np

R2 = 5


def ball_offsets(r2=R2):
    r = int(np.floor(np.sqrt(r2)))
    o = np.stack(np.meshgrid(*[np.arange(-r, r + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    d = (o ** 2).sum(1)
    return o[(d > 0) & (d <= r2)].astype(np.int64)


def cube_offsets():
    return ball_offsets(3)                                     # the 26 cells around a cell


# --------------------------------------------------------------------------- NumPy reference
def neighbours_np(grid_coord, offs):
    """(N, K) index of the point in each neighbouring cell, -1 if the cell is empty."""
    g = np.asarray(grid_coord, np.int64)
    g = g - g.min(0)
    r = int(np.abs(offs).max())
    dims = g.max(0) + 1 + 2 * r
    key = lambda p: (p[..., 0] * dims[1] + p[..., 1]) * dims[2] + p[..., 2]
    k = key(g + r)
    order = np.argsort(k, kind="stable")
    sk = k[order]
    q = key(g[:, None, :] + r + offs[None])
    pos = np.searchsorted(sk, q).clip(max=len(sk) - 1)
    return np.where(sk[pos] == q, order[pos], -1)


def saliency_np(coord, normal, color, grid_coord, what=("curv", "col")):
    nb = neighbours_np(grid_coord, ball_offsets())
    ok = nb >= 0
    j = np.where(ok, nb, 0)
    cnt = np.maximum(ok.sum(1), 1)
    out = {}
    if "curv" in what:
        diff = coord[j] - coord[:, None]
        out["curv"] = (np.abs(np.einsum("nkd,nd->nk", diff, normal)) * ok).sum(1) / cnt
    if "col" in what:
        c = np.asarray(color, np.float64) / 255.0
        out["col"] = (np.linalg.norm(c[j] - c[:, None], axis=2) * ok).sum(1) / cnt
    return out


def occupancy_np(grid_coord):
    """Mean number of occupied cells among the 26 around each point (input-density diagnostic)."""
    return float((neighbours_np(grid_coord, cube_offsets()) >= 0).sum(1).mean())


# --------------------------------------------------------------------------- torch (GPU)
def saliency_torch(coord, normal, color, grid_coord, what=("curv",), device="cuda", chunk=1 << 16):
    """Same result as saliency_np, returned as float32 tensors on `device`."""
    import torch
    c = torch.as_tensor(np.ascontiguousarray(coord), dtype=torch.float32, device=device)
    g = torch.as_tensor(np.ascontiguousarray(grid_coord), dtype=torch.int64, device=device)
    g = g - g.min(0).values
    n = len(g)
    offs = torch.as_tensor(ball_offsets(), device=device)
    r = int(offs.abs().max())
    dims = g.max(0).values + 1 + 2 * r

    def key(p):
        return (p[..., 0] * dims[1] + p[..., 1]) * dims[2] + p[..., 2]

    sk, order = torch.sort(key(g + r))
    nrm = torch.as_tensor(np.ascontiguousarray(normal), dtype=torch.float32, device=device) if "curv" in what else None
    col = (torch.as_tensor(np.ascontiguousarray(color), dtype=torch.float32, device=device) / 255.0
           if "col" in what else None)
    out = {k: torch.empty(n, device=device) for k in what}
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        q = key(g[s:e, None, :] + r + offs[None]).contiguous()
        pos = torch.searchsorted(sk, q).clamp_(max=n - 1)
        ok = sk[pos] == q
        j = torch.where(ok, order[pos], torch.zeros_like(pos))
        okf = ok.float()
        cnt = okf.sum(1).clamp_(min=1)
        if "curv" in what:
            d = ((c[j] - c[s:e, None]) * nrm[s:e, None]).sum(-1).abs()
            out["curv"][s:e] = (d * okf).sum(1) / cnt
        if "col" in what:
            out["col"][s:e] = ((col[j] - col[s:e, None]).norm(dim=-1) * okf).sum(1) / cnt
    return out


def rank01_torch(s):
    import torch
    r = torch.empty_like(s)
    r[torch.argsort(s)] = torch.arange(1, len(s) + 1, device=s.device, dtype=s.dtype)
    return r / len(s)


def selftest(coord, normal, color, grid_coord, device="cuda"):
    """Compare the GPU result with the NumPy reference and with the kNN curvature; print timings."""
    import time
    import torch
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr
    ref = saliency_np(coord, normal, color, grid_coord)
    saliency_torch(coord, normal, color, grid_coord, ("curv", "col"), device)      # warm-up
    torch.cuda.synchronize()
    t = time.perf_counter()
    gpu = saliency_torch(coord, normal, color, grid_coord, ("curv",), device)
    torch.cuda.synchronize()
    t_curv = time.perf_counter() - t
    t = time.perf_counter()
    gpu.update(saliency_torch(coord, normal, color, grid_coord, ("col",), device))
    torch.cuda.synchronize()
    t_col = time.perf_counter() - t
    for k in ("curv", "col"):
        err = np.abs(gpu[k].cpu().numpy() - ref[k]).max()
        print(f"[selftest] {k}: max |gpu - numpy| = {err:.2e}")
        assert err < 1e-4, f"GPU {k} does not match the NumPy reference"
    _, idx = cKDTree(coord).query(coord, k=16, workers=-1)
    knn = np.abs(np.einsum("nkd,nd->nk", coord[idx] - coord[:, None], normal)).mean(1)
    rho = spearmanr(knn, ref["curv"]).correlation
    print(f"[selftest] rank correlation with kNN(k=16) curvature: {rho:.3f}")
    print(f"[selftest] {len(coord)} points: curvature {1e3 * t_curv:.1f} ms, colour {1e3 * t_col:.1f} ms")
    return rho, t_curv, t_col
