"""Sanity check on a synthetic room: floor + walls (flat, low saliency) and a few
small boxes (edges/corners, high saliency). Reports, for each sampler at the same
budget, how many points land on the small objects and how long sampling takes."""
import time

import numpy as np

from samplers import SAMPLERS


def synthetic_room(n_bg=60_000, rng=0):
    rng = np.random.default_rng(rng)
    floor = np.c_[rng.uniform(0, 6, n_bg // 2), rng.uniform(0, 5, n_bg // 2), np.zeros(n_bg // 2)]
    wall = np.c_[rng.uniform(0, 6, n_bg // 2), np.zeros(n_bg // 2), rng.uniform(0, 3, n_bg // 2)]
    boxes, labels = [], []
    for b, (cx, cy, s) in enumerate([(1.5, 2, 0.15), (3, 3.5, 0.1), (4.5, 1.5, 0.2)]):
        p = rng.uniform(-1, 1, (1500, 3))
        face = rng.integers(0, 3, len(p))
        p[np.arange(len(p)), face] = np.sign(p[np.arange(len(p)), face])  # box surface
        boxes.append(p * s / 2 + [cx, cy, s / 2])
        labels.append(np.full(len(p), b + 1))
    pts = np.vstack([floor, wall, *boxes])
    lab = np.concatenate([np.zeros(n_bg, int), *labels])
    return pts, lab


if __name__ == "__main__":
    pts, lab = synthetic_room()
    small_frac = (lab > 0).mean()
    print(f"{len(pts)} points, small objects = {small_frac:.1%} of the cloud\n")
    for ratio in (0.05, 0.10):
        m = int(ratio * len(pts))
        print(f"budget {ratio:.0%} ({m} points)")
        for name, fn in SAMPLERS.items():
            t = time.perf_counter()
            idx = fn(pts, m, rng=0)
            dt = time.perf_counter() - t
            print(f"  {name:9s} small-object points: {(lab[idx] > 0).mean():6.1%}   time: {dt*1000:8.1f} ms")
        print()
