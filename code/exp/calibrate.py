"""Few-scene calibration of the hand-off: can a handful of labelled scenes tell whether to re-voxelise
(grid_fast: the network sees the coarse grid) or keep the training grid (voxel_fast) at a given budget?

  python calibrate.py results/results_scannet [--k 3,5,10] [--trials 2000] [--a grid_fast --b voxel_fast]

For each budget and k: draw k scenes at random (trials times), pick the hand-off with the higher mIoU on
those k scenes (seed 0), and compare with the choice on ALL scenes. Reports how often the choice agrees and
the mean mIoU lost on all scenes (regret) when it does not. Writes <prefix>_calibration.txt.
"""
import argparse

import numpy as np

from analyze import load, miou_from


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--k", default="3,5,10")
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--a", default="grid_fast")
    ap.add_argument("--b", default="voxel_fast")
    args = ap.parse_args()
    meta, runs = load(args.prefix)
    n_sc, seeds = meta["scenes"], meta["seeds"]
    rng = np.random.default_rng(0)
    ks = [int(k) for k in args.k.split(",")]
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    say(f"dataset={meta['dataset']} model={meta.get('model', 'ptv3')} scenes={n_sc}: {args.a} vs {args.b}, "
        f"choice from k random scenes (seed {seeds[0]}), evaluated on all scenes (mean of seeds)")
    say(f"{'budget':>6s} {args.a[:10]:>10s} {args.b[:10]:>10s} {'best':>10s}" + "".join(f"   k={k}: agree regret" for k in ks))
    for b in meta["budgets"]:
        if (args.a, float(b), seeds[0]) not in runs or (args.b, float(b), seeds[0]) not in runs:
            continue
        full = {n: np.mean([miou_from(runs[(n, float(b), s)]["iu"].sum(0)) for s in seeds]) for n in (args.a, args.b)}
        best = max(full, key=full.get)
        gap = abs(full[args.a] - full[args.b])
        ia, ib = runs[(args.a, float(b), seeds[0])]["iu"], runs[(args.b, float(b), seeds[0])]["iu"]
        row = f"{b:6.2f} {full[args.a]:10.3f} {full[args.b]:10.3f} {best[:10]:>10s}"
        for k in ks:
            idx = np.stack([rng.choice(n_sc, k, replace=False) for _ in range(args.trials)])
            pick_a = np.array([miou_from(ia[j].sum(0)) >= miou_from(ib[j].sum(0)) for j in idx])
            agree = np.mean(pick_a == (best == args.a))
            row += f"   {agree:13.1%} {(1 - agree) * gap:6.3f}"
        say(row)
    open(args.prefix + "_calibration.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
