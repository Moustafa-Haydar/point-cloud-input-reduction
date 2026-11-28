"""Object-class mIoU: mIoU over the object classes only (furniture and small objects), leaving out the
building structure (walls, floor, ceiling, ...). Unlike small-instance accuracy (a recall), IoU also
penalises over-prediction, so a sampler cannot score well by labelling everything as wall or clutter.

  python objects.py results/results_s3dis_final [--ref random] [--B 2000]

Paired bootstrap over scenes as in analyze.py. Writes <prefix>_objects.txt.
"""
import argparse

import numpy as np

from analyze import load

STRUCTURE = {"s3dis": {"ceiling", "floor", "wall", "beam", "column", "window", "door"},
             "scannet": {"wall", "floor", "door", "window"}}


def obj_miou(iu_sum, mask):
    inter, pred, gt = iu_sum
    iou = inter / np.maximum(gt + pred - inter, 1)
    keep = mask & (gt > 0)
    return iou[keep].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--ref", default="random")
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    meta, runs = load(args.prefix)
    classes, seeds, n_sc = meta["classes"], meta["seeds"], meta["scenes"]
    mask = np.array([c not in STRUCTURE[meta["dataset"]] for c in classes])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n_sc, (args.B, n_sc))
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    say(f"dataset={meta['dataset']} model={meta.get('model', 'ptv3')}: object-class mIoU over "
        f"{', '.join(c for c, m in zip(classes, mask) if m)}")

    def val(n, b):
        return np.mean([obj_miou(runs[(n, b, s)]["iu"].sum(0), mask) for s in seeds])

    say(f"full input: {val('full', 1.0):.3f}")
    names = meta["samplers"]
    say(f"{'sampler':15s}" + "".join(f"{b:>8.2f}" for b in meta["budgets"]))
    for n in names:
        say(f"{n:15s}" + "".join(f"{val(n, float(b)):8.3f}" for b in meta["budgets"]))
    say(f"\ndiff vs {args.ref} [95% CI], paired bootstrap over scenes (B={args.B})")
    for b in meta["budgets"]:
        b = float(b)
        for n in names:
            if n == args.ref:
                continue
            diffs, point = np.zeros(args.B), 0.0
            for s in seeds:
                ia, ib = runs[(n, b, s)]["iu"], runs[(args.ref, b, s)]["iu"]
                point += obj_miou(ia.sum(0), mask) - obj_miou(ib.sum(0), mask)
                diffs += np.array([obj_miou(ia[j].sum(0), mask) - obj_miou(ib[j].sum(0), mask) for j in idx])
            d = (point / len(seeds), *np.percentile(diffs / len(seeds), [2.5, 97.5]))
            star = "*" if d[1] > 0 or d[2] < 0 else " "
            say(f"  b={b:.2f} {n:15s} {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]{star}")
    open(args.prefix + "_objects.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
