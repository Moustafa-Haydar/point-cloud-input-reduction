"""Accuracy-vs-latency analysis for run 3 (two-pass fusion), from run_exp.py output.

  python analyze_fusion.py results_run3 [--B 2000] [--ref grid_fast]

Fair comparison at equal (or larger) time: every fusion run is compared with the reference sampler
(grid_fast by default) at the cheapest budget whose mean selection + network time is AT LEAST the
fusion's time, so the reference is never given less time. Paired bootstrap over scenes.
Writes <prefix>_fusion_report.txt and <prefix>_pareto.png.
"""
import argparse
from collections import defaultdict

import numpy as np

from analyze import boot_diff, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--ref", default="grid_fast")
    ap.add_argument("--B", type=int, default=1000)
    args = ap.parse_args()
    meta, runs = load(args.prefix)
    seeds, classes, thr, n_sc = meta["seeds"], meta["classes"], meta["small_threshold_points"], meta["scenes"]
    rng = np.random.default_rng(0)
    lines = []
    say = lambda s="": (print(s), lines.append(s))

    res = defaultdict(list)
    for r in meta["results"]:
        res[(r["sampler"], float(r["budget"]))].append(r)
    mean = lambda k, key: float(np.nanmean([r.get(key, np.nan) for r in res[k]]))
    lat = lambda k: 1e3 * (mean(k, "t_select") + mean(k, "t_net"))

    groups = defaultdict(list)                              # sampler -> [(latency ms, mIoU, small, budget)]
    for k in res:
        groups[k[0]].append((lat(k), mean(k, "mIoU"), mean(k, "small_inst_acc"), k[1]))
    for g in groups.values():
        g.sort()

    say(f"dataset={meta['dataset']} scenes={n_sc} seeds={seeds} gate radius={meta.get('gate_radius')} m")
    say(f"\n{'run':26s} {'budget':>6s} {'ms':>7s} {'mIoU':>6s} {'small':>6s}")
    for name in sorted(groups, key=lambda n: (n.startswith("fuse"), n)):
        for t, m, sm, b in groups[name]:
            say(f"{name:26s} {b:6.3f} {t:7.0f} {m:6.3f} {sm:6.3f}")

    ref = groups[args.ref]
    say(f"\nFusion vs {args.ref} given AT LEAST the same time (paired bootstrap over scenes, B={args.B})")
    best = None
    for name in meta.get("fuse_names", []):
        for t, m, sm, b in groups.get(name, []):
            cand = [(x, args.ref) for x in ref if x[0] >= t]
            if not cand:                                   # nothing that slow: compare with the full input
                cand = [(groups["full"][0], "full")]
            (rt, rm, rsm, rb), rname = cand[0]
            d = boot_diff(runs, seeds, name, None, b, thr, n_sc, args.B, rng, other=(rname, rb))
            star = lambda x: "*" if x[1] > 0 or x[2] < 0 else " "
            say(f"  {name:26s} {t:5.0f} ms  vs {rname}@{rb:.2f} ({rt:4.0f} ms): "
                f"mIoU {d['mIoU'][0]:+.3f} [{d['mIoU'][1]:+.3f},{d['mIoU'][2]:+.3f}]{star(d['mIoU'])}  "
                f"small {d['small'][0]:+.3f} [{d['small'][1]:+.3f},{d['small'][2]:+.3f}]{star(d['small'])}")
            if rname == args.ref and (best is None or d["mIoU"][0] > best[0]):
                best = (d["mIoU"][0], name, b, rb)

    if best:
        _, name, b, rb = best
        cols = [(name, b), (args.ref, rb)] + [(n, x[3]) for n in ("ours_gc_sched",) if n in groups
                                              for x in groups[n] if abs(x[3] - b) < 1e-9]
        say(f"\nPer-class IoU: best fusion vs {args.ref} at matched time"
            + (" and ours_gc_sched at the same total budget" if len(cols) > 2 else ""))
        say(f"{'class':15s}" + "".join(f"{c[0][:18]:>20s}" for c in cols))
        for c in classes:
            say(f"{c:15s}" + "".join(f"{np.mean([r['iou'][c] for r in res[k]]):20.3f}" for k in cols))
    open(args.prefix + "_fusion_report.txt", "w").write("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for name, g in sorted(groups.items()):
        if name == "full":
            ax.scatter([g[0][0]], [g[0][1]], c="k", marker="*", s=140, label="full input", zorder=5)
            continue
        fuse = name.startswith("fuse")
        if fuse and not name.startswith("fuse_gate"):
            continue                                          # one fusion variant keeps the plot readable
        ax.plot([x[0] for x in g], [x[1] for x in g], marker="s" if fuse else "o", ls=":" if fuse else "-",
                label=name if not fuse else None, alpha=0.85)
    ax.plot([], [], "s:", c="gray", label="fusion (gate), one point per budget pair")
    ax.set_xlabel("selection + network time per scene (ms)")
    ax.set_ylabel("mIoU")
    ax.set_title("accuracy vs latency, frozen PTv3")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.prefix + "_pareto.png", dpi=160)
    print(f"Saved {args.prefix}_fusion_report.txt and {args.prefix}_pareto.png")


if __name__ == "__main__":
    main()
