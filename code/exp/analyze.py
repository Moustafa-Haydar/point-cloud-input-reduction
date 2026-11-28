"""Tables, confidence intervals and figures from run_exp.py output.

  python analyze.py results_exp            # reads results_exp.json + results_exp.npz
  python analyze.py results_exp --ref random --B 2000

Writes <prefix>_report.txt, <prefix>_tables.tex and <prefix>_*.png.
Confidence intervals: paired bootstrap over scenes (same resampled scenes for both samplers and every
seed), so they include scene-to-scene variation, not only seed noise.
"""
import argparse
import json
from collections import defaultdict

import numpy as np


def load(prefix):
    meta = json.load(open(prefix + ".json"))
    z = np.load(prefix + ".npz")
    runs = {}
    for i, (n, b, s) in enumerate(meta["runs"]):
        runs[(n, float(b), int(s))] = {k: z[f"r{i}_{k}"] for k in ("iu", "inst", "t_sal", "t_sample", "t_net", "n_in", "occ")}
    return meta, runs


def miou_from(iu_sum):
    inter, pred, gt = iu_sum
    iou = inter / np.maximum(gt + pred - inter, 1)
    return iou[gt > 0].mean()


def small_parts(inst, thr, n_scenes):
    """Per scene: sum of accuracies and count of small instances."""
    acc, cnt = np.zeros(n_scenes), np.zeros(n_scenes)
    if len(inst):
        s = inst[inst[:, 0] <= thr]
        np.add.at(acc, s[:, 3].astype(int), s[:, 1])
        np.add.at(cnt, s[:, 3].astype(int), 1)
    return acc, cnt


def boot_diff(runs, seeds, a, b, budget, thr, n_scenes, B, rng, other=None):
    """Mean difference (a - b) in mIoU and small-object accuracy with 95% bootstrap CIs.
    other=(sampler, budget) compares against a different sampler/budget pair instead of (b, budget)."""
    idx = rng.integers(0, n_scenes, (B, n_scenes))
    out = {}
    for metric in ("mIoU", "small"):
        diffs = np.zeros(B)
        point = 0.0
        for s in seeds:
            ra = runs[(a, budget, s)]
            rb = runs[(other[0], float(other[1]), s)] if other else runs[(b, budget if b != "full" else 1.0, s)]
            if metric == "mIoU":
                ia, ib = ra["iu"], rb["iu"]
                point += miou_from(ia.sum(0)) - miou_from(ib.sum(0))
                for j in range(B):
                    diffs[j] += miou_from(ia[idx[j]].sum(0)) - miou_from(ib[idx[j]].sum(0))
            else:
                aa, ca = small_parts(ra["inst"], thr, n_scenes)
                ab, cb = small_parts(rb["inst"], thr, n_scenes)
                point += aa.sum() / max(ca.sum(), 1) - ab.sum() / max(cb.sum(), 1)
                diffs += aa[idx].sum(1) / np.maximum(ca[idx].sum(1), 1) - ab[idx].sum(1) / np.maximum(cb[idx].sum(1), 1)
        diffs /= len(seeds)
        out[metric] = (point / len(seeds), *np.percentile(diffs, [2.5, 97.5]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--ref", default="random")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--class_budget", type=float, default=0.25)
    args = ap.parse_args()
    meta, runs = load(args.prefix)
    seeds, budgets, names, classes = meta["seeds"], meta["budgets"], meta["samplers"], meta["classes"]
    thr, n_sc = meta["small_threshold_points"], meta["scenes"]
    rng = np.random.default_rng(0)
    lines = []
    say = lambda s="": (print(s), lines.append(s))

    res = defaultdict(list)
    for r in meta["results"]:
        res[(r["sampler"], float(r["budget"]))].append(r)
    ms = lambda k, key: (np.nanmean([r.get(key, np.nan) for r in res[k]]), np.nanstd([r.get(key, np.nan) for r in res[k]], ddof=1) if len(res[k]) > 1 else 0.0)

    full = ms(("full", 1.0), "mIoU")[0]
    full_small = ms(("full", 1.0), "small_inst_acc")[0]
    full_net = ms(("full", 1.0), "t_net")[0]
    say(f"dataset={meta['dataset']} scenes={n_sc} seeds={seeds} small-instance threshold={thr:.0f} points")
    say(f"FULL: mIoU={full:.3f} smallAcc={full_small:.3f} net={1e3 * full_net:.0f} ms occupancy={ms(('full', 1.0), 'occ')[0]:.1f}")
    for key, title in (("mIoU", "mIoU"), ("small_inst_acc", "small-object accuracy"),
                       ("t_select", "selection ms"), ("occ", "input occupancy (of 26)")):
        say(f"\n{title}  (mean +- std over seeds)")
        say(f"{'sampler':16s}" + "".join(f"{b:>15.2f}" for b in budgets))
        for n in names:
            cells = []
            for b in budgets:
                m, s = ms((n, b), key)
                cells.append(f"{1e3 * m:8.1f}+-{1e3 * s:4.1f}" if key == "t_select" else
                             (f"{m:10.1f}    " if key == "occ" else f"{m:8.3f}+-{s:.3f}"))
            say(f"{n:16s}" + "".join(f"{c:>15s}" for c in cells))

    say(f"\nPaired bootstrap vs {args.ref} over scenes (B={args.B}): diff [95% CI]")
    for b in budgets:
        for n in names:
            if n == args.ref:
                continue
            d = boot_diff(runs, seeds, n, args.ref, b, thr, n_sc, args.B, rng)
            star = lambda t: "*" if t[1] > 0 or t[2] < 0 else " "
            say(f"  b={b:.2f} {n:16s} mIoU {d['mIoU'][0]:+.3f} [{d['mIoU'][1]:+.3f},{d['mIoU'][2]:+.3f}]{star(d['mIoU'])}"
                f"   small {d['small'][0]:+.3f} [{d['small'][1]:+.3f},{d['small'][2]:+.3f}]{star(d['small'])}")

    cb = args.class_budget
    say(f"\nPer-class IoU at budget {cb}")
    say(f"{'class':15s}{'full':>7s}" + "".join(f"{n[:12]:>13s}" for n in names))
    for ci, c in enumerate(classes):
        row = f"{c:15s}{np.mean([r['iou'][c] for r in res[('full', 1.0)]]):7.3f}"
        row += "".join(f"{np.mean([r['iou'][c] for r in res[(n, cb)]]):13.3f}" for n in names)
        say(row)

    if meta.get("scale_names"):
        say("\nGrid-scale diagnostic: all input points, network told the scene is s x its size "
            "(s < 1 merges points = re-voxelisation at 2 cm / s). Diff vs full input [95% CI]")
        say(f"{'scale':>6s} {'kept':>6s} {'occ':>5s} {'mIoU':>6s} {'small':>6s}   diff mIoU vs full")
        n_full = np.mean([r["n_in"] for r in res[("full", 1.0)]])
        for sv, sn in sorted(zip(meta["scales"], meta["scale_names"])):
            k = (sn, 1.0)
            d = boot_diff(runs, seeds, sn, None, 1.0, thr, n_sc, args.B, rng, other=("full", 1.0))
            say(f"{sv:6.2f} {np.mean([r['n_in'] for r in res[k]]) / n_full:6.2f} {ms(k, 'occ')[0]:5.1f} "
                f"{ms(k, 'mIoU')[0]:6.3f} {ms(k, 'small_inst_acc')[0]:6.3f}   "
                f"{d['mIoU'][0]:+.3f} [{d['mIoU'][1]:+.3f},{d['mIoU'][2]:+.3f}]")

    # LaTeX: main table (mIoU / small-object accuracy per budget) and latency
    tex = ["% auto-generated by analyze.py", "\\begin{tabular}{l" + "cc" * len(budgets) + "}", "\\toprule",
           "Sampler & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{int(round(100 * b))}\\%}}" for b in budgets) + " \\\\",
           " & " + " & ".join(["mIoU & Small"] * len(budgets)) + " \\\\", "\\midrule"]
    best = {}
    for b in budgets:
        for key in ("mIoU", "small_inst_acc"):
            best[(b, key)] = max(ms((n, b), key)[0] for n in names)
    for n in names:
        cells = []
        for b in budgets:
            for key in ("mIoU", "small_inst_acc"):
                m = ms((n, b), key)[0]
                v = f"{100 * m:.1f}"
                cells.append(f"\\textbf{{{v}}}" if abs(m - best[(b, key)]) < 1e-9 else v)
        tex.append(n.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
    tex += ["\\midrule", f"Full input & \\multicolumn{{{2 * len(budgets)}}}{{c}}{{mIoU {100 * full:.1f}, small {100 * full_small:.1f}}} \\\\",
            "\\bottomrule", "\\end{tabular}"]
    open(args.prefix + "_tables.tex", "w").write("\n".join(tex) + "\n")
    open(args.prefix + "_report.txt", "w").write("\n".join(lines) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except ImportError:
        print("matplotlib not installed: skipped figures")
        return
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for n in names:
        for k, (key, ref) in enumerate((("mIoU", full), ("small_inst_acc", full_small))):
            m = [ms((n, b), key)[0] for b in budgets]
            s = [ms((n, b), key)[1] for b in budgets]
            ax[k].errorbar(budgets, m, yerr=s, marker="o", capsize=2, label=n)
        lat = [1e3 * (ms((n, b), "t_select")[0] + ms((n, b), "t_net")[0]) for b in budgets]
        ax[2].plot(lat, [ms((n, b), "mIoU")[0] for b in budgets], marker="o", label=n)
    for k, (title, ref) in enumerate((("mIoU", full), ("small-object accuracy", full_small))):
        ax[k].axhline(ref, ls="--", c="k", label="full input")
        ax[k].set_xscale("log")
        ax[k].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax[k].set_xticks(budgets)
        ax[k].set_xticklabels([f"{int(round(100 * b))}%" for b in budgets])
        ax[k].set_xlabel("points kept (of the 2 cm grid input)")
        ax[k].set_title(title)
    ax[2].scatter([1e3 * full_net], [full], c="k", marker="*", s=120, label="full input", zorder=5)
    ax[2].set_xlabel("selection + network time per scene (ms)")
    ax[2].set_ylabel("mIoU")
    ax[2].set_title("accuracy vs latency")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.prefix + "_main.png", dpi=160)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for n in names:
        occ = [ms((n, b), "occ")[0] for b in budgets]
        ax.plot(occ, [ms((n, b), "mIoU")[0] for b in budgets], marker="o", label=n)
    ax.set_xlabel("mean occupied neighbour cells of an input point (of 26)")
    ax.set_ylabel("mIoU")
    ax.set_title("accuracy follows local input density")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.prefix + "_occupancy.png", dpi=160)
    print(f"Saved {args.prefix}_report.txt, {args.prefix}_tables.tex, {args.prefix}_main.png, {args.prefix}_occupancy.png")


if __name__ == "__main__":
    main()
