# SaliCal: Saliency-Guided Input Reduction for Frozen 3D Segmentation Networks

**We propose SaliCal, a training-free method that runs a pretrained 3D semantic segmentation
network on far fewer points at test time**, with no retraining, no fine-tuning and no change to
the network itself. SaliCal decides which points to keep and, just as importantly, how to hand
them over to the network.

Code and results for a manuscript in preparation with Dr Abdallah El Chakik (Beirut Arab
University). Everything below was measured, not estimated.

---

## The problem

A robot that has to understand the room around it runs a large pretrained segmentation network.
Point Transformer V3 takes **1553 ms** on a single S3DIS room on a T4 GPU, and the robot shares
that GPU with everything else it has to do. Retraining a smaller network is usually not an
option: no training data, no GPUs, and the checkpoint is someone else's.

The cheap lever is to give the network fewer points. That raises two questions, and the second
one turns out to matter more than the first:

1. **Which points do you keep?**
2. **How do you hand the kept points to the network?** The same points can be given on their
   original 2 cm grid, or re-voxelised onto a coarser grid so the scene looks dense again with
   less detail. Same number of points either way. The network sees two completely different
   things.

## The method

SaliCal has two parts.

**1. A saliency-guided sampler.** Each point is scored by local curvature and colour contrast,
computed on the GPU over a hashed 2 cm grid with no neighbour search. The selection stays soft:
every point keeps a non-zero chance of being drawn, part of the budget is reserved for uniform
coverage, and how sharply the draw follows the scores adapts to the budget. Selection costs
**18 ms** per ScanNet scene and **52 ms** per S3DIS room, around 3% of the network time.

**2. A hand-off calibration step.** Run both hand-offs on three labelled scenes, keep the
winner. It sounds trivial, and it turns out to be the most valuable part of the method.

## What it achieves

Evaluated on three frozen checkpoints, 380 scenes, against five other samplers, at budgets from
5% to 75%, with paired bootstrap confidence intervals over scenes.

| Checkpoint | Full input | Random at 25% | Retained |
|---|---|---|---|
| PTv3, S3DIS Area 5 | 71.1 mIoU | 51.9 | 73% |
| PTv3, ScanNet val | 75.6 mIoU | 70.3 | 93% |
| Sonata + linear head, ScanNet | 70.7 mIoU | 68.6 | 97% |

**The hand-off is worth up to 49 mIoU.** On ScanNet at a 15% budget, keeping the original grid
scores 65.8 and re-voxelising scores 16.5. On S3DIS at 5% the ordering flips: re-voxelising
scores 21.1 and keeping the grid scores 0.5. Two checkpoints of the same architecture, opposite
answers. No one reports this, because the hand-off is usually buried in a data loader.

**Three labelled scenes are enough to pick the right one.** When the two hand-offs differ by
more than 5 mIoU, three scenes choose correctly in at least 89% of trials, and the cost of
choosing from three scenes instead of the whole test set is at most 0.9 mIoU.

**The sampler gains most where the network is fragile.** On S3DIS it gains 2 to 8 mIoU over random
sampling at every budget up to 50%. On the two ScanNet checkpoints it matches random from 25%
upwards and loses to it below that. This is not noise, and the explanation is in the table
above: a network that keeps 97% of its accuracy on a random quarter of the points has nothing
left for a smarter sampler to win.

**Which means the operating range is predictable.** Measure how much a checkpoint loses on a
random quarter of its input. That one number tells you whether saliency sampling will help
before you deploy anything.

### What did not work

Reported here because it cost real GPU hours and may save someone else theirs.

- Choosing the representative point inside each coarse voxel by saliency instead of by
  barycentre: ±0.3 mIoU, within noise, at every budget on both datasets.
- Two-pass fusion (coarse pass plus saliency pass, merged three ways): never beat the
  single-pass baseline at equal latency.
- Curvature on its own is not necessary. Colour contrast alone is no worse in 7 of 8
  comparisons and significantly better in 3.

## Repository layout

```
code/exp/
  run_exp.py        main experiment: frozen checkpoint x samplers x budgets x seeds
  samplers.py       random, voxel, coarse grid, FPS, the ISPRS 2025 curvature replica, ours
  sal_gpu.py        GPU curvature and colour contrast on a hashed grid, + NumPy reference
  analyze.py        paired bootstrap CIs, per-class IoU, LaTeX tables, figures
  calibrate.py      the three-scene hand-off calibration
  objects.py        small-object accuracy breakdown
  *.ipynb           the Kaggle notebooks each run was launched from
  results/          every JSON, NPZ, report and figure behind the numbers above
code/
  demo.py           synthetic scene, all samplers at one budget, runs on CPU in seconds
```

## Reproducing

Everything ran on a single Kaggle T4 in fp32.

```bash
pip install -r code/requirements.txt
python code/demo.py                 # synthetic check, no dataset needed, CPU
```

For the real runs you need Pointcept (commit `314afb3`) and the published S3DIS and ScanNet
PTv3 checkpoints. The ScanNet data is gated, so the notebooks read a Kaggle secret named
`HF_TOKEN`; nothing is stored in this repository.

```bash
python code/exp/run_exp.py --dataset s3dis --samplers random,ours_gc_sched,grid_fast \
                           --budgets 5,10,15,25,35,50,75 --seeds 2 --out results_s3dis
python code/exp/analyze.py results_s3dis
```

`run_exp.py --selftest` checks the GPU saliency against the NumPy reference to 1e-4, and
`--cpu_test` runs the whole pipeline on synthetic rooms with a dummy model.

## Honest limitations

- All three checkpoints share the PTv3 backbone. The sparsity-tolerance explanation is
  consistent across them but has not been tested on a different architecture.
- The budget schedule was tuned on S3DIS Area 5, which is also the S3DIS test area. The
  ScanNet numbers are a clean held-out check; the S3DIS ones are not.
- Indoor RGB scans only. No LiDAR, no outdoor scenes.
- The ablation uses one seed, the main results use two.

## Author

Moustafa Haydar, with Dr Abdallah El Chakik (Beirut Arab University).
I implemented the samplers, the GPU saliency, the experiment harness and the analysis, and ran
every experiment reported here.
