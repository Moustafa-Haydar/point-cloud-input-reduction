"""Paper experiments: test-time point reduction for a frozen, pretrained PTv3 (S3DIS Area 5 or ScanNet val).

For every scene: grid-sample at 2 cm (the network's normal input) -> keep a fraction of those points with
each sampler -> run the frozen network -> copy labels to EVERY original point by nearest neighbour ->
score at full resolution. Saliency and our sampler run on the GPU; all selection times are measured.

Saves <out>.json (summary per sampler/budget/seed) and <out>.npz (per-scene raw counts, instances,
timings and input occupancy, for confidence intervals). analyze.py makes the tables and figures.

  python run_exp.py --dataset s3dis   --data_root data --ckpt s3dis-semseg-pt-v3m1-0-rpe/model/model_best.pth
  python run_exp.py --dataset scannet --data_root data --ckpt scannet-semseg-pt-v3m1-0-base/model/model_best.pth
  add --rooms 3 --seeds 0 for a smoke test, --selftest to check the GPU saliency first
"""
import argparse
import inspect
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
from scipy.spatial import cKDTree

import samplers as S
import sal_gpu as G

DATASETS = {
    "s3dis": dict(split="Area_5", seg="segment", classes=[
        "ceiling", "floor", "wall", "beam", "column", "window", "door", "table", "chair", "sofa",
        "bookcase", "board", "clutter"]),
    "scannet": dict(split="val", seg="segment20", classes=[
        "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf",
        "picture", "counter", "desk", "curtain", "refrigerator", "shower curtain", "toilet", "sink",
        "bathtub", "otherfurniture"]),
}
GRID = 0.02
DEFAULT_SAMPLERS = "random,voxel,grid_coarse,fps,cws_isprs,ours,ours_sched,ours_gc_sched"

# fallback backbone config of s3dis-semseg-pt-v3m1-0-rpe (used if config.py is not found)
PTV3_S3DIS = dict(
    in_channels=6, order=("z", "z-trans", "hilbert", "hilbert-trans"), stride=(2, 2, 2, 2),
    enc_depths=(2, 2, 2, 6, 2), enc_channels=(32, 64, 128, 256, 512), enc_num_head=(2, 4, 8, 16, 32),
    enc_patch_size=(128,) * 5, dec_depths=(2, 2, 2, 2), dec_channels=(64, 64, 128, 256),
    dec_num_head=(4, 4, 8, 16), dec_patch_size=(128,) * 4, mlp_ratio=4, qkv_bias=True, qk_scale=None,
    attn_drop=0.0, proj_drop=0.0, drop_path=0.3, shuffle_orders=True, pre_norm=True, enable_rpe=True,
    enable_flash=False, upcast_attention=True, upcast_softmax=True, cls_mode=False,
    pdnorm_bn=False, pdnorm_ln=False)
# fallback for scannet-semseg-pt-v3m1-0-base (no RPE, patch 1024, flash attention -> turned off on a T4)
PTV3_SCANNET = dict(PTV3_S3DIS, enc_patch_size=(1024,) * 5, dec_patch_size=(1024,) * 4, enable_rpe=False,
                    enable_flash=True, upcast_attention=False, upcast_softmax=False)
FALLBACK = {"s3dis": PTV3_S3DIS, "scannet": PTV3_SCANNET}


# --------------------------------------------------------------------------- model
def _import_pointcept(pointcept_dir):
    """Pointcept's PTv3 code without running its package __init__ files (they need torch_cluster,
    wandb, ...); two small stand-ins replace parts PTv3 imports but does not use."""
    import types
    import torch
    pc = str(Path(pointcept_dir).resolve())
    sys.path.insert(0, pc)

    def pkg(name, rel):
        m = types.ModuleType(name)
        m.__path__ = [f"{pc}/{rel}"]
        sys.modules[name] = m

    pkg("pointcept", "pointcept")
    pkg("pointcept.models", "pointcept/models")
    pkg("pointcept.models.point_transformer_v3", "pointcept/models/point_transformer_v3")
    hooks = types.ModuleType("pointcept.engines.hooks")
    hooks.HookBase = type("HookBase", (), {})
    engines = types.ModuleType("pointcept.engines")
    engines.__path__ = []
    engines.hooks = hooks
    sys.modules["pointcept.engines"], sys.modules["pointcept.engines.hooks"] = engines, hooks
    ppt = types.ModuleType("pointcept.models.point_prompt_training")
    ppt.PDNorm = type("PDNorm", (torch.nn.Module,), {})
    sys.modules["pointcept.models.point_prompt_training"] = ppt
    mod = "pointcept.models.point_transformer_v3.point_transformer_v3m1_base"
    return __import__(mod, fromlist=["PointTransformerV3"]).PointTransformerV3


def read_config(ckpt, dataset="s3dis"):
    """Backbone kwargs + number of classes from the config.py saved next to the checkpoint."""
    for cand in (Path(ckpt).parent.parent / "config.py", Path(ckpt).parent / "config.py"):
        if cand.exists():
            ns = {}
            exec(cand.read_text(), ns)
            bb = dict(ns["model"]["backbone"])
            bb.pop("type", None)
            print(f"[model] config from {cand}")
            return bb, ns["model"].get("num_classes"), ns["model"].get("backbone_out_channels", 64)
    print(f"[model] config.py not found, using the built-in {dataset} config")
    return dict(FALLBACK[dataset]), None, 64


def load_model(ckpt, pointcept_dir, n_classes, dataset="s3dis"):
    import torch
    cls = _import_pointcept(pointcept_dir)
    cfg, nc_cfg, out_ch = read_config(ckpt, dataset)
    if cfg.get("enable_flash"):
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            print("[model] flash_attn not available (T4): enable_flash -> False")
            cfg["enable_flash"] = False
            cfg["upcast_attention"] = cfg["upcast_softmax"] = True
    params = inspect.signature(cls.__init__).parameters
    if "cls_mode" not in params and "enc_mode" in params and "cls_mode" in cfg:
        cfg["enc_mode"] = cfg.pop("cls_mode")
    dropped = [k for k in cfg if k not in params]
    if dropped:
        print("[model] options not accepted by this Pointcept version, dropped:", dropped)
    backbone = cls(**{k: v for k, v in cfg.items() if k in params})
    nc = nc_cfg or n_classes
    assert nc == n_classes, f"checkpoint has {nc} classes, dataset has {n_classes}"
    head = torch.nn.Linear(out_ch, nc)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    for name, mod, prefix in (("backbone", backbone, "backbone."), ("head", head, "seg_head.")):
        res = mod.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}, strict=False)
        print(f"[model] {name}: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(f"{name} weights do not match: {res.missing_keys[:5]} {res.unexpected_keys[:5]}")
    return backbone.cuda().eval(), head.cuda().eval()


class Predictor:
    """Frozen network; scenes above max_points (or that run out of memory) are split in halves."""

    def __init__(self, backbone, head, max_points):
        import torch
        self.torch, self.backbone, self.head, self.max_points = torch, backbone, head, max_points

    def _forward(self, coord, grid_coord, feat, probs):
        torch = self.torch
        point = self.backbone(dict(
            coord=torch.from_numpy(coord).float().cuda(),
            grid_coord=torch.from_numpy(grid_coord).int().cuda(),
            feat=torch.from_numpy(feat).float().cuda(),
            offset=torch.tensor([len(coord)], device="cuda")))
        logits = self.head(point.feat).float()
        return logits.softmax(1).cpu().numpy() if probs else logits.argmax(1).cpu().numpy()

    def __call__(self, coord, grid_coord, feat, probs=False):
        """Labels (default) or per-point class probabilities (probs=True, used by the fusion runs)."""
        with self.torch.no_grad():
            return self._predict(coord, grid_coord, feat, probs)

    def _predict(self, coord, grid_coord, feat, probs):
        if len(coord) <= self.max_points:
            try:
                return self._forward(coord, grid_coord, feat, probs)
            except self.torch.cuda.OutOfMemoryError:
                pass
            self.torch.cuda.empty_cache()
        if len(coord) < 2000:
            raise RuntimeError("out of GPU memory even for a tiny piece")
        axis = int(np.argmax(np.ptp(coord, axis=0)))
        order = np.argsort(coord[:, axis], kind="stable")
        out = None
        for part in (order[: len(order) // 2], order[len(order) // 2:]):
            r = self._predict(coord[part], grid_coord[part] - grid_coord[part].min(0), feat[part], probs)
            if out is None:
                out = np.empty((len(coord),) + r.shape[1:], r.dtype)
            out[part] = r
        return out


class SonataPredictor(Predictor):
    """Third network: Sonata (self-supervised PTv3 encoder, Meta 2025) with its released ScanNet linear-probe
    head, both frozen (github.com/facebookresearch/sonata, weights facebook/sonata on Hugging Face).
    Sonata's own transform: CenterShift(z), GridSample 2 cm, colour / 255, features = (coord, colour, normal);
    encoder-only, so features of all pooling levels are concatenated back to the input points (as in its demo)."""

    def __init__(self, max_points):
        import torch
        import sonata
        try:
            import flash_attn  # noqa: F401
            model = sonata.load("sonata", repo_id="facebook/sonata")
        except ImportError:
            print("[model] flash_attn not available (T4): Sonata with enable_flash=False, patch 1024")
            model = sonata.load("sonata", repo_id="facebook/sonata",
                                custom_config=dict(enc_patch_size=[1024] * 5, enable_flash=False))
        ck = sonata.load("sonata_linear_prob_head_sc", repo_id="facebook/sonata", ckpt_only=True)
        head = torch.nn.Linear(ck["config"]["backbone_out_channels"], ck["config"]["num_classes"])
        res = head.load_state_dict({k.replace("seg_head.", "", 1): v for k, v in ck["state_dict"].items()})
        print(f"[model] Sonata encoder + linear probe head {tuple(head.weight.shape)}: {res}")
        super().__init__(model.cuda().eval(), head.cuda().eval(), max_points)

    def _forward(self, coord, grid_coord, feat, probs):
        torch = self.torch
        color01 = (feat[:, :3] + 1.0) * 127.5 / 255.0           # net_inputs gives colour/127.5-1 -> Sonata wants /255
        f = np.concatenate([coord, color01, feat[:, 3:6]], 1)
        point = self.backbone(dict(
            coord=torch.from_numpy(coord).float().cuda(),
            grid_coord=torch.from_numpy(grid_coord).int().cuda(),
            feat=torch.from_numpy(f).float().cuda(),
            offset=torch.tensor([len(coord)], device="cuda")))
        while "pooling_parent" in point.keys():
            parent, inverse = point.pop("pooling_parent"), point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        logits = self.head(point.feat).float()
        return logits.softmax(1).cpu().numpy() if probs else logits.argmax(1).cpu().numpy()


class DummyPredictor:
    """For testing the pipeline without a GPU: labels of the nearest kept ground-truth point (noisy)."""
    needs_gt = True

    def __call__(self, coord, grid_coord, feat, gt=None, rng=np.random.default_rng(0), probs=False, nc=13):
        p = gt.copy()
        flip = rng.random(len(p)) < 0.1
        p[flip] = rng.integers(0, max(gt.max(), 1) + 1, flip.sum())
        p = np.maximum(p, 0)
        if not probs:
            return p
        out = rng.random((len(p), nc)).astype(np.float32) * 0.5
        out[np.arange(len(p)), np.minimum(p, nc - 1)] += 1.0
        return out / out.sum(1, keepdims=True)


# --------------------------------------------------------------------------- data
def scene_dirs(data_root, dataset, split):
    for cand in (Path(data_root) / split, Path(data_root) / dataset / split):
        if cand.is_dir():
            return sorted(p for p in cand.iterdir() if p.is_dir())
    raise FileNotFoundError(f"{split} not found under {data_root} or {data_root}/{dataset}")


def load_scene(d, seg_name):
    out = {k: np.load(d / f"{k}.npy") for k in ("coord", "color", "normal")}
    out["segment"] = np.load(d / f"{seg_name}.npy").reshape(-1).astype(np.int64)
    inst = d / "instance.npy"
    out["instance"] = np.load(inst).reshape(-1).astype(np.int64) if inst.exists() else None
    c = out["coord"].astype(np.float64)
    lo, hi = c.min(0), c.max(0)
    out["coord"] = c - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])    # CenterShift(z)
    out["color"] = out["color"].astype(np.float64)
    out["normal"] = out["normal"].astype(np.float64)
    return out


def grid_sample(coord, rng):
    g = np.floor(coord / GRID).astype(np.int64)
    g -= g.min(0)
    perm = rng.permutation(len(coord))
    _, first = np.unique(g[perm], axis=0, return_index=True)
    idx = perm[first]
    return idx, g[idx]


def net_inputs(coord, color, normal, grid_coord):
    lo, hi = coord.min(0), coord.max(0)
    c = coord - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])          # CenterShift
    feat = np.concatenate([color / 127.5 - 1.0, normal], 1)                     # NormalizeColor
    return c, grid_coord - grid_coord.min(0), feat


# --------------------------------------------------------------------------- metrics
def scene_counts(pred, gt, inst, nc):
    """(3, nc) intersection / prediction / ground-truth counts and per-instance (size, acc, class)."""
    valid = gt >= 0
    p, g = pred[valid], gt[valid]
    iu = np.stack([np.bincount(g[p == g], minlength=nc)[:nc], np.bincount(p, minlength=nc)[:nc],
                   np.bincount(g, minlength=nc)[:nc]])
    insts = []
    if inst is not None:
        iv = inst[valid]
        for i in np.unique(iv[iv >= 0]):
            sel = iv == i
            insts.append((int(sel.sum()), float((p[sel] == g[sel]).mean()), int(np.bincount(g[sel]).argmax())))
    return iu, insts


def miou(iu):
    inter, pred, gt = iu
    iou = inter / np.maximum(gt + pred - inter, 1)
    return float(iou[gt > 0].mean()), iou


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="s3dis", choices=list(DATASETS))
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--split", default=None, help="default: Area_5 (S3DIS) / val (ScanNet)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--model", default="ptv3", choices=["ptv3", "sonata"],
                    help="sonata = frozen self-supervised encoder + released ScanNet linear-probe head (ScanNet only)")
    ap.add_argument("--pointcept_dir", default="Pointcept")
    ap.add_argument("--rooms", type=int, default=0, help="0 = all scenes")
    ap.add_argument("--budgets", default="0.05,0.1,0.15,0.25,0.5")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--samplers", default=DEFAULT_SAMPLERS)
    ap.add_argument("--fusions", default="",
                    help="two-pass fusion runs, e.g. 0.05:0.05,0.1:0.1 = coarse-grid budget : saliency budget")
    ap.add_argument("--gate_radius", type=float, default=0.05,
                    help="fuse_gate: use the saliency pass only within this distance (m) of a saliency point")
    ap.add_argument("--scales", default="",
                    help="grid-scale diagnostic, e.g. 0.5,0.67,0.8,1.25,1.5,2: ALL input points, but the network is "
                         "told the scene is s times its size (grid_coord = floor(s * coord / 2 cm); points that fall "
                         "in the same cell are merged, so s < 1 equals re-voxelisation at 2 cm / s)")
    ap.add_argument("--dump", type=int, default=0,
                    help="save predictions and kept points of the first N scenes (first seed) to <out>_dump_<scene>.npz, for figures")
    ap.add_argument("--out", default="results_exp")
    ap.add_argument("--max_points", type=int, default=150_000)
    ap.add_argument("--selftest", action="store_true", help="check GPU saliency against NumPy on scene 1 first")
    ap.add_argument("--cpu_test", action="store_true", help=argparse.SUPPRESS)    # dummy model, NumPy saliency
    args = ap.parse_args()

    ds = DATASETS[args.dataset]
    classes, nc = ds["classes"], len(ds["classes"])
    budgets = [float(b) for b in args.budgets.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    names = [n for n in args.samplers.split(",") if n]
    scales = [float(x) for x in args.scales.split(",") if x]
    scale_names = [f"scale{int(round(100 * x)):03d}" for x in scales]
    fusions = [tuple(float(x) for x in f.split(":")) for f in args.fusions.split(",") if f]
    FUSE_VARIANTS = ("avg", "max", "gate")
    fuse_names = [f"fuse_{v}_c{int(round(1000 * bc)):03d}_s{int(round(1000 * bs)):03d}"
                  for bc, bs in fusions for v in FUSE_VARIANTS]
    need = set().union(*(S.needs(n) for n in names), *([{"curv", "col"}] if fusions else []))
    scenes = scene_dirs(args.data_root, args.dataset, args.split or ds["split"])
    if args.rooms:
        scenes = scenes[: args.rooms]

    if args.cpu_test:
        net, torch = DummyPredictor(), None
        sync = lambda: None
    elif args.model == "sonata":
        import torch
        assert args.dataset == "scannet", "the released Sonata linear-probe head is for ScanNet (20 classes)"
        net = SonataPredictor(args.max_points)
        sync = torch.cuda.synchronize
    else:
        import torch
        backbone, head = load_model(args.ckpt, args.pointcept_dir, nc, args.dataset)
        net = Predictor(backbone, head, args.max_points)
        sync = torch.cuda.synchronize

    keys = [("full", 1.0, s) for s in seeds] + [(n, b, s) for n in names for b in budgets for s in seeds]
    keys += [(n, 1.0, s) for n in scale_names for s in seeds]
    fkeys = {}                                          # (bc, bs, variant, seed) -> key; budget = bc + bs
    for bc, bs in fusions:
        for v in FUSE_VARIANTS:
            for s in seeds:
                k = (f"fuse_{v}_c{int(round(1000 * bc)):03d}_s{int(round(1000 * bs)):03d}", round(bc + bs, 4), s)
                fkeys[(bc, bs, v, s)] = k
                keys.append(k)
    raw = {k: defaultdict(list) for k in keys}         # per scene: iu, inst, t_sal, t_sample, t_net, n_in, occ

    def dump(n_done):
        full_inst = [x for x in raw[("full", 1.0, seeds[0])]["inst"]]
        thr = float(np.percentile([x[0] for x in full_inst], 33)) if full_inst else 0.0
        summary, arrays = [], {}
        for i, k in enumerate(keys):
            r = raw[k]
            iu = np.array(r["iu"]).reshape(-1, 3, nc)
            m, iou = miou(iu.sum(0))
            row = dict(sampler=k[0], budget=k[1], seed=k[2], mIoU=m,
                       allAcc=float(iu.sum(0)[0].sum() / max(iu.sum(0)[2].sum(), 1)),
                       iou=dict(zip(classes, map(float, iou))))
            inst = np.array(r["inst"], dtype=np.float64).reshape(-1, 4)       # size, acc, class, scene
            if len(inst):
                row["small_inst_acc"] = float(inst[inst[:, 0] <= thr, 1].mean())
                row["inst_acc"] = float(inst[:, 1].mean())
            for t in ("t_sal", "t_sample", "t_net", "n_in", "occ"):
                row[t] = float(np.mean(r[t])) if r[t] else 0.0
            row["t_select"] = row["t_sal"] + row["t_sample"]
            summary.append(row)
            arrays[f"r{i}_iu"] = iu.astype(np.int64)
            arrays[f"r{i}_inst"] = inst
            for t in ("t_sal", "t_sample", "t_net", "n_in", "occ"):
                arrays[f"r{i}_{t}"] = np.array(r[t], np.float64)
        meta = dict(dataset=args.dataset, model=args.model, scenes=n_done, scene_names=[p.name for p in scenes[:n_done]],
                    classes=classes, small_threshold_points=thr, seeds=seeds, budgets=budgets,
                    samplers=names, scales=scales, scale_names=scale_names, fusions=[list(f) for f in fusions], fuse_names=fuse_names,
                    gate_radius=args.gate_radius, runs=[list(k) for k in keys], results=summary)
        with open(args.out + ".json", "w") as f:
            json.dump(meta, f, indent=1)
        np.savez_compressed(args.out + ".npz", **arrays)
        return summary

    t0 = time.time()
    warm = False
    for r_i, scene in enumerate(scenes):
        d = load_scene(scene, ds["seg"])
        dump_store = {}
        dsel = np.sort(np.random.default_rng(0).choice(len(d["coord"]), min(len(d["coord"]), 200_000), replace=False))
        for seed in seeds:
            rng = np.random.default_rng([seed, r_i])
            g_idx, g_coord = grid_sample(d["coord"], rng)
            coord, color, normal = d["coord"][g_idx], d["color"][g_idx], d["normal"][g_idx]
            n = len(g_idx)
            if args.selftest and r_i == 0 and seed == seeds[0] and not args.cpu_test:
                G.selftest(coord, normal, color, g_coord)
            if not warm and not args.cpu_test:                     # first forward pass is slow: do not time it
                net(*net_inputs(coord, color, normal, g_coord))
                warm = True

            # saliency, timed once per kind of sampler: curvature alone, or curvature + colour in ONE shared
            # neighbour lookup (plus the rank sum used by the colour variants)
            rank = S.rank01_np if args.cpu_test else G.rank01_torch

            def compute(what):
                fn = G.saliency_np if args.cpu_test else G.saliency_torch
                out = fn(coord, normal, color, g_coord, what)
                if "col" in what:
                    out["gc"] = rank(out["curv"]) + rank(out["col"])
                return out

            sal, t_sal = {}, {frozenset(): 0.0}
            for what in (("curv",), ("curv", "col")):
                if not set(what[1:]) <= need or "curv" not in need:
                    continue
                sync()
                t = time.perf_counter()
                out = compute(what)
                sync()
                t_sal[frozenset(what)] = time.perf_counter() - t
                sal.update(out)

            for k in keys:
                name, b, s = k
                if s != seed or name.startswith("fuse_"):
                    continue
                gc_override = None
                if name == "full":
                    keep, t_sample = np.arange(n), 0.0
                elif name.startswith("scale"):
                    sf = scales[scale_names.index(name)]
                    gs = np.floor((coord - coord.min(0)) * sf / GRID + 1e-9).astype(np.int64)
                    perm = np.random.default_rng([seed, r_i, 7]).permutation(n)
                    _, first = np.unique(gs[perm], axis=0, return_index=True)
                    keep = np.sort(perm[first])
                    gc_override, t_sample = gs[keep], 0.0
                else:
                    m = max(int(round(b * n)), 16)
                    seed_int = (seed * 1_000_003 + r_i * 1009 + int(b * 1000)) % (2 ** 63)
                    srng = np.random.default_rng([seed, r_i, int(b * 1000)])
                    gen = None if args.cpu_test else torch.Generator(device="cuda").manual_seed(seed_int)
                    sync()
                    t = time.perf_counter()
                    keep, gc_override = S.select(name, n, m, b, srng, coord, sal, gen)
                    sync()
                    t_sample = time.perf_counter() - t
                    assert len(keep) == m and len(np.unique(keep)) == m, \
                        f"{name} returned a bad selection: scene {scene.name} budget {b} n={n} m={m} got {len(keep)} unique {len(np.unique(keep))}"
                gc_k = g_coord[keep] if gc_override is None else gc_override
                c_in, gc_in, f_in = net_inputs(coord[keep], color[keep], normal[keep], gc_k)
                if not args.cpu_test:
                    torch.manual_seed(seed)
                sync()
                t = time.perf_counter()
                if args.cpu_test:
                    pred_kept = net(c_in, gc_in, f_in, gt=d["segment"][g_idx][keep])
                else:
                    pred_kept = net(c_in, gc_in, f_in)
                sync()
                t_net = time.perf_counter() - t
                _, nn_idx = cKDTree(coord[keep]).query(d["coord"], workers=-1)
                iu, insts = scene_counts(pred_kept[nn_idx], d["segment"], d["instance"], nc)
                if r_i < args.dump and seed == seeds[0]:
                    dump_store[f"pred__{name}__{b}"] = np.asarray(pred_kept)[nn_idx][dsel].astype(np.uint8)
                    if name != "full":
                        dump_store[f"kept__{name}__{b}"] = coord[keep].astype(np.float32)
                r = raw[k]
                r["iu"].append(iu)
                r["inst"].extend([(sz, acc, c, r_i) for sz, acc, c in insts])
                r["t_sal"].append(t_sal[frozenset(S.needs(name))])
                r["t_sample"].append(t_sample)
                r["t_net"].append(t_net)
                r["n_in"].append(len(keep))
                r["occ"].append(G.occupancy_np(gc_in) if seed == seeds[0] else np.nan)

            # ---- two-pass fusion: coarse grid (structure) + saliency points on the 2 cm grid (small objects).
            # Both passes use the same frozen network; probabilities are copied to every original point by
            # nearest neighbour and merged in three fixed ways (chosen before seeing results):
            #   avg  = argmax of the summed probabilities
            #   max  = the more confident pass decides
            #   gate = avg where a saliency point lies within gate_radius, else the coarse pass alone
            # Time = saliency + both selections + both forward passes (run one after the other).
            for bc, bs in fusions:
                b_tag = int(round(bc * 1000)) * 7 + int(round(bs * 1000))
                seed_int = (seed * 1_000_003 + r_i * 1009 + b_tag) % (2 ** 63)
                srng = np.random.default_rng([seed, r_i, b_tag])
                gen = None if args.cpu_test else torch.Generator(device="cuda").manual_seed(seed_int)
                m_c, m_s = max(int(round(bc * n)), 16), max(int(round(bs * n)), 16)
                sync()
                t = time.perf_counter()
                keep_c, gc_c = S.select("grid_fast", n, m_c, bc, srng, coord, sal, gen)
                keep_s, _ = S.select("ours_gc_sched", n, m_s, bs, srng, coord, sal, gen)
                sync()
                t_sample = time.perf_counter() - t
                probs_pass, t_net = [], 0.0
                for keep_p, gc_p in ((keep_c, gc_c), (keep_s, g_coord[keep_s])):
                    c_in, gc_in, f_in = net_inputs(coord[keep_p], color[keep_p], normal[keep_p], gc_p)
                    if not args.cpu_test:
                        torch.manual_seed(seed)
                    sync()
                    t = time.perf_counter()
                    if args.cpu_test:
                        pr = net(c_in, gc_in, f_in, gt=d["segment"][g_idx][keep_p], probs=True, nc=nc)
                    else:
                        pr = net(c_in, gc_in, f_in, probs=True)
                    sync()
                    t_net += time.perf_counter() - t
                    probs_pass.append(pr)
                _, i_c = cKDTree(coord[keep_c]).query(d["coord"], workers=-1)
                dist_s, i_s = cKDTree(coord[keep_s]).query(d["coord"], workers=-1)
                pc, ps = probs_pass[0][i_c], probs_pass[1][i_s]
                lab_c, lab_s, lab_avg = pc.argmax(1), ps.argmax(1), (pc + ps).argmax(1)
                preds = dict(avg=lab_avg,
                             max=np.where(ps.max(1) > pc.max(1), lab_s, lab_c),
                             gate=np.where(dist_s <= args.gate_radius, lab_avg, lab_c))
                del pc, ps
                for v in FUSE_VARIANTS:
                    iu, insts = scene_counts(preds[v], d["segment"], d["instance"], nc)
                    r = raw[fkeys[(bc, bs, v, seed)]]
                    r["iu"].append(iu)
                    r["inst"].extend([(sz, acc, c, r_i) for sz, acc, c in insts])
                    r["t_sal"].append(t_sal[frozenset({"curv", "col"})])
                    r["t_sample"].append(t_sample)
                    r["t_net"].append(t_net)
                    r["n_in"].append(m_c + m_s)
                    r["occ"].append(np.nan)
        if dump_store:
            np.savez_compressed(f"{args.out}_dump_{scene.name}.npz", coord=d["coord"][dsel].astype(np.float32),
                                color=np.asarray(d["color"])[dsel].astype(np.uint8), gt=d["segment"][dsel].astype(np.int16), **dump_store)
        print(f"[{r_i + 1}/{len(scenes)}] {scene.name}  {time.time() - t0:.0f}s", flush=True)
        dump(r_i + 1)

    summary = dump(len(scenes))
    print(f"\n{'sampler':16s} {'budget':>6s} {'mIoU':>6s} {'smallAcc':>8s} {'sel ms':>7s} {'net ms':>7s} {'occ':>5s}")
    agg = defaultdict(list)
    for r in summary:
        agg[(r["sampler"], r["budget"])].append(r)
    for (n_, b), rs in sorted(agg.items(), key=lambda x: (-x[0][1], x[0][0])):
        mean = lambda key: np.nanmean([r.get(key, np.nan) for r in rs])
        print(f"{n_:16s} {b:6.2f} {mean('mIoU'):6.3f} {mean('small_inst_acc'):8.3f} "
              f"{1e3 * mean('t_select'):7.1f} {1e3 * mean('t_net'):7.1f} {mean('occ'):5.1f}")
    print(f"\nSaved {args.out}.json and {args.out}.npz")


if __name__ == "__main__":
    main()
