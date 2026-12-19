#
# Train and Test for U-Net
#

import argparse
import contextlib
import glob
import hashlib
import json
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

import config
from networks.UNET import UNet
from networks.morph_block import MorphBankUNet, ConvBankUNet
from networks.morph_unet import MorphUNet
from networks.morph_attention import MorphAttentionUNet
from networks.linear_attention import LinAttnUNet
from loss_functions.dice_loss import SoftDiceLoss
from loss_functions.morph_loss import MorphConsistencyLoss
from datasets.two_dim.NumpyDataLoader import NumpyDataSet
from evaluation.evaluator import aggregate_scores, Evaluator

LABELS = config.LABELS   # {class_id: name}, read from the task's dataset.json

#
# fixed seed so runs share initialisation
#
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

#
# pick gpu architecture
#
def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

#
# read morphbank spec
#
def _read_bank_spec(task, fold, root="results/explore"):
    path = os.path.join(root, f"{task}_bank.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        bank = json.load(f)
    return bank.get(str(fold))

#
# read static input spec
#
def _read_static_spec(task, fold, root="results/explore"):
    path = os.path.join(root, f"{task}_static.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        bank = json.load(f)
    return bank.get(str(fold))

#
# run morphology survey once (train split, all slices, n cases (n=0 is all cases))
#
def _run_survey(task, fold, dataset_dir, top_k, workers, root, n=25):
    print(f"no cached spec for {task} fold {fold}, running survey"
          f"(n={'all' if n == 0 else n} cases, all slices, train split)...", flush=True)
    subprocess.run([sys.executable, os.path.join("utilities", "morph_explore.py"), "survey",
                    str(dataset_dir), "--fold", str(fold), "--top-k", str(top_k),
                    "--n", str(n), "--split", "train", "--all-slices",
                    "--workers", str(workers), "--out-dir", root], check=True)

#
# resolve --morph-bank auto, reuse cached spec if present else run the survey once
#
def ensure_bank_spec(task, fold, dataset_dir, top_k, workers, root="results/explore", n=0):
    spec = _read_bank_spec(task, fold, root)
    if spec is None:
        _run_survey(task, fold, dataset_dir, top_k, workers, root, n)
        spec = _read_bank_spec(task, fold, root)
        if spec is None:
            raise RuntimeError(f"survey produced no spec for fold {fold}")
    print(f"trainable -> \"{spec}\"", flush=True)
    return spec

#
# build (or reuse) the augmented preprocessed dir holding `specs` as static channels, running
# augment_channels.py once; reuse only if the cached dir's manifest matches specs exactly (not
# just the count). `suffix` disambiguates the dir (per-fold for survey, spec-hash for manual)
#
def _ensure_static_dir(specs, suffix, perturb="none", strength=0.0, seed=0, fold=0):
    prep_dir = str(config.PREPROCESSED_DIR)
    # a perturbed dir gets its own name+cache: keyed by perturb+strength AND fold, because it only
    # holds that fold's TEST split (augment restricts to it), so it must not be shared across folds
    psuf = f"_{perturb}{strength:g}_f{fold}" if perturb != "none" else ""
    static_dir = prep_dir.rstrip("/") + f"_static_{suffix}{psuf}"
    manifest = os.path.join(static_dir, "filters.json")
    if os.path.exists(manifest):
        with open(manifest) as f:
            cached = json.load(f)
    else:
        cached = None
    if cached == specs:
        print(f"static dir exists (cached): {static_dir} ({len(specs)} filters)", flush=True)
    else:
        tag = f" perturb={perturb}{strength:g} fold={fold}(test)" if perturb != "none" else ""
        print(f"precomputing static channels: {specs}{tag} -> {static_dir}", flush=True)
        augment = os.path.join(config.PROJECT_ROOT, "datasets", "augment_channels.py")
        cmd = [sys.executable, augment, "--filters"] + specs + ["--src", prep_dir, "--out", static_dir]
        if perturb != "none":
            cmd += ["--perturb", perturb, "--perturb-strength", str(strength),
                    "--perturb-seed", str(seed), "--fold", str(fold)]
        subprocess.run(cmd, check=True)
    print(f"static -> {specs}  ({len(specs)} channels)", flush=True)
    return static_dir, len(specs)

#
# augmented dirs are keyed by a hash of the spec list, the filter channels are deterministic
# so any fold runs with the same specs, shares one dir and rebuilds are skipped
#
def _spec_suffix(specs):
    return "h" + hashlib.md5(",".join(specs).encode()).hexdigest()[:8]

#
# resolve static channels, read cached spec or run the full survey (per fold, since selection is
# fold dependent), then build/reuse the spec-hashed augmented dir, n_ch is the channel count
#
def ensure_static_channels(task, fold, dataset_dir, top_k, workers, root="results/explore", n=0):
    specs = _read_static_spec(task, fold, root)
    if specs is None:
        _run_survey(task, fold, dataset_dir, top_k, workers, root, n)
        specs = _read_static_spec(task, fold, root)
    if not specs:
        print("no static filters selected by survey", flush=True)
        return None, 0
    return _ensure_static_dir(specs, _spec_suffix(specs))

#
# resolve explicit --static-filters (bypass the survey): same spec-hashed dir, so it dedupes with
# the survey path whenever the specs coincide
#
def ensure_static_filters(specs):
    return _ensure_static_dir(specs, _spec_suffix(specs))

#
# build loaders
#
def build_loaders(args):
    with open(config.SPLITS_FILE, "rb") as f:
        splits = pickle.load(f)
    tr, vl, ts = (splits[args.fold]["train"], splits[args.fold]["val"], splits[args.fold]["test"])
    # data-efficiency sweep: keep only N training cases (val/test untouched). NESTED subsets across N
    # (shuffle once with a fixed seed, take the first N) so N=5 ⊂ N=10 ⊂ ...; the only variable that
    # moves between sweep points is training-set size, not which cases were drawn.
    n_train = getattr(args, "train_cases", 0) or 0
    if 0 < n_train < len(tr):
        order = list(tr)
        random.Random(args.seed).shuffle(order)
        tr = sorted(order[:n_train])
        print(f"data-efficiency: training on {n_train}/{len(splits[args.fold]['train'])} cases -> {tr}", flush=True)
    # --static-dir overrides to the augmented preprocessed dir, --static-channels sets the layout
    n_static = getattr(args, "static_channels", 0) or 0
    data_dir = getattr(args, "static_dir", None) or str(config.PREPROCESSED_DIR)
    # [image, filt_1, ..., filt_N, label], N = static_channels (0 for baseline)
    input_slice = tuple(range(1 + n_static))
    label_slice = 1 + n_static
    common = dict(target_size=args.patch_size, batch_size=args.batch_size, input_slice=input_slice,
                  label_slice=label_slice, num_processes=args.num_workers, fg_fraction=args.fg_fraction,
                  elastic=not args.no_elastic)   # only the train transforms deform; val/test have none
    cap = dict(num_batches=args.iters_per_epoch) if args.iters_per_epoch > 0 else {}
    train = None if args.test_only else NumpyDataSet(data_dir, keys=tr, **common, **cap)
    # val: full-slice like test, --val-cases caps to a fixed subset of volumes,
    # --val-batch packs full slices per forward pass to use the GPU
    val_keys = list(vl)
    if args.val_cases and 0 < args.val_cases < len(val_keys):
        val_keys = sorted(random.Random(args.seed).sample(val_keys, args.val_cases))
    val = None if args.test_only else NumpyDataSet(data_dir, keys=val_keys, mode="test", do_reshuffle=False,
                                                   **{**common, "batch_size": args.val_batch})
    # test: full-slice inference one at a time, all slices
    test = NumpyDataSet(data_dir, keys=ts, mode="test", do_reshuffle=False, **{**common, "batch_size": 1})
    in_channels = len(input_slice)
    return train, val, test, in_channels

#
# pre-norm biases: the bias of a conv whose output goes straight into an InstanceNorm (or a training-
# mode BatchNorm) is cancelled by the norm's mean subtraction, so its true gradient is exactly 0 and
# whatever is computed for it is rounding noise. Found at run time with hooks during one forward
# (the conv output object is the norm's input), so it works for any architecture.
#
class PreNormProbe:

    def __init__(self, model):
        self.outs, self.found, self.handles = {}, [], []
        for m in model.modules():
            if isinstance(m, torch.nn.Conv2d) and m.bias is not None:
                self.handles.append(m.register_forward_hook(self._conv_out))
            elif isinstance(m, (torch.nn.InstanceNorm2d, torch.nn.BatchNorm2d)):
                self.handles.append(m.register_forward_pre_hook(self._norm_in))

    def _conv_out(self, mod, inp, out):
        self.outs[id(out)] = (mod, out)            # keep `out` alive so its id cannot be reused

    def _norm_in(self, mod, inp):
        hit = self.outs.get(id(inp[0]))
        if hit is not None and hit[1] is inp[0] and all(hit[0].bias is not p for p in self.found):
            self.found.append(hit[0].bias)

    def close(self):
        for h in self.handles:
            h.remove()
        self.outs.clear()
        return self.found


#
# run epoch. grad_log (training only, --grad-log): a dict that collects, per optimizer step, the global
# gradient norm BEFORE clipping, the same norm without the pre-norm biases, and those biases' norm
# (rows under "rows"); the pre-norm biases are found on the first step. None: no extra work at all.
#
#
# gate_diag (training only, --gate-diag-every): a utilities.gate_train_diag.GateTrainDiag. On the steps it
# wants (counted from 1 in the epoch) it is armed for the forward only, disarmed in `finally` before the
# backward (a checkpoint recomputation never records), and reads the weight gradients after the backward,
# before clipping and the optimizer step. None: no extra work at all.
#
def run_epoch(model, loader, device, dice_loss, ce_loss, optimizer=None, morph_loss=None, grad_clip=5.0,
              grad_log=None, gate_diag=None):
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()
    losses = []
    amp = device.type == "cuda"   # bf16 autocast on CUDA
    ctx = torch.enable_grad() if train_mode else torch.no_grad()
    with ctx:
        for step, batch in enumerate(loader, 1):
            data = batch["data"][0].float().to(device, non_blocking=True)   # [b, c, H, W]
            labels = batch["seg"][0].long()  # augmented CPU masks [b, 1, H, W]
            target = labels.to(device, non_blocking=True)
            if train_mode:
                optimizer.zero_grad()
            probe = PreNormProbe(model) if (train_mode and grad_log is not None
                                            and grad_log.get("pre_norm") is None) else None
            diag_step = train_mode and gate_diag is not None and gate_diag.wants(step)
            if diag_step:
                gate_diag.arm(step, labels if config.TASK == "Task08_HepaticVessel" else None)
            try:
                with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext()):
                    pred = model(data)
                    pred_softmax = F.softmax(pred, dim=1)
                    loss = dice_loss(pred_softmax, target.squeeze()) + ce_loss(pred, target.squeeze())
                    if morph_loss is not None:
                        loss = loss + morph_loss(pred_softmax)
            finally:
                if diag_step:
                    gate_diag.disarm()
            if probe is not None:
                grad_log["pre_norm"] = probe.close()
            if train_mode:
                loss.backward()
                if diag_step:
                    gate_diag.after_backward()   # weight gradients before clipping and the optimizer step
                # clip grad norm so a foreground-sparse batch with a sharp Dice gradient can't
                # spike/diverge the epoch, tighter clip for sparse multi-class tasks
                if grad_log is not None:
                    # measured before clipping (clip_grad_norm_ rescales the grads in place)
                    bsq = sum((p.grad.float().pow(2).sum() for p in grad_log["pre_norm"] if p.grad is not None),
                              torch.zeros((), device=device))
                    total = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), grad_clip if grad_clip and grad_clip > 0 else float("inf"))
                    t, b = float(total), float(bsq) ** 0.5
                    grad_log["rows"].append((t, max(t * t - b * b, 0.0) ** 0.5, b))
                elif grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


def write_grad_log(grad_log, path, epoch, grad_clip):
    """Append this epoch's per-step gradient norms to the CSV at `path` and print a one-line summary."""
    rows, grad_log["rows"] = grad_log["rows"], []
    if not rows:
        return
    new = not os.path.exists(path)
    with open(path, "a") as f:
        if new:
            f.write("epoch,step,norm,norm_without_prenorm_bias,prenorm_bias_norm,clipped\n")
        for i, (t, wo, b) in enumerate(rows, 1):
            f.write(f"{epoch},{i},{t:.6g},{wo:.6g},{b:.6g},{int(bool(grad_clip) and grad_clip > 0 and t > grad_clip)}\n")
    def pct(v, q):
        s = sorted(v)
        return s[min(len(s) - 1, int(q * len(s)))]
    tot, wo, b = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
    clip = grad_clip if grad_clip and grad_clip > 0 else float("inf")
    print(f"  grad norm before clipping: median {pct(tot, .5):.3g}  p90 {pct(tot, .9):.3g}  max {max(tot):.3g}  "
          f"clipped {100 * sum(t > clip for t in tot) / len(tot):.0f}% of {len(tot)} steps (clip {grad_clip:g}) | "
          f"without the {len(grad_log['pre_norm'] or [])} pre-norm biases: median {pct(wo, .5):.3g}  "
          f"over the clip {100 * sum(x > clip for x in wo) / len(wo):.0f}% | pre-norm bias norm median {pct(b, .5):.3g}",
          flush=True)

#
# peak GPU memory since the last reset (CUDA only), as "allocated/reserved" in GB: allocated is what
# the tensors needed, reserved is what PyTorch's caching allocator held (closer to nvidia-smi, which
# also adds the ~0.5 GB CUDA context). Lets batch / val-batch choices be checked against the card.
#
def _vram(device):
    gb = 1024 ** 3
    return (f"{torch.cuda.max_memory_allocated(device) / gb:.2f}/"
            f"{torch.cuda.max_memory_reserved(device) / gb:.2f}GB")

#
# checkpoint save that survives a full (shared) disk: write a temp file and rename it over the old
# one, so a failed write never leaves a truncated checkpoint behind; while free space is below
# min_free_gb, or a write fails, wait and retry instead of crashing (the run keeps its GPU)
#
def _safe_save(obj, path, min_free_gb=1.0, poll=300):
    tmp = path + ".tmp"
    while True:
        free = shutil.disk_usage(os.path.dirname(path) or ".").free / 1024 ** 3
        if free >= min_free_gb:
            try:
                torch.save(obj, tmp)
                os.replace(tmp, path)
                return
            except (OSError, RuntimeError) as e:
                print(f"  !! saving {os.path.basename(path)} failed ({str(e).splitlines()[0][:120]})",
                      flush=True)
            with contextlib.suppress(OSError):
                os.remove(tmp)
        else:
            print(f"  !! only {free:.1f} GB free (< {min_free_gb:g}), not saving "
                  f"{os.path.basename(path)} yet", flush=True)
        print(f"  waiting {poll}s for disk space ({time.strftime('%F %T')})", flush=True)
        time.sleep(poll)

#
# validation on full slices: foreground Dice in two forms, from the same per-case tp/fp/fn counts
#   "global": tp/fp/fn pooled over all validation voxels, one Dice per class (large cases weigh more);
#             a class counts only if present in the reference somewhere in the validation set
#   "case":   one Dice per case and class, averaged over the cases with equal weight, as the test set's
#             mean Dice (evaluation/metrics.py dice: both empty -> NaN, skipped; prediction without a
#             reference -> 0); a class counts if at least one case has a Dice for it
# the foreground value is the mean over the counted classes (0 when none)
#
def val_dice_scores(model, loader, device, num_classes):
    model.eval()
    n_fg = max(num_classes - 1, 1)
    counts = defaultdict(lambda: torch.zeros(3, n_fg, dtype=torch.float64))   # case -> [tp, fp, fn] x class
    amp = device.type == "cuda"
    chunk = [0]         # GPU sub batch cap, 0 = whole loader-batch, drops after a CUDA OOM
    def _count(x, t, names):
        with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext()):
            pred_lab = model(x).argmax(1)                                    # [b, H, W]
        per_class = []
        for c in range(1, num_classes):
            p, tt = (pred_lab == c), (t == c)
            per_class.append(torch.stack([(p & tt).sum((1, 2)), (p & ~tt).sum((1, 2)),
                                          (~p & tt).sum((1, 2))]))           # [3, b]
        st = torch.stack(per_class, 1).cpu()                                 # [3, n_fg, b]
        for j, name in enumerate(names):
            counts[name] += st[:, :, j]
    with torch.no_grad():
        for batch in loader:
            data = batch["data"][0].float()                                 # [b, c, H, W] (cpu)
            target = batch["seg"][0][:, 0].long()                           # [b, H, W]
            names = [f[0] for f in batch["fnames"]]                         # case file of each slice
            b, i = data.shape[0], 0
            while i < b:                                                    # forward in OOM safe chunks
                step = min(chunk[0] or b, b - i)
                try:
                    _count(data[i:i + step].to(device, non_blocking=True),
                           target[i:i + step].to(device, non_blocking=True), names[i:i + step])
                    i += step
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower() or step == 1:
                        raise
                    torch.cuda.empty_cache()
                    chunk[0] = max(step // 2, 1)
                    print(f"CUDA OOM at chunk {step} -> retry at {chunk[0]}", flush=True)
    if not counts:
        return {"global": (0.0, [0.0] * n_fg), "case": (0.0, [0.0] * n_fg)}
    per_case = torch.stack(list(counts.values()))                           # [cases, 3, n_fg]
    # global: pooled counts
    tp, fp, fn = per_case.sum(0)
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)          # per-class global Dice
    present = (tp + fn) > 0                              # classes actually present in the val set
    g_mean = dice[present].mean().item() if present.any() else 0.0
    # case: per-case Dice, NaN where prediction and reference are both empty, then mean over cases
    tp, fp, fn = per_case[:, 0], per_case[:, 1], per_case[:, 2]              # [cases, n_fg]
    denom = 2 * tp + fp + fn
    case_dice = torch.where(denom > 0, 2 * tp / denom.clamp_min(1), torch.full_like(denom, float("nan")))
    c_dice = torch.nanmean(case_dice, 0)                 # per-class mean over cases (NaN: no case counts)
    counted = ~torch.isnan(c_dice)
    c_mean = c_dice[counted].mean().item() if counted.any() else 0.0
    return {"global": (g_mean, dice.tolist()), "case": (c_mean, c_dice.tolist())}


def run_val_dice(model, loader, device, num_classes, metric="global"):
    """(foreground Dice, per-class Dice) of the validation set; metric "global" or "case" (see above)."""
    return val_dice_scores(model, loader, device, num_classes)[metric]

#
# test-time intensity perturbation, applied to the raw-image channel (0) only so any morph/static
# front-end channels are recomputed from (or kept consistent with) the shifted image. eval-time
# stress test for robustness: gamma (strictly monotonic -> rank-based morphology near-equivariant),
# contrast (affine about the mean, monotonic), noise (additive gaussian, non-monotonic -> tests the
# opening/closing denoising path). strength s: gamma/contrast are multiplicative factors (1 = id),
# noise is a sigma in normalized (z-scored) units. seed keeps the noise draw reproducible.
#
def _perturb_image(data, kind, s, gen):
    if kind == "none" or s == 0:
        return data
    x = data.clone()
    img = x[:, :1]
    if kind == "gamma":
        mn = img.amin((2, 3), keepdim=True)
        mx = img.amax((2, 3), keepdim=True)
        u = ((img - mn) / (mx - mn + 1e-6)).clamp(0, 1)
        img = u.pow(s) * (mx - mn) + mn
    elif kind == "contrast":
        m = img.mean((2, 3), keepdim=True)
        img = (img - m) * s + m
    elif kind == "noise":
        img = img + torch.randn(img.shape, generator=gen).to(img.device) * s
    x[:, :1] = img
    return x

#
# voxel spacing (mm) and size of a case from the header of its raw NIfTI image (no voxel data read), in
# the axis order of the preprocessed array: medpy's (x, y, z) for LAYOUT=xyz, (z, y, x) for LAYOUT=axial.
# Neither layout resamples, and padding does not change the spacing. (None, None) if the image is missing.
#
def case_geometry(case):
    import SimpleITK as sitk
    for ext in (".nii.gz", ".nii"):
        path = config.IMAGES_DIR / f"{case}{ext}"
        if path.exists():
            reader = sitk.ImageFileReader()
            reader.SetFileName(str(path))
            reader.ReadImageInformation()
            spacing = tuple(float(s) for s in reader.GetSpacing()[:3])
            size = tuple(int(s) for s in reader.GetSize()[:3])
            return (spacing[::-1], size[::-1]) if config.LAYOUT == "axial" else (spacing, size)
    return None, None

#
# test phase
#
def evaluate_test(model, loader, device, json_path, num_workers=1, perturb="none", strength=0.0,
                  seed=0, advanced=True):
    model.eval()
    gen = torch.Generator().manual_seed(seed)   # cpu generator, device-agnostic reproducible noise
    # accumulate per-case pred/GT as uint8 (labels are small ints). Storing int64 preds + float
    # targets for the whole full-slice test set blew up CPU RAM and got the process OOM-killed.
    pred_dict, gt_dict = defaultdict(list), defaultdict(list)
    with torch.no_grad():
        for batch in loader:
            data = batch["data"][0].float().to(device)
            data = _perturb_image(data, perturb, strength, gen)              # eval-time robustness stress
            target = batch["seg"][0][:, 0].to(torch.uint8).numpy()           # [b, H, W]
            pred = model(data).argmax(1).to(torch.uint8).cpu().numpy()       # [b, H, W]
            for i, fname in enumerate(batch["fnames"]):
                pred_dict[fname[0]].append(pred[i])
                gt_dict[fname[0]].append(target[i])
    keys = list(pred_dict)
    pairs = [(np.stack(pred_dict[k]), np.stack(gt_dict[k])) for k in keys]   # each [Z, H, W]
    cases = [os.path.basename(k)[:-len(".npy")] for k in keys]
    # per-case voxel spacing for NSD 3mm and HD95 / ASSD in mm. The first array axis is never padded,
    # so its length must equal the header's; if any case has no matching header, none get mm metrics
    case_kwargs = []
    for case, (pred, _) in zip(cases, pairs):
        spacing, size = case_geometry(case)
        if spacing is None or size[0] != pred.shape[0]:
            print(f"  !! {case}: no matching raw NIfTI header (array {pred.shape}, header size {size}), "
                  f"so NSD and the mm distances are skipped", flush=True)
            case_kwargs = None
            break
        case_kwargs.append({"spacing_mm": spacing})
    # advanced=False drops the surface-distance metrics (HD95/ASSD, NSD and the mm ones) — the slow,
    # scipy-bound part — leaving Dice/precision/recall, all the robustness/data-efficiency curves need
    scores = aggregate_scores(pairs, evaluator=Evaluator, labels=LABELS,
        json_output_file=json_path, json_author="cv-project",
        json_task=config.TASK, num_workers=num_workers, advanced=advanced,
        case_names=cases, case_kwargs=case_kwargs,
    )
    return scores

#
# find files
#
def _run_name(path):
    base = os.path.basename(path)
    for suf in ("_scores.json", ".json"):
        if base.endswith(suf):
            return base[:-len(suf)]
    return base

#
# all per run artifacts live under results/<TASK>/ so runs for different MSD tasks
# don't collide in one flat folder, task_results_dir() is the write target
#
def task_results_dir():
    d = os.path.join(config.PROJECT_ROOT, "results", config.TASK)
    os.makedirs(d, exist_ok=True)
    return d

#
# read_results_dir() is the READ source and falls back to results/
#
def read_results_dir():
    d = os.path.join(config.PROJECT_ROOT, "results", config.TASK)
    return d if os.path.isdir(d) else os.path.join(config.PROJECT_ROOT, "results")

#
# segmentation metrics reported by fold_mean, compare
# Dice + ASSD are the MSD primaries, HD95 is a robust boundary metric
# Precision/Recall explain why Dice moves, Jaccard (monotone with Dice)
# and the background dominated rates (Accuracy/FPR/TNR/NPV) are omitted
# NSD 3mm and the "... mm" distances need each case's voxel spacing: runs tested before 2026-11-27 have
# only the voxel-unit ASSD / HD95, and the missing metrics are skipped
#
SCORE_METRICS = ("Dice", "Avg. Symmetric Surface Distance", "Hausdorff Distance 95",
                 "Precision", "Recall", "NSD 3mm", "Avg. Symmetric Surface Distance mm",
                 "Hausdorff Distance 95 mm")
#
# per run training-cost, convergence stats across folds
#
TRAIN_STATS = ("best_fg_dice", "best_epoch", "epochs_to_90pct_best", "sec_per_epoch",
               "params_total", "params_frontend")

#
# {mean, std, n} over the non-None values
#
def _mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}

#
# average each metric (and training stats) across all folds (<tag>_f<fold>_scores.json)
#
def fold_mean(tag):
    results_dir = read_results_dir()   # task subdir, or flat results/ as a fallback
    paths = sorted(glob.glob(os.path.join(results_dir, f"{tag}_f*_scores.json")))
    if not paths:
        raise SystemExit(f"no files match {tag}_f*_scores.json in {results_dir}")
    per_fold = []
    for p in paths:
        with open(p) as f:
            per_fold.append(json.load(f)["results"]["mean"])
    print(f"{tag}: mean +/- std over {len(paths)} folds "
          f"({', '.join(_run_name(p) for p in paths)})")
    agg = {}
    for label in per_fold[0]:
        agg[label] = {}
        for metric in SCORE_METRICS:
            ms = _mean_std([fold[label].get(metric) for fold in per_fold])
            if ms is None:
                continue
            agg[label][metric] = ms
            print(f"  label {label:>10} | {metric:<34} "
                  f"{ms['mean']:.4f} +/- {ms['std']:.4f}  (n={ms['n']})")
    # training cost, convergence summary, averaged over the same folds
    train_per_fold = []
    for p in paths:
        tpath = p.replace("_scores.json", "_train.json")
        if os.path.exists(tpath):
            with open(tpath) as f:
                train_per_fold.append(json.load(f))
    train_agg = {}
    if train_per_fold:
        print(f"  -- train stats ({len(train_per_fold)}/{len(paths)} folds) --")
        for stat in TRAIN_STATS:
            ms = _mean_std([t.get(stat) for t in train_per_fold])
            if ms is None:
                continue
            train_agg[stat] = ms
            print(f"  {stat:<32} {ms['mean']:.4f} +/- {ms['std']:.4f}  (n={ms['n']})")
    out = os.path.join(results_dir, f"{tag}_mean_scores.json")
    with open(out, "w") as f:
        json.dump({"tag": tag, "folds": paths, "mean": agg, "train": train_agg}, f, indent=2)
    print(f"written to {out}")
    return agg

#
# robustness curve: mean foreground <metric> vs perturbation strength, one line per model.
# reads the fold-mean files fold_mean() writes for each (model, kind, strength):
#   <model>_<kind><strength>_mean_scores.json   (+ the clean <model>_mean_scores.json as the
#   identity anchor: strength 1.0 for gamma/contrast, 0.0 for noise). error bars are the
#   across-fold std already stored in those files, averaged over the foreground labels.
#
def plot_perturb(kind, models, metric="Dice"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    results_dir = read_results_dir()

    def fg_metric(path):   # mean (and mean-of-per-label-std) of <metric> over foreground labels
        with open(path) as f:
            mean = json.load(f)["mean"]
        vals, stds = [], []
        for label, mets in mean.items():
            if str(label) == "0":            # skip background if present
                continue
            m = mets.get(metric)
            if isinstance(m, dict):
                vals.append(m["mean"]); stds.append(m.get("std", 0.0))
        if not vals:
            return None, None
        return float(np.mean(vals)), float(np.mean(stds))

    anchor = 1.0 if kind in ("gamma", "contrast") else 0.0   # identity strength for this kind
    plt.figure(figsize=(6, 4))
    for model in models:
        pts = []
        for p in glob.glob(os.path.join(results_dir, f"{model}_{kind}*_mean_scores.json")):
            tail = os.path.basename(p)[len(f"{model}_{kind}"):-len("_mean_scores.json")]
            try:
                s = float(tail)
            except ValueError:
                continue
            mv, sv = fg_metric(p)
            if mv is not None:
                pts.append((s, mv, sv))
        clean = os.path.join(results_dir, f"{model}_mean_scores.json")   # identity anchor
        if os.path.exists(clean) and not any(abs(s - anchor) < 1e-9 for s, _, _ in pts):
            mv, sv = fg_metric(clean)
            if mv is not None:
                pts.append((anchor, mv, sv))
        if not pts:
            print(f"no files match {model}_{kind}*_mean_scores.json in {results_dir}")
            continue
        pts.sort()
        xs, ys, es = zip(*pts)
        plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=model)
        print(f"{model}: " + "  ".join(f"{s:g}->{y:.4f}" for s, y, _ in pts))
    xlab = {"gamma": "gamma  (1 = identity)", "contrast": "contrast factor  (1 = identity)",
            "noise": "gaussian sigma  (0 = clean)"}[kind]
    plt.axvline(anchor, color="k", ls=":", lw=0.8, alpha=0.5)
    plt.xlabel(xlab); plt.ylabel(f"mean foreground {metric}")
    plt.title(f"{config.TASK}: {metric} vs {kind} perturbation")
    plt.legend(); plt.grid(alpha=0.3)
    out = os.path.join(results_dir, f"{kind}_robustness.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"written {out}")

#
# mean over foreground labels of a metric in a fold-mean file (+ mean of the per-label across-fold std)
#
def _fg_mean(path, metric):
    with open(path) as f:
        mean = json.load(f)["mean"]
    vals, stds = [], []
    for label, mets in mean.items():
        if str(label) == "0":            # skip background if present
            continue
        m = mets.get(metric)
        if isinstance(m, dict):
            vals.append(m["mean"]); stds.append(m.get("std", 0.0))
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.mean(stds))

#
# data-efficiency curve: mean foreground <metric> vs #training cases, one line per model. reads the
# fold-mean files written for each (model, N): <model>_n<N>_mean_scores.json, plus the full-data run
# <model>_mean_scores.json as the top anchor (placed at the full per-fold train size). log-x.
#
def plot_data_efficiency(models, metric="Dice"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    results_dir = read_results_dir()
    full_n = None                        # full per-fold train size (for the n0/full anchor + x pos)
    try:
        with open(config.SPLITS_FILE, "rb") as f:
            full_n = len(pickle.load(f)[0]["train"])
    except Exception:
        pass
    plt.figure(figsize=(6, 4))
    for model in models:
        pts = []
        for p in glob.glob(os.path.join(results_dir, f"{model}_n*_mean_scores.json")):
            tail = os.path.basename(p)[len(f"{model}_n"):-len("_mean_scores.json")]
            try:
                n = int(tail)
            except ValueError:
                continue                 # skip e.g. _n5_gamma0.5 (perturbed) files
            if n == 0:
                n = full_n or 0
            mv, sv = _fg_mean(p, metric)
            if mv is not None and n:
                pts.append((n, mv, sv))
        full = os.path.join(results_dir, f"{model}_mean_scores.json")   # full-data anchor
        if full_n and os.path.exists(full) and not any(n == full_n for n, _, _ in pts):
            mv, sv = _fg_mean(full, metric)
            if mv is not None:
                pts.append((full_n, mv, sv))
        if not pts:
            print(f"no files match {model}_n*_mean_scores.json in {results_dir}")
            continue
        pts.sort()
        xs, ys, es = zip(*pts)
        plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=model)
        print(f"{model}: " + "  ".join(f"N={n}->{y:.4f}" for n, y, _ in pts))
    plt.xscale("log")
    plt.xlabel("training cases (log scale)"); plt.ylabel(f"mean foreground {metric}")
    plt.title(f"{config.TASK}: data efficiency ({metric} vs training-set size)")
    plt.legend(); plt.grid(alpha=0.3, which="both")
    out = os.path.join(results_dir, "data_efficiency.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"written {out}")

#
# per label metric deltas (and training stat deltas) of each run vs the baseline
#
def compare_runs(paths):
    if len(paths) < 2:
        raise SystemExit("--compare needs at least two JSON files")
    baseline, others = paths[0], paths[1:]

    # path as given, else results/<TASK>/ (or results/)
    def resolve(p):
        if os.path.exists(p):
            return p
        alt = os.path.join(read_results_dir(), p)
        return alt if os.path.exists(alt) else p

    # {label: {metric: float}} accepting per-fold or fold-mean files
    def load_mean(p):
        with open(resolve(p)) as f:
            d = json.load(f)
        kind = "fold-mean" if "mean" in d else "per-fold"
        raw = d["mean"] if kind == "fold-mean" else d["results"]["mean"]
        # fold-mean files nest {"mean", "std", "n"}; flatten to the mean
        flat = {label: {m: (v["mean"] if isinstance(v, dict) else v) for m, v in metrics.items()}
                for label, metrics in raw.items()}
        return kind, flat

    # {stat: float} training summary, fold-mean files carry a train block,
    # per-fold files have a sibling <run>_train.json
    def load_train(p):
        path = resolve(p)
        with open(path) as f:
            d = json.load(f)
        if "train" in d:   # fold-mean: {stat: {mean, std, n}}
            return {k: (v["mean"] if isinstance(v, dict) else v) for k, v in d["train"].items()}
        tpath = path.replace("_scores.json", "_train.json")   # per-fold sibling
        if tpath != path and os.path.exists(tpath):
            with open(tpath) as f:
                return json.load(f)
        return {}

    kinds = {p: load_mean(p)[0] for p in paths}
    if len(set(kinds.values())) > 1:
        print("Warning, mixing per-fold and fold-mean files in one compare")
        for p, k in kinds.items():
            print(f"  {k:<10} {_run_name(p)}")
    base = load_mean(baseline)[1]
    base_train = load_train(baseline)
    bname = _run_name(baseline)
    print(f"baseline : {bname}")
    for other in others:
        o = load_mean(other)[1]
        oname = _run_name(other)
        print(f"\n{oname} vs {bname} (mean over test set)")
        for label in base:
            for metric in SCORE_METRICS:
                bv, ov = base[label].get(metric), o[label].get(metric)
                if bv is None or ov is None:
                    continue
                print(f"  label {label:>10} | {metric:<34} "
                      f"{bv:.4f} -> {ov:.4f}   delta={ov - bv:+.4f}")
        # training cost, convergence deltas (needs a train summary on both sides)
        o_train = load_train(other)
        if base_train and o_train:
            print("-- train --")
            for stat in TRAIN_STATS:
                bv, ov = base_train.get(stat), o_train.get(stat)
                if bv is None or ov is None:
                    continue
                print(f"  {stat:<32} {bv:>15.4f} -> {ov:>15.4f}   delta={ov - bv:+.4f}")

#
# main
#
def main():
    p = argparse.ArgumentParser()
    # id
    p.add_argument("--tag")
    # modes
    p.add_argument("--morph-loss", action="store_true")
    p.add_argument("--morph-bank", metavar="SPEC")
    p.add_argument("--conv-control", action="store_true")
    p.add_argument("--morph-unet",
                   choices=["none", "heavy", "balanced", "bottleneck", "deep",
                            "full", "full_l1", "full_l2"],
                   help="which stages become morphological (STAGE_CONFIGS in networks/morph_unet.py); "
                        "none = all-conv backbone, the ablation control")
    p.add_argument("--morph-attn", action="store_true")     # gate the skips with soft top/bottom-hat
    p.add_argument("--morph-attn-warm", type=float, default=0.0,
                   help="warm-start the morph-attention gate: 0 = identity (plain skip), "
                        "0.5 = morphology at half strength from step 0")
    p.add_argument("--morph-attn-k", type=int, nargs="+", default=[3], metavar="K",
                   help="SE size of the top-hat/bottom-hat gates (odd): one value for all four skips, "
                        "or four for att1..att4 (enc1..enc4), e.g. 7 7 3 3. Independent of --morph-k")
    p.add_argument("--morph-attn-pad", choices=["neutral", "zero"], default="neutral",
                   help="border handling of the gate morphology: 'neutral' = -inf/+inf (the max/min "
                        "identity) with a log-mean-exp, no border rim; 'zero' = the original zero "
                        "padding, needed to reproduce or re-evaluate the earlier unet_morphattn* runs")
    p.add_argument("--morph-attn-src", choices=["self", "cross", "ctx", "ctx_lin"], default="self",
                   help="what drives the gate: 'self' = the top-/bottom-hats of the skip, 'cross' = the hats of "
                        "the upsampled decoder feature, 'ctx' = the hats of the skip and the decoder feature g "
                        "mixed in one hidden 1x1 layer of width C, 2*sigmoid(psi(relu(W_h[TH;BH] + W_g g + b))) "
                        "(Attention U-Net style, identity init through a zero psi), 'ctx_lin' = the same inputs "
                        "without the hidden layer, 2*sigmoid(W_h[TH;BH] + W_g g + b), i.e. the self gate plus a "
                        "zero-initialised decoder term. The gate always multiplies the skip. 'cross', 'ctx' and "
                        "'ctx_lin' require --morph-attn-warm 0; 'ctx' and 'ctx_lin' also --morph-attn and "
                        "--morph-unet")
    p.add_argument("--morph-attn-reflect", choices=["on", "off"], default="on",
                   help="'on' = dilation uses the reflected SE (the adjoint of the erosion), so the hats "
                        "come from true openings/closings; 'off' = the original code, needed to "
                        "reproduce or re-evaluate the earlier unet_morphattn* runs")
    p.add_argument("--lin-attn", action="store_true")      # plain-conv U-Net, linear-attention skips
    p.add_argument("--lin-attn-heads", type=int, default=4)
    p.add_argument("--lin-attn-gamma-init", type=float, default=0.0)   # ReZero skip gate init
    p.add_argument("--lin-attn-src", choices=["cross", "self"], default="cross",
                   help="query of the linear skip attention: 'cross' = the upsampled decoder feature, "
                        "'self' = the skip itself (keys/values are always the skip)")
    # morph parameters
    p.add_argument("--morph-k", type=int, default=5)
    p.add_argument("--morph-k-max", type=int, default=11)
    p.add_argument("--morph-beta", type=float, default=10.0)
    p.add_argument("--morph-beta-final", type=float, default=30.0)
    p.add_argument("--morph-impl", choices=["fast", "paper", "convsep", "convmpm"], default="fast",
                   help="'fast' = depthwise morph + 1x1; 'paper' = strict channel-mixing max-plus; "
                        "'convsep' = plain-conv twin of 'fast' (matched params, no morphology) -- "
                        "the architecture-matched control; 'convmpm' = convsep but the 1x1 channel "
                        "mixer is a max-plus/min-plus neuron -- morphology placed where channel "
                        "sparsity/pruning happens")
    p.add_argument("--fs", type=int, default=64,
                   help="base feature width; channels are fs, 2fs, 4fs, 8fs, 16fs across levels. "
                        "fs=13 is ~1/5 width, a much cheaper model")
    # NOTE: the conv stem is opt-IN here, unlike the kasimatis branch where it defaults on. Keeping it
    # off by default is what makes the existing mpm_* results in results/results.md reproducible.
    p.add_argument("--morph-conv-stem", action="store_true")
    p.add_argument("--morph-half", action="store_true")      # HybridUnit stages: half morph, half conv
    p.add_argument("--morph-tie-mirror", action="store_true")   # enc<->dec mirror stages share SE init
    p.add_argument("--morph-no-checkpoint", action="store_true")   # more VRAM, identical maths
    p.add_argument("--morph-relu", action="store_true")      # plain ReLU (TropNNC pruning theory)
    p.add_argument("--morph-dropout", type=float, default=0.0)   # Dropout2d on every stage output
    p.add_argument("--survey-top-k", type=int, default=5)
    p.add_argument("--survey-n", type=int, default=25)
    p.add_argument("--survey-workers", type=int, default=min(os.cpu_count() or 1, 16))
    p.add_argument("--freeze-se", action="store_true")
    # training parameters
    p.add_argument("--epochs", type=int, default=config.HP["epochs"])
    p.add_argument("--patience", type=int, default=config.HP["patience"])
    # checkpoint saves wait (instead of failing) while the results disk has less free space than this
    p.add_argument("--min-free-gb", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=config.HP["batch_size"])
    p.add_argument("--patch-size", type=int, default=config.HP["patch_size"])
    p.add_argument("--num-workers", type=int, default=min(os.cpu_count() or 1, 16))
    p.add_argument("--lr", type=float, default=config.HP["lr"])
    p.add_argument("--iters-per-epoch", type=int, default=config.HP["iters_per_epoch"])
    p.add_argument("--val-cases", type=int, default=config.HP["val_cases"])
    p.add_argument("--val-every", type=int, default=3)
    p.add_argument("--val-batch", type=int, default=config.HP["val_batch"])
    # checkpoint selection, LR plateau and early stopping use this validation Dice: "global" pools all
    # validation voxels (the default, all runs before 2026-11-29), "case" weighs every case equally, as
    # the test set's mean Dice. Both are computed and logged; a resume must keep the run's choice
    p.add_argument("--val-metric", choices=("global", "case"), default="global")
    p.add_argument("--fg-fraction", type=float, default=config.HP["fg_fraction"])
    # training augmentation without the elastic deformation (nnU-Net has it off); the grid script adds "_ne"
    p.add_argument("--no-elastic", action="store_true")
    p.add_argument("--grad-clip", type=float, default=config.HP["grad_clip"])
    p.add_argument("--se-lr-mult", type=float, default=10.0)
    # static input channels
    p.add_argument("--static-dir", default=None)
    p.add_argument("--static-channels", type=int, default=0)
    p.add_argument("--static-auto", action="store_true")
    p.add_argument("--static-filters", nargs="+", metavar="SPEC")
    # other
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--train-cases", type=int, default=0)   # 0 = full split; N>0 = data-efficiency point
    p.add_argument("--resume", action="store_true")
    p.add_argument("--finetune-from", metavar="CKPT",
                   help="warm-start the model weights from this checkpoint (a _best.pth state-dict or "
                        "a _last.pth full-state), then train fresh (new optimizer/scheduler at --lr). "
                        "Use with --morph-relu to fine-tune a LeakyReLU model into a ReLU one cheaply")
    p.add_argument("--test-only", action="store_true")
    # eval-time robustness stress (reuses trained weights, no retraining): perturb the input image
    # then re-score. scores are written under a perturb-suffixed tag so the clean run isn't clobbered
    p.add_argument("--test-perturb", choices=["none", "gamma", "contrast", "noise"], default="none")
    p.add_argument("--perturb-strength", type=float, default=0.0)
    p.add_argument("--fast-eval", action="store_true")   # Dice-only test (skip slow HD95/ASSD)
    # diagnostics: per-step gradient norm before clipping (CSV + a summary line per epoch), and stopping
    # after training without the test-set evaluation; neither changes the training itself
    p.add_argument("--grad-log", metavar="CSV", default=None)
    # training diagnostics of the ctx / ctx_lin gates (utilities/gate_train_diag.py): sampled positions of a few
    # steps per epoch, no extra forward/backward, nothing that reaches the output, the RNGs or the checkpoint selection
    p.add_argument("--gate-diag-every", type=int, default=0, metavar="N",
                   help="record ctx / ctx_lin gate diagnostics before the first update (CSV epoch 0) and at steps "
                        "N, 2N, ... of each training epoch. One row per epoch and level in "
                        "results/<task>/<stem>_gate_diag.csv. 0 = off (default)")
    p.add_argument("--gate-diag-pixels", type=int, default=256, metavar="P",
                   help="positions per image and level (default 256). Task08 reserves a quarter each for "
                        "Vessel and Tumour. Global metrics use only uniform draws. All positions if P >= H*W")
    p.add_argument("--skip-test", action="store_true")
    p.add_argument("--skip-existing", action="store_true")   # skip a point whose scores json already exists
    p.add_argument("--keep-static", action="store_true")   # keep the perturbed static dir (default: delete after eval)
    p.add_argument("--fold-mean", metavar="TAG")
    p.add_argument("--compare", nargs="+", metavar="JSON")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.fold_mean:
        fold_mean(args.fold_mean)
        return
    if args.compare:
        compare_runs(args.compare)
        return
    if not args.tag:
        p.error("--tag is required")
    # the data layout (env LAYOUT, config.py) must show in the tag, so a run on axial slices can never
    # resume from, overwrite or be tested with a checkpoint of the original (x, y, z) pipeline, or back
    if (config.LAYOUT == "axial") != bool(re.search(r"_ax(?![a-z])", args.tag)):
        p.error(f"LAYOUT={config.LAYOUT} with --tag {args.tag!r}: runs on the axial data (LAYOUT=axial) "
                f"need '_ax' in the tag, runs on the original layout must not have it")
    if len(args.morph_attn_k) not in (1, 4) or any(k < 1 or k % 2 == 0 for k in args.morph_attn_k):
        p.error("--morph-attn-k takes one or four odd sizes (e.g. 3, or 7 7 3 3)")
    if args.morph_attn and args.morph_attn_src == "cross" and args.morph_attn_warm > 0:
        p.error("--morph-attn-src cross cannot be combined with --morph-attn-warm > 0: the warm init "
                "pairs hat channel c with skip channel c, which is meaningless when the hats come from "
                "the decoder. Use the default identity init (--morph-attn-warm 0)")
    # ctx / ctx_lin: refused unless it really builds the morph-attention net with those gates (checked before any data)
    src = args.morph_attn_src
    if src in ("ctx", "ctx_lin"):
        if not args.morph_attn:
            p.error(f"--morph-attn-src {src} needs --morph-attn (without it no gate is built)")
        if args.morph_unet is None:
            p.error(f"--morph-attn-src {src} needs --morph-unet (e.g. --morph-unet none): without it the plain "
                    "U-Net is built and the gates are ignored")
        if args.lin_attn:
            p.error(f"--morph-attn-src {src} cannot be combined with --lin-attn, which builds the linear-attention "
                    "net instead")
        if args.morph_attn_warm != 0:
            p.error(f"--morph-attn-src {src} has no warm start (its identity init comes from a zero "
                    f"{'psi' if src == 'ctx' else 'conv'}); use --morph-attn-warm 0")
    if args.gate_diag_every < 0:
        p.error(f"--gate-diag-every must be >= 0 (0 = off), got {args.gate_diag_every}")
    if args.gate_diag_pixels <= 0:
        p.error(f"--gate-diag-pixels must be > 0, got {args.gate_diag_pixels}")
    if args.gate_diag_every > 0 and not (args.morph_attn and src in ("ctx", "ctx_lin")):
        p.error("--gate-diag-every records the training diagnostics of the ctx / ctx_lin gates; it needs "
                "--morph-attn --morph-attn-src ctx (or ctx_lin)")
    # ReLU runs write to a *_relu tag so the LeakyReLU checkpoints/scores are never overwritten
    if args.morph_relu and not args.tag.endswith("_relu"):
        args.tag += "_relu"
        print(f"[--morph-relu] output tag -> {args.tag}")

    # --skip-existing: if this exact point's scores json already exists, skip the whole run (no model
    # build / augment / inference) and just refresh the plot so the curve stays complete. lets an
    # interrupted sweep resume without recomputing done points.
    if args.skip_existing:
        rt = f"{args.tag}_n{args.train_cases}" if args.train_cases and args.train_cases > 0 else args.tag
        st = rt if args.test_perturb == "none" else f"{rt}_{args.test_perturb}{args.perturb_strength:g}"
        jp = os.path.join(config.PROJECT_ROOT, "results", config.TASK, f"{st}_f{args.fold}_scores.json")
        if os.path.exists(jp):
            print(f"[{st}_f{args.fold}] scores exist, skipping (--skip-existing): {jp}", flush=True)
            if args.test_perturb != "none":
                try:
                    fold_mean(st)
                    plot_perturb(args.test_perturb,
                                 sorted({"baseline", "convctrl", "morphbank", "staticbank", args.tag}), "Dice")
                except Exception as e:
                    print(f"[viz] plot skipped: {e}", flush=True)
            return

    set_seed(args.seed)
    device = pick_device()
    if device.type == "cuda":
        # let Ada use TF32 matmuls and autotune convs
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    # resolve auto specs before build_loaders
    # the two auto modes are independent and compose:
    # --morph-bank auto : survey -> top-k trainable -> morphological blocks
    # --static-auto     : survey -> top-k static    -> extra input channels
    #   both flags      : trainable blocks and static channels combined
    if args.morph_bank == "auto":
        args.morph_bank = ensure_bank_spec(config.TASK, args.fold, config.DATA_DIR,
                                           args.survey_top_k, args.survey_workers, n=args.survey_n)
    # --static-filters : explicit specs -> extra input channels (takes priority over --static-auto)
    if args.static_filters and not args.static_dir and args.static_channels == 0:
        args.static_dir, args.static_channels = ensure_static_filters(args.static_filters)
    if args.static_auto and not args.static_dir and args.static_channels == 0:
        if args.test_perturb != "none":
            # test-only perturbed eval: the clean full augmented dir is never used, so DON'T build it
            # (484 cases of slow dome filters) -- just resolve the survey specs; the perturb block
            # below builds only this fold's perturbed TEST split.
            specs = _read_static_spec(config.TASK, args.fold)
            if specs is None:
                _run_survey(config.TASK, args.fold, config.DATA_DIR,
                            args.survey_top_k, args.survey_workers, "results/explore", args.survey_n)
                specs = _read_static_spec(config.TASK, args.fold)
            if specs:
                args.static_channels = len(specs)   # static_dir stays unset; set by perturb block
        else:
            sdir, n = ensure_static_channels(config.TASK, args.fold, config.DATA_DIR,
                                             args.survey_top_k, args.survey_workers, n=args.survey_n)
            if n > 0:
                args.static_dir = sdir
                args.static_channels = n

    # static channels + --test-perturb (staticbank robustness): rebuild channels on the PERTURBED
    # image (recompute -> no clean-channel leak), restricted to this fold's test split. specs come
    # from an explicit --static-dir manifest if present, else the survey (--static-auto/--static-filters).
    perturb_baked = False
    if args.test_perturb != "none" and (getattr(args, "static_channels", 0) or 0) > 0:
        manifest = os.path.join(args.static_dir, "filters.json") if args.static_dir else None
        if manifest and os.path.exists(manifest):
            specs = json.load(open(manifest))
        else:
            specs = _read_static_spec(config.TASK, args.fold) or args.static_filters
        if not specs:
            p.error("--test-perturb with static channels: could not resolve filter specs")
        args.static_dir, args.static_channels = _ensure_static_dir(
            specs, _spec_suffix(specs), perturb=args.test_perturb, strength=args.perturb_strength,
            seed=args.seed, fold=args.fold)
        perturb_baked = True
        print("static robustness: perturbation baked into channels (no in-loop perturb)", flush=True)

    train_loader, val_loader, test_loader, in_channels = build_loaders(args)

    if args.lin_attn:
        # plain-conv U-Net with LINEAR cross-attention gates on the skips, the linear counterpart
        # to the morphological attention net. No morphology, so the SE/beta/impl flags don't apply
        model = LinAttnUNet(num_classes=config.NUM_CLASSES, in_channels=in_channels,
                            conv_stem=args.morph_conv_stem, heads=args.lin_attn_heads,
                            gamma_init=args.lin_attn_gamma_init, source=args.lin_attn_src,
                            act="relu" if args.morph_relu else "leaky").to(device)
    elif args.morph_unet:
        # morphological-separable U-Net, conv stages replaced by depthwise soft morphology
        # and 1x1 projection, per the chosen config, its SEs end in ".se", so they pick up the
        # boosted SE lr and --freeze-se just like the bank, residual variants. --morph-attn swaps
        # in the gated-skip variant; --morph-impl convsep swaps the morphology for matched convs
        Net = MorphAttentionUNet if args.morph_attn else MorphUNet
        net_kwargs = dict(num_classes=config.NUM_CLASSES, in_channels=in_channels, fs=args.fs,
                          k=args.morph_k, beta=args.morph_beta, config=args.morph_unet,
                          half_morph=args.morph_half, tie_mirror=args.morph_tie_mirror,
                          conv_stem=args.morph_conv_stem,
                          checkpoint=not args.morph_no_checkpoint, impl=args.morph_impl,
                          act="relu" if args.morph_relu else "leaky",
                          dropout=args.morph_dropout)
        if args.morph_attn:                                  # attn_* only exist on the attention net
            net_kwargs["attn_warm"] = args.morph_attn_warm
            ak = args.morph_attn_k
            net_kwargs["attn_k"] = ak[0] if len(ak) == 1 else tuple(ak)
            net_kwargs["attn_pad"] = args.morph_attn_pad
            net_kwargs["attn_reflect"] = args.morph_attn_reflect == "on"
            net_kwargs["attn_src"] = args.morph_attn_src
        model = Net(**net_kwargs).to(device)
    elif args.morph_bank:
        # trainable morph bank spanning the full library (exact / reconstruction / vdome-
        # surrogate ops); one extra input channel per spec token. --conv-control swaps the
        # bank for a parameter-matched learned conv front-end.
        specs = [s for s in args.morph_bank.split(",") if s]
        n_extra = len(specs)
        base = UNet(num_classes=config.NUM_CLASSES, in_channels=in_channels + n_extra)
        if args.conv_control:
            model = ConvBankUNet(base, n_extra=n_extra, k=args.morph_k_max, in_channels=in_channels).to(device)
        else:
            model = MorphBankUNet(base, specs, k=args.morph_k_max, beta=args.morph_beta).to(device)
    else:
        model = UNet(num_classes=config.NUM_CLASSES, in_channels=in_channels).to(device)

    if args.freeze_se:                      # static, SE is fixed
        for n, p in model.named_parameters():
            if n.endswith(".se"):
                p.requires_grad_(False)

    # warm start from an arbitrary checkpoint, then train fresh (--resume continues a run instead)
    if args.finetune_from and not args.resume:
        if not os.path.exists(args.finetune_from):
            raise SystemExit(f"--finetune-from: no such file {args.finetune_from}")
        ck = torch.load(args.finetune_from, map_location=device)
        if isinstance(ck, dict) and "model" in ck:      # a full-state _last.pth
            ck = ck["model"]
        missing, unexpected = model.load_state_dict(ck, strict=False)
        if missing or unexpected:
            print(f"  [finetune] WARNING partial load: {len(missing)} missing, "
                  f"{len(unexpected)} unexpected params")
        print(f"warm-started weights from {args.finetune_from} "
              f"(fresh optimizer/scheduler @ lr={args.lr:g})")

    # <tag>_f<fold>_{best.pth,last.pth,scores.json}; a data-efficiency point trains its own model,
    # so fold N into the tag (run_tag) to keep its checkpoint/scores separate from the full-data run
    run_tag = f"{args.tag}_n{args.train_cases}" if args.train_cases and args.train_cases > 0 else args.tag
    stem = f"{run_tag}_f{args.fold}"
    if args.lin_attn:
        mode = (f"lin-attn(heads={args.lin_attn_heads},stem={args.morph_conv_stem},"
                f"gamma0={args.lin_attn_gamma_init:g},src={args.lin_attn_src})")
    elif args.morph_unet:
        # record every switch that changes the model, two runs sharing a tag but differing in
        # impl/stem are different models and the banner is what tells them apart in the logs
        extra = "".join(f",{t}" for t, on in
                        [("attn", args.morph_attn), ("half", args.morph_half),
                         ("tie", args.morph_tie_mirror), ("stem", args.morph_conv_stem),
                         ("relu", args.morph_relu),
                         (f"drop={args.morph_dropout:g}", args.morph_dropout > 0),
                         (f"warm={args.morph_attn_warm:g}", args.morph_attn and args.morph_attn_warm > 0),
                         (f"attn_k={'/'.join(map(str, args.morph_attn_k))}", args.morph_attn),
                         (f"attn_pad={args.morph_attn_pad}", args.morph_attn),
                         (f"src={args.morph_attn_src}", args.morph_attn),
                         ("F=C", args.morph_attn and args.morph_attn_src == "ctx"),   # hidden width of ctx
                         ("attn_reflect=off", args.morph_attn and args.morph_attn_reflect == "off"),
                         (f"fs={args.fs}", args.fs != 64),
                         (f"impl={args.morph_impl}", args.morph_impl != "fast")] if on)
        mode = f"morph-unet({args.morph_unet},k={args.morph_k},beta={args.morph_beta}{extra})"
    elif args.morph_bank:
        kind = "conv-control" if args.conv_control else "morph-bank"
        mode = f"{kind}([{args.morph_bank}],beta={args.morph_beta})"
    else:
        mode = "baseline"
    loss_desc = "dice+ce" + ("+morph" if args.morph_loss else "")
    epoch_len = args.iters_per_epoch if args.iters_per_epoch > 0 else len(train_loader)
    static_info = f" static_ch={args.static_channels} static_dir={args.static_dir}" if args.static_channels else ""
    print(f"[{stem}] device={device} mode={mode} loss={loss_desc} seed={args.seed} "
          f"fold={args.fold} layout={config.LAYOUT} loader_in_ch={in_channels} patch={args.patch_size} "
          f"batch={args.batch_size} val_batch={args.val_batch} "
          f"iters/epoch={epoch_len} max-epochs={args.epochs} (<= {epoch_len * args.epochs} updates) "
          f"fg={args.fg_fraction} grad_clip={args.grad_clip:g}{static_info}")

    # foreground only Dice, background is most of pixels and its Dice is almost constant
    # so including it dilutes the gradient on the sparse target, CE still sees all classes
    dice_loss = SoftDiceLoss(batch_dice=True, do_bg=False)
    ce_loss = torch.nn.CrossEntropyLoss()
    morph_loss = MorphConsistencyLoss().to(device) if args.morph_loss else None
    # give the morphological SE weights their own (higher) lr,
    # few, geometrically important params with sparse gradients, so a larger step helps them move
    # frozen SEs are requires_grad=False, excluded from the optimiser
    # SE tensors across all block types get the boosted lr (bank .se, ASF .ses.N,
    # recon .se_erode, vdome .gran_ses.N); scalar raw_h keeps the base lr
    def _is_morph_se(name):
        return (name.endswith(".se") or ".ses." in name
                or ".se_erode" in name or ".gran_ses." in name)
    se_named = [(n, p) for n, p in model.named_parameters() if _is_morph_se(n) and p.requires_grad]
    if se_named:
        se_ids = {id(p) for _, p in se_named}
        other = [p for p in model.parameters() if p.requires_grad and id(p) not in se_ids]
        optimizer = optim.Adam([{"params": other, "lr": args.lr},
                                {"params": [p for _, p in se_named], "lr": args.lr * args.se_lr_mult}])
        print(f"  SE param group: {len(se_named)} block(s) @ lr={args.lr * args.se_lr_mult:g} "
              f"(x{args.se_lr_mult:g}); rest @ lr={args.lr:g}")
    else:
        optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, "min", factor=0.5, patience=6)

    results_dir = task_results_dir()
    best_path = os.path.join(results_dir, f"{stem}_best.pth")
    last_path = os.path.join(results_dir, f"{stem}_last.pth")
    if not args.test_only:
        # selection metric is foreground Dice (--val-metric), best_dice tracks the best so far
        start_epoch, best_dice, best_epoch = 1, -1.0, 0
        t0, val_curve = time.time(), []   # wall-clock + (epoch, fg_dice) learning curve for summary
        other_metric = "case" if args.val_metric == "global" else "global"
        other_curve = []                  # (epoch, fg_dice) of the metric not used for selection
        resumed = False
        # resume from the full-state last.pth (model + optim + scheduler + counters)
        if args.resume and os.path.exists(last_path):
            ck = torch.load(last_path, map_location=device)
            if isinstance(ck, dict) and "model" in ck:
                ck_metric = ck.get("val_metric", "global")   # checkpoints before 2026-11-29: global
                if ck_metric != args.val_metric:
                    sys.exit(f"!! {last_path} was trained with --val-metric {ck_metric}; resuming it with "
                             f"--val-metric {args.val_metric} would compare Dice values of two kinds")
                model.load_state_dict(ck["model"])
                optimizer.load_state_dict(ck["optimizer"])
                scheduler.load_state_dict(ck["scheduler"])
                start_epoch = ck["epoch"] + 1
                best_dice, best_epoch = ck["best_val"], ck.get("best_epoch", 0)
                val_curve = ck.get("val_curve", [])   # restore learning curve
                other_curve = ck.get(f"val_curve_{other_metric}", [])
                resumed = True
                print(f"resumed from epoch {ck['epoch']} (best fg-Dice={best_dice:.4f} @ ep {best_epoch}, "
                      f"{start_epoch - 1 - best_epoch}/{args.patience} epochs stale)")
        # loader workers seeded from the run seed and the start epoch: arms with the same seed get the
        # same batches, and a resumed run draws new batches instead of replaying its first epochs
        train_loader.set_worker_seed((args.seed, start_epoch))
        print(f"  loader workers seeded from (seed {args.seed}, start epoch {start_epoch})")
        se_prev = {n: p.detach().clone() for n, p in se_named}   # to log how much the SEs move
        # geometric beta anneal (soft -> sharper morphology), on by default (--morph-beta-final),
        # only for models exposing set_beta (bank and residual, baseline and conv control have none),
        # and skipped for a frozen SE or when the target equals the start
        anneal_beta = (args.morph_beta_final is not None
                       and args.morph_beta_final != args.morph_beta
                       and hasattr(model, "set_beta") and not args.freeze_se)
        cur_beta = args.morph_beta
        if anneal_beta:
            print(f"  beta anneal: {args.morph_beta:g} -> {args.morph_beta_final:g} "
                  f"(geometric over {args.epochs} epochs)")
        grad_log = {"rows": [], "pre_norm": None} if args.grad_log else None
        if grad_log is not None:
            print(f"  logging the gradient norm before clipping, every step -> {args.grad_log}")
        gate_diag = None
        if args.gate_diag_every > 0:
            from utilities.gate_train_diag import GateTrainDiag
            diag_path = os.path.join(results_dir, f"{stem}_gate_diag.csv")
            gate_diag = GateTrainDiag(model, every=args.gate_diag_every, pixels=args.gate_diag_pixels,
                                      seed=args.seed, fold=args.fold, csv_path=diag_path)
            print(f"  gate diagnostics (src={args.morph_attn_src}{', F=C' if args.morph_attn_src == 'ctx' else ''}): "
                  f"every {args.gate_diag_every} training steps, "
                  f"{args.gate_diag_pixels} positions per image and level, levels {','.join(gate_diag.levels)} "
                  f"-> {diag_path}")
            gate_diag.prepare_csv(resumed=resumed, start_epoch=start_epoch)
        # A job can be interrupted between the final checkpoint and test scoring.
        completed = start_epoch - 1
        stopped = resumed and args.patience and completed - best_epoch >= args.patience
        final_epoch = completed if stopped else args.epochs
        if resumed and completed >= final_epoch:
            print(f"  training already finished at epoch {completed}, reusing the checkpoint")
        epoch = completed
        for epoch in range(start_epoch, final_epoch + 1):
            if anneal_beta:
                frac = (epoch - 1) / max(args.epochs - 1, 1)
                cur_beta = args.morph_beta * (args.morph_beta_final / args.morph_beta) ** frac
                model.set_beta(cur_beta)
            cuda = device.type == "cuda"
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            if gate_diag is not None:
                gate_diag.begin_epoch(epoch)
            tr = run_epoch(model, train_loader, device, dice_loss, ce_loss, optimizer, morph_loss,
                           grad_clip=args.grad_clip, grad_log=grad_log, gate_diag=gate_diag)
            if grad_log is not None:
                write_grad_log(grad_log, args.grad_log, epoch, args.grad_clip)
            vram = f"  vram train={_vram(device)}" if cuda else ""
            do_val = (epoch % args.val_every == 0) or (epoch == args.epochs)
            if do_val:
                if cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                scores = val_dice_scores(model, val_loader, device, config.NUM_CLASSES)
                vd, per_class = scores[args.val_metric]
                vo, per_class_o = scores[other_metric]
                if cuda:
                    vram += f" val={_vram(device)}"
                scheduler.step(-vd)    # scheduler minimises, we maximise Dice, so feed -Dice
                print(f"epoch {epoch:3d}/{args.epochs}  train={tr:.4f}  val_fgDice={vd:.4f}  "
                      f"[per-class {' '.join(f'{d:.3f}' for d in per_class)}]  "
                      f"({other_metric} {vo:.4f} [{' '.join(f'{d:.3f}' for d in per_class_o)}]){vram}")
                val_curve.append([epoch, round(vd, 5)])
                other_curve.append([epoch, round(vo, 5)])
            else:
                print(f"epoch {epoch:3d}/{args.epochs}  train={tr:.4f}  (val every {args.val_every}){vram}")
            if se_named:   # to see if the SE is actually learning, |Δ| per block + |SE| magnitude
                deltas, norms = [], []
                for n, p in se_named:
                    deltas.append((p.detach() - se_prev[n]).norm().item())
                    norms.append(p.detach().norm().item())
                    se_prev[n] = p.detach().clone()
                print("  SE |Δ|: " + " ".join(f"{d:.3f}" for d in deltas)
                      + "   |SE|: " + " ".join(f"{v:.3f}" for v in norms)
                      + (f"   beta={cur_beta:.1f}" if anneal_beta else ""))
            if gate_diag is not None:
                # CSV rows of this epoch (atomic rewrite) + one summary line; before last.pth, so a resume
                # repeats this epoch and replaces its rows
                gate_diag.end_epoch(epoch, beta=cur_beta)
            if do_val:
                if vd > best_dice:
                    best_dice, best_epoch = vd, epoch
                    _safe_save(model.state_dict(), best_path, args.min_free_gb)   # weights only (for eval)
                else:
                    patience_str = f"/{args.patience}" if args.patience else ""
                    print(f"  val fg-Dice did not improve from {best_dice:.4f} @ ep {best_epoch} "
                          f"(stale {epoch - best_epoch}{patience_str} epochs)")
            # last: full state so training can resume after an interruption
            _safe_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "epoch": epoch, "best_val": best_dice,
                        "best_epoch": best_epoch, "val_curve": val_curve, "val_metric": args.val_metric,
                        f"val_curve_{other_metric}": other_curve}, last_path, args.min_free_gb)
            # early stop on epochs since last improvement (independent of --val-every)
            if args.patience and (epoch - best_epoch) >= args.patience:
                print(f"early stop: no val fg-Dice improvement for {epoch - best_epoch} epochs "
                      f"(best fg-Dice={best_dice:.4f} @ ep {best_epoch})")
                break
        if gate_diag is not None:
            gate_diag.close()   # remove the hooks: the test evaluation runs without them

        # per run training summary, convergence and cost (--compare)
        elapsed = time.time() - t0
        front = sum(p.numel() for n, p in model.named_parameters()
                    if n.startswith(("blocks.", "front.", "tophat.", "bottomhat.")))
        total = sum(p.numel() for p in model.parameters())
        # epochs to first reach 90% of the best fg-Dice, a threshold-based convergence-speed metric
        thr = 0.9 * best_dice
        ep_to_thr = next((e for e, d in val_curve if d >= thr), best_epoch)
        summary = {"best_fg_dice": round(best_dice, 5), "best_epoch": best_epoch,
                   "epochs_to_90pct_best": ep_to_thr, "stopped_epoch": epoch, "max_epochs": args.epochs,
                   "seconds": round(elapsed, 1),
                   "sec_per_epoch": round(elapsed / max(epoch - start_epoch + 1, 1), 2),
                   "updates": epoch * epoch_len, "patches": epoch * epoch_len * args.batch_size,
                   "params_total": total, "params_frontend": front, "val_metric": args.val_metric,
                   "val_curve": val_curve, f"val_curve_{other_metric}": other_curve}
        summary_path = os.path.join(results_dir, f"{stem}_train.json")
        if epoch == completed and not os.path.exists(summary_path):
            # The interruption preceded the summary. Scoring time cannot stand in for training time.
            summary["seconds"] = summary["sec_per_epoch"] = None
        if epoch > completed or not os.path.exists(summary_path):
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
        if epoch > completed:
            print(f"[{stem}] trained {epoch} ep in {elapsed / 60:.1f} min "
                  f"({summary['sec_per_epoch']:.1f}s/ep) | best fg-Dice {best_dice:.4f} @ ep{best_epoch} "
                  f"(90% @ ep{ep_to_thr}) | {total / 1e6:.2f}M params (front-end {front})")
    if args.skip_test:
        print(f"[{stem}] --skip-test: no test-set evaluation")
        return
    ckpt = best_path if os.path.exists(best_path) else last_path
    state = torch.load(ckpt, map_location=device)
    if isinstance(state, dict) and "model" in state:   # last.pth is a full-state dict
        state = state["model"]
    model.load_state_dict(state)
    # checkpoint loads from the clean stem; scores get a perturb-suffixed tag so a run like
    # `--tag baseline --test-perturb gamma --perturb-strength 0.5` writes baseline_gamma0.5_f<fold>
    # and `--fold-mean baseline_gamma0.5` / `--compare` pick it up unchanged
    score_tag = run_tag if args.test_perturb == "none" else f"{run_tag}_{args.test_perturb}{args.perturb_strength:g}"
    json_path = os.path.join(results_dir, f"{score_tag}_f{args.fold}_scores.json")
    # if the perturbation is already baked into the input dir (staticbank), don't apply it again in-loop
    loop_perturb = "none" if perturb_baked else args.test_perturb
    scores = evaluate_test(model, test_loader, device, json_path, num_workers=args.num_workers,
                           perturb=loop_perturb, strength=args.perturb_strength, seed=args.seed,
                           advanced=not args.fast_eval)
    print(f"[{stem}] mean scores written to {json_path}")
    for label, md in scores["mean"].items():
        print(f"  label {label}: Dice={md.get('Dice')} NSD3mm={md.get('NSD 3mm')} "
              f"ASSD={md.get('Avg. Symmetric Surface Distance')} "
              f"ASSDmm={md.get('Avg. Symmetric Surface Distance mm')}")
    # incremental robustness plot: after each perturbed run, refresh this point's across-fold mean
    # and redraw <kind>_robustness.png from every model/strength scored so far. the curve fills in
    # as runs complete; failures here never fail the eval.
    if args.test_perturb != "none":
        print(f"[{stem}] perturb={args.test_perturb} strength={args.perturb_strength:g}", flush=True)
        try:
            fold_mean(score_tag)
            models = sorted({"baseline", "convctrl", "morphbank", "staticbank", args.tag})
            plot_perturb(args.test_perturb, models, "Dice")
        except Exception as e:
            print(f"[viz] perturb plot skipped: {e}", flush=True)
    # incremental data-efficiency plot: after each subsample run, refresh this N's across-fold mean
    # and redraw data_efficiency.png from every model/N trained so far (full-data anchor picked up
    # from the plain <model>_mean_scores.json). the curve fills in as runs complete.
    elif args.train_cases and args.train_cases > 0:
        try:
            fold_mean(score_tag)
            models = sorted({"baseline", "convctrl", "morphbank", "staticbank", args.tag})
            plot_data_efficiency(models, "Dice")
        except Exception as e:
            print(f"[viz] data-efficiency plot skipped: {e}", flush=True)

    # a perturbed static dir is a throwaway (test-split only, fully rebuildable) and each is ~GBs of
    # uncropped volumes, so delete it here rather than relying on a fragile shell glob. --keep-static
    # opts out. only fires for perturb_baked so a clean/training dir is never touched.
    if perturb_baked and args.static_dir and not args.keep_static:
        import shutil
        shutil.rmtree(args.static_dir, ignore_errors=True)
        print(f"[cleanup] removed perturbed static dir {args.static_dir}", flush=True)


if __name__ == "__main__":
    import torch.multiprocessing as mp
    try:
        mp.set_start_method('spawn')
    except RuntimeError:
        pass
    main()
