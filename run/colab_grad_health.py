"""Test A, gradient health of trained checkpoints, on the Colab VM from the repo root (run/colab_health.sh calls it):

    python3 -u run/colab_grad_health.py [--batches N] <arm>:<checkpoint> [<arm>:<checkpoint> ...]
    arm: baseline | morph_self | morph_cross, built exactly as train_eval.py builds those attention-grid arms

On N real training batches (same loader, loss and train mode as train_eval.py), per model:
  passes   float64 PyTorch (the reference), float64 PyTorch again (run-to-run floor), float64 CUDA kernels
           (morph arms), float32 PyTorch (TF32 off), bf16 autocast with the CUDA kernels (= what training uses)
  global   relative gradient error of each pass vs the reference, with and without the pre-norm biases
           (conv biases that feed an InstanceNorm: true gradient 0, found with hooks), and error / unit roundoff
           of that precision: equal ratios across precisions = one amplification, independent of the code
  norms    gradient norm of the reference and of the bf16 training pass (what the clip at HP grad_clip sees)
  depth    per top-level block in forward order: share of the gradient norm and relative error of each pass
  tensors  the largest absolute float32 errors
  norm     every InstanceNorm input: share of (sample, channel) maps with variance < 1e-4 / < 1e-6 and the
           largest 1/sqrt(var + eps), the factor the norm multiplies the gradient by
"""
import argparse
import contextlib
import copy
import os
import statistics as st
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
os.environ.setdefault("TASK", "Task08_HepaticVessel")
os.environ.setdefault("DATA_DIR", "/content/data/Task08_HepaticVessel")

import torch                                                          # noqa: E402
import torch.nn.functional as F                                       # noqa: E402

import config                                                         # noqa: E402
import train_eval as te                                               # noqa: E402
from loss_functions.dice_loss import SoftDiceLoss                     # noqa: E402
from networks import morph_cuda                                       # noqa: E402
from networks.morph_attention import MorphAttentionUNet               # noqa: E402
from networks.morph_unet import MorphUNet                             # noqa: E402
from tests.helpers import force_pytorch_fallback                      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--batches", type=int, default=10)
ap.add_argument("models", nargs="+", help="<arm>:<checkpoint>")
opt = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = False                         # exact float32 on the float32 pass
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
dev = torch.device("cuda")
HP = config.HP
CLIP = HP["grad_clip"]
UNIT = {"float64": 2.0 ** -53, "float32": 2.0 ** -24, "bf16": 2.0 ** -8}
COMPARE = [("fp32", "float32 PyTorch", "float32"), ("rerun", "float64 rerun", "float64"),
           ("cu64", "float64 CUDA", "float64"), ("bf16", "bf16 CUDA (train)", "bf16")]
t_start = time.time()
print(f"{torch.cuda.get_device_name(0)} | torch {torch.__version__} | fused CUDA kernels loaded: "
      f"{morph_cuda._load_ext() is not None} | clip {CLIP:g} | {opt.batches} training batches", flush=True)

# real training batches from the loader train_eval.py uses
largs = SimpleNamespace(fold=0, train_cases=0, static_dir=None, static_channels=0, patch_size=HP["patch_size"],
                        batch_size=HP["batch_size"], num_workers=4, fg_fraction=HP["fg_fraction"],
                        iters_per_epoch=HP["iters_per_epoch"], test_only=False, val_cases=HP["val_cases"], seed=42,
                        val_batch=HP["val_batch"])
train_loader, _, _, in_ch = te.build_loaders(largs)
batches = []
for b in train_loader:
    batches.append((b["data"][0].float(), b["seg"][0][:, 0].long()))
    if len(batches) == opt.batches:
        break
print(f"{len(batches)} batches of {tuple(batches[0][0].shape)} ready ({time.time() - t_start:.0f} s)", flush=True)

dice_loss, ce_loss = SoftDiceLoss(batch_dice=True, do_bg=False), torch.nn.CrossEntropyLoss()


def build(arm):
    kw = dict(num_classes=config.NUM_CLASSES, in_channels=in_ch, fs=64, k=5, beta=10.0, config="none")
    if arm == "baseline":
        return MorphUNet(**kw)
    if arm in ("morph_self", "morph_cross"):
        return MorphAttentionUNet(**kw, attn_warm=0.0, attn_k=3, attn_pad="neutral", attn_reflect=True,
                                  attn_src=arm.split("_")[1])
    raise SystemExit(f"unknown arm {arm!r}")


def fwd_bwd(model, x, y, fallback, amp=False):
    model.zero_grad(set_to_none=True)
    with (force_pytorch_fallback() if fallback else contextlib.nullcontext()):
        with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext()):
            pred = model(x)
            loss = dice_loss(F.softmax(pred, dim=1), y) + ce_loss(pred, y)
        loss.backward()
    return float(loss), {n: p.grad.detach().double().clone() for n, p in model.named_parameters() if p.grad is not None}


def med(v):
    return st.median(v) if v else float("nan")


def fmt(x):
    return "   n/a  " if x != x else f"{x:8.1e}"


for spec in opt.models:
    arm, ckpt = spec.split(":", 1)
    net = build(arm)
    state = torch.load(ckpt, map_location="cpu")
    net.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)   # strict
    net = net.to(dev).train()
    net64 = copy.deepcopy(net).double()
    names = [n for n, _ in net.named_parameters()]
    is_morph = arm != "baseline"
    print(f"\n{'=' * 100}\n{arm}: {ckpt} | {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params", flush=True)

    # forward order of the modules (depth), the pre-norm biases, and the InstanceNorm input statistics
    order, hooks = {}, []

    def seen(mname):                     # a forward hook must return None (a value would replace the output)
        order.setdefault(mname, len(order))

    for mname, m in net64.named_modules():
        hooks.append(m.register_forward_hook(lambda mod, i, o, mname=mname: seen(mname)))
    probe = te.PreNormProbe(net64)
    in_stats, collect = {}, [False]

    def in_hook(mod, inp, mname):
        if not collect[0]:
            return
        x = inp[0].detach().double()
        var = x.var(dim=(2, 3), unbiased=False).flatten()                # one value per (sample, channel)
        s = in_stats.setdefault(mname, {"hw": tuple(x.shape[2:]), "c": x.shape[1], "v4": [], "v6": [], "min": [],
                                        "amp": [], "eps": mod.eps})
        s["v4"].append(float((var < 1e-4).double().mean()))
        s["v6"].append(float((var < 1e-6).double().mean()))
        s["min"].append(float(var.min()))
        s["amp"].append(float((var.min() + mod.eps) ** -0.5))

    for mname, m in net64.named_modules():
        if isinstance(m, torch.nn.InstanceNorm2d):
            hooks.append(m.register_forward_pre_hook(lambda mod, i, mname=mname: in_hook(mod, i, mname)))

    per_batch = []                       # per batch: dict of global numbers
    tens = {n: {c: [] for c, _, _ in COMPARE} | {"abs32": [], "ref": []} for n in names}
    blocks_acc = {}                      # block -> list of per batch dicts
    pre_names = None
    for bi, (xb, yb) in enumerate(batches):
        x, y = xb.to(dev), yb.to(dev)
        collect[0] = True
        l64, ref = fwd_bwd(net64, x.double(), y, fallback=True)
        collect[0] = False
        if pre_names is None:
            pre_ids = {id(p) for p in probe.close()}
            pre_names = {n for n, p in net64.named_parameters() if id(p) in pre_ids}
        passes = {"rerun": fwd_bwd(net64, x.double(), y, fallback=True)[1],
                  "cu64": fwd_bwd(net64, x.double(), y, fallback=False)[1] if is_morph else None,
                  "fp32": fwd_bwd(net, x, y, fallback=True)[1]}
        lbf, passes["bf16"] = fwd_bwd(net, x, y, fallback=False, amp=True)

        ref2 = {n: float(ref[n].pow(2).sum()) for n in ref}
        tot_ref2 = sum(ref2.values())
        wo_ref2 = sum(v for n, v in ref2.items() if n not in pre_names)
        row = {"loss64": l64, "lossbf": lbf, "ref": tot_ref2 ** 0.5, "ref_wo": wo_ref2 ** 0.5,
               "pre_share_ref": 1 - wo_ref2 / tot_ref2}
        bf2 = {n: float(passes["bf16"][n].pow(2).sum()) for n in passes["bf16"]}
        tot_bf2, wo_bf2 = sum(bf2.values()), sum(v for n, v in bf2.items() if n not in pre_names)
        row |= {"bf": tot_bf2 ** 0.5, "bf_wo": wo_bf2 ** 0.5, "pre_share_bf": 1 - wo_bf2 / tot_bf2}
        blk = {}
        for c, _, _ in COMPARE:
            g = passes[c]
            if g is None:
                row[c] = row[c + "_wo"] = float("nan")
                continue
            d2 = {n: float((g[n] - ref[n]).pow(2).sum()) for n in ref}
            row[c] = (sum(d2.values()) / tot_ref2) ** 0.5
            row[c + "_wo"] = (sum(v for n, v in d2.items() if n not in pre_names) / wo_ref2) ** 0.5
            for n in ref:
                tens[n][c].append((d2[n] / max(ref2[n], 1e-300)) ** 0.5)
                b = blk.setdefault(n.split(".")[0], {"ref2": 0.0, "n": 0})
                b.setdefault(c, 0.0)
                b.setdefault(c + "_wo", 0.0)
                b[c] += d2[n]
                if n not in pre_names:
                    b[c + "_wo"] += d2[n]
                if c == "fp32":
                    tens[n]["abs32"].append(d2[n] ** 0.5)
        for n in ref:
            tens[n]["ref"].append(ref2[n] ** 0.5)
            b = blk[n.split(".")[0]]
            b["ref2"] += ref2[n]
            b["ref2_wo"] = b.get("ref2_wo", 0.0) + (0.0 if n in pre_names else ref2[n])
            b["n"] += ref[n].numel()
        for k, v in blk.items():
            blocks_acc.setdefault(k, []).append(v | {"tot_ref2": tot_ref2})
        per_batch.append(row)
        print(f"  batch {bi + 1:2d}/{len(batches)}: loss {l64:.4f} | grad norm float64 {row['ref']:.3g}, bf16 "
              f"{row['bf']:.3g} | error vs float64: float32 {row['fp32']:.1e}, rerun {row['rerun']:.1e}, "
              f"CUDA64 {row['cu64']:.1e}, bf16 {row['bf16']:.1e}  ({time.time() - t_start:.0f} s)", flush=True)
    for h in hooks:
        h.remove()

    # ---- report
    print(f"\n[{arm}] global relative gradient error vs float64 PyTorch (median / max over {len(per_batch)} batches)")
    print(f"  {'pass':20s}{'all params':>22s}{'without pre-norm b':>22s}{'median / unit roundoff':>26s}")
    for c, label, prec in COMPARE:
        a = [r[c] for r in per_batch if r[c] == r[c]]
        w = [r[c + "_wo"] for r in per_batch if r[c + "_wo"] == r[c + "_wo"]]
        ratio = med(a) / UNIT[prec] if a else float("nan")
        print(f"  {label:20s}{fmt(med(a))} / {fmt(max(a) if a else float('nan'))}"
              f"{fmt(med(w))} / {fmt(max(w) if w else float('nan'))}{fmt(ratio):>20s}")
    print(f"\n[{arm}] gradient norms (median, max) | clip {CLIP:g}")
    for key, label in (("ref", "float64"), ("ref_wo", "float64 w/o pre-norm b"), ("bf", "bf16 = training"),
                       ("bf_wo", "bf16 w/o pre-norm b")):
        v = [r[key] for r in per_batch]
        print(f"  {label:24s} median {med(v):10.4g}   max {max(v):10.4g}   batches over the clip "
              f"{sum(x > CLIP for x in v)}/{len(v)}")
    print(f"  {len(pre_names)} pre-norm biases (conv bias -> InstanceNorm), share of the squared norm: float64 "
          f"{med([r['pre_share_ref'] for r in per_batch]):.2e}, bf16 {med([r['pre_share_bf'] for r in per_batch]):.2e}")
    print(f"  loss float64 {med([r['loss64'] for r in per_batch]):.5f} | bf16 {med([r['lossbf'] for r in per_batch]):.5f}")

    print(f"\n[{arm}] by block, in forward order (medians over batches; errors relative to that block's float64 norm)")
    print(f"  {'block':8s}{'params':>11s}{'grad share':>12s}{'float32':>10s}{'f32 w/o b':>10s}{'rerun64':>10s}"
          f"{'CUDA64':>10s}{'bf16':>10s}")
    first = {}
    for mname, idx in order.items():
        first.setdefault(mname.split(".")[0], idx)
    for k in sorted(blocks_acc, key=lambda k: first.get(k, 1e9)):
        L = blocks_acc[k]
        share = med([b["ref2"] / b["tot_ref2"] for b in L])
        cols = []
        for c in ("fp32", "fp32_wo", "rerun", "cu64", "bf16"):
            den = "ref2_wo" if c.endswith("_wo") else "ref2"
            v = [(b[c] / b[den]) ** 0.5 for b in L if c in b and b[den] > 0 and b[c] == b[c]]
            cols.append(fmt(med(v)) if v and (is_morph or c != "cu64") else "   n/a  ")
        print(f"  {k:8s}{L[0]['n']:11d}{share:12.2e}" + "".join(f"{x:>10s}" for x in cols))

    print(f"\n[{arm}] the 10 tensors with the largest absolute float32 error")
    top = sorted(names, key=lambda n: -med(tens[n]["abs32"]))[:10]
    print(f"  {'tensor':40s}{'pre-norm b':>11s}{'|g| float64':>13s}{'rel f32':>10s}{'rel bf16':>10s}")
    for n in top:
        print(f"  {n:40s}{'yes' if n in pre_names else '':>11s}{med(tens[n]['ref']):13.3e}"
              f"{med(tens[n]['fp32']):10.1e}{med(tens[n]['bf16']):10.1e}")

    print(f"\n[{arm}] InstanceNorm inputs, in forward order (float64 reference pass)")
    print(f"  {'norm':28s}{'HxW':>9s}{'C':>6s}{'var<1e-4':>10s}{'var<1e-6':>10s}{'min var':>10s}{'max 1/sqrt(var+eps)':>21s}")
    for mname in sorted(in_stats, key=lambda m: order.get(m, 1e9)):
        s = in_stats[mname]
        print(f"  {mname:28s}{'x'.join(map(str, s['hw'])):>9s}{s['c']:6d}{100 * med(s['v4']):9.1f}%"
              f"{100 * med(s['v6']):9.1f}%{min(s['min']):10.1e}{max(s['amp']):21.1f}")
    print(f"[{arm}] done ({time.time() - t_start:.0f} s)", flush=True)
    del net, net64
    torch.cuda.empty_cache()

sys.stdout.flush()
os._exit(0)                                                           # do not wait for the loader's worker processes
