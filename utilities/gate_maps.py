#!/usr/bin/env python3
"""
Pictures of the trained morph skip gates on one test slice.

The morph self model of one grid run and fold (<tag>_f<fold>_best.pth) is built and loaded by
train_eval.main() itself, as in utilities/infer_cases.py (--test-only, evaluation captured, nothing
written). One axial test slice is passed through it in fp32 / eval mode, and every MorphAttentionGate
(att1 = enc1 ... att4 = enc4) records its input skip x and its gate g = 2*sigmoid(W [tophat; bothat])
(1 = skip unchanged, < 1 attenuated, > 1 amplified, range 0..2).

Slice: by default the test slice of the fold with the most Vessel + Tumour pixels among the slices that
contain both; --case / --slice choose one. The pictures are cropped to the labelled region (--margin).

Output, in --out:
  <stem>_overview.png   image with the ground truth, and the channel-mean gate of each level
  <stem>_att<L>.png     per level: image, channel-mean gate, gate histogram; then --channels channels,
                        each as skip x | gate g | gated skip x*g (x and x*g on one colour scale). Half of
                        the channels are those whose gate is highest on Vessel relative to background,
                        half those where it is lowest (among channels with at least median skip energy).
Contours: green = Vessel, yellow = Tumour (labels max-pooled to each level's resolution).
Printed per level: how many channels have a higher / lower mean gate on Vessel (and on Tumour) than on
background in this slice, i.e. the direction the channel-mean hides.

Usage, from the repo root in the project env (one slice: CPU is enough):
  LAYOUT=axial CUDA_VISIBLE_DEVICES="" python3 utilities/gate_maps.py --suffix _ax_p512_b2_s1_fv_pc_ne --fold 0
  ... --case hepaticvessel_033 --slice 40
"""
import argparse, os, pickle, re, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "utilities"))
os.chdir(ROOT)

import config                                   # noqa: E402
import torch                                    # noqa: E402
import torch.nn.functional as F                 # noqa: E402
import infer_cases                              # noqa: E402  (load_model: the run's own model + checkpoint)
from networks.morph_attention import MorphAttentionGate   # noqa: E402

import matplotlib                               # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                 # noqa: E402

LEVELS = ["att1", "att2", "att3", "att4"]
NAMES = {"att1": "enc1 (1/1)", "att2": "enc2 (1/2)", "att3": "enc3 (1/4)", "att4": "enc4 (1/8)"}
GATE_CMAP = "RdBu_r"                            # blue < 1 (attenuate), white = 1, red > 1 (amplify)


def pick_slice(keys, pre, case, z):
    """(case, slice index): the given ones, or the slice with most Vessel + Tumour among those with both."""
    if case and z is not None:
        return case, z
    best = None
    for k in ([case] if case else keys):
        lab = np.load(os.path.join(pre, k + ".npy"), mmap_mode="r")[1]
        ves = (lab == 1).reshape(lab.shape[0], -1).sum(1)
        tum = (lab == 2).reshape(lab.shape[0], -1).sum(1)
        score = np.where((ves > 0) & (tum > 0), ves + tum, 0)
        j = int(score.argmax())
        if score[j] > 0 and (best is None or score[j] > best[2]):
            best = (k, j, int(score[j]))
    if best is None:
        raise SystemExit("no test slice with both Vessel and Tumour" + (f" in {case}" if case else ""))
    return best[0], best[1]


def capture(model):
    """Replace each gate's _forward by one that also stores (x, gate) of the first image in the batch."""
    got = {}
    for name in LEVELS:
        m = getattr(model, name)
        assert isinstance(m, MorphAttentionGate), f"{name} is not a MorphAttentionGate"
        if m.warm > 0:
            raise SystemExit("this script assumes the 2*sigmoid gate (warm = 0), as in the grid")
        orig = m._forward

        def fwd(x, g, m=m, orig=orig, name=name):
            s = g if m.source == "cross" else x
            th, bh = m.morph.tophat_bothat(s)
            gate = 2.0 * torch.sigmoid(m.gate(torch.cat([th, bh], dim=1)))
            out = x * gate
            ref = orig(x, g)                     # same result as the module itself
            err = ((out - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()
            if err > 1e-4:
                raise SystemExit(f"{name}: recomputed gate differs from the module (rel. err {err:.2e})")
            got[name] = (x[0].float().cpu().numpy(), gate[0].float().cpu().numpy())
            return out
        m._forward = fwd
    return got


def crop_box(lab, margin, min_size):
    """(r0, r1, c0, c1) around the labelled pixels, at least min_size, inside the image."""
    rs, cs = np.nonzero(lab > 0)
    h, w = lab.shape
    r0, r1, c0, c1 = rs.min() - margin, rs.max() + 1 + margin, cs.min() - margin, cs.max() + 1 + margin
    for lo, hi, n in ((0, 1, h), (2, 3, w)):
        box = [r0, r1, c0, c1]
        if box[hi] - box[lo] < min_size:
            mid = (box[lo] + box[hi]) // 2
            box[lo], box[hi] = mid - min_size // 2, mid + min_size - min_size // 2
        box[lo], box[hi] = max(box[lo], 0), min(box[hi], n)
        r0, r1, c0, c1 = box
    return r0, r1, c0, c1


def level_masks(lab, scale):
    """Vessel / Tumour masks at a level's resolution (a coarse pixel counts if any pixel under it does)."""
    oh = torch.from_numpy(np.stack([lab == 1, lab == 2])[None].astype(np.float32))
    if scale > 1:
        oh = F.max_pool2d(oh, scale)
    return oh[0, 0].numpy() > 0, oh[0, 1].numpy() > 0


def contours(ax, ves, tum, extent):
    for m, col in ((ves, "lime"), (tum, "yellow")):
        if m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=col, linewidths=0.7, extent=extent, origin="upper")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suffix", required=True, help="tag suffix of the run, e.g. _ax_p512_b2_s1_fv_pc_ne")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--case", default="", help="test case name (default: chosen automatically)")
    ap.add_argument("--slice", type=int, default=None, help="slice index along array axis 0")
    ap.add_argument("--channels", type=int, default=4, help="channels shown per level (even)")
    ap.add_argument("--margin", type=int, default=48, help="crop margin around the labels, full-resolution px")
    ap.add_argument("--out", default=os.path.join("logs", "gate_maps"))
    a = ap.parse_args()
    if ("_ax" in a.suffix) != (config.LAYOUT == "axial"):
        raise SystemExit(f"suffix {a.suffix!r} and LAYOUT={config.LAYOUT} disagree: set LAYOUT=axial for _ax runs")
    m = re.search(r"_s(\d+)", a.suffix)
    seed = int(m.group(1)) if m else 42
    pre = str(config.PREPROCESSED_DIR)
    with open(config.SPLITS_FILE, "rb") as fh:
        keys = sorted(pickle.load(fh)[a.fold]["test"])
    case, z = pick_slice(keys, pre, a.case, a.slice)
    v = np.load(os.path.join(pre, case + ".npy"))
    img, lab = v[0, z].astype(np.float32), v[1, z].astype(np.int64)
    print(f"fold {a.fold}, case {case}, slice {z}: {img.shape}, Vessel {(lab == 1).sum()} px, "
          f"Tumour {(lab == 2).sum()} px", flush=True)

    model, device = infer_cases.load_model("morph_self", a.suffix, a.fold, seed)
    got = capture(model)
    f = 16
    h, w = img.shape
    ph, pw = ((h + f - 1) // f) * f, ((w + f - 1) // f) * f
    t, l = (ph - h) // 2, (pw - w) // 2
    x_in = np.pad(img, ((t, ph - h - t), (l, pw - w - l)), constant_values=img.min())
    lab_p = np.pad(lab, ((t, ph - h - t), (l, pw - w - l)))
    with torch.no_grad():
        pred = model(torch.from_numpy(x_in)[None, None].to(device)).argmax(1)[0].cpu().numpy()

    r0, r1, c0, c1 = crop_box(lab_p, a.margin, 160)
    r0, c0 = r0 - r0 % 8, c0 - c0 % 8                    # align the crop to the coarsest level
    r1, c1 = r1 + (-r1) % 8, c1 + (-c1) % 8
    r1, c1 = min(r1, ph), min(c1, pw)
    extent = (0, c1 - c0, r1 - r0, 0)                     # every level drawn on the full-resolution frame
    img_c, lab_c = x_in[r0:r1, c0:c1], lab_p[r0:r1, c0:c1]
    ves0, tum0 = lab_c == 1, lab_c == 2

    os.makedirs(a.out, exist_ok=True)
    stem = f"morph_self{a.suffix}_f{a.fold}_{case}_z{z}"
    vdice = lambda p, g: 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)
    print(f"slice Dice of the model: Vessel {vdice(pred == 1, lab_p == 1):.3f}, Tumour {vdice(pred == 2, lab_p == 2):.3f}")

    # ---- overview: image + GT, then the channel-mean gate of each level ----
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.6))
    axes[0].imshow(img_c, cmap="gray", extent=extent)
    contours(axes[0], ves0, tum0, extent)
    axes[0].set_title(f"{case} z={z}\ngreen Vessel, yellow Tumour")
    for ax, name in zip(axes[1:], LEVELS):
        s = 2 ** LEVELS.index(name)
        x, g = got[name]
        gm = g.mean(0)[r0 // s:r1 // s, c0 // s:c1 // s]
        ves, tum = level_masks(lab_c, s)
        im = ax.imshow(gm, cmap=GATE_CMAP, vmin=0, vmax=2, extent=extent, interpolation="nearest")
        contours(ax, ves, tum, extent)
        ax.set_title(f"{NAMES[name]}: mean gate over {g.shape[0]} ch")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes[1:], fraction=0.02, label="gate (1 = unchanged)")
    fig.savefig(os.path.join(a.out, stem + "_overview.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- per level: channels that most amplify / most attenuate Vessel relative to background ----
    k = max(2, a.channels - a.channels % 2)
    print(f"\n{'level':6s} {'channels':>8s}  Vessel: gate higher / lower than background   "
          f"Tumour: higher / lower")
    for name in LEVELS:
        s = 2 ** LEVELS.index(name)
        x, g = got[name]
        xc, gc = x[:, r0 // s:r1 // s, c0 // s:c1 // s], g[:, r0 // s:r1 // s, c0 // s:c1 // s]
        ves, tum = level_masks(lab_c, s)
        bg = ~(ves | tum)
        gv = gc[:, ves].mean(1) if ves.any() else np.full(len(gc), np.nan)
        gt = gc[:, tum].mean(1) if tum.any() else np.full(len(gc), np.nan)
        gb = gc[:, bg].mean(1)
        dv, dt = gv - gb, gt - gb
        print(f"{name:6s} {len(gc):8d}  {int((dv > 0.05).sum()):5d} / {int((dv < -0.05).sum()):<5d}"
              f" (|diff| <= 0.05: {int((np.abs(dv) <= 0.05).sum())})"
              f"            {int((dt > 0.05).sum()):5d} / {int((dt < -0.05).sum()):<5d}")
        energy = (xc ** 2).mean((1, 2))
        cand = np.nonzero(energy >= np.median(energy))[0]
        order = cand[np.argsort(np.nan_to_num(dv[cand], nan=0.0))]
        chans = list(order[::-1][:k // 2]) + list(order[:k // 2])   # most amplifying, then most attenuating

        fig, axes = plt.subplots(1 + k, 3, figsize=(12, 4 * (1 + k)))
        axes[0, 0].imshow(img_c, cmap="gray", extent=extent)
        contours(axes[0, 0], ves0, tum0, extent)
        axes[0, 0].set_title("image + ground truth")
        im = axes[0, 1].imshow(gc.mean(0), cmap=GATE_CMAP, vmin=0, vmax=2, extent=extent, interpolation="nearest")
        contours(axes[0, 1], ves, tum, extent)
        axes[0, 1].set_title(f"{NAMES[name]}: mean gate over {len(gc)} channels")
        fig.colorbar(im, ax=axes[0, 1], fraction=0.046)
        axes[0, 2].hist(gc.ravel(), bins=100, range=(0, 2), color="gray")
        axes[0, 2].set_yscale("log")
        axes[0, 2].set_title("gate values in the crop (all channels)")
        for row, c in enumerate(chans, start=1):
            lo, hi = np.percentile(np.concatenate([xc[c].ravel(), (xc[c] * gc[c]).ravel()]), [1, 99])
            for col, (arr, ttl) in enumerate(((xc[c], "skip x"), (gc[c], "gate g"), (xc[c] * gc[c], "x * g"))):
                ax = axes[row, col]
                if col == 1:
                    im = ax.imshow(arr, cmap=GATE_CMAP, vmin=0, vmax=2, extent=extent, interpolation="nearest")
                    fig.colorbar(im, ax=ax, fraction=0.046)
                else:
                    ax.imshow(arr, cmap="magma", vmin=lo, vmax=hi, extent=extent, interpolation="nearest")
                contours(ax, ves, tum, extent)
                kind = "amplifies Vessel" if row <= k // 2 else "attenuates Vessel"
                ax.set_title(f"ch {c} ({kind}): {ttl}\ng@ves {gv[c]:.2f}  g@tum {gt[c]:.2f}  g@bg {gb[c]:.2f}",
                             fontsize=9)
        for ax in axes.ravel():
            if ax is not axes[0, 2]:
                ax.set_xticks([]); ax.set_yticks([])
        fig.savefig(os.path.join(a.out, f"{stem}_{name}.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)
    print(f"\nwrote {a.out}/{stem}_overview.png and _att1 ... _att4.png")


if __name__ == "__main__":
    main()
