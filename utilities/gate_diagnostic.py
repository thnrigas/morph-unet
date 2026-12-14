#!/usr/bin/env python3
"""
Gate diagnostic: how much do the trained morphological skip gates actually change their skips?

For each fold, the morph self model of one grid run (<tag>_f<fold>_best.pth) is built and loaded by
train_eval.main() itself, exactly as utilities/infer_cases.py does (--test-only, evaluation replaced
by a capture, nothing written). Test volumes of that fold are then passed through it, slice by slice
along array axis 0, in fp32 and eval mode, and every MorphAttentionGate (att1 = enc1 ... att4 = enc4)
records its gate map  gate = 2*sigmoid(W [tophat; bothat])  (1 = skip passed through unchanged).

Per level (pooled over the slices seen):
  |g-1|        mean absolute deviation of the gate from 1
  >0.1 / >0.5  fraction of gate values with |gate - 1| above 0.1 / 0.5
  p1 p50 p99   percentiles of the gate (histogram over [0, 2])
  skipchg      ||x * (gate - 1)|| / ||x||: relative change of the skip the decoder receives
  ch>0.1       fraction of channels whose mean |gate - 1| is above 0.1
  spat.sd      spatial standard deviation of the gate within a channel and slice, averaged
  g@ves g@tum g@bg  mean gate (over channels) at pixels with Vessel / Tumour / neither, labels max-pooled
               to the level's resolution
A gate whose |g-1|, skipchg and spat.sd are all near 0 is ignored by the network; large values with
g@ves / g@tum different from g@bg mean it re-weights the skip and does so by structure.

The gate is recomputed from the module's own parameters (the 2*sigmoid form, warm = 0, as in the grid);
the first batch checks that x * gate equals the module's own output.

Usage, from the repo root in the project env, LAYOUT as in the run:
  LAYOUT=axial CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    python3 utilities/gate_diagnostic.py --suffix _ax_p512_b2_s1_fv_pc_ne
  LAYOUT=axial CUDA_VISIBLE_DEVICES="" python3 utilities/gate_diagnostic.py --suffix ... --cases 8 --slice-step 2   # CPU
Output: the table on stdout and logs/gate_diag/<tag>.json.
"""
import argparse, json, os, pickle, re, sys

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

LEVELS = ["att1", "att2", "att3", "att4"]       # enc1 (full resolution) ... enc4 (1/8)
NBINS = 400                                     # gate histogram over [0, 2]


class Stats:
    """Streaming statistics of one gate level."""

    def __init__(self, level):
        self.scale = 2 ** level                 # resolution factor of this skip
        self.n = 0                              # gate values seen
        self.abs_dev = 0.0
        self.over01 = 0
        self.over05 = 0
        self.hist = torch.zeros(NBINS, dtype=torch.float64)
        self.skip_sq = 0.0                      # sum x^2
        self.chg_sq = 0.0                       # sum (x (g - 1))^2
        self.ch_dev = None                      # per-channel sum of |g - 1| and pixel count
        self.ch_cnt = 0
        self.spat_sd = 0.0                      # sum over (slice, channel) of the spatial sd
        self.spat_n = 0
        self.region = {"ves": [0.0, 0], "tum": [0.0, 0], "bg": [0.0, 0]}

    def add(self, x, g, lab):
        # x, g: (B, C, H, W) fp32; lab: (B, H0, W0) int labels at full resolution
        d = (g - 1).abs()
        self.n += d.numel()
        self.abs_dev += d.sum().item()
        self.over01 += (d > 0.1).sum().item()
        self.over05 += (d > 0.5).sum().item()
        self.hist += torch.histc(g.clamp(0, 2), bins=NBINS, min=0, max=2).double().cpu()
        self.skip_sq += x.pow(2).sum().item()
        self.chg_sq += (x * (g - 1)).pow(2).sum().item()
        per_ch = d.sum(dim=(0, 2, 3)).double().cpu()
        self.ch_dev = per_ch if self.ch_dev is None else self.ch_dev + per_ch
        self.ch_cnt += d.shape[0] * d.shape[2] * d.shape[3]
        self.spat_sd += g.flatten(2).std(dim=2).sum().item()
        self.spat_n += g.shape[0] * g.shape[1]
        # labels at this level's resolution: a pixel counts as Vessel / Tumour if any full-resolution
        # pixel under it is (max-pool); background = neither
        gm = g.mean(dim=1)                                          # (B, H, W), mean over channels
        oh = torch.stack([(lab == 1), (lab == 2)], 1).float()       # (B, 2, H0, W0)
        if self.scale > 1:
            oh = F.max_pool2d(oh, self.scale)
        oh = oh[..., :gm.shape[1], :gm.shape[2]] > 0
        ves, tum = oh[:, 0], oh[:, 1]
        bg = ~(ves | tum)
        for key, m in (("ves", ves), ("tum", tum), ("bg", bg)):
            self.region[key][0] += gm[m].sum().item()
            self.region[key][1] += int(m.sum().item())

    def summary(self):
        cdf = torch.cumsum(self.hist, 0) / max(self.hist.sum().item(), 1)
        def pct(p):
            return float((torch.searchsorted(cdf, torch.tensor(p, dtype=cdf.dtype)).item() + 0.5) * 2 / NBINS)
        ch_mean = self.ch_dev / max(self.ch_cnt, 1)
        def reg(k):
            s, c = self.region[k]
            return s / c if c else float("nan")
        return {"abs_dev": self.abs_dev / max(self.n, 1),
                "frac_over_0.1": self.over01 / max(self.n, 1), "frac_over_0.5": self.over05 / max(self.n, 1),
                "p1": pct(0.01), "p50": pct(0.50), "p99": pct(0.99),
                "skip_change": (self.chg_sq / self.skip_sq) ** 0.5 if self.skip_sq else float("nan"),
                "frac_channels_over_0.1": float((ch_mean > 0.1).double().mean().item()),
                "spatial_sd": self.spat_sd / max(self.spat_n, 1),
                "gate_vessel": reg("ves"), "gate_tumour": reg("tum"), "gate_background": reg("bg"),
                "n_values": self.n}


def instrument(model, stats, labels_ref, checked):
    """Replace each gate's _forward by one that also records its gate map."""
    for li, name in enumerate(LEVELS):
        m = getattr(model, name)
        assert isinstance(m, MorphAttentionGate), f"{name} is not a MorphAttentionGate"
        if m.warm > 0:
            raise SystemExit("this diagnostic assumes the 2*sigmoid gate (warm = 0), as in the grid")
        orig = m._forward

        def fwd(x, g, m=m, orig=orig, name=name, li=li):
            s = g if m.source == "cross" else x
            th, bh = m.morph.tophat_bothat(s)
            gate = 2.0 * torch.sigmoid(m.gate(torch.cat([th, bh], dim=1)))
            out = x * gate
            if name not in checked:              # once per level: same result as the module itself
                ref = orig(x, g)
                err = ((out - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()
                if err > 1e-4:
                    raise SystemExit(f"{name}: recomputed gate differs from the module (rel. err {err:.2e})")
                checked.add(name)
            stats[name].add(x.float(), gate.float(), labels_ref[0])
            return out
        m._forward = fwd


@torch.no_grad()
def run_fold(model, device, keys, pre, slice_step, batch, stats):
    labels_ref = [None]
    instrument(model, stats, labels_ref, checked=set())
    f = 16
    for i, k in enumerate(keys):
        v = np.load(os.path.join(pre, k + ".npy"))
        img, lab = v[0].astype(np.float32), v[1].astype(np.int64)
        h, w = img.shape[1:]
        ph, pw = ((h + f - 1) // f) * f, ((w + f - 1) // f) * f
        t, l = (ph - h) // 2, (pw - w) // 2
        idx = list(range(0, img.shape[0], slice_step))
        for s in range(0, len(idx), batch):
            js = idx[s:s + batch]
            xs = np.stack([np.pad(img[j], ((t, ph - h - t), (l, pw - w - l)), constant_values=img[j].min())
                           for j in js])[:, None]
            ls = np.stack([np.pad(lab[j], ((t, ph - h - t), (l, pw - w - l))) for j in js])
            labels_ref[0] = torch.from_numpy(ls).to(device)
            model(torch.from_numpy(xs).to(device))
        print(f"    {i + 1}/{len(keys)} {k}: {len(idx)} slices", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suffix", required=True, help="tag suffix of the run, e.g. _ax_p512_b2_s1_fv_pc_ne")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--cases", type=int, default=15, help="test volumes per fold (first N, sorted); 0 = all")
    ap.add_argument("--slice-step", type=int, default=1, help="use every N-th slice of each volume")
    ap.add_argument("--batch", type=int, default=2, help="slices per forward pass (1 on CPU)")
    a = ap.parse_args()
    if ("_ax" in a.suffix) != (config.LAYOUT == "axial"):
        raise SystemExit(f"suffix {a.suffix!r} and LAYOUT={config.LAYOUT} disagree: set LAYOUT=axial for _ax runs")
    m = re.search(r"_s(\d+)", a.suffix)
    seed = int(m.group(1)) if m else 42
    tag = "grid_morph_self" + a.suffix
    pre = str(config.PREPROCESSED_DIR)
    with open(config.SPLITS_FILE, "rb") as fh:
        splits = pickle.load(fh)

    result = {"tag": tag, "cases_per_fold": a.cases, "slice_step": a.slice_step, "folds": {}}
    for fold in a.folds:
        keys = sorted(splits[fold]["test"])
        keys = keys[:a.cases] if a.cases else keys
        print(f"\n== fold {fold}: {tag}_f{fold}_best.pth, {len(keys)} test volumes ==", flush=True)
        model, device = infer_cases.load_model("morph_self", a.suffix, fold, seed)
        stats = {name: Stats(li) for li, name in enumerate(LEVELS)}
        run_fold(model, device, keys, pre, a.slice_step, a.batch, stats)
        result["folds"][fold] = {name: stats[name].summary() for name in LEVELS}
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cols = [("abs_dev", "|g-1|"), ("frac_over_0.1", ">0.1"), ("frac_over_0.5", ">0.5"), ("p1", "p1"),
            ("p50", "p50"), ("p99", "p99"), ("skip_change", "skipchg"), ("frac_channels_over_0.1", "ch>0.1"),
            ("spatial_sd", "spat.sd"), ("gate_vessel", "g@ves"), ("gate_tumour", "g@tum"),
            ("gate_background", "g@bg")]
    print("\n" + f"{'fold':5s}{'level':6s}" + "".join(f"{h:>9s}" for _, h in cols))
    for fold, lv in result["folds"].items():
        for name in LEVELS:
            s = lv[name]
            print(f"f{fold:<4d}{name:6s}" + "".join(f"{s[k]:9.3f}" for k, _ in cols))
    print(f"{'mean':5s}")
    for name in LEVELS:
        vals = [result["folds"][f][name] for f in result["folds"]]
        print(f"{'':5s}{name:6s}" + "".join(f"{np.nanmean([v[k] for v in vals]):9.3f}" for k, _ in cols))

    out = os.path.join(ROOT, "logs", "gate_diag")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{tag}.json")
    with open(path, "w") as fh:
        json.dump(result, fh, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
