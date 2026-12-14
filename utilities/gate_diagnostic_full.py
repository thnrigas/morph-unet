#!/usr/bin/env python3
"""
Extensive diagnostic of the trained morphological skip gates (morph self runs of the attention grid).

For each fold, the morph self model (<tag>_f<fold>_best.pth) is built and loaded by train_eval.main()
itself, as in utilities/infer_cases.py (--test-only, evaluation captured, nothing written). Test volumes
of the fold are passed through it slice by slice (fp32, eval). Every MorphAttentionGate (att1 = enc1 ...
att4 = enc4) is instrumented; its gate g = 2*sigmoid(W [tophat; bottomhat]) is recomputed from the
module's own parameters and checked once against the module's output.

Labels at a level of resolution factor s: the FRACTION of Vessel / Tumour / background pixels in each
s x s block (average pooling), not "any pixel" (max pooling). Fraction-weighted means use every block
with its fractions as weights; "pure" blocks are those with >= 50% of the class (background: no
foreground at all). At enc1 the fractions are exactly 0 or 1.

Sections of the report:
  A  gate magnitude per level        |g-1|, share of values moved by > 0.1 / > 0.5, p1/p50/p99,
                                     relative skip change ||x (g-1)|| / ||x||, active channels, spatial sd
  B  learned structuring elements    beta, effective neighbours of the SE (1 = a single pixel, k*k = flat),
                                     centre minus mean off-centre value
  C  soft-morphology regime          is the soft dilation / erosion max-like or mean-like?
                                     r = (soft - window mean) / (window max - window mean): 1 = true max,
                                     0 = plain average (the op is then a linear blur and the hat a linear
                                     high-pass filter); beta * (max - mean) in units of 1/beta
  D  hats                            ||tophat|| / ||x||, ||bottomhat|| / ||x||, and the channel-mean hat on
                                     Vessel / Tumour relative to background (fraction-weighted)
  E  direction per channel           channels whose mean gate on Vessel / Tumour is higher (> +0.05) or
                                     lower (< -0.05) than on background, fraction-weighted over all slices;
                                     energy-weighted mean difference; pure-block pixel counts
  F  separability (AUC)              does the gate separate the class from background (pure blocks)?
                                     AUC of the channel-mean gate, best channels (among channels with at
                                     least median skip energy); AUC < 0.5 = lower gate on the class
  G  functional ablation             per-volume Dice (over the slices used) with gates switched off:
                                     id@L      gate of level L replaced by 1 (skip passes unchanged)
                                     chmean@L  gate of level L replaced by its per-channel spatial mean
                                               (keeps the channel scaling, removes the spatial pattern)
                                     ... @all  the same at every level
                                     The network was trained WITH its gates, so drops show how much it
                                     relies on them, not whether gates are better than none.

Usage, from the repo root in the project env, LAYOUT as in the run (a free GPU is much faster):
  LAYOUT=axial CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    python3 utilities/gate_diagnostic_full.py --suffix _ax_p512_b2_s1_fv_pc_ne
  LAYOUT=axial CUDA_VISIBLE_DEVICES="" python3 utilities/gate_diagnostic_full.py --suffix ... \
    --cases 4 --slice-step 3 --batch 1 --ablations basic                       # CPU, reduced
Output: the report on stdout and logs/gate_diag/<tag>_full.md (same text) + <tag>_full.json.
"""
import argparse, json, math, os, pickle, re, sys, time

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
NB = 400                                        # gate histogram bins over [0, 2]
KINDS = ("ves", "tum", "bg")
DIFF = 0.05                                     # threshold for "higher / lower than background"
RSAMPLES = 500                                  # regime samples kept per slice and level


def label_fracs(lab, scale, H, W):
    """lab (B, H0, W0) int -> fractions (B, H, W) of Vessel, Tumour, background in each scale x scale block."""
    oh = torch.stack([(lab == 1), (lab == 2)], 1).float()
    if scale > 1:
        oh = F.avg_pool2d(oh, scale)
    fv, ft = oh[:, 0, :H, :W], oh[:, 1, :H, :W]
    return fv, ft, (1.0 - fv - ft).clamp_min(0.0)


def auc_from_hist(hc, hb):
    """P(class value > background value) + 0.5 P(equal), from histograms over the same bins (last axis)."""
    nc, nb = hc.sum(-1), hb.sum(-1)
    below = torch.cumsum(hb, -1) - hb
    auc = (hc * (below + 0.5 * hb)).sum(-1) / (nc * nb).clamp_min(1)
    return torch.where((nc > 0) & (nb > 0), auc, torch.full_like(auc, float("nan")))


class LevelStats:
    """Streaming statistics of one gate level over the slices of one fold."""

    def __init__(self, scale, C, device, gen):
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)
        self.scale, self.C, self.gen = scale, C, gen
        self.n = 0; self.abs_dev = 0.0; self.over01 = 0; self.over05 = 0
        self.hist = z(NB)
        self.skip_sq = 0.0; self.chg_sq = 0.0; self.th_sq = 0.0; self.bh_sq = 0.0
        self.ch_absdev = z(C); self.ch_cnt = 0; self.ch_energy = z(C)
        self.spat_sd = 0.0; self.spat_n = 0
        self.w = {k: 0.0 for k in KINDS}
        self.wsum = {k: z(C) for k in KINDS}                         # fraction-weighted gate sum per channel
        self.hat_w = {(h, k): 0.0 for h in ("th", "bh") for k in KINDS}
        self.chist = {k: z(C, NB) for k in KINDS}                     # per-channel gate histograms, pure blocks
        self.mhist = {k: z(NB) for k in KINDS}                        # channel-mean gate histograms, pure blocks
        self.pure_n = {k: 0 for k in KINDS}
        self.r_dil, self.r_ero, self.contrast = [], [], []
        self.formula_err = None

    def add(self, m, x, g, th, bh, lab):
        B, C, H, W = g.shape
        d = (g - 1).abs()
        self.n += d.numel(); self.abs_dev += d.sum().item()
        self.over01 += (d > 0.1).sum().item(); self.over05 += (d > 0.5).sum().item()
        self.hist += torch.histc(g.clamp(0, 2), bins=NB, min=0, max=2).double()
        self.skip_sq += x.pow(2).sum().item(); self.chg_sq += (x * (g - 1)).pow(2).sum().item()
        self.th_sq += th.pow(2).sum().item(); self.bh_sq += bh.pow(2).sum().item()
        self.ch_absdev += d.sum(dim=(0, 2, 3)).double(); self.ch_cnt += B * H * W
        self.ch_energy += x.pow(2).sum(dim=(0, 2, 3)).double()
        self.spat_sd += g.flatten(2).std(dim=2).sum().item(); self.spat_n += B * C
        fv, ft, fb = label_fracs(lab, self.scale, H, W)
        gm, thm, bhm = g.mean(1), th.mean(1), bh.mean(1)
        for k, wk in zip(KINDS, (fv, ft, fb)):
            self.w[k] += wk.sum().item()
            self.wsum[k] += (g * wk[:, None]).sum(dim=(0, 2, 3)).double()
            self.hat_w[("th", k)] += (thm * wk).sum().item()
            self.hat_w[("bh", k)] += (bhm * wk).sum().item()
        idx = (g.clamp(0, 2 - 1e-6) * (NB / 2)).long()               # bin of every gate value
        midx = (gm.clamp(0, 2 - 1e-6) * (NB / 2)).long()
        offs = (torch.arange(C, device=g.device) * NB)[:, None]
        for k, pure in zip(KINDS, (fv >= 0.5, ft >= 0.5, (fv + ft) == 0)):
            npx = int(pure.sum().item())
            self.pure_n[k] += npx
            if npx == 0:
                continue
            sel = idx.permute(1, 0, 2, 3)[:, pure]                    # (C, npx)
            self.chist[k] += torch.bincount((sel + offs).flatten(), minlength=C * NB).view(C, NB).double()
            self.mhist[k] += torch.bincount(midx[pure], minlength=NB).double()
        self._regime(m, x)

    def _regime(self, m, x):
        """Soft vs hard dilation / erosion on a random crop of the first image, interior windows only."""
        k = m.k
        S = min(64, x.shape[2], x.shape[3])
        if S < k + 2:
            return
        r0 = int(torch.randint(0, x.shape[2] - S + 1, (1,), generator=self.gen))
        c0 = int(torch.randint(0, x.shape[3] - S + 1, (1,), generator=self.gen))
        xc = x[:1, :, r0:r0 + S, c0:c0 + S].float().contiguous()
        C = xc.shape[1]
        N = F.unfold(xc, k).view(C, k * k, -1)                       # every k x k window inside the crop
        se = m.se.detach().view(C, k * k).float()
        ser = se.flip(1) if m.reflect else se                         # dilation uses the reflected SE
        beta, logk = float(m.beta), math.log(k * k)
        v = N + ser[:, :, None]
        vmax, vmean = v.max(1).values, v.mean(1)
        soft = (torch.logsumexp(beta * v, 1) - logk) / beta          # neutral padding: log-MEAN-exp
        if self.formula_err is None:                                  # same as the module's own dilation
            h = k // 2
            ref = m.dilate(xc)[0, :, h:S - h, h:S - h].reshape(C, -1)
            self.formula_err = ((soft - ref).abs().max() / (vmax - vmean).abs().max().clamp_min(1e-6)).item()
        ok = (vmax - vmean) > 1e-6
        rd = ((soft - vmean) / (vmax - vmean).clamp_min(1e-6))[ok]
        cd = (beta * (vmax - vmean))[ok]
        v2 = N - se[:, :, None]
        vmin, vmean2 = v2.min(1).values, v2.mean(1)
        soft2 = -(torch.logsumexp(-beta * v2, 1) - logk) / beta
        ok2 = (vmean2 - vmin) > 1e-6
        re_ = ((vmean2 - soft2) / (vmean2 - vmin).clamp_min(1e-6))[ok2]
        for lst, vals in ((self.r_dil, rd), (self.r_ero, re_), (self.contrast, cd)):
            if vals.numel():
                pick = torch.randint(0, vals.numel(), (min(RSAMPLES, vals.numel()),), generator=self.gen)
                lst.append(vals.flatten()[pick.to(vals.device)].float().cpu().numpy())

    def summary(self, energy_filter=True):
        nan = float("nan")
        cdf = torch.cumsum(self.hist, 0) / max(self.hist.sum().item(), 1)
        def pct(p):
            return float((torch.searchsorted(cdf, torch.tensor(p, dtype=cdf.dtype, device=cdf.device)).item() + 0.5)
                         * 2 / NB)
        ch_mean_dev = self.ch_absdev / max(self.ch_cnt, 1)
        mean = {k: (self.wsum[k] / self.w[k]) if self.w[k] > 0 else None for k in KINDS}
        energy = self.ch_energy
        keep = energy >= energy.median() if energy_filter else torch.ones_like(energy, dtype=torch.bool)
        s = {"abs_dev": self.abs_dev / max(self.n, 1),
             "frac_over_0.1": self.over01 / max(self.n, 1), "frac_over_0.5": self.over05 / max(self.n, 1),
             "p1": pct(0.01), "p50": pct(0.50), "p99": pct(0.99),
             "skip_change": math.sqrt(self.chg_sq / self.skip_sq) if self.skip_sq else nan,
             "frac_channels_over_0.1": float((ch_mean_dev > 0.1).double().mean().item()),
             "spatial_sd": self.spat_sd / max(self.spat_n, 1),
             "tophat_rel": math.sqrt(self.th_sq / self.skip_sq) if self.skip_sq else nan,
             "bottomhat_rel": math.sqrt(self.bh_sq / self.skip_sq) if self.skip_sq else nan,
             "pure_px": dict(self.pure_n), "formula_err": self.formula_err}
        for h in ("th", "bh"):
            bgv = self.hat_w[(h, "bg")] / self.w["bg"] if self.w["bg"] > 0 else nan
            for k in ("ves", "tum"):
                kv = self.hat_w[(h, k)] / self.w[k] if self.w[k] > 0 else nan
                s[f"{h}_{k}_over_bg"] = kv / bgv if bgv and not math.isnan(bgv) else nan
        for k in ("ves", "tum"):
            if mean[k] is None or mean["bg"] is None:
                for key in ("up", "down", "flat", "ew_diff", "mean_gate", "auc_mean_gate", "auc_best_up",
                            "auc_best_down", "n_auc_over_0.7", "n_auc_under_0.3"):
                    s[f"{k}_{key}"] = nan
                continue
            diff = mean[k] - mean["bg"]
            s[f"{k}_up"] = int((diff > DIFF).sum().item())
            s[f"{k}_down"] = int((diff < -DIFF).sum().item())
            s[f"{k}_flat"] = int((diff.abs() <= DIFF).sum().item())
            s[f"{k}_ew_diff"] = float((energy * diff).sum().item() / max(energy.sum().item(), 1e-12))
            s[f"{k}_mean_gate"] = float(mean[k].mean().item())
            s[f"{k}_auc_mean_gate"] = float(auc_from_hist(self.mhist[k], self.mhist["bg"]).item())
            auc = auc_from_hist(self.chist[k], self.chist["bg"])
            a = auc[keep & torch.isfinite(auc)]
            s[f"{k}_auc_best_up"] = float(a.max().item()) if a.numel() else nan
            s[f"{k}_auc_best_down"] = float(a.min().item()) if a.numel() else nan
            s[f"{k}_n_auc_over_0.7"] = int((a > 0.7).sum().item())
            s[f"{k}_n_auc_under_0.3"] = int((a < 0.3).sum().item())
        s["bg_mean_gate"] = float(mean["bg"].mean().item()) if mean["bg"] is not None else nan
        for name, lst in (("r_dil", self.r_dil), ("r_ero", self.r_ero), ("beta_contrast", self.contrast)):
            v = np.concatenate(lst) if lst else np.array([np.nan])
            s[f"{name}_p25"], s[f"{name}_p50"], s[f"{name}_p75"] = (float(q) for q in np.nanpercentile(v, [25, 50, 75]))
            if name != "beta_contrast":
                s[f"{name}_maxlike"] = float(np.nanmean(v > 0.8)); s[f"{name}_meanlike"] = float(np.nanmean(v < 0.2))
        return s


def se_summary(m):
    """Learned SE of a gate: effective number of neighbours of exp(beta * se) and centre vs off-centre."""
    kk = m.k * m.k
    se = m.se.detach().view(-1, kk).double()
    beta = float(m.beta)
    w = torch.softmax(beta * se, dim=1)
    eff = 1.0 / (w ** 2).sum(1)                                       # 1 = one pixel, k*k = flat SE
    c = kk // 2
    off = torch.cat([se[:, :c], se[:, c + 1:]], 1)
    q = lambda t, p: float(torch.quantile(t, p).item())
    return {"k": m.k, "beta": beta, "eff_neigh_p10": q(eff, 0.1), "eff_neigh_p50": q(eff, 0.5),
            "eff_neigh_p90": q(eff, 0.9), "centre_minus_off_p50": q(se[:, c] - off.mean(1), 0.5),
            "se_range_p50": q(se.max(1).values - se.min(1).values, 0.5)}


def conditions(kind):
    full = [("full", {})]
    ident = [(f"id@{L}", {L: "id"}) for L in LEVELS] + [("id@all", {L: "id" for L in LEVELS})]
    chm = [(f"chmean@{L}", {L: "chmean"}) for L in LEVELS] + [("chmean@all", {L: "chmean" for L in LEVELS})]
    return {"none": full, "basic": full + ident, "all": full + ident + chm}[kind]


def instrument(model, st):
    for name in LEVELS:
        m = getattr(model, name)
        assert isinstance(m, MorphAttentionGate), f"{name} is not a MorphAttentionGate"
        if m.warm > 0:
            raise SystemExit("this diagnostic assumes the 2*sigmoid gate (warm = 0), as in the grid")
        orig = m._forward

        def fwd(x, g, m=m, orig=orig, name=name):
            mode = st["mode"].get(name, "full")
            if mode == "id":
                return x
            s = g if m.source == "cross" else x
            th, bh = m.morph.tophat_bothat(s)
            gate = 2.0 * torch.sigmoid(m.gate(torch.cat([th, bh], dim=1)))
            if name not in st["checked"]:                              # same result as the module itself
                ref = orig(x, g)
                err = ((x * gate - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()
                if err > 1e-4:
                    raise SystemExit(f"{name}: recomputed gate differs from the module (rel. err {err:.2e})")
                st["checked"].add(name)
            if st["collect"]:
                if name not in st["stats"]:
                    st["stats"][name] = LevelStats(2 ** LEVELS.index(name), gate.shape[1], gate.device, st["gen"])
                st["stats"][name].add(m.morph, x, gate, th, bh, st["lab"])   # m.morph: the GreyMorph2d
            if mode == "chmean":
                gate = gate.mean(dim=(2, 3), keepdim=True)
            return x * gate
        m._forward = fwd


def dice(tp, fp, fn):
    den = 2 * tp + fp + fn
    return 2 * tp / den if den > 0 else float("nan")


@torch.no_grad()
def run_fold(model, device, keys, pre, a, conds, gen):
    st = {"mode": {}, "collect": False, "checked": set(), "stats": {}, "lab": None, "gen": gen}
    instrument(model, st)
    f = 16
    per_volume = {c: [] for c, _ in conds}
    for i, key in enumerate(keys):
        v = np.load(os.path.join(pre, key + ".npy"))
        img, lab = v[0].astype(np.float32), v[1].astype(np.int64)
        h, w = img.shape[1:]
        ph, pw = ((h + f - 1) // f) * f, ((w + f - 1) // f) * f
        t, l = (ph - h) // 2, (pw - w) // 2
        idx = list(range(0, img.shape[0], a.slice_step))
        counts = {c: np.zeros((2, 3)) for c, _ in conds}            # class (Vessel, Tumour) x (tp, fp, fn)
        for s in range(0, len(idx), a.batch):
            js = idx[s:s + a.batch]
            xs = np.stack([np.pad(img[j], ((t, ph - h - t), (l, pw - w - l)), constant_values=img[j].min())
                           for j in js])[:, None]
            ls = np.stack([np.pad(lab[j], ((t, ph - h - t), (l, pw - w - l))) for j in js])
            xt, lt = torch.from_numpy(xs).to(device), torch.from_numpy(ls).to(device)
            st["lab"] = lt
            for cname, cmode in conds:
                st["mode"], st["collect"] = cmode, (cname == "full")
                pred = model(xt).argmax(1)
                for ci, cls in enumerate((1, 2)):
                    p, g_ = pred == cls, lt == cls
                    counts[cname][ci] += [(p & g_).sum().item(), (p & ~g_).sum().item(), (~p & g_).sum().item()]
        for cname, _ in conds:
            per_volume[cname].append([dice(*counts[cname][0]), dice(*counts[cname][1])])
        full = per_volume["full"][-1]
        print(f"    {i + 1}/{len(keys)} {key}: {len(idx)} slices, Dice (full) Vessel {full[0]:.3f} Tumour {full[1]:.3f}",
              flush=True)
    return st["stats"], per_volume


def fmt(x, nd=3):
    return "  nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def report(res, conds):
    L = []
    folds = list(res["folds"].keys())
    def mean_over_folds(level, key):
        vals = [res["folds"][f]["levels"][level][key] for f in folds]
        vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
        return float(np.mean(vals)) if vals else float("nan")
    def table(title, cols, nd=3, note=None):
        L.append(f"\n## {title}")
        if note:
            L.append(note)
        L.append("| level | " + " | ".join(h for _, h in cols) + " |")
        L.append("|---|" + "---|" * len(cols))
        for lv in LEVELS:
            L.append(f"| {lv} | " + " | ".join(fmt(mean_over_folds(lv, k), nd) for k, _ in cols) + " |")
    L.append(f"# Gate diagnostic: {res['tag']}")
    L.append(f"folds {folds}, {res['cases_per_fold']} test volumes per fold (0 = all), every "
             f"{res['slice_step']}. slice; mean over folds unless stated.")
    table("A. Gate magnitude", [("abs_dev", "|g-1|"), ("frac_over_0.1", ">0.1"), ("frac_over_0.5", ">0.5"),
                                ("p1", "p1"), ("p50", "p50"), ("p99", "p99"), ("skip_change", "skip change"),
                                ("frac_channels_over_0.1", "active ch"), ("spatial_sd", "spatial sd")])
    L.append("\n## B. Learned structuring elements (gate morphology)")
    L.append("| level | k | beta | eff. neighbours p10 / p50 / p90 (1 = one pixel, k*k = flat) | centre - off-centre p50 | SE range p50 |")
    L.append("|---|---|---|---|---|---|")
    for lv in LEVELS:
        se = [res["folds"][f]["se"][lv] for f in folds]
        mm = lambda k: float(np.mean([s[k] for s in se]))
        L.append(f"| {lv} | {se[0]['k']} | {se[0]['beta']:g} | {mm('eff_neigh_p10'):.2f} / {mm('eff_neigh_p50'):.2f} / "
                 f"{mm('eff_neigh_p90'):.2f} | {mm('centre_minus_off_p50'):+.3f} | {mm('se_range_p50'):.3f} |")
    table("C. Soft-morphology regime (1 = true max / min, 0 = plain average)",
          [("r_dil_p25", "dil r p25"), ("r_dil_p50", "dil r p50"), ("r_dil_p75", "dil r p75"),
           ("r_dil_maxlike", "dil >0.8"), ("r_dil_meanlike", "dil <0.2"), ("r_ero_p50", "ero r p50"),
           ("r_ero_maxlike", "ero >0.8"), ("r_ero_meanlike", "ero <0.2"), ("beta_contrast_p50", "beta*(max-mean) p50")],
          note="r on interior windows of a random 64x64 crop per slice. Check of the formula against the module's "
               "own dilation (max relative error): "
               + ", ".join(f"{lv} {max(res['folds'][f]['levels'][lv]['formula_err'] or 0 for f in folds):.1e}"
                           for lv in LEVELS))
    table("D. Hats", [("tophat_rel", "||TH||/||x||"), ("bottomhat_rel", "||BH||/||x||"),
                      ("th_ves_over_bg", "TH ves/bg"), ("th_tum_over_bg", "TH tum/bg"),
                      ("bh_ves_over_bg", "BH ves/bg"), ("bh_tum_over_bg", "BH tum/bg")],
          note="channel-mean hat on the class divided by that on background (fraction-weighted); > 1 = stronger on the class")
    table("E. Direction per channel (fraction-weighted; counts of channels, mean over folds)",
          [("ves_up", "ves up"), ("ves_down", "ves down"), ("ves_flat", "ves flat"), ("ves_ew_diff", "ves energy-w diff"),
           ("tum_up", "tum up"), ("tum_down", "tum down"), ("tum_flat", "tum flat"), ("tum_ew_diff", "tum energy-w diff"),
           ("ves_mean_gate", "gate@ves"), ("tum_mean_gate", "gate@tum"), ("bg_mean_gate", "gate@bg")], nd=2,
          note=f"up / down: mean gate on the class more than {DIFF} above / below background")
    L.append("\npure-block pixels (summed over folds): " + "; ".join(
        f"{lv} ves {sum(res['folds'][f]['levels'][lv]['pure_px']['ves'] for f in folds):,} "
        f"tum {sum(res['folds'][f]['levels'][lv]['pure_px']['tum'] for f in folds):,}" for lv in LEVELS))
    table("F. Separability from background (AUC on pure blocks; 0.5 = none, < 0.5 = lower gate on the class)",
          [("ves_auc_mean_gate", "ves AUC mean gate"), ("ves_auc_best_up", "ves best ch up"),
           ("ves_auc_best_down", "ves best ch down"), ("ves_n_auc_over_0.7", "ves #ch >0.7"),
           ("ves_n_auc_under_0.3", "ves #ch <0.3"), ("tum_auc_mean_gate", "tum AUC mean gate"),
           ("tum_auc_best_up", "tum best ch up"), ("tum_auc_best_down", "tum best ch down"),
           ("tum_n_auc_over_0.7", "tum #ch >0.7"), ("tum_n_auc_under_0.3", "tum #ch <0.3")],
          note="best channels among those with at least median skip energy")
    L.append("\n## G. Functional ablation (per-volume Dice over the slices used; mean over all volumes)")
    L.append("| condition | Vessel Dice | dVessel | Tumour Dice | dTumour | folds with dVessel < -0.01 | folds with dTumour < -0.01 |")
    L.append("|---|---|---|---|---|---|---|")
    allv = {c: [v for f in folds for v in res["folds"][f]["dice"][c]] for c, _ in conds}
    base_v = np.array(allv["full"])
    for c, _ in conds:
        arr = np.array(allv[c])
        dv, dt = np.nanmean(arr[:, 0] - base_v[:, 0]), np.nanmean(arr[:, 1] - base_v[:, 1])
        fold_dv = [np.nanmean(np.array(res["folds"][f]["dice"][c])[:, 0] - np.array(res["folds"][f]["dice"]["full"])[:, 0])
                   for f in folds]
        fold_dt = [np.nanmean(np.array(res["folds"][f]["dice"][c])[:, 1] - np.array(res["folds"][f]["dice"]["full"])[:, 1])
                   for f in folds]
        L.append(f"| {c} | {np.nanmean(arr[:, 0]):.4f} | {dv:+.4f} | {np.nanmean(arr[:, 1]):.4f} | {dt:+.4f} | "
                 f"{sum(x < -0.01 for x in fold_dv)}/{len(folds)} | {sum(x < -0.01 for x in fold_dt)}/{len(folds)} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suffix", required=True, help="tag suffix of the run, e.g. _ax_p512_b2_s1_fv_pc_ne")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--cases", type=int, default=10, help="test volumes per fold (first N, sorted); 0 = all")
    ap.add_argument("--slice-step", type=int, default=2, help="use every N-th slice of each volume")
    ap.add_argument("--batch", type=int, default=2, help="slices per forward pass (1 on CPU)")
    ap.add_argument("--ablations", choices=("all", "basic", "none"), default="all",
                    help="all: full + id@L + chmean@L (11 passes per slice); basic: full + id@L (6); none: 1")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random crops of section C")
    ap.add_argument("--out", default=os.path.join("logs", "gate_diag"))
    a = ap.parse_args()
    if ("_ax" in a.suffix) != (config.LAYOUT == "axial"):
        raise SystemExit(f"suffix {a.suffix!r} and LAYOUT={config.LAYOUT} disagree: set LAYOUT=axial for _ax runs")
    m = re.search(r"_s(\d+)", a.suffix)
    seed = int(m.group(1)) if m else 42
    tag = "grid_morph_self" + a.suffix
    pre = str(config.PREPROCESSED_DIR)
    with open(config.SPLITS_FILE, "rb") as fh:
        splits = pickle.load(fh)
    conds = conditions(a.ablations)
    gen = torch.Generator().manual_seed(a.seed)

    res = {"tag": tag, "cases_per_fold": a.cases, "slice_step": a.slice_step, "ablations": a.ablations, "folds": {}}
    for fold in a.folds:
        keys = sorted(splits[fold]["test"])
        keys = keys[:a.cases] if a.cases else keys
        t0 = time.time()
        print(f"\n== fold {fold}: {tag}_f{fold}_best.pth, {len(keys)} test volumes, {len(conds)} passes per slice ==",
              flush=True)
        model, device = infer_cases.load_model("morph_self", a.suffix, fold, seed)
        se = {lv: se_summary(getattr(model, lv).morph) for lv in LEVELS}
        stats, per_volume = run_fold(model, device, keys, pre, a, conds, gen)
        res["folds"][fold] = {"levels": {lv: stats[lv].summary() for lv in LEVELS}, "se": se,
                              "dice": per_volume, "cases": keys}
        print(f"   fold {fold} done in {(time.time() - t0) / 60:.1f} min", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    text = report(res, conds)
    print("\n" + text)
    os.makedirs(a.out, exist_ok=True)
    md = os.path.join(a.out, f"{tag}_full.md")
    with open(md, "w") as fh:
        fh.write(text + "\n")
    with open(os.path.join(a.out, f"{tag}_full.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(f"\nwrote {md} and {tag}_full.json")


if __name__ == "__main__":
    main()
