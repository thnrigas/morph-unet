"""Read-only measurements of ctx and ctx_lin gates during training.

Sample the same spatial positions for TH, BH and g with a private RNG. Recompute
the two projections and gates in FP32, retaining the shared bias when dropping
either branch. Record gradients before clipping. Epoch 0 is the first batch
before any update. Epochs 1+ contain only the scheduled steps.

ctx:     q = psi(relu(a + d + b))    ctx_lin: q = a + d + b  (a = W_h [TH; BH], d = W_g g)
For ctx_lin the logit splits exactly into the morphology and decoder terms; it has no ReLU
and no psi, so relu_active_frac, relu_switch_g_frac and grad_rms_psi stay blank.
"""
import contextlib
import csv
import math
import os
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from networks.morph_attention import MorphAttentionGate

METRICS = ("rms_th", "rms_bh", "rms_g", "rms_h_proj", "rms_g_proj",
           "grad_rms_wh", "grad_rms_wg", "grad_rms_psi",
           "relu_active_frac", "relu_switch_g_frac", "logit_mean", "logit_std",
           "gate_mean", "gate_std", "gate_abs_dev", "sat_low_frac", "sat_high_frac",
           "delta_decoder", "delta_morph")
GRAD_COUNTS = ("n_grad_steps_wh", "n_grad_steps_wg", "n_grad_steps_psi")
REGIONS = ("background", "vessel", "tumour")
REGION_METRICS = ("n_positions", "n_images", "coverage", "rms_h_proj", "rms_g_proj", "relu_switch_g_frac",
                  "gate_mean", "gate_abs_dev", "delta_decoder", "delta_morph")
FIELDS = (("epoch", "level", "n_steps", "n_positions", "diag_every", "diag_pixels", "beta") + METRICS
          + GRAD_COUNTS + tuple(f"{region}_{key}" for region in REGIONS for key in REGION_METRICS))

# per-step sums over the sampled elements (positions x channels), accumulated in this order
_SUMS = ("th2", "bh2", "g2", "a2", "d2", "active", "switch", "q", "q2",
         "alpha", "alpha2", "absdev", "low", "high", "ddec", "dmorph")
_MASK32 = 0xFFFFFFFF


class GateTrainDiag:
    def __init__(self, model, every, pixels=256, seed=0, fold=0, csv_path=None, verbose=True):
        if int(every) <= 0:
            raise ValueError(f"every must be > 0 (got {every}); 0 means no diagnostics, so do not build one")
        if int(pixels) <= 0:
            raise ValueError(f"pixels must be > 0 (got {pixels})")
        self.every, self.pixels = int(every), int(pixels)
        self.seed, self.fold = int(seed), int(fold)
        self.csv_path = os.fspath(csv_path) if csv_path is not None else None
        self.verbose = verbose
        self.gates = {}
        for name, m in model.named_modules():
            if isinstance(m, MorphAttentionGate) and m.source in ("ctx", "ctx_lin"):
                self.gates[name or "gate"] = m
        if not self.gates:
            raise ValueError("the model has no ctx / ctx_lin gates (MorphAttentionGate with source='ctx' or "
                             "'ctx_lin')")
        self.levels = sorted(self.gates)
        self._level_index = {lvl: i for i, lvl in enumerate(self.levels)}
        self._handles = [self._first(self.gates[lvl]).register_forward_hook(self._make_hook(lvl))
                         for lvl in self.levels]
        self._armed = False
        self._epoch, self._step = 0, 0
        self._rows = []
        self._reset()

    @staticmethod
    def _first(gate):
        """The 1x1 conv whose input is cat[TH, BH, g]: `ctx_in` for ctx, the single `gate` conv for ctx_lin."""
        return gate.ctx_in if gate.source == "ctx" else gate.gate

    def _reset(self):
        self._acc = {}                             # level -> device tensor of the _SUMS
        self._gacc = {}                            # level -> device tensor: sum of squared grads (wh, wg, psi)
        self._n_steps = {lvl: 0 for lvl in self.levels}
        # Rows: uniform, pure background, vessel, tumour. Columns: positions, images, summed mask coverage.
        self._counts = {lvl: np.zeros((4, 3)) for lvl in self.levels}
        self._n_grad = {lvl: [0, 0, 0] for lvl in self.levels}

    def begin_epoch(self, epoch):
        self._epoch = int(epoch)
        self._reset()

    def wants(self, step):
        return (self._epoch == 1 and step == 1) or step % self.every == 0

    def arm(self, step, target=None):
        # The loader already has the augmented labels on CPU. No GPU synchronisation.
        self._masks = None
        if target is not None:
            labels = target.detach().cpu().reshape(len(target), 1, *target.shape[-2:]).numpy()
            self._masks = labels == np.array([1, 2], dtype=labels.dtype)[:, None, None]
        self._step = int(step)
        self._seen = set()
        self._armed = True

    def disarm(self):
        # A checkpoint may recompute the forward during backward.
        self._masks = None
        self._armed = False

    def after_backward(self):
        """Read the actual full-batch weight gradients before clipping."""
        for lvl in self._seen:
            gate = self.gates[lvl]
            C = gate.gate.weight.shape[0]
            gw = self._first(gate).weight.grad
            gp = gate.gate.weight.grad if gate.source == "ctx" else None   # ctx_lin has no psi
            parts, valid = [], self._n_grad[lvl]
            if gw is not None:
                g2 = gw.detach().float().reshape(C, 3 * C).square()
                parts += [g2[:, :2 * C].sum(), g2[:, 2 * C:].sum()]
                valid[0] += 1
                valid[1] += 1
            else:
                parts += [torch.zeros((), device=gate.gate.weight.device)] * 2
            if gp is not None:
                parts.append(gp.detach().float().square().sum())
                valid[2] += 1
            else:
                parts.append(torch.zeros((), device=gate.gate.weight.device))
            v = torch.stack(parts).to(self._acc_dtype(parts[0].device))
            self._gacc[lvl] = v if lvl not in self._gacc else self._gacc[lvl] + v
        if self._epoch == 1 and self._step == 1:
            self._report(0, beta=float(next(iter(self.gates.values())).morph.beta))
            if self.every != 1:   # N=1 also includes this step in its regular mean.
                self._reset()

    def _make_hook(self, lvl):
        def hook(module, inputs, output):
            if self._armed and lvl not in self._seen:
                self._seen.add(lvl)
                self._record(lvl, inputs[0])
        return hook

    @staticmethod
    def _acc_dtype(device):
        return torch.float32 if device.type == "mps" else torch.float64

    def _positions(self, lvl, B, H, W):
        """Keep the uniform estimate independent of the two foreground quotas."""
        rng = np.random.default_rng([self.seed & _MASK32, self.fold & _MASK32, self._epoch,
                                     self._step, self._level_index[lvl]])
        hw = H * W
        n = min(self.pixels, hw)
        quota = n // 4 if self._masks is not None and n < hw else 0
        uniform = n - 2 * quota
        idx = np.zeros((B, n), dtype=np.int64)
        idx[:, :uniform] = np.arange(hw) if n == hw else rng.integers(hw, size=(B, uniform))
        masks = np.zeros((4, B, n), dtype=bool)
        masks[0, :, :uniform] = True
        counts = self._counts[lvl]
        if self._masks is not None:
            # Average pool each binary mask independently so even a one-pixel vessel survives.
            h, w = self._masks.shape[-2:]
            areas = self._masks.reshape(B, 2, H, h // H, W, w // W)
            areas = areas.mean(axis=(3, 5), dtype=np.float32).reshape(B, 2, hw)
            for i, pair in enumerate(areas):
                masks[1, i, :uniform] = ~pair[:, idx[i, :uniform]].any(axis=0)
                for j, area in enumerate(pair):
                    if quota:
                        cells = np.flatnonzero(area)
                        if not len(cells):
                            continue  # unused slots carry zero weight in every reduction
                        start = uniform + j * quota
                        slots = slice(start, start + quota)
                        idx[i, slots] = rng.choice(cells, quota, replace=len(cells) < quota)
                    else:
                        slots = area[idx[i]] > 0
                    masks[2 + j, i, slots] = True
                    counts[2 + j, 2] += area[idx[i, slots]].sum()
        counts[:, 0] += masks.sum(axis=(1, 2))
        counts[:, 1] += masks.any(axis=2).sum(axis=1)
        counts[1, 2] = counts[1, 0]
        return torch.from_numpy(idx), torch.from_numpy(masks.reshape(4, -1))

    def _record(self, lvl, cat):
        gate = self.gates[lvl]
        with torch.no_grad(), torch.autocast(cat.device.type, enabled=False):
            B, C3, H, W = cat.shape
            C, hw = C3 // 3, H * W
            idx, masks = self._positions(lvl, B, H, W)
            n = idx.shape[1]
            idx = idx.to(cat.device, non_blocking=True)
            s = torch.gather(cat.detach().reshape(B, C3, hw), 2, idx.unsqueeze(1).expand(B, C3, n))
            s = s.transpose(1, 2).reshape(B * n, C3).float()            # [B*n, 3C] samples, FP32
            first = self._first(gate)
            w = first.weight.detach().float().reshape(C, C3)
            b = first.bias.detach().float()
            h, gs = s[:, :2 * C], s[:, 2 * C:]
            a = F.linear(h, w[:, :2 * C])
            d = F.linear(gs, w[:, 2 * C:])
            ab = a + b
            t = ab + d
            if gate.source == "ctx":
                wp = gate.gate.weight.detach().float().reshape(C, C)
                bp = gate.gate.bias.detach().float()
                q = F.linear(torch.relu(t), wp, bp)
                q_no_g = F.linear(torch.relu(ab), wp, bp)
                q_no_h = F.linear(torch.relu(d + b), wp, bp)
                on = t > 0
                switch = on ^ (ab > 0)
            else:   # ctx_lin: the logit is t itself; no ReLU (its two columns are left blank in the report)
                q, q_no_g, q_no_h = t, ab, d + b
                on = switch = torch.zeros_like(t, dtype=torch.bool)
            alpha = 2.0 * torch.sigmoid(q)
            alpha_no_g = 2.0 * torch.sigmoid(q_no_g)
            alpha_no_h = 2.0 * torch.sigmoid(q_no_h)
            dt = self._acc_dtype(s.device)
            # Project the sampled features just once. Reduce per-position statistics by region.
            values = torch.stack([x.sum(1) for x in (
                h[:, :C].square(), h[:, C:].square(), gs.square(), a.square(), d.square(),
                on, switch, q, q.square(), alpha, alpha.square(), (alpha - 1.0).abs(),
                alpha < 0.1, alpha > 1.9, (alpha - alpha_no_g).abs(), (alpha - alpha_no_h).abs())], dim=1)
            v = masks.to(cat.device, dtype=dt, non_blocking=True) @ values.to(dt)
        self._acc[lvl] = v if lvl not in self._acc else self._acc[lvl] + v
        self._n_steps[lvl] += 1

    def end_epoch(self, epoch, beta=None):
        rows = self._report(epoch, beta)
        self._reset()
        return rows

    def _report(self, epoch, beta):
        levels = [lvl for lvl in self.levels if self._n_steps[lvl] > 0]
        if not levels:
            return []
        dev = self._acc[levels[0]].device
        gz = torch.zeros(3, dtype=self._acc_dtype(dev), device=dev)
        packed = torch.stack([torch.cat([self._acc[lvl].flatten(), self._gacc.get(lvl, gz).to(gz.dtype)])
                              for lvl in levels]).cpu().double().numpy()
        rows = []
        for lvl, vec in zip(levels, packed):
            sums = vec[:-3].reshape(4, len(_SUMS))
            s = dict(zip(_SUMS, sums[0]))
            gsum = vec[-3:]
            C = self.gates[lvl].gate.weight.shape[0]
            counts = self._counts[lvl]
            n_pos = int(counts[0, 0])
            E = n_pos * C
            mean = lambda key: s[key] / E                                      # noqa: E731
            rms = lambda key: math.sqrt(max(s[key], 0.0) / E)                  # noqa: E731
            std = lambda m, key2: math.sqrt(max(s[key2] / E - m * m, 0.0))     # noqa: E731
            q_mean, a_mean = mean("q"), mean("alpha")
            nv = self._n_grad[lvl]
            elems = (2 * C * C, C * C, C * C)
            grad = [math.sqrt(max(gsum[i], 0.0) / (nv[i] * elems[i])) if nv[i] else None for i in range(3)]
            relu = self.gates[lvl].source == "ctx"   # ctx_lin has no ReLU: blank instead of a misleading 0
            rows.append({
                "epoch": int(epoch), "level": lvl, "n_steps": self._n_steps[lvl], "n_positions": n_pos,
                "diag_every": self.every, "diag_pixels": self.pixels, "beta": beta,
                "rms_th": rms("th2"), "rms_bh": rms("bh2"), "rms_g": rms("g2"),
                "rms_h_proj": rms("a2"), "rms_g_proj": rms("d2"),
                "grad_rms_wh": grad[0], "grad_rms_wg": grad[1], "grad_rms_psi": grad[2],
                "relu_active_frac": mean("active") if relu else None,
                "relu_switch_g_frac": mean("switch") if relu else None,
                "logit_mean": q_mean, "logit_std": std(q_mean, "q2"),
                "gate_mean": a_mean, "gate_std": std(a_mean, "alpha2"), "gate_abs_dev": mean("absdev"),
                "sat_low_frac": mean("low"), "sat_high_frac": mean("high"),
                "delta_decoder": mean("ddec"), "delta_morph": mean("dmorph"),
                "n_grad_steps_wh": nv[0], "n_grad_steps_wg": nv[1], "n_grad_steps_psi": nv[2]})
            for name, vec_region, (n, images, coverage) in zip(REGIONS, sums[1:], counts[1:]):
                rows[-1][f"{name}_n_positions"] = int(n)
                rows[-1][f"{name}_n_images"] = int(images)
                if n:
                    m = dict(zip(_SUMS, vec_region / (n * C)))
                    rows[-1].update({
                        f"{name}_coverage": coverage / n,
                        f"{name}_rms_h_proj": math.sqrt(m["a2"]),
                        f"{name}_rms_g_proj": math.sqrt(m["d2"]),
                        f"{name}_relu_switch_g_frac": m["switch"] if relu else None,
                        f"{name}_gate_mean": m["alpha"],
                        f"{name}_gate_abs_dev": m["absdev"],
                        f"{name}_delta_decoder": m["ddec"],
                        f"{name}_delta_morph": m["dmorph"]})
        if self.csv_path is not None:
            self._rows = [r for r in self._rows if int(r["epoch"]) != int(epoch)] + rows
            self._write()
        if self.verbose:
            print(summary_line(rows, self.csv_path), flush=True)
        return rows

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        self._armed = False

    def prepare_csv(self, resumed, start_epoch):
        """Keep completed epochs on resume. Back up incompatible or fresh-run files."""
        self._rows = []
        path = self.csv_path
        if not path or not os.path.exists(path):
            return
        if resumed:
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames == list(FIELDS):
                    self._rows = [r for r in reader if None not in r and None not in r.values()
                                  and r["epoch"].isdigit() and int(r["epoch"]) < start_epoch]
                    self._write()
                    return
        aside = f"{os.path.splitext(path)[0]}.prev-{time.time_ns()}.csv"
        os.replace(path, aside)
        if self.verbose:
            print(f"  moved previous gate diagnostics to {aside}")

    def _write(self):
        path = self.csv_path
        folder = os.path.dirname(os.path.abspath(path))
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", newline="", dir=folder, delete=False) as f:
                tmp = f.name
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(self._rows)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except OSError as e:
            if tmp:
                with contextlib.suppress(OSError):
                    os.remove(tmp)
            if self.verbose:
                print(f"  !! gate diagnostics: could not write {path} ({e}); the rows stay in memory and are "
                      f"written again after the next epoch", flush=True)


def summary_line(rows, csv_path=None):
    """One short line per epoch: per level the two deltas, the active ReLU fraction and the saturation."""
    if not rows:
        return "  gate diag: no samples"
    r0 = rows[0]
    if r0["epoch"] == 0:
        return "  gate diag before first update | " + " | ".join(
            f"{r['level']} RMS(h) {r['rms_h_proj']:.4g} RMS(g) {r['rms_g_proj']:.4g}" for r in rows)
    def relu(r):
        return "" if r["relu_active_frac"] is None else f" relu {r['relu_active_frac']:.2f}"
    parts = [f"{r['level']} dec {r['delta_decoder']:.4f} morph {r['delta_morph']:.4f}{relu(r)} "
             f"sat {r['sat_low_frac']:.3f}/{r['sat_high_frac']:.3f}" for r in rows]
    where = f" -> {os.path.basename(csv_path)}" if csv_path else ""
    return (f"  gate diag ep {r0['epoch']} ({r0['n_steps']} steps, {r0['n_positions']} uniform positions/level, "
            f"vessel {r0['vessel_n_positions']} tumour {r0['tumour_n_positions']} at {r0['level']}): "
            + " | ".join(parts) + where)
