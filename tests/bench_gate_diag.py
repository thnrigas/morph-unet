"""Cost of the ctx gate training diagnostics (a script, not a test; needs a CUDA GPU and the training environment).

    python -u tests/bench_gate_diag.py                                  # 250 steps x 3 repeats per side
    python -u tests/bench_gate_diag.py --steps 500 --repeats 5          # longer, for a tighter estimate

The SAME ctx model (MorphAttentionUNet, config none, fs 64, attn_src ctx) is trained with the diagnostics off and on
(--every 50 --pixels 256 by default) at the grid's training size: batch 2, 512x512, bf16 autocast, Dice + CE, Adam
with the SE parameter group, gradient clipping 5, the fused CUDA kernels and the default checkpointing. Every
measurement starts from the same weights and optimizer state and runs --steps steps of train_eval.run_epoch over the
same synthetic batches (prepared in pinned memory, so no data loading is timed); "on" also includes the end-of-epoch
flush (one CSV written to a temp folder).

Not timed: the CUDA extension build, a warm-up of both sides, validation and checkpoint saves. The order of the two
sides alternates between repeats, CUDA is synchronised only at the timing boundaries, and the peak memory counters are
reset for each measurement. Reported: time per side (mean +- std over the repeats), ms per step, peak VRAM and the
overhead 100*(time_on/time_off - 1), also per (off, on) pair. The target is < 1%; a result within the noise of the
pairs is reported as such. The MAC share of the diagnostics is not a time measurement and is not reported.
"""
import argparse
import copy
import os
import statistics
import sys
import tempfile
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import train_eval as te  # noqa: E402
from loss_functions.dice_loss import SoftDiceLoss  # noqa: E402
from networks import morph_cuda  # noqa: E402
from networks.morph_attention import MorphAttentionUNet  # noqa: E402
from utilities.gate_train_diag import GateTrainDiag  # noqa: E402


def make_batches(n, batch, size, seed=0):
    """n distinct synthetic batches in the loader's format (batch["data"][0] is [b, 1, H, W]), pinned."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        img = torch.randn(1, batch, 1, size, size, generator=gen)
        seg = torch.randint(0, 3, (1, batch, 1, size, size), generator=gen, dtype=torch.uint8)
        out.append({"data": img.pin_memory(), "seg": seg.pin_memory()})
    return out


def build(dev, fs, lr=2e-4, se_lr_mult=10.0):
    """The ctx arm as train_eval.py builds it (Adam, the SE tensors in their own group at lr * se_lr_mult)."""
    torch.manual_seed(0)
    net = MorphAttentionUNet(num_classes=3, in_channels=1, fs=fs, k=5, config="none", attn_src="ctx").to(dev)
    se = [p for n, p in net.named_parameters() if n.endswith(".se")]
    ids = {id(p) for p in se}
    opt = torch.optim.Adam([{"params": [p for p in net.parameters() if id(p) not in ids], "lr": lr},
                            {"params": se, "lr": lr * se_lr_mult}])
    return net, opt


def measure(dev, net, opt, init, batches, steps, diag_kw, tmp, losses):
    """Seconds for `steps` training steps (+ the end-of-epoch flush when the diagnostics are on), peak GB."""
    net.load_state_dict(init["model"])
    opt.load_state_dict(init["opt"])
    loader = [batches[i % len(batches)] for i in range(steps)]
    diag = None
    if diag_kw is not None:
        path = os.path.join(tmp, f"bench_{time.time_ns()}_gate_diag.csv")
        diag = GateTrainDiag(net, csv_path=path, verbose=False, **diag_kw)
        diag.begin_epoch(2)  # steady-state cost, excluding the one-off initial snapshot
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    te.run_epoch(net, loader, dev, losses[0], losses[1], opt, grad_clip=5.0, gate_diag=diag)
    if diag is not None:
        diag.end_epoch(2, beta=10.0)
    torch.cuda.synchronize(dev)
    dt = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    if diag is not None:
        diag.close()
    return dt, peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=250, help="training steps per measurement (a multiple of --every)")
    ap.add_argument("--repeats", type=int, default=3, help="measurements per side, alternating the order")
    ap.add_argument("--warmup", type=int, default=50, help="untimed steps per side before the measurements")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fs", type=int, default=64)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--pixels", type=int, default=256)
    ap.add_argument("--distinct-batches", type=int, default=10)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA GPU")
    if a.steps <= 0 or a.steps % a.every:
        sys.exit(f"--steps ({a.steps}) must be a positive multiple of --every ({a.every})")
    if a.warmup < a.every:
        sys.exit(f"--warmup ({a.warmup}) must reach one diagnostic step (>= --every {a.every})")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True           # as train_eval.py on CUDA
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    net, opt = build(dev, a.fs)
    init = {"model": copy.deepcopy(net.state_dict()), "opt": copy.deepcopy(opt.state_dict())}
    batches = make_batches(a.distinct_batches, a.batch, a.size)
    losses = (SoftDiceLoss(batch_dice=True, do_bg=False), torch.nn.CrossEntropyLoss())
    diag_kw = dict(every=a.every, pixels=a.pixels)
    print(f"ctx gate diagnostics cost on {torch.cuda.get_device_name(dev)} | fused morph CUDA kernels: "
          f"{morph_cuda.cuda_morph_available(torch.empty(1, device=dev))} | B={a.batch} {a.size}x{a.size} fs={a.fs} "
          f"bf16 | {a.steps} steps per measurement, diagnostics every {a.every} steps, {a.pixels} positions | "
          f"{a.repeats} repeats per side", flush=True)

    with tempfile.TemporaryDirectory(prefix="bench_gate_diag_") as tmp:
        for kw in (None, diag_kw):                          # warm-up: extension build, cuDNN autotune, allocator
            measure(dev, net, opt, init, batches, a.warmup, kw, tmp, losses)
        times = {"off": [], "on": []}
        peaks = {"off": [], "on": []}
        for r in range(a.repeats):
            for side in (("off", "on") if r % 2 == 0 else ("on", "off")):
                dt, peak = measure(dev, net, opt, init, batches, a.steps, diag_kw if side == "on" else None, tmp,
                                   losses)
                times[side].append(dt)
                peaks[side].append(peak)
                print(f"  repeat {r + 1}/{a.repeats} {side:3s}: {dt:8.2f} s ({1e3 * dt / a.steps:7.1f} ms/step), "
                      f"peak {peak:.2f} GB", flush=True)

    def ms(v):
        return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else float("nan"))

    print()
    for side in ("off", "on"):
        m, s = ms(times[side])
        print(f"  diagnostics {side:3s}: {m:8.2f} +- {s:.2f} s  ({1e3 * m / a.steps:.1f} ms/step), "
              f"peak VRAM {max(peaks[side]):.2f} GB")
    overhead = 100.0 * (statistics.mean(times["on"]) / statistics.mean(times["off"]) - 1.0)
    pairs = [100.0 * (on / off - 1.0) for on, off in zip(times["on"], times["off"])]
    pm, ps = ms(pairs)
    print(f"  overhead 100*(on/off - 1): {overhead:+.2f}% | per pair {', '.join(f'{p:+.2f}%' for p in pairs)} "
          f"(mean {pm:+.2f}%, sd {ps:.2f}%)")
    if len(pairs) > 1 and abs(pm) < 2 * ps / len(pairs) ** 0.5:
        print("  verdict: within the noise of the pairs; more --repeats or --steps would tighten it")
    elif pm < 1.0:
        print("  verdict: below the 1% target")
    else:
        print("  verdict: above the 1% target: check for synchronisations and full-tensor copies first, then try "
              "sparser sampling (a larger --every or a smaller --pixels)")


if __name__ == "__main__":
    main()
