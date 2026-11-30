"""Speed / memory benchmark of the fused kernels vs the original PyTorch code (a script, not a test).

    python -u tests/bench.py

fwd+bwd under bf16 autocast at training size (B=16, 128x128). Both sides always run at the SAME batch: if the PyTorch
reference runs out of memory the batch is halved for both (marked *); OOM means it does not fit even at batch 1 and
CUDA is timed alone. speed and mem are PyTorch / CUDA ratios (higher = better for CUDA).
"""
import contextlib
import gc
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from networks.UNET import UNet  # noqa: E402
from networks.morph_attention import MorphAttentionUNet  # noqa: E402
from networks.morph_block import MorphBankUNet  # noqa: E402
from networks.morph_unet import MorphUNet, SoftMorph2d, StrictMorph2d  # noqa: E402
from tests.helpers import force_pytorch_fallback  # noqa: E402

OOM = tuple({getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError), torch.cuda.OutOfMemoryError})


def step(mod, x):
    mod.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = mod(x)
    out.float().mean().backward()


def time_one(dev, ctx, build, x, iters, warmup=3):
    """(ms per fwd+bwd, peak MB), or None if it runs out of memory."""
    mod, res = None, None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        with ctx():
            mod = build().to(dev).train()
            for _ in range(warmup):
                step(mod, x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            for _ in range(iters):
                step(mod, x)
            torch.cuda.synchronize()
            res = ((time.perf_counter() - t0) / iters * 1e3, torch.cuda.max_memory_allocated(dev) / 2**20)
    except OOM:
        res = None
    del mod                                   # free outside the except block
    gc.collect()
    torch.cuda.empty_cache()
    return res


def fmt(r):
    return f"{r[0]:8.1f} ms {r[1]:7.0f} MB" if r else f"{'OOM':>22s}"


def bench(dev, label, build, shape, iters=10, x_grad=False):
    B = shape[0]
    b, pt, cu = B, None, None
    while b >= 1:                              # same batch for both sides; halve until PyTorch fits
        x = torch.randn((b,) + tuple(shape[1:]), device=dev, requires_grad=x_grad)
        pt = time_one(dev, force_pytorch_fallback, build, x, iters)
        x.grad = None                          # don't carry the reference run's grad buffer into the CUDA run
        cu = time_one(dev, contextlib.nullcontext, build, x, iters) if pt else None
        del x
        if pt and cu:
            break
        b //= 2
    if not (pt and cu):                        # PyTorch never fits: time CUDA alone
        pt, b = None, B
        while b >= 1:
            x = torch.randn((b,) + tuple(shape[1:]), device=dev, requires_grad=x_grad)
            cu = time_one(dev, contextlib.nullcontext, build, x, iters)
            del x
            if cu:
                break
            b //= 2
    note = (f"B={b}" + ("*" if b != B else "")) if b >= 1 else "-"
    speed = f"{pt[0] / cu[0]:5.2f}x" if (pt and cu) else "    -"
    mem = f"{pt[1] / cu[1]:5.1f}x" if (pt and cu) else "    -"
    print(f"{label:40s} {note:>6s} | {fmt(pt)} | {fmt(cu)} | {speed} | {mem}", flush=True)


def main():
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA GPU")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    print(f"Benchmark on {torch.cuda.get_device_name(0)} (fwd+bwd, bf16 autocast)")
    print(f"{'workload':40s} {'batch':>6s} | {'PyTorch (unfold)':>22s} | {'fused CUDA':>22s} | speed |   mem")
    print("-" * 112)

    # single layers
    for k in (3, 5, 7):
        bench(dev, f"SoftMorph2d layer (C=64, 128x128, k={k})", lambda k=k: SoftMorph2d(64, k=k),
              (16, 64, 128, 128), 20, True)
    bench(dev, "StrictMorph2d layer (32->32, 128x128, k=5)", lambda: StrictMorph2d(32, 32, k=5),
          (16, 32, 128, 128), 5, True)

    # whole models, training size
    specs = ["tophat:3", "bottomhat:2", "gradient:1", "hdome:0.1", "leveltophat:3.0"]
    img = (16, 1, 128, 128)

    def morph(**kw):
        return lambda: MorphUNet(num_classes=3, in_channels=1, **kw)

    bench(dev, "MorphBankUNet (5 ops, k=11)",
          lambda: MorphBankUNet(UNet(num_classes=3, in_channels=1 + len(specs)), specs, k=11), img)
    bench(dev, "MorphUNet balanced fast k=5", morph(config="balanced", impl="fast", k=5), img)
    bench(dev, "MorphUNet heavy fast k=5", morph(config="heavy", impl="fast", k=5), img)
    bench(dev, "MorphUNet heavy fast k=3", morph(config="heavy", impl="fast", k=3), img)
    bench(dev, "MorphUNet balanced half k=5", morph(config="balanced", impl="fast", k=5, half_morph=True), img)
    bench(dev, "MorphUNet heavy convmpm k=3", morph(config="heavy", impl="convmpm", k=3), img)
    bench(dev, "MorphUNet balanced paper k=5 (ckpt)", morph(config="balanced", impl="paper", k=5, checkpoint=True),
          img, 5)
    bench(dev, "MorphUNet balanced paper k=5 (no ckpt)",
          morph(config="balanced", impl="paper", k=5, checkpoint=False), img, 5)
    bench(dev, "MorphAttentionUNet balanced k=3",
          lambda: MorphAttentionUNet(num_classes=3, in_channels=1, config="balanced", k=3), img)
    bench(dev, "MorphAttentionUNet none (gates only) k=3",
          lambda: MorphAttentionUNet(num_classes=3, in_channels=1, config="none", k=3), img)
    print("\n* = batch halved so the PyTorch reference fits (both sides run at that batch)")


if __name__ == "__main__":
    main()
