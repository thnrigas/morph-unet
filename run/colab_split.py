"""On the Colab VM, from the repo root: split one HepaticVessel training epoch into the time spent WAITING for the
data loader (next batch + host-to-device copy) and the GPU COMPUTE time (forward, backward, clip, optimizer step,
loss.item()), for the plain U-Net and for morph attention with and without the fused kernels; plus one validation
pass each. Same loaders, batch size, Dice + CE loss, Adam, grad clipping and bf16 autocast as train_eval.py.

    python3 -u run/colab_split.py          (zsh run/colab-run.zsh split)

One full epoch (iters_per_epoch steps) per model from the same loader, the first 3 steps of each are warm-up
(cuDNN autotuning) and not counted. The loader's worker processes run ahead and cache batches, exactly as in
training, so "wait" is the time the GPU loop actually stalls on data, not the loader's raw cost."""
import contextlib
import os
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
from networks.UNET import UNet                                        # noqa: E402
from networks.morph_attention import MorphAttentionUNet               # noqa: E402
from tests.helpers import force_pytorch_fallback                      # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True                          # as train_eval.py
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
dev = torch.device("cuda")
HP = config.HP
WARMUP = 3

args = SimpleNamespace(fold=0, train_cases=0, static_dir=None, static_channels=0, patch_size=HP["patch_size"],
                       batch_size=HP["batch_size"], num_workers=min(os.cpu_count() or 1, 16),
                       fg_fraction=HP["fg_fraction"], iters_per_epoch=HP["iters_per_epoch"], test_only=False,
                       val_cases=HP["val_cases"], seed=42, val_batch=HP["val_batch"])
t0 = time.time()
train_loader, val_loader, _, in_ch = te.build_loaders(args)
print(f"{config.TASK}: loaders ready in {time.time() - t0:.0f} s | {args.num_workers} workers, batch "
      f"{args.batch_size}, patch {args.patch_size}, {args.iters_per_epoch} steps/epoch | {os.cpu_count()} CPUs | "
      f"{torch.cuda.get_device_name(0)}", flush=True)
dice_loss, ce_loss = SoftDiceLoss(batch_dice=True, do_bg=False), torch.nn.CrossEntropyLoss()


def one_epoch(model, fallback):
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"])
    model.train()
    wait = comp = 0.0
    n = 0
    with (force_pytorch_fallback() if fallback else contextlib.nullcontext()):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for step, batch in enumerate(train_loader):
            data = batch["data"][0].float().to(dev, non_blocking=True)
            target = batch["seg"][0].long().to(dev, non_blocking=True)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(data)
                loss = dice_loss(F.softmax(pred, dim=1), target.squeeze()) + ce_loss(pred, target.squeeze())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), HP["grad_clip"])
            opt.step()
            loss.item()                                               # syncs, as train_eval.py does
            t2 = time.perf_counter()
            if step >= WARMUP:
                wait += t1 - t
                comp += t2 - t1
                n += 1
            t = t2
        tv = time.perf_counter()
        te.run_val_dice(model, val_loader, dev, config.NUM_CLASSES)
        val = time.perf_counter() - tv
    return n, wait, comp, val


models = [
    ("unet (plain U-Net)", lambda: UNet(num_classes=config.NUM_CLASSES, in_channels=in_ch), False),
    ("morph attention, CUDA kernels", lambda: MorphAttentionUNet(num_classes=config.NUM_CLASSES, in_channels=in_ch,
                                                                 config="none", k=3, attn_warm=0.0), False),
    ("morph attention, PyTorch", lambda: MorphAttentionUNet(num_classes=config.NUM_CLASSES, in_channels=in_ch,
                                                            config="none", k=3, attn_warm=0.0), True),
]
rows = []
for name, build, fallback in models:
    torch.manual_seed(42)
    model = build().to(dev)
    n, wait, comp, val = one_epoch(model, fallback)
    steps = args.iters_per_epoch
    rows.append((name, wait / n * 1e3, comp / n * 1e3, val))
    print(f"\n{name}: {n} timed steps\n"
          f"  waiting for data  {wait / n * 1e3:7.1f} ms/step  ({wait / (wait + comp):4.0%} of the step time)\n"
          f"  GPU compute       {comp / n * 1e3:7.1f} ms/step\n"
          f"  -> training part of an epoch ({steps} steps) ~ {(wait + comp) / n * steps:6.1f} s, of which "
          f"{wait / n * steps:5.1f} s waiting for data\n"
          f"  validation pass   {val:7.1f} s  (train_eval.py runs it every 3rd epoch)", flush=True)
    del model
    torch.cuda.empty_cache()

print("\nsummary (ms per training step)")
print(f"  {'model':32s} {'wait':>8s} {'compute':>8s} {'total':>8s} | validation")
for name, w, c, v in rows:
    print(f"  {name:32s} {w:8.1f} {c:8.1f} {w + c:8.1f} | {v:6.1f} s")
