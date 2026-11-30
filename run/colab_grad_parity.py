"""On the Colab VM, from the repo root: forward AND backward of the trained attention-grid model on one real
HepaticVessel training batch, fused CUDA kernels vs the original PyTorch code (MORPH_NO_CUDA path).

    python3 -u run/colab_grad_parity.py <tag> <self|cross>     (called by colab_grid_train.sh after the test)

Same weights (<tag>_f0_best.pth), same batch, the same Dice + CE loss as train_eval.py; one forward + backward per
case, so there is no accumulation over training steps: the two implementations may only differ by rounding.
  float64            CUDA vs PyTorch: must agree to ~1e-12 (identical maths)
  float32 (TF32 off) both vs the float64 result: the CUDA error should be no larger than PyTorch's own
  bf16 autocast      as in training, both vs float64 (bf16 rounding, informative)
Reported: loss, output and the gradient of every parameter (relative norm errors), worst parameter tensor."""
import contextlib
import copy
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
os.environ.setdefault("TASK", "Task08_HepaticVessel")
os.environ.setdefault("DATA_DIR", "/content/data/Task08_HepaticVessel")

import torch                                                          # noqa: E402
import torch.nn.functional as F                                       # noqa: E402

import config                                                         # noqa: E402
import train_eval as te                                               # noqa: E402
from loss_functions.dice_loss import SoftDiceLoss                     # noqa: E402
from networks.morph_attention import MorphAttentionUNet               # noqa: E402
from tests.helpers import force_pytorch_fallback, rel_err             # noqa: E402

tag, src = sys.argv[1], sys.argv[2]
torch.backends.cuda.matmul.allow_tf32 = False                         # exact fp32 on both sides
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda")
HP = config.HP
res = os.path.join("results", config.TASK)
ckpt = next(p for p in (f"{res}/{tag}_f0_best.pth", f"{res}/{tag}_f0_last.pth") if os.path.exists(p))

# one real training batch, from the same loader train_eval.py uses
args = SimpleNamespace(fold=0, train_cases=0, static_dir=None, static_channels=0, patch_size=HP["patch_size"],
                       batch_size=HP["batch_size"], num_workers=2, fg_fraction=HP["fg_fraction"],
                       iters_per_epoch=HP["iters_per_epoch"], test_only=False, val_cases=HP["val_cases"], seed=42,
                       val_batch=HP["val_batch"])
train_loader, _, _, in_ch = te.build_loaders(args)
batch = next(iter(train_loader))
x = batch["data"][0].float().to(dev)
y = batch["seg"][0].long().to(dev).squeeze()

# the model exactly as train_eval.py builds a grid morph arm (defaults: fs 64, neutral border, reflected SE)
net = MorphAttentionUNet(num_classes=config.NUM_CLASSES, in_channels=in_ch, fs=64, k=5, beta=10.0, config="none",
                         attn_warm=0.0, attn_k=3, attn_pad="neutral", attn_reflect=True, attn_src=src)
state = torch.load(ckpt, map_location="cpu")
if isinstance(state, dict) and "model" in state:
    state = state["model"]
net.load_state_dict(state)                                            # strict: the structure must match
net = net.to(dev).train()
dice_loss, ce_loss = SoftDiceLoss(batch_dice=True, do_bg=False), torch.nn.CrossEntropyLoss()
names = [n for n, _ in net.named_parameters()]


def fwd_bwd(model, xx, fallback, amp=False):
    model.zero_grad(set_to_none=True)
    with (force_pytorch_fallback() if fallback else contextlib.nullcontext()):
        with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext()):
            pred = model(xx)
            loss = dice_loss(F.softmax(pred, dim=1), y) + ce_loss(pred, y)
        loss.backward()
    grads = {n: p.grad.detach().double() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss.item()), pred.detach().double(), grads


def flat(g):
    return torch.cat([g[n].flatten() for n in names if n in g])


def worst(a, b):                                                      # parameter tensor with the largest rel error
    return max(((rel_err(a[n], b[n]), n) for n in names if n in a and n in b and b[n].norm() > 0))


print(f"{tag}: checkpoint {ckpt}, one training batch {tuple(x.shape)}, {torch.cuda.get_device_name(0)}")
net64 = copy.deepcopy(net).double()
l_pt64, o_pt64, g_pt64 = fwd_bwd(net64, x.double(), fallback=True)
l_cu64, o_cu64, g_cu64 = fwd_bwd(net64, x.double(), fallback=False)
w = worst(g_cu64, g_pt64)
print(f"float64  CUDA vs PyTorch: loss {l_cu64:.12f} vs {l_pt64:.12f} | output {rel_err(o_cu64, o_pt64):.1e} | "
      f"gradients {rel_err(flat(g_cu64), flat(g_pt64)):.1e} (worst tensor {w[1]}: {w[0]:.1e})")

for label, amp in (("float32 ", False), ("bf16 amp", True)):
    l_pt, o_pt, g_pt = fwd_bwd(net, x, fallback=True, amp=amp)
    l_cu, o_cu, g_cu = fwd_bwd(net, x, fallback=False, amp=amp)
    e_pt, e_cu = rel_err(flat(g_pt), flat(g_pt64)), rel_err(flat(g_cu), flat(g_pt64))
    print(f"{label} vs float64: loss PyTorch {l_pt:.6f} | CUDA {l_cu:.6f} (float64 {l_pt64:.6f}) | output err "
          f"PyTorch {rel_err(o_pt, o_pt64):.1e} | CUDA {rel_err(o_cu, o_pt64):.1e} | gradient err PyTorch {e_pt:.1e} | "
          f"CUDA {e_cu:.1e} | CUDA vs PyTorch {rel_err(flat(g_cu), flat(g_pt)):.1e}")

e64 = rel_err(flat(g_cu64), flat(g_pt64))
print("verdict: " + ("identical maths: forward and backward agree to float64 rounding" if e64 < 1e-8 else
                     f"float64 gradients differ by {e64:.1e}: NOT identical, investigate"))
sys.stdout.flush()
os._exit(0)                                                           # do not wait for the loader's worker processes
