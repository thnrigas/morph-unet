"""Edge cases: tiny images, more than 65535 planes, large beta, channels_last, inference and determinism."""
import pytest
import torch

from networks.morph_unet import MorphUNet, SoftMorph2d, StrictMorph2d
from tests.helpers import TopBotHat, compare_module, force_pytorch_fallback, rel_err


@pytest.mark.parametrize("h,w", [(1, 1), (2, 3), (1, 40), (5, 1), (33, 9)])
def test_tiny_images(dev, h, w):
    """Batch 1 and a kernel larger than the image."""
    torch.manual_seed(0)
    x = torch.randn(1, 4, h, w, device=dev)
    for k in (5, 7):
        compare_module(f"SoftMorph2d k={k} {h}x{w}", lambda k=k: SoftMorph2d(4, k=k, beta=10.0), x)
    compare_module(f"GreyMorph2d top/bottom-hat k=5 {h}x{w}", lambda: TopBotHat(4, 5), x)
    compare_module(f"StrictMorph2d k=5 {h}x{w}", lambda: StrictMorph2d(4, 3, k=5, beta=10.0), x, tol=3e-4)


def test_grid_limit(dev):
    """batch x channels > 65535: the kernels' grid-stride loop past the CUDA grid limit."""
    torch.manual_seed(0)
    x = torch.randn(2, 33000, 6, 7, device=dev)
    compare_module("SoftMorph2d B=2 C=33000", lambda: SoftMorph2d(33000, k=3, beta=10.0), x)
    compare_module("GreyMorph2d top/bottom-hat B=2 C=33000", lambda: TopBotHat(33000, 3), x)


@pytest.mark.parametrize("beta", [30.0, 100.0])
def test_large_beta(dev, beta):
    """Large beta and large activations: log-sum-exp overflow safety."""
    torch.manual_seed(0)
    x = 50 * torch.randn(2, 8, 24, 24, device=dev)
    compare_module(f"SoftMorph2d k=5 beta={beta:g} x*50", lambda: SoftMorph2d(8, k=5, beta=beta), x, tol=1e-3)
    compare_module(f"GreyMorph2d k=5 beta={beta:g} x*50", lambda: TopBotHat(8, 5, beta=beta), x, tol=1e-3)


def test_channels_last(dev):
    torch.manual_seed(0)
    x = torch.randn(2, 16, 40, 40, device=dev).to(memory_format=torch.channels_last)
    compare_module("SoftMorph2d k=5 channels_last", lambda: SoftMorph2d(16, k=5, beta=10.0), x)
    compare_module("StrictMorph2d k=3 channels_last", lambda: StrictMorph2d(16, 8, k=3, beta=10.0), x, tol=3e-4)


def _peak_mb(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return out, (torch.cuda.max_memory_allocated() - base) / 2**20


def test_inference_same_output_less_memory(dev):
    """no_grad / inference_mode: identical output, and the log-sum-exps for backward are not stored."""
    torch.manual_seed(0)
    m = SoftMorph2d(64, k=5, beta=10.0).to(dev)
    x = torch.randn(8, 64, 256, 256, device=dev)
    y_tr, mb_tr = _peak_mb(lambda: m(x))
    y_tr = y_tr.detach()                                    # drop the graph and its saved tensors
    with torch.no_grad():
        y_ng, mb_ng = _peak_mb(lambda: m(x))
    with torch.inference_mode():
        y_im, mb_im = _peak_mb(lambda: m(x))
    print(f"\nSoftMorph2d peak memory: training fwd {mb_tr:.0f} MB | no_grad {mb_ng:.0f} MB | "
          f"inference_mode {mb_im:.0f} MB")
    assert rel_err(y_ng, y_tr) < 1e-6
    assert rel_err(y_im, y_tr) < 1e-6
    assert mb_ng < mb_tr


def test_eval_fast_model_fp32_and_bf16(dev):
    """Validation-style forward (eval + no_grad) of a whole model; bf16 autocast as in train_eval.py."""
    torch.manual_seed(0)
    net = MorphUNet(num_classes=3, in_channels=1, config="balanced", impl="fast", k=5).to(dev).eval()
    x = torch.randn(2, 1, 256, 256, device=dev)
    with torch.no_grad():
        with force_pytorch_fallback():
            ref32 = net(x)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ref16 = net(x).float()
        cu32 = net(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cu16 = net(x).float()
    assert rel_err(cu32, ref32) < 1e-4, f"fp32 eval rel err {rel_err(cu32, ref32):.1e}"
    e_cu, e_pt = rel_err(cu16, ref32), rel_err(ref16, ref32)
    print(f"\nbf16 eval error vs fp32: CUDA {e_cu:.1e} | PyTorch {e_pt:.1e}")
    assert e_cu <= 2 * e_pt + 1e-3


def test_eval_paper_model_fp32(dev):
    torch.manual_seed(0)
    net = MorphUNet(num_classes=3, in_channels=1, fs=16, config="balanced", impl="paper", k=5,
                    checkpoint=False).to(dev).eval()
    x = torch.randn(2, 1, 64, 64, device=dev)
    with torch.no_grad():
        with force_pytorch_fallback():
            ref = net(x)
        cu = net(x)
    assert rel_err(cu, ref) < 1e-4, f"rel err {rel_err(cu, ref):.1e}"


def _run_once(mod, x, dy):
    mod.zero_grad(set_to_none=True)
    xg = x.detach().clone().requires_grad_(True)
    y = mod(xg)
    (y * dy).sum().backward()
    return y.detach(), xg.grad, {n: p.grad.clone() for n, p in mod.named_parameters()}


@pytest.mark.parametrize("which", ["softmorph", "strict"])
def test_determinism(dev, which):
    """Same input twice: the forward and the input gradient must be bit-identical. Parameter gradients may differ in
    the last bits (atomicAdd order, as in PyTorch's own conv backward); they are only printed."""
    torch.manual_seed(0)
    mod = (SoftMorph2d(16, k=5, beta=10.0) if which == "softmorph" else StrictMorph2d(16, 16, k=3, beta=10.0)).to(dev)
    x = torch.randn(4, 16, 64, 64, device=dev)
    dy = torch.randn(4, 16, 64, 64, device=dev)
    a, b = _run_once(mod, x, dy), _run_once(mod, x, dy)
    diffs = {n: (a[2][n] - b[2][n]).abs().max().item() for n in a[2]}
    print(f"\n{which}: parameter-gradient max run-to-run differences {diffs}")
    assert torch.equal(a[0], b[0]), "forward differs between two identical runs"
    assert torch.equal(a[1], b[1]), "input gradient differs between two identical runs"
