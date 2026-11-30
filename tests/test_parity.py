"""Per-layer parity: the fused CUDA kernels vs the original PyTorch code (same weights, input and upstream gradient)."""
import contextlib
import copy

import pytest
import torch
import torch.nn.functional as F

from loss_functions.morph_loss import MorphConsistencyLoss
from networks import morph_cuda
from networks.morph_attention import MorphAttentionGate
from networks.morph_block import build_op
from networks.morph_prune import apply_masks
from networks.morph_unet import MorphUNet, SoftMorph2d, StrictMorph2d
from networks.prune_morph import collect_winner_rates
from tests.helpers import assert_close, assert_rel_norm, force_pytorch_fallback, rel_err

PARAM_GRAD = dict(max_rel=5e-5, atol=1e-6, min_ref_norm=0.0)   # parameter grads: sums over many terms


def _run_pair(mod_ref, mod_cu, x_ref, x_cu, dy):
    with force_pytorch_fallback():
        y_ref = mod_ref(x_ref)
        (y_ref * dy).sum().backward()
    y_cu = mod_cu(x_cu)
    (y_cu * dy).sum().backward()
    return y_ref, y_cu


# ------------------------------------------------------------------------------------------- SoftMorph2d (MPM)
@pytest.mark.parametrize("k", [1, 3, 5, 7, 9, 11])
def test_softmorph(dev, k):
    torch.manual_seed(k)
    mod_ref = SoftMorph2d(channels=7, k=k, beta=12.5).to(dev)
    mod_ref.set_beta(18.0)                                   # device-buffer beta updates must be read on-GPU
    mod_cu = copy.deepcopy(mod_ref)
    x_full = torch.randn(3, 10, 19, 37, device=dev)          # borders not divisible by the 32x8 tile
    x_ref = x_full[:, 2:9].detach().clone().requires_grad_(True)
    x_cu = x_full[:, 2:9].requires_grad_(True)               # intentionally non-contiguous
    dy = torch.randn(3, 7, 19, 37, device=dev)
    y_ref, y_cu = _run_pair(mod_ref, mod_cu, x_ref, x_cu, dy)

    assert_close(y_cu, y_ref, f"SoftMorph2d(k={k}) fwd")
    assert_close(x_cu.grad, x_ref.grad, f"SoftMorph2d(k={k}) grad_x")
    for p in ("se", "b_dil", "b_ero", "alpha"):
        assert_rel_norm(getattr(mod_cu, p).grad, getattr(mod_ref, p).grad, f"SoftMorph2d(k={k}) grad_{p}",
                        **PARAM_GRAD)


def test_softmorph_alpha_zero(dev):
    """alpha == 0: grad_alpha must still be finite and exact."""
    torch.manual_seed(0)
    mod_cu = SoftMorph2d(channels=4, k=3, beta=10.0).to(dev)
    with torch.no_grad():
        mod_cu.alpha.zero_()
    mod_ref = copy.deepcopy(mod_cu)
    x_ref = torch.randn(2, 4, 11, 13, device=dev, requires_grad=True)
    x_cu = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_ref)
    _run_pair(mod_ref, mod_cu, x_ref, x_cu, dy)
    assert_rel_norm(mod_cu.alpha.grad, mod_ref.alpha.grad, "SoftMorph2d(alpha=0) grad_alpha", **PARAM_GRAD)
    assert_close(x_cu.grad, x_ref.grad, "SoftMorph2d(alpha=0) grad_x")


def test_double_backward_is_rejected(dev):
    """@once_differentiable must raise instead of silently returning wrong second derivatives."""
    x = torch.randn(1, 2, 5, 5, device=dev, requires_grad=True)
    m = SoftMorph2d(channels=2, k=3, beta=10.0).to(dev)
    g1, = torch.autograd.grad(m(x).sum(), x, create_graph=True)
    with pytest.raises(RuntimeError):
        g1.sum().backward()


def test_softmorph_bf16(dev):
    """bf16 autocast as in train_eval.py; O(1) random dy so the gradients are non-trivial."""
    torch.manual_seed(0)
    mod_cu = SoftMorph2d(channels=8, k=5, beta=15.0).to(dev)
    mod_ref = copy.deepcopy(mod_cu)
    x_ref = torch.randn(2, 8, 32, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_cu = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 8, 32, 32, device=dev, dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with force_pytorch_fallback():
            y_ref = mod_ref(x_ref)
        y_cu = mod_cu(x_cu)
    (y_ref.float() * dy).sum().backward()
    (y_cu.float() * dy).sum().backward()

    assert_rel_norm(y_cu, y_ref, "SoftMorph2d bf16 fwd", max_rel=1e-2)
    assert_rel_norm(x_cu.grad, x_ref.grad, "SoftMorph2d bf16 grad_x", max_rel=2e-2)
    for p in ("se", "b_dil", "b_ero", "alpha"):
        is_bias = p in ("b_dil", "b_ero")
        assert_rel_norm(getattr(mod_cu, p).grad, getattr(mod_ref, p).grad, f"SoftMorph2d bf16 grad_{p}",
                        max_rel=2e-2, atol=(1e-5 if is_bias else 0.0), min_ref_norm=(0.0 if is_bias else 1e-3))


# --------------------------------------------------------------------------- grey morphology (MorphBank, attention, loss)
BANK_SPECS = ["tophat:3", "bottomhat:2", "gradient:2", "line:3:1", "asf:2", "asftophat:2",
              "hdome:0.1", "recontophat:2", "leveltophat:2.0", "vdome:0.1"]


@pytest.mark.parametrize("spec", BANK_SPECS)
def test_morph_bank_op(dev, spec):
    torch.manual_seed(1)
    op_ref = build_op(spec, k=11, beta=10.0).to(dev)
    op_cu = copy.deepcopy(op_ref)
    x_ref = torch.randn(2, 1, 21, 23, device=dev, requires_grad=True)
    x_cu = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_ref)
    y_ref, y_cu = _run_pair(op_ref, op_cu, x_ref, x_cu, dy)

    assert_close(y_cu, y_ref, f"MorphBank({spec}) fwd", atol=2e-5, rtol=2e-4)
    assert_close(x_cu.grad, x_ref.grad, f"MorphBank({spec}) grad_x", atol=3e-5, rtol=3e-4)
    for (n, p_cu), (_, p_ref) in zip(op_cu.named_parameters(), op_ref.named_parameters()):
        assert_rel_norm(p_cu.grad, p_ref.grad, f"MorphBank({spec}) grad_{n}", **PARAM_GRAD)


@pytest.mark.parametrize("warm", [0.0, 0.5])
def test_attention_gate(dev, warm):
    torch.manual_seed(2)
    gate_ref = MorphAttentionGate(channels=8, k=3, beta=10.0, warm=warm).to(dev)
    gate_cu = copy.deepcopy(gate_ref)
    x_ref = torch.randn(2, 8, 17, 19, device=dev, requires_grad=True)
    x_cu = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_ref)
    y_ref, y_cu = _run_pair(gate_ref, gate_cu, x_ref, x_cu, dy)

    assert_close(y_cu, y_ref, f"MorphAttentionGate(warm={warm}) fwd")
    assert_close(x_cu.grad, x_ref.grad, f"MorphAttentionGate(warm={warm}) grad_x")
    for (n, p_cu), (_, p_ref) in zip(gate_cu.named_parameters(), gate_ref.named_parameters()):
        assert_rel_norm(p_cu.grad, p_ref.grad, f"MorphAttentionGate(warm={warm}) grad_{n}", **PARAM_GRAD)


def test_consistency_loss(dev):
    torch.manual_seed(2)
    loss_fn = MorphConsistencyLoss(weight=0.2, k=3, beta=10.0).to(dev)
    logits_ref = torch.randn(2, 3, 24, 24, device=dev, requires_grad=True)
    logits_cu = logits_ref.detach().clone().requires_grad_(True)
    with force_pytorch_fallback():
        l_ref = loss_fn(F.softmax(logits_ref, dim=1))
        l_ref.backward()
    l_cu = loss_fn(F.softmax(logits_cu, dim=1))
    l_cu.backward()
    assert_close(l_cu, l_ref, "MorphConsistencyLoss fwd")
    assert_close(logits_cu.grad, logits_ref.grad, "MorphConsistencyLoss grad")


# ----------------------------------------------------------------------------------- StrictMorph2d (paper, ConvMPM)
@pytest.mark.parametrize("k", [1, 3, 5])
def test_strict(dev, k):
    torch.manual_seed(3)
    mod_ref = StrictMorph2d(in_ch=6, out_ch=5, k=k, beta=8.0).to(dev)
    mod_cu = copy.deepcopy(mod_ref)
    x_ref = torch.randn(3, 6, 13, 15, device=dev, requires_grad=True)
    x_cu = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(3, 5, 13, 15, device=dev)
    y_ref, y_cu = _run_pair(mod_ref, mod_cu, x_ref, x_cu, dy)

    assert_close(y_cu, y_ref, f"StrictMorph2d(k={k}) fwd", atol=2e-5, rtol=2e-4)
    assert_close(x_cu.grad, x_ref.grad, f"StrictMorph2d(k={k}) grad_x", atol=3e-5, rtol=3e-4)
    for p in ("weight", "b_dil", "b_ero"):
        assert_rel_norm(getattr(mod_cu, p).grad, getattr(mod_ref, p).grad, f"StrictMorph2d(k={k}) grad_{p}",
                        **PARAM_GRAD)


@pytest.mark.parametrize("k,in_ch", [(3, 16), (1, 144)], ids=["k3-col2im", "k1-convmpm"])
def test_strict_beta30_clamp(dev, k, in_ch):
    """beta = 30 (end of the training beta schedule): with N(0,1) weights ~10% of the outputs hit the log-matmul
    clamp prod >= 1e-30, where the reference's gradient flows only through the max-shifts (to the arg-max
    entries). Same IK = 144 for the k=3 (col2im) and k=1 (ConvMPM) backward paths."""
    torch.manual_seed(4)
    mod_ref = StrictMorph2d(in_ch=in_ch, out_ch=8, k=k, beta=30.0).to(dev)
    mod_cu = copy.deepcopy(mod_ref)
    x_ref = torch.randn(2, in_ch, 24, 24, device=dev, requires_grad=True)
    x_cu = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 8, 24, 24, device=dev)
    with torch.no_grad():                                   # share of outputs that actually reach the clamp
        sU = 30.0 * F.unfold(x_ref, k, padding=k // 2)
        sW = 30.0 * mod_ref.weight
        prod = torch.einsum("oi,bil->bol", torch.exp(sW - sW.amax(dim=1, keepdim=True)),
                            torch.exp(sU - sU.amax(dim=1, keepdim=True)))
        clamped = (prod < 1e-30).float().mean().item()
    assert clamped > 0.01, f"the test does not reach the clamp ({clamped:.2%} of the outputs)"

    y_ref, y_cu = _run_pair(mod_ref, mod_cu, x_ref, x_cu, dy)
    tag = f"StrictMorph2d(k={k}, beta=30, {clamped:.0%} clamped)"
    assert_close(y_cu, y_ref, f"{tag} fwd", atol=2e-5, rtol=2e-4)
    for name, g_cu, g_ref in (("grad_x", x_cu.grad, x_ref.grad),
                              ("grad_weight", mod_cu.weight.grad, mod_ref.weight.grad),
                              ("grad_b_dil", mod_cu.b_dil.grad, mod_ref.b_dil.grad),
                              ("grad_b_ero", mod_cu.b_ero.grad, mod_ref.b_ero.grad)):
        assert_rel_norm(g_cu, g_ref, f"{tag} {name}", max_rel=1e-4, atol=1e-6, min_ref_norm=0.0)


@pytest.mark.parametrize("k,in_ch", [(1, 104), (3, 16)], ids=["k1-convmpm", "k3-col2im"])
def test_strict_beta30_vs_fp64(dev, k, in_ch):
    """beta = 30 accuracy measured against float64 (CUDA vs fp32 PyTorch alone cannot tell which side is off): each
    gradient's error must stay within 3x the PyTorch reference's own error. The former lse-based backward weights
    exp(u_max + w_max - lse) lost ~8x here: cancellation between rounded O(beta * |u|) terms, see the precision note
    above strict_prep_grad_kernel. out_ch = 40 spans two 32-wide output-channel tiles."""
    torch.manual_seed(15)
    mod = StrictMorph2d(in_ch=in_ch, out_ch=40, k=k, beta=30.0).to(dev)
    x = 2.0 * torch.randn(2, in_ch, 20, 22, device=dev)
    dy = torch.randn(2, 40, 20, 22, device=dev)

    def grads(m, xx, d, fallback):
        xx = xx.detach().clone().requires_grad_(True)
        with (force_pytorch_fallback() if fallback else contextlib.nullcontext()):
            (m(xx) * d).sum().backward()
        return xx.grad, m.weight.grad, m.b_dil.grad, m.b_ero.grad

    g64 = grads(copy.deepcopy(mod).double(), x.double(), dy.double(), True)
    g_pt = grads(copy.deepcopy(mod), x, dy, True)
    g_cu = grads(copy.deepcopy(mod), x, dy, False)
    for name, a64, a_pt, a_cu in zip(("grad_x", "grad_weight", "grad_b_dil", "grad_b_ero"), g64, g_pt, g_cu):
        e_pt, e_cu = rel_err(a_pt, a64), rel_err(a_cu, a64)
        print(f"\nStrictMorph2d(k={k}, beta=30) {name}: error vs float64 PyTorch {e_pt:.1e} | CUDA {e_cu:.1e}")
        assert e_cu <= 3 * e_pt + 3e-7, (f"StrictMorph2d(k={k}, beta=30) {name}: error vs float64 "
                                         f"CUDA {e_cu:.1e} > 3x PyTorch {e_pt:.1e}")


@pytest.mark.parametrize("in_ch,out_ch,k,hw", [(32, 16, 5, 64), (256, 16, 1, 128)], ids=["k5-col2im", "k1-convmpm"])
def test_strict_multi_chunk(dev, in_ch, out_ch, k, hw):
    """Batch chunks 2/2/1 (b0 > 0 and an uneven tail chunk):
    k=5: 4096 * (32*25) * 4B = 12.5 MB/item; k=1: 16384 * 256 * 4B = 16 MB/item -> b_step = 2 of the 32 MB budget."""
    torch.manual_seed(5)
    mod_ref = StrictMorph2d(in_ch=in_ch, out_ch=out_ch, k=k, beta=9.0).to(dev)
    mod_cu = copy.deepcopy(mod_ref)
    x_ref = torch.randn(5, in_ch, hw, hw, device=dev, requires_grad=True)
    x_cu = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(5, out_ch, hw, hw, device=dev)
    y_ref, y_cu = _run_pair(mod_ref, mod_cu, x_ref, x_cu, dy)

    tag = f"StrictMorph2d(k={k}, chunks 2/2/1)"
    assert_close(y_cu, y_ref, f"{tag} fwd", atol=3e-5, rtol=3e-4)
    assert_close(x_cu.grad, x_ref.grad, f"{tag} grad_x", atol=5e-5, rtol=5e-4)
    for p in ("weight", "b_dil", "b_ero"):
        assert_rel_norm(getattr(mod_cu, p).grad, getattr(mod_ref, p).grad, f"{tag} grad_{p}", **PARAM_GRAD)


def test_strict_bf16_vs_fp32(dev):
    """bf16 autocast + chunks 1/1/1 (16384 * (32*25) * 2B = 25 MB/item). Compared with the exact fp32 result on the
    same bf16-quantised input: under autocast PyTorch rounds beta*U to bf16 before exp, the kernel does not."""
    torch.manual_seed(6)
    mod_cu = StrictMorph2d(in_ch=32, out_ch=16, k=5, beta=10.0).to(dev)
    mod_gt = copy.deepcopy(mod_cu)
    x_cu = torch.randn(3, 32, 128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_gt = x_cu.detach().float().requires_grad_(True)
    dy = torch.randn(3, 16, 128, 128, device=dev, dtype=torch.float32)
    with force_pytorch_fallback():
        y_gt = mod_gt(x_gt)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y_cu = mod_cu(x_cu)
    (y_gt * dy).sum().backward()
    (y_cu.float() * dy).sum().backward()

    assert_rel_norm(y_cu, y_gt, "StrictMorph2d bf16 fwd vs fp32", max_rel=1e-2)
    assert_rel_norm(x_cu.grad, x_gt.grad, "StrictMorph2d bf16 grad_x vs fp32", max_rel=2e-2)
    for p in ("weight", "b_dil", "b_ero"):
        is_bias = p in ("b_dil", "b_ero")
        assert_rel_norm(getattr(mod_cu, p).grad, getattr(mod_gt, p).grad, f"StrictMorph2d bf16 grad_{p} vs fp32",
                        max_rel=2e-2, atol=(1e-5 if is_bias else 0.0), min_ref_norm=(0.0 if is_bias else 1e-3))


def test_masked_strict_network(dev):
    """Input-channel pruning masks (morph_prune.py) inside a whole network (conv TF32 off, see conftest)."""
    torch.manual_seed(7)
    net = MorphUNet(num_classes=3, in_channels=1, fs=8, k=3, config="bottleneck",
                    impl="paper", checkpoint=False).to(dev).eval()
    restore = apply_masks(net, {"center.sub1.morph": torch.tensor([True, False, True, False] * 16)})
    x = torch.randn(2, 1, 32, 32, device=dev)
    try:
        with force_pytorch_fallback():
            y_ref = net(x)
        y_cu = net(x)
    finally:
        restore()
    assert_close(y_cu, y_ref, "Masked StrictMorph2d network fwd", atol=2e-5, rtol=2e-4)


# ---------------------------------------------------------------------------------------- pruning calibration
def test_winner_rates(dev):
    torch.manual_seed(8)
    net = MorphUNet(num_classes=3, in_channels=1, fs=8, k=3, config="balanced",
                    impl="fast", conv_stem=True).to(dev).eval()
    calib = [torch.randn(2, 1, 32, 32, device=dev) for _ in range(2)]
    with force_pytorch_fallback():
        wr_ref = collect_winner_rates(net, calib, dev)
    wr_cu = collect_winner_rates(net, calib, dev)
    for name in wr_ref:
        assert_close(wr_cu[name], wr_ref[name], f"winner_rates({name})")


def test_routing_counts(dev):
    torch.manual_seed(9)
    sel = torch.randn(500, 19, device=dev)
    W = torch.randn(23, 19, device=dev)
    sc = sel.unsqueeze(1) + W.unsqueeze(0)
    ar = torch.arange(23, device=dev)
    rmax_ref = torch.bincount((sc.argmax(dim=2) * 23 + ar).flatten(), minlength=19 * 23).float().view(19, 23)
    rmin_ref = torch.bincount((sc.argmin(dim=2) * 23 + ar).flatten(), minlength=19 * 23).float().view(19, 23)
    rmax_cu, rmin_cu = morph_cuda.mpm1x1_routing_counts(sel, W)
    assert_close(rmax_cu, rmax_ref, "mpm1x1_routing_counts max")
    assert_close(rmin_cu, rmin_ref, "mpm1x1_routing_counts min")
