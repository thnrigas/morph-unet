"""Whole models (training mode) and the morphological attention gate.

Whole-network gradients are compared with a float64 ground truth (the original PyTorch maths in double precision)
rather than with the fp32 PyTorch run directly: through a whole U-Net, fp32 rounding can legitimately reach ~1e-4,
so the fair test is that the fused kernels are not meaningfully less accurate than the PyTorch reference.
The exact whole-network check runs both sides in float64 (test_model_fp64_cuda_vs_reference), where rounding can no
longer push an activation across a LeakyReLU kink or the StrictMorph 1e-30 clamp."""
import copy
import os

import pytest
import torch

from networks.morph_attention import MorphAttentionGate, MorphAttentionUNet
from networks.morph_unet import MorphUNet
from tests.helpers import compare_module, flat_grads, fwd_bwd, randomize_gates, rel_err

MODELS = {
    "balanced-fast-k5": (lambda: MorphUNet(num_classes=3, in_channels=1, fs=16, config="balanced",
                                           impl="fast", k=5), 64),
    "balanced-paper-k5": (lambda: MorphUNet(num_classes=3, in_channels=1, fs=16, config="balanced",
                                            impl="paper", k=5), 64),
    "heavy-convmpm-fs13": (lambda: MorphUNet(num_classes=3, in_channels=1, fs=13, config="heavy",
                                             impl="convmpm", k=3), 64),
    # the exact model of the attention runs: --morph-unet none --morph-attn --morph-k 3 [--morph-attn-warm 0.5]
    "attention-none-warm0": (lambda: randomize_gates(MorphAttentionUNet(num_classes=3, in_channels=1,
                                                                        config="none", k=3, attn_warm=0.0)), 128),
    "attention-none-warm0.5": (lambda: randomize_gates(MorphAttentionUNet(num_classes=3, in_channels=1,
                                                                          config="none", k=3, attn_warm=0.5)), 128),
}


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize("beta", [10.0, 30.0], ids=["beta10", "beta30"])
def test_model_vs_fp64(request, dev, name, beta):
    """Output, input gradient and every parameter gradient vs float64: fused CUDA error <= 3x PyTorch's (+1e-6)."""
    if name == "heavy-convmpm-fs13" and beta == 30.0:
        # Measured on an L4: 18 InstanceNorm -> LeakyReLU units at beta = 30 leave single activations within ~1e-6
        # of the LeakyReLU kink, and fp32 rounding (PyTorch's as much as the kernels') sends a few of them down the
        # other branch (slope 1 vs 0.01). Each such flip moves ~1/sqrt(N) of that layer's gradient (~1e-3..1e-2
        # overall), so whether the CUDA or the PyTorch run lands the costlier flips is chance (seed 0: three flips
        # each, CUDA 9.3e-3 vs PyTorch 9.9e-4). Every layer alone, on the CUDA run's own data, matches PyTorch; the
        # exact whole-network check is test_model_fp64_cuda_vs_reference.
        request.applymarker(pytest.mark.xfail(
            strict=False, reason="fp32 LeakyReLU-kink flips make this comparison chance at beta=30"))
    build, hw = MODELS[name]
    torch.manual_seed(0)
    net = build().to(dev).train()
    if hasattr(net, "set_beta"):
        net.set_beta(beta)
    x = torch.randn(2, 1, hw, hw, device=dev)
    dy = torch.randn(2, 3, hw, hw, device=dev)

    y64, gx64, g64 = fwd_bwd(copy.deepcopy(net).double(), x.double(), dy.double(), fallback=True)
    y_pt, gx_pt, g_pt = fwd_bwd(net, x, dy, fallback=True)
    y_cu, gx_cu, g_cu = fwd_bwd(net, x, dy, fallback=False)
    _, gx_pt2, g_pt2 = fwd_bwd(net, x, dy, fallback=True)      # repeats: run-to-run noise of each side
    _, gx_cu2, g_cu2 = fwd_bwd(net, x, dy, fallback=False)
    truth = flat_grads(gx64, g64)
    v_pt, v_cu = flat_grads(gx_pt, g_pt), flat_grads(gx_cu, g_cu)
    e_pt, e_cu = rel_err(v_pt, truth), rel_err(v_cu, truth)
    o_pt, o_cu = rel_err(y_pt, y64), rel_err(y_cu, y64)
    print(f"\n{name} beta={beta:g}: output err vs fp64 PyTorch {o_pt:.1e} | CUDA {o_cu:.1e}; "
          f"gradients err vs fp64 PyTorch {e_pt:.1e} | CUDA {e_cu:.1e}; "
          f"repeat noise PyTorch {rel_err(flat_grads(gx_pt2, g_pt2), v_pt):.1e} | "
          f"CUDA {rel_err(flat_grads(gx_cu2, g_cu2), v_cu):.1e}; CUDA vs PyTorch {rel_err(v_cu, v_pt):.1e}")
    assert o_cu <= 3 * o_pt + 1e-6, f"output: CUDA {o_cu:.1e} vs PyTorch {o_pt:.1e} (errors vs float64)"
    assert e_cu <= 3 * e_pt + 1e-6, f"gradients: CUDA {e_cu:.1e} vs PyTorch {e_pt:.1e} (errors vs float64)"


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize("beta", [10.0, 30.0], ids=["beta10", "beta30"])
def test_model_fp64_cuda_vs_reference(dev, name, beta):
    """The whole network in float64, fused CUDA kernels vs the original PyTorch code on the same weights, input and
    upstream gradient. In fp64 neither side's rounding can move an activation across a LeakyReLU kink or the 1e-30
    clamp, so the two must agree to near machine precision: this checks the kernels' logic (clamp routing, arg-max,
    output-channel tiles, batch chunks) through every layer, which the fp32 comparison can only bound."""
    build, hw = MODELS[name]
    torch.manual_seed(0)
    net = build().to(dev).double().train()
    if hasattr(net, "set_beta"):
        net.set_beta(beta)
    x = torch.randn(2, 1, hw, hw, device=dev, dtype=torch.float64)
    dy = torch.randn(2, 3, hw, hw, device=dev, dtype=torch.float64)
    y_ref, gx_ref, g_ref = fwd_bwd(net, x, dy, fallback=True)
    y_cu, gx_cu, g_cu = fwd_bwd(net, x, dy, fallback=False)
    e_out = rel_err(y_cu, y_ref)
    e_grad = rel_err(flat_grads(gx_cu, g_cu), flat_grads(gx_ref, g_ref))
    print(f"\n{name} beta={beta:g} float64: CUDA vs PyTorch output {e_out:.1e} | gradients {e_grad:.1e}")
    assert e_out < 1e-10, f"output: CUDA vs PyTorch rel err {e_out:.1e} in float64"
    assert e_grad < 1e-8, f"gradients: CUDA vs PyTorch rel err {e_grad:.1e} in float64"


@pytest.mark.parametrize("warm", [0.0, 0.5], ids=["warm0", "warm0.5"])
@pytest.mark.parametrize("k", [3, 5])
@pytest.mark.parametrize("beta", [10.0, 30.0], ids=["beta10", "beta30"])
def test_attention_gate_trained_weights(dev, warm, k, beta):
    """One gate (64 channels, odd 61x67 size) with trained-looking weights, so the morphology drives the output."""
    torch.manual_seed(0)
    x = torch.randn(2, 64, 61, 67, device=dev)
    compare_module(f"MorphAttentionGate warm={warm:g} k={k} beta={beta:g}",
                   lambda: randomize_gates(MorphAttentionGate(64, k=k, beta=beta, warm=warm)).train(), x)


# the warm self gate of the earlier runs, the ctx gate (Kaiming first layer, psi moved off zero by randomize_gates)
# and the ctx_lin gate (its single 3C -> C conv filled by randomize_gates)
ATTN_GATES = [("self", 0.5), ("ctx", 0.0), ("ctx_lin", 0.0)]
ATTN_IDS = ["self-warm0.5", "ctx", "ctx_lin"]


@pytest.mark.parametrize("src,warm", ATTN_GATES, ids=ATTN_IDS)
def test_attention_checkpoint_recompute(dev, src, warm):
    """Gradient checkpointing (MORPH_FORCE_CKPT=1) with the CUDA kernels gives the same gradients."""
    torch.manual_seed(0)
    net = randomize_gates(MorphAttentionUNet(num_classes=3, in_channels=1, config="none", k=3,
                                             attn_warm=warm, attn_src=src)).to(dev).train()
    x = torch.randn(2, 1, 128, 128, device=dev)
    dy = torch.randn(2, 3, 128, 128, device=dev)
    _, gx_a, g_a = fwd_bwd(net, x, dy)
    prev = os.environ.get("MORPH_FORCE_CKPT")
    os.environ["MORPH_FORCE_CKPT"] = "1"
    try:
        _, gx_b, g_b = fwd_bwd(net, x, dy)
    finally:
        if prev is None:
            os.environ.pop("MORPH_FORCE_CKPT", None)
        else:
            os.environ["MORPH_FORCE_CKPT"] = prev
    err = rel_err(flat_grads(gx_b, g_b), flat_grads(gx_a, g_a))
    assert err < 1e-5, f"checkpointed vs plain gradients rel err {err:.1e}"


@pytest.mark.parametrize("src,warm", ATTN_GATES, ids=ATTN_IDS)
def test_attention_bf16(dev, src, warm):
    """bf16 autocast as in train_eval.py: the CUDA error vs fp32 is no larger than PyTorch's."""
    torch.manual_seed(0)
    net = randomize_gates(MorphAttentionUNet(num_classes=3, in_channels=1, config="none", k=3,
                                             attn_warm=warm, attn_src=src)).to(dev).train()
    x = torch.randn(2, 1, 128, 128, device=dev)
    dy = torch.randn(2, 3, 128, 128, device=dev)
    y32, gx32, g32 = fwd_bwd(net, x, dy, fallback=True)
    y_pt, gx_pt, g_pt = fwd_bwd(net, x, dy, fallback=True, amp=True)
    y_cu, gx_cu, g_cu = fwd_bwd(net, x, dy, fallback=False, amp=True)
    att = [n for n in g32 if n.startswith("att")]
    for what, a_cu, a_pt, ref in (
            ("output", y_cu, y_pt, y32),
            ("input gradient", gx_cu, gx_pt, gx32),
            ("attention parameter grads", torch.cat([g_cu[n].flatten() for n in att]),
             torch.cat([g_pt[n].flatten() for n in att]), torch.cat([g32[n].flatten() for n in att]))):
        e_cu, e_pt = rel_err(a_cu, ref), rel_err(a_pt, ref)
        print(f"\nbf16 {what}: error vs fp32 CUDA {e_cu:.1e} | PyTorch {e_pt:.1e}")
        assert e_cu <= 2 * e_pt + 1e-3, f"bf16 {what}: CUDA {e_cu:.1e} vs PyTorch {e_pt:.1e}"
