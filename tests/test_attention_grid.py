"""attention-grid gates on the fused kernels: GreyMorph2d border modes (pad="neutral": out-of-image neighbours left
out and a log-mean-exp over the in-image ones; pad="zero": F.unfold's zero padding) x reflected SE, the self/cross/ctx
MorphAttentionGate, float64 gradchecks of the neutral kernels, and the grid's whole model in float64."""
import pytest
import torch

from networks import morph_cuda
from networks.morph_attention import GreyMorph2d, MorphAttentionGate, MorphAttentionUNet
from tests.helpers import compare_module, flat_grads, fwd_bwd, randomize_gates, rel_err


class Hats(torch.nn.Module):
    """Dilation, erosion and the top/bottom-hats of one GreyMorph2d, with an asymmetric SE (so reflect matters)."""

    def __init__(self, c, k, pad, reflect, beta=10.0):
        super().__init__()
        self.g = GreyMorph2d(c, k=k, beta=beta, pad=pad, reflect=reflect)
        with torch.no_grad():
            self.g.se.normal_(0.0, 0.3)

    def forward(self, x):
        return torch.cat([self.g.dilate(x), self.g.erode(x), *self.g.tophat_bothat(x)], dim=1)


@pytest.mark.parametrize("k", [3, 5, 9], ids=["k3", "k5", "k9-generic"])     # 9: the non-templated kernels
@pytest.mark.parametrize("reflect", [True, False], ids=["reflect", "noreflect"])
@pytest.mark.parametrize("pad", ["neutral", "zero"])
def test_grey_morph_modes(dev, pad, reflect, k):
    torch.manual_seed(0)
    x = torch.randn(2, 6, 29, 35, device=dev)          # borders not multiples of the 32x8 tile
    compare_module(f"GreyMorph2d pad={pad} reflect={reflect} k={k}", lambda: Hats(6, k, pad, reflect), x)


@pytest.mark.parametrize("h,w", [(1, 1), (2, 3), (4, 40), (40, 4)])
def test_grey_morph_neutral_tiny(dev, h, w):
    """Images smaller than the window: every pixel is a border pixel and n_in < k*k everywhere."""
    torch.manual_seed(0)
    x = torch.randn(1, 3, h, w, device=dev)
    compare_module(f"GreyMorph2d neutral k=5 {h}x{w}", lambda: Hats(3, 5, "neutral", True), x)


@pytest.mark.parametrize("beta", [30.0, 100.0])
def test_grey_morph_neutral_large_beta(dev, beta):
    torch.manual_seed(0)
    x = 50 * torch.randn(2, 4, 24, 24, device=dev)
    compare_module(f"GreyMorph2d neutral beta={beta:g} x*50", lambda: Hats(4, 5, "neutral", True, beta=beta), x,
                   tol=1e-3)


class Gate(torch.nn.Module):
    """MorphAttentionGate on (skip, decoder feature) packed along channels, so compare_module can drive it
    (self, cross, ctx and ctx_lin; for ctx the first layer starts Kaiming-random and randomize_gates moves psi off
    zero; for ctx_lin randomize_gates fills the single 3C -> C conv)."""

    def __init__(self, c, source):
        super().__init__()
        self.gate = MorphAttentionGate(c, k=3, beta=10.0, source=source)

    def forward(self, xg):
        x, g = xg.chunk(2, dim=1)
        return self.gate(x, g)


@pytest.mark.parametrize("source", ["self", "cross", "ctx", "ctx_lin"])   # ctx: randomize_gates also moves psi off zero
def test_attention_gate_source(dev, source):
    torch.manual_seed(1)
    xg = torch.randn(2, 16, 33, 41, device=dev)
    compare_module(f"MorphAttentionGate source={source}", lambda: randomize_gates(Gate(8, source)), xg)


GC = dict(eps=1e-6, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("op", ["dilate", "erode", "fused"])
def test_gradcheck_neutral(dev, op):
    torch.manual_seed(20)
    x = torch.randn(2, 2, 6, 7, device=dev, dtype=torch.float64, requires_grad=True)
    se = torch.randn(1, 2, 25, 1, 1, device=dev, dtype=torch.float64, requires_grad=True)
    fn = {"dilate": lambda x, se: morph_cuda.soft_dilate2d(x, se, 5, 5.0, neutral=True),
          "erode": lambda x, se: morph_cuda.soft_erode2d(x, se, 5, 5.0, neutral=True),
          "fused": lambda x, se: sum(morph_cuda.soft_dilate_erode2d(x, se, 5, 5.0, neutral=True))}[op]
    assert torch.autograd.gradcheck(fn, (x, se), **GC)


@pytest.mark.parametrize("src", ["self", "cross", "ctx", "ctx_lin"])
@pytest.mark.parametrize("beta", [10.0, 30.0], ids=["beta10", "beta30"])
def test_grid_model_fp64(dev, src, beta):
    """The grid's morph arm (residual U-Net + neutral/reflected morph gates) in float64: CUDA == reference."""
    torch.manual_seed(0)
    net = randomize_gates(MorphAttentionUNet(num_classes=3, in_channels=1, config="none", k=3,
                                             attn_src=src)).to(dev).double().train()
    net.set_beta(beta)
    x = torch.randn(2, 1, 128, 128, device=dev, dtype=torch.float64)
    dy = torch.randn(2, 3, 128, 128, device=dev, dtype=torch.float64)
    y_ref, gx_ref, g_ref = fwd_bwd(net, x, dy, fallback=True)
    y_cu, gx_cu, g_cu = fwd_bwd(net, x, dy, fallback=False)
    e_out = rel_err(y_cu, y_ref)
    e_grad = rel_err(flat_grads(gx_cu, g_cu), flat_grads(gx_ref, g_ref))
    print(f"\ngrid morph_{src} beta={beta:g} float64: CUDA vs PyTorch output {e_out:.1e} | gradients {e_grad:.1e}")
    assert e_out < 1e-10, f"output: CUDA vs PyTorch rel err {e_out:.1e} in float64"
    assert e_grad < 1e-8, f"gradients: CUDA vs PyTorch rel err {e_grad:.1e} in float64"
