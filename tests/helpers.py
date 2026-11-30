"""Shared helpers for the fused-kernel tests: the PyTorch-fallback switch, tolerances and small test modules."""
import contextlib
import copy
import os

import torch

from networks import morph_cuda
from networks.morph_attention import GreyMorph2d, MorphAttentionGate


@contextlib.contextmanager
def force_pytorch_fallback():
    """Temporarily disable `morph_cuda` so the exact reference PyTorch code runs."""
    prev_env = os.environ.get("MORPH_NO_CUDA")
    prev_ext = morph_cuda._EXT
    os.environ["MORPH_NO_CUDA"] = "1"
    morph_cuda._EXT = False
    try:
        yield
    finally:
        if prev_env is None:
            os.environ.pop("MORPH_NO_CUDA", None)
        else:
            os.environ["MORPH_NO_CUDA"] = prev_env
        morph_cuda._EXT = prev_ext


def assert_close(a, b, name, atol=1e-5, rtol=1e-4):
    """Element-wise comparison (torch.testing.assert_close)."""
    torch.testing.assert_close(
        a.float(), b.float(), atol=atol, rtol=rtol, msg=lambda m: f"Mismatch in {name}\n{m}"
    )


def assert_rel_norm(a, b, name, max_rel=2e-2, atol=0.0, min_ref_norm=1e-3):
    """||a - b|| <= max_rel * ||b|| + atol, for sums over many terms (parameter gradients, bf16)."""
    af, bf = a.detach().float(), b.detach().float()
    assert torch.isfinite(af).all(), f"Non-finite values in {name}"
    ref_norm = float(bf.norm().item())
    if min_ref_norm > 0.0:
        assert ref_norm >= min_ref_norm, (
            f"Vacuous gradient check in {name}: ||ref||={ref_norm:.3e} < {min_ref_norm:.3e}"
        )
    diff_norm = float((af - bf).norm().item())
    bound = max_rel * ref_norm + atol
    assert diff_norm <= bound, (
        f"Norm mismatch in {name}: ||cu-ref||={diff_norm:.3e} > {bound:.3e} "
        f"(max_rel={max_rel:g}*||ref||={ref_norm:.4e} + atol={atol:g}, "
        f"||cu||={float(af.norm().item()):.4e})"
    )


def rel_err(a, b):
    """Relative error ||a - b|| / ||b|| in double precision."""
    a, b = a.detach().double(), b.detach().double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def compare_module(name, build, x, tol=1e-4, grad_tol=None):
    """Fused CUDA vs the reference PyTorch code on the same weights, input and upstream gradient. Checks the output,
    the input gradient and every parameter gradient by relative norm (with a 1e-6 absolute floor for ~zero grads)."""
    grad_tol = 10 * tol if grad_tol is None else grad_tol
    torch.manual_seed(0)
    m_pt = build().to(x.device)
    m_cu = copy.deepcopy(m_pt)
    x_pt = x.detach().clone().requires_grad_(True)
    x_cu = x.detach().clone().requires_grad_(True)
    with force_pytorch_fallback():
        y_pt = m_pt(x_pt)
        dy = torch.randn_like(y_pt)
        (y_pt * dy).sum().backward()
    y_cu = m_cu(x_cu)
    (y_cu * dy).sum().backward()

    pairs = [("fwd", y_cu, y_pt, tol), ("grad_x", x_cu.grad, x_pt.grad, tol)]
    pairs += [(f"grad_{n}", p_cu.grad, p_pt.grad, grad_tol)
              for (n, p_cu), (_, p_pt) in zip(m_cu.named_parameters(), m_pt.named_parameters())
              if p_pt.grad is not None]
    failures = []
    for what, a, b, t in pairs:
        finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        diff = (a.float() - b.float()).norm().item()
        if not finite or diff > t * b.float().norm().item() + 1e-6:
            failures.append(f"{what}: rel err {rel_err(a, b):.1e}{'' if finite else ' (NON-FINITE)'}")
    assert not failures, f"{name}: " + "; ".join(failures)


def fwd_bwd(model, x, dy, fallback=False, amp=False):
    """One forward + backward with upstream gradient `dy` (its dtype sets the loss precision).
    Returns (output, input grad, {parameter name: grad})."""
    model.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    with (force_pytorch_fallback() if fallback else contextlib.nullcontext()):
        with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext()):
            y = model(x)
        (y.to(dy.dtype) * dy).sum().backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return y.detach(), x.grad.detach(), grads


def flat_grads(gx, grads):
    """Input gradient + all parameter gradients as one vector (fixed parameter order)."""
    return torch.cat([gx.flatten()] + [grads[n].flatten() for n in sorted(grads)]).double()


class TopBotHat(torch.nn.Module):
    """GreyMorph2d has no forward(); expose the attention gate's top-hat/bottom-hat pair with a non-trivial SE."""

    def __init__(self, c, k, beta=10.0):
        super().__init__()
        self.g = GreyMorph2d(c, k=k, beta=beta)
        with torch.no_grad():
            self.g.se.normal_(0.0, 0.3)   # the default SE is all zeros

    def forward(self, x):
        return torch.cat(self.g.tophat_bothat(x), dim=1)


def randomize_gates(model, seed=0):
    """Fresh attention gates are an identity (zero conv) with zero SEs, so the morphology would not reach the
    output. Give them trained-looking values so the checks actually depend on the kernels."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, MorphAttentionGate):
                for p, std in ((m.morph.se, 0.3), (m.gate.weight, 0.2), (m.gate.bias, 0.1)):
                    p.add_(std * torch.randn(p.shape, generator=g).to(p.device))
    return model
