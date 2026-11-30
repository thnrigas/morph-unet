"""float64 finite-difference gradchecks of every fused autograd op."""
import torch

from networks import morph_cuda

GC = dict(eps=1e-6, atol=1e-5, rtol=1e-3)


def _t(*shape, dev):
    return torch.randn(*shape, device=dev, dtype=torch.float64, requires_grad=True)


def test_gradcheck_soft_mpm2d(dev):
    torch.manual_seed(10)
    args = (_t(2, 3, 7, 9, dev=dev), _t(1, 3, 9, 1, 1, dev=dev),
            _t(1, 3, 1, 1, dev=dev), _t(1, 3, 1, 1, dev=dev), _t(1, 3, 1, 1, dev=dev))
    assert torch.autograd.gradcheck(
        lambda x, se, bd, be, al: morph_cuda.soft_mpm2d(x, se, bd, be, al, 3, 6.0), args, **GC)


def test_gradcheck_soft_dilate2d_debias(dev):
    torch.manual_seed(11)
    args = (_t(2, 2, 6, 8, dev=dev), _t(1, 2, 25, 1, 1, dev=dev))
    assert torch.autograd.gradcheck(lambda x, se: morph_cuda.soft_dilate2d(x, se, 5, 5.0, debias=True), args, **GC)


def test_gradcheck_soft_erode2d(dev):
    torch.manual_seed(12)
    args = (_t(2, 2, 6, 8, dev=dev), _t(1, 2, 25, 1, 1, dev=dev))
    assert torch.autograd.gradcheck(lambda x, se: morph_cuda.soft_erode2d(x, se, 5, 5.0), args, **GC)


def test_gradcheck_soft_dilate_erode2d(dev):
    torch.manual_seed(13)
    args = (_t(2, 2, 6, 8, dev=dev), _t(1, 2, 25, 1, 1, dev=dev))
    assert torch.autograd.gradcheck(
        lambda x, se: sum(morph_cuda.soft_dilate_erode2d(x, se, 5, 5.0, debias=True)), args, **GC)


def test_gradcheck_strict_morph2d(dev):
    torch.manual_seed(14)
    args = (_t(2, 3, 5, 6, dev=dev), _t(4, 3 * 9, dev=dev), _t(4, dev=dev), _t(4, dev=dev))
    assert torch.autograd.gradcheck(
        lambda x, w, bd, be: morph_cuda.strict_morph2d(x, w, bd, be, 3, 4.0), args, **GC)
