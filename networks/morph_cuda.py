#
# Fused CUDA backend + PyTorch autograd wrappers for morphological operations.
# ============================================================================
# Accelerates every morphological primitive in `networks/` (and `loss_functions/morph_loss.py`):
#
#   * soft_mpm2d          -> SoftMorph2d (networks/morph_unet.py)
#                            Eliminates F.unfold's (B, C, k*k, H, W) activation blowup via 2D
#                            shared-memory halo tiling in forward and a zero-atomic gather in
#                            backward; saves only (lse_dil, lse_ero) of shape (B, C, H, W).
#   * soft_dilate2d       -> _SoftMorph.dilate (networks/morph_block.py),
#   * soft_erode2d           GreyMorph2d.dilate/erode (networks/morph_attention.py),
#   * soft_dilate_erode2d    MorphConsistencyLoss (loss_functions/morph_loss.py), plus fused
#                            simultaneous (dilate, erode) for Gradient, Leveling, and
#                            MorphAttentionGate's opening+closing first hop.
#   * strict_morph2d      -> StrictMorph2d (networks/morph_unet.py, networks/morph_prune.py)
#                            Batch-chunked implicit-im2col + dual row-max/exp + BF16/TF32 cuBLAS
#                            Tensor-Core GEMMs + fused logaddexp epilogue and zero-atomic col2im,
#                            capping temporary GEMM workspaces to ~32 MB per buffer.
#   * Calibration ops     -> soft_morph2d_winner_rates & mpm1x1_routing_counts (prune_morph.py).
#
# Loading & execution invariants:
#   1. Lazy: never touches CUDA or `cpp_extension.load` at module import time (safe with spawned
#      CPU DataLoader workers in `train_eval.py`).
#   2. Freshness-checked AOT -> JIT: uses a pre-built `_morph_cuda` binary ONLY when its mtime is
#      newer than all C++/CUDA sources; otherwise rebuilds via `torch.utils.cpp_extension.load`.
#   3. Zero host-device syncs: `beta` CUDA buffers are passed as device pointers directly to the
#      CUDA kernels (never `.item()`).
#   4. Graceful fallback: on CPU / Apple MPS, when `MORPH_NO_CUDA=1`, or if `nvcc` is unavailable,
#      every caller transparently falls back to the exact reference PyTorch implementation.
#

import importlib.util
import os
import shutil
import subprocess
import sys
import warnings

import torch
from torch.autograd.function import once_differentiable


_EXT = None          # None = untried, False = unavailable, module = loaded CUDA extension
_CSRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
_SOURCES = [
    os.path.join(_CSRC_DIR, "morph_cuda.cpp"),
    os.path.join(_CSRC_DIR, "morph_cuda_kernel.cu"),
]


def _ensure_cuda_path():
    """Ensure `/usr/local/cuda/bin` is on PATH on Linux VMs where nvcc isn't exported by default."""
    if shutil.which("nvcc") is None and os.path.isfile("/usr/local/cuda/bin/nvcc"):
        os.environ["PATH"] = "/usr/local/cuda/bin" + os.pathsep + os.environ.get("PATH", "")
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")


def _try_fresh_aot_import():
    """Import pre-compiled `_morph_cuda` only if its shared object is at least as new as `_SOURCES`."""
    try:
        spec = importlib.util.find_spec("_morph_cuda")
        if spec is None or not spec.origin or not os.path.isfile(spec.origin):
            return None
        so_mtime = os.path.getmtime(spec.origin)
        src_mtime = max(os.path.getmtime(s) for s in _SOURCES if os.path.isfile(s))
        if so_mtime < src_mtime:
            return None   # stale AOT build; let JIT rebuild from updated sources
        import _morph_cuda as ext
        return ext
    except Exception:
        return None


def _load_ext(verbose=False):
    global _EXT
    if os.environ.get("MORPH_NO_CUDA", "0") == "1":
        _EXT = False
        return None
    if _EXT is not None:
        return _EXT if _EXT is not False else None
    if not torch.cuda.is_available():
        _EXT = False
        return None

    # 1. Try fresh ahead-of-time extension (`setup.py build_ext --inplace` or `pip install -e .`)
    ext = _try_fresh_aot_import()
    if ext is not None:
        _EXT = ext
        return _EXT

    # 2. JIT compile via torch.utils.cpp_extension.load (cached in ~/.cache/torch_extensions)
    _ensure_cuda_path()
    try:
        from torch.utils.cpp_extension import load
        # no -std flag: torch.utils.cpp_extension adds the C++ standard its own headers need (C++20 for
        # torch 2.14; an explicit -std=c++17 breaks that build)
        extra_cflags = ["-O3"]
        extra_cuda_cflags = ["-O3", "--expt-relaxed-constexpr"]
        if shutil.which("ninja") is None:
            # Fallback to in-place setup.py build (works without ninja via BuildExtension)
            setup_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "setup.py")
            if os.path.isfile(setup_py):
                subprocess.run(
                    [sys.executable, setup_py, "build_ext", "--inplace"],
                    cwd=os.path.dirname(setup_py),
                    check=True,
                    stdout=(None if verbose else subprocess.DEVNULL),
                    stderr=(None if verbose else subprocess.PIPE),
                )
                import importlib
                importlib.invalidate_caches()
                if "_morph_cuda" in sys.modules:
                    del sys.modules["_morph_cuda"]
                import _morph_cuda as built_ext
                _EXT = built_ext
                return _EXT
        _EXT = load(
            name="_morph_cuda",
            sources=_SOURCES,
            extra_cflags=extra_cflags,
            extra_cuda_cflags=extra_cuda_cflags,
            verbose=verbose or (os.environ.get("MORPH_CUDA_VERBOSE", "0") == "1"),
        )
        return _EXT
    except Exception as exc:
        warnings.warn(
            f"[morph_cuda] Could not compile/load CUDA extension ({exc}); "
            f"falling back to PyTorch morphological ops.",
            RuntimeWarning,
            stacklevel=2,
        )
        _EXT = False
        return None


def cuda_morph_available(tensor=None):
    """True when the fused CUDA extension is loaded (and `tensor`, if given, is on CUDA)."""
    if tensor is not None and not tensor.is_cuda:
        return False
    return _load_ext() is not None


def _out_is_fp32(x, param):
    promoted = torch.promote_types(x.dtype, param.dtype)
    return promoted == torch.float32


def _prep_beta(beta, device):
    """Prepare `(beta_cuda_tensor, beta_float_fallback)` with ZERO GPU->CPU synchronization."""
    if isinstance(beta, torch.Tensor):
        if beta.is_cuda:
            b1 = beta.detach().reshape(1)
            if b1.dtype != torch.float32 or not b1.is_contiguous():
                b1 = b1.to(dtype=torch.float32).contiguous()
            return b1, 0.0
        # CPU tensor: reading on host does not touch CUDA streams
        return torch.empty(0, device=device, dtype=torch.float32), float(beta.detach().item())
    return torch.empty(0, device=device, dtype=torch.float32), float(beta)


def _should_use_bf16_gemm(x, weight):
    """Match PyTorch's bf16 autocast behaviour on StrictMorph2d GEMMs (2x Tensor Core throughput,
    half workspace memory, full 8-bit fp32 exponent range) while keeping fp32/fp64 exact otherwise."""
    if x.dtype == torch.float64 or weight.dtype == torch.float64:
        return False
    if x.dtype == torch.bfloat16:
        return True
    try:
        if torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda") == torch.bfloat16
    except TypeError:
        if torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype() == torch.bfloat16
    return False


# =============================================================================
# 1. SoftMorph2d (Depthwise MPM neuron)
# =============================================================================

class _SoftMPM2dFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, se, b_dil, b_ero, alpha, beta_t, k, beta_val, need_bwd):
        with torch.autocast(device_type="cuda", enabled=False):
            ext = _load_ext()
            C = x.shape[1]
            x_c = x.contiguous()
            se_2d = se.reshape(C, k * k).contiguous()
            bd_1d = b_dil.reshape(C).contiguous()
            be_1d = b_ero.reshape(C).contiguous()
            al_1d = alpha.reshape(C).contiguous()

            do_bwd = bool(need_bwd)
            out_fp32 = _out_is_fp32(x_c, se_2d)
            out, lse_dil, lse_ero = ext.soft_mpm2d_fwd(
                x_c, se_2d, bd_1d, be_1d, al_1d, beta_t,
                int(k), float(beta_val), out_fp32, do_bwd
            )
            if do_bwd:
                ctx.save_for_backward(x_c, se_2d, bd_1d, be_1d, al_1d, beta_t, lse_dil, lse_ero)
                ctx.k = int(k)
                ctx.beta_val = float(beta_val)
                ctx.se_shape = se.shape
                ctx.bd_shape = b_dil.shape
                ctx.be_shape = b_ero.shape
                ctx.al_shape = alpha.shape
            return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        with torch.autocast(device_type="cuda", enabled=False):
            ext = _load_ext()
            x_c, se_2d, bd_1d, be_1d, al_1d, beta_t, lse_dil, lse_ero = ctx.saved_tensors
            need_gx = ctx.needs_input_grad[0]
            need_gse = ctx.needs_input_grad[1]
            gx, gse, gbd, gbe, gal = ext.soft_mpm2d_bwd(
                grad_out.contiguous(), x_c, se_2d, bd_1d, be_1d, al_1d, beta_t,
                lse_dil, lse_ero, ctx.k, ctx.beta_val, need_gx, need_gse
            )
            return (
                gx if need_gx else None,
                gse.view(ctx.se_shape) if need_gse else None,
                gbd.view(ctx.bd_shape) if ctx.needs_input_grad[2] else None,
                gbe.view(ctx.be_shape) if ctx.needs_input_grad[3] else None,
                gal.view(ctx.al_shape) if ctx.needs_input_grad[4] else None,
                None,
                None,
                None,
                None,
            )


def soft_mpm2d(x, se, b_dil, b_ero, alpha, k, beta):
    """Fused CUDA SoftMorph2d forward+backward. Note: `need_bwd` MUST be evaluated here, outside
    `Function.forward`, because PyTorch disables grad mode inside `Function.forward`."""
    need_bwd = torch.is_grad_enabled() and (
        x.requires_grad or se.requires_grad or b_dil.requires_grad
        or b_ero.requires_grad or alpha.requires_grad
    )
    beta_t, beta_val = _prep_beta(beta, x.device)
    return _SoftMPM2dFn.apply(x, se, b_dil, b_ero, alpha, beta_t, int(k), beta_val, need_bwd)


# =============================================================================
# 2. Pure Soft Dilation / Erosion / Fused Dilate+Erode (_SoftMorph, GreyMorph2d)
# =============================================================================

def _prep_se_2d(se, k):
    kk = k * k
    if se.dim() == 2 and se.shape[1] == kk:
        return se.contiguous()
    return se.reshape(-1, kk).contiguous()


class _SoftDilate2dFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, se, beta_t, k, beta_val, debias, need_bwd, neutral):
        with torch.autocast(device_type="cuda", enabled=False):
            ext = _load_ext()
            x_c = x.contiguous()
            se_2d = _prep_se_2d(se, k)
            do_bwd = bool(need_bwd)
            out_fp32 = _out_is_fp32(x_c, se_2d)
            out_dil, _, lse_dil, _ = ext.soft_grey2d_fwd(
                x_c, se_2d, beta_t, int(k), float(beta_val), 0, bool(debias), out_fp32, do_bwd, bool(neutral)
            )
            if do_bwd:
                ctx.save_for_backward(x_c, se_2d, beta_t, lse_dil)
                ctx.neutral = bool(neutral)
                ctx.k = int(k)
                ctx.beta_val = float(beta_val)
                ctx.se_shape = se.shape
            return out_dil

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_dil):
        with torch.autocast(device_type="cuda", enabled=False):
            ext = _load_ext()
            x_c, se_2d, beta_t, lse_dil = ctx.saved_tensors
            need_gx = ctx.needs_input_grad[0]
            need_gse = ctx.needs_input_grad[1]
            empty = torch.empty(0, device=x_c.device, dtype=x_c.dtype)
            gx, gse = ext.soft_grey2d_bwd(
                grad_dil.contiguous(), empty, x_c, se_2d, beta_t, lse_dil, empty,
                ctx.k, ctx.beta_val, 0, need_gx, need_gse, ctx.neutral
            )
            return (
                gx if need_gx else None,
                gse.view(ctx.se_shape) if need_gse else None,
                None,
                None,
                None,
                None,
                None,
                None,
            )


class _SoftErode2dFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, se, beta_t, k, beta_val, need_bwd, neutral):
        with torch.autocast(device_type="cuda", enabled=False):
            ext = _load_ext()
            x_c = x.contiguous()
            se_2d = _prep_se_2d(se, k)
            do_bwd = bool(need_bwd)
            out_fp32 = _out_is_fp32(x_c, se_2d)
            _, out_ero, _, lse_ero = ext.soft_grey2d_fwd(
                x_c, se_2d, beta_t, int(k), float(beta_val), 1, False, out_fp32, do_bwd, bool(neutral)
            )
            if do_bwd:
                ctx.save_for_backward(x_c, se_2d, beta_t, lse_ero)
                ctx.neutral = bool(neutral)
                ctx.k = int(k)
                ctx.beta_val = float(beta_val)
                ctx.se_shape = se.shape
            return out_ero

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_ero):
        with torch.autocast(device_type="cuda", enabled=False):
            ext = _load_ext()
            x_c, se_2d, beta_t, lse_ero = ctx.saved_tensors
            need_gx = ctx.needs_input_grad[0]
            need_gse = ctx.needs_input_grad[1]
            empty = torch.empty(0, device=x_c.device, dtype=x_c.dtype)
            gx, gse = ext.soft_grey2d_bwd(
                empty, grad_ero.contiguous(), x_c, se_2d, beta_t, empty, lse_ero,
                ctx.k, ctx.beta_val, 1, need_gx, need_gse, ctx.neutral
            )
            return (
                gx if need_gx else None,
                gse.view(ctx.se_shape) if need_gse else None,
                None,
                None,
                None,
                None,
                None,
            )


class _SoftDilateErode2dFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, se, beta_t, k, beta_val, debias, need_bwd, neutral):
        with torch.autocast(device_type="cuda", enabled=False):
            ext = _load_ext()
            x_c = x.contiguous()
            se_2d = _prep_se_2d(se, k)
            do_bwd = bool(need_bwd)
            out_fp32 = _out_is_fp32(x_c, se_2d)
            out_dil, out_ero, lse_dil, lse_ero = ext.soft_grey2d_fwd(
                x_c, se_2d, beta_t, int(k), float(beta_val), 2, bool(debias), out_fp32, do_bwd, bool(neutral)
            )
            if do_bwd:
                ctx.save_for_backward(x_c, se_2d, beta_t, lse_dil, lse_ero)
                ctx.neutral = bool(neutral)
                ctx.k = int(k)
                ctx.beta_val = float(beta_val)
                ctx.se_shape = se.shape
            return out_dil, out_ero

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_dil, grad_ero):
        with torch.autocast(device_type="cuda", enabled=False):
            ext = _load_ext()
            x_c, se_2d, beta_t, lse_dil, lse_ero = ctx.saved_tensors
            need_gx = ctx.needs_input_grad[0]
            need_gse = ctx.needs_input_grad[1]
            gd = grad_dil.contiguous() if grad_dil is not None else torch.zeros_like(lse_dil)
            ge = grad_ero.contiguous() if grad_ero is not None else torch.zeros_like(lse_ero)
            gx, gse = ext.soft_grey2d_bwd(
                gd, ge, x_c, se_2d, beta_t, lse_dil, lse_ero,
                ctx.k, ctx.beta_val, 2, need_gx, need_gse, ctx.neutral
            )
            return (
                gx if need_gx else None,
                gse.view(ctx.se_shape) if need_gse else None,
                None,
                None,
                None,
                None,
                None,
                None,
            )


# neutral=True: GreyMorph2d(pad="neutral") borders, out-of-image neighbours left out and the soft max/min is a
# log-mean-exp over the in-image ones (see the kernel comment); neutral=False: zero padding (F.unfold)
def soft_dilate2d(x, se, k, beta, debias=False, neutral=False):
    need_bwd = torch.is_grad_enabled() and (x.requires_grad or se.requires_grad)
    beta_t, beta_val = _prep_beta(beta, x.device)
    return _SoftDilate2dFn.apply(x, se, beta_t, int(k), beta_val, bool(debias), need_bwd, bool(neutral))


def soft_erode2d(x, se, k, beta, neutral=False):
    need_bwd = torch.is_grad_enabled() and (x.requires_grad or se.requires_grad)
    beta_t, beta_val = _prep_beta(beta, x.device)
    return _SoftErode2dFn.apply(x, se, beta_t, int(k), beta_val, need_bwd, bool(neutral))


def soft_dilate_erode2d(x, se, k, beta, debias=False, neutral=False):
    need_bwd = torch.is_grad_enabled() and (x.requires_grad or se.requires_grad)
    beta_t, beta_val = _prep_beta(beta, x.device)
    return _SoftDilateErode2dFn.apply(x, se, beta_t, int(k), beta_val, bool(debias), need_bwd, bool(neutral))


# =============================================================================
# 3. StrictMorph2d (Channel-mixing MPM conv + ConvMPM 1x1 mixer)
# =============================================================================

class _StrictMorph2dFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, b_dil, b_ero, prune_keep, beta_t, k, beta_val, bf16_gemm, need_bwd):
        with torch.autocast(device_type="cuda", enabled=False):
            ext = _load_ext()
            x_c = x.contiguous()
            w_c = weight.contiguous()
            bd_c = b_dil.reshape(-1).contiguous()
            be_c = b_ero.reshape(-1).contiguous()
            keep_c = (prune_keep.to(torch.bool).contiguous()
                      if (prune_keep is not None and not bool(prune_keep.all()))
                      else torch.empty(0, device=x.device, dtype=torch.bool))

            do_bwd = bool(need_bwd)
            out_fp32 = _out_is_fp32(x_c, w_c)
            out, lse_dil, lse_ero = ext.strict_morph2d_fwd(
                x_c, w_c, bd_c, be_c, keep_c, beta_t,
                int(k), float(beta_val), bool(bf16_gemm), out_fp32, do_bwd
            )
            if do_bwd:
                ctx.save_for_backward(x_c, w_c, bd_c, be_c, keep_c, beta_t, lse_dil, lse_ero)
                ctx.k = int(k)
                ctx.beta_val = float(beta_val)
                ctx.bf16_gemm = bool(bf16_gemm)
                ctx.bd_shape = b_dil.shape
                ctx.be_shape = b_ero.shape
            return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        with torch.autocast(device_type="cuda", enabled=False):
            ext = _load_ext()
            x_c, w_c, bd_c, be_c, keep_c, beta_t, lse_dil, lse_ero = ctx.saved_tensors
            need_gx = ctx.needs_input_grad[0]
            need_gw = ctx.needs_input_grad[1]
            gx, gw, gbd, gbe = ext.strict_morph2d_bwd(
                grad_out.contiguous(), x_c, w_c, bd_c, be_c, keep_c, beta_t,
                lse_dil, lse_ero, ctx.k, ctx.beta_val, ctx.bf16_gemm, need_gx, need_gw
            )
            return (
                gx if need_gx else None,
                gw if need_gw else None,
                gbd.view(ctx.bd_shape) if ctx.needs_input_grad[2] else None,
                gbe.view(ctx.be_shape) if ctx.needs_input_grad[3] else None,
                None,
                None,
                None,
                None,
                None,
                None,
            )


def strict_morph2d(x, weight, b_dil, b_ero, k, beta, prune_keep=None):
    need_bwd = torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad
        or b_dil.requires_grad or b_ero.requires_grad
    )
    bf16_gemm = _should_use_bf16_gemm(x, weight)
    beta_t, beta_val = _prep_beta(beta, x.device)
    return _StrictMorph2dFn.apply(
        x, weight, b_dil, b_ero, prune_keep, beta_t, int(k), beta_val, bf16_gemm, need_bwd
    )


# =============================================================================
# 4. Pruning / Calibration Helpers
# =============================================================================

@torch.no_grad()
def soft_morph2d_winner_rates(x, se, k):
    ext = _load_ext()
    C = x.shape[1]
    return ext.soft_morph2d_winner_rates(x.contiguous(), se.reshape(C, k * k).contiguous(), int(k))


@torch.no_grad()
def mpm1x1_routing_counts(sel, W):
    ext = _load_ext()
    rmax, rmin = ext.mpm1x1_routing_counts(sel.contiguous(), W.contiguous())
    return rmax, rmin


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Build / verify the morph_cuda extension.")
    p.add_argument("--verbose", action="store_true", help="Print compiler commands during JIT build")
    args = p.parse_args()
    print(f"torch={torch.__version__}  cuda_available={torch.cuda.is_available()}")
    ext = _load_ext(verbose=args.verbose)
    print(f"morph_cuda loaded: {ext is not None} ({ext})")
