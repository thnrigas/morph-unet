//
// C++ PyTorch extension bindings for morph_cuda kernels.
//

#include <torch/extension.h>
#include <vector>

namespace morph_cuda {

std::vector<at::Tensor> soft_mpm2d_fwd_cuda(
    const at::Tensor& x,
    const at::Tensor& se,
    const at::Tensor& b_dil,
    const at::Tensor& b_ero,
    const at::Tensor& alpha,
    const at::Tensor& beta_t,
    int64_t k,
    double beta_scalar,
    bool out_fp32,
    bool need_bwd);

std::vector<at::Tensor> soft_mpm2d_bwd_cuda(
    const at::Tensor& grad_out,
    const at::Tensor& x,
    const at::Tensor& se,
    const at::Tensor& b_dil,
    const at::Tensor& b_ero,
    const at::Tensor& alpha,
    const at::Tensor& beta_t,
    const at::Tensor& lse_dil,
    const at::Tensor& lse_ero,
    int64_t k,
    double beta_scalar,
    bool need_gx,
    bool need_gse);

std::vector<at::Tensor> soft_grey2d_fwd_cuda(
    const at::Tensor& x,
    const at::Tensor& se,
    const at::Tensor& beta_t,
    int64_t k,
    double beta_scalar,
    int64_t mode,
    bool debias,
    bool out_fp32,
    bool need_bwd,
    bool neutral);

std::vector<at::Tensor> soft_grey2d_bwd_cuda(
    const at::Tensor& grad_dil,
    const at::Tensor& grad_ero,
    const at::Tensor& x,
    const at::Tensor& se,
    const at::Tensor& beta_t,
    const at::Tensor& lse_dil,
    const at::Tensor& lse_ero,
    int64_t k,
    double beta_scalar,
    int64_t mode,
    bool need_gx,
    bool need_gse,
    bool neutral);

std::vector<at::Tensor> strict_morph2d_fwd_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& b_dil,
    const at::Tensor& b_ero,
    const at::Tensor& prune_keep,
    const at::Tensor& beta_t,
    int64_t k,
    double beta_scalar,
    bool bf16_gemm,
    bool out_fp32,
    bool need_bwd);

std::vector<at::Tensor> strict_morph2d_bwd_cuda(
    const at::Tensor& grad_out,
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& b_dil,
    const at::Tensor& b_ero,
    const at::Tensor& prune_keep,
    const at::Tensor& beta_t,
    const at::Tensor& lse_dil,
    const at::Tensor& lse_ero,
    int64_t k,
    double beta_scalar,
    bool bf16_gemm,
    bool need_gx,
    bool need_gw);

at::Tensor soft_morph2d_winner_rates_cuda(
    const at::Tensor& x,
    const at::Tensor& se,
    int64_t k);

std::vector<at::Tensor> mpm1x1_routing_counts_cuda(
    const at::Tensor& sel,
    const at::Tensor& W);

} // namespace morph_cuda

namespace {

#define CHECK_CUDA_CONTIGUOUS(t, name) \
    TORCH_CHECK((t).is_cuda(), name " must be a CUDA tensor"); \
    TORCH_CHECK((t).is_contiguous(), name " must be contiguous")

inline void check_beta_tensor(const at::Tensor& beta_t) {
    if (beta_t.defined() && beta_t.numel() > 0) {
        CHECK_CUDA_CONTIGUOUS(beta_t, "beta_t");
        TORCH_CHECK(beta_t.scalar_type() == at::kFloat && beta_t.numel() == 1,
                    "beta_t must be a 1-element float32 CUDA tensor (or empty)");
    }
}

std::vector<at::Tensor> soft_mpm2d_fwd(
    const at::Tensor& x,
    const at::Tensor& se,
    const at::Tensor& b_dil,
    const at::Tensor& b_ero,
    const at::Tensor& alpha,
    const at::Tensor& beta_t,
    int64_t k,
    double beta_scalar,
    bool out_fp32,
    bool need_bwd)
{
    CHECK_CUDA_CONTIGUOUS(x, "x");
    CHECK_CUDA_CONTIGUOUS(se, "se");
    CHECK_CUDA_CONTIGUOUS(b_dil, "b_dil");
    CHECK_CUDA_CONTIGUOUS(b_ero, "b_ero");
    CHECK_CUDA_CONTIGUOUS(alpha, "alpha");
    check_beta_tensor(beta_t);
    TORCH_CHECK(x.dim() == 4, "x must be 4D (B, C, H, W)");
    TORCH_CHECK(k >= 1 && (k % 2 == 1), "k must be a positive odd integer");
    const int64_t C = x.size(1);
    TORCH_CHECK(se.dim() == 2 && se.size(0) == C && se.size(1) == k * k,
                "se must have shape (C, k*k)");
    TORCH_CHECK(b_dil.numel() == C && b_ero.numel() == C && alpha.numel() == C,
                "b_dil, b_ero, alpha must each have C elements");
    return morph_cuda::soft_mpm2d_fwd_cuda(
        x, se, b_dil, b_ero, alpha, beta_t, k, beta_scalar, out_fp32, need_bwd);
}

std::vector<at::Tensor> soft_mpm2d_bwd(
    const at::Tensor& grad_out,
    const at::Tensor& x,
    const at::Tensor& se,
    const at::Tensor& b_dil,
    const at::Tensor& b_ero,
    const at::Tensor& alpha,
    const at::Tensor& beta_t,
    const at::Tensor& lse_dil,
    const at::Tensor& lse_ero,
    int64_t k,
    double beta_scalar,
    bool need_gx,
    bool need_gse)
{
    CHECK_CUDA_CONTIGUOUS(grad_out, "grad_out");
    CHECK_CUDA_CONTIGUOUS(x, "x");
    CHECK_CUDA_CONTIGUOUS(se, "se");
    CHECK_CUDA_CONTIGUOUS(b_dil, "b_dil");
    CHECK_CUDA_CONTIGUOUS(b_ero, "b_ero");
    CHECK_CUDA_CONTIGUOUS(alpha, "alpha");
    CHECK_CUDA_CONTIGUOUS(lse_dil, "lse_dil");
    CHECK_CUDA_CONTIGUOUS(lse_ero, "lse_ero");
    check_beta_tensor(beta_t);
    return morph_cuda::soft_mpm2d_bwd_cuda(
        grad_out, x, se, b_dil, b_ero, alpha, beta_t, lse_dil, lse_ero,
        k, beta_scalar, need_gx, need_gse);
}

std::vector<at::Tensor> soft_grey2d_fwd(
    const at::Tensor& x,
    const at::Tensor& se,
    const at::Tensor& beta_t,
    int64_t k,
    double beta_scalar,
    int64_t mode,
    bool debias,
    bool out_fp32,
    bool need_bwd,
    bool neutral)
{
    CHECK_CUDA_CONTIGUOUS(x, "x");
    CHECK_CUDA_CONTIGUOUS(se, "se");
    check_beta_tensor(beta_t);
    TORCH_CHECK(x.dim() == 4, "x must be 4D (B, C, H, W)");
    TORCH_CHECK(k >= 1 && (k % 2 == 1), "k must be a positive odd integer");
    TORCH_CHECK(mode >= 0 && mode <= 2, "mode must be 0 (dilate), 1 (erode), or 2 (both)");
    const int64_t C = x.size(1);
    TORCH_CHECK(se.dim() == 2 && (se.size(0) == C || se.size(0) == 1) && se.size(1) == k * k,
                "se must have shape (C, k*k) or (1, k*k)");
    return morph_cuda::soft_grey2d_fwd_cuda(
        x, se, beta_t, k, beta_scalar, mode, debias, out_fp32, need_bwd, neutral);
}

std::vector<at::Tensor> soft_grey2d_bwd(
    const at::Tensor& grad_dil,
    const at::Tensor& grad_ero,
    const at::Tensor& x,
    const at::Tensor& se,
    const at::Tensor& beta_t,
    const at::Tensor& lse_dil,
    const at::Tensor& lse_ero,
    int64_t k,
    double beta_scalar,
    int64_t mode,
    bool need_gx,
    bool need_gse,
    bool neutral)
{
    CHECK_CUDA_CONTIGUOUS(x, "x");
    CHECK_CUDA_CONTIGUOUS(se, "se");
    check_beta_tensor(beta_t);
    if (mode != 1) {
        CHECK_CUDA_CONTIGUOUS(grad_dil, "grad_dil");
        CHECK_CUDA_CONTIGUOUS(lse_dil, "lse_dil");
    }
    if (mode != 0) {
        CHECK_CUDA_CONTIGUOUS(grad_ero, "grad_ero");
        CHECK_CUDA_CONTIGUOUS(lse_ero, "lse_ero");
    }
    return morph_cuda::soft_grey2d_bwd_cuda(
        grad_dil, grad_ero, x, se, beta_t, lse_dil, lse_ero, k, beta_scalar, mode, need_gx, need_gse, neutral);
}

std::vector<at::Tensor> strict_morph2d_fwd(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& b_dil,
    const at::Tensor& b_ero,
    const at::Tensor& prune_keep,
    const at::Tensor& beta_t,
    int64_t k,
    double beta_scalar,
    bool bf16_gemm,
    bool out_fp32,
    bool need_bwd)
{
    CHECK_CUDA_CONTIGUOUS(x, "x");
    CHECK_CUDA_CONTIGUOUS(weight, "weight");
    CHECK_CUDA_CONTIGUOUS(b_dil, "b_dil");
    CHECK_CUDA_CONTIGUOUS(b_ero, "b_ero");
    check_beta_tensor(beta_t);
    TORCH_CHECK(x.dim() == 4, "x must be 4D (B, C_in, H, W)");
    TORCH_CHECK(k >= 1 && (k % 2 == 1), "k must be a positive odd integer");
    TORCH_CHECK(weight.dim() == 2 && weight.size(1) == x.size(1) * k * k,
                "weight must have shape (C_out, C_in*k*k)");
    TORCH_CHECK(b_dil.numel() == weight.size(0) && b_ero.numel() == weight.size(0),
                "b_dil and b_ero must have C_out elements");
    return morph_cuda::strict_morph2d_fwd_cuda(
        x, weight, b_dil, b_ero, prune_keep, beta_t, k, beta_scalar, bf16_gemm, out_fp32, need_bwd);
}

std::vector<at::Tensor> strict_morph2d_bwd(
    const at::Tensor& grad_out,
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& b_dil,
    const at::Tensor& b_ero,
    const at::Tensor& prune_keep,
    const at::Tensor& beta_t,
    const at::Tensor& lse_dil,
    const at::Tensor& lse_ero,
    int64_t k,
    double beta_scalar,
    bool bf16_gemm,
    bool need_gx,
    bool need_gw)
{
    CHECK_CUDA_CONTIGUOUS(grad_out, "grad_out");
    CHECK_CUDA_CONTIGUOUS(x, "x");
    CHECK_CUDA_CONTIGUOUS(weight, "weight");
    CHECK_CUDA_CONTIGUOUS(b_dil, "b_dil");
    CHECK_CUDA_CONTIGUOUS(b_ero, "b_ero");
    CHECK_CUDA_CONTIGUOUS(lse_dil, "lse_dil");
    CHECK_CUDA_CONTIGUOUS(lse_ero, "lse_ero");
    check_beta_tensor(beta_t);
    return morph_cuda::strict_morph2d_bwd_cuda(
        grad_out, x, weight, b_dil, b_ero, prune_keep, beta_t,
        lse_dil, lse_ero, k, beta_scalar, bf16_gemm, need_gx, need_gw);
}

at::Tensor soft_morph2d_winner_rates(
    const at::Tensor& x,
    const at::Tensor& se,
    int64_t k)
{
    CHECK_CUDA_CONTIGUOUS(x, "x");
    CHECK_CUDA_CONTIGUOUS(se, "se");
    TORCH_CHECK(x.dim() == 4 && se.dim() == 2 && se.size(0) == x.size(1) && se.size(1) == k * k,
                "invalid shapes for soft_morph2d_winner_rates");
    return morph_cuda::soft_morph2d_winner_rates_cuda(x, se, k);
}

std::vector<at::Tensor> mpm1x1_routing_counts(
    const at::Tensor& sel,
    const at::Tensor& W)
{
    CHECK_CUDA_CONTIGUOUS(sel, "sel");
    CHECK_CUDA_CONTIGUOUS(W, "W");
    TORCH_CHECK(sel.dim() == 2 && W.dim() == 2 && sel.size(1) == W.size(1),
                "sel must be (P, C_in) and W must be (C_out, C_in)");
    return morph_cuda::mpm1x1_routing_counts_cuda(sel, W);
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Fused CUDA kernels for trainable soft-morphological neural network layers";
    m.def("soft_mpm2d_fwd", &soft_mpm2d_fwd, "Fused SoftMorph2d (MPM) forward (CUDA)");
    m.def("soft_mpm2d_bwd", &soft_mpm2d_bwd, "Fused SoftMorph2d (MPM) backward (CUDA)");
    m.def("soft_grey2d_fwd", &soft_grey2d_fwd, "Fused soft dilation/erosion/both forward (CUDA)");
    m.def("soft_grey2d_bwd", &soft_grey2d_bwd, "Fused soft dilation/erosion/both backward (CUDA)");
    m.def("strict_morph2d_fwd", &strict_morph2d_fwd, "Fused StrictMorph2d forward (CUDA)");
    m.def("strict_morph2d_bwd", &strict_morph2d_bwd, "Fused StrictMorph2d backward (CUDA)");
    m.def("soft_morph2d_winner_rates", &soft_morph2d_winner_rates, "SoftMorph2d off-centre winner rate (CUDA)");
    m.def("mpm1x1_routing_counts", &mpm1x1_routing_counts, "ConvMPM 1x1 routing counts (CUDA)");
}
