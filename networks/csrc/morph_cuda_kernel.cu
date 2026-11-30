//
// Fused CUDA kernels for trainable soft-morphological operations:
//   1. soft_mpm2d          : Depthwise Max-Plus-Min (MPM) neuron (SoftMorph2d)
//                            Fuses unfold + shared-SE + biased dilation LSE + biased erosion LSE
//                            with 2D halo shared-memory tiling (fwd) and zero-atomic gather (bwd).
//   2. soft_dilate2d       : Depthwise / bank soft dilation with optional LSE debias
//   3. soft_erode2d        : Depthwise / bank classical soft erosion
//   4. soft_dilate_erode2d : Fused simultaneous soft dilation + soft erosion (Gradient, Leveling,
//                            MorphAttentionGate first hop, MorphConsistencyLoss)
//   5. strict_morph2d      : Channel-mixing MPM convolution (StrictMorph2d / ConvMPMUnit)
//                            Batch-chunked implicit-im2col + dual row-max/exp + BF16/TF32 cuBLAS
//                            Tensor-Core GEMMs + fused logaddexp epilogue and zero-atomic col2im.
//   6. Calibration helpers : Winner-rate (SoftMorph2d) and 1x1 MPM routing histograms (ConvMPM).
//
// Note on `beta`: every kernel accepts an optional device pointer `const float* beta_ptr` (plus a
// host scalar fallback when called with a Python float), so `nn.Module` buffers on CUDA never call
// `beta.item()` and never trigger a GPU->CPU stream synchronization.
//

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace morph_cuda {

// -----------------------------------------------------------------------------
// Scalar / math / atomic / warp-reduction utilities
// -----------------------------------------------------------------------------

template <typename scalar_t>
using acc_type_of = std::conditional_t<std::is_same_v<scalar_t, double>, double, float>;

__host__ __device__ __forceinline__ float  m_exp(float x)  { return ::expf(x); }
__host__ __device__ __forceinline__ double m_exp(double x) { return ::exp(x); }
__host__ __device__ __forceinline__ float  m_log(float x)  { return ::logf(x); }
__host__ __device__ __forceinline__ double m_log(double x) { return ::log(x); }
__host__ __device__ __forceinline__ float  m_log1p(float x)  { return ::log1pf(x); }
__host__ __device__ __forceinline__ double m_log1p(double x) { return ::log1p(x); }
__host__ __device__ __forceinline__ float  m_max(float a, float b)  { return ::fmaxf(a, b); }
__host__ __device__ __forceinline__ double m_max(double a, double b) { return ::fmax(a, b); }
__host__ __device__ __forceinline__ float  m_min(float a, float b)  { return ::fminf(a, b); }
__host__ __device__ __forceinline__ double m_min(double a, double b) { return ::fmin(a, b); }
__host__ __device__ __forceinline__ float  m_abs(float x)  { return ::fabsf(x); }
__host__ __device__ __forceinline__ double m_abs(double x) { return ::fabs(x); }
__host__ __device__ __forceinline__ bool   m_isfinite(float x)  { return isfinite(x); }
__host__ __device__ __forceinline__ bool   m_isfinite(double x) { return isfinite(x); }

template <typename acc_t>
__host__ __device__ __forceinline__ acc_t neg_inf() {
    return -INFINITY;
}

template <typename acc_t>
__device__ __forceinline__ acc_t load_beta(const float* __restrict__ beta_ptr, acc_t beta_val) {
    return (beta_ptr != nullptr) ? static_cast<acc_t>(*beta_ptr) : beta_val;
}

template <typename acc_t>
__host__ __device__ __forceinline__ acc_t safe_exp_diff(acc_t val, acc_t ref) {
    if (!m_isfinite(ref) || val <= static_cast<acc_t>(-1e38)) {
        return (val == ref && m_isfinite(val)) ? static_cast<acc_t>(1) : static_cast<acc_t>(0);
    }
    return m_exp(val - ref);
}

template <typename acc_t>
__host__ __device__ __forceinline__ acc_t m_logaddexp(acc_t a, acc_t b) {
    if (a == b && !m_isfinite(a)) return a;
    acc_t mx = m_max(a, b);
    acc_t mn = m_min(a, b);
    if (!m_isfinite(mx)) return mx;
    return mx + m_log1p(m_exp(mn - mx));
}

__device__ __forceinline__ void gpu_atomic_add(float* addr, float val) {
    atomicAdd(addr, val);
}

__device__ __forceinline__ void gpu_atomic_add(double* addr, double val) {
#if __CUDA_ARCH__ >= 600
    atomicAdd(addr, val);
#else
    unsigned long long int* addr_as_ull = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int old = *addr_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(
            addr_as_ull, assumed,
            __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
}

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <typename T>
__device__ __forceinline__ T warp_allreduce_max(T val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = m_max(val, __shfl_xor_sync(0xffffffffu, val, mask));
    }
    return val;
}

constexpr int TILE_W = 32;
constexpr int TILE_H = 8;
constexpr int BLOCK_THREADS = TILE_W * TILE_H;   // 256 = 8 warps
constexpr int NUM_WARPS = BLOCK_THREADS / 32;    // 8

// =============================================================================
// 1. Depthwise SoftMorph2d (MPM neuron): forward & backward
// =============================================================================

template <typename in_t, typename out_t, typename acc_t, int K>
__global__ void soft_mpm2d_fwd_kernel(
    const in_t* __restrict__ x,
    const acc_t* __restrict__ se,
    const acc_t* __restrict__ b_dil,
    const acc_t* __restrict__ b_ero,
    const acc_t* __restrict__ alpha,
    const float* __restrict__ beta_ptr,
    out_t* __restrict__ out,
    acc_t* __restrict__ lse_dil,
    acc_t* __restrict__ lse_ero,
    int64_t BC, int C, int H, int W,
    acc_t beta_scalar, bool need_bwd)
{
    constexpr int PAD = K / 2;
    constexpr int KK = K * K;
    constexpr int SH = TILE_H + 2 * PAD;
    constexpr int SW = TILE_W + 2 * PAD;
    constexpr int SW_STRIDE = SW + 1;

    __shared__ acc_t smem_x[SH * SW_STRIDE];
    __shared__ acc_t smem_se[KK];

    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const acc_t inv_beta = static_cast<acc_t>(1) / beta;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;

    const int n_tiles_x = (W + TILE_W - 1) / TILE_W;
    const int tile_y = blockIdx.x / n_tiles_x;
    const int tile_x = blockIdx.x % n_tiles_x;
    const int h0 = tile_y * TILE_H;
    const int w0 = tile_x * TILE_W;
    const int h = h0 + ty;
    const int w = w0 + tx;
    const int64_t HW = static_cast<int64_t>(H) * W;

    for (int64_t bc = blockIdx.y; bc < BC; bc += gridDim.y) {
        const int c = static_cast<int>(bc % C);
        const in_t* x_plane = x + bc * HW;

        for (int i = tid; i < KK; i += BLOCK_THREADS) {
            smem_se[i] = se[c * KK + i];
        }
        for (int idx = tid; idx < SH * SW; idx += BLOCK_THREADS) {
            const int sh = idx / SW;
            const int sw = idx % SW;
            const int gh = h0 + sh - PAD;
            const int gw = w0 + sw - PAD;
            acc_t val = (gh >= 0 && gh < H && gw >= 0 && gw < W)
                        ? static_cast<acc_t>(x_plane[gh * W + gw])
                        : static_cast<acc_t>(0);
            smem_x[sh * SW_STRIDE + sw] = val;
        }
        __syncthreads();

        if (h < H && w < W) {
            const acc_t bd = b_dil[c];
            const acc_t be = b_ero[c];
            const acc_t al = alpha[c];

            acc_t m_dil = beta * bd;
            acc_t m_ero = -beta * be;

            if constexpr (K <= 7) {
                acc_t v[KK];
                #pragma unroll
                for (int kh = 0; kh < K; ++kh) {
                    #pragma unroll
                    for (int kw = 0; kw < K; ++kw) {
                        const int m = kh * K + kw;
                        v[m] = smem_x[(ty + kh) * SW_STRIDE + (tx + kw)] + smem_se[m];
                        const acc_t bv = beta * v[m];
                        m_dil = m_max(m_dil, bv);
                        m_ero = m_max(m_ero, -bv);
                    }
                }
                acc_t s_dil = safe_exp_diff(beta * bd, m_dil);
                acc_t s_ero = safe_exp_diff(-beta * be, m_ero);
                #pragma unroll
                for (int m = 0; m < KK; ++m) {
                    const acc_t bv = beta * v[m];
                    s_dil += safe_exp_diff(bv, m_dil);
                    s_ero += safe_exp_diff(-bv, m_ero);
                }
                const acc_t ld = m_dil + m_log(s_dil);
                const acc_t le = m_ero + m_log(s_ero);
                const int64_t out_idx = bc * HW + static_cast<int64_t>(h) * W + w;
                out[out_idx] = static_cast<out_t>(al * (ld - le) * inv_beta);
                if (need_bwd) {
                    lse_dil[out_idx] = ld;
                    lse_ero[out_idx] = le;
                }
            } else {
                #pragma unroll
                for (int kh = 0; kh < K; ++kh) {
                    #pragma unroll
                    for (int kw = 0; kw < K; ++kw) {
                        const int m = kh * K + kw;
                        const acc_t bv = beta * (smem_x[(ty + kh) * SW_STRIDE + (tx + kw)] + smem_se[m]);
                        m_dil = m_max(m_dil, bv);
                        m_ero = m_max(m_ero, -bv);
                    }
                }
                acc_t s_dil = safe_exp_diff(beta * bd, m_dil);
                acc_t s_ero = safe_exp_diff(-beta * be, m_ero);
                #pragma unroll
                for (int kh = 0; kh < K; ++kh) {
                    #pragma unroll
                    for (int kw = 0; kw < K; ++kw) {
                        const int m = kh * K + kw;
                        const acc_t bv = beta * (smem_x[(ty + kh) * SW_STRIDE + (tx + kw)] + smem_se[m]);
                        s_dil += safe_exp_diff(bv, m_dil);
                        s_ero += safe_exp_diff(-bv, m_ero);
                    }
                }
                const acc_t ld = m_dil + m_log(s_dil);
                const acc_t le = m_ero + m_log(s_ero);
                const int64_t out_idx = bc * HW + static_cast<int64_t>(h) * W + w;
                out[out_idx] = static_cast<out_t>(al * (ld - le) * inv_beta);
                if (need_bwd) {
                    lse_dil[out_idx] = ld;
                    lse_ero[out_idx] = le;
                }
            }
        }
        __syncthreads();
    }
}

template <typename in_t, typename out_t, typename acc_t>
__global__ void soft_mpm2d_fwd_generic_kernel(
    const in_t* __restrict__ x,
    const acc_t* __restrict__ se,
    const acc_t* __restrict__ b_dil,
    const acc_t* __restrict__ b_ero,
    const acc_t* __restrict__ alpha,
    const float* __restrict__ beta_ptr,
    out_t* __restrict__ out,
    acc_t* __restrict__ lse_dil,
    acc_t* __restrict__ lse_ero,
    int64_t BC, int C, int H, int W, int K,
    acc_t beta_scalar, bool need_bwd)
{
    extern __shared__ char raw_smem[];
    const int pad = K / 2;
    const int kk = K * K;
    const int sh_dim = TILE_H + 2 * pad;
    const int sw_dim = TILE_W + 2 * pad;
    const int sw_stride = sw_dim + 1;

    acc_t* smem_x = reinterpret_cast<acc_t*>(raw_smem);
    acc_t* smem_se = smem_x + sh_dim * sw_stride;

    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const acc_t inv_beta = static_cast<acc_t>(1) / beta;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;

    const int n_tiles_x = (W + TILE_W - 1) / TILE_W;
    const int tile_y = blockIdx.x / n_tiles_x;
    const int tile_x = blockIdx.x % n_tiles_x;
    const int h0 = tile_y * TILE_H;
    const int w0 = tile_x * TILE_W;
    const int h = h0 + ty;
    const int w = w0 + tx;
    const int64_t HW = static_cast<int64_t>(H) * W;

    for (int64_t bc = blockIdx.y; bc < BC; bc += gridDim.y) {
        const int c = static_cast<int>(bc % C);
        const in_t* x_plane = x + bc * HW;

        for (int i = tid; i < kk; i += BLOCK_THREADS) {
            smem_se[i] = se[c * kk + i];
        }
        for (int idx = tid; idx < sh_dim * sw_dim; idx += BLOCK_THREADS) {
            const int sh = idx / sw_dim;
            const int sw = idx % sw_dim;
            const int gh = h0 + sh - pad;
            const int gw = w0 + sw - pad;
            smem_x[sh * sw_stride + sw] = (gh >= 0 && gh < H && gw >= 0 && gw < W)
                ? static_cast<acc_t>(x_plane[gh * W + gw])
                : static_cast<acc_t>(0);
        }
        __syncthreads();

        if (h < H && w < W) {
            const acc_t bd = b_dil[c];
            const acc_t be = b_ero[c];
            const acc_t al = alpha[c];
            acc_t m_dil = beta * bd;
            acc_t m_ero = -beta * be;
            for (int kh = 0; kh < K; ++kh) {
                for (int kw = 0; kw < K; ++kw) {
                    const int m = kh * K + kw;
                    const acc_t bv = beta * (smem_x[(ty + kh) * sw_stride + (tx + kw)] + smem_se[m]);
                    m_dil = m_max(m_dil, bv);
                    m_ero = m_max(m_ero, -bv);
                }
            }
            acc_t s_dil = safe_exp_diff(beta * bd, m_dil);
            acc_t s_ero = safe_exp_diff(-beta * be, m_ero);
            for (int kh = 0; kh < K; ++kh) {
                for (int kw = 0; kw < K; ++kw) {
                    const int m = kh * K + kw;
                    const acc_t bv = beta * (smem_x[(ty + kh) * sw_stride + (tx + kw)] + smem_se[m]);
                    s_dil += safe_exp_diff(bv, m_dil);
                    s_ero += safe_exp_diff(-bv, m_ero);
                }
            }
            const acc_t ld = m_dil + m_log(s_dil);
            const acc_t le = m_ero + m_log(s_ero);
            const int64_t out_idx = bc * HW + static_cast<int64_t>(h) * W + w;
            out[out_idx] = static_cast<out_t>(al * (ld - le) * inv_beta);
            if (need_bwd) {
                lse_dil[out_idx] = ld;
                lse_ero[out_idx] = le;
            }
        }
        __syncthreads();
    }
}

template <typename x_t, typename go_t, typename acc_t, int K>
__global__ void soft_mpm2d_bwd_kernel(
    const go_t* __restrict__ grad_out,
    const x_t* __restrict__ x,
    const acc_t* __restrict__ se,
    const acc_t* __restrict__ b_dil,
    const acc_t* __restrict__ b_ero,
    const acc_t* __restrict__ alpha,
    const float* __restrict__ beta_ptr,
    const acc_t* __restrict__ lse_dil,
    const acc_t* __restrict__ lse_ero,
    x_t* __restrict__ grad_x,
    acc_t* __restrict__ grad_se,
    acc_t* __restrict__ grad_b_dil,
    acc_t* __restrict__ grad_b_ero,
    acc_t* __restrict__ grad_alpha,
    int64_t BC, int C, int H, int W,
    acc_t beta_scalar,
    bool need_gx, bool need_gse)
{
    constexpr int PAD = K / 2;
    constexpr int KK = K * K;
    constexpr int SH = TILE_H + 2 * PAD;
    constexpr int SW = TILE_W + 2 * PAD;
    constexpr int SW_STRIDE = SW + 1;

    __shared__ acc_t smem_g[SH * SW_STRIDE];
    __shared__ acc_t smem_ld[SH * SW_STRIDE];
    __shared__ acc_t smem_le[SH * SW_STRIDE];
    __shared__ acc_t smem_se[KK];
    __shared__ acc_t smem_se_warp[NUM_WARPS * KK];
    __shared__ acc_t smem_scalars[NUM_WARPS * 3];

    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const acc_t inv_beta = static_cast<acc_t>(1) / beta;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    const int n_tiles_x = (W + TILE_W - 1) / TILE_W;
    const int tile_y = blockIdx.x / n_tiles_x;
    const int tile_x = blockIdx.x % n_tiles_x;
    const int h0 = tile_y * TILE_H;
    const int w0 = tile_x * TILE_W;
    const int h = h0 + ty;
    const int w = w0 + tx;
    const bool valid = (h < H && w < W);
    const bool is_border = valid && (h < PAD || h >= H - PAD || w < PAD || w >= W - PAD);
    const int64_t HW = static_cast<int64_t>(H) * W;

    for (int64_t bc = blockIdx.y; bc < BC; bc += gridDim.y) {
        const int c = static_cast<int>(bc % C);
        const go_t* go_plane = grad_out + bc * HW;
        const x_t* x_plane = x + bc * HW;
        const acc_t* ld_plane = lse_dil + bc * HW;
        const acc_t* le_plane = lse_ero + bc * HW;

        for (int i = tid; i < KK; i += BLOCK_THREADS) {
            smem_se[i] = se[c * KK + i];
        }
        for (int idx = tid; idx < SH * SW; idx += BLOCK_THREADS) {
            const int sh = idx / SW;
            const int sw = idx % SW;
            const int gh = h0 + sh - PAD;
            const int gw = w0 + sw - PAD;
            const int sm_idx = sh * SW_STRIDE + sw;
            if (gh >= 0 && gh < H && gw >= 0 && gw < W) {
                const int64_t p_idx = static_cast<int64_t>(gh) * W + gw;
                smem_g[sm_idx]  = static_cast<acc_t>(go_plane[p_idx]);
                smem_ld[sm_idx] = ld_plane[p_idx];
                smem_le[sm_idx] = le_plane[p_idx];
            } else {
                smem_g[sm_idx]  = static_cast<acc_t>(0);
                smem_ld[sm_idx] = static_cast<acc_t>(0);
                smem_le[sm_idx] = static_cast<acc_t>(0);
            }
        }
        __syncthreads();

        const acc_t bd = b_dil[c];
        const acc_t be = b_ero[c];
        const acc_t al = alpha[c];
        const acc_t x_val = valid ? static_cast<acc_t>(x_plane[static_cast<int64_t>(h) * W + w]) : static_cast<acc_t>(0);

        const int self_sm = (ty + PAD) * SW_STRIDE + (tx + PAD);
        const acc_t g_self = valid ? smem_g[self_sm] : static_cast<acc_t>(0);
        const acc_t ld_self = valid ? smem_ld[self_sm] : static_cast<acc_t>(0);
        const acc_t le_self = valid ? smem_le[self_sm] : static_cast<acc_t>(0);

        acc_t gx_acc = static_cast<acc_t>(0);

        #pragma unroll
        for (int kh = 0; kh < K; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < K; ++kw) {
                const int m = kh * K + kw;
                const acc_t se_m = smem_se[m];
                acc_t se_contrib = static_cast<acc_t>(0);

                if (valid) {
                    const int oh = h - kh + PAD;
                    const int ow = w - kw + PAD;
                    if (oh >= 0 && oh < H && ow >= 0 && ow < W) {
                        const int sm_idx = (ty + 2 * PAD - kh) * SW_STRIDE + (tx + 2 * PAD - kw);
                        const acc_t go_o = smem_g[sm_idx];
                        const acc_t ld_o = smem_ld[sm_idx];
                        const acc_t le_o = smem_le[sm_idx];
                        const acc_t v = x_val + se_m;
                        const acc_t c_val = go_o * (safe_exp_diff(beta * v, ld_o) + safe_exp_diff(-beta * v, le_o));
                        gx_acc += c_val;
                        se_contrib += c_val;
                    }
                    if (need_gse && is_border) {
                        const int ih = h + kh - PAD;
                        const int iw = w + kw - PAD;
                        if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
                            se_contrib += g_self * (safe_exp_diff(beta * se_m, ld_self)
                                                  + safe_exp_diff(-beta * se_m, le_self));
                        }
                    }
                }
                if (need_gse) {
                    acc_t wsum = warp_reduce_sum(se_contrib);
                    if (lane == 0) {
                        smem_se_warp[warp_id * KK + m] = wsum;
                    }
                }
            }
        }

        if (need_gx && valid) {
            grad_x[bc * HW + static_cast<int64_t>(h) * W + w] = static_cast<x_t>(al * gx_acc);
        }

        acc_t d_bd = valid ? (al * g_self) * safe_exp_diff(beta * bd, ld_self) : static_cast<acc_t>(0);
        acc_t d_be = valid ? (al * g_self) * safe_exp_diff(-beta * be, le_self) : static_cast<acc_t>(0);
        acc_t d_al = valid ? g_self * (ld_self - le_self) * inv_beta : static_cast<acc_t>(0);

        d_bd = warp_reduce_sum(d_bd);
        d_be = warp_reduce_sum(d_be);
        d_al = warp_reduce_sum(d_al);
        if (lane == 0) {
            smem_scalars[warp_id * 3 + 0] = d_bd;
            smem_scalars[warp_id * 3 + 1] = d_be;
            smem_scalars[warp_id * 3 + 2] = d_al;
        }
        __syncthreads();

        if (need_gse) {
            for (int i = tid; i < KK; i += BLOCK_THREADS) {
                acc_t sum8 = static_cast<acc_t>(0);
                #pragma unroll
                for (int w_id = 0; w_id < NUM_WARPS; ++w_id) {
                    sum8 += smem_se_warp[w_id * KK + i];
                }
                gpu_atomic_add(&grad_se[c * KK + i], al * sum8);
            }
        }
        if (tid < 3) {
            acc_t sum8 = static_cast<acc_t>(0);
            #pragma unroll
            for (int w_id = 0; w_id < NUM_WARPS; ++w_id) {
                sum8 += smem_scalars[w_id * 3 + tid];
            }
            if (tid == 0) gpu_atomic_add(&grad_b_dil[c], sum8);
            else if (tid == 1) gpu_atomic_add(&grad_b_ero[c], sum8);
            else gpu_atomic_add(&grad_alpha[c], sum8);
        }
        __syncthreads();
    }
}

template <typename x_t, typename go_t, typename acc_t>
__global__ void soft_mpm2d_bwd_generic_kernel(
    const go_t* __restrict__ grad_out,
    const x_t* __restrict__ x,
    const acc_t* __restrict__ se,
    const acc_t* __restrict__ b_dil,
    const acc_t* __restrict__ b_ero,
    const acc_t* __restrict__ alpha,
    const float* __restrict__ beta_ptr,
    const acc_t* __restrict__ lse_dil,
    const acc_t* __restrict__ lse_ero,
    x_t* __restrict__ grad_x,
    acc_t* __restrict__ grad_se,
    acc_t* __restrict__ grad_b_dil,
    acc_t* __restrict__ grad_b_ero,
    acc_t* __restrict__ grad_alpha,
    int64_t BC, int C, int H, int W, int K,
    acc_t beta_scalar,
    bool need_gx, bool need_gse)
{
    extern __shared__ char raw_smem[];
    const int pad = K / 2;
    const int kk = K * K;
    const int sh_dim = TILE_H + 2 * pad;
    const int sw_dim = TILE_W + 2 * pad;
    const int sw_stride = sw_dim + 1;
    const int plane_elems = sh_dim * sw_stride;

    acc_t* smem_g  = reinterpret_cast<acc_t*>(raw_smem);
    acc_t* smem_ld = smem_g + plane_elems;
    acc_t* smem_le = smem_ld + plane_elems;
    acc_t* smem_se = smem_le + plane_elems;
    acc_t* smem_scalars = smem_se + kk;

    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const acc_t inv_beta = static_cast<acc_t>(1) / beta;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    const int n_tiles_x = (W + TILE_W - 1) / TILE_W;
    const int tile_y = blockIdx.x / n_tiles_x;
    const int tile_x = blockIdx.x % n_tiles_x;
    const int h0 = tile_y * TILE_H;
    const int w0 = tile_x * TILE_W;
    const int h = h0 + ty;
    const int w = w0 + tx;
    const bool valid = (h < H && w < W);
    const bool is_border = valid && (h < pad || h >= H - pad || w < pad || w >= W - pad);
    const int64_t HW = static_cast<int64_t>(H) * W;

    for (int64_t bc = blockIdx.y; bc < BC; bc += gridDim.y) {
        const int c = static_cast<int>(bc % C);
        const go_t* go_plane = grad_out + bc * HW;
        const x_t* x_plane = x + bc * HW;
        const acc_t* ld_plane = lse_dil + bc * HW;
        const acc_t* le_plane = lse_ero + bc * HW;

        for (int i = tid; i < kk; i += BLOCK_THREADS) {
            smem_se[i] = se[c * kk + i];
        }
        for (int idx = tid; idx < sh_dim * sw_dim; idx += BLOCK_THREADS) {
            const int sh = idx / sw_dim;
            const int sw = idx % sw_dim;
            const int gh = h0 + sh - pad;
            const int gw = w0 + sw - pad;
            const int sm_idx = sh * sw_stride + sw;
            if (gh >= 0 && gh < H && gw >= 0 && gw < W) {
                const int64_t p_idx = static_cast<int64_t>(gh) * W + gw;
                smem_g[sm_idx]  = static_cast<acc_t>(go_plane[p_idx]);
                smem_ld[sm_idx] = ld_plane[p_idx];
                smem_le[sm_idx] = le_plane[p_idx];
            } else {
                smem_g[sm_idx]  = static_cast<acc_t>(0);
                smem_ld[sm_idx] = static_cast<acc_t>(0);
                smem_le[sm_idx] = static_cast<acc_t>(0);
            }
        }
        __syncthreads();

        const acc_t bd = b_dil[c];
        const acc_t be = b_ero[c];
        const acc_t al = alpha[c];
        const acc_t x_val = valid ? static_cast<acc_t>(x_plane[static_cast<int64_t>(h) * W + w]) : static_cast<acc_t>(0);

        const int self_sm = (ty + pad) * sw_stride + (tx + pad);
        const acc_t g_self = valid ? smem_g[self_sm] : static_cast<acc_t>(0);
        const acc_t ld_self = valid ? smem_ld[self_sm] : static_cast<acc_t>(0);
        const acc_t le_self = valid ? smem_le[self_sm] : static_cast<acc_t>(0);

        acc_t gx_acc = static_cast<acc_t>(0);
        for (int kh = 0; kh < K; ++kh) {
            for (int kw = 0; kw < K; ++kw) {
                const int m = kh * K + kw;
                const acc_t se_m = smem_se[m];
                acc_t se_contrib = static_cast<acc_t>(0);
                if (valid) {
                    const int oh = h - kh + pad;
                    const int ow = w - kw + pad;
                    if (oh >= 0 && oh < H && ow >= 0 && ow < W) {
                        const int sm_idx = (ty + 2 * pad - kh) * sw_stride + (tx + 2 * pad - kw);
                        const acc_t go_o = smem_g[sm_idx];
                        const acc_t ld_o = smem_ld[sm_idx];
                        const acc_t le_o = smem_le[sm_idx];
                        const acc_t v = x_val + se_m;
                        const acc_t c_val = go_o * (safe_exp_diff(beta * v, ld_o) + safe_exp_diff(-beta * v, le_o));
                        gx_acc += c_val;
                        se_contrib += c_val;
                    }
                    if (need_gse && is_border) {
                        const int ih = h + kh - pad;
                        const int iw = w + kw - pad;
                        if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
                            se_contrib += g_self * (safe_exp_diff(beta * se_m, ld_self)
                                                  + safe_exp_diff(-beta * se_m, le_self));
                        }
                    }
                }
                if (need_gse) {
                    acc_t wsum = warp_reduce_sum(se_contrib);
                    if (lane == 0) {
                        gpu_atomic_add(&grad_se[c * kk + m], al * wsum);
                    }
                }
            }
        }
        if (need_gx && valid) {
            grad_x[bc * HW + static_cast<int64_t>(h) * W + w] = static_cast<x_t>(al * gx_acc);
        }

        acc_t d_bd = valid ? (al * g_self) * safe_exp_diff(beta * bd, ld_self) : static_cast<acc_t>(0);
        acc_t d_be = valid ? (al * g_self) * safe_exp_diff(-beta * be, le_self) : static_cast<acc_t>(0);
        acc_t d_al = valid ? g_self * (ld_self - le_self) * inv_beta : static_cast<acc_t>(0);
        d_bd = warp_reduce_sum(d_bd);
        d_be = warp_reduce_sum(d_be);
        d_al = warp_reduce_sum(d_al);
        if (lane == 0) {
            smem_scalars[warp_id * 3 + 0] = d_bd;
            smem_scalars[warp_id * 3 + 1] = d_be;
            smem_scalars[warp_id * 3 + 2] = d_al;
        }
        __syncthreads();
        if (tid < 3) {
            acc_t sum8 = static_cast<acc_t>(0);
            #pragma unroll
            for (int w_id = 0; w_id < NUM_WARPS; ++w_id) {
                sum8 += smem_scalars[w_id * 3 + tid];
            }
            if (tid == 0) gpu_atomic_add(&grad_b_dil[c], sum8);
            else if (tid == 1) gpu_atomic_add(&grad_b_ero[c], sum8);
            else gpu_atomic_add(&grad_alpha[c], sum8);
        }
        __syncthreads();
    }
}

// =============================================================================
// 2. Pure Soft Dilation / Erosion / Fused Dilate+Erode (_SoftMorph, GreyMorph2d)
//    MODE == 0 : pure dilation   v = u + se, out = (logsumexp(beta*v) - debias_log_n) / beta
//    MODE == 1 : pure erosion    v = u - se, out = -logsumexp(-beta*v) / beta
//    MODE == 2 : BOTH dil + ero  simultaneously in a single shared-memory pass!
//  neutral == false : zero padding, the k*k window reads 0 outside the image (F.unfold's padding)
//  neutral == true  : GreyMorph2d(pad="neutral"): out-of-image neighbours are left out (the operator's
//                     identity, -inf for the max / +inf for the min) and the log-sum-exp becomes a
//                     log-MEAN-exp over the n in-image neighbours: out_dil = (lse - log n) / beta,
//                     out_ero = -(lse - log n) / beta. The saved lse stay the plain log-sum-exps over the
//                     in-image terms, so the backward weights exp(beta*v - lse) are unchanged; only the
//                     out-of-image terms (and their SE-gradient share) disappear.
// =============================================================================

__device__ __forceinline__ bool grey_in_image(int gh, int gw, int H, int W) {
    return static_cast<unsigned>(gh) < static_cast<unsigned>(H) && static_cast<unsigned>(gw) < static_cast<unsigned>(W);
}

// number of in-image pixels of the k x k window centred on (h, w): the neutral log-mean-exp's n
__device__ __forceinline__ int grey_n_in_image(int h, int w, int H, int W, int pad) {
    return (min(H - 1, h + pad) - max(0, h - pad) + 1) * (min(W - 1, w + pad) - max(0, w - pad) + 1);
}

template <typename in_t, typename out_t, typename acc_t, int MODE, int K>
__global__ void soft_grey2d_fwd_kernel(
    const in_t* __restrict__ x,
    const acc_t* __restrict__ se,
    const float* __restrict__ beta_ptr,
    const acc_t* __restrict__ debias_log_n,  // nullptr if !debias, else (se_C,)
    out_t* __restrict__ out_dil,             // unused if MODE == 1
    out_t* __restrict__ out_ero,             // unused if MODE == 0
    acc_t* __restrict__ lse_dil,
    acc_t* __restrict__ lse_ero,
    int64_t BC, int C, int se_C, int H, int W,
    acc_t beta_scalar, bool need_bwd, bool neutral)
{
    constexpr int PAD = K / 2;
    constexpr int KK = K * K;
    constexpr int SH = TILE_H + 2 * PAD;
    constexpr int SW = TILE_W + 2 * PAD;
    constexpr int SW_STRIDE = SW + 1;

    __shared__ acc_t smem_x[SH * SW_STRIDE];
    __shared__ acc_t smem_se[KK];

    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const acc_t inv_beta = static_cast<acc_t>(1) / beta;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;

    const int n_tiles_x = (W + TILE_W - 1) / TILE_W;
    const int tile_y = blockIdx.x / n_tiles_x;
    const int tile_x = blockIdx.x % n_tiles_x;
    const int h0 = tile_y * TILE_H;
    const int w0 = tile_x * TILE_W;
    const int h = h0 + ty;
    const int w = w0 + tx;
    const int64_t HW = static_cast<int64_t>(H) * W;

    for (int64_t bc = blockIdx.y; bc < BC; bc += gridDim.y) {
        const int c = static_cast<int>(bc % C);
        const int sc = (se_C == 1) ? 0 : c;
        const in_t* x_plane = x + bc * HW;

        for (int i = tid; i < KK; i += BLOCK_THREADS) {
            smem_se[i] = se[sc * KK + i];
        }
        for (int idx = tid; idx < SH * SW; idx += BLOCK_THREADS) {
            const int sh = idx / SW;
            const int sw = idx % SW;
            const int gh = h0 + sh - PAD;
            const int gw = w0 + sw - PAD;
            smem_x[sh * SW_STRIDE + sw] = (gh >= 0 && gh < H && gw >= 0 && gw < W)
                ? static_cast<acc_t>(x_plane[gh * W + gw])
                : static_cast<acc_t>(0);
        }
        __syncthreads();

        if (h < H && w < W) {
            acc_t m_dil = neg_inf<acc_t>();
            acc_t m_ero = neg_inf<acc_t>();
            #pragma unroll
            for (int kh = 0; kh < K; ++kh) {
                #pragma unroll
                for (int kw = 0; kw < K; ++kw) {
                    if (neutral && !grey_in_image(h + kh - PAD, w + kw - PAD, H, W)) continue;
                    const int m = kh * K + kw;
                    const acc_t u = smem_x[(ty + kh) * SW_STRIDE + (tx + kw)];
                    const acc_t se_m = smem_se[m];
                    if constexpr (MODE != 1) {
                        m_dil = m_max(m_dil, beta * (u + se_m));
                    }
                    if constexpr (MODE != 0) {
                        m_ero = m_max(m_ero, -beta * (u - se_m));
                    }
                }
            }
            acc_t s_dil = static_cast<acc_t>(0);
            acc_t s_ero = static_cast<acc_t>(0);
            #pragma unroll
            for (int kh = 0; kh < K; ++kh) {
                #pragma unroll
                for (int kw = 0; kw < K; ++kw) {
                    if (neutral && !grey_in_image(h + kh - PAD, w + kw - PAD, H, W)) continue;
                    const int m = kh * K + kw;
                    const acc_t u = smem_x[(ty + kh) * SW_STRIDE + (tx + kw)];
                    const acc_t se_m = smem_se[m];
                    if constexpr (MODE != 1) {
                        s_dil += safe_exp_diff(beta * (u + se_m), m_dil);
                    }
                    if constexpr (MODE != 0) {
                        s_ero += safe_exp_diff(-beta * (u - se_m), m_ero);
                    }
                }
            }
            const int64_t out_idx = bc * HW + static_cast<int64_t>(h) * W + w;
            const acc_t log_n = neutral ? m_log(static_cast<acc_t>(grey_n_in_image(h, w, H, W, PAD)))
                                        : static_cast<acc_t>(0);
            if constexpr (MODE != 1) {
                const acc_t ld = m_dil + m_log(s_dil);
                const acc_t db = (debias_log_n != nullptr) ? debias_log_n[sc] : static_cast<acc_t>(0);
                out_dil[out_idx] = static_cast<out_t>((ld - db - log_n) * inv_beta);
                if (need_bwd) lse_dil[out_idx] = ld;
            }
            if constexpr (MODE != 0) {
                const acc_t le = m_ero + m_log(s_ero);
                out_ero[out_idx] = static_cast<out_t>(-(le - log_n) * inv_beta);
                if (need_bwd) lse_ero[out_idx] = le;
            }
        }
        __syncthreads();
    }
}

template <typename in_t, typename out_t, typename acc_t, int MODE>
__global__ void soft_grey2d_fwd_generic_kernel(
    const in_t* __restrict__ x,
    const acc_t* __restrict__ se,
    const float* __restrict__ beta_ptr,
    const acc_t* __restrict__ debias_log_n,
    out_t* __restrict__ out_dil,
    out_t* __restrict__ out_ero,
    acc_t* __restrict__ lse_dil,
    acc_t* __restrict__ lse_ero,
    int64_t BC, int C, int se_C, int H, int W, int K,
    acc_t beta_scalar, bool need_bwd, bool neutral)
{
    extern __shared__ char raw_smem[];
    const int pad = K / 2;
    const int kk = K * K;
    const int sh_dim = TILE_H + 2 * pad;
    const int sw_dim = TILE_W + 2 * pad;
    const int sw_stride = sw_dim + 1;

    acc_t* smem_x = reinterpret_cast<acc_t*>(raw_smem);
    acc_t* smem_se = smem_x + sh_dim * sw_stride;

    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const acc_t inv_beta = static_cast<acc_t>(1) / beta;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;

    const int n_tiles_x = (W + TILE_W - 1) / TILE_W;
    const int tile_y = blockIdx.x / n_tiles_x;
    const int tile_x = blockIdx.x % n_tiles_x;
    const int h0 = tile_y * TILE_H;
    const int w0 = tile_x * TILE_W;
    const int h = h0 + ty;
    const int w = w0 + tx;
    const int64_t HW = static_cast<int64_t>(H) * W;

    for (int64_t bc = blockIdx.y; bc < BC; bc += gridDim.y) {
        const int c = static_cast<int>(bc % C);
        const int sc = (se_C == 1) ? 0 : c;
        const in_t* x_plane = x + bc * HW;

        for (int i = tid; i < kk; i += BLOCK_THREADS) {
            smem_se[i] = se[sc * kk + i];
        }
        for (int idx = tid; idx < sh_dim * sw_dim; idx += BLOCK_THREADS) {
            const int sh = idx / sw_dim;
            const int sw = idx % sw_dim;
            const int gh = h0 + sh - pad;
            const int gw = w0 + sw - pad;
            smem_x[sh * sw_stride + sw] = (gh >= 0 && gh < H && gw >= 0 && gw < W)
                ? static_cast<acc_t>(x_plane[gh * W + gw])
                : static_cast<acc_t>(0);
        }
        __syncthreads();

        if (h < H && w < W) {
            acc_t m_dil = neg_inf<acc_t>();
            acc_t m_ero = neg_inf<acc_t>();
            for (int kh = 0; kh < K; ++kh) {
                for (int kw = 0; kw < K; ++kw) {
                    if (neutral && !grey_in_image(h + kh - pad, w + kw - pad, H, W)) continue;
                    const int m = kh * K + kw;
                    const acc_t u = smem_x[(ty + kh) * sw_stride + (tx + kw)];
                    const acc_t se_m = smem_se[m];
                    if constexpr (MODE != 1) m_dil = m_max(m_dil, beta * (u + se_m));
                    if constexpr (MODE != 0) m_ero = m_max(m_ero, -beta * (u - se_m));
                }
            }
            acc_t s_dil = static_cast<acc_t>(0);
            acc_t s_ero = static_cast<acc_t>(0);
            for (int kh = 0; kh < K; ++kh) {
                for (int kw = 0; kw < K; ++kw) {
                    if (neutral && !grey_in_image(h + kh - pad, w + kw - pad, H, W)) continue;
                    const int m = kh * K + kw;
                    const acc_t u = smem_x[(ty + kh) * sw_stride + (tx + kw)];
                    const acc_t se_m = smem_se[m];
                    if constexpr (MODE != 1) s_dil += safe_exp_diff(beta * (u + se_m), m_dil);
                    if constexpr (MODE != 0) s_ero += safe_exp_diff(-beta * (u - se_m), m_ero);
                }
            }
            const int64_t out_idx = bc * HW + static_cast<int64_t>(h) * W + w;
            const acc_t log_n = neutral ? m_log(static_cast<acc_t>(grey_n_in_image(h, w, H, W, pad)))
                                        : static_cast<acc_t>(0);
            if constexpr (MODE != 1) {
                const acc_t ld = m_dil + m_log(s_dil);
                const acc_t db = (debias_log_n != nullptr) ? debias_log_n[sc] : static_cast<acc_t>(0);
                out_dil[out_idx] = static_cast<out_t>((ld - db - log_n) * inv_beta);
                if (need_bwd) lse_dil[out_idx] = ld;
            }
            if constexpr (MODE != 0) {
                const acc_t le = m_ero + m_log(s_ero);
                out_ero[out_idx] = static_cast<out_t>(-(le - log_n) * inv_beta);
                if (need_bwd) lse_ero[out_idx] = le;
            }
        }
        __syncthreads();
    }
}

template <typename x_t, typename go_t, typename acc_t, int MODE, int K>
__global__ void soft_grey2d_bwd_kernel(
    const go_t* __restrict__ grad_dil,
    const go_t* __restrict__ grad_ero,
    const x_t* __restrict__ x,
    const acc_t* __restrict__ se,
    const float* __restrict__ beta_ptr,
    const acc_t* __restrict__ lse_dil,
    const acc_t* __restrict__ lse_ero,
    x_t* __restrict__ grad_x,
    acc_t* __restrict__ grad_se,
    int64_t BC, int C, int se_C, int H, int W,
    acc_t beta_scalar, bool need_gx, bool need_gse, bool neutral)
{
    constexpr int PAD = K / 2;
    constexpr int KK = K * K;
    constexpr int SH = TILE_H + 2 * PAD;
    constexpr int SW = TILE_W + 2 * PAD;
    constexpr int SW_STRIDE = SW + 1;

    __shared__ acc_t smem_gd[(MODE != 1) ? SH * SW_STRIDE : 1];
    __shared__ acc_t smem_ld[(MODE != 1) ? SH * SW_STRIDE : 1];
    __shared__ acc_t smem_ge[(MODE != 0) ? SH * SW_STRIDE : 1];
    __shared__ acc_t smem_le[(MODE != 0) ? SH * SW_STRIDE : 1];
    __shared__ acc_t smem_se[KK];
    __shared__ acc_t smem_se_warp[NUM_WARPS * KK];

    const acc_t beta = load_beta(beta_ptr, beta_scalar);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    const int n_tiles_x = (W + TILE_W - 1) / TILE_W;
    const int tile_y = blockIdx.x / n_tiles_x;
    const int tile_x = blockIdx.x % n_tiles_x;
    const int h0 = tile_y * TILE_H;
    const int w0 = tile_x * TILE_W;
    const int h = h0 + ty;
    const int w = w0 + tx;
    const bool valid = (h < H && w < W);
    const bool is_border = valid && (h < PAD || h >= H - PAD || w < PAD || w >= W - PAD);
    const int64_t HW = static_cast<int64_t>(H) * W;

    for (int64_t bc = blockIdx.y; bc < BC; bc += gridDim.y) {
        const int c = static_cast<int>(bc % C);
        const int sc = (se_C == 1) ? 0 : c;
        const x_t* x_plane = x + bc * HW;

        for (int i = tid; i < KK; i += BLOCK_THREADS) {
            smem_se[i] = se[sc * KK + i];
        }
        for (int idx = tid; idx < SH * SW; idx += BLOCK_THREADS) {
            const int sh = idx / SW;
            const int sw = idx % SW;
            const int gh = h0 + sh - PAD;
            const int gw = w0 + sw - PAD;
            const int sm_idx = sh * SW_STRIDE + sw;
            const bool in_b = (gh >= 0 && gh < H && gw >= 0 && gw < W);
            const int64_t p_idx = bc * HW + static_cast<int64_t>(gh) * W + gw;
            if constexpr (MODE != 1) {
                smem_gd[sm_idx] = in_b ? static_cast<acc_t>(grad_dil[p_idx]) : static_cast<acc_t>(0);
                smem_ld[sm_idx] = in_b ? lse_dil[p_idx] : static_cast<acc_t>(0);
            }
            if constexpr (MODE != 0) {
                smem_ge[sm_idx] = in_b ? static_cast<acc_t>(grad_ero[p_idx]) : static_cast<acc_t>(0);
                smem_le[sm_idx] = in_b ? lse_ero[p_idx] : static_cast<acc_t>(0);
            }
        }
        __syncthreads();

        const acc_t x_val = valid ? static_cast<acc_t>(x_plane[static_cast<int64_t>(h) * W + w]) : static_cast<acc_t>(0);
        const int self_sm = (ty + PAD) * SW_STRIDE + (tx + PAD);
        acc_t gx_acc = static_cast<acc_t>(0);

        #pragma unroll
        for (int kh = 0; kh < K; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < K; ++kw) {
                const int m = kh * K + kw;
                const acc_t se_m = smem_se[m];
                acc_t se_contrib = static_cast<acc_t>(0);

                if (valid) {
                    const int oh = h - kh + PAD;
                    const int ow = w - kw + PAD;
                    if (oh >= 0 && oh < H && ow >= 0 && ow < W) {
                        const int sm_idx = (ty + 2 * PAD - kh) * SW_STRIDE + (tx + 2 * PAD - kw);
                        if constexpr (MODE != 1) {
                            const acc_t wd = smem_gd[sm_idx] * safe_exp_diff(beta * (x_val + se_m), smem_ld[sm_idx]);
                            gx_acc += wd;
                            se_contrib += wd;       // +se in dilation
                        }
                        if constexpr (MODE != 0) {
                            const acc_t we = smem_ge[sm_idx] * safe_exp_diff(-beta * (x_val - se_m), smem_le[sm_idx]);
                            gx_acc += we;
                            se_contrib -= we;       // -se in classical erosion!
                        }
                    }
                    // zero padding: the out-of-image neighbour (value 0) is a term of this pixel's
                    // log-sum-exp and takes an SE-gradient share; neutral padding leaves it out
                    if (need_gse && is_border && !neutral) {
                        const int ih = h + kh - PAD;
                        const int iw = w + kw - PAD;
                        if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
                            if constexpr (MODE != 1) {
                                se_contrib += smem_gd[self_sm] * safe_exp_diff(beta * se_m, smem_ld[self_sm]);
                            }
                            if constexpr (MODE != 0) {
                                se_contrib -= smem_ge[self_sm] * safe_exp_diff(beta * se_m, smem_le[self_sm]);
                            }
                        }
                    }
                }
                if (need_gse) {
                    acc_t wsum = warp_reduce_sum(se_contrib);
                    if (lane == 0) {
                        smem_se_warp[warp_id * KK + m] = wsum;
                    }
                }
            }
        }
        if (need_gx && valid) {
            grad_x[bc * HW + static_cast<int64_t>(h) * W + w] = static_cast<x_t>(gx_acc);
        }
        __syncthreads();

        if (need_gse) {
            for (int i = tid; i < KK; i += BLOCK_THREADS) {
                acc_t sum8 = static_cast<acc_t>(0);
                #pragma unroll
                for (int w_id = 0; w_id < NUM_WARPS; ++w_id) {
                    sum8 += smem_se_warp[w_id * KK + i];
                }
                gpu_atomic_add(&grad_se[sc * KK + i], sum8);
            }
            __syncthreads();
        }
    }
}

template <typename x_t, typename go_t, typename acc_t, int MODE>
__global__ void soft_grey2d_bwd_generic_kernel(
    const go_t* __restrict__ grad_dil,
    const go_t* __restrict__ grad_ero,
    const x_t* __restrict__ x,
    const acc_t* __restrict__ se,
    const float* __restrict__ beta_ptr,
    const acc_t* __restrict__ lse_dil,
    const acc_t* __restrict__ lse_ero,
    x_t* __restrict__ grad_x,
    acc_t* __restrict__ grad_se,
    int64_t BC, int C, int se_C, int H, int W, int K,
    acc_t beta_scalar, bool need_gx, bool need_gse, bool neutral)
{
    extern __shared__ char raw_smem[];
    const int pad = K / 2;
    const int kk = K * K;
    const int sh_dim = TILE_H + 2 * pad;
    const int sw_dim = TILE_W + 2 * pad;
    const int sw_stride = sw_dim + 1;
    const int plane_elems = sh_dim * sw_stride;

    acc_t* ptr = reinterpret_cast<acc_t*>(raw_smem);
    acc_t* smem_gd = nullptr;
    acc_t* smem_ld = nullptr;
    acc_t* smem_ge = nullptr;
    acc_t* smem_le = nullptr;
    if constexpr (MODE != 1) { smem_gd = ptr; ptr += plane_elems; smem_ld = ptr; ptr += plane_elems; }
    if constexpr (MODE != 0) { smem_ge = ptr; ptr += plane_elems; smem_le = ptr; ptr += plane_elems; }
    acc_t* smem_se = ptr;

    const acc_t beta = load_beta(beta_ptr, beta_scalar);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;
    const int lane = tid & 31;

    const int n_tiles_x = (W + TILE_W - 1) / TILE_W;
    const int tile_y = blockIdx.x / n_tiles_x;
    const int tile_x = blockIdx.x % n_tiles_x;
    const int h0 = tile_y * TILE_H;
    const int w0 = tile_x * TILE_W;
    const int h = h0 + ty;
    const int w = w0 + tx;
    const bool valid = (h < H && w < W);
    const bool is_border = valid && (h < pad || h >= H - pad || w < pad || w >= W - pad);
    const int64_t HW = static_cast<int64_t>(H) * W;

    for (int64_t bc = blockIdx.y; bc < BC; bc += gridDim.y) {
        const int c = static_cast<int>(bc % C);
        const int sc = (se_C == 1) ? 0 : c;
        const x_t* x_plane = x + bc * HW;

        for (int i = tid; i < kk; i += BLOCK_THREADS) {
            smem_se[i] = se[sc * kk + i];
        }
        for (int idx = tid; idx < sh_dim * sw_dim; idx += BLOCK_THREADS) {
            const int sh = idx / sw_dim;
            const int sw = idx % sw_dim;
            const int gh = h0 + sh - pad;
            const int gw = w0 + sw - pad;
            const int sm_idx = sh * sw_stride + sw;
            const bool in_b = (gh >= 0 && gh < H && gw >= 0 && gw < W);
            const int64_t p_idx = bc * HW + static_cast<int64_t>(gh) * W + gw;
            if constexpr (MODE != 1) {
                smem_gd[sm_idx] = in_b ? static_cast<acc_t>(grad_dil[p_idx]) : static_cast<acc_t>(0);
                smem_ld[sm_idx] = in_b ? lse_dil[p_idx] : static_cast<acc_t>(0);
            }
            if constexpr (MODE != 0) {
                smem_ge[sm_idx] = in_b ? static_cast<acc_t>(grad_ero[p_idx]) : static_cast<acc_t>(0);
                smem_le[sm_idx] = in_b ? lse_ero[p_idx] : static_cast<acc_t>(0);
            }
        }
        __syncthreads();

        const acc_t x_val = valid ? static_cast<acc_t>(x_plane[static_cast<int64_t>(h) * W + w]) : static_cast<acc_t>(0);
        const int self_sm = (ty + pad) * sw_stride + (tx + pad);
        acc_t gx_acc = static_cast<acc_t>(0);

        for (int kh = 0; kh < K; ++kh) {
            for (int kw = 0; kw < K; ++kw) {
                const int m = kh * K + kw;
                const acc_t se_m = smem_se[m];
                acc_t se_contrib = static_cast<acc_t>(0);
                if (valid) {
                    const int oh = h - kh + pad;
                    const int ow = w - kw + pad;
                    if (oh >= 0 && oh < H && ow >= 0 && ow < W) {
                        const int sm_idx = (ty + 2 * pad - kh) * sw_stride + (tx + 2 * pad - kw);
                        if constexpr (MODE != 1) {
                            const acc_t wd = smem_gd[sm_idx] * safe_exp_diff(beta * (x_val + se_m), smem_ld[sm_idx]);
                            gx_acc += wd;
                            se_contrib += wd;
                        }
                        if constexpr (MODE != 0) {
                            const acc_t we = smem_ge[sm_idx] * safe_exp_diff(-beta * (x_val - se_m), smem_le[sm_idx]);
                            gx_acc += we;
                            se_contrib -= we;
                        }
                    }
                    if (need_gse && is_border && !neutral) {    // see soft_grey2d_bwd_kernel
                        const int ih = h + kh - pad;
                        const int iw = w + kw - pad;
                        if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
                            if constexpr (MODE != 1) {
                                se_contrib += smem_gd[self_sm] * safe_exp_diff(beta * se_m, smem_ld[self_sm]);
                            }
                            if constexpr (MODE != 0) {
                                se_contrib -= smem_ge[self_sm] * safe_exp_diff(beta * se_m, smem_le[self_sm]);
                            }
                        }
                    }
                }
                if (need_gse) {
                    acc_t wsum = warp_reduce_sum(se_contrib);
                    if (lane == 0) {
                        gpu_atomic_add(&grad_se[sc * kk + m], wsum);
                    }
                }
            }
        }
        if (need_gx && valid) {
            grad_x[bc * HW + static_cast<int64_t>(h) * W + w] = static_cast<x_t>(gx_acc);
        }
        __syncthreads();
    }
}

// =============================================================================
// 3. StrictMorph2d (Batch-chunked + BF16/TF32 Tensor-Core GEMM kernels)
// =============================================================================

template <typename in_t, typename gemm_t, typename acc_t, bool K_IS_1>
__global__ void strict_prep_u_kernel(
    const in_t* __restrict__ x,
    const float* __restrict__ beta_ptr,
    gemm_t* __restrict__ eu_pos,
    acc_t* __restrict__ um_pos,
    gemm_t* __restrict__ eu_neg,
    acc_t* __restrict__ um_neg,
    int B_cur, int C_in, int H, int W, int K, acc_t beta_scalar)
{
    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const int64_t L = static_cast<int64_t>(H) * W;
    const int64_t M = static_cast<int64_t>(B_cur) * L;
    const int KK = K_IS_1 ? 1 : (K * K);
    const int pad = K_IS_1 ? 0 : (K / 2);
    const int IK = C_in * KK;

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t start_m = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_id;
    const int64_t step_m = static_cast<int64_t>(gridDim.x) * warps_per_block;

    for (int64_t m = start_m; m < M; m += step_m) {
        const int b = static_cast<int>(m / L);
        const int64_t l = m % L;
        const int oh = K_IS_1 ? 0 : static_cast<int>(l / W);
        const int ow = K_IS_1 ? 0 : static_cast<int>(l % W);

        acc_t max_pos = neg_inf<acc_t>();
        acc_t max_neg = neg_inf<acc_t>();

        for (int i = lane; i < IK; i += 32) {
            acc_t u;
            if constexpr (K_IS_1) {
                u = static_cast<acc_t>(x[(static_cast<int64_t>(b) * C_in + i) * L + l]);
            } else {
                const int c_in = i / KK;
                const int rem = i % KK;
                const int ih = oh + (rem / K) - pad;
                const int iw = ow + (rem % K) - pad;
                u = (ih >= 0 && ih < H && iw >= 0 && iw < W)
                    ? static_cast<acc_t>(x[((static_cast<int64_t>(b) * C_in + c_in) * H + ih) * W + iw])
                    : static_cast<acc_t>(0);
            }
            max_pos = m_max(max_pos, beta * u);
            max_neg = m_max(max_neg, -beta * u);
        }
        max_pos = warp_allreduce_max(max_pos);
        max_neg = warp_allreduce_max(max_neg);

        if (lane == 0) {
            um_pos[m] = max_pos;
            um_neg[m] = max_neg;
        }

        gemm_t* row_pos = eu_pos + m * IK;
        gemm_t* row_neg = eu_neg + m * IK;
        for (int i = lane; i < IK; i += 32) {
            acc_t u;
            if constexpr (K_IS_1) {
                u = static_cast<acc_t>(x[(static_cast<int64_t>(b) * C_in + i) * L + l]);
            } else {
                const int c_in = i / KK;
                const int rem = i % KK;
                const int ih = oh + (rem / K) - pad;
                const int iw = ow + (rem % K) - pad;
                u = (ih >= 0 && ih < H && iw >= 0 && iw < W)
                    ? static_cast<acc_t>(x[((static_cast<int64_t>(b) * C_in + c_in) * H + ih) * W + iw])
                    : static_cast<acc_t>(0);
            }
            row_pos[i] = static_cast<gemm_t>(safe_exp_diff(beta * u, max_pos));
            row_neg[i] = static_cast<gemm_t>(safe_exp_diff(-beta * u, max_neg));
        }
    }
}

template <typename gemm_t, typename acc_t>
__global__ void strict_prep_w_kernel(
    const acc_t* __restrict__ weight,
    const bool* __restrict__ prune_keep,   // nullptr or (C_in,)
    const float* __restrict__ beta_ptr,
    gemm_t* __restrict__ ew_pos,
    acc_t* __restrict__ wm_pos,
    gemm_t* __restrict__ ew_neg,
    acc_t* __restrict__ wm_neg,
    int C_out, int IK, int KK, acc_t beta_scalar)
{
    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int start_o = blockIdx.x * warps_per_block + warp_id;
    const int step_o = gridDim.x * warps_per_block;

    for (int o = start_o; o < C_out; o += step_o) {
        const acc_t* w_row = weight + static_cast<int64_t>(o) * IK;
        acc_t max_pos = neg_inf<acc_t>();
        acc_t max_neg = neg_inf<acc_t>();

        for (int i = lane; i < IK; i += 32) {
            if (prune_keep != nullptr && !prune_keep[i / KK]) continue;
            const acc_t w = w_row[i];
            if (m_isfinite(w)) {
                max_pos = m_max(max_pos, beta * w);
                max_neg = m_max(max_neg, -beta * w);
            }
        }
        max_pos = warp_allreduce_max(max_pos);
        max_neg = warp_allreduce_max(max_neg);

        if (lane == 0) {
            wm_pos[o] = max_pos;
            wm_neg[o] = max_neg;
        }

        gemm_t* rp = ew_pos + static_cast<int64_t>(o) * IK;
        gemm_t* rn = ew_neg + static_cast<int64_t>(o) * IK;
        for (int i = lane; i < IK; i += 32) {
            if (prune_keep != nullptr && !prune_keep[i / KK]) {
                rp[i] = static_cast<gemm_t>(0);
                rn[i] = static_cast<gemm_t>(0);
            } else {
                const acc_t w = w_row[i];
                rp[i] = m_isfinite(w) ? static_cast<gemm_t>(safe_exp_diff(beta * w, max_pos)) : static_cast<gemm_t>(0);
                rn[i] = m_isfinite(w) ? static_cast<gemm_t>(safe_exp_diff(-beta * w, max_neg)) : static_cast<gemm_t>(0);
            }
        }
    }
}

template <typename gemm_t, typename out_t, typename acc_t>
__global__ void strict_epilogue_fwd_kernel(
    const gemm_t* __restrict__ p_pos,
    const gemm_t* __restrict__ p_neg,
    const acc_t* __restrict__ um_pos,
    const acc_t* __restrict__ wm_pos,
    const acc_t* __restrict__ um_neg,
    const acc_t* __restrict__ wm_neg,
    const acc_t* __restrict__ b_dil,
    const acc_t* __restrict__ b_ero,
    const float* __restrict__ beta_ptr,
    out_t* __restrict__ out,
    acc_t* __restrict__ lse_dil,
    acc_t* __restrict__ lse_ero,
    int B_cur, int C_out, int64_t L, acc_t beta_scalar, bool need_bwd)
{
    __shared__ acc_t tile_y[32][33];
    __shared__ acc_t tile_ld[32][33];
    __shared__ acc_t tile_le[32][33];

    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const acc_t inv_beta = static_cast<acc_t>(1) / beta;

    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..7

    const int64_t n_tiles_l = (L + 31) / 32;
    const int n_tiles_o = (C_out + 31) / 32;
    const int64_t tiles_per_b = n_tiles_l * n_tiles_o;
    const int64_t total_tiles = static_cast<int64_t>(B_cur) * tiles_per_b;

    const acc_t eps = static_cast<acc_t>(1e-30);

    for (int64_t t_idx = blockIdx.x; t_idx < total_tiles; t_idx += gridDim.x) {
        const int b = static_cast<int>(t_idx / tiles_per_b);
        const int64_t rem = t_idx % tiles_per_b;
        const int64_t l0 = (rem / n_tiles_o) * 32;
        const int o0 = static_cast<int>(rem % n_tiles_o) * 32;

        const int o = o0 + tx;
        const acc_t wmp = (o < C_out) ? wm_pos[o] : static_cast<acc_t>(0);
        const acc_t wmn = (o < C_out) ? wm_neg[o] : static_cast<acc_t>(0);
        const acc_t bd  = (o < C_out) ? b_dil[o]  : static_cast<acc_t>(0);
        const acc_t be  = (o < C_out) ? b_ero[o]  : static_cast<acc_t>(0);

        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int rl = ty + j;
            const int64_t l = l0 + rl;
            if (l < L && o < C_out) {
                const int64_t m = static_cast<int64_t>(b) * L + l;
                const int64_t mo_idx = m * C_out + o;
                const acc_t pp = m_max(static_cast<acc_t>(p_pos[mo_idx]), eps);
                const acc_t pn = m_max(static_cast<acc_t>(p_neg[mo_idx]), eps);
                const acc_t ap = um_pos[m] + wmp + m_log(pp);
                const acc_t an = um_neg[m] + wmn + m_log(pn);
                const acc_t ld = m_logaddexp(ap, beta * bd);
                const acc_t le = m_logaddexp(an, -beta * be);
                tile_y[rl][tx]  = (ld - le) * inv_beta;
                tile_ld[rl][tx] = ld;
                tile_le[rl][tx] = le;
            }
        }
        __syncthreads();

        const int64_t l_out = l0 + tx;
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int ro = ty + j;
            const int o_out = o0 + ro;
            if (o_out < C_out && l_out < L) {
                const int64_t bol = (static_cast<int64_t>(b) * C_out + o_out) * L + l_out;
                out[bol] = static_cast<out_t>(tile_y[tx][ro]);
                if (need_bwd) {
                    lse_dil[bol] = tile_ld[tx][ro];
                    lse_ero[bol] = tile_le[tx][ro];
                }
            }
        }
        __syncthreads();
    }
}

// The forward computes log(max(P, 1e-30)) like the PyTorch reference (log(prod.clamp_min(1e-30))). Where P
// was clamped, the reference's gradient does NOT flow through the GEMM (clamp_min has zero gradient there):
// it flows only through the max-shifts u_max = amax_i(+-beta*U[m, i]) and w_max = amax_i(+-beta*W[o, i]),
// i.e. to the arg-max entries, with weight c = grad_out * exp(A_clamped - lse). Away from the clamp those
// max-shift terms cancel analytically, which is what the plain D = grad_out * exp(u_max + w_max - lse) uses.
// When p_pos/p_neg (the recomputed forward GEMMs) are given, clamped entries get D = 0 and their c is summed
// per pixel (clamp_row_*, over o) and per output channel (clamp_col_*, over pixels, across batch chunks);
// strict_clamp_route_u/w_kernel then hand those sums to the arg-max entries.
//
// Precision: with P available, every weight is evaluated the way PyTorch's autograd evaluates the reference,
//   A = u_max + w_max + log(max(P, 1e-30))   (bit for bit the forward's A)
//   sigma_A = 1 / (1 + exp(beta*b - A)),  sigma_b = 1 / (1 + exp(A - beta*b))   (logaddexp backward)
//   D = grad_out * sigma_A / P,  c = grad_out * sigma_A,  grad_b += grad_out * sigma_b.
// exp(u_max + w_max - lse) and exp(beta*b - lse) are the same numbers mathematically, but u_max, w_max and lse
// are O(beta * (|u| + |w|)), tens to hundreds at beta ~ 30, each rounded to fp32: their difference carries an
// absolute error of ~1e-6..1e-5 that exp turns into the same relative error on every weight (measured ~8x
// PyTorch's per-layer gradient error at beta = 30). The lse-based form is kept only for p_pos == nullptr,
// where only the bias gradients are consumed.
template <typename go_t, typename gemm_t, typename acc_t>
__global__ void strict_prep_grad_kernel(
    const go_t* __restrict__ grad_out,
    const acc_t* __restrict__ lse_dil,
    const acc_t* __restrict__ lse_ero,
    const acc_t* __restrict__ um_pos,
    const acc_t* __restrict__ wm_pos,
    const acc_t* __restrict__ um_neg,
    const acc_t* __restrict__ wm_neg,
    const acc_t* __restrict__ b_dil,
    const acc_t* __restrict__ b_ero,
    const float* __restrict__ beta_ptr,
    const gemm_t* __restrict__ p_pos,        // (M, C_out) recomputed forward GEMM, or nullptr (no clamp handling)
    const gemm_t* __restrict__ p_neg,
    gemm_t* __restrict__ d_pos,
    gemm_t* __restrict__ d_neg,
    acc_t* __restrict__ grad_b_dil,
    acc_t* __restrict__ grad_b_ero,
    acc_t* __restrict__ clamp_row_pos,       // (M), zeroed by the caller; used only when p_pos != nullptr
    acc_t* __restrict__ clamp_row_neg,
    acc_t* __restrict__ clamp_col_pos,       // (C_out), zeroed once, accumulated across batch chunks
    acc_t* __restrict__ clamp_col_neg,
    int B_cur, int C_out, int64_t L, acc_t beta_scalar)
{
    __shared__ acc_t tile_dp[32][33];
    __shared__ acc_t tile_dn[32][33];
    __shared__ acc_t tile_pp[32][33];   // recomputed forward P_pos (row = l, col = o); < 1e-30 = clamped
    __shared__ acc_t tile_pn[32][33];
    __shared__ acc_t red_p[8][32];
    __shared__ acc_t red_n[8][32];

    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const bool clamp_mode = (p_pos != nullptr);   // uniform over the grid

    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..7

    const int64_t n_tiles_l = (L + 31) / 32;
    const int n_tiles_o = (C_out + 31) / 32;
    const int64_t tiles_per_b = n_tiles_l * n_tiles_o;
    const int64_t total_tiles = static_cast<int64_t>(B_cur) * tiles_per_b;

    const acc_t max_exp_arg = static_cast<acc_t>(69.07755);   // -log(1e-30)
    const acc_t eps = static_cast<acc_t>(1e-30);
    const acc_t zero = static_cast<acc_t>(0);
    const acc_t one = static_cast<acc_t>(1);
    const acc_t pos_inf = -neg_inf<acc_t>();

    for (int64_t t_idx = blockIdx.x; t_idx < total_tiles; t_idx += gridDim.x) {
        const int b = static_cast<int>(t_idx / tiles_per_b);
        const int64_t rem = t_idx % tiles_per_b;
        const int64_t l0 = (rem / n_tiles_o) * 32;
        const int o0 = static_cast<int>(rem % n_tiles_o) * 32;

        // (0) coalesced read of the recomputed P tile (which entries the forward clamped, and P itself)
        if (clamp_mode) {
            const int o_r = o0 + tx;
            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                const int rl = ty + j;
                const int64_t l_r = l0 + rl;
                acc_t vp = zero, vn = zero;
                if (l_r < L && o_r < C_out) {
                    const int64_t mo_idx = (static_cast<int64_t>(b) * L + l_r) * C_out + o_r;
                    vp = static_cast<acc_t>(p_pos[mo_idx]);
                    vn = static_cast<acc_t>(p_neg[mo_idx]);
                }
                tile_pp[rl][tx] = vp;
                tile_pn[rl][tx] = vn;
            }
            __syncthreads();
        }

        const int64_t l = l0 + tx;
        const int64_t m = static_cast<int64_t>(b) * L + l;
        const acc_t ump = (l < L) ? um_pos[m] : zero;
        const acc_t umn = (l < L) ? um_neg[m] : zero;
        acc_t row_p = zero;
        acc_t row_n = zero;

        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int ro = ty + j;
            const int o = o0 + ro;
            acc_t bd_contrib = zero;
            acc_t be_contrib = zero;
            acc_t dp = zero, dn = zero;          // GEMM-path weights
            acc_t cp_val = zero, cn_val = zero;  // clamped entries: weight routed to the arg-max entries

            if (o < C_out && l < L) {
                const int64_t bol = (static_cast<int64_t>(b) * C_out + o) * L + l;
                const acc_t go = static_cast<acc_t>(grad_out[bol]);
                if (clamp_mode) {
                    const acc_t pp_raw = tile_pp[tx][ro];
                    const acc_t pn_raw = tile_pn[tx][ro];
                    const acc_t pp = m_max(pp_raw, eps);                  // the forward's m_max(P, eps)
                    const acc_t pn = m_max(pn_raw, eps);
                    const acc_t ap = ump + wm_pos[o] + m_log(pp);         // A exactly as the forward computed it
                    const acc_t an = umn + wm_neg[o] + m_log(pn);
                    const acc_t bbd = beta * b_dil[o];
                    const acc_t bbe = -beta * b_ero[o];
                    // A = -inf (bias wins outright) falls out of the formulas; +inf / NaN keep zero weights
                    if (ap < pos_inf) {
                        const acc_t sa = one / (one + m_exp(bbd - ap));   // d lse_dil / d A
                        if (pp_raw < eps) cp_val = go * sa;               // clamped: routed to the arg-max entries
                        else              dp = go * sa / pp;
                        bd_contrib = go / (one + m_exp(ap - bbd));        // d lse_dil / d (beta * b_dil)
                    }
                    if (an < pos_inf) {
                        const acc_t sa = one / (one + m_exp(bbe - an));
                        if (pn_raw < eps) cn_val = go * sa;
                        else              dn = go * sa / pn;
                        be_contrib = go / (one + m_exp(an - bbe));
                    }
                } else {
                    // no recomputed P: only the bias gradients are consumed (lse-based weights)
                    const acc_t ld = lse_dil[bol];
                    const acc_t le = lse_ero[bol];
                    if (m_isfinite(ld)) dp = go * m_exp(m_min(ump + wm_pos[o] - ld, max_exp_arg));
                    if (m_isfinite(le)) dn = go * m_exp(m_min(umn + wm_neg[o] - le, max_exp_arg));
                    bd_contrib = go * safe_exp_diff(beta * b_dil[o], ld);
                    be_contrib = go * safe_exp_diff(-beta * b_ero[o], le);
                }
            }
            tile_dp[ro][tx] = dp;
            tile_dn[ro][tx] = dn;
            row_p += cp_val;
            row_n += cn_val;

            bd_contrib = warp_reduce_sum(bd_contrib);
            be_contrib = warp_reduce_sum(be_contrib);
            if (tx == 0 && o < C_out) {
                gpu_atomic_add(&grad_b_dil[o], bd_contrib);
                gpu_atomic_add(&grad_b_ero[o], be_contrib);
            }
            // per output channel sum over this warp's 32 pixels (a warp = one ty row = one o)
            if (clamp_mode && __any_sync(0xffffffffu, (cp_val != zero) || (cn_val != zero))) {
                cp_val = warp_reduce_sum(cp_val);
                cn_val = warp_reduce_sum(cn_val);
                if (tx == 0 && o < C_out) {
                    if (cp_val != zero) gpu_atomic_add(&clamp_col_pos[o], cp_val);
                    if (cn_val != zero) gpu_atomic_add(&clamp_col_neg[o], cn_val);
                }
            }
        }
        red_p[ty][tx] = row_p;
        red_n[ty][tx] = row_n;
        __syncthreads();

        // per pixel sum over this tile's 32 output channels
        if (clamp_mode && ty == 0 && l < L) {
            acc_t sp = zero, sn = zero;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                sp += red_p[t][tx];
                sn += red_n[t][tx];
            }
            if (sp != zero) gpu_atomic_add(&clamp_row_pos[m], sp);
            if (sn != zero) gpu_atomic_add(&clamp_row_neg[m], sn);
        }

        const int o_out = o0 + tx;
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int rl = ty + j;
            const int64_t l_out = l0 + rl;
            if (l_out < L && o_out < C_out) {
                const int64_t mo_idx = (static_cast<int64_t>(b) * L + l_out) * C_out + o_out;
                d_pos[mo_idx] = static_cast<gemm_t>(tile_dp[tx][rl]);
                d_neg[mo_idx] = static_cast<gemm_t>(tile_dn[tx][rl]);
            }
        }
        __syncthreads();
    }
}

template <typename x_t, typename gemm_t, typename acc_t>
__global__ void strict_bwd_u_k1_kernel(
    const gemm_t* __restrict__ g_eu_pos,
    const gemm_t* __restrict__ eu_pos,
    const gemm_t* __restrict__ g_eu_neg,
    const gemm_t* __restrict__ eu_neg,
    x_t* __restrict__ grad_x,
    int B_cur, int C_in, int64_t L)
{
    __shared__ acc_t tile[32][33];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int64_t n_tiles_l = (L + 31) / 32;
    const int n_tiles_c = (C_in + 31) / 32;
    const int64_t tiles_per_b = n_tiles_l * n_tiles_c;
    const int64_t total_tiles = static_cast<int64_t>(B_cur) * tiles_per_b;

    for (int64_t t_idx = blockIdx.x; t_idx < total_tiles; t_idx += gridDim.x) {
        const int b = static_cast<int>(t_idx / tiles_per_b);
        const int64_t rem = t_idx % tiles_per_b;
        const int64_t l0 = (rem / n_tiles_c) * 32;
        const int c0 = static_cast<int>(rem % n_tiles_c) * 32;

        const int c = c0 + tx;
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int rl = ty + j;
            const int64_t l = l0 + rl;
            if (l < L && c < C_in) {
                const int64_t idx = (static_cast<int64_t>(b) * L + l) * C_in + c;
                tile[rl][tx] = static_cast<acc_t>(g_eu_pos[idx]) * static_cast<acc_t>(eu_pos[idx])
                             + static_cast<acc_t>(g_eu_neg[idx]) * static_cast<acc_t>(eu_neg[idx]);
            }
        }
        __syncthreads();

        const int64_t l_out = l0 + tx;
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int rc = ty + j;
            const int c_out = c0 + rc;
            if (c_out < C_in && l_out < L) {
                grad_x[(static_cast<int64_t>(b) * C_in + c_out) * L + l_out] = static_cast<x_t>(tile[tx][rc]);
            }
        }
        __syncthreads();
    }
}

template <typename x_t, typename gemm_t, typename acc_t>
__global__ void strict_bwd_u_col2im_kernel(
    const gemm_t* __restrict__ g_eu_pos,
    const gemm_t* __restrict__ eu_pos,
    const gemm_t* __restrict__ g_eu_neg,
    const gemm_t* __restrict__ eu_neg,
    x_t* __restrict__ grad_x,
    int B_cur, int C_in, int H, int W, int K)
{
    const int64_t total = static_cast<int64_t>(B_cur) * C_in * H * W;
    const int64_t L = static_cast<int64_t>(H) * W;
    const int KK = K * K;
    const int pad = K / 2;
    const int IK = C_in * KK;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        const int iw = static_cast<int>(idx % W);
        const int ih = static_cast<int>((idx / W) % H);
        const int c_in = static_cast<int>((idx / L) % C_in);
        const int b = static_cast<int>(idx / (L * C_in));

        acc_t acc = static_cast<acc_t>(0);
        for (int kh = 0; kh < K; ++kh) {
            const int oh = ih - kh + pad;
            if (oh < 0 || oh >= H) continue;
            for (int kw = 0; kw < K; ++kw) {
                const int ow = iw - kw + pad;
                if (ow < 0 || ow >= W) continue;
                const int64_t m = static_cast<int64_t>(b) * L + static_cast<int64_t>(oh) * W + ow;
                const int64_t u_idx = m * IK + c_in * KK + kh * K + kw;
                acc += static_cast<acc_t>(g_eu_pos[u_idx]) * static_cast<acc_t>(eu_pos[u_idx])
                     + static_cast<acc_t>(g_eu_neg[u_idx]) * static_cast<acc_t>(eu_neg[u_idx]);
            }
        }
        grad_x[idx] = static_cast<x_t>(acc);
    }
}

template <typename gemm_t, typename acc_t>
__global__ void strict_bwd_w_kernel(
    const acc_t* __restrict__ g_ew_pos,
    const gemm_t* __restrict__ ew_pos,
    const acc_t* __restrict__ g_ew_neg,
    const gemm_t* __restrict__ ew_neg,
    acc_t* __restrict__ grad_w,
    int64_t total)
{
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        grad_w[idx] = g_ew_pos[idx] * static_cast<acc_t>(ew_pos[idx])
                    + g_ew_neg[idx] * static_cast<acc_t>(ew_neg[idx]);
    }
}

// U[m, i] exactly as strict_prep_u_kernel reads it (zero padding), so beta * u reproduces u_max bit for bit.
template <typename in_t, typename acc_t, bool K_IS_1>
__device__ __forceinline__ acc_t strict_load_u(
    const in_t* __restrict__ x, int b, int i, int64_t l, int oh, int ow,
    int C_in, int H, int W, int K, int KK, int pad, int64_t L)
{
    if constexpr (K_IS_1) {
        return static_cast<acc_t>(x[(static_cast<int64_t>(b) * C_in + i) * L + l]);
    } else {
        const int c_in = i / KK;
        const int rem = i % KK;
        const int ih = oh + (rem / K) - pad;
        const int iw = ow + (rem % K) - pad;
        return (ih >= 0 && ih < H && iw >= 0 && iw < W)
            ? static_cast<acc_t>(x[((static_cast<int64_t>(b) * C_in + c_in) * H + ih) * W + iw])
            : static_cast<acc_t>(0);
    }
}

__device__ __forceinline__ int warp_allreduce_sum_int(int v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

// Clamped entries, U side: d(u_max)/dU goes to the arg-max entries of the pixel's U row, split evenly between
// ties like torch.amax. Added to g_eu, which the grad_x kernels multiply by eu = exp(0) = 1 at those entries.
// One warp per pixel m, like strict_prep_u_kernel; pixels without clamped outputs exit immediately.
template <typename in_t, typename gemm_t, typename acc_t, bool K_IS_1>
__global__ void strict_clamp_route_u_kernel(
    const in_t* __restrict__ x,
    const float* __restrict__ beta_ptr,
    const acc_t* __restrict__ um_pos,
    const acc_t* __restrict__ um_neg,
    const acc_t* __restrict__ clamp_row_pos,
    const acc_t* __restrict__ clamp_row_neg,
    gemm_t* __restrict__ g_eu_pos,
    gemm_t* __restrict__ g_eu_neg,
    int B_cur, int C_in, int H, int W, int K, acc_t beta_scalar)
{
    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const acc_t zero = static_cast<acc_t>(0);
    const int64_t L = static_cast<int64_t>(H) * W;
    const int64_t M = static_cast<int64_t>(B_cur) * L;
    const int KK = K_IS_1 ? 1 : (K * K);
    const int pad = K_IS_1 ? 0 : (K / 2);
    const int IK = C_in * KK;
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t start_m = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_id;
    const int64_t step_m = static_cast<int64_t>(gridDim.x) * warps_per_block;

    for (int64_t m = start_m; m < M; m += step_m) {
        const acc_t rp = clamp_row_pos[m];
        const acc_t rn = clamp_row_neg[m];
        if (rp == zero && rn == zero) continue;   // warp-uniform (one m per warp)

        const int b = static_cast<int>(m / L);
        const int64_t l = m % L;
        const int oh = K_IS_1 ? 0 : static_cast<int>(l / W);
        const int ow = K_IS_1 ? 0 : static_cast<int>(l % W);
        const acc_t ump = um_pos[m];
        const acc_t umn = um_neg[m];

        int n_pos = 0, n_neg = 0;
        for (int i = lane; i < IK; i += 32) {
            const acc_t u = strict_load_u<in_t, acc_t, K_IS_1>(x, b, i, l, oh, ow, C_in, H, W, K, KK, pad, L);
            n_pos += (beta * u == ump);
            n_neg += (-beta * u == umn);
        }
        n_pos = warp_allreduce_sum_int(n_pos);
        n_neg = warp_allreduce_sum_int(n_neg);
        const acc_t add_p = (n_pos > 0) ? rp / static_cast<acc_t>(n_pos) : zero;
        const acc_t add_n = (n_neg > 0) ? rn / static_cast<acc_t>(n_neg) : zero;

        gemm_t* gp_row = g_eu_pos + m * IK;
        gemm_t* gn_row = g_eu_neg + m * IK;
        for (int i = lane; i < IK; i += 32) {
            const acc_t u = strict_load_u<in_t, acc_t, K_IS_1>(x, b, i, l, oh, ow, C_in, H, W, K, KK, pad, L);
            if (add_p != zero && beta * u == ump) {
                gp_row[i] = static_cast<gemm_t>(static_cast<acc_t>(gp_row[i]) + add_p);
            }
            if (add_n != zero && -beta * u == umn) {
                gn_row[i] = static_cast<gemm_t>(static_cast<acc_t>(gn_row[i]) + add_n);
            }
        }
    }
}

// Clamped entries, W side: d(w_max)/dW goes to the arg-max entries of the output channel's (kept, finite)
// weight row, split evenly between ties. Added to the g_ew accumulators, which strict_bwd_w_kernel multiplies
// by ew = exp(0) = 1 at those entries. One warp per output channel, like strict_prep_w_kernel.
template <typename acc_t>
__global__ void strict_clamp_route_w_kernel(
    const acc_t* __restrict__ weight,
    const bool* __restrict__ prune_keep,   // nullptr or (C_in,)
    const float* __restrict__ beta_ptr,
    const acc_t* __restrict__ wm_pos,
    const acc_t* __restrict__ wm_neg,
    const acc_t* __restrict__ clamp_col_pos,
    const acc_t* __restrict__ clamp_col_neg,
    acc_t* __restrict__ g_ew_pos,
    acc_t* __restrict__ g_ew_neg,
    int C_out, int IK, int KK, acc_t beta_scalar)
{
    const acc_t beta = load_beta(beta_ptr, beta_scalar);
    const acc_t zero = static_cast<acc_t>(0);
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int start_o = blockIdx.x * warps_per_block + warp_id;
    const int step_o = gridDim.x * warps_per_block;

    for (int o = start_o; o < C_out; o += step_o) {
        const acc_t cp = clamp_col_pos[o];
        const acc_t cn = clamp_col_neg[o];
        if (cp == zero && cn == zero) continue;   // warp-uniform

        const acc_t* w_row = weight + static_cast<int64_t>(o) * IK;
        const acc_t wmp = wm_pos[o];
        const acc_t wmn = wm_neg[o];

        int n_pos = 0, n_neg = 0;
        for (int i = lane; i < IK; i += 32) {
            if (prune_keep != nullptr && !prune_keep[i / KK]) continue;
            const acc_t w = w_row[i];
            if (!m_isfinite(w)) continue;
            n_pos += (beta * w == wmp);
            n_neg += (-beta * w == wmn);
        }
        n_pos = warp_allreduce_sum_int(n_pos);
        n_neg = warp_allreduce_sum_int(n_neg);
        const acc_t add_p = (n_pos > 0) ? cp / static_cast<acc_t>(n_pos) : zero;
        const acc_t add_n = (n_neg > 0) ? cn / static_cast<acc_t>(n_neg) : zero;

        acc_t* gp_row = g_ew_pos + static_cast<int64_t>(o) * IK;
        acc_t* gn_row = g_ew_neg + static_cast<int64_t>(o) * IK;
        for (int i = lane; i < IK; i += 32) {
            if (prune_keep != nullptr && !prune_keep[i / KK]) continue;
            const acc_t w = w_row[i];
            if (!m_isfinite(w)) continue;
            if (add_p != zero && beta * w == wmp) gp_row[i] += add_p;
            if (add_n != zero && -beta * w == wmn) gn_row[i] += add_n;
        }
    }
}

// =============================================================================
// 4. Pruning / Calibration Kernels
// =============================================================================

template <typename scalar_t, typename acc_t>
__global__ void soft_morph2d_winner_rates_kernel(
    const scalar_t* __restrict__ x,
    const acc_t* __restrict__ se,
    float* __restrict__ off_counts,
    int64_t BC, int C, int H, int W, int K)
{
    extern __shared__ char raw_smem[];
    const int pad = K / 2;
    const int kk = K * K;
    const int centre = kk / 2;
    const int sh_dim = TILE_H + 2 * pad;
    const int sw_dim = TILE_W + 2 * pad;
    const int sw_stride = sw_dim + 1;

    acc_t* smem_x = reinterpret_cast<acc_t*>(raw_smem);
    acc_t* smem_se = smem_x + sh_dim * sw_stride;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;
    const int lane = tid & 31;

    const int n_tiles_x = (W + TILE_W - 1) / TILE_W;
    const int tile_y = blockIdx.x / n_tiles_x;
    const int tile_x = blockIdx.x % n_tiles_x;
    const int h0 = tile_y * TILE_H;
    const int w0 = tile_x * TILE_W;
    const int h = h0 + ty;
    const int w = w0 + tx;
    const int64_t HW = static_cast<int64_t>(H) * W;

    for (int64_t bc = blockIdx.y; bc < BC; bc += gridDim.y) {
        const int c = static_cast<int>(bc % C);
        const scalar_t* x_plane = x + bc * HW;

        for (int i = tid; i < kk; i += BLOCK_THREADS) {
            smem_se[i] = se[c * kk + i];
        }
        for (int idx = tid; idx < sh_dim * sw_dim; idx += BLOCK_THREADS) {
            const int sh = idx / sw_dim;
            const int sw = idx % sw_dim;
            const int gh = h0 + sh - pad;
            const int gw = w0 + sw - pad;
            smem_x[sh * sw_stride + sw] = (gh >= 0 && gh < H && gw >= 0 && gw < W)
                ? static_cast<acc_t>(x_plane[gh * W + gw])
                : static_cast<acc_t>(0);
        }
        __syncthreads();

        float is_off = 0.0f;
        if (h < H && w < W) {
            acc_t best_max = neg_inf<acc_t>();
            acc_t best_min = INFINITY;
            int idx_max = 0;
            int idx_min = 0;
            for (int kh = 0; kh < K; ++kh) {
                for (int kw = 0; kw < K; ++kw) {
                    const int m = kh * K + kw;
                    const acc_t val = smem_x[(ty + kh) * sw_stride + (tx + kw)] + smem_se[m];
                    if (val > best_max) { best_max = val; idx_max = m; }
                    if (val < best_min) { best_min = val; idx_min = m; }
                }
            }
            if (idx_max != centre || idx_min != centre) {
                is_off = 1.0f;
            }
        }
        float wsum = warp_reduce_sum(is_off);
        if (lane == 0 && wsum > 0.0f) {
            atomicAdd(&off_counts[c], wsum);
        }
        __syncthreads();
    }
}

template <typename scalar_t>
__global__ void mpm1x1_routing_counts_kernel(
    const scalar_t* __restrict__ sel,
    const scalar_t* __restrict__ W,
    float* __restrict__ rmax,
    float* __restrict__ rmin,
    int64_t P, int C_in, int C_out)
{
    constexpr int BP = 16;
    constexpr int BO = 16;
    constexpr int BK = 32;

    __shared__ float smem_u[BP][BK + 1];
    __shared__ float smem_w[BO][BK + 1];

    const int tp = threadIdx.y;   // 0..15
    const int to = threadIdx.x;   // 0..15
    const int tid = tp * BO + to; // 0..255

    const int n_tiles_o = (C_out + BO - 1) / BO;
    const int64_t total_tiles = ((P + BP - 1) / BP) * n_tiles_o;

    for (int64_t t_idx = blockIdx.x; t_idx < total_tiles; t_idx += gridDim.x) {
        const int64_t p0 = (t_idx / n_tiles_o) * BP;
        const int o0 = static_cast<int>(t_idx % n_tiles_o) * BO;
        const int64_t p = p0 + tp;
        const int o = o0 + to;

        float best_max = -INFINITY;
        float best_min = INFINITY;
        int win_max = 0;
        int win_min = 0;

        for (int i0 = 0; i0 < C_in; i0 += BK) {
            #pragma unroll
            for (int r = tid; r < BP * BK; r += BP * BO) {
                const int lp = r / BK;
                const int lk = r % BK;
                const int64_t gp = p0 + lp;
                const int gk = i0 + lk;
                smem_u[lp][lk] = (gp < P && gk < C_in)
                    ? static_cast<float>(sel[gp * C_in + gk])
                    : 0.0f;
            }
            #pragma unroll
            for (int r = tid; r < BO * BK; r += BP * BO) {
                const int lo = r / BK;
                const int lk = r % BK;
                const int go = o0 + lo;
                const int gk = i0 + lk;
                smem_w[lo][lk] = (go < C_out && gk < C_in)
                    ? static_cast<float>(W[static_cast<int64_t>(go) * C_in + gk])
                    : 0.0f;
            }
            __syncthreads();

            if (p < P && o < C_out) {
                const int lim = min(BK, C_in - i0);
                for (int lk = 0; lk < lim; ++lk) {
                    const float sc = smem_u[tp][lk] + smem_w[to][lk];
                    if (sc > best_max) { best_max = sc; win_max = i0 + lk; }
                    if (sc < best_min) { best_min = sc; win_min = i0 + lk; }
                }
            }
            __syncthreads();
        }
        if (p < P && o < C_out) {
            atomicAdd(&rmax[static_cast<int64_t>(win_max) * C_out + o], 1.0f);
            atomicAdd(&rmin[static_cast<int64_t>(win_min) * C_out + o], 1.0f);
        }
    }
}

// =============================================================================
// Host Launchers
// =============================================================================

inline const float* get_beta_ptr(const at::Tensor& beta_t) {
    return (beta_t.defined() && beta_t.numel() > 0) ? beta_t.data_ptr<float>() : nullptr;
}

template <typename in_t, typename out_t>
void launch_soft_mpm2d_fwd(
    const at::Tensor& x, const at::Tensor& se_acc,
    const at::Tensor& bd_acc, const at::Tensor& be_acc, const at::Tensor& al_acc,
    const at::Tensor& beta_t,
    at::Tensor& out, at::Tensor& lse_dil, at::Tensor& lse_ero,
    int K, double beta_scalar, bool need_bwd, cudaStream_t stream)
{
    using acc_t = acc_type_of<in_t>;
    const int B = static_cast<int>(x.size(0));
    const int C = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int64_t BC = static_cast<int64_t>(B) * C;

    const int n_tiles = ((W + TILE_W - 1) / TILE_W) * ((H + TILE_H - 1) / TILE_H);
    const dim3 grid(n_tiles, static_cast<unsigned int>(std::min<int64_t>(BC, 65535)));
    const dim3 block(TILE_W, TILE_H);

    const acc_t b_val = static_cast<acc_t>(beta_scalar);
    const float* b_ptr = get_beta_ptr(beta_t);

    const in_t* x_ptr = x.data_ptr<in_t>();
    const acc_t* se_ptr = se_acc.data_ptr<acc_t>();
    const acc_t* bd_ptr = bd_acc.data_ptr<acc_t>();
    const acc_t* be_ptr = be_acc.data_ptr<acc_t>();
    const acc_t* al_ptr = al_acc.data_ptr<acc_t>();
    out_t* out_ptr = out.data_ptr<out_t>();
    acc_t* ld_ptr = need_bwd ? lse_dil.data_ptr<acc_t>() : nullptr;
    acc_t* le_ptr = need_bwd ? lse_ero.data_ptr<acc_t>() : nullptr;

    #define LAUNCH_MPM_FWD(K_CONST) \
        soft_mpm2d_fwd_kernel<in_t, out_t, acc_t, K_CONST><<<grid, block, 0, stream>>>( \
            x_ptr, se_ptr, bd_ptr, be_ptr, al_ptr, b_ptr, out_ptr, ld_ptr, le_ptr, \
            BC, C, H, W, b_val, need_bwd)

    switch (K) {
        case 1:  LAUNCH_MPM_FWD(1);  break;
        case 3:  LAUNCH_MPM_FWD(3);  break;
        case 5:  LAUNCH_MPM_FWD(5);  break;
        case 7:  LAUNCH_MPM_FWD(7);  break;
        case 11: LAUNCH_MPM_FWD(11); break;
        default: {
            const int pad = K / 2;
            const size_t smem = static_cast<size_t>(
                (TILE_H + 2 * pad) * (TILE_W + 2 * pad + 1) + K * K) * sizeof(acc_t);
            if (smem > 48 * 1024) {
                cudaFuncSetAttribute(
                    soft_mpm2d_fwd_generic_kernel<in_t, out_t, acc_t>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
            }
            soft_mpm2d_fwd_generic_kernel<in_t, out_t, acc_t><<<grid, block, smem, stream>>>(
                x_ptr, se_ptr, bd_ptr, be_ptr, al_ptr, b_ptr, out_ptr, ld_ptr, le_ptr,
                BC, C, H, W, K, b_val, need_bwd);
            break;
        }
    }
    #undef LAUNCH_MPM_FWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    bool need_bwd)
{
    const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool is_double = (x.scalar_type() == at::ScalarType::Double);
    const auto acc_dtype = is_double ? at::kDouble : at::kFloat;
    const auto out_dtype = is_double ? at::kDouble : (out_fp32 ? at::kFloat : x.scalar_type());

    at::Tensor se_acc = se.to(acc_dtype).contiguous();
    at::Tensor bd_acc = b_dil.to(acc_dtype).contiguous();
    at::Tensor be_acc = b_ero.to(acc_dtype).contiguous();
    at::Tensor al_acc = alpha.to(acc_dtype).contiguous();

    at::Tensor out = at::empty(x.sizes(), x.options().dtype(out_dtype));
    at::Tensor lse_dil = need_bwd ? at::empty(x.sizes(), x.options().dtype(acc_dtype))
                                  : at::empty({0}, x.options().dtype(acc_dtype));
    at::Tensor lse_ero = need_bwd ? at::empty(x.sizes(), x.options().dtype(acc_dtype))
                                  : at::empty({0}, x.options().dtype(acc_dtype));

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "soft_mpm2d_fwd_cuda", ([&] {
            if (out_dtype == at::kFloat && !std::is_same_v<scalar_t, float>) {
                launch_soft_mpm2d_fwd<scalar_t, float>(
                    x, se_acc, bd_acc, be_acc, al_acc, beta_t, out, lse_dil, lse_ero,
                    static_cast<int>(k), beta_scalar, need_bwd, stream);
            } else {
                launch_soft_mpm2d_fwd<scalar_t, scalar_t>(
                    x, se_acc, bd_acc, be_acc, al_acc, beta_t, out, lse_dil, lse_ero,
                    static_cast<int>(k), beta_scalar, need_bwd, stream);
            }
        }));
    return {out, lse_dil, lse_ero};
}

template <typename x_t, typename go_t>
void launch_soft_mpm2d_bwd(
    const at::Tensor& grad_out, const at::Tensor& x,
    const at::Tensor& se_acc, const at::Tensor& bd_acc,
    const at::Tensor& be_acc, const at::Tensor& al_acc,
    const at::Tensor& beta_t,
    const at::Tensor& lse_dil, const at::Tensor& lse_ero,
    at::Tensor& grad_x, at::Tensor& grad_se,
    at::Tensor& grad_bd, at::Tensor& grad_be, at::Tensor& grad_al,
    int K, double beta_scalar, bool need_gx, bool need_gse, cudaStream_t stream)
{
    using acc_t = acc_type_of<x_t>;
    const int B = static_cast<int>(x.size(0));
    const int C = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int64_t BC = static_cast<int64_t>(B) * C;

    const int n_tiles = ((W + TILE_W - 1) / TILE_W) * ((H + TILE_H - 1) / TILE_H);
    const dim3 grid(n_tiles, static_cast<unsigned int>(std::min<int64_t>(BC, 65535)));
    const dim3 block(TILE_W, TILE_H);

    const acc_t b_val = static_cast<acc_t>(beta_scalar);
    const float* b_ptr = get_beta_ptr(beta_t);

    x_t* gx_ptr = need_gx ? grad_x.data_ptr<x_t>() : nullptr;
    acc_t* gse_ptr = need_gse ? grad_se.data_ptr<acc_t>() : nullptr;

    #define LAUNCH_MPM_BWD(K_CONST) \
        soft_mpm2d_bwd_kernel<x_t, go_t, acc_t, K_CONST><<<grid, block, 0, stream>>>( \
            grad_out.data_ptr<go_t>(), x.data_ptr<x_t>(), \
            se_acc.data_ptr<acc_t>(), bd_acc.data_ptr<acc_t>(), \
            be_acc.data_ptr<acc_t>(), al_acc.data_ptr<acc_t>(), b_ptr, \
            lse_dil.data_ptr<acc_t>(), lse_ero.data_ptr<acc_t>(), \
            gx_ptr, gse_ptr, \
            grad_bd.data_ptr<acc_t>(), grad_be.data_ptr<acc_t>(), grad_al.data_ptr<acc_t>(), \
            BC, C, H, W, b_val, need_gx, need_gse)

    switch (K) {
        case 1:  LAUNCH_MPM_BWD(1);  break;
        case 3:  LAUNCH_MPM_BWD(3);  break;
        case 5:  LAUNCH_MPM_BWD(5);  break;
        case 7:  LAUNCH_MPM_BWD(7);  break;
        case 11: LAUNCH_MPM_BWD(11); break;
        default: {
            const int pad = K / 2;
            const size_t smem = static_cast<size_t>(
                3 * (TILE_H + 2 * pad) * (TILE_W + 2 * pad + 1) + K * K + NUM_WARPS * 3) * sizeof(acc_t);
            if (smem > 48 * 1024) {
                cudaFuncSetAttribute(
                    soft_mpm2d_bwd_generic_kernel<x_t, go_t, acc_t>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
            }
            soft_mpm2d_bwd_generic_kernel<x_t, go_t, acc_t><<<grid, block, smem, stream>>>(
                grad_out.data_ptr<go_t>(), x.data_ptr<x_t>(),
                se_acc.data_ptr<acc_t>(), bd_acc.data_ptr<acc_t>(),
                be_acc.data_ptr<acc_t>(), al_acc.data_ptr<acc_t>(), b_ptr,
                lse_dil.data_ptr<acc_t>(), lse_ero.data_ptr<acc_t>(),
                gx_ptr, gse_ptr,
                grad_bd.data_ptr<acc_t>(), grad_be.data_ptr<acc_t>(), grad_al.data_ptr<acc_t>(),
                BC, C, H, W, K, b_val, need_gx, need_gse);
            break;
        }
    }
    #undef LAUNCH_MPM_BWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    bool need_gse)
{
    const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool is_double = (x.scalar_type() == at::ScalarType::Double);
    const auto acc_dtype = is_double ? at::kDouble : at::kFloat;

    at::Tensor se_acc = se.to(acc_dtype).contiguous();
    at::Tensor bd_acc = b_dil.to(acc_dtype).contiguous();
    at::Tensor be_acc = b_ero.to(acc_dtype).contiguous();
    at::Tensor al_acc = alpha.to(acc_dtype).contiguous();

    at::Tensor grad_x  = need_gx ? at::empty_like(x) : at::empty({0}, x.options());
    at::Tensor grad_se = need_gse ? at::zeros_like(se_acc) : at::empty({0}, se_acc.options());
    at::Tensor grad_bd = at::zeros_like(bd_acc);
    at::Tensor grad_be = at::zeros_like(be_acc);
    at::Tensor grad_al = at::zeros_like(al_acc);

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "soft_mpm2d_bwd_cuda", ([&] {
            if (grad_out.scalar_type() == at::kFloat && !std::is_same_v<scalar_t, float>) {
                launch_soft_mpm2d_bwd<scalar_t, float>(
                    grad_out, x, se_acc, bd_acc, be_acc, al_acc, beta_t, lse_dil, lse_ero,
                    grad_x, grad_se, grad_bd, grad_be, grad_al,
                    static_cast<int>(k), beta_scalar, need_gx, need_gse, stream);
            } else {
                at::Tensor go_match = (grad_out.scalar_type() == x.scalar_type())
                                      ? grad_out : grad_out.to(x.scalar_type()).contiguous();
                launch_soft_mpm2d_bwd<scalar_t, scalar_t>(
                    go_match, x, se_acc, bd_acc, be_acc, al_acc, beta_t, lse_dil, lse_ero,
                    grad_x, grad_se, grad_bd, grad_be, grad_al,
                    static_cast<int>(k), beta_scalar, need_gx, need_gse, stream);
            }
        }));

    if (need_gse && grad_se.scalar_type() != se.scalar_type()) grad_se = grad_se.to(se.scalar_type());
    if (grad_bd.scalar_type() != b_dil.scalar_type()) grad_bd = grad_bd.to(b_dil.scalar_type());
    if (grad_be.scalar_type() != b_ero.scalar_type()) grad_be = grad_be.to(b_ero.scalar_type());
    if (grad_al.scalar_type() != alpha.scalar_type()) grad_al = grad_al.to(alpha.scalar_type());
    return {grad_x, grad_se, grad_bd, grad_be, grad_al};
}

// -----------------------------------------------------------------------------
// Grey morphology (mode 0 = dilate, 1 = erode, 2 = fused dilate+erode)
// -----------------------------------------------------------------------------

template <typename in_t, typename out_t, int MODE>
void launch_soft_grey2d_fwd(
    const at::Tensor& x, const at::Tensor& se_acc,
    const at::Tensor& beta_t, const at::Tensor& debias_log_n,
    at::Tensor& out_dil, at::Tensor& out_ero,
    at::Tensor& lse_dil, at::Tensor& lse_ero,
    int K, double beta_scalar, bool has_debias, bool need_bwd, bool neutral, cudaStream_t stream)
{
    using acc_t = acc_type_of<in_t>;
    const int B = static_cast<int>(x.size(0));
    const int C = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int se_C = static_cast<int>(se_acc.size(0));
    const int64_t BC = static_cast<int64_t>(B) * C;

    const int n_tiles = ((W + TILE_W - 1) / TILE_W) * ((H + TILE_H - 1) / TILE_H);
    const dim3 grid(n_tiles, static_cast<unsigned int>(std::min<int64_t>(BC, 65535)));
    const dim3 block(TILE_W, TILE_H);

    const acc_t b_val = static_cast<acc_t>(beta_scalar);
    const float* b_ptr = get_beta_ptr(beta_t);

    const acc_t* db_ptr = has_debias ? debias_log_n.data_ptr<acc_t>() : nullptr;
    out_t* od_ptr = (MODE != 1) ? out_dil.data_ptr<out_t>() : nullptr;
    out_t* oe_ptr = (MODE != 0) ? out_ero.data_ptr<out_t>() : nullptr;
    acc_t* ld_ptr = (need_bwd && MODE != 1) ? lse_dil.data_ptr<acc_t>() : nullptr;
    acc_t* le_ptr = (need_bwd && MODE != 0) ? lse_ero.data_ptr<acc_t>() : nullptr;

    #define LAUNCH_GREY_FWD(K_CONST) \
        soft_grey2d_fwd_kernel<in_t, out_t, acc_t, MODE, K_CONST><<<grid, block, 0, stream>>>( \
            x.data_ptr<in_t>(), se_acc.data_ptr<acc_t>(), b_ptr, db_ptr, \
            od_ptr, oe_ptr, ld_ptr, le_ptr, BC, C, se_C, H, W, b_val, need_bwd, neutral)

    switch (K) {
        case 1:  LAUNCH_GREY_FWD(1);  break;
        case 3:  LAUNCH_GREY_FWD(3);  break;
        case 5:  LAUNCH_GREY_FWD(5);  break;
        case 7:  LAUNCH_GREY_FWD(7);  break;
        case 11: LAUNCH_GREY_FWD(11); break;
        default: {
            const int pad = K / 2;
            const size_t smem = static_cast<size_t>(
                (TILE_H + 2 * pad) * (TILE_W + 2 * pad + 1) + K * K) * sizeof(acc_t);
            if (smem > 48 * 1024) {
                cudaFuncSetAttribute(
                    soft_grey2d_fwd_generic_kernel<in_t, out_t, acc_t, MODE>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
            }
            soft_grey2d_fwd_generic_kernel<in_t, out_t, acc_t, MODE><<<grid, block, smem, stream>>>(
                x.data_ptr<in_t>(), se_acc.data_ptr<acc_t>(), b_ptr, db_ptr,
                od_ptr, oe_ptr, ld_ptr, le_ptr, BC, C, se_C, H, W, K, b_val, need_bwd, neutral);
            break;
        }
    }
    #undef LAUNCH_GREY_FWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    bool neutral)
{
    const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool is_double = (x.scalar_type() == at::ScalarType::Double);
    const auto acc_dtype = is_double ? at::kDouble : at::kFloat;
    const auto out_dtype = is_double ? at::kDouble : (out_fp32 ? at::kFloat : x.scalar_type());

    at::Tensor se_acc = se.to(acc_dtype).contiguous();
    at::Tensor debias_log_n;
    const bool has_debias = debias && (mode != 1);
    if (has_debias) {
        debias_log_n = (se_acc > -1e3).to(acc_dtype).sum(/*dim=*/1).clamp_min(1.0).log();
    }

    at::Tensor out_dil = (mode != 1) ? at::empty(x.sizes(), x.options().dtype(out_dtype))
                                     : at::empty({0}, x.options().dtype(out_dtype));
    at::Tensor out_ero = (mode != 0) ? at::empty(x.sizes(), x.options().dtype(out_dtype))
                                     : at::empty({0}, x.options().dtype(out_dtype));
    at::Tensor lse_dil = (need_bwd && mode != 1) ? at::empty(x.sizes(), x.options().dtype(acc_dtype))
                                                 : at::empty({0}, x.options().dtype(acc_dtype));
    at::Tensor lse_ero = (need_bwd && mode != 0) ? at::empty(x.sizes(), x.options().dtype(acc_dtype))
                                                 : at::empty({0}, x.options().dtype(acc_dtype));

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "soft_grey2d_fwd_cuda", ([&] {
            auto run_mode = [&](auto out_tag) {
                using o_t = decltype(out_tag);
                if (mode == 0) {
                    launch_soft_grey2d_fwd<scalar_t, o_t, 0>(
                        x, se_acc, beta_t, debias_log_n, out_dil, out_ero, lse_dil, lse_ero,
                        static_cast<int>(k), beta_scalar, has_debias, need_bwd, neutral, stream);
                } else if (mode == 1) {
                    launch_soft_grey2d_fwd<scalar_t, o_t, 1>(
                        x, se_acc, beta_t, debias_log_n, out_dil, out_ero, lse_dil, lse_ero,
                        static_cast<int>(k), beta_scalar, false, need_bwd, neutral, stream);
                } else {
                    launch_soft_grey2d_fwd<scalar_t, o_t, 2>(
                        x, se_acc, beta_t, debias_log_n, out_dil, out_ero, lse_dil, lse_ero,
                        static_cast<int>(k), beta_scalar, has_debias, need_bwd, neutral, stream);
                }
            };
            if (out_dtype == at::kFloat && !std::is_same_v<scalar_t, float>) {
                run_mode(float{});
            } else {
                run_mode(scalar_t{});
            }
        }));
    return {out_dil, out_ero, lse_dil, lse_ero};
}

template <typename x_t, typename go_t, int MODE>
void launch_soft_grey2d_bwd(
    const at::Tensor& grad_dil, const at::Tensor& grad_ero,
    const at::Tensor& x, const at::Tensor& se_acc, const at::Tensor& beta_t,
    const at::Tensor& lse_dil, const at::Tensor& lse_ero,
    at::Tensor& grad_x, at::Tensor& grad_se,
    int K, double beta_scalar, bool need_gx, bool need_gse, bool neutral, cudaStream_t stream)
{
    using acc_t = acc_type_of<x_t>;
    const int B = static_cast<int>(x.size(0));
    const int C = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int se_C = static_cast<int>(se_acc.size(0));
    const int64_t BC = static_cast<int64_t>(B) * C;

    const int n_tiles = ((W + TILE_W - 1) / TILE_W) * ((H + TILE_H - 1) / TILE_H);
    const dim3 grid(n_tiles, static_cast<unsigned int>(std::min<int64_t>(BC, 65535)));
    const dim3 block(TILE_W, TILE_H);
    const acc_t b_val = static_cast<acc_t>(beta_scalar);
    const float* b_ptr = get_beta_ptr(beta_t);

    const go_t* gd_ptr = (MODE != 1) ? grad_dil.data_ptr<go_t>() : nullptr;
    const go_t* ge_ptr = (MODE != 0) ? grad_ero.data_ptr<go_t>() : nullptr;
    const acc_t* ld_ptr = (MODE != 1) ? lse_dil.data_ptr<acc_t>() : nullptr;
    const acc_t* le_ptr = (MODE != 0) ? lse_ero.data_ptr<acc_t>() : nullptr;
    x_t* gx_ptr = need_gx ? grad_x.data_ptr<x_t>() : nullptr;
    acc_t* gse_ptr = need_gse ? grad_se.data_ptr<acc_t>() : nullptr;

    #define LAUNCH_GREY_BWD(K_CONST) \
        soft_grey2d_bwd_kernel<x_t, go_t, acc_t, MODE, K_CONST><<<grid, block, 0, stream>>>( \
            gd_ptr, ge_ptr, x.data_ptr<x_t>(), se_acc.data_ptr<acc_t>(), b_ptr, \
            ld_ptr, le_ptr, gx_ptr, gse_ptr, BC, C, se_C, H, W, b_val, need_gx, need_gse, neutral)

    switch (K) {
        case 1:  LAUNCH_GREY_BWD(1);  break;
        case 3:  LAUNCH_GREY_BWD(3);  break;
        case 5:  LAUNCH_GREY_BWD(5);  break;
        case 7:  LAUNCH_GREY_BWD(7);  break;
        case 11: LAUNCH_GREY_BWD(11); break;
        default: {
            const int pad = K / 2;
            const int n_planes = (MODE == 2) ? 4 : 2;
            const size_t smem = static_cast<size_t>(
                n_planes * (TILE_H + 2 * pad) * (TILE_W + 2 * pad + 1) + K * K) * sizeof(acc_t);
            if (smem > 48 * 1024) {
                cudaFuncSetAttribute(
                    soft_grey2d_bwd_generic_kernel<x_t, go_t, acc_t, MODE>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
            }
            soft_grey2d_bwd_generic_kernel<x_t, go_t, acc_t, MODE><<<grid, block, smem, stream>>>(
                gd_ptr, ge_ptr, x.data_ptr<x_t>(), se_acc.data_ptr<acc_t>(), b_ptr,
                ld_ptr, le_ptr, gx_ptr, gse_ptr, BC, C, se_C, H, W, K, b_val, need_gx, need_gse, neutral);
            break;
        }
    }
    #undef LAUNCH_GREY_BWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    bool neutral)
{
    const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool is_double = (x.scalar_type() == at::ScalarType::Double);
    const auto acc_dtype = is_double ? at::kDouble : at::kFloat;

    at::Tensor se_acc = se.to(acc_dtype).contiguous();
    at::Tensor grad_x  = need_gx ? at::empty_like(x) : at::empty({0}, x.options());
    at::Tensor grad_se = need_gse ? at::zeros_like(se_acc) : at::empty({0}, se_acc.options());

    const auto go_dtype = (mode != 1) ? grad_dil.scalar_type() : grad_ero.scalar_type();
    at::Tensor gd = (mode != 1 && grad_dil.scalar_type() != go_dtype) ? grad_dil.to(go_dtype).contiguous() : grad_dil;
    at::Tensor ge = (mode != 0 && grad_ero.scalar_type() != go_dtype) ? grad_ero.to(go_dtype).contiguous() : grad_ero;

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "soft_grey2d_bwd_cuda", ([&] {
            auto run_mode = [&](auto go_tag, const at::Tensor& gd_t, const at::Tensor& ge_t) {
                using g_t = decltype(go_tag);
                if (mode == 0) {
                    launch_soft_grey2d_bwd<scalar_t, g_t, 0>(
                        gd_t, ge_t, x, se_acc, beta_t, lse_dil, lse_ero, grad_x, grad_se,
                        static_cast<int>(k), beta_scalar, need_gx, need_gse, neutral, stream);
                } else if (mode == 1) {
                    launch_soft_grey2d_bwd<scalar_t, g_t, 1>(
                        gd_t, ge_t, x, se_acc, beta_t, lse_dil, lse_ero, grad_x, grad_se,
                        static_cast<int>(k), beta_scalar, need_gx, need_gse, neutral, stream);
                } else {
                    launch_soft_grey2d_bwd<scalar_t, g_t, 2>(
                        gd_t, ge_t, x, se_acc, beta_t, lse_dil, lse_ero, grad_x, grad_se,
                        static_cast<int>(k), beta_scalar, need_gx, need_gse, neutral, stream);
                }
            };
            if (go_dtype == at::kFloat && !std::is_same_v<scalar_t, float>) {
                run_mode(float{}, gd, ge);
            } else {
                at::Tensor gd_m = (mode != 1 && gd.scalar_type() != x.scalar_type()) ? gd.to(x.scalar_type()).contiguous() : gd;
                at::Tensor ge_m = (mode != 0 && ge.scalar_type() != x.scalar_type()) ? ge.to(x.scalar_type()).contiguous() : ge;
                run_mode(scalar_t{}, gd_m, ge_m);
            }
        }));

    if (need_gse && grad_se.scalar_type() != se.scalar_type()) {
        grad_se = grad_se.to(se.scalar_type());
    }
    return {grad_x, grad_se};
}

// -----------------------------------------------------------------------------
// StrictMorph2d host launchers (batch-chunked L2-bounded workspace + BF16/TF32 GEMMs)
// -----------------------------------------------------------------------------

constexpr int64_t STRICT_TARGET_CHUNK_BYTES = 32LL * 1024 * 1024;   // 32 MB per (M_chunk, IK) buffer

template <typename gemm_t, typename acc_t>
void run_strict_fwd_impl(
    const at::Tensor& x, const at::Tensor& w_acc,
    const at::Tensor& bd_acc, const at::Tensor& be_acc,
    const at::Tensor& keep_c, bool has_keep,
    const at::Tensor& beta_t, double beta_scalar,
    at::Tensor& out, at::Tensor& lse_dil, at::Tensor& lse_ero,
    int B, int C_in, int C_out, int H, int W, int K,
    at::ScalarType gemm_dtype, at::ScalarType acc_dtype,
    bool need_bwd, cudaStream_t stream)
{
    const int KK = K * K;
    const int IK = C_in * KK;
    const int64_t L = static_cast<int64_t>(H) * W;
    const float* b_ptr = get_beta_ptr(beta_t);
    const acc_t b_val = static_cast<acc_t>(beta_scalar);

    // Prepare EW once for all batch chunks
    at::Tensor ew_pos = at::empty({C_out, IK}, x.options().dtype(gemm_dtype));
    at::Tensor ew_neg = at::empty({C_out, IK}, x.options().dtype(gemm_dtype));
    at::Tensor wm_pos = at::empty({C_out}, x.options().dtype(acc_dtype));
    at::Tensor wm_neg = at::empty({C_out}, x.options().dtype(acc_dtype));

    const int w_grid = std::max(1, std::min((C_out + 7) / 8, 65535));
    const bool* keep_ptr = has_keep ? keep_c.data_ptr<bool>() : nullptr;
    strict_prep_w_kernel<gemm_t, acc_t><<<w_grid, 256, 0, stream>>>(
        w_acc.data_ptr<acc_t>(), keep_ptr, b_ptr,
        ew_pos.data_ptr<gemm_t>(), wm_pos.data_ptr<acc_t>(),
        ew_neg.data_ptr<gemm_t>(), wm_neg.data_ptr<acc_t>(),
        C_out, IK, KK, b_val);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor ew_pos_t = ew_pos.t();
    at::Tensor ew_neg_t = ew_neg.t();

    const int64_t bytes_per_b = L * static_cast<int64_t>(IK) * static_cast<int64_t>(sizeof(gemm_t));
    const int b_step = (bytes_per_b <= 0) ? B : static_cast<int>(
        std::max<int64_t>(1, std::min<int64_t>(B, STRICT_TARGET_CHUNK_BYTES / bytes_per_b)));
    const int64_t M_max = static_cast<int64_t>(b_step) * L;

    at::Tensor eu_pos_buf = at::empty({M_max, IK}, x.options().dtype(gemm_dtype));
    at::Tensor eu_neg_buf = at::empty({M_max, IK}, x.options().dtype(gemm_dtype));
    at::Tensor um_pos_buf = at::empty({M_max}, x.options().dtype(acc_dtype));
    at::Tensor um_neg_buf = at::empty({M_max}, x.options().dtype(acc_dtype));

    for (int b0 = 0; b0 < B; b0 += b_step) {
        const int B_cur = std::min(b_step, B - b0);
        const int64_t M_cur = static_cast<int64_t>(B_cur) * L;

        at::Tensor eu_p = eu_pos_buf.narrow(0, 0, M_cur);
        at::Tensor eu_n = eu_neg_buf.narrow(0, 0, M_cur);
        at::Tensor um_p = um_pos_buf.narrow(0, 0, M_cur);
        at::Tensor um_n = um_neg_buf.narrow(0, 0, M_cur);

        const int u_grid = static_cast<int>(std::min<int64_t>((M_cur + 7) / 8, 65535));
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "strict_prep_u_chunk", ([&] {
                const scalar_t* x_chunk = x.data_ptr<scalar_t>() + static_cast<int64_t>(b0) * C_in * L;
                if (K == 1) {
                    strict_prep_u_kernel<scalar_t, gemm_t, acc_t, true><<<u_grid, 256, 0, stream>>>(
                        x_chunk, b_ptr, eu_p.data_ptr<gemm_t>(), um_p.data_ptr<acc_t>(),
                        eu_n.data_ptr<gemm_t>(), um_n.data_ptr<acc_t>(), B_cur, C_in, H, W, 1, b_val);
                } else {
                    strict_prep_u_kernel<scalar_t, gemm_t, acc_t, false><<<u_grid, 256, 0, stream>>>(
                        x_chunk, b_ptr, eu_p.data_ptr<gemm_t>(), um_p.data_ptr<acc_t>(),
                        eu_n.data_ptr<gemm_t>(), um_n.data_ptr<acc_t>(), B_cur, C_in, H, W, K, b_val);
                }
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        at::Tensor p_pos = at::mm(eu_p, ew_pos_t);
        at::Tensor p_neg = at::mm(eu_n, ew_neg_t);

        const int64_t total_tiles = static_cast<int64_t>(B_cur) * ((L + 31) / 32) * ((C_out + 31) / 32);
        const int epi_grid = static_cast<int>(std::min<int64_t>(total_tiles, 65535));
        const dim3 epi_block(32, 8);
        const int64_t out_off = static_cast<int64_t>(b0) * C_out * L;

        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::ScalarType::Half, at::ScalarType::BFloat16, out.scalar_type(), "strict_epilogue_chunk", ([&] {
                strict_epilogue_fwd_kernel<gemm_t, scalar_t, acc_t><<<epi_grid, epi_block, 0, stream>>>(
                    p_pos.data_ptr<gemm_t>(), p_neg.data_ptr<gemm_t>(),
                    um_p.data_ptr<acc_t>(), wm_pos.data_ptr<acc_t>(),
                    um_n.data_ptr<acc_t>(), wm_neg.data_ptr<acc_t>(),
                    bd_acc.data_ptr<acc_t>(), be_acc.data_ptr<acc_t>(), b_ptr,
                    out.data_ptr<scalar_t>() + out_off,
                    need_bwd ? (lse_dil.data_ptr<acc_t>() + out_off) : nullptr,
                    need_bwd ? (lse_ero.data_ptr<acc_t>() + out_off) : nullptr,
                    B_cur, C_out, L, b_val, need_bwd);
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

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
    bool need_bwd)
{
    const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int B = static_cast<int>(x.size(0));
    const int C_in = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int C_out = static_cast<int>(weight.size(0));
    const int K = static_cast<int>(k);

    const bool is_double = (x.scalar_type() == at::ScalarType::Double);
    const auto acc_dtype = is_double ? at::kDouble : at::kFloat;
    const auto gemm_dtype = is_double ? at::kDouble : (bf16_gemm ? at::kBFloat16 : at::kFloat);
    const auto out_dtype = is_double ? at::kDouble : (out_fp32 ? at::kFloat : x.scalar_type());

    at::Tensor w_acc  = weight.to(acc_dtype).contiguous();
    at::Tensor bd_acc = b_dil.to(acc_dtype).contiguous();
    at::Tensor be_acc = b_ero.to(acc_dtype).contiguous();
    const bool has_keep = (prune_keep.defined() && prune_keep.numel() == C_in);
    at::Tensor keep_c = has_keep ? prune_keep.to(at::kBool).contiguous() : at::Tensor();

    at::Tensor out = at::empty({B, C_out, H, W}, x.options().dtype(out_dtype));
    at::Tensor lse_dil = need_bwd ? at::empty({B, C_out, H, W}, x.options().dtype(acc_dtype))
                                  : at::empty({0}, x.options().dtype(acc_dtype));
    at::Tensor lse_ero = need_bwd ? at::empty({B, C_out, H, W}, x.options().dtype(acc_dtype))
                                  : at::empty({0}, x.options().dtype(acc_dtype));

    if (is_double) {
        run_strict_fwd_impl<double, double>(
            x, w_acc, bd_acc, be_acc, keep_c, has_keep, beta_t, beta_scalar,
            out, lse_dil, lse_ero, B, C_in, C_out, H, W, K,
            gemm_dtype, acc_dtype, need_bwd, stream);
    } else if (bf16_gemm) {
        run_strict_fwd_impl<at::BFloat16, float>(
            x, w_acc, bd_acc, be_acc, keep_c, has_keep, beta_t, beta_scalar,
            out, lse_dil, lse_ero, B, C_in, C_out, H, W, K,
            gemm_dtype, acc_dtype, need_bwd, stream);
    } else {
        run_strict_fwd_impl<float, float>(
            x, w_acc, bd_acc, be_acc, keep_c, has_keep, beta_t, beta_scalar,
            out, lse_dil, lse_ero, B, C_in, C_out, H, W, K,
            gemm_dtype, acc_dtype, need_bwd, stream);
    }
    return {out, lse_dil, lse_ero};
}

template <typename gemm_t, typename acc_t>
void run_strict_bwd_impl(
    const at::Tensor& grad_out, const at::Tensor& x, const at::Tensor& w_acc,
    const at::Tensor& bd_acc, const at::Tensor& be_acc,
    const at::Tensor& keep_c, bool has_keep,
    const at::Tensor& beta_t, double beta_scalar,
    const at::Tensor& lse_dil, const at::Tensor& lse_ero,
    at::Tensor& grad_x, at::Tensor& grad_w,
    at::Tensor& grad_bd, at::Tensor& grad_be,
    int B, int C_in, int C_out, int H, int W, int K,
    at::ScalarType gemm_dtype, at::ScalarType acc_dtype,
    bool need_gx, bool need_gw, cudaStream_t stream)
{
    const int KK = K * K;
    const int IK = C_in * KK;
    const int64_t L = static_cast<int64_t>(H) * W;
    const float* b_ptr = get_beta_ptr(beta_t);
    const acc_t b_val = static_cast<acc_t>(beta_scalar);

    at::Tensor ew_pos = at::empty({C_out, IK}, x.options().dtype(gemm_dtype));
    at::Tensor ew_neg = at::empty({C_out, IK}, x.options().dtype(gemm_dtype));
    at::Tensor wm_pos = at::empty({C_out}, x.options().dtype(acc_dtype));
    at::Tensor wm_neg = at::empty({C_out}, x.options().dtype(acc_dtype));

    const int w_grid = std::max(1, std::min((C_out + 7) / 8, 65535));
    const bool* keep_ptr = has_keep ? keep_c.data_ptr<bool>() : nullptr;
    strict_prep_w_kernel<gemm_t, acc_t><<<w_grid, 256, 0, stream>>>(
        w_acc.data_ptr<acc_t>(), keep_ptr, b_ptr,
        ew_pos.data_ptr<gemm_t>(), wm_pos.data_ptr<acc_t>(),
        ew_neg.data_ptr<gemm_t>(), wm_neg.data_ptr<acc_t>(),
        C_out, IK, KK, b_val);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int64_t bytes_per_b = L * static_cast<int64_t>(IK) * static_cast<int64_t>(sizeof(gemm_t));
    const int b_step = (bytes_per_b <= 0) ? B : static_cast<int>(
        std::max<int64_t>(1, std::min<int64_t>(B, STRICT_TARGET_CHUNK_BYTES / bytes_per_b)));
    const int64_t M_max = static_cast<int64_t>(b_step) * L;

    at::Tensor eu_pos_buf = at::empty({M_max, IK}, x.options().dtype(gemm_dtype));
    at::Tensor eu_neg_buf = at::empty({M_max, IK}, x.options().dtype(gemm_dtype));
    at::Tensor um_pos_buf = at::empty({M_max}, x.options().dtype(acc_dtype));
    at::Tensor um_neg_buf = at::empty({M_max}, x.options().dtype(acc_dtype));
    at::Tensor d_pos_buf  = at::empty({M_max, C_out}, x.options().dtype(gemm_dtype));
    at::Tensor d_neg_buf  = at::empty({M_max, C_out}, x.options().dtype(gemm_dtype));

    at::Tensor g_ew_pos_acc = need_gw ? at::zeros({C_out, IK}, x.options().dtype(acc_dtype)) : at::Tensor();
    at::Tensor g_ew_neg_acc = need_gw ? at::zeros({C_out, IK}, x.options().dtype(acc_dtype)) : at::Tensor();

    // Entries the forward clamped to P = 1e-30 (see strict_prep_grad_kernel) need the reference's arg-max
    // routing. Only the U/W gradients are affected (the bias gradients never depend on P).
    const bool clamp_fix = need_gx || need_gw;
    at::Tensor clamp_col_pos = at::zeros({C_out}, x.options().dtype(acc_dtype));
    at::Tensor clamp_col_neg = at::zeros({C_out}, x.options().dtype(acc_dtype));
    at::Tensor clamp_row_pos_buf = clamp_fix ? at::empty({M_max}, x.options().dtype(acc_dtype)) : at::Tensor();
    at::Tensor clamp_row_neg_buf = clamp_fix ? at::empty({M_max}, x.options().dtype(acc_dtype)) : at::Tensor();

    for (int b0 = 0; b0 < B; b0 += b_step) {
        const int B_cur = std::min(b_step, B - b0);
        const int64_t M_cur = static_cast<int64_t>(B_cur) * L;

        at::Tensor eu_p = eu_pos_buf.narrow(0, 0, M_cur);
        at::Tensor eu_n = eu_neg_buf.narrow(0, 0, M_cur);
        at::Tensor um_p = um_pos_buf.narrow(0, 0, M_cur);
        at::Tensor um_n = um_neg_buf.narrow(0, 0, M_cur);
        at::Tensor d_p  = d_pos_buf.narrow(0, 0, M_cur);
        at::Tensor d_n  = d_neg_buf.narrow(0, 0, M_cur);
        at::Tensor row_p = clamp_fix ? clamp_row_pos_buf.narrow(0, 0, M_cur) : at::Tensor();
        at::Tensor row_n = clamp_fix ? clamp_row_neg_buf.narrow(0, 0, M_cur) : at::Tensor();

        const int u_grid = static_cast<int>(std::min<int64_t>((M_cur + 7) / 8, 65535));
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "strict_bwd_prep_u_chunk", ([&] {
                const scalar_t* x_chunk = x.data_ptr<scalar_t>() + static_cast<int64_t>(b0) * C_in * L;
                if (K == 1) {
                    strict_prep_u_kernel<scalar_t, gemm_t, acc_t, true><<<u_grid, 256, 0, stream>>>(
                        x_chunk, b_ptr, eu_p.data_ptr<gemm_t>(), um_p.data_ptr<acc_t>(),
                        eu_n.data_ptr<gemm_t>(), um_n.data_ptr<acc_t>(), B_cur, C_in, H, W, 1, b_val);
                } else {
                    strict_prep_u_kernel<scalar_t, gemm_t, acc_t, false><<<u_grid, 256, 0, stream>>>(
                        x_chunk, b_ptr, eu_p.data_ptr<gemm_t>(), um_p.data_ptr<acc_t>(),
                        eu_n.data_ptr<gemm_t>(), um_n.data_ptr<acc_t>(), B_cur, C_in, H, W, K, b_val);
                }
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // Recompute the forward GEMMs with the very same call as run_strict_fwd_impl (same P) to find the
        // entries the forward clamped.
        at::Tensor p_pos, p_neg;
        if (clamp_fix) {
            p_pos = at::mm(eu_p, ew_pos.t());
            p_neg = at::mm(eu_n, ew_neg.t());
            row_p.zero_();
            row_n.zero_();
        }

        const int64_t total_tiles = static_cast<int64_t>(B_cur) * ((L + 31) / 32) * ((C_out + 31) / 32);
        const int pg_grid = static_cast<int>(std::min<int64_t>(total_tiles, 65535));
        const dim3 pg_block(32, 8);
        const int64_t out_off = static_cast<int64_t>(b0) * C_out * L;

        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::ScalarType::Half, at::ScalarType::BFloat16, grad_out.scalar_type(), "strict_prep_grad_chunk", ([&] {
                strict_prep_grad_kernel<scalar_t, gemm_t, acc_t><<<pg_grid, pg_block, 0, stream>>>(
                    grad_out.data_ptr<scalar_t>() + out_off,
                    lse_dil.data_ptr<acc_t>() + out_off,
                    lse_ero.data_ptr<acc_t>() + out_off,
                    um_p.data_ptr<acc_t>(), wm_pos.data_ptr<acc_t>(),
                    um_n.data_ptr<acc_t>(), wm_neg.data_ptr<acc_t>(),
                    bd_acc.data_ptr<acc_t>(), be_acc.data_ptr<acc_t>(), b_ptr,
                    clamp_fix ? p_pos.data_ptr<gemm_t>() : nullptr,
                    clamp_fix ? p_neg.data_ptr<gemm_t>() : nullptr,
                    d_p.data_ptr<gemm_t>(), d_n.data_ptr<gemm_t>(),
                    grad_bd.data_ptr<acc_t>(), grad_be.data_ptr<acc_t>(),
                    clamp_fix ? row_p.data_ptr<acc_t>() : nullptr,
                    clamp_fix ? row_n.data_ptr<acc_t>() : nullptr,
                    clamp_col_pos.data_ptr<acc_t>(), clamp_col_neg.data_ptr<acc_t>(),
                    B_cur, C_out, L, b_val);
            }));
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (need_gw) {
            if constexpr (std::is_same_v<gemm_t, acc_t>) {
                g_ew_pos_acc.addmm_(d_p.t(), eu_p);
                g_ew_neg_acc.addmm_(d_n.t(), eu_n);
            } else {
                g_ew_pos_acc.add_(at::mm(d_p.t(), eu_p).to(acc_dtype));
                g_ew_neg_acc.add_(at::mm(d_n.t(), eu_n).to(acc_dtype));
            }
        }

        if (need_gx) {
            at::Tensor g_eu_pos = at::mm(d_p, ew_pos);
            at::Tensor g_eu_neg = at::mm(d_n, ew_neg);
            const int64_t gx_off = static_cast<int64_t>(b0) * C_in * L;
            AT_DISPATCH_FLOATING_TYPES_AND2(
                at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "strict_bwd_u_chunk", ([&] {
                    scalar_t* gx_chunk = grad_x.data_ptr<scalar_t>() + gx_off;
                    if (clamp_fix) {   // arg-max routing of the clamped entries, before g_eu is consumed
                        const scalar_t* x_chunk = x.data_ptr<scalar_t>() + gx_off;
                        if (K == 1) {
                            strict_clamp_route_u_kernel<scalar_t, gemm_t, acc_t, true><<<u_grid, 256, 0, stream>>>(
                                x_chunk, b_ptr, um_p.data_ptr<acc_t>(), um_n.data_ptr<acc_t>(),
                                row_p.data_ptr<acc_t>(), row_n.data_ptr<acc_t>(),
                                g_eu_pos.data_ptr<gemm_t>(), g_eu_neg.data_ptr<gemm_t>(),
                                B_cur, C_in, H, W, 1, b_val);
                        } else {
                            strict_clamp_route_u_kernel<scalar_t, gemm_t, acc_t, false><<<u_grid, 256, 0, stream>>>(
                                x_chunk, b_ptr, um_p.data_ptr<acc_t>(), um_n.data_ptr<acc_t>(),
                                row_p.data_ptr<acc_t>(), row_n.data_ptr<acc_t>(),
                                g_eu_pos.data_ptr<gemm_t>(), g_eu_neg.data_ptr<gemm_t>(),
                                B_cur, C_in, H, W, K, b_val);
                        }
                        C10_CUDA_KERNEL_LAUNCH_CHECK();
                    }
                    if (K == 1) {
                        const int64_t t_k1 = static_cast<int64_t>(B_cur) * ((L + 31) / 32) * ((C_in + 31) / 32);
                        const int g_k1 = static_cast<int>(std::min<int64_t>(t_k1, 65535));
                        strict_bwd_u_k1_kernel<scalar_t, gemm_t, acc_t><<<g_k1, dim3(32, 8), 0, stream>>>(
                            g_eu_pos.data_ptr<gemm_t>(), eu_p.data_ptr<gemm_t>(),
                            g_eu_neg.data_ptr<gemm_t>(), eu_n.data_ptr<gemm_t>(),
                            gx_chunk, B_cur, C_in, L);
                    } else {
                        const int64_t tot = static_cast<int64_t>(B_cur) * C_in * L;
                        const int g_col = static_cast<int>(std::min<int64_t>((tot + 255) / 256, 65535));
                        strict_bwd_u_col2im_kernel<scalar_t, gemm_t, acc_t><<<g_col, 256, 0, stream>>>(
                            g_eu_pos.data_ptr<gemm_t>(), eu_p.data_ptr<gemm_t>(),
                            g_eu_neg.data_ptr<gemm_t>(), eu_n.data_ptr<gemm_t>(),
                            gx_chunk, B_cur, C_in, H, W, K);
                    }
                }));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    if (need_gw) {
        strict_clamp_route_w_kernel<acc_t><<<w_grid, 256, 0, stream>>>(
            w_acc.data_ptr<acc_t>(), keep_ptr, b_ptr,
            wm_pos.data_ptr<acc_t>(), wm_neg.data_ptr<acc_t>(),
            clamp_col_pos.data_ptr<acc_t>(), clamp_col_neg.data_ptr<acc_t>(),
            g_ew_pos_acc.data_ptr<acc_t>(), g_ew_neg_acc.data_ptr<acc_t>(),
            C_out, IK, KK, b_val);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const int64_t tot_w = static_cast<int64_t>(C_out) * IK;
        const int gw_grid = static_cast<int>(std::min<int64_t>((tot_w + 255) / 256, 65535));
        strict_bwd_w_kernel<gemm_t, acc_t><<<gw_grid, 256, 0, stream>>>(
            g_ew_pos_acc.data_ptr<acc_t>(), ew_pos.data_ptr<gemm_t>(),
            g_ew_neg_acc.data_ptr<acc_t>(), ew_neg.data_ptr<gemm_t>(),
            grad_w.data_ptr<acc_t>(), tot_w);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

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
    bool need_gw)
{
    const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int B = static_cast<int>(x.size(0));
    const int C_in = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int C_out = static_cast<int>(weight.size(0));
    const int K = static_cast<int>(k);

    const bool is_double = (x.scalar_type() == at::ScalarType::Double);
    const auto acc_dtype = is_double ? at::kDouble : at::kFloat;
    const auto gemm_dtype = is_double ? at::kDouble : (bf16_gemm ? at::kBFloat16 : at::kFloat);

    at::Tensor w_acc  = weight.to(acc_dtype).contiguous();
    at::Tensor bd_acc = b_dil.to(acc_dtype).contiguous();
    at::Tensor be_acc = b_ero.to(acc_dtype).contiguous();
    const bool has_keep = (prune_keep.defined() && prune_keep.numel() == C_in);
    at::Tensor keep_c = has_keep ? prune_keep.to(at::kBool).contiguous() : at::Tensor();

    at::Tensor grad_x  = need_gx ? at::empty_like(x) : at::empty({0}, x.options());
    at::Tensor grad_w  = need_gw ? at::empty_like(w_acc) : at::empty({0}, w_acc.options());
    at::Tensor grad_bd = at::zeros_like(bd_acc);
    at::Tensor grad_be = at::zeros_like(be_acc);

    if (is_double) {
        run_strict_bwd_impl<double, double>(
            grad_out, x, w_acc, bd_acc, be_acc, keep_c, has_keep, beta_t, beta_scalar,
            lse_dil, lse_ero, grad_x, grad_w, grad_bd, grad_be,
            B, C_in, C_out, H, W, K, gemm_dtype, acc_dtype, need_gx, need_gw, stream);
    } else if (bf16_gemm) {
        run_strict_bwd_impl<at::BFloat16, float>(
            grad_out, x, w_acc, bd_acc, be_acc, keep_c, has_keep, beta_t, beta_scalar,
            lse_dil, lse_ero, grad_x, grad_w, grad_bd, grad_be,
            B, C_in, C_out, H, W, K, gemm_dtype, acc_dtype, need_gx, need_gw, stream);
    } else {
        run_strict_bwd_impl<float, float>(
            grad_out, x, w_acc, bd_acc, be_acc, keep_c, has_keep, beta_t, beta_scalar,
            lse_dil, lse_ero, grad_x, grad_w, grad_bd, grad_be,
            B, C_in, C_out, H, W, K, gemm_dtype, acc_dtype, need_gx, need_gw, stream);
    }

    if (need_gw && grad_w.scalar_type() != weight.scalar_type()) grad_w = grad_w.to(weight.scalar_type());
    if (grad_bd.scalar_type() != b_dil.scalar_type()) grad_bd = grad_bd.to(b_dil.scalar_type());
    if (grad_be.scalar_type() != b_ero.scalar_type()) grad_be = grad_be.to(b_ero.scalar_type());
    return {grad_x, grad_w, grad_bd, grad_be};
}

// -----------------------------------------------------------------------------
// Calibration host launchers
// -----------------------------------------------------------------------------

at::Tensor soft_morph2d_winner_rates_cuda(
    const at::Tensor& x,
    const at::Tensor& se,
    int64_t k)
{
    const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int B = static_cast<int>(x.size(0));
    const int C = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int K = static_cast<int>(k);
    const int pad = K / 2;
    const int64_t BC = static_cast<int64_t>(B) * C;

    const bool is_double = (x.scalar_type() == at::ScalarType::Double);
    const auto acc_dtype = is_double ? at::kDouble : at::kFloat;
    at::Tensor se_acc = se.to(acc_dtype).contiguous();
    at::Tensor counts = at::zeros({C}, x.options().dtype(at::kFloat));

    const int n_tiles = ((W + TILE_W - 1) / TILE_W) * ((H + TILE_H - 1) / TILE_H);
    const dim3 grid(n_tiles, static_cast<unsigned int>(std::min<int64_t>(BC, 65535)));
    const dim3 block(TILE_W, TILE_H);

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "soft_morph2d_winner_rates_cuda", ([&] {
            using acc_t = acc_type_of<scalar_t>;
            const size_t smem = static_cast<size_t>(
                (TILE_H + 2 * pad) * (TILE_W + 2 * pad + 1) + K * K) * sizeof(acc_t);
            if (smem > 48 * 1024) {
                cudaFuncSetAttribute(
                    soft_morph2d_winner_rates_kernel<scalar_t, acc_t>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
            }
            soft_morph2d_winner_rates_kernel<scalar_t, acc_t><<<grid, block, smem, stream>>>(
                x.data_ptr<scalar_t>(), se_acc.data_ptr<acc_t>(), counts.data_ptr<float>(),
                BC, C, H, W, K);
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return counts / static_cast<double>(static_cast<int64_t>(B) * H * W);
}

std::vector<at::Tensor> mpm1x1_routing_counts_cuda(
    const at::Tensor& sel,
    const at::Tensor& W)
{
    const at::cuda::OptionalCUDAGuard device_guard(device_of(sel));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t P = sel.size(0);
    const int C_in = static_cast<int>(sel.size(1));
    const int C_out = static_cast<int>(W.size(0));

    at::Tensor rmax = at::zeros({C_in, C_out}, sel.options().dtype(at::kFloat));
    at::Tensor rmin = at::zeros({C_in, C_out}, sel.options().dtype(at::kFloat));
    if (P == 0) return {rmax, rmin};

    const int64_t total_tiles = ((P + 15) / 16) * ((C_out + 15) / 16);
    const int grid = static_cast<int>(std::min<int64_t>(total_tiles, 65535));
    const dim3 block(16, 16);

    at::Tensor w_match = (W.scalar_type() == sel.scalar_type()) ? W.contiguous() : W.to(sel.scalar_type()).contiguous();
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, sel.scalar_type(), "mpm1x1_routing_counts_cuda", ([&] {
            mpm1x1_routing_counts_kernel<scalar_t><<<grid, block, 0, stream>>>(
                sel.data_ptr<scalar_t>(), w_match.data_ptr<scalar_t>(),
                rmax.data_ptr<float>(), rmin.data_ptr<float>(),
                P, C_in, C_out);
        }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {rmax, rmin};
}

} // namespace morph_cuda
