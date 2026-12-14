"""MUSA C++ + muBLAS fused inference pipeline for LearnedOptimizer(width=96, depth=1).

Replaces Triton register-heavy matrix-multiply loops with muBLAS FP16 TensorCore GEMMs
(`torch.mm(..., out=...)`) paired with lightweight 384-thread (3x128-lane MUSA warps = 4x96 channels)
MUSA C++ kernels for two-stage RMS reduction, soft-clipped input encoding, LayerNorm, CSR neighbor
gather, vectorized GELU, zero-atomic deterministic two-level global mean pooling, and heads.

All buffers and stream launches execute on `torch.musa.current_stream().musa_stream`, making the
entire pipeline capturable inside `torch.musa.MUSAGraph` and Warp conditional graph loops.
"""
import hashlib
import importlib.util
import os
from pathlib import Path

import torch

from ..state import History
from .fused import WIDTH, _pack_bias, _pack_weight

_EXT_CACHE = None

_CPP_SRC = r"""
#include <torch/extension.h>

void musa_gnn_stage1_encode(
    torch::Tensor gradient,
    torch::Tensor last_grad,
    torch::Tensor last_upd,
    torch::Tensor log_scale,
    torch::Tensor pinned_u8,
    torch::Tensor raw_out,
    torch::Tensor stat_buf,
    torch::Tensor inv_scales_buf,
    torch::Tensor w1,
    torch::Tensor b1,
    torch::Tensor xa_out,
    int64_t n_verts,
    int64_t padded,
    int64_t parts,
    int64_t stream_ptr);

void musa_gnn_stage2_ln1_nbrmean(
    torch::Tensor mm96,
    torch::Tensor b2,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor row_ptr,
    torch::Tensor neighbors,
    torch::Tensor inv_degree,
    torch::Tensor h0_out,
    torch::Tensor v_buf,
    torch::Tensor mean_out,
    int64_t n_verts,
    int64_t padded,
    double eps,
    int64_t stream_ptr);

void musa_gnn_stage3_res_ln2(
    torch::Tensor mm96,
    torch::Tensor bp,
    torch::Tensor h0_inout,
    torch::Tensor x2_out,
    int64_t n_verts,
    int64_t padded,
    double eps,
    int64_t stream_ptr);

void musa_gnn_stage4_bias_gelu(
    torch::Tensor mm384_inout,
    torch::Tensor b3,
    int64_t n_verts,
    int64_t padded,
    int64_t stream_ptr);

void musa_gnn_stage5_out_ln_pool(
    torch::Tensor mm96,
    torch::Tensor b4,
    torch::Tensor h0,
    torch::Tensor x2_out,
    torch::Tensor partial_pool,
    torch::Tensor pool32,
    int64_t n_verts,
    int64_t padded,
    double eps,
    int64_t stream_ptr);

void musa_gnn_stage6_heads_finish(
    torch::Tensor pool32,
    torch::Tensor mm96,
    torch::Tensor bd1,
    torch::Tensor d2,
    torch::Tensor bd2,
    torch::Tensor log_scale_in,
    torch::Tensor s1,
    torch::Tensor bs1,
    torch::Tensor s2,
    torch::Tensor bs2,
    torch::Tensor exp_scale_buf,
    torch::Tensor log_scale_out,
    torch::Tensor update_out,
    int64_t n_verts,
    int64_t stream_ptr);
"""

_MUSA_SRC = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kWidth = 96;
constexpr int kRowsPerCta = 4;
constexpr int kThreads384 = kWidth * kRowsPerCta;  // 384 = 3 * 128 (MUSA warpSize) = 4 * 96 = 12 * 32
constexpr float kTiny = 1.1754943508222875e-38f;
constexpr float kInvSqrt2 = 0.7071067811865476f;
constexpr float kMinLogScale = -20.0f;

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

// Stage 1A: Mask pinned gradients -> raw and compute partial peak/sum_sq/free_count per block.
__global__ void reduce_rms_kernel(
    const float* __restrict__ grad,
    const uint8_t* __restrict__ pinned,
    float* __restrict__ raw,
    float* __restrict__ stat,
    int n_verts,
    int parts)
{
    __shared__ float s_peak[256];
    __shared__ float s_sq[256];
    __shared__ float s_free[256];

    const int tid = threadIdx.x;
    const int pid = blockIdx.x;

    float local_peak = 0.0f;
    float local_free = 0.0f;
    const int stride = gridDim.x * 256;

    for (int i = pid * 256 + tid; i < n_verts; i += stride) {
        const bool is_free = (pinned[i] == 0);
        const float gx = is_free ? grad[i * 3 + 0] : 0.0f;
        const float gy = is_free ? grad[i * 3 + 1] : 0.0f;
        const float gz = is_free ? grad[i * 3 + 2] : 0.0f;
        raw[i * 3 + 0] = gx;
        raw[i * 3 + 1] = gy;
        raw[i * 3 + 2] = gz;
        const float m = fmaxf(fabsf(gx), fmaxf(fabsf(gy), fabsf(gz)));
        local_peak = fmaxf(local_peak, m);
        if (is_free) {
            local_free += 1.0f;
        }
    }

    s_peak[tid] = local_peak;
    s_free[tid] = local_free;
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_peak[tid] = fmaxf(s_peak[tid], s_peak[tid + offset]);
            s_free[tid] += s_free[tid + offset];
        }
        __syncthreads();
    }

    const float b_peak = s_peak[0];
    const float inv_peak = (b_peak > 0.0f) ? (1.0f / b_peak) : 1.0f;
    float local_sq = 0.0f;

    for (int i = pid * 256 + tid; i < n_verts; i += stride) {
        const float rx = raw[i * 3 + 0] * inv_peak;
        const float ry = raw[i * 3 + 1] * inv_peak;
        const float rz = raw[i * 3 + 2] * inv_peak;
        local_sq += rx * rx + ry * ry + rz * rz;
    }

    s_sq[tid] = local_sq;
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sq[tid] += s_sq[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        stat[pid] = b_peak;
        stat[parts + pid] = s_sq[0];
        stat[2 * parts + pid] = s_free[0];
    }
}

// Stage 1B: 1-CTA finalizer reducing stat[0..3*parts-1] once -> inv_scales[4] = {1/rms, 1/step0, 1/step1, 1/step2}.
__global__ void finalize_rms_kernel(
    const float* __restrict__ stat,
    const float* __restrict__ log_scale,
    float* __restrict__ inv_scales,
    int parts)
{
    __shared__ float s_p[256];
    __shared__ float s_sq[256];
    __shared__ float s_fr[256];

    const int tid = threadIdx.x;
    s_p[tid] = (tid < parts) ? stat[tid] : 0.0f;
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_p[tid] = fmaxf(s_p[tid], s_p[tid + offset]);
        }
        __syncthreads();
    }

    const float global_peak = s_p[0];
    if (tid < parts) {
        const float ratio = (global_peak > 0.0f) ? (stat[tid] / global_peak) : 0.0f;
        s_sq[tid] = stat[parts + tid] * ratio * ratio;
        s_fr[tid] = stat[2 * parts + tid];
    } else {
        s_sq[tid] = 0.0f;
        s_fr[tid] = 0.0f;
    }
    __syncthreads();

    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sq[tid] += s_sq[tid + offset];
            s_fr[tid] += s_fr[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float mean_sq = s_sq[0] / fmaxf(3.0f * s_fr[0], 1.0f);
        const float rms = fmaxf(global_peak * sqrtf(fmaxf(mean_sq, kTiny)), kTiny);
        inv_scales[0] = 1.0f / rms;
    }
    if (tid < 3) {
        inv_scales[1 + tid] = 1.0f / fmaxf(expf(log_scale[tid]), kTiny);
    }
}

// Stage 1C: Soft-clip 9 features, run 9->96 linear + SiLU -> xa_fp16 (padded, 96).
__global__ void encode0_kernel(
    const float* __restrict__ raw,
    const float* __restrict__ last_grad,
    const float* __restrict__ last_upd,
    const uint8_t* __restrict__ pinned,
    const float* __restrict__ inv_scales,
    const float* __restrict__ w1,
    const float* __restrict__ b1,
    __half* __restrict__ xa_out,
    int n_verts)
{
    __shared__ float s_w1[9][kWidth];
    __shared__ float s_b1[kWidth];
    __shared__ float s_feat[kRowsPerCta][9];
    __shared__ float s_scales[4];

    const int tid = threadIdx.x;
    for (int idx = tid; idx < 9 * kWidth; idx += kThreads384) {
        s_w1[idx / kWidth][idx % kWidth] = w1[idx];
    }
    if (tid < kWidth) {
        s_b1[tid] = b1[tid];
    }
    if (tid < 4) {
        s_scales[tid] = inv_scales[tid];
    }
    __syncthreads();

    const int r = tid / kWidth;
    const int c = tid % kWidth;
    const int v = blockIdx.x * kRowsPerCta + r;

    if (v < n_verts && c < 9) {
        const bool is_pin = (pinned[v] != 0);
        float val = 0.0f;
        if (c < 3) {
            val = raw[v * 3 + c] * s_scales[0];
        } else if (c < 6) {
            val = is_pin ? 0.0f : (last_grad[v * 3 + (c - 3)] * s_scales[0]);
        } else {
            val = is_pin ? 0.0f : (last_upd[v * 3 + (c - 6)] * s_scales[1 + (c - 6)]);
        }
        const float clipped = 10.0f * tanhf(val * 0.1f);
        s_feat[r][c] = __half2float(__float2half(clipped));
    }
    __syncthreads();

    if (v < n_verts) {
        float acc = s_b1[c];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            acc += s_feat[r][k] * s_w1[k][c];
        }
        xa_out[v * kWidth + c] = __float2half(silu_f(acc));
    } else {
        xa_out[v * kWidth + c] = __float2half(0.0f);
    }
}

__device__ __forceinline__ float layernorm_row96(
    float x,
    int r,
    int c,
    float eps,
    float s_red[kRowsPerCta][kWidth],
    float s_mean[kRowsPerCta],
    float s_inv_std[kRowsPerCta])
{
    s_red[r][c] = x;
    __syncthreads();
    if (c < 32) {
        s_red[r][c] += s_red[r][c + 32] + s_red[r][c + 64];
    }
    __syncthreads();
    if (c < 8) {
        s_red[r][c] += s_red[r][c + 8] + s_red[r][c + 16] + s_red[r][c + 24];
    }
    __syncthreads();
    if (c == 0) {
        const float sum = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3]
                        + s_red[r][4] + s_red[r][5] + s_red[r][6] + s_red[r][7];
        s_mean[r] = sum * (1.0f / 96.0f);
    }
    __syncthreads();

    const float d = x - s_mean[r];
    s_red[r][c] = d * d;
    __syncthreads();
    if (c < 32) {
        s_red[r][c] += s_red[r][c + 32] + s_red[r][c + 64];
    }
    __syncthreads();
    if (c < 8) {
        s_red[r][c] += s_red[r][c + 8] + s_red[r][c + 16] + s_red[r][c + 24];
    }
    __syncthreads();
    if (c == 0) {
        const float sq = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3]
                       + s_red[r][4] + s_red[r][5] + s_red[r][6] + s_red[r][7];
        s_inv_std[r] = rsqrtf(sq * (1.0f / 96.0f) + eps);
    }
    __syncthreads();
    return d * s_inv_std[r];
}

// Stage 2A: h0 = float(mm96) + b2; v_fp16 = half(LayerNorm(h0) * gamma + beta).
__global__ void ln1_kernel(
    const __half* __restrict__ mm96,
    const float* __restrict__ b2,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ h0_out,
    __half* __restrict__ v_out,
    int n_verts,
    float eps)
{
    __shared__ float s_red[kRowsPerCta][kWidth];
    __shared__ float s_mean[kRowsPerCta];
    __shared__ float s_inv_std[kRowsPerCta];

    const int tid = threadIdx.x;
    const int r = tid / kWidth;
    const int c = tid % kWidth;
    const int v = blockIdx.x * kRowsPerCta + r;
    const int idx = v * kWidth + c;

    const float h = (v < n_verts) ? (__half2float(mm96[idx]) + b2[c]) : 0.0f;
    const float normed = layernorm_row96(h, r, c, eps, s_red, s_mean, s_inv_std);

    if (v < n_verts) {
        h0_out[idx] = __half2float(__float2half(h));
        v_out[idx] = __float2half(normed * gamma[c] + beta[c]);
    } else {
        h0_out[idx] = 0.0f;
        v_out[idx] = __float2half(0.0f);
    }
}

// Stage 2B: Coalesced CSR neighbor mean gather over 96 channels per vertex.
__global__ void nbrmean_csr_kernel(
    const __half* __restrict__ v_buf,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ neighbors,
    const float* __restrict__ inv_degree,
    __half* __restrict__ mean_out,
    int n_verts)
{
    const int tid = threadIdx.x;
    const int r = tid / kWidth;
    const int c = tid % kWidth;
    const int v = blockIdx.x * kRowsPerCta + r;
    const int out_idx = v * kWidth + c;

    if (v < n_verts) {
        const int start = row_ptr[v];
        const int end = row_ptr[v + 1];
        float acc = 0.0f;
        for (int e = start; e < end; ++e) {
            const int nbr = neighbors[e];
            acc += __half2float(v_buf[nbr * kWidth + c]);
        }
        mean_out[out_idx] = __float2half(acc * inv_degree[v]);
    } else {
        mean_out[out_idx] = __float2half(0.0f);
    }
}

// Stage 3: h0 += float(mm96) + bp; x2_fp16 = half(unscaled LayerNorm(h0)).
__global__ void res_ln2_kernel(
    const __half* __restrict__ mm96,
    const float* __restrict__ bp,
    float* __restrict__ h0_inout,
    __half* __restrict__ x2_out,
    int n_verts,
    float eps)
{
    __shared__ float s_red[kRowsPerCta][kWidth];
    __shared__ float s_mean[kRowsPerCta];
    __shared__ float s_inv_std[kRowsPerCta];

    const int tid = threadIdx.x;
    const int r = tid / kWidth;
    const int c = tid % kWidth;
    const int v = blockIdx.x * kRowsPerCta + r;
    const int idx = v * kWidth + c;

    const float res = (v < n_verts) ? (h0_inout[idx] + __half2float(mm96[idx]) + bp[c]) : 0.0f;
    const float normed = layernorm_row96(res, r, c, eps, s_red, s_mean, s_inv_std);

    if (v < n_verts) {
        h0_inout[idx] = res;
        x2_out[idx] = __float2half(normed);
    } else {
        h0_inout[idx] = 0.0f;
        x2_out[idx] = __float2half(0.0f);
    }
}

// Stage 4: In-place bias + exact erf GELU on 4 rows per CTA (4 * 384 halfs = 768 half2s).
__global__ void bias_gelu4_kernel(
    __half2* __restrict__ mm384_h2,
    const float2* __restrict__ b3_f2,
    int n_verts)
{
    __shared__ float2 s_b3[192];
    const int tid = threadIdx.x;
    if (tid < 192) {
        s_b3[tid] = b3_f2[tid];
    }
    __syncthreads();

    const int base_v = blockIdx.x * kRowsPerCta;
    // 384 threads process 4 * 192 = 768 half2 elements in 2 coalesced passes of 384 half2s.
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int local_h2 = pass * 384 + tid;
        const int v = base_v + (local_h2 / 192);
        const int c2 = local_h2 % 192;
        const int g_idx = v * 192 + c2;
        if (v < n_verts) {
            const __half2 h2 = mm384_h2[g_idx];
            const float2 b = s_b3[c2];
            const float x0 = __half2float(__low2half(h2)) + b.x;
            const float x1 = __half2float(__high2half(h2)) + b.y;
            const float g0 = 0.5f * x0 * (1.0f + erff(x0 * kInvSqrt2));
            const float g1 = 0.5f * x1 * (1.0f + erff(x1 * kInvSqrt2));
            mm384_h2[g_idx] = __halves2half2(__float2half(g0), __float2half(g1));
        }
    }
}

// Stage 5: r = h0 + float(mm96) + b4; unscaled out_norm -> x2_fp16 + ZERO-ATOMIC per-CTA partial sum!
__global__ void out_ln_pool_kernel(
    const __half* __restrict__ mm96,
    const float* __restrict__ b4,
    const float* __restrict__ h0,
    __half* __restrict__ x2_out,
    float* __restrict__ partial_pool,
    int n_verts,
    float eps)
{
    __shared__ float s_red[kRowsPerCta][kWidth];
    __shared__ float s_mean[kRowsPerCta];
    __shared__ float s_inv_std[kRowsPerCta];

    const int tid = threadIdx.x;
    const int r = tid / kWidth;
    const int c = tid % kWidth;
    const int v = blockIdx.x * kRowsPerCta + r;
    const int idx = v * kWidth + c;

    const float res = (v < n_verts) ? (h0[idx] + __half2float(mm96[idx]) + b4[c]) : 0.0f;
    const float normed = layernorm_row96(res, r, c, eps, s_red, s_mean, s_inv_std);

    const float valid_norm = (v < n_verts) ? normed : 0.0f;
    x2_out[idx] = __float2half(valid_norm);

    s_red[r][c] = valid_norm;
    __syncthreads();

    if (r == 0) {
        partial_pool[blockIdx.x * kWidth + c] = s_red[0][c] + s_red[1][c] + s_red[2][c] + s_red[3][c];
    }
}

// Stage 5B: Parallel 32-CTA FP32 deterministic reduction from partial_pool (num_ctas, 96) -> pool32 (32, 96).
__global__ void reduce_pool32_kernel(
    const float* __restrict__ partial_pool,
    float* __restrict__ pool32,
    int num_ctas)
{
    const int bid = blockIdx.x;
    const int c = threadIdx.x;
    float sum = 0.0f;
    for (int b = bid; b < num_ctas; b += 32) {
        sum += partial_pool[b * kWidth + c];
    }
    pool32[bid * kWidth + c] = sum;
}

// Stage 6A: Finalize pool32 (32, 96) + global scale controller (1 CTA of 96 threads).
__global__ void scale_head_kernel(
    const float* __restrict__ pool32,
    const float* __restrict__ ls_in,
    const float* __restrict__ s1,
    const float* __restrict__ bs1,
    const float* __restrict__ s2,
    const float* __restrict__ bs2,
    float* __restrict__ ls_out,
    float* __restrict__ exp_scale_out,
    int n_verts)
{
    __shared__ float s_pool[kWidth];
    __shared__ float s_y[kWidth];

    const int j = threadIdx.x;
    float sum = 0.0f;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        sum += pool32[b * kWidth + j];
    }
    s_pool[j] = sum / static_cast<float>(n_verts);
    __syncthreads();

    float acc = bs1[j];
    #pragma unroll 8
    for (int k = 0; k < kWidth; ++k) {
        acc += s_pool[k] * s1[k * kWidth + j];
    }
    s_y[j] = silu_f(acc);
    __syncthreads();

    if (j < 3) {
        float z = bs2[j];
        #pragma unroll 8
        for (int k = 0; k < kWidth; ++k) {
            z += s_y[k] * s2[k * 3 + j];
        }
        const float delta = 2.0f * tanhf(z * 0.5f) - 1.0f;
        const float ls = fmaxf(ls_in[j] + delta, kMinLogScale);
        ls_out[j] = ls;
        exp_scale_out[j] = expf(ls);
    }
}

// Stage 6B: Direction head second layer (96->3) + tanh + exp_scale -> update (n_verts, 3).
__global__ void dir_finish_kernel(
    const __half* __restrict__ mm96,
    const float* __restrict__ bd1,
    const float* __restrict__ d2,
    const float* __restrict__ bd2,
    const float* __restrict__ exp_scale,
    float* __restrict__ update_out,
    int n_verts)
{
    __shared__ float s_d2[kWidth][3];
    __shared__ float s_bd2[3];
    __shared__ float s_exp[3];
    __shared__ float s_prod[kRowsPerCta][3][kWidth];
    __shared__ float s_red12[12][32];

    const int tid = threadIdx.x;
    if (tid < kWidth * 3) {
        s_d2[tid / 3][tid % 3] = d2[tid];
    }
    if (tid < 3) {
        s_bd2[tid] = bd2[tid];
        s_exp[tid] = exp_scale[tid];
    }
    __syncthreads();

    const int r = tid / kWidth;
    const int c = tid % kWidth;
    const int v = blockIdx.x * kRowsPerCta + r;

    float u = 0.0f;
    if (v < n_verts) {
        const float pre = __half2float(mm96[v * kWidth + c]) + bd1[c];
        u = __half2float(__float2half(silu_f(pre)));
    }
    s_prod[r][0][c] = u * s_d2[c][0];
    s_prod[r][1][c] = u * s_d2[c][1];
    s_prod[r][2][c] = u * s_d2[c][2];
    __syncthreads();

    const int pair = tid / 32;
    const int lane = tid % 32;
    const int pr = pair / 3;
    const int pd = pair % 3;

    s_red12[pair][lane] = s_prod[pr][pd][lane] + s_prod[pr][pd][lane + 32] + s_prod[pr][pd][lane + 64];
    __syncthreads();

    if (lane < 8) {
        s_red12[pair][lane] += s_red12[pair][lane + 8] + s_red12[pair][lane + 16] + s_red12[pair][lane + 24];
    }
    __syncthreads();

    const int pv = blockIdx.x * kRowsPerCta + pr;
    if (lane == 0 && pv < n_verts) {
        const float sum = s_bd2[pd]
                        + s_red12[pair][0] + s_red12[pair][1] + s_red12[pair][2] + s_red12[pair][3]
                        + s_red12[pair][4] + s_red12[pair][5] + s_red12[pair][6] + s_red12[pair][7];
        update_out[pv * 3 + pd] = s_exp[pd] * tanhf(sum);
    }
}

}  // namespace

void musa_gnn_stage1_encode(
    torch::Tensor gradient,
    torch::Tensor last_grad,
    torch::Tensor last_upd,
    torch::Tensor log_scale,
    torch::Tensor pinned_u8,
    torch::Tensor raw_out,
    torch::Tensor stat_buf,
    torch::Tensor inv_scales_buf,
    torch::Tensor w1,
    torch::Tensor b1,
    torch::Tensor xa_out,
    int64_t n_verts,
    int64_t padded,
    int64_t parts,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    reduce_rms_kernel<<<static_cast<unsigned int>(parts), 256, 0, stream>>>(
        gradient.data_ptr<float>(),
        pinned_u8.data_ptr<uint8_t>(),
        raw_out.data_ptr<float>(),
        stat_buf.data_ptr<float>(),
        static_cast<int>(n_verts),
        static_cast<int>(parts));

    finalize_rms_kernel<<<1, 256, 0, stream>>>(
        stat_buf.data_ptr<float>(),
        log_scale.data_ptr<float>(),
        inv_scales_buf.data_ptr<float>(),
        static_cast<int>(parts));

    const unsigned int grid = static_cast<unsigned int>(padded / kRowsPerCta);
    encode0_kernel<<<grid, kThreads384, 0, stream>>>(
        raw_out.data_ptr<float>(),
        last_grad.data_ptr<float>(),
        last_upd.data_ptr<float>(),
        pinned_u8.data_ptr<uint8_t>(),
        inv_scales_buf.data_ptr<float>(),
        w1.data_ptr<float>(),
        b1.data_ptr<float>(),
        reinterpret_cast<__half*>(xa_out.data_ptr<at::Half>()),
        static_cast<int>(n_verts));
}

void musa_gnn_stage2_ln1_nbrmean(
    torch::Tensor mm96,
    torch::Tensor b2,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor row_ptr,
    torch::Tensor neighbors,
    torch::Tensor inv_degree,
    torch::Tensor h0_out,
    torch::Tensor v_buf,
    torch::Tensor mean_out,
    int64_t n_verts,
    int64_t padded,
    double eps,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const unsigned int grid = static_cast<unsigned int>(padded / kRowsPerCta);
    ln1_kernel<<<grid, kThreads384, 0, stream>>>(
        reinterpret_cast<const __half*>(mm96.data_ptr<at::Half>()),
        b2.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        h0_out.data_ptr<float>(),
        reinterpret_cast<__half*>(v_buf.data_ptr<at::Half>()),
        static_cast<int>(n_verts),
        static_cast<float>(eps));

    nbrmean_csr_kernel<<<grid, kThreads384, 0, stream>>>(
        reinterpret_cast<const __half*>(v_buf.data_ptr<at::Half>()),
        row_ptr.data_ptr<int32_t>(),
        neighbors.data_ptr<int32_t>(),
        inv_degree.data_ptr<float>(),
        reinterpret_cast<__half*>(mean_out.data_ptr<at::Half>()),
        static_cast<int>(n_verts));
}

void musa_gnn_stage3_res_ln2(
    torch::Tensor mm96,
    torch::Tensor bp,
    torch::Tensor h0_inout,
    torch::Tensor x2_out,
    int64_t n_verts,
    int64_t padded,
    double eps,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const unsigned int grid = static_cast<unsigned int>(padded / kRowsPerCta);
    res_ln2_kernel<<<grid, kThreads384, 0, stream>>>(
        reinterpret_cast<const __half*>(mm96.data_ptr<at::Half>()),
        bp.data_ptr<float>(),
        h0_inout.data_ptr<float>(),
        reinterpret_cast<__half*>(x2_out.data_ptr<at::Half>()),
        static_cast<int>(n_verts),
        static_cast<float>(eps));
}

void musa_gnn_stage4_bias_gelu(
    torch::Tensor mm384_inout,
    torch::Tensor b3,
    int64_t n_verts,
    int64_t padded,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const unsigned int grid = static_cast<unsigned int>(padded / kRowsPerCta);
    bias_gelu4_kernel<<<grid, kThreads384, 0, stream>>>(
        reinterpret_cast<__half2*>(mm384_inout.data_ptr<at::Half>()),
        reinterpret_cast<const float2*>(b3.data_ptr<float>()),
        static_cast<int>(n_verts));
}

void musa_gnn_stage5_out_ln_pool(
    torch::Tensor mm96,
    torch::Tensor b4,
    torch::Tensor h0,
    torch::Tensor x2_out,
    torch::Tensor partial_pool,
    torch::Tensor pool32,
    int64_t n_verts,
    int64_t padded,
    double eps,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const unsigned int num_ctas = static_cast<unsigned int>(padded / kRowsPerCta);
    out_ln_pool_kernel<<<num_ctas, kThreads384, 0, stream>>>(
        reinterpret_cast<const __half*>(mm96.data_ptr<at::Half>()),
        b4.data_ptr<float>(),
        h0.data_ptr<float>(),
        reinterpret_cast<__half*>(x2_out.data_ptr<at::Half>()),
        partial_pool.data_ptr<float>(),
        static_cast<int>(n_verts),
        static_cast<float>(eps));

    reduce_pool32_kernel<<<32, kWidth, 0, stream>>>(
        partial_pool.data_ptr<float>(),
        pool32.data_ptr<float>(),
        static_cast<int>(num_ctas));
}

void musa_gnn_stage6_heads_finish(
    torch::Tensor pool32,
    torch::Tensor mm96,
    torch::Tensor bd1,
    torch::Tensor d2,
    torch::Tensor bd2,
    torch::Tensor log_scale_in,
    torch::Tensor s1,
    torch::Tensor bs1,
    torch::Tensor s2,
    torch::Tensor bs2,
    torch::Tensor exp_scale_buf,
    torch::Tensor log_scale_out,
    torch::Tensor update_out,
    int64_t n_verts,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    scale_head_kernel<<<1, kWidth, 0, stream>>>(
        pool32.data_ptr<float>(),
        log_scale_in.data_ptr<float>(),
        s1.data_ptr<float>(),
        bs1.data_ptr<float>(),
        s2.data_ptr<float>(),
        bs2.data_ptr<float>(),
        log_scale_out.data_ptr<float>(),
        exp_scale_buf.data_ptr<float>(),
        static_cast<int>(n_verts));

    const unsigned int grid = static_cast<unsigned int>((n_verts + kRowsPerCta - 1) / kRowsPerCta);
    dir_finish_kernel<<<grid, kThreads384, 0, stream>>>(
        reinterpret_cast<const __half*>(mm96.data_ptr<at::Half>()),
        bd1.data_ptr<float>(),
        d2.data_ptr<float>(),
        bd2.data_ptr<float>(),
        exp_scale_buf.data_ptr<float>(),
        update_out.data_ptr<float>(),
        static_cast<int>(n_verts));
}
"""


def _load_musa_gnn_ext():
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE

    digest = hashlib.sha256((_CPP_SRC + _MUSA_SRC).encode("utf-8")).hexdigest()[:12]
    ext_name = f"nedo_musa_gnn_{digest}"
    build_dir = Path(os.environ.get("NEDO_MUSA_EXT_CACHE", Path.home() / ".cache" / "nedo_musa_ext")) / ext_name
    so_path = build_dir / f"{ext_name}.so"
    if so_path.exists():
        spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _EXT_CACHE = module
            return _EXT_CACHE

    from torch_musa.utils.musa_extension import load_inline

    if os.environ.get("NEDO_MUSA_MULTIARCH") != "1" and torch.musa.is_available():
        props = torch.musa.get_device_properties(torch.musa.current_device())
        os.environ["TORCH_MUSA_ARCH_LIST"] = f"{props.major}.{props.minor}"
    build_dir.mkdir(parents=True, exist_ok=True)
    _EXT_CACHE = load_inline(
        name=ext_name,
        cpp_sources=[_CPP_SRC],
        musa_sources=[_MUSA_SRC],
        functions=[
            "musa_gnn_stage1_encode",
            "musa_gnn_stage2_ln1_nbrmean",
            "musa_gnn_stage3_res_ln2",
            "musa_gnn_stage4_bias_gelu",
            "musa_gnn_stage5_out_ln_pool",
            "musa_gnn_stage6_heads_finish",
        ],
        build_directory=str(build_dir),
        extra_cflags=["-O3"],
        extra_musa_cflags=["-O3"],
        verbose=False,
    )
    return _EXT_CACHE


class MusaFusedOptimizer:
    """muBLAS FP16 + MUSA C++ fused inference pipeline for LearnedOptimizer(width=96, depth=1)."""

    @staticmethod
    def supports(network) -> bool:
        return network.width == WIDTH and network.depth == 1

    def __init__(self, network, graph, vertices: int):
        device = graph.row_ptr.device
        if not self.supports(network):
            raise ValueError("MusaFusedOptimizer requires width=96 and depth=1")
        self.ext = _load_musa_gnn_ext()
        self.vertices = int(vertices)
        # Pad M to a multiple of 64 (also divisible by 4 rows/CTA) for optimal muBLAS TensorCore alignment.
        self.padded = ((self.vertices + 63) // 64) * 64
        self.num_ctas = self.padded // 4
        self.parts = max(1, min(256, (self.vertices + 255) // 256))

        encoder = network.input_encoder
        block0 = network.blocks[0]
        mlp = block0.mlp
        direction = network.direction_head
        scale = network.scale_head
        norm1 = block0.norm1
        norm2 = block0.norm2
        out_norm = network.output_norm

        self.eps = float(norm1.eps)
        self.w1 = _pack_weight(encoder[0], device, rows=9, columns=WIDTH, out_dtype=torch.float32)
        self.b1 = _pack_bias(encoder[0], device, size=WIDTH).contiguous()
        self.w2 = _pack_weight(encoder[2], device, rows=WIDTH, columns=WIDTH)
        self.b2 = _pack_bias(encoder[2], device, size=WIDTH).contiguous()
        self.gamma = norm1.weight.detach().float().contiguous().clone()
        self.beta = norm1.bias.detach().float().contiguous().clone()

        self.p = _pack_weight(block0.projection, device, rows=WIDTH, columns=WIDTH)
        self.bp = _pack_bias(block0.projection, device, size=WIDTH).contiguous()
        self.w3 = _pack_weight(mlp[0], device, rows=WIDTH, columns=4 * WIDTH, scale=norm2.weight)
        self.b3 = _pack_bias(mlp[0], device, size=4 * WIDTH, norm=norm2).contiguous()
        self.w4 = _pack_weight(mlp[2], device, rows=4 * WIDTH, columns=WIDTH)
        self.b4 = _pack_bias(mlp[2], device, size=WIDTH).contiguous()

        self.d1 = _pack_weight(direction[0], device, rows=WIDTH, columns=WIDTH, scale=out_norm.weight)
        self.bd1 = _pack_bias(direction[0], device, size=WIDTH, norm=out_norm).contiguous()
        self.d2 = _pack_weight(direction[2], device, rows=WIDTH, columns=3, out_dtype=torch.float32)
        self.bd2 = _pack_bias(direction[2], device, size=3).contiguous()

        self.s1 = _pack_weight(scale[0], device, rows=WIDTH, columns=WIDTH, scale=out_norm.weight, out_dtype=torch.float32)
        self.bs1 = _pack_bias(scale[0], device, size=WIDTH, norm=out_norm).contiguous()
        self.s2 = _pack_weight(scale[2], device, rows=WIDTH, columns=3, out_dtype=torch.float32)
        self.bs2 = _pack_bias(scale[2], device, size=3).contiguous()

        counts = (graph.row_ptr[1:] - graph.row_ptr[:-1]).clamp_min(1)
        self.row_ptr = graph.row_ptr.to(torch.int32).contiguous()
        self.neighbors = graph.neighbors.to(torch.int32).contiguous()
        self.inv_degree = (1.0 / counts.float()).contiguous()

        # Pre-allocated static GPU workspace buffers for zero runtime allocation and MUSAGraph capture.
        self.stat = torch.zeros(3 * self.parts, dtype=torch.float32, device=device)
        self.inv_scales = torch.zeros(4, dtype=torch.float32, device=device)
        self.partial_pool = torch.zeros((self.num_ctas, WIDTH), dtype=torch.float32, device=device)
        self.pool32 = torch.zeros((32, WIDTH), dtype=torch.float32, device=device)
        self.exp_scale = torch.zeros(3, dtype=torch.float32, device=device)
        self.xa_fp16 = torch.zeros((self.padded, WIDTH), dtype=torch.float16, device=device)
        self.h0_fp32 = torch.zeros((self.padded, WIDTH), dtype=torch.float32, device=device)
        self.v_fp16 = torch.zeros((self.padded, WIDTH), dtype=torch.float16, device=device)
        self.mean_fp16 = torch.zeros((self.padded, WIDTH), dtype=torch.float16, device=device)
        self.x2_fp16 = torch.zeros((self.padded, WIDTH), dtype=torch.float16, device=device)
        self.mm96_fp16 = torch.zeros((self.padded, WIDTH), dtype=torch.float16, device=device)
        self.mm384_fp16 = torch.zeros((self.padded, 4 * WIDTH), dtype=torch.float16, device=device)
        # Double-buffered static output tensors avoid runtime allocator overhead and eager-mode aliasing.
        self._out_slot = 0
        self._raw_out = (
            torch.zeros((1, self.vertices, 3), dtype=torch.float32, device=device),
            torch.zeros((1, self.vertices, 3), dtype=torch.float32, device=device),
        )
        self._upd_out = (
            torch.zeros((1, self.vertices, 3), dtype=torch.float32, device=device),
            torch.zeros((1, self.vertices, 3), dtype=torch.float32, device=device),
        )
        self._ls_out = (
            torch.zeros((1, 1, 3), dtype=torch.float32, device=device),
            torch.zeros((1, 1, 3), dtype=torch.float32, device=device),
        )
        # Pre-initialize muBLAS handle during Solver construction rather than on step 1.
        torch.mm(self.xa_fp16[:64], self.w2, out=self.mm96_fp16[:64])

    def __call__(self, *, gradient, history, pinned, graph):
        if gradient.shape[0] != 1:
            raise ValueError(f"fused inference requires batch size 1, got {gradient.shape[0]}")
        n = self.vertices
        padded = self.padded
        slot = self._out_slot
        self._out_slot = slot ^ 1
        raw = self._raw_out[slot]
        update = self._upd_out[slot]
        log_scale = self._ls_out[slot]
        pinned_u8 = pinned.view(torch.uint8)
        stream_ptr = int(torch.musa.current_stream(gradient.device).musa_stream)

        self.ext.musa_gnn_stage1_encode(
            gradient, history.last_gradient, history.last_update, history.log_scale,
            pinned_u8, raw, self.stat, self.inv_scales, self.w1, self.b1, self.xa_fp16,
            n, padded, self.parts, stream_ptr,
        )
        torch.mm(self.xa_fp16, self.w2, out=self.mm96_fp16)

        self.ext.musa_gnn_stage2_ln1_nbrmean(
            self.mm96_fp16, self.b2, self.gamma, self.beta,
            self.row_ptr, self.neighbors, self.inv_degree,
            self.h0_fp32, self.v_fp16, self.mean_fp16,
            n, padded, self.eps, stream_ptr,
        )
        torch.mm(self.mean_fp16, self.p, out=self.mm96_fp16)

        self.ext.musa_gnn_stage3_res_ln2(
            self.mm96_fp16, self.bp, self.h0_fp32, self.x2_fp16,
            n, padded, self.eps, stream_ptr,
        )
        torch.mm(self.x2_fp16, self.w3, out=self.mm384_fp16)

        self.ext.musa_gnn_stage4_bias_gelu(self.mm384_fp16, self.b3, n, padded, stream_ptr)
        torch.mm(self.mm384_fp16, self.w4, out=self.mm96_fp16)

        self.ext.musa_gnn_stage5_out_ln_pool(
            self.mm96_fp16, self.b4, self.h0_fp32, self.x2_fp16, self.partial_pool, self.pool32,
            n, padded, self.eps, stream_ptr,
        )
        torch.mm(self.x2_fp16, self.d1, out=self.mm96_fp16)

        self.ext.musa_gnn_stage6_heads_finish(
            self.pool32, self.mm96_fp16, self.bd1, self.d2, self.bd2,
            history.log_scale, self.s1, self.bs1, self.s2, self.bs2,
            self.exp_scale, log_scale, update, n, stream_ptr,
        )
        return update, History(raw, update, log_scale)
