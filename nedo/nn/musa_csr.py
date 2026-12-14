"""Zero-atomic symmetric CSR neighbor-mean forward & backward MUSA C++ extension."""
import hashlib
import importlib.util
import os
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

_CSR_EXT_CACHE = None

_CPP_SRC = r"""
#include <torch/extension.h>

void musa_csr_mean_fwd(
    torch::Tensor values,
    torch::Tensor neighbors,
    torch::Tensor row_ptr,
    torch::Tensor out,
    torch::Tensor inv_deg,
    int64_t stream_ptr);

void musa_csr_mean_bwd(
    torch::Tensor grad_out,
    torch::Tensor neighbors,
    torch::Tensor row_ptr,
    torch::Tensor inv_deg,
    torch::Tensor grad_in,
    int64_t stream_ptr);

void musa_packed_node_features(
    torch::Tensor gradient,
    torch::Tensor last_gradient,
    torch::Tensor last_update,
    torch::Tensor log_scale,
    torch::Tensor pinned,
    torch::Tensor lengths,
    torch::Tensor features,
    torch::Tensor raw_gradient,
    int64_t stream_ptr);

void musa_normalize_packed_bwd(
    torch::Tensor gradient,
    torch::Tensor lengths,
    torch::Tensor out,
    int64_t stream_ptr);
"""

_MUSA_SRC = r"""
#include <torch/extension.h>
#include <musa_runtime.h>
#include <cstdint>

namespace {

// 128 threads = 1 MUSA hardware warp = 4 vertices x 32 contiguous channels.
template <typename IndexT>
__global__ void csr_mean_fwd_w96_kernel(
    const float* __restrict__ x,
    const IndexT* __restrict__ neighbors,
    const IndexT* __restrict__ row_ptr,
    float* __restrict__ out,
    float* __restrict__ inv_deg_out,
    int n_verts)
{
    const int sub = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int v = blockIdx.x * 4 + sub;
    if (v >= n_verts) return;

    const int start = static_cast<int>(row_ptr[v]);
    const int end = static_cast<int>(row_ptr[v + 1]);
    const int deg = end - start;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float inv_d = 0.0f;
    if (deg > 0) {
        inv_d = 1.0f / static_cast<float>(deg);
        for (int e = start; e < end; ++e) {
            const int base = static_cast<int>(neighbors[e]) * 96 + lane;
            a0 += x[base];
            a1 += x[base + 32];
            a2 += x[base + 64];
        }
        a0 *= inv_d;
        a1 *= inv_d;
        a2 *= inv_d;
    }
    if (lane == 0) {
        inv_deg_out[v] = inv_d;
    }
    const int out_base = v * 96 + lane;
    out[out_base] = a0;
    out[out_base + 32] = a1;
    out[out_base + 64] = a2;
}

template <typename IndexT>
__global__ void csr_mean_bwd_w96_kernel(
    const float* __restrict__ grad_out,
    const IndexT* __restrict__ neighbors,
    const IndexT* __restrict__ row_ptr,
    const float* __restrict__ inv_deg,
    float* __restrict__ grad_in,
    int n_verts)
{
    const int sub = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * 4 + sub;
    if (v >= n_verts) return;

    const int start = static_cast<int>(row_ptr[v]);
    const int end = static_cast<int>(row_ptr[v + 1]);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int e = start; e < end; ++e) {
        const int nb = static_cast<int>(neighbors[e]);
        const float w = inv_deg[nb];
        const int base = nb * 96 + lane;
        a0 = fmaf(grad_out[base], w, a0);
        a1 = fmaf(grad_out[base + 32], w, a1);
        a2 = fmaf(grad_out[base + 64], w, a2);
    }
    const int out_base = v * 96 + lane;
    grad_in[out_base] = a0;
    grad_in[out_base + 32] = a1;
    grad_in[out_base + 64] = a2;
}

template <typename IndexT>
__global__ void csr_mean_fwd_generic_kernel(
    const float* __restrict__ x,
    const IndexT* __restrict__ neighbors,
    const IndexT* __restrict__ row_ptr,
    float* __restrict__ out,
    float* __restrict__ inv_deg_out,
    int n_verts,
    int width)
{
    const int sub = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * 4 + sub;
    if (v >= n_verts) return;

    const int start = static_cast<int>(row_ptr[v]);
    const int end = static_cast<int>(row_ptr[v + 1]);
    const int deg = end - start;
    const float inv_d = (deg > 0) ? (1.0f / static_cast<float>(deg)) : 0.0f;
    if (lane == 0) inv_deg_out[v] = inv_d;

    for (int c = lane; c < width; c += 32) {
        float acc = 0.0f;
        for (int e = start; e < end; ++e) {
            acc += x[static_cast<int>(neighbors[e]) * width + c];
        }
        out[v * width + c] = acc * inv_d;
    }
}

template <typename IndexT>
__global__ void csr_mean_bwd_generic_kernel(
    const float* __restrict__ grad_out,
    const IndexT* __restrict__ neighbors,
    const IndexT* __restrict__ row_ptr,
    const float* __restrict__ inv_deg,
    float* __restrict__ grad_in,
    int n_verts,
    int width)
{
    const int sub = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * 4 + sub;
    if (v >= n_verts) return;

    const int start = static_cast<int>(row_ptr[v]);
    const int end = static_cast<int>(row_ptr[v + 1]);
    for (int c = lane; c < width; c += 32) {
        float acc = 0.0f;
        for (int e = start; e < end; ++e) {
            const int nb = static_cast<int>(neighbors[e]);
            acc = fmaf(grad_out[nb * width + c], inv_deg[nb], acc);
        }
        grad_in[v * width + c] = acc;
    }
}

__global__ void packed_node_features_kernel(
    const float* __restrict__ gradient,
    const float* __restrict__ last_gradient,
    const float* __restrict__ last_update,
    const float* __restrict__ log_scale,
    const bool* __restrict__ pinned,
    const int64_t* __restrict__ lengths,
    float* __restrict__ features,
    float* __restrict__ raw_gradient)
{
    constexpr float kTiny = 1.17549435e-38f;
    __shared__ float s_val[512];
    __shared__ int s_cnt[512];
    __shared__ float s_scalars[6];  // peak, inv_peak, inv_cnt, inv_rms, inv_us0..2 (reused)
    __shared__ float s_inv_us[3];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    int start = 0;
    for (int k = 0; k < b; ++k) {
        start += static_cast<int>(lengths[k]);
    }
    const int end = start + static_cast<int>(lengths[b]);

    float local_peak = 0.0f;
    int local_free = 0;
    for (int i = start + tid; i < end; i += 512) {
        const bool pin = pinned[i];
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        if (!pin) {
            gx = gradient[i * 3 + 0];
            gy = gradient[i * 3 + 1];
            gz = gradient[i * 3 + 2];
            const float ax = fabsf(gx), ay = fabsf(gy), az = fabsf(gz);
            if (!(ax <= local_peak)) local_peak = ax;
            if (!(ay <= local_peak)) local_peak = ay;
            if (!(az <= local_peak)) local_peak = az;
            local_free += 1;
        }
        raw_gradient[i * 3 + 0] = gx;
        raw_gradient[i * 3 + 1] = gy;
        raw_gradient[i * 3 + 2] = gz;
    }
    s_val[tid] = local_peak;
    s_cnt[tid] = local_free;
    __syncthreads();
    for (int offset = 256; offset > 0; offset >>= 1) {
        if (tid < offset) {
            const float other = s_val[tid + offset];
            if (!(other <= s_val[tid])) s_val[tid] = other;
            s_cnt[tid] += s_cnt[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float peak = s_val[0];
        s_scalars[0] = peak;
        s_scalars[1] = (peak > 0.0f) ? (1.0f / peak) : 1.0f;
        const int cnt3 = (s_cnt[0] * 3 > 1) ? (s_cnt[0] * 3) : 1;
        s_scalars[2] = 1.0f / static_cast<float>(cnt3);
    }
    __syncthreads();

    const float inv_peak = s_scalars[1];
    float local_sq = 0.0f;
    for (int i = start + tid; i < end; i += 512) {
        const float sx = raw_gradient[i * 3 + 0] * inv_peak;
        const float sy = raw_gradient[i * 3 + 1] * inv_peak;
        const float sz = raw_gradient[i * 3 + 2] * inv_peak;
        local_sq += sx * sx + sy * sy + sz * sz;
    }
    s_val[tid] = local_sq;
    __syncthreads();
    for (int offset = 256; offset > 0; offset >>= 1) {
        if (tid < offset) s_val[tid] += s_val[tid + offset];
        __syncthreads();
    }
    if (tid == 0) {
        float mean_sq = s_val[0] * s_scalars[2];
        if (mean_sq < kTiny) mean_sq = kTiny;
        float rms = s_scalars[0] * sqrtf(mean_sq);
        if (rms < kTiny) rms = kTiny;
        s_scalars[3] = 1.0f / rms;
        for (int c = 0; c < 3; ++c) {
            float us = expf(log_scale[b * 3 + c]);
            if (us < kTiny) us = kTiny;
            s_inv_us[c] = 1.0f / us;
        }
    }
    __syncthreads();

    const float inv_rms = s_scalars[3];
    const float inv_us0 = s_inv_us[0];
    const float inv_us1 = s_inv_us[1];
    const float inv_us2 = s_inv_us[2];
    for (int i = start + tid; i < end; i += 512) {
        const bool pin = pinned[i];
        const float rg0 = raw_gradient[i * 3 + 0];
        const float rg1 = raw_gradient[i * 3 + 1];
        const float rg2 = raw_gradient[i * 3 + 2];
        const float lg0 = pin ? 0.0f : last_gradient[i * 3 + 0];
        const float lg1 = pin ? 0.0f : last_gradient[i * 3 + 1];
        const float lg2 = pin ? 0.0f : last_gradient[i * 3 + 2];
        const float lu0 = pin ? 0.0f : last_update[i * 3 + 0];
        const float lu1 = pin ? 0.0f : last_update[i * 3 + 1];
        const float lu2 = pin ? 0.0f : last_update[i * 3 + 2];
        float* f = &features[i * 9];
        f[0] = 10.0f * tanhf((rg0 * inv_rms) * 0.1f);
        f[1] = 10.0f * tanhf((rg1 * inv_rms) * 0.1f);
        f[2] = 10.0f * tanhf((rg2 * inv_rms) * 0.1f);
        f[3] = 10.0f * tanhf((lg0 * inv_rms) * 0.1f);
        f[4] = 10.0f * tanhf((lg1 * inv_rms) * 0.1f);
        f[5] = 10.0f * tanhf((lg2 * inv_rms) * 0.1f);
        f[6] = 10.0f * tanhf((lu0 * inv_us0) * 0.1f);
        f[7] = 10.0f * tanhf((lu1 * inv_us1) * 0.1f);
        f[8] = 10.0f * tanhf((lu2 * inv_us2) * 0.1f);
    }
}

__global__ void normalize_packed_bwd_kernel(
    const float* __restrict__ gradient,
    const int64_t* __restrict__ lengths,
    float* __restrict__ out)
{
    __shared__ float s_val[512];
    __shared__ float s_inv_peak;
    __shared__ float s_inv_norm;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    int start = 0;
    for (int k = 0; k < b; ++k) {
        start += static_cast<int>(lengths[k]);
    }
    const int end = start + static_cast<int>(lengths[b]);

    float local_peak = 0.0f;
    for (int i = start + tid; i < end; i += 512) {
        const float ax = fabsf(gradient[i * 3 + 0]);
        const float ay = fabsf(gradient[i * 3 + 1]);
        const float az = fabsf(gradient[i * 3 + 2]);
        if (!(ax <= local_peak)) local_peak = ax;
        if (!(ay <= local_peak)) local_peak = ay;
        if (!(az <= local_peak)) local_peak = az;
    }
    s_val[tid] = local_peak;
    __syncthreads();
    for (int offset = 256; offset > 0; offset >>= 1) {
        if (tid < offset) {
            const float other = s_val[tid + offset];
            if (!(other <= s_val[tid])) s_val[tid] = other;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float peak = s_val[0];
        s_inv_peak = (peak > 0.0f) ? (1.0f / peak) : 1.0f;
    }
    __syncthreads();

    const float inv_peak = s_inv_peak;
    float local_sq = 0.0f;
    for (int i = start + tid; i < end; i += 512) {
        const float sx = gradient[i * 3 + 0] * inv_peak;
        const float sy = gradient[i * 3 + 1] * inv_peak;
        const float sz = gradient[i * 3 + 2] * inv_peak;
        local_sq += sx * sx + sy * sy + sz * sz;
    }
    s_val[tid] = local_sq;
    __syncthreads();
    for (int offset = 256; offset > 0; offset >>= 1) {
        if (tid < offset) s_val[tid] += s_val[tid + offset];
        __syncthreads();
    }
    if (tid == 0) {
        const float norm = sqrtf(s_val[0]);
        s_inv_norm = (norm > 0.0f) ? (1.0f / norm) : 1.0f;
    }
    __syncthreads();

    const float inv_norm = s_inv_norm;
    for (int i = start + tid; i < end; i += 512) {
        out[i * 3 + 0] = (gradient[i * 3 + 0] * inv_peak) * inv_norm;
        out[i * 3 + 1] = (gradient[i * 3 + 1] * inv_peak) * inv_norm;
        out[i * 3 + 2] = (gradient[i * 3 + 2] * inv_peak) * inv_norm;
    }
}

}  // namespace

void musa_csr_mean_fwd(
    torch::Tensor values,
    torch::Tensor neighbors,
    torch::Tensor row_ptr,
    torch::Tensor out,
    torch::Tensor inv_deg,
    int64_t stream_ptr)
{
    const int n_verts = static_cast<int>(values.size(0));
    const int width = static_cast<int>(values.size(1));
    if (n_verts <= 0) return;
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const unsigned int grid = static_cast<unsigned int>((n_verts + 3) / 4);
    if (neighbors.scalar_type() == torch::kInt32) {
        if (width == 96) {
            csr_mean_fwd_w96_kernel<int32_t><<<grid, 128, 0, stream>>>(
                values.data_ptr<float>(), neighbors.data_ptr<int32_t>(), row_ptr.data_ptr<int32_t>(),
                out.data_ptr<float>(), inv_deg.data_ptr<float>(), n_verts);
        } else {
            csr_mean_fwd_generic_kernel<int32_t><<<grid, 128, 0, stream>>>(
                values.data_ptr<float>(), neighbors.data_ptr<int32_t>(), row_ptr.data_ptr<int32_t>(),
                out.data_ptr<float>(), inv_deg.data_ptr<float>(), n_verts, width);
        }
    } else {
        if (width == 96) {
            csr_mean_fwd_w96_kernel<int64_t><<<grid, 128, 0, stream>>>(
                values.data_ptr<float>(), neighbors.data_ptr<int64_t>(), row_ptr.data_ptr<int64_t>(),
                out.data_ptr<float>(), inv_deg.data_ptr<float>(), n_verts);
        } else {
            csr_mean_fwd_generic_kernel<int64_t><<<grid, 128, 0, stream>>>(
                values.data_ptr<float>(), neighbors.data_ptr<int64_t>(), row_ptr.data_ptr<int64_t>(),
                out.data_ptr<float>(), inv_deg.data_ptr<float>(), n_verts, width);
        }
    }
}

void musa_csr_mean_bwd(
    torch::Tensor grad_out,
    torch::Tensor neighbors,
    torch::Tensor row_ptr,
    torch::Tensor inv_deg,
    torch::Tensor grad_in,
    int64_t stream_ptr)
{
    const int n_verts = static_cast<int>(grad_out.size(0));
    const int width = static_cast<int>(grad_out.size(1));
    if (n_verts <= 0) return;
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const unsigned int grid = static_cast<unsigned int>((n_verts + 3) / 4);
    if (neighbors.scalar_type() == torch::kInt32) {
        if (width == 96) {
            csr_mean_bwd_w96_kernel<int32_t><<<grid, 128, 0, stream>>>(
                grad_out.data_ptr<float>(), neighbors.data_ptr<int32_t>(), row_ptr.data_ptr<int32_t>(),
                inv_deg.data_ptr<float>(), grad_in.data_ptr<float>(), n_verts);
        } else {
            csr_mean_bwd_generic_kernel<int32_t><<<grid, 128, 0, stream>>>(
                grad_out.data_ptr<float>(), neighbors.data_ptr<int32_t>(), row_ptr.data_ptr<int32_t>(),
                inv_deg.data_ptr<float>(), grad_in.data_ptr<float>(), n_verts, width);
        }
    } else {
        if (width == 96) {
            csr_mean_bwd_w96_kernel<int64_t><<<grid, 128, 0, stream>>>(
                grad_out.data_ptr<float>(), neighbors.data_ptr<int64_t>(), row_ptr.data_ptr<int64_t>(),
                inv_deg.data_ptr<float>(), grad_in.data_ptr<float>(), n_verts);
        } else {
            csr_mean_bwd_generic_kernel<int64_t><<<grid, 128, 0, stream>>>(
                grad_out.data_ptr<float>(), neighbors.data_ptr<int64_t>(), row_ptr.data_ptr<int64_t>(),
                inv_deg.data_ptr<float>(), grad_in.data_ptr<float>(), n_verts, width);
        }
    }
}

void musa_packed_node_features(
    torch::Tensor gradient,
    torch::Tensor last_gradient,
    torch::Tensor last_update,
    torch::Tensor log_scale,
    torch::Tensor pinned,
    torch::Tensor lengths,
    torch::Tensor features,
    torch::Tensor raw_gradient,
    int64_t stream_ptr)
{
    const int n_segs = static_cast<int>(lengths.size(0));
    if (n_segs <= 0 || gradient.size(0) <= 0) return;
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    packed_node_features_kernel<<<static_cast<unsigned int>(n_segs), 512, 0, stream>>>(
        gradient.data_ptr<float>(),
        last_gradient.data_ptr<float>(),
        last_update.data_ptr<float>(),
        log_scale.data_ptr<float>(),
        pinned.data_ptr<bool>(),
        lengths.data_ptr<int64_t>(),
        features.data_ptr<float>(),
        raw_gradient.data_ptr<float>());
}

void musa_normalize_packed_bwd(
    torch::Tensor gradient,
    torch::Tensor lengths,
    torch::Tensor out,
    int64_t stream_ptr)
{
    const int n_segs = static_cast<int>(lengths.size(0));
    if (n_segs <= 0 || gradient.size(0) <= 0) return;
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    normalize_packed_bwd_kernel<<<static_cast<unsigned int>(n_segs), 512, 0, stream>>>(
        gradient.data_ptr<float>(),
        lengths.data_ptr<int64_t>(),
        out.data_ptr<float>());
}
"""


def load_musa_csr_ext():
    global _CSR_EXT_CACHE
    if _CSR_EXT_CACHE is not None:
        return _CSR_EXT_CACHE

    digest = hashlib.sha256((_CPP_SRC + _MUSA_SRC).encode("utf-8")).hexdigest()[:12]
    ext_name = f"nedo_musa_csr_{digest}"
    build_dir = Path(os.environ.get("NEDO_MUSA_EXT_CACHE", Path.home() / ".cache" / "nedo_musa_ext")) / ext_name
    so_path = build_dir / f"{ext_name}.so"
    if so_path.exists():
        spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _CSR_EXT_CACHE = module
            return _CSR_EXT_CACHE

    from torch_musa.utils.musa_extension import load_inline

    if os.environ.get("NEDO_MUSA_MULTIARCH") != "1" and torch.musa.is_available():
        props = torch.musa.get_device_properties(torch.musa.current_device())
        os.environ["TORCH_MUSA_ARCH_LIST"] = f"{props.major}.{props.minor}"
    build_dir.mkdir(parents=True, exist_ok=True)
    _CSR_EXT_CACHE = load_inline(
        name=ext_name,
        cpp_sources=[_CPP_SRC],
        musa_sources=[_MUSA_SRC],
        functions=["musa_csr_mean_fwd", "musa_csr_mean_bwd", "musa_packed_node_features", "musa_normalize_packed_bwd"],
        build_directory=str(build_dir),
        extra_cflags=["-O3"],
        extra_musa_cflags=["-O3"],
        verbose=False,
    )
    return _CSR_EXT_CACHE


class _MusaCSRNeighborMeanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values: torch.Tensor, neighbors: torch.Tensor, row_ptr: torch.Tensor) -> torch.Tensor:
        ext = load_musa_csr_ext()
        v_c = values.contiguous()
        out = torch.empty_like(v_c)
        inv_deg = torch.empty(v_c.size(0), dtype=torch.float32, device=v_c.device)
        sp = int(torch.musa.current_stream(v_c.device).musa_stream)
        ext.musa_csr_mean_fwd(v_c, neighbors, row_ptr, out, inv_deg, sp)
        ctx.save_for_backward(neighbors, row_ptr, inv_deg)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        neighbors, row_ptr, inv_deg = ctx.saved_tensors
        ext = load_musa_csr_ext()
        g_c = grad_out.contiguous()
        grad_in = torch.empty_like(g_c)
        sp = int(torch.musa.current_stream(g_c.device).musa_stream)
        ext.musa_csr_mean_bwd(g_c, neighbors, row_ptr, inv_deg, grad_in, sp)
        return grad_in, None, None


def musa_csr_neighbor_mean(values: torch.Tensor, neighbors: torch.Tensor, row_ptr: torch.Tensor) -> torch.Tensor:
    return _MusaCSRNeighborMeanFn.apply(values, neighbors, row_ptr)
