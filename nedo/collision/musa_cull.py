"""Native MUSA C++ 16-bit conservative AABB contact culling and elasticity gradient kernels.

1. `musa_elasticity_gradient`: low-register native `mcc -O3` stretching (`float4` `dm_inverse`)
   and hinge-bending (`int4` `hinges`) gradient kernels avoiding Warp's combined 80+ VGPR kernel.
2. `musa_energy_build_and_cull` / `musa_dat_init_and_cull`: 16-byte `uint4` (128-bit single-load)
   16-bit conservative quantized AABB broadphase (`0.488 mm` resolution over `[-16m, +16m]`,
   monotone-clamped across `[-inf, +inf] U {NaN}` so zero active pairs can ever be missed)
   paired with 256-thread CTA shared-memory atomic compaction into coalesced active index lists.
"""
import hashlib
import importlib.util
import os
from pathlib import Path

import torch

_CULL_EXT_CACHE = None

_CPP_SRC = r"""
#include <torch/extension.h>

void musa_elasticity_gradient(
    torch::Tensor x,
    torch::Tensor faces,
    torch::Tensor dm,
    torch::Tensor area,
    torch::Tensor hinges,
    torch::Tensor bending_weight,
    double mu,
    double bulk,
    double slope,
    torch::Tensor gradient,
    int64_t stream_ptr);

void musa_elasticity_total_and_grad(
    torch::Tensor x,
    torch::Tensor faces,
    torch::Tensor dm,
    torch::Tensor area,
    torch::Tensor hinges,
    torch::Tensor bending_weight,
    double mu,
    double bulk,
    double slope,
    torch::Tensor gradient,
    torch::Tensor total_out,
    int64_t stream_ptr);

void musa_energy_build_and_cull(
    torch::Tensor x,
    torch::Tensor faces,
    torch::Tensor edges,
    double radius,
    torch::Tensor face_qbounds,
    torch::Tensor edge_qbounds,
    torch::Tensor vertices,
    torch::Tensor face_ids,
    torch::Tensor first_edges,
    torch::Tensor second_edges,
    torch::Tensor pair_counts,
    bool has_pair_counts,
    torch::Tensor active_vt,
    torch::Tensor active_ee,
    torch::Tensor active_counts,
    int64_t stream_ptr);

void musa_dat_init_and_cull(
    torch::Tensor proposed,
    torch::Tensor origin,
    torch::Tensor displacement,
    torch::Tensor fractions,
    torch::Tensor refresh,
    torch::Tensor faces,
    torch::Tensor edges,
    torch::Tensor vert_qbounds,
    torch::Tensor face_qbounds,
    torch::Tensor edge_qbounds,
    torch::Tensor vertex_ids,
    torch::Tensor face_ids,
    torch::Tensor edge_a,
    torch::Tensor edge_b,
    torch::Tensor pair_counts,
    bool has_pair_counts,
    torch::Tensor active_vt,
    torch::Tensor active_ee,
    torch::Tensor active_counts,
    int64_t stream_ptr);
"""

_MUSA_SRC = r"""
#include <torch/extension.h>
#include <musa_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr float kSepEpsMin = 1.0e-6f;
constexpr float kUlpScale = 4.0f * 1.1920929e-7f;
constexpr float kMarginScale = 1.0f / 0.94f;
constexpr float kQOffset = 4.0f;
constexpr float kQScale = 8192.0f;  // 0.122 mm bin resolution over [-4m, +4m] (monotone-clamped outside)

struct Vec3 {
    float x, y, z;
};

__device__ __forceinline__ Vec3 make_v3(float x, float y, float z) { return {x, y, z}; }
__device__ __forceinline__ Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ Vec3 operator-(const Vec3& a) { return {-a.x, -a.y, -a.z}; }
__device__ __forceinline__ Vec3 operator*(float s, const Vec3& a) { return {s * a.x, s * a.y, s * a.z}; }
__device__ __forceinline__ Vec3 operator*(const Vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ float dot_v3(const Vec3& a, const Vec3& b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z));
}
__device__ __forceinline__ Vec3 cross_v3(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}
__device__ __forceinline__ Vec3 load_v3(const float* __restrict__ x, int idx) {
    const int base = idx * 3;
    return {x[base + 0], x[base + 1], x[base + 2]};
}
__device__ __forceinline__ void atomic_add_v3(float* __restrict__ out, int idx, const Vec3& g) {
    const int base = idx * 3;
    atomicAdd(&out[base + 0], g.x);
    atomicAdd(&out[base + 1], g.y);
    atomicAdd(&out[base + 2], g.z);
}

__device__ __forceinline__ float sep_eps(float scale) {
    return fmaxf(kSepEpsMin, kUlpScale * scale);
}

__device__ __forceinline__ float max_abs3(const Vec3& v) {
    return fmaxf(fabsf(v.x), fmaxf(fabsf(v.y), fabsf(v.z)));
}

// Monotone conservative mapping [-inf, +inf] U {NaN} -> [0, 65535]: zero false negatives ever.
__device__ __forceinline__ uint32_t q16_lo(float v) {
    if (!(v >= -kQOffset)) return 0u;
    if (v >= kQOffset) return 65535u;
    const int q = static_cast<int>(floorf((v + kQOffset) * kQScale));
    return static_cast<uint32_t>(max(0, min(65535, q)));
}

__device__ __forceinline__ uint32_t q16_hi(float v) {
    if (!(v <= kQOffset)) return 65535u;
    if (v <= -kQOffset) return 0u;
    const int q = static_cast<int>(ceilf((v + kQOffset) * kQScale));
    return static_cast<uint32_t>(max(0, min(65535, q)));
}

__device__ __forceinline__ uint4 pack_qbox16(const Vec3& lo, const Vec3& hi) {
    return make_uint4(
        q16_lo(lo.x) | (q16_hi(hi.x) << 16),
        q16_lo(lo.y) | (q16_hi(hi.y) << 16),
        q16_lo(lo.z) | (q16_hi(hi.z) << 16),
        0u);
}

__device__ __forceinline__ bool qbox16_overlaps(const uint4& a, const uint4& b) {
    return ((a.x >> 16) >= (b.x & 0xffffu) && (b.x >> 16) >= (a.x & 0xffffu))
        && ((a.y >> 16) >= (b.y & 0xffffu) && (b.y >> 16) >= (a.y & 0xffffu))
        && ((a.z >> 16) >= (b.z & 0xffffu) && (b.z >> 16) >= (a.z & 0xffffu));
}

template <bool kAccumEnergy>
__global__ void stretching_grad_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ faces,
    const float4* __restrict__ dm,
    const float* __restrict__ area_arr,
    float mu,
    float bulk,
    float slope,
    float* __restrict__ grad,
    float* __restrict__ total_out,
    int n_faces)
{
    __shared__ float s_sum[256];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * 256 + tid;
    float e_val = 0.0f;
    if (idx < n_faces) {
        const int i = faces[idx * 3 + 0];
        const int j = faces[idx * 3 + 1];
        const int k = faces[idx * 3 + 2];
        const Vec3 xi = load_v3(x, i);
        const Vec3 a = load_v3(x, j) - xi;
        const Vec3 b = load_v3(x, k) - xi;
        const float4 d = dm[idx];  // d.x = dm[0,0], d.y = dm[0,1], d.z = dm[1,0], d.w = dm[1,1]
        const Vec3 f0 = a * d.x + b * d.z;
        const Vec3 f1 = a * d.y + b * d.w;
        const Vec3 cr = cross_v3(f0, f1);
        const float det = dot_v3(cr, cr);
        const float ratio = sqrtf(fmaxf(det, 1.0e-20f));
        const float ar = area_arr[idx];
        if constexpr (kAccumEnergy) {
            const float invar = dot_v3(f0, f0) + dot_v3(f1, f1);
            float density = 0.5f * mu * (invar - 2.0f * ratio) + 0.5f * bulk * (ratio - 1.0f) * (ratio - 1.0f);
            if (det < 1.0e-20f) {
                density += slope * (det - 1.0e-20f);
            }
            e_val = ar * density;
        }
        const float deriv = (det < 1.0e-20f) ? slope : ((bulk * (ratio - 1.0f) - mu) / (2.0f * ratio));
        const Vec3 p0 = ar * (mu * f0 + (2.0f * deriv) * cross_v3(f1, cr));
        const Vec3 p1 = ar * (mu * f1 + (2.0f * deriv) * cross_v3(cr, f0));
        const Vec3 g1 = p0 * d.x + p1 * d.y;
        const Vec3 g2 = p0 * d.z + p1 * d.w;
        atomic_add_v3(grad, i, make_v3(-g1.x - g2.x, -g1.y - g2.y, -g1.z - g2.z));
        atomic_add_v3(grad, j, g1);
        atomic_add_v3(grad, k, g2);
    }
    if constexpr (kAccumEnergy) {
        s_sum[tid] = e_val;
        __syncthreads();
        for (int offset = 128; offset > 0; offset >>= 1) {
            if (tid < offset) s_sum[tid] += s_sum[tid + offset];
            __syncthreads();
        }
        if (tid == 0 && (s_sum[0] != 0.0f || !isfinite(s_sum[0]))) {
            atomicAdd(total_out, s_sum[0]);
        }
    }
}

__device__ __forceinline__ Vec3 normal_deriv(const Vec3& n, float len, const Vec3& g) {
    return (g - n * dot_v3(n, g)) * (1.0f / len);
}

template <bool kAccumEnergy>
__global__ void bending_grad_kernel(
    const float* __restrict__ x,
    const int4* __restrict__ hinges,
    const float* __restrict__ weight_arr,
    float* __restrict__ grad,
    float* __restrict__ total_out,
    int n_hinges)
{
    __shared__ float s_sum[256];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * 256 + tid;
    float e_val = 0.0f;
    if (idx < n_hinges) {
        const int4 h = hinges[idx];
        const Vec3 x0 = load_v3(x, h.x);
        const Vec3 x1 = load_v3(x, h.y);
        const Vec3 x2 = load_v3(x, h.z);
        const Vec3 x3 = load_v3(x, h.w);
        const Vec3 a = x2 - x0, b = x3 - x0, c = x3 - x1, d = x2 - x1;
        const Vec3 first = cross_v3(a, b);
        const Vec3 second = cross_v3(c, d);
        const Vec3 edge = x3 - x2;
        const float al = sqrtf(dot_v3(first, first));
        const float bl = sqrtf(dot_v3(second, second));
        const float el = sqrtf(dot_v3(edge, edge));
        if (al >= 1.0e-6f && bl >= 1.0e-6f && el >= 1.0e-6f) {
            const Vec3 n1 = first * (1.0f / al);
            const Vec3 n2 = second * (1.0f / bl);
            const Vec3 tangent = edge * (1.0f / el);
            const Vec3 cr = cross_v3(n1, n2);
            const float cosine = dot_v3(n1, n2);
            const float sine = dot_v3(tangent, cr);
            const float angle = atan2f(sine, cosine);
            const float w = weight_arr[idx];
            if constexpr (kAccumEnergy) {
                e_val = 0.5f * w * angle * angle;
            }
            const float scale = w * angle / (cosine * cosine + sine * sine);
            const float dc = -sine * scale;
            const float ds = cosine * scale;
            const Vec3 g1 = normal_deriv(n1, al, dc * n2 + ds * cross_v3(n2, tangent));
            const Vec3 g2 = normal_deriv(n2, bl, dc * n1 + ds * cross_v3(tangent, n1));
            const Vec3 ge = normal_deriv(tangent, el, ds * cr);
            const Vec3 ga = cross_v3(b, g1);
            const Vec3 gb = cross_v3(g1, a);
            const Vec3 gc = cross_v3(d, g2);
            const Vec3 gd = cross_v3(g2, c);
            atomic_add_v3(grad, h.x, make_v3(-ga.x - gb.x, -ga.y - gb.y, -ga.z - gb.z));
            atomic_add_v3(grad, h.y, make_v3(-gc.x - gd.x, -gc.y - gd.y, -gc.z - gd.z));
            atomic_add_v3(grad, h.z, ga + gd - ge);
            atomic_add_v3(grad, h.w, gb + gc + ge);
        }
    }
    if constexpr (kAccumEnergy) {
        s_sum[tid] = e_val;
        __syncthreads();
        for (int offset = 128; offset > 0; offset >>= 1) {
            if (tid < offset) s_sum[tid] += s_sum[tid + offset];
            __syncthreads();
        }
        if (tid == 0 && (s_sum[0] != 0.0f || !isfinite(s_sum[0]))) {
            atomicAdd(total_out, s_sum[0]);
        }
    }
}

__global__ void build_energy_qbounds_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ faces,
    const int32_t* __restrict__ edges,
    float radius,
    uint4* __restrict__ face_qb,
    uint4* __restrict__ edge_qb,
    int32_t* __restrict__ active_counts,
    int n_faces,
    int n_edges)
{
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx == 0) {
        active_counts[0] = 0;
        active_counts[1] = 0;
    }
    if (idx < n_faces) {
        const Vec3 a = load_v3(x, faces[idx * 3 + 0]);
        const Vec3 b = load_v3(x, faces[idx * 3 + 1]);
        const Vec3 c = load_v3(x, faces[idx * 3 + 2]);
        const Vec3 lo = {fminf(a.x, fminf(b.x, c.x)), fminf(a.y, fminf(b.y, c.y)), fminf(a.z, fminf(b.z, c.z))};
        const Vec3 hi = {fmaxf(a.x, fmaxf(b.x, c.x)), fmaxf(a.y, fmaxf(b.y, c.y)), fmaxf(a.z, fmaxf(b.z, c.z))};
        const float mag = fmaxf(1.0f, fmaxf(max_abs3(lo), max_abs3(hi)) + radius + 1.0f);
        const float pad = radius + 40.0f * sep_eps(mag) + 1.0e-6f * mag;
        const Vec3 p = {pad, pad, pad};
        face_qb[idx] = pack_qbox16(lo - p, hi + p);
    }
    if (idx < n_edges) {
        const Vec3 ea = load_v3(x, edges[idx * 2 + 0]);
        const Vec3 eb = load_v3(x, edges[idx * 2 + 1]);
        const Vec3 elo = {fminf(ea.x, eb.x), fminf(ea.y, eb.y), fminf(ea.z, eb.z)};
        const Vec3 ehi = {fmaxf(ea.x, eb.x), fmaxf(ea.y, eb.y), fmaxf(ea.z, eb.z)};
        const float emag = fmaxf(1.0f, fmaxf(max_abs3(elo), max_abs3(ehi)));
        const float epad = 0.5f * radius + 40.0f * sep_eps(emag) + 1.0e-6f * emag;
        const Vec3 ep = {epad, epad, epad};
        edge_qb[idx] = pack_qbox16(elo - ep, ehi + ep);
    }
}

__global__ void cull_energy_pairs_kernel(
    const float* __restrict__ x,
    const uint4* __restrict__ face_qb,
    const uint4* __restrict__ edge_qb,
    const int32_t* __restrict__ vertices,
    const int32_t* __restrict__ face_ids,
    const int32_t* __restrict__ first_edges,
    const int32_t* __restrict__ second_edges,
    const int32_t* __restrict__ pair_counts,
    int vt_cap,
    int ee_cap,
    int32_t* __restrict__ active_vt,
    int32_t* __restrict__ active_ee,
    int32_t* __restrict__ active_counts)
{
    __shared__ int32_t s_buf[256];
    __shared__ int s_cnt;
    __shared__ int s_base;

    const int tid = threadIdx.x;
    const int vt_count = (pair_counts != nullptr) ? pair_counts[0] : vt_cap;
    const int ee_count = (pair_counts != nullptr) ? pair_counts[1] : ee_cap;
    const int step = gridDim.x * 256;

    for (int base = blockIdx.x * 256; base < vt_count; base += step) {
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        const int pair = base + tid;
        if (pair < vt_count) {
            const Vec3 pt = load_v3(x, vertices[pair]);
            const uint4 pv = pack_qbox16(pt, pt);
            const uint4 fb = face_qb[face_ids[pair]];
            if (qbox16_overlaps(pv, fb)) {
                const int loc = atomicAdd(&s_cnt, 1);
                s_buf[loc] = pair;
            }
        }
        __syncthreads();
        const int n_hit = s_cnt;
        if (n_hit > 0) {
            if (tid == 0) s_base = atomicAdd(&active_counts[0], n_hit);
            __syncthreads();
            if (tid < n_hit) active_vt[s_base + tid] = s_buf[tid];
            __syncthreads();
        }
    }

    for (int base = blockIdx.x * 256; base < ee_count; base += step) {
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        const int row = base + tid;
        if (row < ee_count) {
            const uint4 b0 = edge_qb[first_edges[row]];
            const uint4 b1 = edge_qb[second_edges[row]];
            if (qbox16_overlaps(b0, b1)) {
                const int loc = atomicAdd(&s_cnt, 1);
                s_buf[loc] = row;
            }
        }
        __syncthreads();
        const int n_hit = s_cnt;
        if (n_hit > 0) {
            if (tid == 0) s_base = atomicAdd(&active_counts[1], n_hit);
            __syncthreads();
            if (tid < n_hit) active_ee[s_base + tid] = s_buf[tid];
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint4 expand_dat_qbox(const Vec3& lo, const Vec3& hi, float motion) {
    const float scale = fmaxf(1.0f, fmaxf(max_abs3(lo), max_abs3(hi)));
    const float extent = fmaxf(hi.x - lo.x, fmaxf(hi.y - lo.y, hi.z - lo.z));
    const float pad = (motion + 24.0f * sep_eps(scale) + 0.01f * extent) * kMarginScale + 1.0e-5f * scale;
    const Vec3 p = {pad, pad, pad};
    return pack_qbox16(lo - p, hi + p);
}

__global__ void dat_init_verts_kernel(
    const float* __restrict__ proposed,
    const float* __restrict__ origin,
    float* __restrict__ displacement,
    float* __restrict__ fractions,
    int32_t* __restrict__ refresh,
    int refresh_len,
    uint4* __restrict__ vert_qb,
    int32_t* __restrict__ active_counts,
    int n_verts)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i == 0) {
        refresh[0] = 0;
        if (refresh_len > 1) refresh[1] = 0;
        active_counts[0] = 0;
        active_counts[1] = 0;
    }
    if (i < n_verts) {
        const Vec3 p = load_v3(origin, i);
        const Vec3 prop = load_v3(proposed, i);
        const Vec3 d = prop - p;
        displacement[i * 3 + 0] = d.x;
        displacement[i * 3 + 1] = d.y;
        displacement[i * 3 + 2] = d.z;
        fractions[i] = 1.0f;
        vert_qb[i] = expand_dat_qbox(p, p, sqrtf(dot_v3(d, d)));
    }
}

__global__ void dat_build_prims_kernel(
    const float* __restrict__ origin,
    const float* __restrict__ displacement,
    const int32_t* __restrict__ faces,
    const int32_t* __restrict__ edges,
    uint4* __restrict__ face_qb,
    uint4* __restrict__ edge_qb,
    int n_faces,
    int n_edges)
{
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n_faces) {
        const int a = faces[idx * 3 + 0], b = faces[idx * 3 + 1], c = faces[idx * 3 + 2];
        const Vec3 pa = load_v3(origin, a), pb = load_v3(origin, b), pc = load_v3(origin, c);
        const Vec3 da = load_v3(displacement, a), db = load_v3(displacement, b), dc = load_v3(displacement, c);
        const Vec3 lo = {fminf(pa.x, fminf(pb.x, pc.x)), fminf(pa.y, fminf(pb.y, pc.y)), fminf(pa.z, fminf(pb.z, pc.z))};
        const Vec3 hi = {fmaxf(pa.x, fmaxf(pb.x, pc.x)), fmaxf(pa.y, fmaxf(pb.y, pc.y)), fmaxf(pa.z, fmaxf(pb.z, pc.z))};
        const float m2 = fmaxf(dot_v3(da, da), fmaxf(dot_v3(db, db), dot_v3(dc, dc)));
        face_qb[idx] = expand_dat_qbox(lo, hi, sqrtf(m2));
    }
    if (idx < n_edges) {
        const int ea = edges[idx * 2 + 0], eb = edges[idx * 2 + 1];
        const Vec3 pa = load_v3(origin, ea), pb = load_v3(origin, eb);
        const Vec3 da = load_v3(displacement, ea), db = load_v3(displacement, eb);
        const Vec3 lo = {fminf(pa.x, pb.x), fminf(pa.y, pb.y), fminf(pa.z, pb.z)};
        const Vec3 hi = {fmaxf(pa.x, pb.x), fmaxf(pa.y, pb.y), fmaxf(pa.z, pb.z)};
        const float m2 = fmaxf(dot_v3(da, da), dot_v3(db, db));
        edge_qb[idx] = expand_dat_qbox(lo, hi, sqrtf(m2));
    }
}

__global__ void cull_dat_pairs_kernel(
    const uint4* __restrict__ vert_qb,
    const uint4* __restrict__ face_qb,
    const uint4* __restrict__ edge_qb,
    const int32_t* __restrict__ vertex_ids,
    const int32_t* __restrict__ face_ids,
    const int32_t* __restrict__ edge_a,
    const int32_t* __restrict__ edge_b,
    const int32_t* __restrict__ pair_counts,
    int vt_cap,
    int ee_cap,
    int32_t* __restrict__ active_vt,
    int32_t* __restrict__ active_ee,
    int32_t* __restrict__ active_counts)
{
    __shared__ int32_t s_buf[256];
    __shared__ int s_cnt;
    __shared__ int s_base;

    const int tid = threadIdx.x;
    const int vt_count = (pair_counts != nullptr) ? pair_counts[0] : vt_cap;
    const int ee_count = (pair_counts != nullptr) ? pair_counts[1] : ee_cap;
    const int step = gridDim.x * 256;

    for (int base = blockIdx.x * 256; base < vt_count; base += step) {
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        const int pair = base + tid;
        if (pair < vt_count) {
            const uint4 vb = vert_qb[vertex_ids[pair]];
            const uint4 fb = face_qb[face_ids[pair]];
            if (qbox16_overlaps(vb, fb)) {
                const int loc = atomicAdd(&s_cnt, 1);
                s_buf[loc] = pair;
            }
        }
        __syncthreads();
        const int n_hit = s_cnt;
        if (n_hit > 0) {
            if (tid == 0) s_base = atomicAdd(&active_counts[0], n_hit);
            __syncthreads();
            if (tid < n_hit) active_vt[s_base + tid] = s_buf[tid];
            __syncthreads();
        }
    }

    for (int base = blockIdx.x * 256; base < ee_count; base += step) {
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        const int row = base + tid;
        if (row < ee_count) {
            const uint4 b0 = edge_qb[edge_a[row]];
            const uint4 b1 = edge_qb[edge_b[row]];
            if (qbox16_overlaps(b0, b1)) {
                const int loc = atomicAdd(&s_cnt, 1);
                s_buf[loc] = row;
            }
        }
        __syncthreads();
        const int n_hit = s_cnt;
        if (n_hit > 0) {
            if (tid == 0) s_base = atomicAdd(&active_counts[1], n_hit);
            __syncthreads();
            if (tid < n_hit) active_ee[s_base + tid] = s_buf[tid];
            __syncthreads();
        }
    }
}

}  // namespace

void musa_elasticity_gradient(
    torch::Tensor x,
    torch::Tensor faces,
    torch::Tensor dm,
    torch::Tensor area,
    torch::Tensor hinges,
    torch::Tensor bending_weight,
    double mu,
    double bulk,
    double slope,
    torch::Tensor gradient,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int n_faces = static_cast<int>(faces.size(0));
    const int n_hinges = static_cast<int>(hinges.size(0));
    if (n_faces > 0) {
        const unsigned int fg = static_cast<unsigned int>((n_faces + 255) / 256);
        stretching_grad_kernel<false><<<fg, 256, 0, stream>>>(
            x.data_ptr<float>(),
            faces.data_ptr<int32_t>(),
            reinterpret_cast<const float4*>(dm.data_ptr<float>()),
            area.data_ptr<float>(),
            static_cast<float>(mu),
            static_cast<float>(bulk),
            static_cast<float>(slope),
            gradient.data_ptr<float>(),
            nullptr,
            n_faces);
    }
    if (n_hinges > 0) {
        const unsigned int hg = static_cast<unsigned int>((n_hinges + 255) / 256);
        bending_grad_kernel<false><<<hg, 256, 0, stream>>>(
            x.data_ptr<float>(),
            reinterpret_cast<const int4*>(hinges.data_ptr<int32_t>()),
            bending_weight.data_ptr<float>(),
            gradient.data_ptr<float>(),
            nullptr,
            n_hinges);
    }
}

void musa_elasticity_total_and_grad(
    torch::Tensor x,
    torch::Tensor faces,
    torch::Tensor dm,
    torch::Tensor area,
    torch::Tensor hinges,
    torch::Tensor bending_weight,
    double mu,
    double bulk,
    double slope,
    torch::Tensor gradient,
    torch::Tensor total_out,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int n_faces = static_cast<int>(faces.size(0));
    const int n_hinges = static_cast<int>(hinges.size(0));
    float* tot_ptr = total_out.data_ptr<float>();
    if (n_faces > 0) {
        const unsigned int fg = static_cast<unsigned int>((n_faces + 255) / 256);
        stretching_grad_kernel<true><<<fg, 256, 0, stream>>>(
            x.data_ptr<float>(),
            faces.data_ptr<int32_t>(),
            reinterpret_cast<const float4*>(dm.data_ptr<float>()),
            area.data_ptr<float>(),
            static_cast<float>(mu),
            static_cast<float>(bulk),
            static_cast<float>(slope),
            gradient.data_ptr<float>(),
            tot_ptr,
            n_faces);
    }
    if (n_hinges > 0) {
        const unsigned int hg = static_cast<unsigned int>((n_hinges + 255) / 256);
        bending_grad_kernel<true><<<hg, 256, 0, stream>>>(
            x.data_ptr<float>(),
            reinterpret_cast<const int4*>(hinges.data_ptr<int32_t>()),
            bending_weight.data_ptr<float>(),
            gradient.data_ptr<float>(),
            tot_ptr,
            n_hinges);
    }
}

void musa_energy_build_and_cull(
    torch::Tensor x,
    torch::Tensor faces,
    torch::Tensor edges,
    double radius,
    torch::Tensor face_qbounds,
    torch::Tensor edge_qbounds,
    torch::Tensor vertices,
    torch::Tensor face_ids,
    torch::Tensor first_edges,
    torch::Tensor second_edges,
    torch::Tensor pair_counts,
    bool has_pair_counts,
    torch::Tensor active_vt,
    torch::Tensor active_ee,
    torch::Tensor active_counts,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int vt_cap = static_cast<int>(vertices.numel());
    const int ee_cap = static_cast<int>(first_edges.numel());
    if (vt_cap == 0 && ee_cap == 0) return;
    const int nf = (vt_cap > 0) ? static_cast<int>(faces.size(0)) : 0;
    const int ne = (ee_cap > 0) ? static_cast<int>(edges.size(0)) : 0;
    const int prim_n = std::max(std::max(nf, ne), 1);
    uint4* fqb = reinterpret_cast<uint4*>(face_qbounds.data_ptr<int32_t>());
    uint4* eqb = reinterpret_cast<uint4*>(edge_qbounds.data_ptr<int32_t>());
    build_energy_qbounds_kernel<<<static_cast<unsigned int>((prim_n + 255) / 256), 256, 0, stream>>>(
        x.data_ptr<float>(),
        faces.data_ptr<int32_t>(),
        edges.data_ptr<int32_t>(),
        static_cast<float>(radius),
        fqb, eqb,
        active_counts.data_ptr<int32_t>(),
        nf, ne);

    const int max_cap = std::max(vt_cap, ee_cap);
    const unsigned int cull_blocks = static_cast<unsigned int>(std::min((max_cap + 255) / 256, 1024));
    cull_energy_pairs_kernel<<<cull_blocks, 256, 0, stream>>>(
        x.data_ptr<float>(),
        fqb, eqb,
        vertices.data_ptr<int32_t>(),
        face_ids.data_ptr<int32_t>(),
        first_edges.data_ptr<int32_t>(),
        second_edges.data_ptr<int32_t>(),
        has_pair_counts ? pair_counts.data_ptr<int32_t>() : nullptr,
        vt_cap, ee_cap,
        active_vt.data_ptr<int32_t>(),
        active_ee.data_ptr<int32_t>(),
        active_counts.data_ptr<int32_t>());
}

void musa_dat_init_and_cull(
    torch::Tensor proposed,
    torch::Tensor origin,
    torch::Tensor displacement,
    torch::Tensor fractions,
    torch::Tensor refresh,
    torch::Tensor faces,
    torch::Tensor edges,
    torch::Tensor vert_qbounds,
    torch::Tensor face_qbounds,
    torch::Tensor edge_qbounds,
    torch::Tensor vertex_ids,
    torch::Tensor face_ids,
    torch::Tensor edge_a,
    torch::Tensor edge_b,
    torch::Tensor pair_counts,
    bool has_pair_counts,
    torch::Tensor active_vt,
    torch::Tensor active_ee,
    torch::Tensor active_counts,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int n_verts = static_cast<int>(origin.size(0));
    const int vt_cap = static_cast<int>(vertex_ids.numel());
    const int ee_cap = static_cast<int>(edge_a.numel());
    uint4* vqb = reinterpret_cast<uint4*>(vert_qbounds.data_ptr<int32_t>());
    uint4* fqb = reinterpret_cast<uint4*>(face_qbounds.data_ptr<int32_t>());
    uint4* eqb = reinterpret_cast<uint4*>(edge_qbounds.data_ptr<int32_t>());

    dat_init_verts_kernel<<<static_cast<unsigned int>((std::max(n_verts, 1) + 255) / 256), 256, 0, stream>>>(
        proposed.data_ptr<float>(),
        origin.data_ptr<float>(),
        displacement.data_ptr<float>(),
        fractions.data_ptr<float>(),
        refresh.data_ptr<int32_t>(),
        static_cast<int>(refresh.numel()),
        vqb,
        active_counts.data_ptr<int32_t>(),
        n_verts);

    if (vt_cap == 0 && ee_cap == 0) return;
    const int nf = (vt_cap > 0) ? static_cast<int>(faces.size(0)) : 0;
    const int ne = (ee_cap > 0) ? static_cast<int>(edges.size(0)) : 0;
    const int prim_n = std::max(nf, ne);
    if (prim_n > 0) {
        dat_build_prims_kernel<<<static_cast<unsigned int>((prim_n + 255) / 256), 256, 0, stream>>>(
            origin.data_ptr<float>(),
            displacement.data_ptr<float>(),
            faces.data_ptr<int32_t>(),
            edges.data_ptr<int32_t>(),
            fqb, eqb,
            nf, ne);
    }
    const int max_cap = std::max(vt_cap, ee_cap);
    const unsigned int cull_blocks = static_cast<unsigned int>(std::min((max_cap + 255) / 256, 1024));
    cull_dat_pairs_kernel<<<cull_blocks, 256, 0, stream>>>(
        vqb, fqb, eqb,
        vertex_ids.data_ptr<int32_t>(),
        face_ids.data_ptr<int32_t>(),
        edge_a.data_ptr<int32_t>(),
        edge_b.data_ptr<int32_t>(),
        has_pair_counts ? pair_counts.data_ptr<int32_t>() : nullptr,
        vt_cap, ee_cap,
        active_vt.data_ptr<int32_t>(),
        active_ee.data_ptr<int32_t>(),
        active_counts.data_ptr<int32_t>());
}
"""


def load_musa_cull_ext():
    global _CULL_EXT_CACHE
    if _CULL_EXT_CACHE is not None:
        return _CULL_EXT_CACHE

    digest = hashlib.sha256((_CPP_SRC + _MUSA_SRC).encode("utf-8")).hexdigest()[:12]
    ext_name = f"nedo_musa_cull_{digest}"
    build_dir = Path(os.environ.get("NEDO_MUSA_EXT_CACHE", Path.home() / ".cache" / "nedo_musa_ext")) / ext_name
    so_path = build_dir / f"{ext_name}.so"
    if so_path.exists():
        spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _CULL_EXT_CACHE = module
            return _CULL_EXT_CACHE

    from torch_musa.utils.musa_extension import load_inline

    if "TORCH_MUSA_ARCH_LIST" not in os.environ and torch.musa.is_available():
        props = torch.musa.get_device_properties(torch.musa.current_device())
        os.environ["TORCH_MUSA_ARCH_LIST"] = f"{props.major}.{props.minor}"
    build_dir.mkdir(parents=True, exist_ok=True)
    _CULL_EXT_CACHE = load_inline(
        name=ext_name,
        cpp_sources=[_CPP_SRC],
        musa_sources=[_MUSA_SRC],
        functions=[
            "musa_elasticity_gradient",
            "musa_elasticity_total_and_grad",
            "musa_energy_build_and_cull",
            "musa_dat_init_and_cull",
        ],
        build_directory=str(build_dir),
        extra_cflags=["-O3"],
        extra_musa_cflags=["-O3"],
        verbose=False,
    )
    return _CULL_EXT_CACHE
