"""Native MUSA C++ physical energy, TetEnergy, DAT narrowphase, cross-contact, and 16-bit AABB culling.

All hot per-iteration solver kernels on MUSA run through this single `mcc -O3` extension with
`__launch_bounds__(256, 2)` register caps, unrolled scalar geometry (eliminating Warp `wp.mat33` /
`wp.vec4i` dynamic-index stack spills on `mp_22`'s 128-lane hardware warps), and single-instruction
hardware `int32` `atomicMin` on `[0, 1]` IEEE-754 TOI fractions:

1. `musa_physical_gradient` / `musa_physical_total_and_grad`:
   inertia + gravity + multi-shape body contact/friction + stretching + hinge bending +
   16-bit quantized-AABB-culled cloth VT/EE contact & friction in a single C++ call.
2. `musa_tet_gradient` / `musa_tet_energy`:
   Stable Neo-Hookean tetrahedral elasticity (`squishy-ball`, `teapot-random`, `beam-*`, `twist`).
3. `musa_dat_project`:
   full Divide-and-Truncate (DAT) step (16-bit swept-AABB culling + register-only VT/EE separator
   certification + TOI truncation + trust-region budget check) in a single C++ call.
4. `musa_cross_contact_gradient` / `musa_cross_contact_value`:
   bipartite cloth-body contact & friction for two-way `JointBody` coupling (`kick`).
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

void musa_physical_gradient(
    torch::Tensor x,
    torch::Tensor inertial,
    torch::Tensor current,
    torch::Tensor mass,
    double dt,
    double gravity,
    torch::Tensor body_points,
    torch::Tensor body_disp,
    torch::Tensor body_normals,
    int64_t n_body_shapes,
    double body_radius,
    double body_k,
    double body_friction,
    double friction_eps,
    bool has_cloth_elasticity,
    torch::Tensor faces,
    torch::Tensor dm,
    torch::Tensor area,
    torch::Tensor hinges,
    torch::Tensor bending_weight,
    double mu,
    double bulk,
    double slope,
    torch::Tensor edges,
    double cloth_radius,
    double cloth_k,
    double cloth_friction,
    double edge_eps,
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
    int64_t narrow_max_threads,
    torch::Tensor gradient,
    int64_t stream_ptr);

void musa_physical_total_and_grad(
    torch::Tensor x,
    torch::Tensor inertial,
    torch::Tensor current,
    torch::Tensor mass,
    double dt,
    double gravity,
    torch::Tensor body_points,
    torch::Tensor body_disp,
    torch::Tensor body_normals,
    int64_t n_body_shapes,
    double body_radius,
    double body_k,
    double body_friction,
    double friction_eps,
    bool has_cloth_elasticity,
    torch::Tensor faces,
    torch::Tensor dm,
    torch::Tensor area,
    torch::Tensor hinges,
    torch::Tensor bending_weight,
    double mu,
    double bulk,
    double slope,
    torch::Tensor edges,
    double cloth_radius,
    double cloth_k,
    double cloth_friction,
    double edge_eps,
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
    int64_t narrow_max_threads,
    torch::Tensor gradient,
    torch::Tensor values_row,
    int64_t stream_ptr);

void musa_tet_gradient(
    torch::Tensor x,
    torch::Tensor tets,
    torch::Tensor dm_inv,
    torch::Tensor volume,
    double mu,
    double lam,
    torch::Tensor gradient,
    int64_t stream_ptr);

void musa_tet_energy(
    torch::Tensor x,
    torch::Tensor tets,
    torch::Tensor dm_inv,
    torch::Tensor volume,
    double mu,
    double lam,
    torch::Tensor total_out,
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

void musa_dat_project(
    torch::Tensor reference,
    torch::Tensor proposed,
    torch::Tensor origin,
    torch::Tensor displacement,
    torch::Tensor fractions,
    torch::Tensor positions_out,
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
    double gamma,
    double radius,
    double refresh_radius,
    int64_t moved_start,
    int64_t narrow_max_threads,
    int64_t stream_ptr);

void musa_cross_contact_gradient(
    torch::Tensor current,
    torch::Tensor previous,
    torch::Tensor faces,
    torch::Tensor edges,
    torch::Tensor vertices,
    torch::Tensor face_ids,
    torch::Tensor first_edges,
    torch::Tensor second_edges,
    int64_t cloth_vertices,
    double radius,
    double stiffness,
    double friction,
    double smoothing,
    double edge_epsilon,
    torch::Tensor output,
    int64_t stream_ptr);

void musa_cross_contact_value(
    torch::Tensor current,
    torch::Tensor previous,
    torch::Tensor faces,
    torch::Tensor edges,
    torch::Tensor vertices,
    torch::Tensor face_ids,
    torch::Tensor first_edges,
    torch::Tensor second_edges,
    int64_t cloth_vertices,
    double radius,
    double stiffness,
    double friction,
    double smoothing,
    double edge_epsilon,
    torch::Tensor total_out,
    int64_t stream_ptr);
"""

_MUSA_SRC = r"""
#include <torch/extension.h>
#include <musa_runtime.h>
#include <algorithm>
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
__device__ __forceinline__ Vec3 vmin_v3(const Vec3& a, const Vec3& b) {
    return {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)};
}
__device__ __forceinline__ Vec3 vmax_v3(const Vec3& a, const Vec3& b) {
    return {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)};
}
__device__ __forceinline__ Vec3 load_v3(const float* __restrict__ x, int idx) {
    const int base = idx * 3;
    return {x[base + 0], x[base + 1], x[base + 2]};
}
__device__ __forceinline__ void store_v3(float* __restrict__ out, int idx, const Vec3& v) {
    const int base = idx * 3;
    out[base + 0] = v.x;
    out[base + 1] = v.y;
    out[base + 2] = v.z;
}
__device__ __forceinline__ void atomic_add_v3(float* __restrict__ out, int idx, const Vec3& g) {
    const int base = idx * 3;
    atomicAdd(&out[base + 0], g.x);
    atomicAdd(&out[base + 1], g.y);
    atomicAdd(&out[base + 2], g.z);
}

// Single-instruction hardware int32 atomicMin on non-negative IEEE-754 floats (e.g. TOI in [0, 1]).
__device__ __forceinline__ void atomic_min_nonneg_f32(float* addr, float val) {
    if (val >= 0.0f) {
        atomicMin(reinterpret_cast<int32_t*>(addr), __float_as_int(val));
    }
}

__device__ __forceinline__ float clamp01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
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

// --- Zero-spill register-only closest-point primitives ---

__device__ __forceinline__ void tri_closest_pt(
    const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& p,
    Vec3& out_closest, Vec3& out_bary)
{
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 normal = cross_v3(ab, ac);
    const float area_sq = dot_v3(normal, normal);
    if (area_sq > 0.0f) {
        const Vec3 ap = p - a;
        const float inv_a2 = 1.0f / area_sq;
        const float v = dot_v3(cross_v3(ap, ac), normal) * inv_a2;
        const float w = dot_v3(cross_v3(ab, ap), normal) * inv_a2;
        const float u = 1.0f - v - w;
        if (fminf(u, fminf(v, w)) >= 0.0f) {
            out_closest = a + v * ab + w * ac;
            out_bary = make_v3(u, v, w);
            return;
        }
    }

    Vec3 best_pt = a;
    Vec3 best_bary = make_v3(1.0f, 0.0f, 0.0f);
    float best_d2 = dot_v3(p - a, p - a);

    // Edge 0: a -> b
    {
        const float l2 = dot_v3(ab, ab);
        if (l2 > 0.0f) {
            const float t = clamp01(dot_v3(p - a, ab) / l2);
            const Vec3 pt = a + t * ab;
            const float d2 = dot_v3(p - pt, p - pt);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_pt = pt;
                best_bary = make_v3(1.0f - t, t, 0.0f);
            }
        }
    }
    // Edge 1: b -> c
    {
        const Vec3 bc = c - b;
        const float l2 = dot_v3(bc, bc);
        if (l2 > 0.0f) {
            const float t = clamp01(dot_v3(p - b, bc) / l2);
            const Vec3 pt = b + t * bc;
            const float d2 = dot_v3(p - pt, p - pt);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_pt = pt;
                best_bary = make_v3(0.0f, 1.0f - t, t);
            }
        }
    }
    // Edge 2: c -> a
    {
        const Vec3 ca = a - c;
        const float l2 = dot_v3(ca, ca);
        if (l2 > 0.0f) {
            const float t = clamp01(dot_v3(p - c, ca) / l2);
            const Vec3 pt = c + t * ca;
            const float d2 = dot_v3(p - pt, p - pt);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_pt = pt;
                best_bary = make_v3(t, 0.0f, 1.0f - t);
            }
        }
    }
    out_closest = best_pt;
    out_bary = best_bary;
}

__device__ __forceinline__ void edge_edge_closest_st(
    const Vec3& p1, const Vec3& q1, const Vec3& p2, const Vec3& q2, float eps,
    float& out_s, float& out_t)
{
    const Vec3 d1 = q1 - p1;
    const Vec3 d2 = q2 - p2;
    const Vec3 r = p1 - p2;
    const float a = dot_v3(d1, d1);
    const float e = dot_v3(d2, d2);
    const float f = dot_v3(d2, r);

    if (a <= eps && e <= eps) {
        out_s = 0.0f;
        out_t = 0.0f;
        return;
    }
    if (a <= eps) {
        out_s = 0.0f;
        out_t = f / e;
        return;
    }
    const float c = dot_v3(d1, r);
    if (e <= eps) {
        out_s = clamp01(-c / a);
        out_t = 0.0f;
        return;
    }
    const float b = dot_v3(d1, d2);
    const float denom = a * e - b * b;
    float s = (denom != 0.0f) ? clamp01((b * f - c * e) / denom) : 0.0f;
    float t = (b * s + f) / e;
    if (t < 0.0f) {
        t = 0.0f;
        s = clamp01(-c / a);
    } else if (t > 1.0f) {
        t = 1.0f;
        s = clamp01((b - c) / a);
    }
    out_s = s;
    out_t = t;
}

__device__ __forceinline__ void contact_potential_eval(
    float distance, float radius, float stiffness, float& out_value, float& out_load)
{
    const float pen = fmaxf(radius - distance, 0.0f);
    const float load = stiffness * (pen / radius) * pen;
    out_value = load * pen * (1.0f / 3.0f);
    out_load = load;
}

__device__ __forceinline__ void friction_work_eval(
    const Vec3& relative, const Vec3& normal, float load, float epsilon,
    float& out_value, Vec3& out_grad)
{
    const Vec3 tangent = relative - dot_v3(relative, normal) * normal;
    const float dist = sqrtf(dot_v3(tangent, tangent));
    const float ratio = fminf(dist / epsilon, 1.0f);
    float value = load * (dist - epsilon * (1.0f / 3.0f));
    float deriv = load;
    if (dist < epsilon) {
        value = load * dist * ratio * (1.0f - ratio * (1.0f / 3.0f));
        deriv = load * ratio * (2.0f - ratio);
    }
    Vec3 grad = make_v3(0.0f, 0.0f, 0.0f);
    if (dist > 0.0f) {
        grad = (deriv / dist) * tangent;
        grad = grad - dot_v3(grad, normal) * normal;
    }
    out_value = value;
    out_grad = grad;
}

// --- Vertex inertia + gravity + multi-shape body contact/friction ---

template <bool kAccumEnergy>
__global__ __launch_bounds__(256, 2) void vertex_grad_kernel(
    const float* __restrict__ x,
    const float* __restrict__ inertial,
    const float* __restrict__ current,
    const float* __restrict__ mass,
    float inv_dt2,
    float gravity,
    const float* __restrict__ body_points,
    const float* __restrict__ body_disp,
    const float* __restrict__ body_normals,
    int n_shapes,
    float body_radius,
    float body_k,
    float body_friction,
    float epsilon,
    float* __restrict__ grad,
    float* __restrict__ values_row,
    int n_verts)
{
    __shared__ float s_sum[256];
    const int tid = threadIdx.x;
    const int i = blockIdx.x * 256 + tid;
    float e_sum = 0.0f;
    if (i < n_verts) {
        const Vec3 xi = load_v3(x, i);
        const Vec3 disp = xi - load_v3(inertial, i);
        const float m = mass[i];
        if constexpr (kAccumEnergy) {
            e_sum = 0.5f * m * dot_v3(disp, disp) * inv_dt2 + gravity * m * xi.y;
        }
        Vec3 total = (m * inv_dt2) * disp;
        total.y += gravity * m;
        if (n_shapes > 0) {
            const Vec3 cur_i = load_v3(current, i);
            const int base_s = i * n_shapes;
            for (int s = 0; s < n_shapes; ++s) {
                const int idx_s = base_s + s;
                const Vec3 normal = load_v3(body_normals, idx_s);
                const float gap = dot_v3(xi - load_v3(body_points, idx_s), normal);
                float c_val, load;
                contact_potential_eval(gap, body_radius, body_k, c_val, load);
                if (load > 0.0f) {
                    total = total - load * normal;
                    const Vec3 rel = (xi - cur_i) - load_v3(body_disp, idx_s);
                    float f_val;
                    Vec3 f_grad;
                    friction_work_eval(rel, normal, body_friction * load, epsilon, f_val, f_grad);
                    total = total + f_grad;
                    if constexpr (kAccumEnergy) {
                        e_sum += c_val + f_val;
                    }
                }
            }
        }
        store_v3(grad, i, total);
    }
    if constexpr (kAccumEnergy) {
        s_sum[tid] = e_sum;
        __syncthreads();
        for (int offset = 128; offset > 0; offset >>= 1) {
            if (tid < offset) s_sum[tid] += s_sum[tid + offset];
            __syncthreads();
        }
        if (tid == 0 && (s_sum[0] != 0.0f || !isfinite(s_sum[0]))) {
            atomicAdd(values_row, s_sum[0]);
        }
    }
}

// --- Cloth stretching & bending elasticity ---

template <bool kAccumEnergy>
__global__ __launch_bounds__(256, 2) void stretching_grad_kernel(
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
        const float4 d = dm[idx];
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
__global__ __launch_bounds__(256, 2) void bending_grad_kernel(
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

// --- Tetrahedral Stable Neo-Hookean elasticity ---

__global__ __launch_bounds__(256, 2) void tet_gradient_kernel(
    const float* __restrict__ x,
    const int4* __restrict__ tets,
    const float* __restrict__ dm_inv,
    const float* __restrict__ volume,
    float mu,
    float lam,
    float* __restrict__ grad,
    int n_tets)
{
    const int t = blockIdx.x * 256 + threadIdx.x;
    if (t >= n_tets) return;

    const int4 idx = tets[t];
    const Vec3 xi = load_v3(x, idx.x);
    const Vec3 d0 = load_v3(x, idx.y) - xi;
    const Vec3 d1 = load_v3(x, idx.z) - xi;
    const Vec3 d2 = load_v3(x, idx.w) - xi;

    const float* m = dm_inv + t * 9;
    const float m00 = m[0], m01 = m[1], m02 = m[2];
    const float m10 = m[3], m11 = m[4], m12 = m[5];
    const float m20 = m[6], m21 = m[7], m22 = m[8];

    const Vec3 f0 = d0 * m00 + d1 * m10 + d2 * m20;
    const Vec3 f1 = d0 * m01 + d1 * m11 + d2 * m21;
    const Vec3 f2 = d0 * m02 + d1 * m12 + d2 * m22;

    const Vec3 c0 = cross_v3(f1, f2);
    const Vec3 c1 = cross_v3(f2, f0);
    const Vec3 c2 = cross_v3(f0, f1);

    const float pressure = lam * (dot_v3(f0, c0) - 1.0f - mu / lam);
    const Vec3 s0 = mu * f0 + pressure * c0;
    const Vec3 s1 = mu * f1 + pressure * c1;
    const Vec3 s2 = mu * f2 + pressure * c2;

    const float vol = volume[t];
    const Vec3 gj = vol * (s0 * m00 + s1 * m01 + s2 * m02);
    const Vec3 gk = vol * (s0 * m10 + s1 * m11 + s2 * m12);
    const Vec3 gl = vol * (s0 * m20 + s1 * m21 + s2 * m22);

    atomic_add_v3(grad, idx.x, make_v3(-gj.x - gk.x - gl.x, -gj.y - gk.y - gl.y, -gj.z - gk.z - gl.z));
    atomic_add_v3(grad, idx.y, gj);
    atomic_add_v3(grad, idx.z, gk);
    atomic_add_v3(grad, idx.w, gl);
}

__global__ __launch_bounds__(256, 2) void tet_energy_kernel(
    const float* __restrict__ x,
    const int4* __restrict__ tets,
    const float* __restrict__ dm_inv,
    const float* __restrict__ volume,
    float mu,
    float lam,
    float* __restrict__ total_out,
    int n_tets)
{
    __shared__ float s_sum[256];
    const int tid = threadIdx.x;
    const int t = blockIdx.x * 256 + tid;
    float e_val = 0.0f;
    if (t < n_tets) {
        const int4 idx = tets[t];
        const Vec3 xi = load_v3(x, idx.x);
        const Vec3 d0 = load_v3(x, idx.y) - xi;
        const Vec3 d1 = load_v3(x, idx.z) - xi;
        const Vec3 d2 = load_v3(x, idx.w) - xi;
        const float* m = dm_inv + t * 9;
        const Vec3 f0 = d0 * m[0] + d1 * m[3] + d2 * m[6];
        const Vec3 f1 = d0 * m[1] + d1 * m[4] + d2 * m[7];
        const Vec3 f2 = d0 * m[2] + d1 * m[5] + d2 * m[8];
        const Vec3 c0 = cross_v3(f1, f2);
        const float stretch = dot_v3(f0, c0) - 1.0f - mu / lam;
        const float invar = dot_v3(f0, f0) + dot_v3(f1, f1) + dot_v3(f2, f2);
        e_val = volume[t] * (0.5f * mu * (invar - 3.0f) + 0.5f * lam * stretch * stretch - 0.5f * mu * mu / lam);
    }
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

// --- Cloth VT/EE contact broadphase culling & register-only narrowphase ---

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
        const Vec3 lo = vmin_v3(a, vmin_v3(b, c));
        const Vec3 hi = vmax_v3(a, vmax_v3(b, c));
        const float mag = fmaxf(1.0f, fmaxf(max_abs3(lo), max_abs3(hi)) + radius + 1.0f);
        const float pad = radius + 40.0f * sep_eps(mag) + 1.0e-6f * mag;
        const Vec3 p = {pad, pad, pad};
        face_qb[idx] = pack_qbox16(lo - p, hi + p);
    }
    if (idx < n_edges) {
        const Vec3 ea = load_v3(x, edges[idx * 2 + 0]);
        const Vec3 eb = load_v3(x, edges[idx * 2 + 1]);
        const Vec3 elo = vmin_v3(ea, eb);
        const Vec3 ehi = vmax_v3(ea, eb);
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

__device__ __forceinline__ bool vt_cull_and_closest(
    const Vec3& point, const Vec3& a, const Vec3& b, const Vec3& c, float radius,
    Vec3& out_sep, Vec3& out_bary)
{
    const Vec3 lo = vmin_v3(a, vmin_v3(b, c));
    const Vec3 hi = vmax_v3(a, vmax_v3(b, c));
    const float mag = fmaxf(1.0f, fmaxf(max_abs3(point), fmaxf(max_abs3(lo), max_abs3(hi))));
    const float cutoff = radius + 40.0f * sep_eps(mag);
    const Vec3 gap = vmax_v3(vmax_v3(lo - point, point - hi), make_v3(0.0f, 0.0f, 0.0f));
    if (dot_v3(gap, gap) > cutoff * cutoff) return false;

    const Vec3 ab = b - a, ac = c - a, bc = c - b;
    const Vec3 axis = cross_v3(ab, ac);
    const float axis_sq = dot_v3(axis, axis);
    const float edge_sq = fmaxf(dot_v3(ab, ab), fmaxf(dot_v3(ac, ac), dot_v3(bc, bc)));
    const float pt_ax = dot_v3(point - a, axis);
    const float b_ax = dot_v3(ab, axis), c_ax = dot_v3(ac, axis);
    const float lo_ax = fminf(0.0f, fminf(b_ax, c_ax));
    const float hi_ax = fmaxf(0.0f, fmaxf(b_ax, c_ax));
    const float sep_ax = fmaxf(0.0f, fmaxf(lo_ax - pt_ax, pt_ax - hi_ax));
    if (axis_sq > 1.0e-6f * edge_sq * edge_sq && sep_ax * sep_ax > cutoff * cutoff * axis_sq) {
        return false;
    }
    Vec3 closest;
    tri_closest_pt(a, b, c, point, closest, out_bary);
    out_sep = point - closest;
    return true;
}

__device__ __forceinline__ bool ee_cull_and_closest(
    const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d, float radius, float edge_eps,
    Vec3& out_sep, float& out_s, float& out_t)
{
    const Vec3 lo1 = vmin_v3(a, b), hi1 = vmax_v3(a, b);
    const Vec3 lo2 = vmin_v3(c, d), hi2 = vmax_v3(c, d);
    float mag = fmaxf(1.0f, fmaxf(max_abs3(lo1), max_abs3(hi1)));
    mag = fmaxf(mag, fmaxf(max_abs3(lo2), max_abs3(hi2)));
    const float cutoff = radius + 40.0f * sep_eps(mag);
    const Vec3 gap = vmax_v3(vmax_v3(lo1 - hi2, lo2 - hi1), make_v3(0.0f, 0.0f, 0.0f));
    if (dot_v3(gap, gap) > cutoff * cutoff) return false;

    const Vec3 ab = b - a, cd = d - c;
    const Vec3 axis = cross_v3(ab, cd);
    const float axis_sq = dot_v3(axis, axis);
    const float b_ax = dot_v3(ab, axis);
    const float c_ax = dot_v3(c - a, axis), d_ax = dot_v3(d - a, axis);
    const float sep_ax = fmaxf(0.0f, fmaxf(fminf(0.0f, b_ax) - fmaxf(c_ax, d_ax),
                                           fminf(c_ax, d_ax) - fmaxf(0.0f, b_ax)));
    if (axis_sq > 1.0e-8f * dot_v3(ab, ab) * dot_v3(cd, cd) && sep_ax * sep_ax > cutoff * cutoff * axis_sq) {
        return false;
    }
    edge_edge_closest_st(a, b, c, d, edge_eps, out_s, out_t);
    out_sep = (a + out_s * ab) - (c + out_t * cd);
    return true;
}

template <bool kAccumEnergy>
__device__ __forceinline__ void apply_cloth_pair_4(
    const Vec3& sep,
    int i0, int i1, int i2, int i3,
    float w0, float w1, float w2, float w3,
    const Vec3& x0, const Vec3& x1, const Vec3& x2, const Vec3& x3,
    const float* __restrict__ current,
    float radius, float stiffness, float friction, float epsilon,
    float* __restrict__ grad, float& io_energy)
{
    const float dist = sqrtf(dot_v3(sep, sep));
    if (!isfinite(dist)) {
        if constexpr (kAccumEnergy) io_energy += dist;
        return;
    }
    if (dist >= radius) return;
    float c_val, load;
    contact_potential_eval(dist, radius, stiffness, c_val, load);
    Vec3 normal = make_v3(0.0f, 0.0f, 0.0f);
    if (dist > 0.0f) {
        normal = sep * (1.0f / dist);
    } else {
        load = 0.0f;
    }
    const Vec3 rel = w0 * (x0 - load_v3(current, i0))
                   + w1 * (x1 - load_v3(current, i1))
                   + w2 * (x2 - load_v3(current, i2))
                   + w3 * (x3 - load_v3(current, i3));
    float f_val;
    Vec3 slip_grad;
    friction_work_eval(rel, normal, friction * load, epsilon, f_val, slip_grad);
    if constexpr (kAccumEnergy) {
        io_energy += c_val + f_val;
    }
    const Vec3 force = slip_grad - load * normal;
    atomic_add_v3(grad, i0, w0 * force);
    atomic_add_v3(grad, i1, w1 * force);
    atomic_add_v3(grad, i2, w2 * force);
    atomic_add_v3(grad, i3, w3 * force);
}

template <bool kAccumEnergy>
__global__ __launch_bounds__(256, 2) void cloth_vt_grad_kernel(
    const float* __restrict__ x,
    const float* __restrict__ current,
    const int32_t* __restrict__ faces,
    const int32_t* __restrict__ vertices,
    const int32_t* __restrict__ face_ids,
    float radius,
    float stiffness,
    float friction,
    float epsilon,
    const int32_t* __restrict__ active_vt,
    const int32_t* __restrict__ active_counts,
    float* __restrict__ grad,
    float* __restrict__ values_row)
{
    __shared__ float s_sum[256];
    const int tid = threadIdx.x;
    const int count = active_counts[0];
    const int stride = gridDim.x * 256;
    float e_acc = 0.0f;
    for (int idx = blockIdx.x * 256 + tid; idx < count; idx += stride) {
        const int pair = active_vt[idx];
        const int i0 = vertices[pair];
        const int f = face_ids[pair];
        const int i1 = faces[f * 3 + 0], i2 = faces[f * 3 + 1], i3 = faces[f * 3 + 2];
        const Vec3 x0 = load_v3(x, i0), x1 = load_v3(x, i1), x2 = load_v3(x, i2), x3 = load_v3(x, i3);
        Vec3 sep, bary;
        if (vt_cull_and_closest(x0, x1, x2, x3, radius, sep, bary)) {
            apply_cloth_pair_4<kAccumEnergy>(
                sep, i0, i1, i2, i3, 1.0f, -bary.x, -bary.y, -bary.z,
                x0, x1, x2, x3, current, radius, stiffness, friction, epsilon, grad, e_acc);
        }
    }
    if constexpr (kAccumEnergy) {
        s_sum[tid] = e_acc;
        __syncthreads();
        for (int offset = 128; offset > 0; offset >>= 1) {
            if (tid < offset) s_sum[tid] += s_sum[tid + offset];
            __syncthreads();
        }
        if (tid == 0 && (s_sum[0] != 0.0f || !isfinite(s_sum[0]))) {
            atomicAdd(values_row, s_sum[0]);
        }
    }
}

template <bool kAccumEnergy>
__global__ __launch_bounds__(256, 2) void cloth_ee_grad_kernel(
    const float* __restrict__ x,
    const float* __restrict__ current,
    const int32_t* __restrict__ edges,
    const int32_t* __restrict__ first_edges,
    const int32_t* __restrict__ second_edges,
    float radius,
    float stiffness,
    float friction,
    float epsilon,
    float edge_eps,
    const int32_t* __restrict__ active_ee,
    const int32_t* __restrict__ active_counts,
    float* __restrict__ grad,
    float* __restrict__ values_row)
{
    __shared__ float s_sum[256];
    const int tid = threadIdx.x;
    const int count = active_counts[1];
    const int stride = gridDim.x * 256;
    float e_acc = 0.0f;
    for (int idx = blockIdx.x * 256 + tid; idx < count; idx += stride) {
        const int row = active_ee[idx];
        const int ea = first_edges[row], eb = second_edges[row];
        const int i0 = edges[ea * 2 + 0], i1 = edges[ea * 2 + 1];
        const int i2 = edges[eb * 2 + 0], i3 = edges[eb * 2 + 1];
        const Vec3 x0 = load_v3(x, i0), x1 = load_v3(x, i1), x2 = load_v3(x, i2), x3 = load_v3(x, i3);
        Vec3 sep; float s, t;
        if (ee_cull_and_closest(x0, x1, x2, x3, radius, edge_eps, sep, s, t)) {
            apply_cloth_pair_4<kAccumEnergy>(
                sep, i0, i1, i2, i3, 1.0f - s, s, t - 1.0f, -t,
                x0, x1, x2, x3, current, radius, stiffness, friction, epsilon, grad, e_acc);
        }
    }
    if constexpr (kAccumEnergy) {
        s_sum[tid] = e_acc;
        __syncthreads();
        for (int offset = 128; offset > 0; offset >>= 1) {
            if (tid < offset) s_sum[tid] += s_sum[tid + offset];
            __syncthreads();
        }
        if (tid == 0 && (s_sum[0] != 0.0f || !isfinite(s_sum[0]))) {
            atomicAdd(values_row, s_sum[0]);
        }
    }
}

// --- DAT broadphase culling & register-only separator certification + TOI truncation ---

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
        store_v3(displacement, i, d);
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
        const Vec3 lo = vmin_v3(pa, vmin_v3(pb, pc));
        const Vec3 hi = vmax_v3(pa, vmax_v3(pb, pc));
        const float m2 = fmaxf(dot_v3(da, da), fmaxf(dot_v3(db, db), dot_v3(dc, dc)));
        face_qb[idx] = expand_dat_qbox(lo, hi, sqrtf(m2));
    }
    if (idx < n_edges) {
        const int ea = edges[idx * 2 + 0], eb = edges[idx * 2 + 1];
        const Vec3 pa = load_v3(origin, ea), pb = load_v3(origin, eb);
        const Vec3 da = load_v3(displacement, ea), db = load_v3(displacement, eb);
        const Vec3 lo = vmin_v3(pa, pb);
        const Vec3 hi = vmax_v3(pa, pb);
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

__device__ __forceinline__ bool certify_vt_dir(
    const Vec3& raw_n, const Vec3& v, const Vec3& a, const Vec3& b, const Vec3& c,
    Vec3& out_n, Vec3& out_sup, float& out_gap)
{
    const float len = sqrtf(dot_v3(raw_n, raw_n));
    if (len <= 1.0e-9f) return false;
    const Vec3 n = raw_n * (1.0f / len);
    const float pos_min = dot_v3(n, v - a);
    Vec3 neg_sup = a;
    float neg_max = 0.0f;
    const float pb = dot_v3(n, b - a);
    if (pb > neg_max) { neg_max = pb; neg_sup = b; }
    const float pc = dot_v3(n, c - a);
    if (pc > neg_max) { neg_max = pc; neg_sup = c; }
    const float gap = pos_min - neg_max;
    if (gap > 0.0f) {
        out_n = n; out_sup = neg_sup; out_gap = gap;
        return true;
    }
    return false;
}

__device__ __forceinline__ bool certify_vt_unoriented(
    const Vec3& axis, const Vec3& v, const Vec3& a, const Vec3& b, const Vec3& c,
    Vec3& out_n, Vec3& out_sup, float& out_gap)
{
    if (certify_vt_dir(axis, v, a, b, c, out_n, out_sup, out_gap)) return true;
    return certify_vt_dir(-axis, v, a, b, c, out_n, out_sup, out_gap);
}

__device__ __forceinline__ bool certify_ee_dir(
    const Vec3& raw_n, const Vec3& a0, const Vec3& a1, const Vec3& b0, const Vec3& b1,
    Vec3& out_n, Vec3& out_sup, float& out_gap)
{
    const float len = sqrtf(dot_v3(raw_n, raw_n));
    if (len <= 1.0e-9f) return false;
    const Vec3 n = raw_n * (1.0f / len);
    const float pos_min = fminf(dot_v3(n, a0 - b0), dot_v3(n, a1 - b0));
    Vec3 neg_sup = b0;
    float neg_max = 0.0f;
    const float pb1 = dot_v3(n, b1 - b0);
    if (pb1 > neg_max) { neg_max = pb1; neg_sup = b1; }
    const float gap = pos_min - neg_max;
    if (gap > 0.0f) {
        out_n = n; out_sup = neg_sup; out_gap = gap;
        return true;
    }
    return false;
}

__device__ __forceinline__ bool certify_ee_unoriented(
    const Vec3& axis, const Vec3& a0, const Vec3& a1, const Vec3& b0, const Vec3& b1,
    Vec3& out_n, Vec3& out_sup, float& out_gap)
{
    if (certify_ee_dir(axis, a0, a1, b0, b1, out_n, out_sup, out_gap)) return true;
    return certify_ee_dir(-axis, a0, a1, b0, b1, out_n, out_sup, out_gap);
}

__device__ __forceinline__ Vec3 feature_cross_v3(const Vec3& u, const Vec3& v) {
    const float u2 = dot_v3(u, u);
    const float v2 = dot_v3(v, v);
    if (u2 <= 1.0e-18f || v2 <= 1.0e-18f) return make_v3(0.0f, 0.0f, 0.0f);
    const Vec3 c = cross_v3(u, v);
    const float c2 = dot_v3(c, c);
    if (c2 <= 1.0e-8f * u2 * v2) return make_v3(0.0f, 0.0f, 0.0f);
    return c * (1.0f / sqrtf(c2));
}

__device__ __forceinline__ Vec3 closest_on_seg_v3(const Vec3& p, const Vec3& a, const Vec3& b) {
    const Vec3 d = b - a;
    const float d2 = dot_v3(d, d);
    if (d2 <= 1.0e-18f) return a;
    const Vec3 pa = p - a;
    const Vec3 pb = p - b;
    if (dot_v3(pa, pa) <= dot_v3(pb, pb)) {
        return a + clamp01(dot_v3(pa, d) / d2) * d;
    }
    return b - clamp01(dot_v3(pb, -d) / d2) * d;
}

__device__ __forceinline__ float pair_eps4(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) {
    const float m0 = fmaxf(max_abs3(a), max_abs3(b));
    const float m1 = fmaxf(max_abs3(c), max_abs3(d));
    return sep_eps(fmaxf(1.0f, fmaxf(m0, m1)));
}

__device__ __forceinline__ Vec3 compute_div_plane(
    const Vec3& n, const Vec3& neg_sup, float gap, float pos_app, float neg_app, float eps)
{
    float ratio = 0.5f;
    if (gap >= 2.0f * eps) {
        const float total = pos_app + neg_app;
        if (total > 0.0f) ratio = neg_app / total;
        const float lo = fmaxf(0.05f, eps / gap);
        ratio = fminf(fmaxf(ratio, lo), 1.0f - lo);
    }
    return neg_sup + (ratio * gap) * n;
}

__device__ __forceinline__ void clip_vert_toi(
    int v_id, const Vec3& pos, const Vec3& delta, const Vec3& normal, const Vec3& plane,
    float gamma, float eps, float* __restrict__ fractions)
{
    const float s0 = dot_v3(normal, pos - plane) - eps;
    const float s1 = s0 + dot_v3(normal, delta);
    float t = 1.0f;
    if (s0 < 0.0f) {
        t = (s1 >= s0) ? 1.0f : 0.0f;
    } else if (s1 < 0.0f) {
        t = clamp01((s0 / (s0 - s1)) * gamma);
    }
    if (t < 1.0f) {
        atomic_min_nonneg_f32(fractions + v_id, t);
    }
}

__global__ __launch_bounds__(256, 2) void dat_vt_truncate_kernel(
    const float* __restrict__ origin,
    const float* __restrict__ displacement,
    const int32_t* __restrict__ faces,
    const int32_t* __restrict__ vertex_ids,
    const int32_t* __restrict__ face_ids,
    const int32_t* __restrict__ active_vt,
    const int32_t* __restrict__ active_counts,
    float gamma,
    float* __restrict__ fractions)
{
    const int count = active_counts[0];
    const int stride = gridDim.x * 256;
    for (int idx = blockIdx.x * 256 + threadIdx.x; idx < count; idx += stride) {
        const int pair = active_vt[idx];
        const int v = vertex_ids[pair];
        const int f = face_ids[pair];
        const int t0 = faces[f * 3 + 0], t1 = faces[f * 3 + 1], t2 = faces[f * 3 + 2];
        const Vec3 dv = load_v3(displacement, v);
        const Vec3 dt0 = load_v3(displacement, t0);
        const Vec3 dt1 = load_v3(displacement, t1);
        const Vec3 dt2 = load_v3(displacement, t2);
        if (dot_v3(dv, dv) == 0.0f && dot_v3(dt0, dt0) == 0.0f &&
            dot_v3(dt1, dt1) == 0.0f && dot_v3(dt2, dt2) == 0.0f) {
            continue;
        }
        const Vec3 pv = load_v3(origin, v);
        const Vec3 p0 = load_v3(origin, t0);
        const Vec3 p1 = load_v3(origin, t1);
        const Vec3 p2 = load_v3(origin, t2);
        const float eps = pair_eps4(pv, p0, p1, p2);

        Vec3 closest, unused_bary;
        tri_closest_pt(p0, p1, p2, pv, closest, unused_bary);
        Vec3 best_n = make_v3(0.0f, 0.0f, 0.0f), best_sup = p0;
        float best_gap = 0.0f;
        bool valid = certify_vt_unoriented(pv - closest, pv, p0, p1, p2, best_n, best_sup, best_gap);
        if (!(valid && best_gap >= 2.0f * eps)) {
            if (!valid) { best_n = make_v3(0.0f, 0.0f, 0.0f); best_sup = p0; best_gap = 0.0f; }
            const Vec3 face_n = feature_cross_v3(p1 - p0, p2 - p0);
            for (int k = 0; k < 4; ++k) {
                Vec3 axis = face_n;
                if (k == 1) axis = cross_v3(face_n, p1 - p0);
                else if (k == 2) axis = cross_v3(face_n, p2 - p0);
                else if (k == 3) axis = cross_v3(face_n, p2 - p1);
                Vec3 cn, cs; float cg;
                if (certify_vt_unoriented(axis, pv, p0, p1, p2, cn, cs, cg) && cg > best_gap) {
                    best_n = cn; best_sup = cs; best_gap = cg;
                }
            }
        }
        if (best_gap > 0.0f) {
            const float v_app = fmaxf(-dot_v3(best_n, dv), 0.0f);
            const float t_app = fmaxf(fmaxf(dot_v3(best_n, dt0), dot_v3(best_n, dt1)),
                                      fmaxf(dot_v3(best_n, dt2), 0.0f));
            const Vec3 plane = compute_div_plane(best_n, best_sup, best_gap, v_app, t_app, eps);
            clip_vert_toi(v, pv, dv, best_n, plane, gamma, eps, fractions);
            clip_vert_toi(t0, p0, dt0, -best_n, plane, gamma, eps, fractions);
            clip_vert_toi(t1, p1, dt1, -best_n, plane, gamma, eps, fractions);
            clip_vert_toi(t2, p2, dt2, -best_n, plane, gamma, eps, fractions);
        }
    }
}

__global__ __launch_bounds__(256, 2) void dat_ee_truncate_kernel(
    const float* __restrict__ origin,
    const float* __restrict__ displacement,
    const int32_t* __restrict__ edges,
    const int32_t* __restrict__ edge_a,
    const int32_t* __restrict__ edge_b,
    const int32_t* __restrict__ active_ee,
    const int32_t* __restrict__ active_counts,
    float gamma,
    float* __restrict__ fractions)
{
    const int count = active_counts[1];
    const int stride = gridDim.x * 256;
    for (int idx = blockIdx.x * 256 + threadIdx.x; idx < count; idx += stride) {
        const int pair = active_ee[idx];
        const int ea = edge_a[pair], eb = edge_b[pair];
        const int a0 = edges[ea * 2 + 0], a1 = edges[ea * 2 + 1];
        const int b0 = edges[eb * 2 + 0], b1 = edges[eb * 2 + 1];
        const Vec3 da0 = load_v3(displacement, a0), da1 = load_v3(displacement, a1);
        const Vec3 db0 = load_v3(displacement, b0), db1 = load_v3(displacement, b1);
        if (dot_v3(da0, da0) == 0.0f && dot_v3(da1, da1) == 0.0f &&
            dot_v3(db0, db0) == 0.0f && dot_v3(db1, db1) == 0.0f) {
            continue;
        }
        const Vec3 pa0 = load_v3(origin, a0), pa1 = load_v3(origin, a1);
        const Vec3 pb0 = load_v3(origin, b0), pb1 = load_v3(origin, b1);
        const float eps = pair_eps4(pa0, pa1, pb0, pb1);

        const Vec3 da = pa1 - pa0, db = pb1 - pb0;
        float s_ee, t_ee;
        edge_edge_closest_st(pa0, pa1, pb0, pb1, 1.0e-18f, s_ee, t_ee);
        const Vec3 axis0 = (pa0 + s_ee * da) - (pb0 + t_ee * db);

        Vec3 best_n = make_v3(0.0f, 0.0f, 0.0f), best_sup = pb0;
        float best_gap = 0.0f;
        bool valid = certify_ee_unoriented(axis0, pa0, pa1, pb0, pb1, best_n, best_sup, best_gap);
        if (!(valid && best_gap >= 2.0f * eps)) {
            if (!valid) { best_n = make_v3(0.0f, 0.0f, 0.0f); best_sup = pb0; best_gap = 0.0f; }
            const float da2 = dot_v3(da, da), db2 = dot_v3(db, db);
            const Vec3 cross_ax = feature_cross_v3(db, da);
            for (int k = 1; k < 8; ++k) {
                Vec3 axis = cross_ax;
                if (k == 2) axis = pa0 - closest_on_seg_v3(pa0, pb0, pb1);
                else if (k == 3) axis = pa1 - closest_on_seg_v3(pa1, pb0, pb1);
                else if (k == 4) axis = closest_on_seg_v3(pb0, pa0, pa1) - pb0;
                else if (k == 5) axis = closest_on_seg_v3(pb1, pa0, pa1) - pb1;
                else if (k == 6) axis = (da2 > 1.0e-18f) ? (axis0 - (dot_v3(axis0, da) / da2) * da) : make_v3(0.0f, 0.0f, 0.0f);
                else if (k == 7) axis = (db2 > 1.0e-18f) ? (axis0 - (dot_v3(axis0, db) / db2) * db) : make_v3(0.0f, 0.0f, 0.0f);
                Vec3 cn, cs; float cg;
                if (certify_ee_unoriented(axis, pa0, pa1, pb0, pb1, cn, cs, cg) && cg > best_gap) {
                    best_n = cn; best_sup = cs; best_gap = cg;
                }
            }
        }
        if (best_gap > 0.0f) {
            const float a_app = fmaxf(fmaxf(-dot_v3(best_n, da0), -dot_v3(best_n, da1)), 0.0f);
            const float b_app = fmaxf(fmaxf(dot_v3(best_n, db0), dot_v3(best_n, db1)), 0.0f);
            const Vec3 plane = compute_div_plane(best_n, best_sup, best_gap, a_app, b_app, eps);
            clip_vert_toi(a0, pa0, da0, best_n, plane, gamma, eps, fractions);
            clip_vert_toi(a1, pa1, da1, best_n, plane, gamma, eps, fractions);
            clip_vert_toi(b0, pb0, db0, -best_n, plane, gamma, eps, fractions);
            clip_vert_toi(b1, pb1, db1, -best_n, plane, gamma, eps, fractions);
        }
    }
}

__global__ __launch_bounds__(256, 2) void dat_apply_truncation_kernel(
    const float* __restrict__ reference,
    const float* __restrict__ current,
    const float* __restrict__ displacement,
    const float* __restrict__ fractions,
    float radius,
    float refresh_radius,
    int moved_start,
    float* __restrict__ positions,
    int32_t* __restrict__ refresh,
    int n_verts)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_verts) return;

    const Vec3 pt = load_v3(current, i);
    const Vec3 ref = load_v3(reference, i);
    const Vec3 dir = load_v3(displacement, i) * fractions[i];
    const Vec3 off = pt - ref;
    const float a = dot_v3(dir, dir);
    const float b = 2.0f * dot_v3(off, dir);
    const float c = dot_v3(off, off) - radius * radius;
    float budget = 1.0f;
    const Vec3 off_next = off + dir;
    if (sqrtf(dot_v3(off_next, off_next)) > radius && a > 0.0f) {
        const float disc = sqrtf(fmaxf(b * b - 4.0f * a * c, 0.0f));
        float root;
        if (b >= 0.0f) {
            root = -2.0f * c / fmaxf(b + disc, 1.0e-30f);
        } else {
            root = (-b + disc) / fmaxf(2.0f * a, 1.0e-30f);
        }
        budget = clamp01(root);
    }
    const Vec3 pos = pt + dir * budget;
    store_v3(positions, i, pos);

    const Vec3 diff_ref = pos - ref;
    if (budget < 1.0f || sqrtf(dot_v3(diff_ref, diff_ref)) >= refresh_radius) {
        atomicMax(&refresh[0], 1);
    }
    if (moved_start >= 0 && i >= moved_start) {
        if (pos.x != pt.x || pos.y != pt.y || pos.z != pt.z) {
            atomicMax(&refresh[1], 1);
        }
    }
}

// --- Cross-contact (JointBody cloth-body bipartite contact & friction) ---

template <bool kGradient>
__global__ __launch_bounds__(256, 2) void cross_contact_kernel(
    const float* __restrict__ current,
    const float* __restrict__ previous,
    const int32_t* __restrict__ faces,
    const int32_t* __restrict__ edges,
    const int32_t* __restrict__ vertices,
    const int32_t* __restrict__ face_ids,
    const int32_t* __restrict__ first_edges,
    const int32_t* __restrict__ second_edges,
    int vt_count,
    int total_count,
    int cloth_vertices,
    float radius,
    float stiffness,
    float friction,
    float smoothing,
    float edge_eps,
    float* __restrict__ out_ptr)
{
    __shared__ float s_sum[256];
    const int tid = threadIdx.x;
    const int pair = blockIdx.x * 256 + tid;
    float e_val = 0.0f;

    if (pair < total_count) {
        int i0, i1, i2, i3;
        float w0, w1, w2, w3;
        Vec3 p0, p1, p2, p3, sep;
        bool pass_box = false;

        if (pair < vt_count) {
            const int f = face_ids[pair];
            i0 = vertices[pair];
            i1 = faces[f * 3 + 0]; i2 = faces[f * 3 + 1]; i3 = faces[f * 3 + 2];
            p0 = load_v3(current, i0); p1 = load_v3(current, i1);
            p2 = load_v3(current, i2); p3 = load_v3(current, i3);
            const Vec3 lo = vmin_v3(p1, vmin_v3(p2, p3));
            const Vec3 hi = vmax_v3(p1, vmax_v3(p2, p3));
            const Vec3 gap = vmax_v3(vmax_v3(lo - p0, p0 - hi), make_v3(0.0f, 0.0f, 0.0f));
            if (dot_v3(gap, gap) < radius * radius) {
                Vec3 closest, bary;
                tri_closest_pt(p1, p2, p3, p0, closest, bary);
                sep = p0 - closest;
                w0 = 1.0f; w1 = -bary.x; w2 = -bary.y; w3 = -bary.z;
                pass_box = true;
            }
        } else {
            const int row = pair - vt_count;
            const int ea = first_edges[row], eb = second_edges[row];
            i0 = edges[ea * 2 + 0]; i1 = edges[ea * 2 + 1];
            i2 = edges[eb * 2 + 0]; i3 = edges[eb * 2 + 1];
            p0 = load_v3(current, i0); p1 = load_v3(current, i1);
            p2 = load_v3(current, i2); p3 = load_v3(current, i3);
            const Vec3 lo0 = vmin_v3(p0, p1), hi0 = vmax_v3(p0, p1);
            const Vec3 lo1 = vmin_v3(p2, p3), hi1 = vmax_v3(p2, p3);
            const Vec3 gap = vmax_v3(vmax_v3(lo0 - hi1, lo1 - hi0), make_v3(0.0f, 0.0f, 0.0f));
            if (dot_v3(gap, gap) < radius * radius) {
                float s, t;
                edge_edge_closest_st(p0, p1, p2, p3, edge_eps, s, t);
                sep = (p0 + s * (p1 - p0)) - (p2 + t * (p3 - p2));
                w0 = 1.0f - s; w1 = s; w2 = t - 1.0f; w3 = -t;
                pass_box = true;
            }
        }

        if (pass_box) {
            const float dist = sqrtf(dot_v3(sep, sep));
            if (dist > 1.0e-9f && dist < radius) {
                const Vec3 normal = sep * (1.0f / dist);
                float c_val, load;
                contact_potential_eval(dist, radius, stiffness, c_val, load);
                const Vec3 slip = w0 * (p0 - load_v3(previous, i0))
                                + w1 * (p1 - load_v3(previous, i1))
                                + w2 * (p2 - load_v3(previous, i2))
                                + w3 * (p3 - load_v3(previous, i3));
                float f_val;
                Vec3 slip_grad;
                friction_work_eval(slip, normal, friction * load, smoothing, f_val, slip_grad);
                if constexpr (kGradient) {
                    const Vec3 force = slip_grad - load * normal;
                    if (i0 < cloth_vertices) atomic_add_v3(out_ptr, i0, w0 * force);
                    if (i1 < cloth_vertices) atomic_add_v3(out_ptr, i1, w1 * force);
                    if (i2 < cloth_vertices) atomic_add_v3(out_ptr, i2, w2 * force);
                    if (i3 < cloth_vertices) atomic_add_v3(out_ptr, i3, w3 * force);
                } else {
                    e_val = c_val + f_val;
                }
            }
        }
    }

    if constexpr (!kGradient) {
        s_sum[tid] = e_val;
        __syncthreads();
        for (int offset = 128; offset > 0; offset >>= 1) {
            if (tid < offset) s_sum[tid] += s_sum[tid + offset];
            __syncthreads();
        }
        if (tid == 0 && (s_sum[0] != 0.0f || !isfinite(s_sum[0]))) {
            atomicAdd(out_ptr, s_sum[0]);
        }
    }
}

template <bool kAccumEnergy>
void launch_physical_impl(
    torch::Tensor x,
    torch::Tensor inertial,
    torch::Tensor current,
    torch::Tensor mass,
    double dt,
    double gravity,
    torch::Tensor body_points,
    torch::Tensor body_disp,
    torch::Tensor body_normals,
    int64_t n_body_shapes,
    double body_radius,
    double body_k,
    double body_friction,
    double friction_eps,
    bool has_cloth_elasticity,
    torch::Tensor faces,
    torch::Tensor dm,
    torch::Tensor area,
    torch::Tensor hinges,
    torch::Tensor bending_weight,
    double mu,
    double bulk,
    double slope,
    torch::Tensor edges,
    double cloth_radius,
    double cloth_k,
    double cloth_friction,
    double edge_eps,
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
    int64_t narrow_max_threads,
    torch::Tensor gradient,
    float* values_ptr,
    musaStream_t stream)
{
    const int n_verts = static_cast<int>(x.size(0));
    const float inv_dt2 = static_cast<float>(1.0 / (dt * dt));
    if (n_verts > 0) {
        const unsigned int vg = static_cast<unsigned int>((n_verts + 255) / 256);
        vertex_grad_kernel<kAccumEnergy><<<vg, 256, 0, stream>>>(
            x.data_ptr<float>(),
            inertial.data_ptr<float>(),
            current.data_ptr<float>(),
            mass.data_ptr<float>(),
            inv_dt2,
            static_cast<float>(gravity),
            (n_body_shapes > 0) ? body_points.data_ptr<float>() : nullptr,
            (n_body_shapes > 0) ? body_disp.data_ptr<float>() : nullptr,
            (n_body_shapes > 0) ? body_normals.data_ptr<float>() : nullptr,
            static_cast<int>(n_body_shapes),
            static_cast<float>(body_radius),
            static_cast<float>(body_k),
            static_cast<float>(body_friction),
            static_cast<float>(friction_eps),
            gradient.data_ptr<float>(),
            values_ptr,
            n_verts);
    }

    if (has_cloth_elasticity) {
        const int n_faces = static_cast<int>(faces.size(0));
        const int n_hinges = static_cast<int>(hinges.size(0));
        if (n_faces > 0) {
            const unsigned int fg = static_cast<unsigned int>((n_faces + 255) / 256);
            stretching_grad_kernel<kAccumEnergy><<<fg, 256, 0, stream>>>(
                x.data_ptr<float>(),
                faces.data_ptr<int32_t>(),
                reinterpret_cast<const float4*>(dm.data_ptr<float>()),
                area.data_ptr<float>(),
                static_cast<float>(mu),
                static_cast<float>(bulk),
                static_cast<float>(slope),
                gradient.data_ptr<float>(),
                values_ptr,
                n_faces);
        }
        if (n_hinges > 0) {
            const unsigned int hg = static_cast<unsigned int>((n_hinges + 255) / 256);
            bending_grad_kernel<kAccumEnergy><<<hg, 256, 0, stream>>>(
                x.data_ptr<float>(),
                reinterpret_cast<const int4*>(hinges.data_ptr<int32_t>()),
                bending_weight.data_ptr<float>(),
                gradient.data_ptr<float>(),
                values_ptr,
                n_hinges);
        }
    }

    const int vt_cap = static_cast<int>(vertices.numel());
    const int ee_cap = static_cast<int>(first_edges.numel());
    if (cloth_k != 0.0 && (vt_cap > 0 || ee_cap > 0)) {
        const int nf = (vt_cap > 0) ? static_cast<int>(faces.size(0)) : 0;
        const int ne = (ee_cap > 0) ? static_cast<int>(edges.size(0)) : 0;
        const int prim_n = std::max(std::max(nf, ne), 1);
        uint4* fqb = reinterpret_cast<uint4*>(face_qbounds.data_ptr<int32_t>());
        uint4* eqb = reinterpret_cast<uint4*>(edge_qbounds.data_ptr<int32_t>());
        build_energy_qbounds_kernel<<<static_cast<unsigned int>((prim_n + 255) / 256), 256, 0, stream>>>(
            x.data_ptr<float>(),
            faces.data_ptr<int32_t>(),
            edges.data_ptr<int32_t>(),
            static_cast<float>(cloth_radius),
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

        const int max_blocks = (narrow_max_threads > 0)
            ? std::max(1, static_cast<int>(narrow_max_threads / 256))
            : 1024;
        if (vt_cap > 0) {
            const unsigned int vtb = static_cast<unsigned int>(std::min((vt_cap + 255) / 256, max_blocks));
            cloth_vt_grad_kernel<kAccumEnergy><<<vtb, 256, 0, stream>>>(
                x.data_ptr<float>(),
                current.data_ptr<float>(),
                faces.data_ptr<int32_t>(),
                vertices.data_ptr<int32_t>(),
                face_ids.data_ptr<int32_t>(),
                static_cast<float>(cloth_radius),
                static_cast<float>(cloth_k),
                static_cast<float>(cloth_friction),
                static_cast<float>(friction_eps),
                active_vt.data_ptr<int32_t>(),
                active_counts.data_ptr<int32_t>(),
                gradient.data_ptr<float>(),
                values_ptr);
        }
        if (ee_cap > 0) {
            const unsigned int eeb = static_cast<unsigned int>(std::min((ee_cap + 255) / 256, max_blocks));
            cloth_ee_grad_kernel<kAccumEnergy><<<eeb, 256, 0, stream>>>(
                x.data_ptr<float>(),
                current.data_ptr<float>(),
                edges.data_ptr<int32_t>(),
                first_edges.data_ptr<int32_t>(),
                second_edges.data_ptr<int32_t>(),
                static_cast<float>(cloth_radius),
                static_cast<float>(cloth_k),
                static_cast<float>(cloth_friction),
                static_cast<float>(friction_eps),
                static_cast<float>(edge_eps),
                active_ee.data_ptr<int32_t>(),
                active_counts.data_ptr<int32_t>(),
                gradient.data_ptr<float>(),
                values_ptr);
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

void musa_physical_gradient(
    torch::Tensor x,
    torch::Tensor inertial,
    torch::Tensor current,
    torch::Tensor mass,
    double dt,
    double gravity,
    torch::Tensor body_points,
    torch::Tensor body_disp,
    torch::Tensor body_normals,
    int64_t n_body_shapes,
    double body_radius,
    double body_k,
    double body_friction,
    double friction_eps,
    bool has_cloth_elasticity,
    torch::Tensor faces,
    torch::Tensor dm,
    torch::Tensor area,
    torch::Tensor hinges,
    torch::Tensor bending_weight,
    double mu,
    double bulk,
    double slope,
    torch::Tensor edges,
    double cloth_radius,
    double cloth_k,
    double cloth_friction,
    double edge_eps,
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
    int64_t narrow_max_threads,
    torch::Tensor gradient,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    launch_physical_impl<false>(
        x, inertial, current, mass, dt, gravity,
        body_points, body_disp, body_normals, n_body_shapes, body_radius, body_k, body_friction, friction_eps,
        has_cloth_elasticity, faces, dm, area, hinges, bending_weight, mu, bulk, slope,
        edges, cloth_radius, cloth_k, cloth_friction, edge_eps,
        face_qbounds, edge_qbounds, vertices, face_ids, first_edges, second_edges,
        pair_counts, has_pair_counts, active_vt, active_ee, active_counts, narrow_max_threads,
        gradient, nullptr, stream);
}

void musa_physical_total_and_grad(
    torch::Tensor x,
    torch::Tensor inertial,
    torch::Tensor current,
    torch::Tensor mass,
    double dt,
    double gravity,
    torch::Tensor body_points,
    torch::Tensor body_disp,
    torch::Tensor body_normals,
    int64_t n_body_shapes,
    double body_radius,
    double body_k,
    double body_friction,
    double friction_eps,
    bool has_cloth_elasticity,
    torch::Tensor faces,
    torch::Tensor dm,
    torch::Tensor area,
    torch::Tensor hinges,
    torch::Tensor bending_weight,
    double mu,
    double bulk,
    double slope,
    torch::Tensor edges,
    double cloth_radius,
    double cloth_k,
    double cloth_friction,
    double edge_eps,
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
    int64_t narrow_max_threads,
    torch::Tensor gradient,
    torch::Tensor values_row,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    launch_physical_impl<true>(
        x, inertial, current, mass, dt, gravity,
        body_points, body_disp, body_normals, n_body_shapes, body_radius, body_k, body_friction, friction_eps,
        has_cloth_elasticity, faces, dm, area, hinges, bending_weight, mu, bulk, slope,
        edges, cloth_radius, cloth_k, cloth_friction, edge_eps,
        face_qbounds, edge_qbounds, vertices, face_ids, first_edges, second_edges,
        pair_counts, has_pair_counts, active_vt, active_ee, active_counts, narrow_max_threads,
        gradient, values_row.data_ptr<float>(), stream);
}

void musa_tet_gradient(
    torch::Tensor x,
    torch::Tensor tets,
    torch::Tensor dm_inv,
    torch::Tensor volume,
    double mu,
    double lam,
    torch::Tensor gradient,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int n_tets = static_cast<int>(tets.size(0));
    if (n_tets <= 0) return;
    const unsigned int grid = static_cast<unsigned int>((n_tets + 255) / 256);
    tet_gradient_kernel<<<grid, 256, 0, stream>>>(
        x.data_ptr<float>(),
        reinterpret_cast<const int4*>(tets.data_ptr<int32_t>()),
        dm_inv.data_ptr<float>(),
        volume.data_ptr<float>(),
        static_cast<float>(mu),
        static_cast<float>(lam),
        gradient.data_ptr<float>(),
        n_tets);
}

void musa_tet_energy(
    torch::Tensor x,
    torch::Tensor tets,
    torch::Tensor dm_inv,
    torch::Tensor volume,
    double mu,
    double lam,
    torch::Tensor total_out,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int n_tets = static_cast<int>(tets.size(0));
    if (n_tets <= 0) return;
    const unsigned int grid = static_cast<unsigned int>((n_tets + 255) / 256);
    tet_energy_kernel<<<grid, 256, 0, stream>>>(
        x.data_ptr<float>(),
        reinterpret_cast<const int4*>(tets.data_ptr<int32_t>()),
        dm_inv.data_ptr<float>(),
        volume.data_ptr<float>(),
        static_cast<float>(mu),
        static_cast<float>(lam),
        total_out.data_ptr<float>(),
        n_tets);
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

void musa_dat_project(
    torch::Tensor reference,
    torch::Tensor proposed,
    torch::Tensor origin,
    torch::Tensor displacement,
    torch::Tensor fractions,
    torch::Tensor positions_out,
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
    double gamma,
    double radius,
    double refresh_radius,
    int64_t moved_start,
    int64_t narrow_max_threads,
    int64_t stream_ptr)
{
    musa_dat_init_and_cull(
        proposed, origin, displacement, fractions, refresh,
        faces, edges, vert_qbounds, face_qbounds, edge_qbounds,
        vertex_ids, face_ids, edge_a, edge_b, pair_counts, has_pair_counts,
        active_vt, active_ee, active_counts, stream_ptr);

    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int n_verts = static_cast<int>(origin.size(0));
    const int vt_cap = static_cast<int>(vertex_ids.numel());
    const int ee_cap = static_cast<int>(edge_a.numel());
    const int max_blocks = (narrow_max_threads > 0)
        ? std::max(1, static_cast<int>(narrow_max_threads / 256))
        : 1024;

    if (vt_cap > 0) {
        const unsigned int vtb = static_cast<unsigned int>(std::min((vt_cap + 255) / 256, max_blocks));
        dat_vt_truncate_kernel<<<vtb, 256, 0, stream>>>(
            origin.data_ptr<float>(),
            displacement.data_ptr<float>(),
            faces.data_ptr<int32_t>(),
            vertex_ids.data_ptr<int32_t>(),
            face_ids.data_ptr<int32_t>(),
            active_vt.data_ptr<int32_t>(),
            active_counts.data_ptr<int32_t>(),
            static_cast<float>(gamma),
            fractions.data_ptr<float>());
    }
    if (ee_cap > 0) {
        const unsigned int eeb = static_cast<unsigned int>(std::min((ee_cap + 255) / 256, max_blocks));
        dat_ee_truncate_kernel<<<eeb, 256, 0, stream>>>(
            origin.data_ptr<float>(),
            displacement.data_ptr<float>(),
            edges.data_ptr<int32_t>(),
            edge_a.data_ptr<int32_t>(),
            edge_b.data_ptr<int32_t>(),
            active_ee.data_ptr<int32_t>(),
            active_counts.data_ptr<int32_t>(),
            static_cast<float>(gamma),
            fractions.data_ptr<float>());
    }
    if (n_verts > 0) {
        dat_apply_truncation_kernel<<<static_cast<unsigned int>((n_verts + 255) / 256), 256, 0, stream>>>(
            reference.data_ptr<float>(),
            origin.data_ptr<float>(),
            displacement.data_ptr<float>(),
            fractions.data_ptr<float>(),
            static_cast<float>(radius),
            static_cast<float>(refresh_radius),
            static_cast<int>(moved_start),
            positions_out.data_ptr<float>(),
            refresh.data_ptr<int32_t>(),
            n_verts);
    }
}

void musa_cross_contact_gradient(
    torch::Tensor current,
    torch::Tensor previous,
    torch::Tensor faces,
    torch::Tensor edges,
    torch::Tensor vertices,
    torch::Tensor face_ids,
    torch::Tensor first_edges,
    torch::Tensor second_edges,
    int64_t cloth_vertices,
    double radius,
    double stiffness,
    double friction,
    double smoothing,
    double edge_epsilon,
    torch::Tensor output,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int vt_count = static_cast<int>(vertices.numel());
    const int total_count = vt_count + static_cast<int>(first_edges.numel());
    if (total_count <= 0) return;
    const unsigned int grid = static_cast<unsigned int>((total_count + 255) / 256);
    cross_contact_kernel<true><<<grid, 256, 0, stream>>>(
        current.data_ptr<float>(),
        previous.data_ptr<float>(),
        faces.data_ptr<int32_t>(),
        edges.data_ptr<int32_t>(),
        vertices.data_ptr<int32_t>(),
        face_ids.data_ptr<int32_t>(),
        first_edges.data_ptr<int32_t>(),
        second_edges.data_ptr<int32_t>(),
        vt_count,
        total_count,
        static_cast<int>(cloth_vertices),
        static_cast<float>(radius),
        static_cast<float>(stiffness),
        static_cast<float>(friction),
        static_cast<float>(smoothing),
        static_cast<float>(edge_epsilon),
        output.data_ptr<float>());
}

void musa_cross_contact_value(
    torch::Tensor current,
    torch::Tensor previous,
    torch::Tensor faces,
    torch::Tensor edges,
    torch::Tensor vertices,
    torch::Tensor face_ids,
    torch::Tensor first_edges,
    torch::Tensor second_edges,
    int64_t cloth_vertices,
    double radius,
    double stiffness,
    double friction,
    double smoothing,
    double edge_epsilon,
    torch::Tensor total_out,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int vt_count = static_cast<int>(vertices.numel());
    const int total_count = vt_count + static_cast<int>(first_edges.numel());
    if (total_count <= 0) return;
    const unsigned int grid = static_cast<unsigned int>((total_count + 255) / 256);
    cross_contact_kernel<false><<<grid, 256, 0, stream>>>(
        current.data_ptr<float>(),
        previous.data_ptr<float>(),
        faces.data_ptr<int32_t>(),
        edges.data_ptr<int32_t>(),
        vertices.data_ptr<int32_t>(),
        face_ids.data_ptr<int32_t>(),
        first_edges.data_ptr<int32_t>(),
        second_edges.data_ptr<int32_t>(),
        vt_count,
        total_count,
        static_cast<int>(cloth_vertices),
        static_cast<float>(radius),
        static_cast<float>(stiffness),
        static_cast<float>(friction),
        static_cast<float>(smoothing),
        static_cast<float>(edge_epsilon),
        total_out.data_ptr<float>());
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

    if os.environ.get("NEDO_MUSA_MULTIARCH") != "1" and torch.musa.is_available():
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
            "musa_physical_gradient",
            "musa_physical_total_and_grad",
            "musa_tet_gradient",
            "musa_tet_energy",
            "musa_dat_init_and_cull",
            "musa_dat_project",
            "musa_cross_contact_gradient",
            "musa_cross_contact_value",
        ],
        build_directory=str(build_dir),
        extra_cflags=["-O3"],
        extra_musa_cflags=["-O3"],
        verbose=False,
    )
    return _CULL_EXT_CACHE
