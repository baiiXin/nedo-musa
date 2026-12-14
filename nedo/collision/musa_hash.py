"""Native MUSA C++ spatial-hash broadphase and narrowphase contact queries.

1. Broadphase (`musa_grid_query_slot`):
   fuses primitive extent reduction, 64^3 cell histogramming, 2-level shared-memory exclusive prefix
   sums, and a zero-CUB 3-pass x 6-bit stable 18-bit radix sort (preserving Morton spatial ordering
   inside MUSAGraph capture) with coalesced SoA primitive + 8-byte `uint2` 10-bit conservative AABB
   packing on static buffers.
2. Narrowphase (`query_contacts_subwarp16_kernel` / `query_cross_edges_subwarp16_kernel`):
   processes 8 query rows per 128-lane MUSA hardware warp (16 contiguous coalesced lanes per row),
   performs a single L2-resident 8-byte `uint2` quantized AABB rejection before loading topology or
   vertex coordinates, and allocates output slots via barrier-free shared-memory atomics.
"""
import hashlib
import importlib.util
import os
from pathlib import Path

import torch

_HASH_EXT_CACHE = None

_CPP_SRC = r"""
#include <torch/extension.h>

void musa_build_qbboxes(
    torch::Tensor coords,
    torch::Tensor qbboxes,
    int64_t n_prims,
    int64_t k_verts,
    int64_t stream_ptr);

void musa_grid_query_slot(
    torch::Tensor positions,
    torch::Tensor primitives,
    torch::Tensor filters,
    torch::Tensor filter_offsets,
    torch::Tensor targets,
    torch::Tensor counts,
    torch::Tensor kept_padded,
    torch::Tensor slot_offsets,
    torch::Tensor summary_i64,
    torch::Tensor counts_262k,
    torch::Tensor offsets_262k,
    torch::Tensor block_sums_i32,
    torch::Tensor aux_i32,
    torch::Tensor cell_f32,
    torch::Tensor keys_in,
    torch::Tensor keys_buf0,
    torch::Tensor keys_buf1,
    torch::Tensor vals_buf0,
    torch::Tensor order_i32,
    torch::Tensor radix_hist_i32,
    torch::Tensor radix_off_i32,
    torch::Tensor centers_f32,
    torch::Tensor vertices_i32,
    torch::Tensor coords_f32,
    torch::Tensor qbboxes_i32,
    double radius,
    double epsilon,
    int64_t cap,
    int64_t limit,
    bool is_vt,
    bool use_filter,
    int64_t summary_idx,
    int64_t stream_ptr);

void musa_query_contacts(
    torch::Tensor positions,
    torch::Tensor order,
    torch::Tensor keys,
    torch::Tensor offsets,
    torch::Tensor vertices,
    torch::Tensor coords,
    torch::Tensor qbboxes,
    torch::Tensor filters,
    torch::Tensor filter_offsets,
    torch::Tensor targets,
    torch::Tensor counts,
    torch::Tensor cell,
    double radius,
    double epsilon,
    int64_t n_prims,
    int64_t cap,
    bool is_vt,
    bool use_filter,
    int64_t stream_ptr);

void musa_query_cross_edges(
    torch::Tensor positions,
    torch::Tensor src_edges,
    torch::Tensor order,
    torch::Tensor offsets,
    torch::Tensor vertices,
    torch::Tensor coords,
    torch::Tensor qbboxes,
    torch::Tensor targets,
    torch::Tensor counts,
    torch::Tensor cell,
    double radius,
    double epsilon,
    int64_t n_prims,
    int64_t cap,
    int64_t stream_ptr);

void musa_pack_pairs(
    torch::Tensor counts,
    torch::Tensor cached,
    torch::Tensor offsets,
    torch::Tensor sources,
    torch::Tensor targets,
    int64_t n_rows,
    int64_t cap,
    bool canonicalize,
    int64_t stream_ptr);
"""

_MUSA_SRC = r"""
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <musa_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kWarpBlock = 128;      // 1 hardware warp on MTT S4000 (mp_22)
constexpr int kSubLanes = 16;        // 16 contiguous lanes per row (empirically optimal on mp_22)
constexpr int kRowsPerWarp = kWarpBlock / kSubLanes;  // 8 query rows per 128-thread hardware warp
constexpr int kScanThreads = 256;
constexpr int kScanItemsPerBlock = kScanThreads * 4;  // 1024 items/block, up to 1,048,576 items
constexpr int kGridCells = 64 * 64 * 64;

__device__ __forceinline__ float dot3(float ax, float ay, float az, float bx, float by, float bz) {
    return fmaf(ax, bx, fmaf(ay, by, az * bz));
}

__device__ __forceinline__ float diff_product(float a, float b, float c, float d) {
    const float cd = c * d;
    return fmaf(a, b, -cd) + fmaf(-c, d, cd);
}

__device__ __forceinline__ float bound_gap(float lo, float hi, float other_lo, float other_hi) {
    return fmaxf(fmaxf(lo - other_hi, other_lo - hi), 0.0f);
}

__device__ __forceinline__ uint32_t quant10_lo(float v) {
    const int q = static_cast<int>(floorf((v + 4.0f) * 128.0f));
    return static_cast<uint32_t>(max(0, min(1023, q)));
}

__device__ __forceinline__ uint32_t quant10_hi(float v) {
    const int q = static_cast<int>(ceilf((v + 4.0f) * 128.0f));
    return static_cast<uint32_t>(max(0, min(1023, q)));
}

__device__ __forceinline__ uint2 make_qbbox(float lx, float hx, float ly, float hy, float lz, float hz) {
    const uint32_t lo_p = quant10_lo(lx) | (quant10_lo(ly) << 10) | (quant10_lo(lz) << 20);
    const uint32_t hi_p = quant10_hi(hx) | (quant10_hi(hy) << 10) | (quant10_hi(hz) << 20);
    return make_uint2(lo_p, hi_p);
}

__device__ __forceinline__ float point_segment_sq(
    float px, float py, float pz,
    float ax, float ay, float az,
    float bx, float by, float bz)
{
    const float dx = bx - ax;
    const float dy = by - ay;
    const float dz = bz - az;
    const float denom = dot3(dx, dy, dz, dx, dy, dz);
    const float t = (denom > 0.0f)
        ? fminf(1.0f, fmaxf(0.0f, dot3(px - ax, py - ay, pz - az, dx, dy, dz) / denom))
        : 0.0f;
    const float x = px - fmaf(t, dx, ax);
    const float y = py - fmaf(t, dy, ay);
    const float z = pz - fmaf(t, dz, az);
    return dot3(x, y, z, x, y, z);
}

__device__ __forceinline__ float triangle_distance(
    float px, float py, float pz,
    float ax, float ay, float az,
    float bx, float by, float bz,
    float cx, float cy, float cz)
{
    const float ux = bx - ax, uy = by - ay, uz = bz - az;
    const float vx = cx - ax, vy = cy - ay, vz = cz - az;
    const float nx = uy * vz - uz * vy;
    const float ny = uz * vx - ux * vz;
    const float nz = ux * vy - uy * vx;
    const float area = dot3(nx, ny, nz, nx, ny, nz);
    const float rx = px - ax, ry = py - ay, rz = pz - az;
    if (area > 0.0f) {
        const float v = dot3(ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx, nx, ny, nz) / area;
        const float w = dot3(uy * rz - uz * ry, uz * rx - ux * rz, ux * ry - uy * rx, nx, ny, nz) / area;
        if (v >= 0.0f && w >= 0.0f && (1.0f - v - w) >= 0.0f) {
            const float x = px - (ax + v * ux + w * vx);
            const float y = py - (ay + v * uy + w * vy);
            const float z = pz - (az + v * uz + w * vz);
            return sqrtf(dot3(x, y, z, x, y, z));
        }
    }
    float best = point_segment_sq(px, py, pz, ax, ay, az, bx, by, bz);
    best = fminf(best, point_segment_sq(px, py, pz, ax, ay, az, cx, cy, cz));
    best = fminf(best, point_segment_sq(px, py, pz, bx, by, bz, cx, cy, cz));
    return sqrtf(best);
}

__device__ __forceinline__ float segment_distance(
    float px, float py, float pz,
    float qx, float qy, float qz,
    float cx, float cy, float cz,
    float dx, float dy, float dz,
    float eps)
{
    const float ux = qx - px, uy = qy - py, uz = qz - pz;
    const float vx = dx - cx, vy = dy - cy, vz = dz - cz;
    const float rx = px - cx, ry = py - cy, rz = pz - cz;
    const float a = dot3(ux, uy, uz, ux, uy, uz);
    const float e = dot3(vx, vy, vz, vx, vy, vz);
    const float f = dot3(vx, vy, vz, rx, ry, rz);
    const float c = dot3(ux, uy, uz, rx, ry, rz);
    const float b = dot3(ux, uy, uz, vx, vy, vz);
    const float denom = diff_product(a, e, b, b);
    float s = (denom > 0.0f) ? fminf(1.0f, fmaxf(0.0f, diff_product(b, f, c, e) / denom)) : 0.0f;
    float t = (b * s + f) / e;
    if (t < 0.0f) {
        s = fminf(1.0f, fmaxf(0.0f, -c / a));
    } else if (t > 1.0f) {
        s = fminf(1.0f, fmaxf(0.0f, (b - c) / a));
    }
    t = fminf(1.0f, fmaxf(0.0f, t));
    if (e <= eps) {
        s = fminf(1.0f, fmaxf(0.0f, -c / a));
    }
    if (a <= eps) {
        s = 0.0f;
        t = fminf(1.0f, fmaxf(0.0f, f / e));
    }
    if (e <= eps) {
        t = 0.0f;
    }
    const float x = fmaf(t, vx, fmaf(-s, ux, -rx));
    const float y = fmaf(t, vy, fmaf(-s, uy, -ry));
    const float z = fmaf(t, vz, fmaf(-s, uz, -rz));
    return sqrtf(dot3(x, y, z, x, y, z));
}

// --- Zero-CUB 2-Level Exclusive Prefix Sum (up to 1,048,576 int32 items) ---
__global__ void scan_local_kernel(
    const int32_t* __restrict__ in,
    int32_t* __restrict__ out,
    int32_t* __restrict__ block_sums,
    int n)
{
    __shared__ int32_t s_buf[2][kScanThreads];
    const int tid = threadIdx.x;
    const int base = blockIdx.x * kScanItemsPerBlock + tid * 4;
    const int32_t v0 = (base + 0 < n) ? in[base + 0] : 0;
    const int32_t v1 = (base + 1 < n) ? in[base + 1] : 0;
    const int32_t v2 = (base + 2 < n) ? in[base + 2] : 0;
    const int32_t v3 = (base + 3 < n) ? in[base + 3] : 0;
    const int32_t t_sum = v0 + v1 + v2 + v3;

    s_buf[0][tid] = t_sum;
    __syncthreads();
    int cur = 0;
    #pragma unroll
    for (int offset = 1; offset < kScanThreads; offset <<= 1) {
        const int nxt = 1 - cur;
        s_buf[nxt][tid] = s_buf[cur][tid] + ((tid >= offset) ? s_buf[cur][tid - offset] : 0);
        cur = nxt;
        __syncthreads();
    }
    const int32_t inclusive = s_buf[cur][tid];
    const int32_t prefix = inclusive - t_sum;
    if (block_sums != nullptr && tid == kScanThreads - 1) {
        block_sums[blockIdx.x] = inclusive;
    }

    if (base + 0 < n) out[base + 0] = prefix;
    if (base + 1 < n) out[base + 1] = prefix + v0;
    if (base + 2 < n) out[base + 2] = prefix + v0 + v1;
    if (base + 3 < n) out[base + 3] = prefix + v0 + v1 + v2;
}

__global__ void scan_add_offsets_kernel(
    int32_t* __restrict__ out,
    const int32_t* __restrict__ block_offsets,
    int n)
{
    const int32_t boff = block_offsets[blockIdx.x];
    const int base = blockIdx.x * kScanItemsPerBlock + threadIdx.x * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = base + k;
        if (idx < n) {
            out[idx] += boff;
        }
    }
}

inline void exclusive_scan_i32(
    const int32_t* in,
    int32_t* out,
    int32_t* block_sums,
    int n,
    musaStream_t stream)
{
    if (n <= 0) return;
    const unsigned int num_blocks = static_cast<unsigned int>((n + kScanItemsPerBlock - 1) / kScanItemsPerBlock);
    if (num_blocks == 1) {
        scan_local_kernel<<<1, kScanThreads, 0, stream>>>(in, out, nullptr, n);
        return;
    }
    scan_local_kernel<<<num_blocks, kScanThreads, 0, stream>>>(in, out, block_sums, n);
    scan_local_kernel<<<1, kScanThreads, 0, stream>>>(block_sums, block_sums, nullptr, static_cast<int>(num_blocks));
    scan_add_offsets_kernel<<<num_blocks, kScanThreads, 0, stream>>>(out, block_sums, n);
}

// --- Zero-CUB 3-Pass x 6-Bit Stable 18-Bit Radix Sort (100% MUSAGraph-capturable, Morton-preserving) ---
__global__ void radix6_hist_kernel(
    const int32_t* __restrict__ keys_src,
    int32_t* __restrict__ block_hists,
    int n,
    int shift,
    int num_blocks)
{
    __shared__ int32_t s_hist[64];
    const int tid = threadIdx.x;
    if (tid < 64) s_hist[tid] = 0;
    __syncthreads();
    const int idx = blockIdx.x * 256 + tid;
    if (idx < n) {
        const int bkt = (keys_src[idx] >> shift) & 63;
        atomicAdd(&s_hist[bkt], 1);
    }
    __syncthreads();
    if (tid < 64) {
        block_hists[tid * num_blocks + blockIdx.x] = s_hist[tid];
    }
}

__global__ void radix6_scatter_kernel(
    const int32_t* __restrict__ keys_src,
    const int32_t* __restrict__ vals_src,
    int32_t* __restrict__ keys_dst,
    int32_t* __restrict__ vals_dst,
    const int32_t* __restrict__ block_offsets,
    int n,
    int shift,
    int num_blocks,
    bool init_iota)
{
    __shared__ uint8_t s_bkt[256];
    __shared__ int32_t s_tile_hist[8][64];
    __shared__ int32_t s_base_off[64];

    const int tid = threadIdx.x;
    const int tile = tid >> 5;
    const int tile_start = tile << 5;
    const int idx = blockIdx.x * 256 + tid;
    const bool valid = (idx < n);

    (&s_tile_hist[0][0])[tid] = 0;
    (&s_tile_hist[0][0])[tid + 256] = 0;
    if (tid < 64) {
        s_base_off[tid] = block_offsets[tid * num_blocks + blockIdx.x];
    }

    int32_t key = 0;
    int32_t val = 0;
    uint8_t my_bkt = 64;
    if (valid) {
        key = keys_src[idx];
        val = init_iota ? idx : vals_src[idx];
        my_bkt = static_cast<uint8_t>((key >> shift) & 63);
    }
    s_bkt[tid] = my_bkt;
    __syncthreads();

    if (valid) {
        atomicAdd(&s_tile_hist[tile][my_bkt], 1);
    }
    __syncthreads();

    if (valid) {
        int rank = s_base_off[my_bkt];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < tile) {
                rank += s_tile_hist[t][my_bkt];
            }
        }
        for (int j = tile_start; j < tid; ++j) {
            if (s_bkt[j] == my_bkt) {
                ++rank;
            }
        }
        keys_dst[rank] = key;
        vals_dst[rank] = val;
    }
}

inline void stable_radix_sort_18bit(
    const int32_t* keys_in,
    int32_t* keys_buf0,
    int32_t* keys_buf1,
    int32_t* vals_buf0,
    int32_t* order_out,
    int32_t* radix_hist,
    int32_t* radix_off,
    int32_t* block_sums,
    int n,
    musaStream_t stream)
{
    if (n <= 0) return;
    const int nb = (n + 255) / 256;
    const unsigned int g = static_cast<unsigned int>(nb);

    // Pass 0 (bits 0..5): keys_in -> (keys_buf0, order_out)
    radix6_hist_kernel<<<g, 256, 0, stream>>>(keys_in, radix_hist, n, 0, nb);
    exclusive_scan_i32(radix_hist, radix_off, block_sums, 64 * nb, stream);
    radix6_scatter_kernel<<<g, 256, 0, stream>>>(keys_in, nullptr, keys_buf0, order_out, radix_off, n, 0, nb, true);

    // Pass 1 (bits 6..11): (keys_buf0, order_out) -> (keys_buf1, vals_buf0)
    radix6_hist_kernel<<<g, 256, 0, stream>>>(keys_buf0, radix_hist, n, 6, nb);
    exclusive_scan_i32(radix_hist, radix_off, block_sums, 64 * nb, stream);
    radix6_scatter_kernel<<<g, 256, 0, stream>>>(keys_buf0, order_out, keys_buf1, vals_buf0, radix_off, n, 6, nb, false);

    // Pass 2 (bits 12..17): (keys_buf1, vals_buf0) -> (keys_buf0, order_out)
    radix6_hist_kernel<<<g, 256, 0, stream>>>(keys_buf1, radix_hist, n, 12, nb);
    exclusive_scan_i32(radix_hist, radix_off, block_sums, 64 * nb, stream);
    radix6_scatter_kernel<<<g, 256, 0, stream>>>(keys_buf1, vals_buf0, keys_buf0, order_out, radix_off, n, 12, nb, false);
}

template <int K>
__global__ void centers_extent_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ prims,
    float* __restrict__ centers,
    int32_t* __restrict__ max_ext_i32,
    int n)
{
    __shared__ float s_ext[256];
    const int tid = threadIdx.x;
    const int row = blockIdx.x * 256 + tid;
    float extent = 0.0f;
    if (row < n) {
        const int a = prims[K * row + 0];
        #pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            float lo = x[a * 3 + axis];
            float hi = lo;
            #pragma unroll
            for (int v_idx = 1; v_idx < K; ++v_idx) {
                const int v = prims[K * row + v_idx];
                const float val = x[v * 3 + axis];
                lo = fminf(lo, val);
                hi = fmaxf(hi, val);
            }
            centers[axis * n + row] = (lo + hi) * 0.5f;
            extent = fmaxf(extent, hi - lo);
        }
    }
    s_ext[tid] = extent;
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_ext[tid] = fmaxf(s_ext[tid], s_ext[tid + offset]);
        }
        __syncthreads();
    }
    if (tid == 0 && s_ext[0] > 0.0f) {
        atomicMax(max_ext_i32, __float_as_int(s_ext[0]));
    }
}

template <bool kPairMargin>
__global__ void keys_histogram_kernel(
    const float* __restrict__ centers,
    const int32_t* __restrict__ max_ext_i32,
    int32_t* __restrict__ keys,
    int32_t* __restrict__ counts_262k,
    float* __restrict__ cell_out,
    float radius,
    int n)
{
    const float extent = __int_as_float(max_ext_i32[0]);
    const float bound = kPairMargin ? extent : (extent * 0.5f);
    const float cell = (radius + bound) * 1.001f + 1.0e-6f;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        cell_out[0] = cell;
    }
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (row < n) {
        const int kx = static_cast<int>(floorf(centers[0 * n + row] / cell)) & 63;
        const int ky = static_cast<int>(floorf(centers[1 * n + row] / cell)) & 63;
        const int kz = static_cast<int>(floorf(centers[2 * n + row] / cell)) & 63;
        const int key = kx + 64 * ky + 4096 * kz;
        keys[row] = key;
        atomicAdd(&counts_262k[key], 1);
    }
}

template <int K>
__global__ void pack_primitives_qbboxes_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ prims,
    const int32_t* __restrict__ order,
    int32_t* __restrict__ vertices,
    float* __restrict__ coords,
    uint2* __restrict__ qbboxes,
    int n)
{
    const int dst = blockIdx.x * 256 + threadIdx.x;
    if (dst >= n) return;
    const int prim = order[dst];

    const int v0 = prims[prim * K + 0];
    const float x0 = x[v0 * 3 + 0], y0 = x[v0 * 3 + 1], z0 = x[v0 * 3 + 2];
    vertices[0 * n + dst] = v0;
    coords[0 * n + dst] = x0;
    coords[1 * n + dst] = y0;
    coords[2 * n + dst] = z0;

    const int v1 = prims[prim * K + 1];
    const float x1 = x[v1 * 3 + 0], y1 = x[v1 * 3 + 1], z1 = x[v1 * 3 + 2];
    vertices[1 * n + dst] = v1;
    coords[3 * n + dst] = x1;
    coords[4 * n + dst] = y1;
    coords[5 * n + dst] = z1;

    float lx = fminf(x0, x1), hx = fmaxf(x0, x1);
    float ly = fminf(y0, y1), hy = fmaxf(y0, y1);
    float lz = fminf(z0, z1), hz = fmaxf(z0, z1);

    if constexpr (K == 3) {
        const int v2 = prims[prim * 3 + 2];
        const float x2 = x[v2 * 3 + 0], y2 = x[v2 * 3 + 1], z2 = x[v2 * 3 + 2];
        vertices[2 * n + dst] = v2;
        coords[6 * n + dst] = x2;
        coords[7 * n + dst] = y2;
        coords[8 * n + dst] = z2;
        lx = fminf(lx, x2); hx = fmaxf(hx, x2);
        ly = fminf(ly, y2); hy = fmaxf(hy, y2);
        lz = fminf(lz, z2); hz = fmaxf(hz, z2);
    }

    qbboxes[dst] = make_qbbox(lx, hx, ly, hy, lz, hz);
}

template <int K>
__global__ void build_qbboxes_from_coords_kernel(
    const float* __restrict__ coords,
    uint2* __restrict__ qbboxes,
    int n)
{
    const int dst = blockIdx.x * 256 + threadIdx.x;
    if (dst >= n) return;
    float lx = coords[0 * n + dst], hx = lx;
    float ly = coords[1 * n + dst], hy = ly;
    float lz = coords[2 * n + dst], hz = lz;
    #pragma unroll
    for (int v = 1; v < K; ++v) {
        const float vx = coords[(v * 3 + 0) * n + dst];
        const float vy = coords[(v * 3 + 1) * n + dst];
        const float vz = coords[(v * 3 + 2) * n + dst];
        lx = fminf(lx, vx); hx = fmaxf(hx, vx);
        ly = fminf(ly, vy); hy = fmaxf(hy, vy);
        lz = fminf(lz, vz); hz = fmaxf(hz, vz);
    }
    qbboxes[dst] = make_qbbox(lx, hx, ly, hy, lz, hz);
}

__global__ void clamp_and_max_counts_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ kept_padded,
    int32_t* __restrict__ max_count_out,
    int rows,
    int limit)
{
    __shared__ int32_t s_max[256];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * 256 + tid;
    int32_t c = 0;
    if (idx < rows) {
        c = counts[idx];
        kept_padded[idx] = (limit > 0 && c > limit) ? limit : c;
    } else if (idx == rows) {
        kept_padded[rows] = 0;
    }
    s_max[tid] = c;
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_max[tid] = max(s_max[tid], s_max[tid + offset]);
        }
        __syncthreads();
    }
    if (tid == 0 && s_max[0] > 0) {
        atomicMax(max_count_out, s_max[0]);
    }
}

__global__ void finalize_slot_summary_kernel(
    const int32_t* __restrict__ slot_offsets,
    const int32_t* __restrict__ max_count_i32,
    int64_t* __restrict__ summary_i64,
    int rows,
    int summary_idx)
{
    summary_i64[summary_idx] = static_cast<int64_t>(slot_offsets[rows]);
    summary_i64[summary_idx + 1] = static_cast<int64_t>(max_count_i32[0]);
}

template <bool kCanonicalize>
__global__ void pack_pairs_kernel(
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ cached,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ sources,
    int32_t* __restrict__ targets,
    int n_rows,
    int cap)
{
    const int sub_row = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + sub_row;
    if (row >= n_rows) return;
    const int cnt = counts[row];
    if (cnt <= 0) return;
    const int off = offsets[row];
    const int64_t row_base = static_cast<int64_t>(row) * cap;
    for (int s = lane; s < cnt; s += 32) {
        const int tgt = cached[row_base + s];
        if constexpr (kCanonicalize) {
            sources[off + s] = min(row, tgt);
            targets[off + s] = max(row, tgt);
        } else {
            sources[off + s] = row;
            targets[off + s] = tgt;
        }
    }
}

// 8 rows x 16 lanes = 128 threads (1 MUSA hardware warp), zero barriers inside candidate loop!
template <bool kIsVt, bool kUseFilter>
__global__ void query_contacts_subwarp16_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ keys,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ vertices,
    const float* __restrict__ coords,
    const uint2* __restrict__ qbboxes,
    const int64_t* __restrict__ filters,
    const int32_t* __restrict__ filter_offsets,
    int32_t* __restrict__ targets,
    int32_t* __restrict__ counts,
    const float* __restrict__ cell_ptr,
    float radius,
    float epsilon,
    int n_rows,
    int n_prims,
    int cap)
{
    __shared__ int s_cnt[kRowsPerWarp];
    const int sub = threadIdx.x / kSubLanes;
    const int lane = threadIdx.x % kSubLanes;
    const int row = blockIdx.x * kRowsPerWarp + sub;

    if (lane == 0) {
        s_cnt[sub] = 0;
    }
    __syncthreads();

    if (row < n_rows) {
        int source, cx, cy, cz, a = 0, b = 0;
        float px, py, pz, qx = 0.0f, qy = 0.0f, qz = 0.0f;
        float plx, phx, ply, phy, plz, phz;
        if constexpr (kIsVt) {
            source = row;
            px = x[source * 3 + 0];
            py = x[source * 3 + 1];
            pz = x[source * 3 + 2];
            plx = phx = px;
            ply = phy = py;
            plz = phz = pz;
            const float cell = cell_ptr[0];
            cx = static_cast<int>(floorf(px / cell));
            cy = static_cast<int>(floorf(py / cell));
            cz = static_cast<int>(floorf(pz / cell));
        } else {
            source = order[row];
            const int key = keys[source];
            cx = key & 63;
            cy = (key >> 6) & 63;
            cz = (key >> 12) & 63;
            a = vertices[0 * n_prims + row];
            b = vertices[1 * n_prims + row];
            px = coords[0 * n_prims + row];
            py = coords[1 * n_prims + row];
            pz = coords[2 * n_prims + row];
            qx = coords[3 * n_prims + row];
            qy = coords[4 * n_prims + row];
            qz = coords[5 * n_prims + row];
            plx = fminf(px, qx); phx = fmaxf(px, qx);
            ply = fminf(py, qy); phy = fmaxf(py, qy);
            plz = fminf(pz, qz); phz = fmaxf(pz, qz);
        }

        const float r_qpad = radius + 1.0e-5f;
        const uint32_t q_ax = quant10_lo(plx - r_qpad), q_bx = quant10_hi(phx + r_qpad);
        const uint32_t q_ay = quant10_lo(ply - r_qpad), q_by = quant10_hi(phy + r_qpad);
        const uint32_t q_az = quant10_lo(plz - r_qpad), q_bz = quant10_hi(phz + r_qpad);
        const float r_aabb = radius + 1.0e-6f;
        const float r_aabb_sq = r_aabb * r_aabb;
        const int64_t target_base = static_cast<int64_t>(source) * cap;
        const int fstart = kUseFilter ? filter_offsets[source] : 0;
        const int fend = kUseFilter ? filter_offsets[source + 1] : 0;
        const int start_x = (cx - 1) & 63;

        for (int dz = -1; dz <= 1; ++dz) {
            const int z = (cz + dz) & 63;
            for (int dy = -1; dy <= 1; ++dy) {
                const int y = (cy + dy) & 63;
                const int base = z * 4096 + y * 64;
                #pragma unroll
                for (int seg = 0; seg < 2; ++seg) {
                    const int start = (seg == 0) ? start_x : 0;
                    const int end = (seg == 0) ? min(64, start_x + 3) : max(0, start_x + 3 - 64);
                    int first = offsets[base + start];
                    const int last = offsets[base + end];
                    if constexpr (!kIsVt) {
                        if (first < row + 1) first = row + 1;
                    }
                    for (int other_row = first + lane; other_row < last; other_row += kSubLanes) {
                        const uint2 qb = qbboxes[other_row];
                        if ((qb.y & 1023u) < q_ax || (qb.x & 1023u) > q_bx) continue;
                        if (((qb.y >> 10) & 1023u) < q_ay || ((qb.x >> 10) & 1023u) > q_by) continue;
                        if ((qb.y >> 20) < q_az || (qb.x >> 20) > q_bz) continue;

                        const int c = vertices[0 * n_prims + other_row];
                        const int d = vertices[1 * n_prims + other_row];
                        if constexpr (kIsVt) {
                            const int e = vertices[2 * n_prims + other_row];
                            if (source == c || source == d || source == e) continue;
                        } else {
                            if (a == c || a == d || b == c || b == d) continue;
                        }

                        const float ux = coords[0 * n_prims + other_row];
                        const float uy = coords[1 * n_prims + other_row];
                        const float uz = coords[2 * n_prims + other_row];
                        const float vx = coords[3 * n_prims + other_row];
                        const float vy = coords[4 * n_prims + other_row];
                        const float vz = coords[5 * n_prims + other_row];
                        if constexpr (kIsVt) {
                            const float wx = coords[6 * n_prims + other_row];
                            const float wy = coords[7 * n_prims + other_row];
                            const float wz = coords[8 * n_prims + other_row];
                            const float gx = bound_gap(px, px, fminf(ux, fminf(vx, wx)), fmaxf(ux, fmaxf(vx, wx)));
                            const float gy = bound_gap(py, py, fminf(uy, fminf(vy, wy)), fmaxf(uy, fmaxf(vy, wy)));
                            const float gz = bound_gap(pz, pz, fminf(uz, fminf(vz, wz)), fmaxf(uz, fmaxf(vz, wz)));
                            if (dot3(gx, gy, gz, gx, gy, gz) >= r_aabb_sq) continue;
                            if (triangle_distance(px, py, pz, ux, uy, uz, vx, vy, vz, wx, wy, wz) >= radius) continue;
                        } else {
                            const float gx = bound_gap(plx, phx, fminf(ux, vx), fmaxf(ux, vx));
                            const float gy = bound_gap(ply, phy, fminf(uy, vy), fmaxf(uy, vy));
                            const float gz = bound_gap(plz, phz, fminf(uz, vz), fmaxf(uz, vz));
                            if (dot3(gx, gy, gz, gx, gy, gz) >= r_aabb_sq) continue;
                            if (segment_distance(px, py, pz, qx, qy, qz, ux, uy, uz, vx, vy, vz, epsilon) >= radius) continue;
                        }

                        const int other = order[other_row];
                        if constexpr (kUseFilter) {
                            const int64_t fkey = static_cast<int64_t>(source) * static_cast<int64_t>(n_prims)
                                               + static_cast<int64_t>(other);
                            int flo = fstart, fhi = fend;
                            while (flo < fhi) {
                                const int fmid = (flo + fhi) >> 1;
                                if (filters[fmid] < fkey) flo = fmid + 1;
                                else fhi = fmid;
                            }
                            if (flo < fend && filters[flo] == fkey) continue;
                        }

                        const int slot = atomicAdd(&s_cnt[sub], 1);
                        if (slot < cap) {
                            targets[target_base + slot] = other;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if (row < n_rows && lane == 0) {
        counts[kIsVt ? row : order[row]] = s_cnt[sub];
    }
}

__global__ void query_cross_edges_subwarp16_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ src_edges,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ vertices,
    const float* __restrict__ coords,
    const uint2* __restrict__ qbboxes,
    int32_t* __restrict__ targets,
    int32_t* __restrict__ counts,
    const float* __restrict__ cell_ptr,
    float radius,
    float epsilon,
    int n_rows,
    int n_prims,
    int cap)
{
    __shared__ int s_cnt[kRowsPerWarp];
    const int sub = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int source = blockIdx.x * kRowsPerWarp + sub;

    if (lane == 0) {
        s_cnt[sub] = 0;
    }
    __syncthreads();

    if (source < n_rows) {
        const int a = src_edges[2 * source + 0];
        const int b = src_edges[2 * source + 1];
        const float px = x[a * 3 + 0], py = x[a * 3 + 1], pz = x[a * 3 + 2];
        const float qx = x[b * 3 + 0], qy = x[b * 3 + 1], qz = x[b * 3 + 2];
        const float plx = fminf(px, qx), phx = fmaxf(px, qx);
        const float ply = fminf(py, qy), phy = fmaxf(py, qy);
        const float plz = fminf(pz, qz), phz = fmaxf(pz, qz);
        const float cell = cell_ptr[0];
        const int cx = static_cast<int>(floorf((px + qx) * 0.5f / cell));
        const int cy = static_cast<int>(floorf((py + qy) * 0.5f / cell));
        const int cz = static_cast<int>(floorf((pz + qz) * 0.5f / cell));

        const float r_qpad = radius + 1.0e-5f;
        const uint32_t q_ax = quant10_lo(plx - r_qpad), q_bx = quant10_hi(phx + r_qpad);
        const uint32_t q_ay = quant10_lo(ply - r_qpad), q_by = quant10_hi(phy + r_qpad);
        const uint32_t q_az = quant10_lo(plz - r_qpad), q_bz = quant10_hi(phz + r_qpad);
        const float r_aabb = radius + 1.0e-6f;
        const float r_aabb_sq = r_aabb * r_aabb;
        const int64_t target_base = static_cast<int64_t>(source) * cap;
        const int start_x = (cx - 1) & 63;

        for (int dz = -1; dz <= 1; ++dz) {
            const int z = (cz + dz) & 63;
            for (int dy = -1; dy <= 1; ++dy) {
                const int y = (cy + dy) & 63;
                const int base = z * 4096 + y * 64;
                #pragma unroll
                for (int seg = 0; seg < 2; ++seg) {
                    const int start = (seg == 0) ? start_x : 0;
                    const int end = (seg == 0) ? min(64, start_x + 3) : max(0, start_x + 3 - 64);
                    const int first = max(offsets[base + start], 0);
                    const int last = offsets[base + end];
                    for (int other_row = first + lane; other_row < last; other_row += kSubLanes) {
                        const uint2 qb = qbboxes[other_row];
                        if ((qb.y & 1023u) < q_ax || (qb.x & 1023u) > q_bx) continue;
                        if (((qb.y >> 10) & 1023u) < q_ay || ((qb.x >> 10) & 1023u) > q_by) continue;
                        if ((qb.y >> 20) < q_az || (qb.x >> 20) > q_bz) continue;

                        const int c = vertices[0 * n_prims + other_row];
                        const int d = vertices[1 * n_prims + other_row];
                        if (a == c || a == d || b == c || b == d) continue;

                        const float ux = coords[0 * n_prims + other_row];
                        const float uy = coords[1 * n_prims + other_row];
                        const float uz = coords[2 * n_prims + other_row];
                        const float vx = coords[3 * n_prims + other_row];
                        const float vy = coords[4 * n_prims + other_row];
                        const float vz = coords[5 * n_prims + other_row];
                        const float gx = bound_gap(plx, phx, fminf(ux, vx), fmaxf(ux, vx));
                        const float gy = bound_gap(ply, phy, fminf(uy, vy), fmaxf(uy, vy));
                        const float gz = bound_gap(plz, phz, fminf(uz, vz), fmaxf(uz, vz));
                        if (dot3(gx, gy, gz, gx, gy, gz) < r_aabb_sq
                            && segment_distance(px, py, pz, qx, qy, qz, ux, uy, uz, vx, vy, vz, epsilon) < radius) {
                            const int slot = atomicAdd(&s_cnt[sub], 1);
                            if (slot < cap) {
                                targets[target_base + slot] = order[other_row];
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if (source < n_rows && lane == 0) {
        counts[source] = s_cnt[sub];
    }
}

}  // namespace

void musa_build_qbboxes(
    torch::Tensor coords,
    torch::Tensor qbboxes,
    int64_t n_prims,
    int64_t k_verts,
    int64_t stream_ptr)
{
    const int n = static_cast<int>(n_prims);
    if (n <= 0) return;
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const unsigned int grid = static_cast<unsigned int>((n + 255) / 256);
    uint2* qb_ptr = reinterpret_cast<uint2*>(qbboxes.data_ptr<int32_t>());
    if (k_verts == 3) {
        build_qbboxes_from_coords_kernel<3><<<grid, 256, 0, stream>>>(coords.data_ptr<float>(), qb_ptr, n);
    } else {
        build_qbboxes_from_coords_kernel<2><<<grid, 256, 0, stream>>>(coords.data_ptr<float>(), qb_ptr, n);
    }
}

void musa_grid_query_slot(
    torch::Tensor positions,
    torch::Tensor primitives,
    torch::Tensor filters,
    torch::Tensor filter_offsets,
    torch::Tensor targets,
    torch::Tensor counts,
    torch::Tensor kept_padded,
    torch::Tensor slot_offsets,
    torch::Tensor summary_i64,
    torch::Tensor counts_262k,
    torch::Tensor offsets_262k,
    torch::Tensor block_sums_i32,
    torch::Tensor aux_i32,
    torch::Tensor cell_f32,
    torch::Tensor keys_in,
    torch::Tensor keys_buf0,
    torch::Tensor keys_buf1,
    torch::Tensor vals_buf0,
    torch::Tensor order_i32,
    torch::Tensor radix_hist_i32,
    torch::Tensor radix_off_i32,
    torch::Tensor centers_f32,
    torch::Tensor vertices_i32,
    torch::Tensor coords_f32,
    torch::Tensor qbboxes_i32,
    double radius,
    double epsilon,
    int64_t cap,
    int64_t limit,
    bool is_vt,
    bool use_filter,
    int64_t summary_idx,
    int64_t stream_ptr)
{
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const int n = static_cast<int>(primitives.size(0));
    const int rows = static_cast<int>(counts.numel());
    TORCH_CHECK(rows + 1 <= kScanItemsPerBlock * 1024, "GridQuery rows exceed 2-level scan limit");
    if (n == 0 || rows == 0) {
        if (rows > 0) {
            musaMemsetAsync(counts.data_ptr<int32_t>(), 0, sizeof(int32_t) * rows, stream);
            musaMemsetAsync(kept_padded.data_ptr<int32_t>(), 0, sizeof(int32_t) * (rows + 1), stream);
            musaMemsetAsync(slot_offsets.data_ptr<int32_t>(), 0, sizeof(int32_t) * (rows + 1), stream);
        }
        musaMemsetAsync(summary_i64.data_ptr<int64_t>() + summary_idx, 0, sizeof(int64_t) * 2, stream);
        return;
    }

    musaMemsetAsync(counts_262k.data_ptr<int32_t>(), 0, sizeof(int32_t) * (kGridCells + 1), stream);
    musaMemsetAsync(aux_i32.data_ptr<int32_t>(), 0, sizeof(int32_t) * 2, stream);

    const unsigned int prim_grid = static_cast<unsigned int>((n + 255) / 256);
    const float r = static_cast<float>(radius);
    const float eps = static_cast<float>(epsilon);
    int32_t* max_ext_ptr = aux_i32.data_ptr<int32_t>();
    int32_t* max_cnt_ptr = max_ext_ptr + 1;
    uint2* qb_ptr = reinterpret_cast<uint2*>(qbboxes_i32.data_ptr<int32_t>());

    if (is_vt) {
        centers_extent_kernel<3><<<prim_grid, 256, 0, stream>>>(
            positions.data_ptr<float>(), primitives.data_ptr<int32_t>(),
            centers_f32.data_ptr<float>(), max_ext_ptr, n);
        keys_histogram_kernel<false><<<prim_grid, 256, 0, stream>>>(
            centers_f32.data_ptr<float>(), max_ext_ptr,
            keys_in.data_ptr<int32_t>(), counts_262k.data_ptr<int32_t>(),
            cell_f32.data_ptr<float>(), r, n);
    } else {
        centers_extent_kernel<2><<<prim_grid, 256, 0, stream>>>(
            positions.data_ptr<float>(), primitives.data_ptr<int32_t>(),
            centers_f32.data_ptr<float>(), max_ext_ptr, n);
        keys_histogram_kernel<true><<<prim_grid, 256, 0, stream>>>(
            centers_f32.data_ptr<float>(), max_ext_ptr,
            keys_in.data_ptr<int32_t>(), counts_262k.data_ptr<int32_t>(),
            cell_f32.data_ptr<float>(), r, n);
    }

    exclusive_scan_i32(
        counts_262k.data_ptr<int32_t>(),
        offsets_262k.data_ptr<int32_t>(),
        block_sums_i32.data_ptr<int32_t>(),
        kGridCells + 1,
        stream);

    stable_radix_sort_18bit(
        keys_in.data_ptr<int32_t>(),
        keys_buf0.data_ptr<int32_t>(),
        keys_buf1.data_ptr<int32_t>(),
        vals_buf0.data_ptr<int32_t>(),
        order_i32.data_ptr<int32_t>(),
        radix_hist_i32.data_ptr<int32_t>(),
        radix_off_i32.data_ptr<int32_t>(),
        block_sums_i32.data_ptr<int32_t>(),
        n,
        stream);

    if (is_vt) {
        pack_primitives_qbboxes_kernel<3><<<prim_grid, 256, 0, stream>>>(
            positions.data_ptr<float>(), primitives.data_ptr<int32_t>(),
            order_i32.data_ptr<int32_t>(), vertices_i32.data_ptr<int32_t>(),
            coords_f32.data_ptr<float>(), qb_ptr, n);
    } else {
        pack_primitives_qbboxes_kernel<2><<<prim_grid, 256, 0, stream>>>(
            positions.data_ptr<float>(), primitives.data_ptr<int32_t>(),
            order_i32.data_ptr<int32_t>(), vertices_i32.data_ptr<int32_t>(),
            coords_f32.data_ptr<float>(), qb_ptr, n);
    }

    const int c = static_cast<int>(cap);
    const int lim = static_cast<int>(limit);
    const unsigned int q_grid = static_cast<unsigned int>((rows + kRowsPerWarp - 1) / kRowsPerWarp);

    auto launch_q = [&](auto vt_tag, auto filt_tag) {
        query_contacts_subwarp16_kernel<decltype(vt_tag)::value, decltype(filt_tag)::value><<<q_grid, kWarpBlock, 0, stream>>>(
            positions.data_ptr<float>(),
            order_i32.data_ptr<int32_t>(),
            keys_in.data_ptr<int32_t>(),
            offsets_262k.data_ptr<int32_t>(),
            vertices_i32.data_ptr<int32_t>(),
            coords_f32.data_ptr<float>(),
            qb_ptr,
            use_filter ? filters.data_ptr<int64_t>() : nullptr,
            use_filter ? filter_offsets.data_ptr<int32_t>() : nullptr,
            targets.data_ptr<int32_t>(),
            counts.data_ptr<int32_t>(),
            cell_f32.data_ptr<float>(),
            r, eps, rows, n, c);
    };

    if (is_vt) {
        if (use_filter) launch_q(std::true_type{}, std::true_type{});
        else launch_q(std::true_type{}, std::false_type{});
    } else {
        if (use_filter) launch_q(std::false_type{}, std::true_type{});
        else launch_q(std::false_type{}, std::false_type{});
    }

    const unsigned int row_grid = static_cast<unsigned int>((rows + 256) / 256);
    clamp_and_max_counts_kernel<<<row_grid, 256, 0, stream>>>(
        counts.data_ptr<int32_t>(),
        kept_padded.data_ptr<int32_t>(),
        max_cnt_ptr,
        rows,
        lim);

    exclusive_scan_i32(
        kept_padded.data_ptr<int32_t>(),
        slot_offsets.data_ptr<int32_t>(),
        block_sums_i32.data_ptr<int32_t>(),
        rows + 1,
        stream);

    finalize_slot_summary_kernel<<<1, 1, 0, stream>>>(
        slot_offsets.data_ptr<int32_t>(), max_cnt_ptr,
        summary_i64.data_ptr<int64_t>(), rows, static_cast<int>(summary_idx));
}

void musa_query_contacts(
    torch::Tensor positions,
    torch::Tensor order,
    torch::Tensor keys,
    torch::Tensor offsets,
    torch::Tensor vertices,
    torch::Tensor coords,
    torch::Tensor qbboxes,
    torch::Tensor filters,
    torch::Tensor filter_offsets,
    torch::Tensor targets,
    torch::Tensor counts,
    torch::Tensor cell,
    double radius,
    double epsilon,
    int64_t n_prims,
    int64_t cap,
    bool is_vt,
    bool use_filter,
    int64_t stream_ptr)
{
    const int rows = static_cast<int>(counts.numel());
    if (rows == 0) return;
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const float r = static_cast<float>(radius);
    const float eps = static_cast<float>(epsilon);
    const int n = static_cast<int>(n_prims);
    const int c = static_cast<int>(cap);
    const unsigned int q_grid = static_cast<unsigned int>((rows + kRowsPerWarp - 1) / kRowsPerWarp);
    const uint2* qb_ptr = reinterpret_cast<const uint2*>(qbboxes.data_ptr<int32_t>());

    auto launch = [&](auto vt_tag, auto filt_tag) {
        query_contacts_subwarp16_kernel<decltype(vt_tag)::value, decltype(filt_tag)::value><<<q_grid, kWarpBlock, 0, stream>>>(
            positions.data_ptr<float>(),
            order.data_ptr<int32_t>(),
            keys.data_ptr<int32_t>(),
            offsets.data_ptr<int32_t>(),
            vertices.data_ptr<int32_t>(),
            coords.data_ptr<float>(),
            qb_ptr,
            use_filter ? filters.data_ptr<int64_t>() : nullptr,
            use_filter ? filter_offsets.data_ptr<int32_t>() : nullptr,
            targets.data_ptr<int32_t>(),
            counts.data_ptr<int32_t>(),
            cell.data_ptr<float>(),
            r, eps, rows, n, c);
    };

    if (is_vt) {
        if (use_filter) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (use_filter) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
}

void musa_query_cross_edges(
    torch::Tensor positions,
    torch::Tensor src_edges,
    torch::Tensor order,
    torch::Tensor offsets,
    torch::Tensor vertices,
    torch::Tensor coords,
    torch::Tensor qbboxes,
    torch::Tensor targets,
    torch::Tensor counts,
    torch::Tensor cell,
    double radius,
    double epsilon,
    int64_t n_prims,
    int64_t cap,
    int64_t stream_ptr)
{
    const int rows = static_cast<int>(counts.numel());
    if (rows == 0) return;
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const unsigned int q_grid = static_cast<unsigned int>((rows + kRowsPerWarp - 1) / kRowsPerWarp);
    const uint2* qb_ptr = reinterpret_cast<const uint2*>(qbboxes.data_ptr<int32_t>());
    query_cross_edges_subwarp16_kernel<<<q_grid, kWarpBlock, 0, stream>>>(
        positions.data_ptr<float>(),
        src_edges.data_ptr<int32_t>(),
        order.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        vertices.data_ptr<int32_t>(),
        coords.data_ptr<float>(),
        qb_ptr,
        targets.data_ptr<int32_t>(),
        counts.data_ptr<int32_t>(),
        cell.data_ptr<float>(),
        static_cast<float>(radius),
        static_cast<float>(epsilon),
        rows,
        static_cast<int>(n_prims),
        static_cast<int>(cap));
}

void musa_pack_pairs(
    torch::Tensor counts,
    torch::Tensor cached,
    torch::Tensor offsets,
    torch::Tensor sources,
    torch::Tensor targets,
    int64_t n_rows,
    int64_t cap,
    bool canonicalize,
    int64_t stream_ptr)
{
    if (n_rows <= 0) return;
    musaStream_t stream = reinterpret_cast<musaStream_t>(static_cast<uintptr_t>(stream_ptr));
    const unsigned int grid = static_cast<unsigned int>((n_rows + 3) / 4);
    if (canonicalize) {
        pack_pairs_kernel<true><<<grid, kWarpBlock, 0, stream>>>(
            counts.data_ptr<int32_t>(),
            cached.data_ptr<int32_t>(),
            offsets.data_ptr<int32_t>(),
            sources.data_ptr<int32_t>(),
            targets.data_ptr<int32_t>(),
            static_cast<int>(n_rows),
            static_cast<int>(cap));
    } else {
        pack_pairs_kernel<false><<<grid, kWarpBlock, 0, stream>>>(
            counts.data_ptr<int32_t>(),
            cached.data_ptr<int32_t>(),
            offsets.data_ptr<int32_t>(),
            sources.data_ptr<int32_t>(),
            targets.data_ptr<int32_t>(),
            static_cast<int>(n_rows),
            static_cast<int>(cap));
    }
}
"""


def load_musa_hash_ext():
    global _HASH_EXT_CACHE
    if _HASH_EXT_CACHE is not None:
        return _HASH_EXT_CACHE

    digest = hashlib.sha256((_CPP_SRC + _MUSA_SRC).encode("utf-8")).hexdigest()[:12]
    ext_name = f"nedo_musa_hash_{digest}"
    build_dir = Path(os.environ.get("NEDO_MUSA_EXT_CACHE", Path.home() / ".cache" / "nedo_musa_ext")) / ext_name
    so_path = build_dir / f"{ext_name}.so"
    if so_path.exists():
        spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _HASH_EXT_CACHE = module
            return _HASH_EXT_CACHE

    from torch_musa.utils.musa_extension import load_inline

    if os.environ.get("NEDO_MUSA_MULTIARCH") != "1" and torch.musa.is_available():
        props = torch.musa.get_device_properties(torch.musa.current_device())
        os.environ["TORCH_MUSA_ARCH_LIST"] = f"{props.major}.{props.minor}"
    build_dir.mkdir(parents=True, exist_ok=True)
    _HASH_EXT_CACHE = load_inline(
        name=ext_name,
        cpp_sources=[_CPP_SRC],
        musa_sources=[_MUSA_SRC],
        functions=[
            "musa_build_qbboxes",
            "musa_grid_query_slot",
            "musa_query_contacts",
            "musa_query_cross_edges",
            "musa_pack_pairs",
        ],
        build_directory=str(build_dir),
        extra_cflags=["-O3"],
        extra_musa_cflags=["-O3"],
        verbose=False,
    )
    return _HASH_EXT_CACHE
