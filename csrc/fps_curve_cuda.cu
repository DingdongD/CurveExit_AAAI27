
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <thrust/device_vector.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <map>
#include <utility>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace cg = cooperative_groups;

__device__ __forceinline__ int bitexit_mss_abs_lb_d(int d) {
    if (d <= 0) return 0;
    int p = 31 - __clz((unsigned int)d);
    int second = (p >= 1) ? ((d >> (p - 1)) & 1) : 0;
    return second == 0 ? (1 << p) : (3 << (p - 1));
}

__device__ __forceinline__ long long bitexit_lower_bound_units_sq_d(
    int qx, int qy, int qz,
    int px, int py, int pz
) {
    int lx = max(0, bitexit_mss_abs_lb_d(abs(qx - px)) - 1);
    int ly = max(0, bitexit_mss_abs_lb_d(abs(qy - py)) - 1);
    int lz = max(0, bitexit_mss_abs_lb_d(abs(qz - pz)) - 1);
    return (long long)lx * lx + (long long)ly * ly + (long long)lz * lz;
}

__device__ __forceinline__ void unpack_quantized64_d(
    long long packed,
    int bits,
    unsigned long long mask,
    int& x,
    int& y,
    int& z)
{
    unsigned long long value = (unsigned long long)packed;
    x = (int)(value & mask);
    y = (int)((value >> bits) & mask);
    z = (int)((value >> (bits * 2)) & mask);
}

__device__ __forceinline__ long long bitserial_update_dist2_d(
    int qx, int qy, int qz,
    int px, int py, int pz,
    int bits,
    long long prev,
    unsigned long long& bit_steps,
    unsigned long long& early_exits,
    unsigned long long& saved_bits)
{
    const long long INF = 0x1fffffffffffffffLL;
    long long dist2 = 0;
    long long sx = 0, sy = 0, sz = 0;
    bool can_exit = prev < INF;
    for (int step = 1; step <= bits; step++) {
        int bit = bits - step;
        int dx = ((qx >> bit) & 1) - ((px >> bit) & 1);
        int dy = ((qy >> bit) & 1) - ((py >> bit) & 1);
        int dz = ((qz >> bit) & 1) - ((pz >> bit) & 1);
        long long cross = (long long)dx * sx + (long long)dy * sy + (long long)dz * sz;
        dist2 = (dist2 << 2) + (dx * dx + dy * dy + dz * dz) + (cross << 2);
        sx = (sx << 1) + dx;
        sy = (sy << 1) + dy;
        sz = (sz << 1) + dz;
        bit_steps++;

        long long h = (sx == 0 ? 0 : 2 * llabs(sx) - 1)
                    + (sy == 0 ? 0 : 2 * llabs(sy) - 1)
                    + (sz == 0 ? 0 : 2 * llabs(sz) - 1);
        int rem = bits - step;
        long long lowbound = (dist2 - h) << (2 * rem);
        if (can_exit && lowbound >= prev) {
            early_exits++;
            saved_bits += (unsigned long long)rem;
            return prev;
        }
    }
    return dist2 < prev ? dist2 : prev;
}

__device__ __forceinline__ long long quantized_dist2_3d_d(
    int qx, int qy, int qz,
    int px, int py, int pz)
{
    long long dx = (long long)qx - (long long)px;
    long long dy = (long long)qy - (long long)py;
    long long dz = (long long)qz - (long long)pz;
    return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ long long quantized_bbox_lower_sq_d(
    int qx, int qy, int qz,
    int mnx, int mny, int mnz,
    int mxx, int mxy, int mxz)
{
    long long dx = 0, dy = 0, dz = 0;
    if (qx < mnx) dx = (long long)mnx - (long long)qx;
    else if (qx > mxx) dx = (long long)qx - (long long)mxx;
    if (qy < mny) dy = (long long)mny - (long long)qy;
    else if (qy > mxy) dy = (long long)qy - (long long)mxy;
    if (qz < mnz) dz = (long long)mnz - (long long)qz;
    else if (qz > mxz) dz = (long long)qz - (long long)mxz;
    return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ long long quantized_bbox_lower_sq_d(
    int qx, int qy, int qz,
    const int4& mn,
    const int4& mx)
{
    return quantized_bbox_lower_sq_d(qx, qy, qz, mn.x, mn.y, mn.z, mx.x, mx.y, mx.z);
}

__device__ __forceinline__ long long bitserial_update_dist2_16_d(
    int qx, int qy, int qz,
    int px, int py, int pz,
    long long prev,
    unsigned long long& bit_steps,
    unsigned long long& early_exits,
    unsigned long long& saved_bits)
{
    const long long INF = 0x1fffffffffffffffLL;
    if (prev >= INF) {
        bit_steps += 16ULL;
        return quantized_dist2_3d_d(qx, qy, qz, px, py, pz);
    }
    long long dist2 = 0;
    long long sx = 0, sy = 0, sz = 0;
#pragma unroll
    for (int step = 1; step <= 16; step++) {
        int bit = 16 - step;
        int dx = ((qx >> bit) & 1) - ((px >> bit) & 1);
        int dy = ((qy >> bit) & 1) - ((py >> bit) & 1);
        int dz = ((qz >> bit) & 1) - ((pz >> bit) & 1);
        long long cross = (long long)dx * sx + (long long)dy * sy + (long long)dz * sz;
        dist2 = (dist2 << 2) + (dx * dx + dy * dy + dz * dz) + (cross << 2);
        sx = (sx << 1) + dx;
        sy = (sy << 1) + dy;
        sz = (sz << 1) + dz;
        bit_steps++;

        long long h = (sx == 0 ? 0 : 2 * llabs(sx) - 1)
                    + (sy == 0 ? 0 : 2 * llabs(sy) - 1)
                    + (sz == 0 ? 0 : 2 * llabs(sz) - 1);
        int rem = 16 - step;
        long long lowbound = (dist2 - h) << (2 * rem);
        if (lowbound >= prev) {
            early_exits++;
            saved_bits += (unsigned long long)rem;
            return prev;
        }
    }
    return dist2 < prev ? dist2 : prev;
}

__device__ __forceinline__ long long bitserial_update_dist2_16_prefix4_d(
    int qx, int qy, int qz,
    int px, int py, int pz,
    long long prev,
    unsigned long long& bit_steps,
    unsigned long long& early_exits,
    unsigned long long& saved_bits)
{
    const long long INF = 0x1fffffffffffffffLL;
    if (prev >= INF) {
        bit_steps += 16ULL;
        return quantized_dist2_3d_d(qx, qy, qz, px, py, pz);
    }
    long long dist2 = 0;
    long long sx = 0, sy = 0, sz = 0;
#pragma unroll
    for (int step = 1; step <= 4; step++) {
        int bit = 16 - step;
        int dx = ((qx >> bit) & 1) - ((px >> bit) & 1);
        int dy = ((qy >> bit) & 1) - ((py >> bit) & 1);
        int dz = ((qz >> bit) & 1) - ((pz >> bit) & 1);
        long long cross = (long long)dx * sx + (long long)dy * sy + (long long)dz * sz;
        dist2 = (dist2 << 2) + (dx * dx + dy * dy + dz * dz) + (cross << 2);
        sx = (sx << 1) + dx;
        sy = (sy << 1) + dy;
        sz = (sz << 1) + dz;
    }
    bit_steps += 4ULL;
    long long h = (sx == 0 ? 0 : 2 * llabs(sx) - 1)
                + (sy == 0 ? 0 : 2 * llabs(sy) - 1)
                + (sz == 0 ? 0 : 2 * llabs(sz) - 1);
    long long lowbound = (dist2 - h) << 24;
    if (lowbound >= prev) {
        early_exits++;
        saved_bits += 12ULL;
        return prev;
    }
    bit_steps += 4ULL;
    long long full = quantized_dist2_3d_d(qx, qy, qz, px, py, pz);
    return full < prev ? full : prev;
}

__device__ __forceinline__ uint32_t spread_bits_d(uint32_t x) {
    x &= 0x3FFu;
    x = (x | (x << 16u)) & 0x030000FFu;
    x = (x | (x <<  8u)) & 0x0300F00Fu;
    x = (x | (x <<  4u)) & 0x030C30C3u;
    x = (x | (x <<  2u)) & 0x09249249u;
    return x;
}
__device__ __forceinline__ uint32_t morton3d_d(uint32_t x, uint32_t y, uint32_t z) {
    return spread_bits_d(x) | (spread_bits_d(y) << 1u) | (spread_bits_d(z) << 2u);
}
__device__ __forceinline__ uint32_t hilbert3d_d(uint32_t x, uint32_t y, uint32_t z, int bits) {
    uint32_t X[3] = {x, y, z};
    for (uint32_t Q = (1u << (bits - 1)); Q > 1u; Q >>= 1u) {
        uint32_t P = Q - 1u;
        for (int i = 0; i < 3; i++) {
            if (X[i] & Q) {
                X[0] ^= P;
            } else {
                uint32_t t = (X[0] ^ X[i]) & P;
                X[0] ^= t; X[i] ^= t;
            }
        }
    }
    for (int i = 1; i < 3; i++) X[i] ^= X[i - 1];
    uint32_t t = 0u;
    for (uint32_t Q = (1u << (bits - 1)); Q > 1u; Q >>= 1u)
        if (X[2] & Q) t ^= Q - 1u;
    for (int i = 0; i < 3; i++) X[i] ^= t;
    uint32_t code = 0u;
    for (int bit = 0; bit < bits; bit++)
        for (int dim = 0; dim < 3; dim++) {
            uint32_t b2 = (X[dim] >> (bits - 1 - bit)) & 1u;
            code |= b2 << (3 * bits - 1 - (bit * 3 + dim));
        }
    return code;
}

__global__ void encode_kernel(
    const float* pts, uint32_t* codes,
    float lo_x, float lo_y, float lo_z,
    float span_x, float span_y, float span_z,
    int N, int bits, int use_hilbert)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int GRID = (1 << bits) - 1;
    float span = fmaxf(fmaxf(span_x, span_y), span_z);
    span = fmaxf(span, 1e-9f);
    auto clamp_q = [&](float v, float lo) -> uint32_t {
        int q = (int)lroundf((v - lo) / span * (float)GRID);
        if (q < 0) q = 0; if (q > GRID) q = GRID;
        return (uint32_t)q;
    };
    uint32_t qx = clamp_q(pts[i*3+0], lo_x);
    uint32_t qy = clamp_q(pts[i*3+1], lo_y);
    uint32_t qz = clamp_q(pts[i*3+2], lo_z);
    codes[i] = use_hilbert ? hilbert3d_d(qx, qy, qz, bits) : morton3d_d(qx, qy, qz);
}

__global__ void bounds_partial_kernel(
    const float* __restrict__ pts,
    float* __restrict__ partial,
    int N)
{
    extern __shared__ float smem[];
    float* mnx = smem;
    float* mny = mnx + blockDim.x;
    float* mnz = mny + blockDim.x;
    float* mxx = mnz + blockDim.x;
    float* mxy = mxx + blockDim.x;
    float* mxz = mxy + blockDim.x;

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float lx = 1e30f, ly = 1e30f, lz = 1e30f;
    float hx = -1e30f, hy = -1e30f, hz = -1e30f;
    if (i < N) {
        lx = hx = pts[i * 3 + 0];
        ly = hy = pts[i * 3 + 1];
        lz = hz = pts[i * 3 + 2];
    }
    mnx[tid] = lx; mny[tid] = ly; mnz[tid] = lz;
    mxx[tid] = hx; mxy[tid] = hy; mxz[tid] = hz;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            mnx[tid] = fminf(mnx[tid], mnx[tid + stride]);
            mny[tid] = fminf(mny[tid], mny[tid + stride]);
            mnz[tid] = fminf(mnz[tid], mnz[tid + stride]);
            mxx[tid] = fmaxf(mxx[tid], mxx[tid + stride]);
            mxy[tid] = fmaxf(mxy[tid], mxy[tid + stride]);
            mxz[tid] = fmaxf(mxz[tid], mxz[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        float* p = partial + blockIdx.x * 6;
        p[0] = mnx[0]; p[1] = mny[0]; p[2] = mnz[0];
        p[3] = mxx[0]; p[4] = mxy[0]; p[5] = mxz[0];
    }
}

__global__ void bounds_finalize_kernel(
    const float* __restrict__ partial,
    float* __restrict__ bounds,
    int num_blocks)
{
    extern __shared__ float smem[];
    float* mnx = smem;
    float* mny = mnx + blockDim.x;
    float* mnz = mny + blockDim.x;
    float* mxx = mnz + blockDim.x;
    float* mxy = mxx + blockDim.x;
    float* mxz = mxy + blockDim.x;

    int tid = threadIdx.x;
    float lx = 1e30f, ly = 1e30f, lz = 1e30f;
    float hx = -1e30f, hy = -1e30f, hz = -1e30f;
    for (int b = tid; b < num_blocks; b += blockDim.x) {
        const float* p = partial + b * 6;
        lx = fminf(lx, p[0]); ly = fminf(ly, p[1]); lz = fminf(lz, p[2]);
        hx = fmaxf(hx, p[3]); hy = fmaxf(hy, p[4]); hz = fmaxf(hz, p[5]);
    }
    mnx[tid] = lx; mny[tid] = ly; mnz[tid] = lz;
    mxx[tid] = hx; mxy[tid] = hy; mxz[tid] = hz;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            mnx[tid] = fminf(mnx[tid], mnx[tid + stride]);
            mny[tid] = fminf(mny[tid], mny[tid + stride]);
            mnz[tid] = fminf(mnz[tid], mnz[tid + stride]);
            mxx[tid] = fmaxf(mxx[tid], mxx[tid + stride]);
            mxy[tid] = fmaxf(mxy[tid], mxy[tid + stride]);
            mxz[tid] = fmaxf(mxz[tid], mxz[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        bounds[0] = mnx[0];
        bounds[1] = mny[0];
        bounds[2] = mnz[0];
        bounds[3] = fmaxf(mxx[0] - mnx[0], 1e-9f);
        bounds[4] = fmaxf(mxy[0] - mny[0], 1e-9f);
        bounds[5] = fmaxf(mxz[0] - mnz[0], 1e-9f);
    }
}

__global__ void encode_kernel_from_bounds(
    const float* pts,
    uint32_t* codes,
    const float* __restrict__ bounds,
    int N,
    int bits,
    int use_hilbert)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int GRID = (1 << bits) - 1;
    float span = fmaxf(fmaxf(bounds[3], bounds[4]), bounds[5]);
    span = fmaxf(span, 1e-9f);
    auto clamp_q = [&](float v, float lo) -> uint32_t {
        int q = (int)lroundf((v - lo) / span * (float)GRID);
        if (q < 0) q = 0; if (q > GRID) q = GRID;
        return (uint32_t)q;
    };
    uint32_t qx = clamp_q(pts[i * 3 + 0], bounds[0]);
    uint32_t qy = clamp_q(pts[i * 3 + 1], bounds[1]);
    uint32_t qz = clamp_q(pts[i * 3 + 2], bounds[2]);
    codes[i] = use_hilbert ? hilbert3d_d(qx, qy, qz, bits) : morton3d_d(qx, qy, qz);
}

__global__ void encode_quantize_kernel_from_bounds(
    const float* pts,
    uint32_t* codes,
    int* qx, int* qy, int* qz,
    const float* __restrict__ bounds,
    int N,
    int curve_bits,
    int bitexit_bits,
    int use_hilbert)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int curve_grid = (1 << curve_bits) - 1;
    int bitexit_grid = (1 << bitexit_bits) - 1;
    float iso_span = fmaxf(fmaxf(bounds[3], bounds[4]), bounds[5]);
    iso_span = fmaxf(iso_span, 1e-9f);
    float inv_bitexit_scale = (float)bitexit_grid / iso_span;

    int bqx = (int)lrintf((pts[i * 3 + 0] - bounds[0]) * inv_bitexit_scale);
    int bqy = (int)lrintf((pts[i * 3 + 1] - bounds[1]) * inv_bitexit_scale);
    int bqz = (int)lrintf((pts[i * 3 + 2] - bounds[2]) * inv_bitexit_scale);
    if (bqx < 0) bqx = 0; if (bqx > bitexit_grid) bqx = bitexit_grid;
    if (bqy < 0) bqy = 0; if (bqy > bitexit_grid) bqy = bitexit_grid;
    if (bqz < 0) bqz = 0; if (bqz > bitexit_grid) bqz = bitexit_grid;
    qx[i] = bqx; qy[i] = bqy; qz[i] = bqz;

    unsigned long long half = (unsigned long long)bitexit_grid / 2ULL;
    int cqx = (int)(((unsigned long long)bqx * (unsigned long long)curve_grid + half) / (unsigned long long)bitexit_grid);
    int cqy = (int)(((unsigned long long)bqy * (unsigned long long)curve_grid + half) / (unsigned long long)bitexit_grid);
    int cqz = (int)(((unsigned long long)bqz * (unsigned long long)curve_grid + half) / (unsigned long long)bitexit_grid);
    if (cqx < 0) cqx = 0; if (cqx > curve_grid) cqx = curve_grid;
    if (cqy < 0) cqy = 0; if (cqy > curve_grid) cqy = curve_grid;
    if (cqz < 0) cqz = 0; if (cqz > curve_grid) cqz = curve_grid;
    codes[i] = use_hilbert ? hilbert3d_d((uint32_t)cqx, (uint32_t)cqy, (uint32_t)cqz, curve_bits)
                            : morton3d_d((uint32_t)cqx, (uint32_t)cqy, (uint32_t)cqz);
}

__global__ void encode_quantize_kernel(
    const float* pts,
    uint32_t* codes,
    int* qx, int* qy, int* qz,
    float lo_x, float lo_y, float lo_z,
    float iso_span,
    int N,
    int curve_bits,
    int bitexit_bits,
    int use_hilbert)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int curve_grid = (1 << curve_bits) - 1;
    int bitexit_grid = (1 << bitexit_bits) - 1;
    iso_span = fmaxf(iso_span, 1e-9f);
    float inv_bitexit_scale = (float)bitexit_grid / iso_span;

    int bqx = (int)lrintf((pts[i * 3 + 0] - lo_x) * inv_bitexit_scale);
    int bqy = (int)lrintf((pts[i * 3 + 1] - lo_y) * inv_bitexit_scale);
    int bqz = (int)lrintf((pts[i * 3 + 2] - lo_z) * inv_bitexit_scale);
    if (bqx < 0) bqx = 0; if (bqx > bitexit_grid) bqx = bitexit_grid;
    if (bqy < 0) bqy = 0; if (bqy > bitexit_grid) bqy = bitexit_grid;
    if (bqz < 0) bqz = 0; if (bqz > bitexit_grid) bqz = bitexit_grid;
    qx[i] = bqx; qy[i] = bqy; qz[i] = bqz;

    unsigned long long half = (unsigned long long)bitexit_grid / 2ULL;
    int cqx = (int)(((unsigned long long)bqx * (unsigned long long)curve_grid + half) / (unsigned long long)bitexit_grid);
    int cqy = (int)(((unsigned long long)bqy * (unsigned long long)curve_grid + half) / (unsigned long long)bitexit_grid);
    int cqz = (int)(((unsigned long long)bqz * (unsigned long long)curve_grid + half) / (unsigned long long)bitexit_grid);
    if (cqx < 0) cqx = 0; if (cqx > curve_grid) cqx = curve_grid;
    if (cqy < 0) cqy = 0; if (cqy > curve_grid) cqy = curve_grid;
    if (cqz < 0) cqz = 0; if (cqz > curve_grid) cqz = curve_grid;
    codes[i] = use_hilbert ? hilbert3d_d((uint32_t)cqx, (uint32_t)cqy, (uint32_t)cqz, curve_bits)
                            : morton3d_d((uint32_t)cqx, (uint32_t)cqy, (uint32_t)cqz);
}

__global__ void init_bucket_tensor_state_kernel(
    const int* __restrict__ order,
    float* __restrict__ sdm,
    int* __restrict__ start_sorted,
    int N,
    int start_idx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    sdm[i] = 3.402823466e+38f;
    if (order[i] == start_idx) {
        atomicExch(start_sorted, i);
    }
}

__global__ void finalize_bucket_tensor_start_kernel(
    const float* __restrict__ pts,
    float* __restrict__ sdm,
    const int* __restrict__ start_sorted,
    int* __restrict__ out,
    float* __restrict__ d_ref,
    int start_idx)
{
    int r = *start_sorted;
    if (r < 0) return;
    sdm[r] = -1.0f;
    out[0] = start_idx;
    d_ref[0] = pts[start_idx * 3 + 0];
    d_ref[1] = pts[start_idx * 3 + 1];
    d_ref[2] = pts[start_idx * 3 + 2];
}

__global__ void int_to_int64_kernel(
    const int* __restrict__ src,
    int64_t* __restrict__ dst,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = (int64_t)src[i];
}

__global__ void quantize_iso_from_bounds_kernel(
    const float* __restrict__ pts,
    int* __restrict__ qpts,
    const float* __restrict__ bounds,
    float* __restrict__ bound_scale_sq,
    int N,
    int bits)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int grid = (1 << bits) - 1;
    float iso_span = fmaxf(fmaxf(bounds[3], bounds[4]), bounds[5]);
    iso_span = fmaxf(iso_span, 1e-9f);
    float inv_scale = (float)grid / iso_span;
    if (i == 0) {
        float scale = iso_span / (float)grid;
        *bound_scale_sq = scale * scale * 0.99f;
    }
    if (i >= N) return;
    for (int d = 0; d < 3; d++) {
        int q = (int)lrintf((pts[i * 3 + d] - bounds[d]) * inv_scale);
        if (q < 0) q = 0;
        if (q > grid) q = grid;
        qpts[i * 3 + d] = q;
    }
}

__global__ void reorder_soa_kernel(
    const float* pts, const int* order,
    float* sx, float* sy, float* sz, int* s2o, int N)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    int orig = order[r];
    sx[r] = pts[orig*3+0]; sy[r] = pts[orig*3+1]; sz[r] = pts[orig*3+2];
    s2o[r] = orig;
}

__global__ void reorder_quantized_soa_kernel(
    const float* pts,
    const int* order,
    int* qx, int* qy, int* qz,
    int* s2o,
    float lo_x, float lo_y, float lo_z,
    float inv_qscale,
    int qgrid,
    int N)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    int orig = order[r];
    int qqx = (int)lroundf((pts[orig * 3 + 0] - lo_x) * inv_qscale);
    int qqy = (int)lroundf((pts[orig * 3 + 1] - lo_y) * inv_qscale);
    int qqz = (int)lroundf((pts[orig * 3 + 2] - lo_z) * inv_qscale);
    if (qqx < 0) qqx = 0; if (qqx > qgrid) qqx = qgrid;
    if (qqy < 0) qqy = 0; if (qqy > qgrid) qqy = qgrid;
    if (qqz < 0) qqz = 0; if (qqz > qgrid) qqz = qgrid;
    qx[r] = qqx; qy[r] = qqy; qz[r] = qqz;
    s2o[r] = orig;
}

__global__ void reorder_quantized_soa_from_bounds_kernel(
    const float* pts,
    const int* order,
    int* qx, int* qy, int* qz,
    int* s2o,
    const float* __restrict__ bounds,
    int qgrid,
    int N)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    int orig = order[r];
    float iso_span = fmaxf(fmaxf(bounds[3], bounds[4]), bounds[5]);
    iso_span = fmaxf(iso_span, 1e-9f);
    float inv_qscale = (float)qgrid / iso_span;
    int qqx = (int)lroundf((pts[orig * 3 + 0] - bounds[0]) * inv_qscale);
    int qqy = (int)lroundf((pts[orig * 3 + 1] - bounds[1]) * inv_qscale);
    int qqz = (int)lroundf((pts[orig * 3 + 2] - bounds[2]) * inv_qscale);
    if (qqx < 0) qqx = 0; if (qqx > qgrid) qqx = qgrid;
    if (qqy < 0) qqy = 0; if (qqy > qgrid) qqy = qgrid;
    if (qqz < 0) qqz = 0; if (qqz > qgrid) qqz = qgrid;
    qx[r] = qqx; qy[r] = qqy; qz[r] = qqz;
    s2o[r] = orig;
}

__global__ void reorder_quantized_soa_from_prequantized_kernel(
    const int* __restrict__ uqx,
    const int* __restrict__ uqy,
    const int* __restrict__ uqz,
    const int* __restrict__ order,
    int* qx, int* qy, int* qz,
    int* s2o,
    int N)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    int orig = order[r];
    qx[r] = uqx[orig];
    qy[r] = uqy[orig];
    qz[r] = uqz[orig];
    s2o[r] = orig;
}

__global__ void build_bbox_kernel(
    const float* sx, const float* sy, const float* sz,
    float* bmn_x, float* bmn_y, float* bmn_z,
    float* bmx_x, float* bmx_y, float* bmx_z,
    int N, int bucket_size)
{
    int b = blockIdx.x, li = threadIdx.x, gi = b * bucket_size + li;
    float lmnx=1e30f, lmny=1e30f, lmnz=1e30f, lmxx=-1e30f, lmxy=-1e30f, lmxz=-1e30f;
    if (gi < N) {
        lmnx = lmxx = sx[gi]; lmny = lmxy = sy[gi]; lmnz = lmxz = sz[gi];
    }
    unsigned mask = 0xffffffffu;
    for (int s = 16; s >= 1; s >>= 1) {
        lmnx = fminf(lmnx, __shfl_xor_sync(mask, lmnx, s));
        lmny = fminf(lmny, __shfl_xor_sync(mask, lmny, s));
        lmnz = fminf(lmnz, __shfl_xor_sync(mask, lmnz, s));
        lmxx = fmaxf(lmxx, __shfl_xor_sync(mask, lmxx, s));
        lmxy = fmaxf(lmxy, __shfl_xor_sync(mask, lmxy, s));
        lmxz = fmaxf(lmxz, __shfl_xor_sync(mask, lmxz, s));
    }
    extern __shared__ float smem[];
    int nwarps = blockDim.x / 32, wid = li / 32, lane = li % 32;
    if (lane == 0) {
        smem[wid*6+0]=lmnx; smem[wid*6+1]=lmny; smem[wid*6+2]=lmnz;
        smem[wid*6+3]=lmxx; smem[wid*6+4]=lmxy; smem[wid*6+5]=lmxz;
    }
    __syncthreads();
    if (li == 0) {
        float mnx=1e30f, mny=1e30f, mnz=1e30f, mxx=-1e30f, mxy=-1e30f, mxz=-1e30f;
        for (int w = 0; w < nwarps; w++) {
            mnx=fminf(mnx,smem[w*6+0]); mny=fminf(mny,smem[w*6+1]); mnz=fminf(mnz,smem[w*6+2]);
            mxx=fmaxf(mxx,smem[w*6+3]); mxy=fmaxf(mxy,smem[w*6+4]); mxz=fmaxf(mxz,smem[w*6+5]);
        }
        bmn_x[b]=mnx; bmn_y[b]=mny; bmn_z[b]=mnz;
        bmx_x[b]=mxx; bmx_y[b]=mxy; bmx_z[b]=mxz;
    }
}

__global__ void build_sb_bbox_kernel(
    const float* bmn_x, const float* bmn_y, const float* bmn_z,
    const float* bmx_x, const float* bmx_y, const float* bmx_z,
    float* sb_mnx, float* sb_mny, float* sb_mnz,
    float* sb_mxx, float* sb_mxy, float* sb_mxz,
    int B, int SB_GROUP, int NumSB)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= NumSB) return;
    int b0 = s*SB_GROUP, b1 = min(b0+SB_GROUP, B);
    float mnx=1e30f,mny=1e30f,mnz=1e30f,mxx=-1e30f,mxy=-1e30f,mxz=-1e30f;
    for (int b=b0; b<b1; b++) {
        mnx=fminf(mnx,bmn_x[b]); mny=fminf(mny,bmn_y[b]); mnz=fminf(mnz,bmn_z[b]);
        mxx=fmaxf(mxx,bmx_x[b]); mxy=fmaxf(mxy,bmx_y[b]); mxz=fmaxf(mxz,bmx_z[b]);
    }
    sb_mnx[s]=mnx; sb_mny[s]=mny; sb_mnz[s]=mnz;
    sb_mxx[s]=mxx; sb_mxy[s]=mxy; sb_mxz[s]=mxz;
}

__global__ void build_bbox_int_kernel(
    const int* qx, const int* qy, const int* qz,
    int4* bmn,
    int4* bmx,
    int N, int bucket_size)
{
    int b = blockIdx.x, li = threadIdx.x, gi = b * bucket_size + li;
    int lmnx = INT_MAX, lmny = INT_MAX, lmnz = INT_MAX;
    int lmxx = INT_MIN, lmxy = INT_MIN, lmxz = INT_MIN;
    if (gi < N) {
        lmnx = lmxx = qx[gi];
        lmny = lmxy = qy[gi];
        lmnz = lmxz = qz[gi];
    }

    extern __shared__ int smem_i[];
    int* smn_x = smem_i;
    int* smn_y = smem_i + blockDim.x;
    int* smn_z = smn_y + blockDim.x;
    int* smx_x = smn_z + blockDim.x;
    int* smx_y = smx_x + blockDim.x;
    int* smx_z = smx_y + blockDim.x;
    smn_x[li] = lmnx; smn_y[li] = lmny; smn_z[li] = lmnz;
    smx_x[li] = lmxx; smx_y[li] = lmxy; smx_z[li] = lmxz;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (li < stride) {
            smn_x[li] = min(smn_x[li], smn_x[li + stride]);
            smn_y[li] = min(smn_y[li], smn_y[li + stride]);
            smn_z[li] = min(smn_z[li], smn_z[li + stride]);
            smx_x[li] = max(smx_x[li], smx_x[li + stride]);
            smx_y[li] = max(smx_y[li], smx_y[li + stride]);
            smx_z[li] = max(smx_z[li], smx_z[li + stride]);
        }
        __syncthreads();
    }

    if (li == 0) {
        bmn[b] = make_int4(smn_x[0], smn_y[0], smn_z[0], 0);
        bmx[b] = make_int4(smx_x[0], smx_y[0], smx_z[0], 0);
    }
}

__global__ void build_sb_bbox_int_kernel(
    const int4* bmn,
    const int4* bmx,
    int4* sb_mn,
    int4* sb_mx,
    int B, int SB_GROUP, int NumSB)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= NumSB) return;
    int b0 = s * SB_GROUP, b1 = min(b0 + SB_GROUP, B);
    int mnx = INT_MAX, mny = INT_MAX, mnz = INT_MAX;
    int mxx = INT_MIN, mxy = INT_MIN, mxz = INT_MIN;
    for (int b = b0; b < b1; b++) {
        int4 mn = bmn[b];
        int4 mx = bmx[b];
        mnx = min(mnx, mn.x); mxx = max(mxx, mx.x);
        mny = min(mny, mn.y); mxy = max(mxy, mx.y);
        mnz = min(mnz, mn.z); mxz = max(mxz, mx.z);
    }
    sb_mn[s] = make_int4(mnx, mny, mnz, 0);
    sb_mx[s] = make_int4(mxx, mxy, mxz, 0);
}

__global__ void init_bitexit_v2_curve_state_kernel(
    const int* s2o,
    const int* qx, const int* qy, const int* qz,
    int N,
    int start_idx,
    long long* sdm,
    int* qref,
    int* out)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    if (s2o[r] == start_idx) {
        sdm[r] = -1;
        qref[0] = qx[r];
        qref[1] = qy[r];
        qref[2] = qz[r];
        out[0] = start_idx;
    }
}

__global__ void fps_update_kernel(
    const float* __restrict__ d_ref,
    const float* __restrict__ sx, const float* __restrict__ sy,
    const float* __restrict__ sz,
    float* sdm,
    const float* __restrict__ bmn_x, const float* __restrict__ bmn_y,
    const float* __restrict__ bmn_z,
    const float* __restrict__ bmx_x, const float* __restrict__ bmx_y,
    const float* __restrict__ bmx_z,
    float* bmax,
    int* bbest_idx,
    const int* __restrict__ s2o,
    const float* __restrict__ sb_mnx, const float* __restrict__ sb_mny,
    const float* __restrict__ sb_mnz,
    const float* __restrict__ sb_mxx, const float* __restrict__ sb_mxy,
    const float* __restrict__ sb_mxz,
    const float* __restrict__ sb_bmax,
    int N, int bucket_size, int B, int SB_GROUP)
{
    const int b  = blockIdx.x;
    const int li = threadIdx.x;
    const int gi = b * bucket_size + li;

    extern __shared__ unsigned char raw[];
    float* sh_dm = reinterpret_cast<float*>(raw);
    int* sh_idx = reinterpret_cast<int*>(sh_dm + blockDim.x);
    float* sh_skip = reinterpret_cast<float*>(sh_idx + blockDim.x);

    const float rx = d_ref[0], ry = d_ref[1], rz = d_ref[2];

    if (li == 0) {
        bool skip = false;
        const int s = b / SB_GROUP;
        float sex = fmaxf(0.f, fmaxf(sb_mnx[s]-rx, rx-sb_mxx[s]));
        float sey = fmaxf(0.f, fmaxf(sb_mny[s]-ry, ry-sb_mxy[s]));
        float sez = fmaxf(0.f, fmaxf(sb_mnz[s]-rz, rz-sb_mxz[s]));
        if (sex*sex + sey*sey + sez*sez >= sb_bmax[s]) {
            skip = true;
        } else {
            float ex = fmaxf(0.f, fmaxf(bmn_x[b]-rx, rx-bmx_x[b]));
            float ey = fmaxf(0.f, fmaxf(bmn_y[b]-ry, ry-bmx_y[b]));
            float ez = fmaxf(0.f, fmaxf(bmn_z[b]-rz, rz-bmx_z[b]));
            if (ex*ex + ey*ey + ez*ez >= bmax[b]) skip = true;
        }
        *sh_skip = skip ? 1.f : 0.f;
    }
    __syncthreads();

    if (*sh_skip != 0.f) return;

    float dm_val = -1.f;
    int best_idx = -1;
    if (gi < N) {
        float dm = sdm[gi];
        if (dm >= 0.f) {
            float dx = sx[gi]-rx, dy = sy[gi]-ry, dz = sz[gi]-rz;
            float sq = dx*dx + dy*dy + dz*dz;
            if (sq < dm) { sdm[gi] = sq; dm = sq; }
            dm_val = dm;

            best_idx = s2o[gi];
        }
    }

    const unsigned mask = 0xffffffffu;
    const int lane = li & 31;
    const int warp = li >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(mask, dm_val, offset);
        const int oi = __shfl_down_sync(mask, best_idx, offset);
        if (oi >= 0 &&
            (best_idx < 0 || ov > dm_val || (ov == dm_val && oi < best_idx))) {
            dm_val = ov;
            best_idx = oi;
        }
    }
    if (lane == 0) {
        sh_dm[warp] = dm_val;
        sh_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        dm_val = lane < nwarps ? sh_dm[lane] : -1.f;
        best_idx = lane < nwarps ? sh_idx[lane] : -1;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(mask, dm_val, offset);
            const int oi = __shfl_down_sync(mask, best_idx, offset);
            if (oi >= 0 &&
                (best_idx < 0 || ov > dm_val || (ov == dm_val && oi < best_idx))) {
                dm_val = ov;
                best_idx = oi;
            }
        }
        if (lane == 0) {
            bmax[b] = dm_val;
            bbest_idx[b] = best_idx;
        }
    }
}

__global__ void bitexit_curve_update_kernel(
    const float* __restrict__ d_ref,
    const int* __restrict__ d_qref,
    const float* __restrict__ sx, const float* __restrict__ sy,
    const float* __restrict__ sz,
    const int* __restrict__ qx, const int* __restrict__ qy, const int* __restrict__ qz,
    float* sdm,
    const float* __restrict__ bmn_x, const float* __restrict__ bmn_y,
    const float* __restrict__ bmn_z,
    const float* __restrict__ bmx_x, const float* __restrict__ bmx_y,
    const float* __restrict__ bmx_z,
    float* bmax,
    const float* __restrict__ sb_mnx, const float* __restrict__ sb_mny,
    const float* __restrict__ sb_mnz,
    const float* __restrict__ sb_mxx, const float* __restrict__ sb_mxy,
    const float* __restrict__ sb_mxz,
    const float* __restrict__ sb_bmax,
    float bound_scale_sq,
    int N, int bucket_size, int B, int SB_GROUP,
    unsigned long long* distance_evals,
    unsigned long long* bitexit_skips,
    unsigned long long* bucket_pruned_points,
    unsigned long long* candidate_points)
{
    const int b = blockIdx.x;
    const int li = threadIdx.x;
    const int gi = b * bucket_size + li;
    extern __shared__ unsigned char raw[];
    float* sh_dm = reinterpret_cast<float*>(raw);
    int* sh_skip = reinterpret_cast<int*>(sh_dm + blockDim.x);
    unsigned int* sh_exact = reinterpret_cast<unsigned int*>(sh_skip + 1);
    unsigned int* sh_bskip = sh_exact + blockDim.x;
    unsigned int* sh_cand = sh_bskip + blockDim.x;

    const float rx = d_ref[0], ry = d_ref[1], rz = d_ref[2];
    const int rqx = d_qref[0], rqy = d_qref[1], rqz = d_qref[2];

    if (li == 0) {
        bool skip = false;
        const int s = b / SB_GROUP;
        float sex = fmaxf(0.f, fmaxf(sb_mnx[s]-rx, rx-sb_mxx[s]));
        float sey = fmaxf(0.f, fmaxf(sb_mny[s]-ry, ry-sb_mxy[s]));
        float sez = fmaxf(0.f, fmaxf(sb_mnz[s]-rz, rz-sb_mxz[s]));
        if (sex*sex + sey*sey + sez*sez >= sb_bmax[s]) {
            skip = true;
        } else {
            float ex = fmaxf(0.f, fmaxf(bmn_x[b]-rx, rx-bmx_x[b]));
            float ey = fmaxf(0.f, fmaxf(bmn_y[b]-ry, ry-bmx_y[b]));
            float ez = fmaxf(0.f, fmaxf(bmn_z[b]-rz, rz-bmx_z[b]));
            if (ex*ex + ey*ey + ez*ez >= bmax[b]) skip = true;
        }
        *sh_skip = skip ? 1 : 0;
        if (skip) {
            int bs = b * bucket_size;
            int be = min(bs + bucket_size, N);
            atomicAdd(bucket_pruned_points, (unsigned long long)(be - bs));
        }
    }
    __syncthreads();
    if (*sh_skip) return;

    float dm_val = 0.f;
    unsigned int exact = 0, bskip = 0, cand = 0;
    if (gi < N) {
        float dm = sdm[gi];
        if (dm >= 0.f) {
            cand = 1;
            bool skip = false;
            if (isfinite(dm)) {
                long long lb = bitexit_lower_bound_units_sq_d(rqx, rqy, rqz, qx[gi], qy[gi], qz[gi]);
                skip = ((float)lb * bound_scale_sq >= dm);
            }
            if (skip) {
                bskip = 1;
            } else {
                float dx = sx[gi]-rx, dy = sy[gi]-ry, dz = sz[gi]-rz;
                float sq = dx*dx + dy*dy + dz*dz;
                if (sq < dm) { sdm[gi] = sq; dm = sq; }
                exact = 1;
            }
        }
        dm_val = fmaxf(dm, 0.f);
    }
    sh_dm[li] = dm_val;
    sh_exact[li] = exact;
    sh_bskip[li] = bskip;
    sh_cand[li] = cand;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (li < stride) {
            sh_dm[li] = fmaxf(sh_dm[li], sh_dm[li+stride]);
            sh_exact[li] += sh_exact[li+stride];
            sh_bskip[li] += sh_bskip[li+stride];
            sh_cand[li] += sh_cand[li+stride];
        }
        __syncthreads();
    }
    if (li == 0) {
        bmax[b] = sh_dm[0];
        if (sh_exact[0]) atomicAdd(distance_evals, (unsigned long long)sh_exact[0]);
        if (sh_bskip[0]) atomicAdd(bitexit_skips, (unsigned long long)sh_bskip[0]);
        if (sh_cand[0]) atomicAdd(candidate_points, (unsigned long long)sh_cand[0]);
    }
}

__global__ void bitexit_curve_update_fast_kernel(
    const float* __restrict__ d_ref,
    const int* __restrict__ d_qref,
    const float* __restrict__ sx, const float* __restrict__ sy,
    const float* __restrict__ sz,
    const int* __restrict__ qx, const int* __restrict__ qy, const int* __restrict__ qz,
    float* sdm,
    const float* __restrict__ bmn_x, const float* __restrict__ bmn_y,
    const float* __restrict__ bmn_z,
    const float* __restrict__ bmx_x, const float* __restrict__ bmx_y,
    const float* __restrict__ bmx_z,
    float* bmax,
    const float* __restrict__ sb_mnx, const float* __restrict__ sb_mny,
    const float* __restrict__ sb_mnz,
    const float* __restrict__ sb_mxx, const float* __restrict__ sb_mxy,
    const float* __restrict__ sb_mxz,
    const float* __restrict__ sb_bmax,
    float bound_scale_sq,
    int N, int bucket_size, int B, int SB_GROUP)
{
    const int b = blockIdx.x;
    const int li = threadIdx.x;
    const int gi = b * bucket_size + li;
    extern __shared__ float smem[];
    float* sh_dm = smem;
    float* sh_skip = smem + blockDim.x;

    const float rx = d_ref[0], ry = d_ref[1], rz = d_ref[2];
    const int rqx = d_qref[0], rqy = d_qref[1], rqz = d_qref[2];

    if (li == 0) {
        bool skip = false;
        const int s = b / SB_GROUP;
        float sex = fmaxf(0.f, fmaxf(sb_mnx[s] - rx, rx - sb_mxx[s]));
        float sey = fmaxf(0.f, fmaxf(sb_mny[s] - ry, ry - sb_mxy[s]));
        float sez = fmaxf(0.f, fmaxf(sb_mnz[s] - rz, rz - sb_mxz[s]));
        if (sex * sex + sey * sey + sez * sez >= sb_bmax[s]) {
            skip = true;
        } else {
            float ex = fmaxf(0.f, fmaxf(bmn_x[b] - rx, rx - bmx_x[b]));
            float ey = fmaxf(0.f, fmaxf(bmn_y[b] - ry, ry - bmx_y[b]));
            float ez = fmaxf(0.f, fmaxf(bmn_z[b] - rz, rz - bmx_z[b]));
            if (ex * ex + ey * ey + ez * ez >= bmax[b]) skip = true;
        }
        *sh_skip = skip ? 1.f : 0.f;
    }
    __syncthreads();
    if (*sh_skip != 0.f) return;

    float dm_val = 0.f;
    if (gi < N) {
        float dm = sdm[gi];
        if (dm >= 0.f) {
            bool skip = false;
            if (isfinite(dm)) {
                long long lb = bitexit_lower_bound_units_sq_d(
                    rqx, rqy, rqz, qx[gi], qy[gi], qz[gi]);
                skip = ((float)lb * bound_scale_sq >= dm);
            }
            if (!skip) {
                float dx = sx[gi] - rx, dy = sy[gi] - ry, dz = sz[gi] - rz;
                float sq = dx * dx + dy * dy + dz * dz;
                if (sq < dm) {
                    sdm[gi] = sq;
                    dm = sq;
                }
            }
        }
        dm_val = fmaxf(dm, 0.f);
    }

    sh_dm[li] = dm_val;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (li < stride) sh_dm[li] = fmaxf(sh_dm[li], sh_dm[li + stride]);
        __syncthreads();
    }
    if (li == 0) bmax[b] = sh_dm[0];
}

__global__ void fps_argmax_kernel(
    float* bmax, int* bbest_idx, float* sdm,
    const float* __restrict__ sx, const float* __restrict__ sy,
    const float* __restrict__ sz,
    float* d_ref,
    int* out, const int* __restrict__ s2o,
    float* sb_bmax,
    int step, int B, int bucket_size, int N, int SB_GROUP)
{

    extern __shared__ float smem2[];
    float* sh_val = smem2;
    int*   sh_idx = (int*)(smem2 + blockDim.x);

    const int li = threadIdx.x;

    float loc_max = -1.f; int loc_b = -1;
    for (int bb = li; bb < B; bb += blockDim.x) {
        float v = bmax[bb];
        int orig = bbest_idx[bb];
        if (orig >= 0 &&
            (loc_b < 0 || v > loc_max ||
             (v == loc_max && orig < bbest_idx[loc_b]))) {
            loc_max = v;
            loc_b = bb;
        }
    }
    sh_val[li] = loc_max;
    sh_idx[li] = loc_b;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (li < stride) {
            const float ov = sh_val[li + stride];
            const int ob = sh_idx[li + stride];
            const int cb = sh_idx[li];
            if (ob >= 0 &&
                (cb < 0 || ov > sh_val[li] ||
                 (ov == sh_val[li] && bbest_idx[ob] < bbest_idx[cb]))) {
                sh_val[li] = ov;
                sh_idx[li] = ob;
            }
        }
        __syncthreads();
    }
    const int b_top = sh_idx[0];

    const int bs = b_top * bucket_size;
    const int be = (bs + bucket_size < N) ? bs + bucket_size : N;
    const int target_orig = bbest_idx[b_top];
    if (li == 0) sh_idx[0] = -1;
    __syncthreads();
    for (int r = bs + li; r < be; r += blockDim.x) {
        if (s2o[r] == target_orig) sh_idx[0] = r;
    }
    __syncthreads();
    const int next_r = sh_idx[0];

    if (li == 0) {

        sdm[next_r] = -1.f;
        out[step]   = s2o[next_r];

        float m = -1.f;
        int mi = -1;
        for (int r = bs; r < be; r++) {
            float v = sdm[r];
            if (v >= 0.f &&
                (mi < 0 || v > m || (v == m && s2o[r] < s2o[mi]))) {
                m = v;
                mi = r;
            }
        }
        bmax[b_top] = m;
        bbest_idx[b_top] = mi >= 0 ? s2o[mi] : -1;

        d_ref[0] = sx[next_r];
        d_ref[1] = sy[next_r];
        d_ref[2] = sz[next_r];
    }

    __syncthreads();
    {
        const int NumSB = (B + SB_GROUP - 1) / SB_GROUP;
        if (li < NumSB) {
            const int sb0 = li * SB_GROUP;
            const int sb1 = (sb0 + SB_GROUP < B) ? sb0 + SB_GROUP : B;
            float sm = -1.f;
            for (int bb = sb0; bb < sb1; bb++) {
                float v = bmax[bb];
                if (v > sm) sm = v;
            }
            sb_bmax[li] = sm;
        }
    }
}

__global__ void bitexit_curve_argmax_kernel(
    float* bmax, float* sdm,
    const float* __restrict__ sx, const float* __restrict__ sy,
    const float* __restrict__ sz,
    const int* __restrict__ qx, const int* __restrict__ qy,
    const int* __restrict__ qz,
    float* d_ref, int* d_qref,
    int* out, const int* __restrict__ s2o,
    float* sb_bmax,
    int step, int B, int bucket_size, int N, int SB_GROUP)
{
    extern __shared__ float smem2[];
    float* sh_val = smem2;
    int* sh_idx = reinterpret_cast<int*>(smem2 + blockDim.x);
    const int li = threadIdx.x;

    float loc_max = -1.f;
    int loc_b = 0;
    for (int bb = li; bb < B; bb += blockDim.x) {
        float v = bmax[bb];
        if (v > loc_max) {
            loc_max = v;
            loc_b = bb;
        }
    }
    sh_val[li] = loc_max;
    sh_idx[li] = loc_b;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (li < stride && sh_val[li + stride] > sh_val[li]) {
            sh_val[li] = sh_val[li + stride];
            sh_idx[li] = sh_idx[li + stride];
        }
        __syncthreads();
    }
    const int b_top = sh_idx[0];
    const int bs = b_top * bucket_size;
    const int be = (bs + bucket_size < N) ? bs + bucket_size : N;

    float loc_dm = -1.f;
    int loc_r = bs;
    for (int r = bs + li; r < be; r += blockDim.x) {
        float v = sdm[r];
        if (v > loc_dm) {
            loc_dm = v;
            loc_r = r;
        }
    }
    sh_val[li] = loc_dm;
    sh_idx[li] = loc_r;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (li < stride && sh_val[li + stride] > sh_val[li]) {
            sh_val[li] = sh_val[li + stride];
            sh_idx[li] = sh_idx[li + stride];
        }
        __syncthreads();
    }
    const int next_r = sh_idx[0];

    if (li == 0) {
        sdm[next_r] = -1.f;
        out[step] = s2o[next_r];

        float m = 0.f;
        for (int r = bs; r < be; r++) {
            float v = sdm[r];
            if (v > m) m = v;
        }
        bmax[b_top] = m;

        d_ref[0] = sx[next_r];
        d_ref[1] = sy[next_r];
        d_ref[2] = sz[next_r];
        d_qref[0] = qx[next_r];
        d_qref[1] = qy[next_r];
        d_qref[2] = qz[next_r];
    }

    __syncthreads();
    const int NumSB = (B + SB_GROUP - 1) / SB_GROUP;
    if (li < NumSB) {
        const int sb0 = li * SB_GROUP;
        const int sb1 = (sb0 + SB_GROUP < B) ? sb0 + SB_GROUP : B;
        float sm = 0.f;
        for (int bb = sb0; bb < sb1; bb++) {
            float v = bmax[bb];
            if (v > sm) sm = v;
        }
        sb_bmax[li] = sm;
    }
}

template <bool CollectStats>
__global__ void bitexit_v2_curve_update_kernel(
    const int* __restrict__ d_qref,
    const int* __restrict__ qx, const int* __restrict__ qy, const int* __restrict__ qz,
    const int* __restrict__ s2o,
    long long* sdm,
    const int4* __restrict__ bmn,
    const int4* __restrict__ bmx,
    long long* bmax,
    int* bbest_idx,
    const int4* __restrict__ sb_mn,
    const int4* __restrict__ sb_mx,
    const long long* __restrict__ sb_bmax,
    int N, int bucket_size, int SB_GROUP,
    unsigned long long* bitexit_skips,
    unsigned long long* bucket_pruned_points,
    unsigned long long* candidate_points)
{
    const int b = blockIdx.x;
    const int li = threadIdx.x;
    const int gi = b * bucket_size + li;
    extern __shared__ unsigned char raw[];
    long long* sh_dm = reinterpret_cast<long long*>(raw);
    int* sh_idx = reinterpret_cast<int*>(sh_dm + blockDim.x);
    int* sh_skip = sh_idx + blockDim.x;
    unsigned int* sh_bskip = nullptr;
    unsigned int* sh_cand = nullptr;
    if constexpr (CollectStats) {
        sh_bskip = reinterpret_cast<unsigned int*>(sh_skip + 1);
        sh_cand = sh_bskip + blockDim.x;
    }

    const int rqx = d_qref[0], rqy = d_qref[1], rqz = d_qref[2];
    const long long INF = 0x1fffffffffffffffLL;

    if (li == 0) {
        bool skip = false;
        const int s = b / SB_GROUP;
        if (quantized_bbox_lower_sq_d(rqx, rqy, rqz, sb_mn[s], sb_mx[s]) >= sb_bmax[s]) {
            skip = true;
        } else if (quantized_bbox_lower_sq_d(rqx, rqy, rqz, bmn[b], bmx[b]) >= bmax[b]) {
            skip = true;
        }
        *sh_skip = skip ? 1 : 0;
        if (skip && bucket_pruned_points) {
            int bs = b * bucket_size;
            int be = min(bs + bucket_size, N);
            atomicAdd(bucket_pruned_points, (unsigned long long)(be - bs));
        }
    }
    __syncthreads();
    if (*sh_skip) return;

    // Selected and padded lanes must lose to eligible zero-distance points.
    long long dm_val = -1;
    int best_idx = (gi < N) ? gi : b * bucket_size;
    unsigned int bskip = 0, cand = 0;
    if (gi < N) {
        long long dm = sdm[gi];
        if (dm >= 0) {
            if constexpr (CollectStats) cand = 1;
            bool skip = false;
            if (dm < INF) {
                long long lb = bitexit_lower_bound_units_sq_d(rqx, rqy, rqz, qx[gi], qy[gi], qz[gi]);
                skip = (lb >= dm);
            }
            if (skip) {
                if constexpr (CollectStats) bskip = 1;
            } else {
                long long sq = quantized_dist2_3d_d(rqx, rqy, rqz, qx[gi], qy[gi], qz[gi]);
                if (sq < dm) {
                    sdm[gi] = sq;
                    dm = sq;
                }
            }
        }
        dm_val = dm;
    }
    sh_dm[li] = dm_val;
    sh_idx[li] = best_idx;
    if constexpr (CollectStats) {
        sh_bskip[li] = bskip;
        sh_cand[li] = cand;
    }
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (li < stride) {
            long long ov = sh_dm[li + stride];
            int oi = sh_idx[li + stride];
            if (ov > sh_dm[li] || (ov == sh_dm[li] && s2o[oi] < s2o[sh_idx[li]])) {
                sh_dm[li] = ov;
                sh_idx[li] = oi;
            }
            if constexpr (CollectStats) {
                sh_bskip[li] += sh_bskip[li + stride];
                sh_cand[li] += sh_cand[li + stride];
            }
        }
        __syncthreads();
    }
    if (li == 0) {
        bmax[b] = sh_dm[0];
        bbest_idx[b] = sh_idx[0];
        if constexpr (CollectStats) {
            if (bitexit_skips && sh_bskip[0]) atomicAdd(bitexit_skips, (unsigned long long)sh_bskip[0]);
            if (candidate_points && sh_cand[0]) atomicAdd(candidate_points, (unsigned long long)sh_cand[0]);
        }
    }
}

__global__ void bitexit_v2_curve_argmax_kernel(
    long long* bmax,
    int* bbest_idx,
    long long* sdm,
    const int* __restrict__ qx, const int* __restrict__ qy, const int* __restrict__ qz,
    const int* __restrict__ s2o,
    int* d_qref,
    int* out,
    long long* sb_bmax,
    int step, int B, int bucket_size, int N, int SB_GROUP)
{
    extern __shared__ unsigned char raw[];
    long long* sh_val = reinterpret_cast<long long*>(raw);
    int* sh_idx = reinterpret_cast<int*>(sh_val + blockDim.x);
    const int li = threadIdx.x;

    long long loc_max = -1;
    int loc_r = bbest_idx[0];
    for (int b = li; b < B; b += blockDim.x) {
        long long v = bmax[b];
        int r = bbest_idx[b];
        if (v > loc_max || (v == loc_max && s2o[r] < s2o[loc_r])) {
            loc_max = v;
            loc_r = r;
        }
    }
    sh_val[li] = loc_max;
    sh_idx[li] = loc_r;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (li < stride) {
            long long ov = sh_val[li + stride];
            int oi = sh_idx[li + stride];
            if (ov > sh_val[li] || (ov == sh_val[li] && s2o[oi] < s2o[sh_idx[li]])) {
                sh_val[li] = ov;
                sh_idx[li] = oi;
            }
        }
        __syncthreads();
    }
    const int next_r = sh_idx[0];
    const int b_top = next_r / bucket_size;
    const int bs = b_top * bucket_size;
    const int be = min(bs + bucket_size, N);

    if (li == 0) {
        sdm[next_r] = -1;
        out[step] = s2o[next_r];
        d_qref[0] = qx[next_r];
        d_qref[1] = qy[next_r];
        d_qref[2] = qz[next_r];
    }
    __syncthreads();

    long long loc_bucket_max = -1;
    int loc_bucket_idx = bs;
    for (int r = bs + li; r < be; r += blockDim.x) {
        long long v = sdm[r];
        if (v > loc_bucket_max || (v == loc_bucket_max && s2o[r] < s2o[loc_bucket_idx])) {
            loc_bucket_max = v;
            loc_bucket_idx = r;
        }
    }
    sh_val[li] = loc_bucket_max;
    sh_idx[li] = loc_bucket_idx;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (li < stride) {
            long long ov = sh_val[li + stride];
            int oi = sh_idx[li + stride];
            if (ov > sh_val[li] || (ov == sh_val[li] && s2o[oi] < s2o[sh_idx[li]])) {
                sh_val[li] = ov;
                sh_idx[li] = oi;
            }
        }
        __syncthreads();
    }
    if (li == 0) {
        bmax[b_top] = sh_val[0];
        bbest_idx[b_top] = sh_idx[0];
    }
    __syncthreads();

    const int NumSB = (B + SB_GROUP - 1) / SB_GROUP;
    if (li < NumSB) {
        const int sb0 = li * SB_GROUP;
        const int sb1 = min(sb0 + SB_GROUP, B);
        long long sm = -1;
        for (int bb = sb0; bb < sb1; bb++) {
            long long v = bmax[bb];
            if (v > sm) sm = v;
        }
        sb_bmax[li] = sm;
    }
}

__global__ void bitexit_v2_curve_persistent_kernel(
    const int* __restrict__ qx,
    const int* __restrict__ qy,
    const int* __restrict__ qz,
    const int* __restrict__ s2o,
    long long* sdm,
    const int4* __restrict__ bmn,
    const int4* __restrict__ bmx,
    long long* bmax,
    int* bbest_idx,
    const int4* __restrict__ sb_mn,
    const int4* __restrict__ sb_mx,
    long long* sb_bmax,
    int* qref,
    int* out,
    int n_samples,
    int N,
    int bucket_size,
    int B,
    int SB_GROUP,
    int NumSB)
{
    cg::grid_group grid = cg::this_grid();
    extern __shared__ unsigned char raw[];
    long long* sh_val = reinterpret_cast<long long*>(raw);
    int* sh_idx = reinterpret_cast<int*>(sh_val + blockDim.x);
    int* sh_skip = sh_idx + blockDim.x;
    const int li = threadIdx.x;

    for (int step = 1; step < n_samples; step++) {
        const int rqx = qref[0], rqy = qref[1], rqz = qref[2];

        for (int b = blockIdx.x; b < B; b += gridDim.x) {
            const int gi = b * bucket_size + li;
            if (li == 0) {
                bool skip = false;
                const int s = b / SB_GROUP;
                if (quantized_bbox_lower_sq_d(rqx, rqy, rqz, sb_mn[s], sb_mx[s]) >= sb_bmax[s]) {
                    skip = true;
                } else if (quantized_bbox_lower_sq_d(rqx, rqy, rqz, bmn[b], bmx[b]) >= bmax[b]) {
                    skip = true;
                }
                *sh_skip = skip ? 1 : 0;
            }
            __syncthreads();
            if (*sh_skip == 0) {
                long long dm_val = -1;
                int best_idx = (gi < N) ? gi : b * bucket_size;
                if (gi < N) {
                    long long dm = sdm[gi];
                    if (dm >= 0) {
                        bool skip = false;
                        const long long INF = 0x1fffffffffffffffLL;
                        if (dm < INF) {
                            long long lb = bitexit_lower_bound_units_sq_d(
                                rqx, rqy, rqz, qx[gi], qy[gi], qz[gi]);
                            skip = (lb >= dm);
                        }
                        if (!skip) {
                            long long sq = quantized_dist2_3d_d(
                                rqx, rqy, rqz, qx[gi], qy[gi], qz[gi]);
                            if (sq < dm) {
                                sdm[gi] = sq;
                                dm = sq;
                            }
                        }
                    }
                    dm_val = dm;
                }
                sh_val[li] = dm_val;
                sh_idx[li] = best_idx;
                __syncthreads();
                for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                    if (li < stride) {
                        long long ov = sh_val[li + stride];
                        int oi = sh_idx[li + stride];
                        if (ov > sh_val[li] || (ov == sh_val[li] && s2o[oi] < s2o[sh_idx[li]])) {
                            sh_val[li] = ov;
                            sh_idx[li] = oi;
                        }
                    }
                    __syncthreads();
                }
                if (li == 0) {
                    bmax[b] = sh_val[0];
                    bbest_idx[b] = sh_idx[0];
                }
            }
            __syncthreads();
        }
        grid.sync();

        if (blockIdx.x == 0) {
            long long loc_max = -1;
            int loc_r = bbest_idx[0];
            for (int b = li; b < B; b += blockDim.x) {
                long long v = bmax[b];
                int r = bbest_idx[b];
                if (v > loc_max || (v == loc_max && s2o[r] < s2o[loc_r])) {
                    loc_max = v;
                    loc_r = r;
                }
            }
            sh_val[li] = loc_max;
            sh_idx[li] = loc_r;
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (li < stride) {
                    long long ov = sh_val[li + stride];
                    int oi = sh_idx[li + stride];
                    if (ov > sh_val[li] || (ov == sh_val[li] && s2o[oi] < s2o[sh_idx[li]])) {
                        sh_val[li] = ov;
                        sh_idx[li] = oi;
                    }
                }
                __syncthreads();
            }
            const int next_r = sh_idx[0];
            const int b_top = next_r / bucket_size;
            const int bs = b_top * bucket_size;
            const int be = min(bs + bucket_size, N);

            if (li == 0) {
                sdm[next_r] = -1;
                out[step] = s2o[next_r];
                qref[0] = qx[next_r];
                qref[1] = qy[next_r];
                qref[2] = qz[next_r];
            }
            __syncthreads();

            long long loc_bucket_max = -1;
            int loc_bucket_idx = bs;
            for (int r = bs + li; r < be; r += blockDim.x) {
                long long v = sdm[r];
                if (v > loc_bucket_max || (v == loc_bucket_max && s2o[r] < s2o[loc_bucket_idx])) {
                    loc_bucket_max = v;
                    loc_bucket_idx = r;
                }
            }
            sh_val[li] = loc_bucket_max;
            sh_idx[li] = loc_bucket_idx;
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (li < stride) {
                    long long ov = sh_val[li + stride];
                    int oi = sh_idx[li + stride];
                    if (ov > sh_val[li] || (ov == sh_val[li] && s2o[oi] < s2o[sh_idx[li]])) {
                        sh_val[li] = ov;
                        sh_idx[li] = oi;
                    }
                }
                __syncthreads();
            }
            if (li == 0) {
                bmax[b_top] = sh_val[0];
                bbest_idx[b_top] = sh_idx[0];
            }
            __syncthreads();

            for (int s = li; s < NumSB; s += blockDim.x) {
                const int sb0 = s * SB_GROUP;
                const int sb1 = min(sb0 + SB_GROUP, B);
                long long sm = -1;
                for (int bb = sb0; bb < sb1; bb++) {
                    long long v = bmax[bb];
                    if (v > sm) sm = v;
                }
                sb_bmax[s] = sm;
            }
        }
        grid.sync();
    }
}

__global__ void bucket_fps_persistent_kernel(
    const float* __restrict__ sx, const float* __restrict__ sy,
    const float* __restrict__ sz,
    float* sdm,
    const float* __restrict__ bmn_x, const float* __restrict__ bmn_y,
    const float* __restrict__ bmn_z,
    const float* __restrict__ bmx_x, const float* __restrict__ bmx_y,
    const float* __restrict__ bmx_z,
    float* bmax,
    const float* __restrict__ sb_mnx, const float* __restrict__ sb_mny,
    const float* __restrict__ sb_mnz,
    const float* __restrict__ sb_mxx, const float* __restrict__ sb_mxy,
    const float* __restrict__ sb_mxz,
    float* sb_bmax,
    float* d_ref,
    int* out, const int* __restrict__ s2o,
    int n_samples, int N, int bucket_size, int B, int SB_GROUP, int NumSB)
{
    cg::grid_group grid = cg::this_grid();
    extern __shared__ unsigned char raw[];
    float* sh_val = reinterpret_cast<float*>(raw);
    int* sh_idx = reinterpret_cast<int*>(sh_val + blockDim.x);
    float* sh_skip = sh_val + blockDim.x;
    const int li = threadIdx.x;

    for (int step = 1; step < n_samples; step++) {
        const float rx = d_ref[0], ry = d_ref[1], rz = d_ref[2];

        for (int b = blockIdx.x; b < B; b += gridDim.x) {
            const int gi = b * bucket_size + li;
            if (li == 0) {
                bool skip = false;
                const int s = b / SB_GROUP;
                float sex = fmaxf(0.f, fmaxf(sb_mnx[s] - rx, rx - sb_mxx[s]));
                float sey = fmaxf(0.f, fmaxf(sb_mny[s] - ry, ry - sb_mxy[s]));
                float sez = fmaxf(0.f, fmaxf(sb_mnz[s] - rz, rz - sb_mxz[s]));
                if (sex * sex + sey * sey + sez * sez >= sb_bmax[s]) {
                    skip = true;
                } else {
                    float ex = fmaxf(0.f, fmaxf(bmn_x[b] - rx, rx - bmx_x[b]));
                    float ey = fmaxf(0.f, fmaxf(bmn_y[b] - ry, ry - bmx_y[b]));
                    float ez = fmaxf(0.f, fmaxf(bmn_z[b] - rz, rz - bmx_z[b]));
                    if (ex * ex + ey * ey + ez * ez >= bmax[b]) skip = true;
                }
                *sh_skip = skip ? 1.f : 0.f;
            }
            __syncthreads();
            if (*sh_skip == 0.f) {
                float dm_val = 0.f;
                if (gi < N) {
                    float dm = sdm[gi];
                    if (dm >= 0.f) {
                        float dx = sx[gi] - rx, dy = sy[gi] - ry, dz = sz[gi] - rz;
                        float sq = dx * dx + dy * dy + dz * dz;
                        if (sq < dm) {
                            sdm[gi] = sq;
                            dm = sq;
                        }
                    }
                    dm_val = fmaxf(dm, 0.f);
                }
                sh_val[li] = dm_val;
                __syncthreads();
                for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                    if (li < stride) sh_val[li] = fmaxf(sh_val[li], sh_val[li + stride]);
                    __syncthreads();
                }
                if (li == 0) bmax[b] = sh_val[0];
            }
            __syncthreads();
        }
        grid.sync();

        if (blockIdx.x == 0) {
            float loc_max = -1.f;
            int loc_b = 0;
            for (int bb = li; bb < B; bb += blockDim.x) {
                float v = bmax[bb];
                if (v > loc_max) {
                    loc_max = v;
                    loc_b = bb;
                }
            }
            sh_val[li] = loc_max;
            sh_idx[li] = loc_b;
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (li < stride && sh_val[li + stride] > sh_val[li]) {
                    sh_val[li] = sh_val[li + stride];
                    sh_idx[li] = sh_idx[li + stride];
                }
                __syncthreads();
            }
            const int b_top = sh_idx[0];
            const int bs = b_top * bucket_size;
            const int be = (bs + bucket_size < N) ? bs + bucket_size : N;

            float loc_dm = -1.f;
            int loc_r = bs;
            for (int r = bs + li; r < be; r += blockDim.x) {
                float v = sdm[r];
                if (v > loc_dm) {
                    loc_dm = v;
                    loc_r = r;
                }
            }
            sh_val[li] = loc_dm;
            sh_idx[li] = loc_r;
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (li < stride && sh_val[li + stride] > sh_val[li]) {
                    sh_val[li] = sh_val[li + stride];
                    sh_idx[li] = sh_idx[li + stride];
                }
                __syncthreads();
            }
            const int next_r = sh_idx[0];

            if (li == 0) {
                sdm[next_r] = -1.f;
                out[step] = s2o[next_r];
                float m = 0.f;
                for (int r = bs; r < be; r++) {
                    float v = sdm[r];
                    if (v > m) m = v;
                }
                bmax[b_top] = m;
                d_ref[0] = sx[next_r];
                d_ref[1] = sy[next_r];
                d_ref[2] = sz[next_r];
            }
            __syncthreads();
            for (int s = li; s < NumSB; s += blockDim.x) {
                const int sb0 = s * SB_GROUP;
                const int sb1 = (sb0 + SB_GROUP < B) ? sb0 + SB_GROUP : B;
                float sm = 0.f;
                for (int bb = sb0; bb < sb1; bb++) {
                    float v = bmax[bb];
                    if (v > sm) sm = v;
                }
                sb_bmax[s] = sm;
            }
        }
        grid.sync();
    }
}

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) \
        throw std::runtime_error(std::string("CUDA error at " __FILE__ ":") \
            + std::to_string(__LINE__) + " – " + cudaGetErrorString(_e)); \
} while(0)

template <unsigned int block_size>
__global__ void bitexit_fps_kernel(
    int n,
    int m,
    const float* __restrict__ pts,
    const int* __restrict__ qpts,
    float bound_scale_sq,
    int start_idx,
    float* __restrict__ temp,
    long long* __restrict__ threshold_units,
    int* __restrict__ out,
    unsigned long long* __restrict__ exact_evals,
    unsigned long long* __restrict__ bitexit_skips)
{
    __shared__ float dists[block_size];
    __shared__ int dists_i[block_size];

    int tid = threadIdx.x;
    int old = start_idx;
    if (tid == 0) out[0] = old;
    __syncthreads();

    unsigned long long local_exact = 0;
    unsigned long long local_skip = 0;

    for (int j = 0; j < m; j++) {
        if (j > 0) old = out[j];
        float rx = pts[old * 3 + 0];
        float ry = pts[old * 3 + 1];
        float rz = pts[old * 3 + 2];
        int qx = qpts[old * 3 + 0];
        int qy = qpts[old * 3 + 1];
        int qz = qpts[old * 3 + 2];

        float best = -1.0f;
        int besti = 0;
        for (int k = tid; k < n; k += block_size) {
            float old_dist = temp[k];
            if (old_dist >= 0.0f) {
                bool skip = false;
                if (isfinite(old_dist)) {
                    long long lb = bitexit_lower_bound_units_sq_d(
                        qx, qy, qz,
                        qpts[k * 3 + 0], qpts[k * 3 + 1], qpts[k * 3 + 2]
                    );
                    skip = ((float)lb * bound_scale_sq >= old_dist);
                }
                if (skip) {
                    local_skip++;
                } else {
                    float dx = pts[k * 3 + 0] - rx;
                    float dy = pts[k * 3 + 1] - ry;
                    float dz = pts[k * 3 + 2] - rz;
                    float d = dx * dx + dy * dy + dz * dz;
                    old_dist = fminf(d, old_dist);
                    temp[k] = old_dist;
                    local_exact++;
                }
            }
            if (old_dist > best || (old_dist == best && k < besti)) {
                best = old_dist;
                besti = k;
            }
        }
        if (tid == 0) temp[old] = -1.0f;
        if (tid == 0) threshold_units[old] = -1;
        __syncthreads();
        if (tid == 0 && old == besti) {
            best = -1.0f;
        }

        dists[tid] = best;
        dists_i[tid] = besti;
        __syncthreads();
        for (int stride = block_size / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float ov = dists[tid + stride];
                int oi = dists_i[tid + stride];
                if (ov > dists[tid] || (ov == dists[tid] && oi < dists_i[tid])) {
                    dists[tid] = ov;
                    dists_i[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0 && j + 1 < m) out[j + 1] = dists_i[0];
        __syncthreads();
    }

    if (local_exact) atomicAdd(exact_evals, local_exact);
    if (local_skip) atomicAdd(bitexit_skips, local_skip);
}

template <unsigned int block_size>
__global__ void bitexit_update_blocks_kernel(
    int n,
    const float* __restrict__ pts,
    const int* __restrict__ qpts,
    float bound_scale_sq,
    const int* __restrict__ out,
    int step,
    float* __restrict__ temp,
    long long* __restrict__ threshold_units,
    float* __restrict__ block_best,
    int* __restrict__ block_best_idx,
    unsigned long long* __restrict__ exact_evals,
    unsigned long long* __restrict__ bitexit_skips)
{
    __shared__ float sh_best[block_size];
    __shared__ int sh_idx[block_size];
    __shared__ unsigned int sh_exact[block_size];
    __shared__ unsigned int sh_skip[block_size];

    int tid = threadIdx.x;
    int k = blockIdx.x * block_size + tid;
    int current = out[step];
    float rx = pts[current * 3 + 0];
    float ry = pts[current * 3 + 1];
    float rz = pts[current * 3 + 2];
    int qx = qpts[current * 3 + 0];
    int qy = qpts[current * 3 + 1];
    int qz = qpts[current * 3 + 2];

    float best = -1.0f;
    int besti = k;
    unsigned int exact = 0;
    unsigned int skip_count = 0;

    if (k < n) {
        float old_dist = temp[k];
        if (old_dist >= 0.0f) {
            bool skip = false;
            if (step > 0) {
                long long lb = bitexit_lower_bound_units_sq_d(
                    qx, qy, qz,
                    qpts[k * 3 + 0], qpts[k * 3 + 1], qpts[k * 3 + 2]
                );
                skip = ((float)lb * bound_scale_sq >= old_dist);
            }
            if (skip) {
                skip_count = 1;
            } else {
                float dx = pts[k * 3 + 0] - rx;
                float dy = pts[k * 3 + 1] - ry;
                float dz = pts[k * 3 + 2] - rz;
                float d = dx * dx + dy * dy + dz * dz;
                old_dist = fminf(d, old_dist);
                temp[k] = old_dist;
                exact = 1;
            }
        }
        if (k == current) {
            old_dist = -1.0f;
            temp[k] = -1.0f;
            threshold_units[k] = -1;
        }
        best = old_dist;
        besti = k;
    }

    sh_best[tid] = best;
    sh_idx[tid] = besti;
    sh_exact[tid] = exact;
    sh_skip[tid] = skip_count;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
            sh_exact[tid] += sh_exact[tid + stride];
            sh_skip[tid] += sh_skip[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_best[blockIdx.x] = sh_best[0];
        block_best_idx[blockIdx.x] = sh_idx[0];
        if (sh_exact[0]) atomicAdd(exact_evals, (unsigned long long)sh_exact[0]);
        if (sh_skip[0]) atomicAdd(bitexit_skips, (unsigned long long)sh_skip[0]);
    }
}

template <unsigned int block_size>
__global__ void bitexit_argmax_blocks_kernel(
    const float* __restrict__ block_best,
    const int* __restrict__ block_best_idx,
    int n_blocks,
    int* __restrict__ out,
    int next_step)
{
    __shared__ float sh_best[block_size];
    __shared__ int sh_idx[block_size];
    int tid = threadIdx.x;
    float best = -1.0f;
    int besti = 0;
    for (int b = tid; b < n_blocks; b += block_size) {
        float v = block_best[b];
        int idx = block_best_idx[b];
        if (v > best || (v == best && idx < besti)) {
            best = v;
            besti = idx;
        }
    }
    sh_best[tid] = best;
    sh_idx[tid] = besti;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[next_step] = sh_idx[0];
}

template <unsigned int block_size>
__global__ void vanilla_update_blocks_kernel(
    int n,
    const float* __restrict__ pts,
    const int* __restrict__ out,
    int step,
    float* __restrict__ temp,
    float* __restrict__ block_best,
    int* __restrict__ block_best_idx,
    unsigned long long* __restrict__ exact_evals)
{
    __shared__ float sh_best[block_size];
    __shared__ int sh_idx[block_size];
    __shared__ unsigned int sh_exact[block_size];

    int tid = threadIdx.x;
    int k = blockIdx.x * block_size + tid;
    int current = out[step];
    float rx = pts[current * 3 + 0];
    float ry = pts[current * 3 + 1];
    float rz = pts[current * 3 + 2];

    float best = -1.0f;
    int besti = k;
    unsigned int exact = 0;

    if (k < n) {
        float old_dist = temp[k];
        if (k == current) {
            old_dist = -1.0f;
            temp[k] = -1.0f;
        } else if (old_dist >= 0.0f) {
            float dx = pts[k * 3 + 0] - rx;
            float dy = pts[k * 3 + 1] - ry;
            float dz = pts[k * 3 + 2] - rz;
            float d = dx * dx + dy * dy + dz * dz;
            old_dist = fminf(d, old_dist);
            temp[k] = old_dist;
            exact = 1;
        }
        best = old_dist;
        besti = k;
    }

    sh_best[tid] = best;
    sh_idx[tid] = besti;
    sh_exact[tid] = exact;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
            sh_exact[tid] += sh_exact[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_best[blockIdx.x] = sh_best[0];
        block_best_idx[blockIdx.x] = sh_idx[0];
        if (sh_exact[0]) atomicAdd(exact_evals, (unsigned long long)sh_exact[0]);
    }
}

template <unsigned int block_size>
__global__ void vanilla_argmax_blocks_kernel(
    const float* __restrict__ block_best,
    const int* __restrict__ block_best_idx,
    int n_blocks,
    int* __restrict__ out,
    int next_step)
{
    __shared__ float sh_best[block_size];
    __shared__ int sh_idx[block_size];
    int tid = threadIdx.x;
    float best = -1.0f;
    int besti = 0;
    for (int b = tid; b < n_blocks; b += block_size) {
        float v = block_best[b];
        int idx = block_best_idx[b];
        if (v > best || (v == best && idx < besti)) {
            best = v;
            besti = idx;
        }
    }
    sh_best[tid] = best;
    sh_idx[tid] = besti;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[next_step] = sh_idx[0];
}

template <unsigned int block_size>
__global__ void vanilla_update_blocks_batch_kernel(
    int n,
    int m,
    const float* __restrict__ pts,
    const int* __restrict__ out,
    int step,
    float* __restrict__ temp,
    float* __restrict__ block_best,
    int* __restrict__ block_best_idx,
    unsigned long long* __restrict__ exact_evals)
{
    __shared__ float sh_best[block_size];
    __shared__ int sh_idx[block_size];
    __shared__ unsigned int sh_exact[block_size];

    int batch = blockIdx.y;
    int tid = threadIdx.x;
    int k = blockIdx.x * block_size + tid;
    const float* pts_base = pts + (size_t)batch * n * 3;
    float* temp_base = temp + (size_t)batch * n;
    int current = out[(size_t)batch * m + step];
    float rx = pts_base[current * 3 + 0];
    float ry = pts_base[current * 3 + 1];
    float rz = pts_base[current * 3 + 2];

    float best = -1.0f;
    int besti = k;
    unsigned int exact = 0;

    if (k < n) {
        float old_dist = temp_base[k];
        if (k == current) {
            old_dist = -1.0f;
            temp_base[k] = -1.0f;
        } else if (old_dist >= 0.0f) {
            float dx = pts_base[k * 3 + 0] - rx;
            float dy = pts_base[k * 3 + 1] - ry;
            float dz = pts_base[k * 3 + 2] - rz;
            float d = dx * dx + dy * dy + dz * dz;
            old_dist = fminf(d, old_dist);
            temp_base[k] = old_dist;
            exact = 1;
        }
        best = old_dist;
        besti = k;
    }

    sh_best[tid] = best;
    sh_idx[tid] = besti;
    sh_exact[tid] = exact;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
            sh_exact[tid] += sh_exact[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int n_blocks = gridDim.x;
        size_t off = (size_t)batch * n_blocks + blockIdx.x;
        block_best[off] = sh_best[0];
        block_best_idx[off] = sh_idx[0];
        if (sh_exact[0]) atomicAdd(exact_evals, (unsigned long long)sh_exact[0]);
    }
}

template <unsigned int block_size>
__global__ void vanilla_argmax_blocks_batch_kernel(
    const float* __restrict__ block_best,
    const int* __restrict__ block_best_idx,
    int n_blocks,
    int m,
    int* __restrict__ out,
    int next_step)
{
    __shared__ float sh_best[block_size];
    __shared__ int sh_idx[block_size];
    int batch = blockIdx.x;
    int tid = threadIdx.x;
    float best = -1.0f;
    int besti = 0;
    const float* best_base = block_best + (size_t)batch * n_blocks;
    const int* idx_base = block_best_idx + (size_t)batch * n_blocks;
    for (int b = tid; b < n_blocks; b += block_size) {
        float v = best_base[b];
        int idx = idx_base[b];
        if (v > best || (v == best && idx < besti)) {
            best = v;
            besti = idx;
        }
    }
    sh_best[tid] = best;
    sh_idx[tid] = besti;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[(size_t)batch * m + next_step] = sh_idx[0];
}

template <unsigned int block_size>
__global__ void vanilla_fps_kernel(
    int n,
    int m,
    const float* __restrict__ pts,
    int start_idx,
    float* __restrict__ temp,
    int* __restrict__ out,
    unsigned long long* __restrict__ exact_evals)
{
    __shared__ float dists[block_size];
    __shared__ int dists_i[block_size];

    int tid = threadIdx.x;
    int current = start_idx;
    if (tid == 0) out[0] = current;
    __syncthreads();

    unsigned long long local_exact = 0;

    for (int step = 0; step < m; step++) {
        if (step > 0) current = out[step];
        float rx = pts[current * 3 + 0];
        float ry = pts[current * 3 + 1];
        float rz = pts[current * 3 + 2];
        float best = -1.0f;
        int besti = 0;

        for (int k = tid; k < n; k += block_size) {
            float old = temp[k];
            if (old >= 0.0f) {
                float dx = pts[k * 3 + 0] - rx;
                float dy = pts[k * 3 + 1] - ry;
                float dz = pts[k * 3 + 2] - rz;
                float d = dx * dx + dy * dy + dz * dz;
                old = fminf(old, d);
                temp[k] = old;
                local_exact++;
            }
            if (old > best || (old == best && k < besti)) {
                best = old;
                besti = k;
            }
        }
        if (tid == 0) temp[current] = -1.0f;
        __syncthreads();
        if (tid == 0 && current == besti) best = -1.0f;

        dists[tid] = best;
        dists_i[tid] = besti;
        __syncthreads();
        for (int stride = block_size / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float ov = dists[tid + stride];
                int oi = dists_i[tid + stride];
                if (ov > dists[tid] || (ov == dists[tid] && oi < dists_i[tid])) {
                    dists[tid] = ov;
                    dists_i[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0 && step + 1 < m) out[step + 1] = dists_i[0];
        __syncthreads();
    }

    if (local_exact) atomicAdd(exact_evals, local_exact);
}

template <unsigned int block_size>
__global__ void vanilla_fps_persistent_batch_kernel(
    int n,
    int m,
    const float* __restrict__ pts,
    float* __restrict__ temp,
    int* __restrict__ out,
    unsigned long long* __restrict__ exact_evals)
{
    __shared__ float dists[block_size];
    __shared__ int dists_i[block_size];

    const int batch = blockIdx.x;
    const int tid = threadIdx.x;
    const float* pts_base = pts + static_cast<size_t>(batch) * n * 3;
    float* temp_base = temp + static_cast<size_t>(batch) * n;
    int* out_base = out + static_cast<size_t>(batch) * m;
    int current = 0;
    if (tid == 0) out_base[0] = 0;
    __syncthreads();

    unsigned long long local_exact = 0;
    for (int step = 0; step < m; ++step) {
        if (step > 0) current = out_base[step];
        const float rx = pts_base[current * 3 + 0];
        const float ry = pts_base[current * 3 + 1];
        const float rz = pts_base[current * 3 + 2];
        float best = -1.0f;
        int besti = 0;

        for (int k = tid; k < n; k += block_size) {
            float old = temp_base[k];
            if (old >= 0.0f) {
                const float dx = pts_base[k * 3 + 0] - rx;
                const float dy = pts_base[k * 3 + 1] - ry;
                const float dz = pts_base[k * 3 + 2] - rz;
                const float d = dx * dx + dy * dy + dz * dz;
                old = fminf(old, d);
                temp_base[k] = old;
                ++local_exact;
            }
            if (old > best || (old == best && k < besti)) {
                best = old;
                besti = k;
            }
        }
        if (tid == 0) temp_base[current] = -1.0f;
        __syncthreads();
        if (tid == 0 && current == besti) best = -1.0f;

        dists[tid] = best;
        dists_i[tid] = besti;
        __syncthreads();
        for (int stride = block_size / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float ov = dists[tid + stride];
                const int oi = dists_i[tid + stride];
                if (ov > dists[tid] || (ov == dists[tid] && oi < dists_i[tid])) {
                    dists[tid] = ov;
                    dists_i[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0 && step + 1 < m) out_base[step + 1] = dists_i[0];
        __syncthreads();
    }
    if (local_exact) atomicAdd(exact_evals, local_exact);
}

__global__ void fill_float_kernel(float* arr, int n, float value)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) arr[idx] = value;
}

__global__ void fill_int_kernel(int* arr, int n, int value)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) arr[idx] = value;
}

__global__ void fill_long_long_kernel(long long* arr, int n, long long value)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) arr[idx] = value;
}

__global__ void pack_qpts64_kernel(
    const int* __restrict__ qpts,
    int n,
    int bits,
    long long* __restrict__ packed)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const unsigned long long x = (unsigned long long)(unsigned int)qpts[idx * 3 + 0];
    const unsigned long long y = (unsigned long long)(unsigned int)qpts[idx * 3 + 1];
    const unsigned long long z = (unsigned long long)(unsigned int)qpts[idx * 3 + 2];
    packed[idx] = (long long)(x | (y << bits) | (z << (bits * 2)));
}

__global__ void map_local_indices_kernel(
    const int* __restrict__ local_idx,
    const int* __restrict__ reordered_orig_idx,
    int begin,
    int count,
    int64_t* __restrict__ selected_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        selected_out[idx] = (int64_t)reordered_orig_idx[begin + local_idx[idx]];
    }
}

template <unsigned int block_size>
__global__ void bitexit_update_blocks_batch_kernel(
    int n,
    int m,
    int n_blocks,
    const float* __restrict__ pts,
    const int* __restrict__ qpts,
    const float* __restrict__ bound_scale_sq,
    const int* __restrict__ out,
    int step,
    float* __restrict__ temp,
    float* __restrict__ block_best,
    int* __restrict__ block_best_idx,
    unsigned long long* __restrict__ exact_evals,
    unsigned long long* __restrict__ bitexit_skips)
{
    __shared__ float sh_best[block_size];
    __shared__ int sh_idx[block_size];
    __shared__ unsigned int sh_exact[block_size];
    __shared__ unsigned int sh_skip[block_size];

    int batch = blockIdx.y;
    int tid = threadIdx.x;
    int k = blockIdx.x * block_size + tid;
    const float* pts_base = pts + (size_t)batch * n * 3;
    const int* q_base = qpts + (size_t)batch * n * 3;
    float* temp_base = temp + (size_t)batch * n;
    int current = out[(size_t)batch * m + step];
    float rx = pts_base[current * 3 + 0];
    float ry = pts_base[current * 3 + 1];
    float rz = pts_base[current * 3 + 2];
    int qx = q_base[current * 3 + 0];
    int qy = q_base[current * 3 + 1];
    int qz = q_base[current * 3 + 2];

    float best = -1.0f;
    int besti = k;
    unsigned int exact = 0;
    unsigned int skip_count = 0;

    if (k < n) {
        float old_dist = temp_base[k];
        if (old_dist >= 0.0f) {
            bool skip = false;
            if (step > 0) {
                long long lb = bitexit_lower_bound_units_sq_d(
                    qx, qy, qz,
                    q_base[k * 3 + 0], q_base[k * 3 + 1], q_base[k * 3 + 2]);
                skip = ((float)lb * bound_scale_sq[batch] >= old_dist);
            }
            if (skip) {
                skip_count = 1;
            } else {
                float dx = pts_base[k * 3 + 0] - rx;
                float dy = pts_base[k * 3 + 1] - ry;
                float dz = pts_base[k * 3 + 2] - rz;
                float d = dx * dx + dy * dy + dz * dz;
                old_dist = fminf(d, old_dist);
                temp_base[k] = old_dist;
                exact = 1;
            }
        }
        if (k == current) {
            old_dist = -1.0f;
            temp_base[k] = -1.0f;
        }
        best = old_dist;
        besti = k;
    }

    sh_best[tid] = best;
    sh_idx[tid] = besti;
    sh_exact[tid] = exact;
    sh_skip[tid] = skip_count;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
            sh_exact[tid] += sh_exact[tid + stride];
            sh_skip[tid] += sh_skip[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        size_t off = (size_t)batch * n_blocks + blockIdx.x;
        block_best[off] = sh_best[0];
        block_best_idx[off] = sh_idx[0];
        if (sh_exact[0]) atomicAdd(exact_evals, (unsigned long long)sh_exact[0]);
        if (sh_skip[0]) atomicAdd(bitexit_skips, (unsigned long long)sh_skip[0]);
    }
}

template <unsigned int block_size>
__global__ void bitexit_argmax_blocks_batch_kernel(
    const float* __restrict__ block_best,
    const int* __restrict__ block_best_idx,
    int n_blocks,
    int m,
    int* __restrict__ out,
    int next_step)
{
    __shared__ float sh_best[block_size];
    __shared__ int sh_idx[block_size];
    int batch = blockIdx.x;
    int tid = threadIdx.x;
    float best = -1.0f;
    int besti = 0;
    const float* best_base = block_best + (size_t)batch * n_blocks;
    const int* idx_base = block_best_idx + (size_t)batch * n_blocks;
    for (int b = tid; b < n_blocks; b += block_size) {
        float v = best_base[b];
        int idx = idx_base[b];
        if (v > best || (v == best && idx < besti)) {
            best = v;
            besti = idx;
        }
    }
    sh_best[tid] = best;
    sh_idx[tid] = besti;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[(size_t)batch * m + next_step] = sh_idx[0];
}

template <unsigned int block_size>
__global__ void bitexit_coop_batch_kernel(
    int n,
    int m,
    int n_blocks,
    const float* __restrict__ pts,
    const int* __restrict__ qpts,
    const float* __restrict__ bound_scale_sq,
    float* __restrict__ temp,
    float* __restrict__ block_best,
    int* __restrict__ block_best_idx,
    int* __restrict__ out,
    unsigned long long* __restrict__ exact_evals,
    unsigned long long* __restrict__ bitexit_skips)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ float sh_best[block_size];
    __shared__ int sh_idx[block_size];
    __shared__ unsigned int sh_exact[block_size];
    __shared__ unsigned int sh_skip[block_size];

    int batch = blockIdx.y;
    int bx = blockIdx.x;
    int tid = threadIdx.x;
    const float* pts_base = pts + (size_t)batch * n * 3;
    const int* q_base = qpts + (size_t)batch * n * 3;
    float* temp_base = temp + (size_t)batch * n;

    unsigned int total_exact = 0;
    unsigned int total_skip = 0;

    for (int step = 0; step < m; step++) {
        int current = out[(size_t)batch * m + step];
        float rx = pts_base[current * 3 + 0];
        float ry = pts_base[current * 3 + 1];
        float rz = pts_base[current * 3 + 2];
        int qx = q_base[current * 3 + 0];
        int qy = q_base[current * 3 + 1];
        int qz = q_base[current * 3 + 2];
        int k = bx * block_size + tid;

        float best = -1.0f;
        int besti = k;
        unsigned int exact = 0;
        unsigned int skip_count = 0;

        if (k < n) {
            float old_dist = temp_base[k];
            if (old_dist >= 0.0f) {
                bool skip = false;
                if (step > 0) {
                    long long lb = bitexit_lower_bound_units_sq_d(
                        qx, qy, qz,
                        q_base[k * 3 + 0], q_base[k * 3 + 1], q_base[k * 3 + 2]);
                    skip = ((float)lb * bound_scale_sq[batch] >= old_dist);
                }
                if (skip) {
                    skip_count = 1;
                } else {
                    float dx = pts_base[k * 3 + 0] - rx;
                    float dy = pts_base[k * 3 + 1] - ry;
                    float dz = pts_base[k * 3 + 2] - rz;
                    float d = dx * dx + dy * dy + dz * dz;
                    old_dist = fminf(d, old_dist);
                    temp_base[k] = old_dist;
                    exact = 1;
                }
            }
            if (k == current) {
                old_dist = -1.0f;
                temp_base[k] = -1.0f;
            }
            best = old_dist;
            besti = k;
        }

        sh_best[tid] = best;
        sh_idx[tid] = besti;
        sh_exact[tid] = exact;
        sh_skip[tid] = skip_count;
        __syncthreads();

        for (int stride = block_size / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float ov = sh_best[tid + stride];
                int oi = sh_idx[tid + stride];
                if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                    sh_best[tid] = ov;
                    sh_idx[tid] = oi;
                }
                sh_exact[tid] += sh_exact[tid + stride];
                sh_skip[tid] += sh_skip[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            size_t off = (size_t)batch * n_blocks + bx;
            block_best[off] = sh_best[0];
            block_best_idx[off] = sh_idx[0];
            total_exact += sh_exact[0];
            total_skip += sh_skip[0];
        }
        grid.sync();

        if (step + 1 < m && bx == 0) {
            float reduce_best = -1.0f;
            int reduce_idx = 0;
            const float* best_base = block_best + (size_t)batch * n_blocks;
            const int* idx_base = block_best_idx + (size_t)batch * n_blocks;
            for (int b = tid; b < n_blocks; b += block_size) {
                float v = best_base[b];
                int idx = idx_base[b];
                if (v > reduce_best || (v == reduce_best && idx < reduce_idx)) {
                    reduce_best = v;
                    reduce_idx = idx;
                }
            }
            sh_best[tid] = reduce_best;
            sh_idx[tid] = reduce_idx;
            __syncthreads();
            for (int stride = block_size / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float ov = sh_best[tid + stride];
                    int oi = sh_idx[tid + stride];
                    if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                        sh_best[tid] = ov;
                        sh_idx[tid] = oi;
                    }
                }
                __syncthreads();
            }
            if (tid == 0) out[(size_t)batch * m + step + 1] = sh_idx[0];
        }
        grid.sync();
    }

    if (tid == 0) {
        if (total_exact) atomicAdd(exact_evals, (unsigned long long)total_exact);
        if (total_skip) atomicAdd(bitexit_skips, (unsigned long long)total_skip);
    }
}

template <unsigned int block_size>
__global__ void bitnn_fps_kernel(
    int n,
    int m,
    int bits,
    const int* __restrict__ qpts,
    int start_idx,
    long long* __restrict__ temp,
    int* __restrict__ out,
    unsigned long long* __restrict__ bit_steps,
    unsigned long long* __restrict__ early_exits,
    unsigned long long* __restrict__ saved_bits)
{
    __shared__ long long dists[block_size];
    __shared__ int dists_i[block_size];

    int tid = threadIdx.x;
    int current = start_idx;
    if (tid == 0) out[0] = current;
    __syncthreads();

    unsigned long long local_steps = 0;
    unsigned long long local_exits = 0;
    unsigned long long local_saved = 0;

    for (int step = 0; step < m; step++) {
        if (step > 0) current = out[step];
        int qx = qpts[current * 3 + 0];
        int qy = qpts[current * 3 + 1];
        int qz = qpts[current * 3 + 2];
        long long best = -1;
        int besti = 0;

        for (int k = tid; k < n; k += block_size) {
            long long old = temp[k];
            if (old >= 0) {
                if (bits == 16) {
                    old = bitserial_update_dist2_16_prefix4_d(
                        qx, qy, qz,
                        qpts[k * 3 + 0], qpts[k * 3 + 1], qpts[k * 3 + 2],
                        old, local_steps, local_exits, local_saved);
                } else {
                    old = bitserial_update_dist2_d(
                        qx, qy, qz,
                        qpts[k * 3 + 0], qpts[k * 3 + 1], qpts[k * 3 + 2],
                        bits, old, local_steps, local_exits, local_saved);
                }
                temp[k] = old;
            }
            if (old > best || (old == best && k < besti)) {
                best = old;
                besti = k;
            }
        }

        if (tid == 0) temp[current] = -1;
        __syncthreads();
        if (tid == 0 && current == besti) best = -1;

        dists[tid] = best;
        dists_i[tid] = besti;
        __syncthreads();
        for (int stride = block_size / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                long long ov = dists[tid + stride];
                int oi = dists_i[tid + stride];
                if (ov > dists[tid] || (ov == dists[tid] && oi < dists_i[tid])) {
                    dists[tid] = ov;
                    dists_i[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0 && step + 1 < m) out[step + 1] = dists_i[0];
        __syncthreads();
    }

    if (local_steps) atomicAdd(bit_steps, local_steps);
    if (local_exits) atomicAdd(early_exits, local_exits);
    if (local_saved) atomicAdd(saved_bits, local_saved);
}

template <unsigned int block_size>
__global__ void bitexit_v2_fps_int_kernel(
    int n,
    int m,
    const int* __restrict__ qpts,
    int start_idx,
    int* __restrict__ temp,
    int* __restrict__ out,
    unsigned long long* __restrict__ quantized_evals,
    unsigned long long* __restrict__ bitexit_skips)
{
    __shared__ int dists[block_size];
    __shared__ int dists_i[block_size];

    int tid = threadIdx.x;
    int current = start_idx;
    if (tid == 0) out[0] = current;
    __syncthreads();

    unsigned long long local_evals = 0;
    unsigned long long local_skips = 0;

    for (int step = 0; step < m; step++) {
        if (step > 0) current = out[step];
        int qx = qpts[current * 3 + 0];
        int qy = qpts[current * 3 + 1];
        int qz = qpts[current * 3 + 2];
        int best = -1;
        int besti = 0;

        for (int k = tid; k < n; k += block_size) {
            int old = temp[k];
            if (old >= 0) {
                bool skip = false;
                if (step > 0) {
                    long long lb = bitexit_lower_bound_units_sq_d(
                        qx, qy, qz,
                        qpts[k * 3 + 0], qpts[k * 3 + 1], qpts[k * 3 + 2]);
                    skip = ((int)lb >= old);
                }
                if (skip) {
                    local_skips++;
                } else {
                    int dx = qpts[k * 3 + 0] - qx;
                    int dy = qpts[k * 3 + 1] - qy;
                    int dz = qpts[k * 3 + 2] - qz;
                    int d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < old) old = d2;
                    temp[k] = old;
                    local_evals++;
                }
            }
            if (old > best || (old == best && k < besti)) {
                best = old;
                besti = k;
            }
        }

        if (tid == 0) temp[current] = -1;
        __syncthreads();
        if (tid == 0 && current == besti) best = -1;

        dists[tid] = best;
        dists_i[tid] = besti;
        __syncthreads();
        for (int stride = block_size / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                int ov = dists[tid + stride];
                int oi = dists_i[tid + stride];
                if (ov > dists[tid] || (ov == dists[tid] && oi < dists_i[tid])) {
                    dists[tid] = ov;
                    dists_i[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0 && step + 1 < m) out[step + 1] = dists_i[0];
        __syncthreads();
    }

    if (local_evals) atomicAdd(quantized_evals, local_evals);
    if (local_skips) atomicAdd(bitexit_skips, local_skips);
}

static inline void launch_bitexit_v2_persistent_int_kernel(
    int n,
    int m,
    const int* d_q,
    int start_idx,
    int* d_temp,
    int* d_out,
    unsigned long long* d_exact,
    unsigned long long* d_skip)
{
    if (n <= 512) {
        bitexit_v2_fps_int_kernel<256><<<1, 256>>>(
            n, m, d_q, start_idx, d_temp, d_out, d_exact, d_skip);
    } else if (n <= 2048) {
        bitexit_v2_fps_int_kernel<512><<<1, 512>>>(
            n, m, d_q, start_idx, d_temp, d_out, d_exact, d_skip);
    } else {
        bitexit_v2_fps_int_kernel<1024><<<1, 1024>>>(
            n, m, d_q, start_idx, d_temp, d_out, d_exact, d_skip);
    }
}

template <unsigned int block_size>
__global__ void bitexit_v2_fps_packed64_kernel(
    int n,
    int m,
    int bits,
    const long long* __restrict__ packed,
    int start_idx,
    long long* __restrict__ temp,
    int* __restrict__ out,
    unsigned long long* __restrict__ quantized_evals,
    unsigned long long* __restrict__ bitexit_skips)
{
    __shared__ long long dists[block_size];
    __shared__ int dists_i[block_size];
    const unsigned long long mask = ((1ULL << bits) - 1ULL);

    int tid = threadIdx.x;
    int current = start_idx;
    if (tid == 0) out[0] = current;
    __syncthreads();

    unsigned long long local_evals = 0;
    unsigned long long local_skips = 0;

    for (int step = 0; step < m; step++) {
        if (step > 0) current = out[step];
        int qx, qy, qz;
        unpack_quantized64_d(packed[current], bits, mask, qx, qy, qz);
        long long best = -1;
        int besti = 0;

        for (int k = tid; k < n; k += block_size) {
            long long old = temp[k];
            if (old >= 0) {
                int px, py, pz;
                unpack_quantized64_d(packed[k], bits, mask, px, py, pz);
                bool skip = false;
                if (step > 0) {
                    long long lb = bitexit_lower_bound_units_sq_d(qx, qy, qz, px, py, pz);
                    skip = (lb >= old);
                }
                if (skip) {
                    local_skips++;
                } else {
                    long long dx = (long long)px - (long long)qx;
                    long long dy = (long long)py - (long long)qy;
                    long long dz = (long long)pz - (long long)qz;
                    long long d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < old) old = d2;
                    temp[k] = old;
                    local_evals++;
                }
            }
            if (old > best || (old == best && k < besti)) {
                best = old;
                besti = k;
            }
        }

        if (tid == 0) temp[current] = -1;
        __syncthreads();
        if (tid == 0 && current == besti) best = -1;

        dists[tid] = best;
        dists_i[tid] = besti;
        __syncthreads();
        for (int stride = block_size / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                long long ov = dists[tid + stride];
                int oi = dists_i[tid + stride];
                if (ov > dists[tid] || (ov == dists[tid] && oi < dists_i[tid])) {
                    dists[tid] = ov;
                    dists_i[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0 && step + 1 < m) out[step + 1] = dists_i[0];
        __syncthreads();
    }

    if (local_evals) atomicAdd(quantized_evals, local_evals);
    if (local_skips) atomicAdd(bitexit_skips, local_skips);
}

static inline void launch_bitexit_v2_persistent_packed64_kernel(
    int n,
    int m,
    int bits,
    const long long* d_packed,
    int start_idx,
    long long* d_temp,
    int* d_out,
    unsigned long long* d_exact,
    unsigned long long* d_skip)
{
    if (n <= 512) {
        bitexit_v2_fps_packed64_kernel<256><<<1, 256>>>(
            n, m, bits, d_packed, start_idx, d_temp, d_out, d_exact, d_skip);
    } else if (n <= 2048) {
        bitexit_v2_fps_packed64_kernel<512><<<1, 512>>>(
            n, m, bits, d_packed, start_idx, d_temp, d_out, d_exact, d_skip);
    } else {
        bitexit_v2_fps_packed64_kernel<1024><<<1, 1024>>>(
            n, m, bits, d_packed, start_idx, d_temp, d_out, d_exact, d_skip);
    }
}

template <unsigned int block_size>
__global__ void bitnn16_update_blocks_kernel(
    int n,
    const int* __restrict__ qpts,
    const int* __restrict__ out,
    int step,
    long long* __restrict__ temp,
    long long* __restrict__ block_best,
    int* __restrict__ block_best_idx,
    unsigned long long* __restrict__ bit_steps,
    unsigned long long* __restrict__ early_exits,
    unsigned long long* __restrict__ saved_bits)
{
    __shared__ long long sh_best[block_size];
    __shared__ int sh_idx[block_size];
    __shared__ unsigned int sh_steps[block_size];
    __shared__ unsigned int sh_exits[block_size];
    __shared__ unsigned int sh_saved[block_size];

    int tid = threadIdx.x;
    int k = blockIdx.x * block_size + tid;
    int current = out[step];
    int qx = qpts[current * 3 + 0];
    int qy = qpts[current * 3 + 1];
    int qz = qpts[current * 3 + 2];

    long long best = -1;
    int besti = k;
    unsigned long long local_steps = 0;
    unsigned long long local_exits = 0;
    unsigned long long local_saved = 0;

    if (k < n) {
        long long old = temp[k];
        if (old >= 0) {
            old = bitserial_update_dist2_16_prefix4_d(
                qx, qy, qz,
                qpts[k * 3 + 0], qpts[k * 3 + 1], qpts[k * 3 + 2],
                old, local_steps, local_exits, local_saved);
            temp[k] = old;
        }
        if (k == current) {
            old = -1;
            temp[k] = -1;
        }
        best = old;
        besti = k;
    }

    sh_best[tid] = best;
    sh_idx[tid] = besti;
    sh_steps[tid] = (unsigned int)local_steps;
    sh_exits[tid] = (unsigned int)local_exits;
    sh_saved[tid] = (unsigned int)local_saved;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            long long ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
            sh_steps[tid] += sh_steps[tid + stride];
            sh_exits[tid] += sh_exits[tid + stride];
            sh_saved[tid] += sh_saved[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_best[blockIdx.x] = sh_best[0];
        block_best_idx[blockIdx.x] = sh_idx[0];
        if (sh_steps[0]) atomicAdd(bit_steps, (unsigned long long)sh_steps[0]);
        if (sh_exits[0]) atomicAdd(early_exits, (unsigned long long)sh_exits[0]);
        if (sh_saved[0]) atomicAdd(saved_bits, (unsigned long long)sh_saved[0]);
    }
}

template <unsigned int block_size>
__global__ void bitnn_argmax_blocks_kernel(
    const long long* __restrict__ block_best,
    const int* __restrict__ block_best_idx,
    int n_blocks,
    int* __restrict__ out,
    int next_step)
{
    __shared__ long long sh_best[block_size];
    __shared__ int sh_idx[block_size];
    int tid = threadIdx.x;
    long long best = -1;
    int besti = 0;
    for (int b = tid; b < n_blocks; b += block_size) {
        long long v = block_best[b];
        int idx = block_best_idx[b];
        if (v > best || (v == best && idx < besti)) {
            best = v;
            besti = idx;
        }
    }
    sh_best[tid] = best;
    sh_idx[tid] = besti;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            long long ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[next_step] = sh_idx[0];
}

template <unsigned int block_size>
__global__ void bitnn_argmax_blocks_int_kernel(
    const int* __restrict__ block_best,
    const int* __restrict__ block_best_idx,
    int n_blocks,
    int* __restrict__ out,
    int next_step)
{
    __shared__ int sh_best[block_size];
    __shared__ int sh_idx[block_size];
    int tid = threadIdx.x;
    int best = -1;
    int besti = 0;
    for (int b = tid; b < n_blocks; b += block_size) {
        int v = block_best[b];
        int idx = block_best_idx[b];
        if (v > best || (v == best && idx < besti)) {
            best = v;
            besti = idx;
        }
    }
    sh_best[tid] = best;
    sh_idx[tid] = besti;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[next_step] = sh_idx[0];
}

template <unsigned int block_size>
__global__ void bitexit_v2_update_blocks_kernel(
    int n,
    const int* __restrict__ qpts,
    const int* __restrict__ out,
    int step,
    long long* __restrict__ temp,
    long long* __restrict__ block_best,
    int* __restrict__ block_best_idx,
    unsigned long long* __restrict__ quantized_evals,
    unsigned long long* __restrict__ bitexit_skips)
{
    __shared__ long long sh_best[block_size];
    __shared__ int sh_idx[block_size];
    __shared__ unsigned int sh_evals[block_size];
    __shared__ unsigned int sh_skips[block_size];

    int tid = threadIdx.x;
    int k = blockIdx.x * block_size + tid;
    int current = out[step];
    int qx = qpts[current * 3 + 0];
    int qy = qpts[current * 3 + 1];
    int qz = qpts[current * 3 + 2];

    long long best = -1;
    int besti = k;
    unsigned int eval_count = 0;
    unsigned int skip_count = 0;

    if (k < n) {
        long long old = temp[k];
        if (old >= 0) {
            bool skip = false;
            if (step > 0) {
                long long lb = bitexit_lower_bound_units_sq_d(
                    qx, qy, qz,
                    qpts[k * 3 + 0], qpts[k * 3 + 1], qpts[k * 3 + 2]);
                skip = (lb >= old);
            }
            if (skip) {
                skip_count = 1;
            } else {
                long long dx = (long long)qpts[k * 3 + 0] - (long long)qx;
                long long dy = (long long)qpts[k * 3 + 1] - (long long)qy;
                long long dz = (long long)qpts[k * 3 + 2] - (long long)qz;
                long long d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < old) old = d2;
                temp[k] = old;
                eval_count = 1;
            }
        }
        if (k == current) {
            old = -1;
            temp[k] = -1;
        }
        best = old;
        besti = k;
    }

    sh_best[tid] = best;
    sh_idx[tid] = besti;
    sh_evals[tid] = eval_count;
    sh_skips[tid] = skip_count;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            long long ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
            sh_evals[tid] += sh_evals[tid + stride];
            sh_skips[tid] += sh_skips[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_best[blockIdx.x] = sh_best[0];
        block_best_idx[blockIdx.x] = sh_idx[0];
        if (sh_evals[0]) atomicAdd(quantized_evals, (unsigned long long)sh_evals[0]);
        if (sh_skips[0]) atomicAdd(bitexit_skips, (unsigned long long)sh_skips[0]);
    }
}

template <unsigned int block_size>
__global__ void bitexit_v2_update_blocks_packed64_kernel(
    int n,
    int bits,
    const long long* __restrict__ packed,
    const int* __restrict__ out,
    int step,
    long long* __restrict__ temp,
    long long* __restrict__ block_best,
    int* __restrict__ block_best_idx,
    unsigned long long* __restrict__ quantized_evals,
    unsigned long long* __restrict__ bitexit_skips)
{
    __shared__ long long sh_best[block_size];
    __shared__ int sh_idx[block_size];
    __shared__ unsigned int sh_evals[block_size];
    __shared__ unsigned int sh_skips[block_size];
    const unsigned long long mask = ((1ULL << bits) - 1ULL);

    int tid = threadIdx.x;
    int k = blockIdx.x * block_size + tid;
    int current = out[step];
    int qx, qy, qz;
    unpack_quantized64_d(packed[current], bits, mask, qx, qy, qz);

    long long best = -1;
    int besti = k;
    unsigned int eval_count = 0;
    unsigned int skip_count = 0;

    if (k < n) {
        long long old = temp[k];
        if (old >= 0) {
            int px, py, pz;
            unpack_quantized64_d(packed[k], bits, mask, px, py, pz);
            bool skip = false;
            if (step > 0) {
                long long lb = bitexit_lower_bound_units_sq_d(qx, qy, qz, px, py, pz);
                skip = (lb >= old);
            }
            if (skip) {
                skip_count = 1;
            } else {
                long long dx = (long long)px - (long long)qx;
                long long dy = (long long)py - (long long)qy;
                long long dz = (long long)pz - (long long)qz;
                long long d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < old) old = d2;
                temp[k] = old;
                eval_count = 1;
            }
        }
        if (k == current) {
            old = -1;
            temp[k] = -1;
        }
        best = old;
        besti = k;
    }

    sh_best[tid] = best;
    sh_idx[tid] = besti;
    sh_evals[tid] = eval_count;
    sh_skips[tid] = skip_count;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            long long ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
            sh_evals[tid] += sh_evals[tid + stride];
            sh_skips[tid] += sh_skips[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_best[blockIdx.x] = sh_best[0];
        block_best_idx[blockIdx.x] = sh_idx[0];
        if (sh_evals[0]) atomicAdd(quantized_evals, (unsigned long long)sh_evals[0]);
        if (sh_skips[0]) atomicAdd(bitexit_skips, (unsigned long long)sh_skips[0]);
    }
}

template <unsigned int block_size>
__global__ void bitexit_v2_update_blocks_int_kernel(
    int n,
    const int* __restrict__ qpts,
    const int* __restrict__ out,
    int step,
    int* __restrict__ temp,
    int* __restrict__ block_best,
    int* __restrict__ block_best_idx,
    unsigned long long* __restrict__ quantized_evals,
    unsigned long long* __restrict__ bitexit_skips)
{
    __shared__ int sh_best[block_size];
    __shared__ int sh_idx[block_size];
    __shared__ unsigned int sh_evals[block_size];
    __shared__ unsigned int sh_skips[block_size];

    int tid = threadIdx.x;
    int k = blockIdx.x * block_size + tid;
    int current = out[step];
    int qx = qpts[current * 3 + 0];
    int qy = qpts[current * 3 + 1];
    int qz = qpts[current * 3 + 2];

    int best = -1;
    int besti = k;
    unsigned int eval_count = 0;
    unsigned int skip_count = 0;

    if (k < n) {
        int old = temp[k];
        if (old >= 0) {
            bool skip = false;
            if (step > 0) {
                long long lb = bitexit_lower_bound_units_sq_d(
                    qx, qy, qz,
                    qpts[k * 3 + 0], qpts[k * 3 + 1], qpts[k * 3 + 2]);
                skip = ((int)lb >= old);
            }
            if (skip) {
                skip_count = 1;
            } else {
                int dx = qpts[k * 3 + 0] - qx;
                int dy = qpts[k * 3 + 1] - qy;
                int dz = qpts[k * 3 + 2] - qz;
                int d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < old) old = d2;
                temp[k] = old;
                eval_count = 1;
            }
        }
        if (k == current) {
            old = -1;
            temp[k] = -1;
        }
        best = old;
        besti = k;
    }

    sh_best[tid] = best;
    sh_idx[tid] = besti;
    sh_evals[tid] = eval_count;
    sh_skips[tid] = skip_count;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
            sh_evals[tid] += sh_evals[tid + stride];
            sh_skips[tid] += sh_skips[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_best[blockIdx.x] = sh_best[0];
        block_best_idx[blockIdx.x] = sh_idx[0];
        if (sh_evals[0]) atomicAdd(quantized_evals, (unsigned long long)sh_evals[0]);
        if (sh_skips[0]) atomicAdd(bitexit_skips, (unsigned long long)sh_skips[0]);
    }
}

template <unsigned int block_size>
__global__ void bitnn16_update_blocks_batch_kernel(
    int n,
    int m,
    int n_blocks,
    const int* __restrict__ qpts,
    const int* __restrict__ out,
    int step,
    long long* __restrict__ temp,
    long long* __restrict__ block_best,
    int* __restrict__ block_best_idx,
    unsigned long long* __restrict__ bit_steps,
    unsigned long long* __restrict__ early_exits,
    unsigned long long* __restrict__ saved_bits)
{
    __shared__ long long sh_best[block_size];
    __shared__ int sh_idx[block_size];
    __shared__ unsigned int sh_steps[block_size];
    __shared__ unsigned int sh_exits[block_size];
    __shared__ unsigned int sh_saved[block_size];

    int b = blockIdx.y;
    int tid = threadIdx.x;
    int k = blockIdx.x * block_size + tid;
    const int* q_base = qpts + (size_t)b * n * 3;
    long long* t_base = temp + (size_t)b * n;
    const int current = out[(size_t)b * m + step];
    int qx = q_base[current * 3 + 0];
    int qy = q_base[current * 3 + 1];
    int qz = q_base[current * 3 + 2];

    long long best = -1;
    int besti = k;
    unsigned long long local_steps = 0;
    unsigned long long local_exits = 0;
    unsigned long long local_saved = 0;

    if (k < n) {
        long long old = t_base[k];
        if (old >= 0) {
            old = bitserial_update_dist2_16_prefix4_d(
                qx, qy, qz,
                q_base[k * 3 + 0], q_base[k * 3 + 1], q_base[k * 3 + 2],
                old, local_steps, local_exits, local_saved);
            t_base[k] = old;
        }
        if (k == current) {
            old = -1;
            t_base[k] = -1;
        }
        best = old;
        besti = k;
    }

    sh_best[tid] = best;
    sh_idx[tid] = besti;
    sh_steps[tid] = (unsigned int)local_steps;
    sh_exits[tid] = (unsigned int)local_exits;
    sh_saved[tid] = (unsigned int)local_saved;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            long long ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
            sh_steps[tid] += sh_steps[tid + stride];
            sh_exits[tid] += sh_exits[tid + stride];
            sh_saved[tid] += sh_saved[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        size_t off = (size_t)b * n_blocks + blockIdx.x;
        block_best[off] = sh_best[0];
        block_best_idx[off] = sh_idx[0];
        if (sh_steps[0]) atomicAdd(bit_steps, (unsigned long long)sh_steps[0]);
        if (sh_exits[0]) atomicAdd(early_exits, (unsigned long long)sh_exits[0]);
        if (sh_saved[0]) atomicAdd(saved_bits, (unsigned long long)sh_saved[0]);
    }
}

template <unsigned int block_size>
__global__ void bitnn_argmax_blocks_batch_kernel(
    const long long* __restrict__ block_best,
    const int* __restrict__ block_best_idx,
    int n_blocks,
    int m,
    int* __restrict__ out,
    int next_step)
{
    __shared__ long long sh_best[block_size];
    __shared__ int sh_idx[block_size];
    int batch = blockIdx.x;
    int tid = threadIdx.x;
    long long best = -1;
    int besti = 0;
    const long long* best_base = block_best + (size_t)batch * n_blocks;
    const int* idx_base = block_best_idx + (size_t)batch * n_blocks;
    for (int b = tid; b < n_blocks; b += block_size) {
        long long v = best_base[b];
        int idx = idx_base[b];
        if (v > best || (v == best && idx < besti)) {
            best = v;
            besti = idx;
        }
    }
    sh_best[tid] = best;
    sh_idx[tid] = besti;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            long long ov = sh_best[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                sh_best[tid] = ov;
                sh_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[(size_t)batch * m + next_step] = sh_idx[0];
}

template <unsigned int block_size>
__global__ void bitnn16_coop_batch_kernel(
    int n,
    int m,
    int n_blocks,
    const int* __restrict__ qpts,
    long long* __restrict__ temp,
    int* __restrict__ out,
    long long* __restrict__ block_best,
    int* __restrict__ block_best_idx,
    unsigned long long* __restrict__ bit_steps,
    unsigned long long* __restrict__ early_exits,
    unsigned long long* __restrict__ saved_bits)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ long long sh_best[block_size];
    __shared__ int sh_idx[block_size];
    __shared__ unsigned int sh_steps[block_size];
    __shared__ unsigned int sh_exits[block_size];
    __shared__ unsigned int sh_saved[block_size];

    int batch = blockIdx.y;
    int bx = blockIdx.x;
    int tid = threadIdx.x;
    const int* q_base = qpts + (size_t)batch * n * 3;
    long long* t_base = temp + (size_t)batch * n;

    unsigned int total_steps = 0;
    unsigned int total_exits = 0;
    unsigned int total_saved = 0;

    for (int step = 0; step < m; step++) {
        int current = out[(size_t)batch * m + step];
        int qx = q_base[current * 3 + 0];
        int qy = q_base[current * 3 + 1];
        int qz = q_base[current * 3 + 2];
        int k = bx * block_size + tid;
        long long best = -1;
        int besti = k;
        unsigned long long local_steps = 0;
        unsigned long long local_exits = 0;
        unsigned long long local_saved = 0;

        if (k < n) {
            long long old = t_base[k];
            if (old >= 0) {
                old = bitserial_update_dist2_16_prefix4_d(
                    qx, qy, qz,
                    q_base[k * 3 + 0], q_base[k * 3 + 1], q_base[k * 3 + 2],
                    old, local_steps, local_exits, local_saved);
                t_base[k] = old;
            }
            if (k == current) {
                old = -1;
                t_base[k] = -1;
            }
            best = old;
            besti = k;
        }

        sh_best[tid] = best;
        sh_idx[tid] = besti;
        sh_steps[tid] = (unsigned int)local_steps;
        sh_exits[tid] = (unsigned int)local_exits;
        sh_saved[tid] = (unsigned int)local_saved;
        __syncthreads();

        for (int stride = block_size / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                long long ov = sh_best[tid + stride];
                int oi = sh_idx[tid + stride];
                if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                    sh_best[tid] = ov;
                    sh_idx[tid] = oi;
                }
                sh_steps[tid] += sh_steps[tid + stride];
                sh_exits[tid] += sh_exits[tid + stride];
                sh_saved[tid] += sh_saved[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            size_t off = (size_t)batch * n_blocks + bx;
            block_best[off] = sh_best[0];
            block_best_idx[off] = sh_idx[0];
            total_steps += sh_steps[0];
            total_exits += sh_exits[0];
            total_saved += sh_saved[0];
        }
        grid.sync();

        if (step + 1 < m && bx == 0) {
            long long reduce_best = -1;
            int reduce_idx = 0;
            const long long* best_base = block_best + (size_t)batch * n_blocks;
            const int* idx_base = block_best_idx + (size_t)batch * n_blocks;
            for (int b = tid; b < n_blocks; b += block_size) {
                long long v = best_base[b];
                int idx = idx_base[b];
                if (v > reduce_best || (v == reduce_best && idx < reduce_idx)) {
                    reduce_best = v;
                    reduce_idx = idx;
                }
            }
            sh_best[tid] = reduce_best;
            sh_idx[tid] = reduce_idx;
            __syncthreads();
            for (int stride = block_size / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    long long ov = sh_best[tid + stride];
                    int oi = sh_idx[tid + stride];
                    if (ov > sh_best[tid] || (ov == sh_best[tid] && oi < sh_idx[tid])) {
                        sh_best[tid] = ov;
                        sh_idx[tid] = oi;
                    }
                }
                __syncthreads();
            }
            if (tid == 0) out[(size_t)batch * m + step + 1] = sh_idx[0];
        }
        grid.sync();
    }

    if (tid == 0) {
        if (total_steps) atomicAdd(bit_steps, (unsigned long long)total_steps);
        if (total_exits) atomicAdd(early_exits, (unsigned long long)total_exits);
        if (total_saved) atomicAdd(saved_bits, (unsigned long long)total_saved);
    }
}

struct OctLeafHost {
    std::vector<int> idx;
    float mn[3], mx[3];
};

static void make_oct_leaf_cuda_host(
    const float* pts, const std::vector<int>& idx, std::vector<OctLeafHost>& leaves)
{
    OctLeafHost leaf;
    leaf.idx = idx;
    for (int d = 0; d < 3; d++) {
        leaf.mn[d] =  1e30f;
        leaf.mx[d] = -1e30f;
    }
    for (int id : idx) {
        const float* p = pts + id * 3;
        for (int d = 0; d < 3; d++) {
            leaf.mn[d] = std::min(leaf.mn[d], p[d]);
            leaf.mx[d] = std::max(leaf.mx[d], p[d]);
        }
    }
    leaves.push_back(std::move(leaf));
}

static void build_oct_leaves_cuda_host(
    const float* pts, const std::vector<int>& idx, int leaf_size, int max_depth,
    int depth, std::vector<OctLeafHost>& leaves)
{
    float mn[3] = {1e30f, 1e30f, 1e30f};
    float mx[3] = {-1e30f, -1e30f, -1e30f};
    for (int id : idx) {
        const float* p = pts + id * 3;
        for (int d = 0; d < 3; d++) {
            mn[d] = std::min(mn[d], p[d]);
            mx[d] = std::max(mx[d], p[d]);
        }
    }
    if ((int)idx.size() <= leaf_size || depth >= max_depth) {
        make_oct_leaf_cuda_host(pts, idx, leaves);
        return;
    }
    float c[3] = {0.5f * (mn[0] + mx[0]), 0.5f * (mn[1] + mx[1]), 0.5f * (mn[2] + mx[2])};
    std::vector<int> bins[8];
    for (int id : idx) {
        const float* p = pts + id * 3;
        int code = (p[0] >= c[0]) | ((p[1] >= c[1]) << 1) | ((p[2] >= c[2]) << 2);
        bins[code].push_back(id);
    }
    for (int code = 0; code < 8; code++) {
        if (bins[code].empty()) continue;
        if (bins[code].size() == idx.size()) {
            make_oct_leaf_cuda_host(pts, idx, leaves);
            return;
        }
    }
    for (int code = 0; code < 8; code++) {
        if (!bins[code].empty()) {
            build_oct_leaves_cuda_host(pts, bins[code], leaf_size, max_depth, depth + 1, leaves);
        }
    }
}

__global__ void octree_set_selected_kernel(float* dist, int selected) {
    if (threadIdx.x == 0 && blockIdx.x == 0) dist[selected] = -1.0f;
}

__global__ void octree_update_leaves_kernel(
    const float* __restrict__ pts,
    const int* __restrict__ leaf_indices,
    const int* __restrict__ leaf_offsets,
    const int* __restrict__ leaf_counts,
    const float* __restrict__ leaf_mn,
    const float* __restrict__ leaf_mx,
    float* dist,
    float* leaf_max,
    int* leaf_best_idx,
    int n_leaves,
    const int* __restrict__ current_ptr,
    unsigned long long* distance_evals,
    unsigned long long* pruned_leaves)
{
    int leaf = blockIdx.x;
    if (leaf >= n_leaves) return;
    int tid = threadIdx.x;
    int offset = leaf_offsets[leaf];
    int count = leaf_counts[leaf];
    if (count <= 0) {
        if (tid == 0) {
            leaf_max[leaf] = -1.0f;
            leaf_best_idx[leaf] = 0;
        }
        return;
    }
    int current = current_ptr[0];
    const float rx = pts[current * 3 + 0];
    const float ry = pts[current * 3 + 1];
    const float rz = pts[current * 3 + 2];

    extern __shared__ unsigned char raw[];
    float* sh_val = reinterpret_cast<float*>(raw);
    int* sh_idx = reinterpret_cast<int*>(sh_val + blockDim.x);
    float* sh_skip = reinterpret_cast<float*>(sh_idx + blockDim.x);

    if (tid == 0) {
        float ex = fmaxf(0.0f, fmaxf(leaf_mn[leaf*3+0] - rx, rx - leaf_mx[leaf*3+0]));
        float ey = fmaxf(0.0f, fmaxf(leaf_mn[leaf*3+1] - ry, ry - leaf_mx[leaf*3+1]));
        float ez = fmaxf(0.0f, fmaxf(leaf_mn[leaf*3+2] - rz, rz - leaf_mx[leaf*3+2]));
        *sh_skip = (ex*ex + ey*ey + ez*ez >= leaf_max[leaf]) ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (*sh_skip != 0.0f) {
        if (tid == 0) atomicAdd(pruned_leaves, 1ULL);
        return;
    }

    float local_max = 0.0f;
    int local_idx = leaf_indices[offset];
    for (int j = tid; j < count; j += blockDim.x) {
        int idx = leaf_indices[offset + j];
        float dm = dist[idx];
        if (dm >= 0.0f) {
            const float* p = pts + idx * 3;
            float dx = p[0] - rx;
            float dy = p[1] - ry;
            float dz = p[2] - rz;
            float d = dx*dx + dy*dy + dz*dz;
            if (d < dm) { dist[idx] = d; dm = d; }
        }
        float candidate = fmaxf(dm, 0.0f);
        if (candidate > local_max || (candidate == local_max && idx < local_idx)) {
            local_max = candidate;
            local_idx = idx;
        }
    }
    sh_val[tid] = local_max;
    sh_idx[tid] = local_idx;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sh_val[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_val[tid] || (ov == sh_val[tid] && oi < sh_idx[tid])) {
                sh_val[tid] = ov;
                sh_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        leaf_max[leaf] = sh_val[0];
        leaf_best_idx[leaf] = sh_idx[0];
        atomicAdd(distance_evals, (unsigned long long)count);
    }
}

__global__ void octree_code_from_bounds_kernel(
    const float* __restrict__ pts,
    uint32_t* __restrict__ codes,
    const float* __restrict__ bounds,
    int N,
    int depth)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int grid = 1 << depth;
    int max_q = grid - 1;
    int qx = (int)floorf((pts[i * 3 + 0] - bounds[0]) / bounds[3] * (float)grid);
    int qy = (int)floorf((pts[i * 3 + 1] - bounds[1]) / bounds[4] * (float)grid);
    int qz = (int)floorf((pts[i * 3 + 2] - bounds[2]) / bounds[5] * (float)grid);
    qx = max(0, min(max_q, qx));
    qy = max(0, min(max_q, qy));
    qz = max(0, min(max_q, qz));
    uint32_t code = 0;
    for (int bit = depth - 1; bit >= 0; bit--) {
        uint32_t child = ((uint32_t)((qx >> bit) & 1))
            | ((uint32_t)((qy >> bit) & 1) << 1)
            | ((uint32_t)((qz >> bit) & 1) << 2);
        code = (code << 3) | child;
    }
    codes[i] = code;
}

__global__ void octree_init_sparse_leaves_kernel(
    int* __restrict__ leaf_offsets,
    int* __restrict__ leaf_counts,
    float* __restrict__ leaf_mn,
    float* __restrict__ leaf_mx,
    float* __restrict__ leaf_max,
    int* __restrict__ leaf_best_idx,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    leaf_offsets[i] = i;
    leaf_counts[i] = 0;
    leaf_max[i] = -1.0f;
    leaf_best_idx[i] = 0;
    leaf_mn[i * 3 + 0] = leaf_mn[i * 3 + 1] = leaf_mn[i * 3 + 2] = 1e30f;
    leaf_mx[i * 3 + 0] = leaf_mx[i * 3 + 1] = leaf_mx[i * 3 + 2] = -1e30f;
}

__global__ void octree_build_sparse_leaves_kernel(
    const float* __restrict__ pts,
    const uint32_t* __restrict__ codes,
    const int* __restrict__ order,
    int* __restrict__ leaf_offsets,
    int* __restrict__ leaf_counts,
    float* __restrict__ leaf_mn,
    float* __restrict__ leaf_mx,
    float* __restrict__ leaf_max,
    int* __restrict__ leaf_best_idx,
    int N)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    if (r > 0 && codes[r] == codes[r - 1]) return;

    uint32_t code = codes[r];
    int end = r + 1;
    while (end < N && codes[end] == code) end++;

    float mnx = 1e30f, mny = 1e30f, mnz = 1e30f;
    float mxx = -1e30f, mxy = -1e30f, mxz = -1e30f;
    for (int j = r; j < end; j++) {
        int idx = order[j];
        float x = pts[idx * 3 + 0];
        float y = pts[idx * 3 + 1];
        float z = pts[idx * 3 + 2];
        mnx = fminf(mnx, x); mny = fminf(mny, y); mnz = fminf(mnz, z);
        mxx = fmaxf(mxx, x); mxy = fmaxf(mxy, y); mxz = fmaxf(mxz, z);
    }
    leaf_offsets[r] = r;
    leaf_counts[r] = end - r;
    leaf_mn[r * 3 + 0] = mnx; leaf_mn[r * 3 + 1] = mny; leaf_mn[r * 3 + 2] = mnz;
    leaf_mx[r * 3 + 0] = mxx; leaf_mx[r * 3 + 1] = mxy; leaf_mx[r * 3 + 2] = mxz;
    leaf_max[r] = 3.402823466e+38f;
    leaf_best_idx[r] = order[r];
}

__global__ void octree_count_codes_kernel(
    const uint32_t* __restrict__ codes,
    int* __restrict__ counts,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) atomicAdd(counts + (int)codes[i], 1);
}

__global__ void octree_scatter_indices_by_code_kernel(
    const uint32_t* __restrict__ codes,
    int* __restrict__ write_offsets,
    int* __restrict__ flat,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int code = (int)codes[i];
    int pos = atomicAdd(write_offsets + code, 1);
    flat[pos] = i;
}

__global__ void octree_build_code_indexed_bboxes_kernel(
    const float* __restrict__ pts,
    const int* __restrict__ flat,
    const int* __restrict__ offsets,
    const int* __restrict__ counts,
    float* __restrict__ leaf_mn,
    float* __restrict__ leaf_mx,
    float* __restrict__ leaf_max,
    int* __restrict__ leaf_best_idx,
    int n_leaves)
{
    int leaf = blockIdx.x;
    if (leaf >= n_leaves) return;
    int tid = threadIdx.x;
    int count = counts[leaf];
    int offset = offsets[leaf];
    extern __shared__ float raw_bbox[];
    float* mnx = raw_bbox;
    float* mny = mnx + blockDim.x;
    float* mnz = mny + blockDim.x;
    float* mxx = mnz + blockDim.x;
    float* mxy = mxx + blockDim.x;
    float* mxz = mxy + blockDim.x;
    float lx = 1e30f, ly = 1e30f, lz = 1e30f;
    float hx = -1e30f, hy = -1e30f, hz = -1e30f;
    for (int j = tid; j < count; j += blockDim.x) {
        int idx = flat[offset + j];
        float x = pts[idx * 3 + 0];
        float y = pts[idx * 3 + 1];
        float z = pts[idx * 3 + 2];
        lx = fminf(lx, x); ly = fminf(ly, y); lz = fminf(lz, z);
        hx = fmaxf(hx, x); hy = fmaxf(hy, y); hz = fmaxf(hz, z);
    }
    mnx[tid] = lx; mny[tid] = ly; mnz[tid] = lz;
    mxx[tid] = hx; mxy[tid] = hy; mxz[tid] = hz;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            mnx[tid] = fminf(mnx[tid], mnx[tid + stride]);
            mny[tid] = fminf(mny[tid], mny[tid + stride]);
            mnz[tid] = fminf(mnz[tid], mnz[tid + stride]);
            mxx[tid] = fmaxf(mxx[tid], mxx[tid + stride]);
            mxy[tid] = fmaxf(mxy[tid], mxy[tid + stride]);
            mxz[tid] = fmaxf(mxz[tid], mxz[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (count <= 0) {
            leaf_max[leaf] = -1.0f;
            leaf_best_idx[leaf] = 0;
            leaf_mn[leaf * 3 + 0] = leaf_mn[leaf * 3 + 1] = leaf_mn[leaf * 3 + 2] = 1e30f;
            leaf_mx[leaf * 3 + 0] = leaf_mx[leaf * 3 + 1] = leaf_mx[leaf * 3 + 2] = -1e30f;
        } else {
            leaf_mn[leaf * 3 + 0] = mnx[0];
            leaf_mn[leaf * 3 + 1] = mny[0];
            leaf_mn[leaf * 3 + 2] = mnz[0];
            leaf_mx[leaf * 3 + 0] = mxx[0];
            leaf_mx[leaf * 3 + 1] = mxy[0];
            leaf_mx[leaf * 3 + 2] = mxz[0];
            leaf_max[leaf] = 3.402823466e+38f;
            leaf_best_idx[leaf] = flat[offset];
        }
    }
}

__global__ void octree_leaf_argmax_kernel(
    float* dist,
    const int* __restrict__ leaf_indices,
    const int* __restrict__ leaf_offsets,
    const int* __restrict__ leaf_counts,
    float* leaf_max,
    int* leaf_best_idx,
    int n_leaves,
    int* out,
    int step,
    int* current_out)
{
    extern __shared__ unsigned char raw[];
    float* sh_val = reinterpret_cast<float*>(raw);
    int* sh_idx = reinterpret_cast<int*>(sh_val + blockDim.x);
    int tid = threadIdx.x;
    float best = -1.0f;
    int best_idx = 0;
    int best_leaf = 0;
    for (int i = tid; i < n_leaves; i += blockDim.x) {
        float v = leaf_max[i];
        int idx = leaf_best_idx[i];
        if (v > best || (v == best && idx < best_idx)) {
            best = v;
            best_idx = idx;
            best_leaf = i;
        }
    }
    sh_val[tid] = best;
    sh_idx[tid] = best_idx;
    int* sh_leaf = sh_idx + blockDim.x;
    sh_leaf[tid] = best_leaf;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sh_val[tid + stride];
            int oi = sh_idx[tid + stride];
            if (ov > sh_val[tid] || (ov == sh_val[tid] && oi < sh_idx[tid])) {
                sh_val[tid] = ov;
                sh_idx[tid] = oi;
                sh_leaf[tid] = sh_leaf[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        int next = sh_idx[0];
        int leaf = sh_leaf[0];
        out[step] = next;
        current_out[0] = next;
        dist[next] = -1.0f;

        int offset = leaf_offsets[leaf];
        int count = leaf_counts[leaf];
        float m = 0.0f;
        int mi = leaf_indices[offset];
        for (int j = 0; j < count; j++) {
            int idx = leaf_indices[offset + j];
            float v = dist[idx];
            if (v > m || (v == m && idx < mi)) {
                m = v;
                mi = idx;
            }
        }
        leaf_max[leaf] = m;
        leaf_best_idx[leaf] = mi;
    }
}

py::dict octree_fps_cuda_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples, int leaf_size, int max_depth, int start_idx)
{
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = (int)buf.shape[0];
    const float* h_pts = (const float*)buf.ptr;
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (leaf_size < 1)
        throw std::runtime_error("leaf_size must be >= 1");
    if (max_depth < 0)
        throw std::runtime_error("max_depth must be >= 0");

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<int> all(N);
    for (int i = 0; i < N; i++) all[i] = i;
    std::vector<OctLeafHost> leaves;
    leaves.reserve(std::max(1, N / std::max(1, leaf_size)));
    build_oct_leaves_cuda_host(h_pts, all, leaf_size, max_depth, 0, leaves);

    const int L = (int)leaves.size();
    std::vector<int> h_offsets(L), h_counts(L), h_flat;
    std::vector<float> h_mn(L * 3), h_mx(L * 3), h_leaf_max(L, 3.402823466e+38f);
    int off = 0;
    for (int l = 0; l < L; l++) {
        h_offsets[l] = off;
        h_counts[l] = (int)leaves[l].idx.size();
        h_flat.insert(h_flat.end(), leaves[l].idx.begin(), leaves[l].idx.end());
        off += h_counts[l];
        for (int d = 0; d < 3; d++) {
            h_mn[l*3+d] = leaves[l].mn[d];
            h_mx[l*3+d] = leaves[l].mx[d];
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    float *d_pts=nullptr, *d_dist=nullptr, *d_mn=nullptr, *d_mx=nullptr, *d_leaf_max=nullptr;
    int *d_flat=nullptr, *d_offsets=nullptr, *d_counts=nullptr, *d_out=nullptr, *d_current=nullptr;
    int *d_leaf_best_idx=nullptr;
    unsigned long long *d_distance_evals=nullptr, *d_pruned_leaves=nullptr;

    auto free_all = [&]() {
        cudaFree(d_pts); cudaFree(d_dist); cudaFree(d_mn); cudaFree(d_mx); cudaFree(d_leaf_max);
        cudaFree(d_flat); cudaFree(d_offsets); cudaFree(d_counts); cudaFree(d_out); cudaFree(d_current);
        cudaFree(d_leaf_best_idx);
        cudaFree(d_distance_evals); cudaFree(d_pruned_leaves);
    };

    try {
        CUDA_CHECK(cudaMalloc(&d_pts, (size_t)N * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dist, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mn, (size_t)L * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mx, (size_t)L * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_leaf_max, (size_t)L * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_leaf_best_idx, (size_t)L * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_flat, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_offsets, (size_t)L * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_counts, (size_t)L * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_current, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_distance_evals, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_pruned_leaves, sizeof(unsigned long long)));

        CUDA_CHECK(cudaMemcpy(d_pts, h_pts, (size_t)N * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mn, h_mn.data(), (size_t)L * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mx, h_mx.data(), (size_t)L * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_leaf_max, h_leaf_max.data(), (size_t)L * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_flat, h_flat.data(), (size_t)N * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offsets, h_offsets.data(), (size_t)L * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_counts, h_counts.data(), (size_t)L * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_distance_evals, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_pruned_leaves, 0, sizeof(unsigned long long)));

        std::vector<float> h_dist(N, 3.402823466e+38f);
        CUDA_CHECK(cudaMemcpy(d_dist, h_dist.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_current, &start_idx, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out, &start_idx, sizeof(int), cudaMemcpyHostToDevice));

        int block = 32;
        while (block < leaf_size && block < 256) block <<= 1;
        const int arg_block = 1024;
        size_t upd_smem = (size_t)block * sizeof(float) + (size_t)block * sizeof(int) + sizeof(float);
        size_t arg_smem = (size_t)arg_block * sizeof(float) + (size_t)2 * arg_block * sizeof(int);

        auto t2 = std::chrono::high_resolution_clock::now();
        octree_set_selected_kernel<<<1, 1>>>(d_dist, start_idx);
        for (int step = 0; step < n_samples; step++) {
            octree_update_leaves_kernel<<<L, block, upd_smem>>>(
                d_pts, d_flat, d_offsets, d_counts, d_mn, d_mx,
                d_dist, d_leaf_max, d_leaf_best_idx, L, d_current, d_distance_evals, d_pruned_leaves);
            if (step + 1 < n_samples) {
                octree_leaf_argmax_kernel<<<1, arg_block, arg_smem>>>(
                    d_dist, d_flat, d_offsets, d_counts, d_leaf_max, d_leaf_best_idx,
                    L, d_out, step + 1, d_current);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t3 = std::chrono::high_resolution_clock::now();

        std::vector<int> h_out(n_samples);
        unsigned long long h_distance_evals = 0, h_pruned_leaves = 0;
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)n_samples * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_distance_evals, d_distance_evals, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_pruned_leaves, d_pruned_leaves, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        free_all();

        auto out = py::array_t<int64_t>(n_samples);
        auto* ptr = (int64_t*)out.request().ptr;
        for (int i = 0; i < n_samples; i++) ptr[i] = (int64_t)h_out[i];
        int64_t full = (int64_t)N * (int64_t)n_samples;

        py::dict d;
        d["indices"] = out;
        d["distance_evals"] = (int64_t)h_distance_evals;
        d["full_distance_evals"] = full;
        d["visited_nodes"] = (int64_t)L * (int64_t)n_samples;
        d["pruned_nodes"] = (int64_t)h_pruned_leaves;
        d["leaf_updates"] = (int64_t)(L * n_samples) - (int64_t)h_pruned_leaves;
        d["prune_ratio"] = full > 0 ? (1.0 - (double)h_distance_evals / (double)full) : 0.0;
        d["preprocess_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        d["fps_ms"] = std::chrono::duration<double, std::milli>(t3 - t2).count();
        return d;
    } catch (...) { free_all(); throw; }
}

py::dict octree_fps_cuda_tensor(
    torch::Tensor pts,
    int n_samples, int leaf_size, int max_depth, int start_idx)
{
    if (!pts.is_cuda()) throw std::runtime_error("pts tensor must be CUDA");
    if (pts.scalar_type() != at::ScalarType::Float) throw std::runtime_error("pts tensor must be float32");
    if (pts.dim() != 2 || pts.size(1) != 3) throw std::runtime_error("pts tensor must have shape (N, 3)");
    auto q = pts.contiguous();
    const int N = (int)q.size(0);
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N) throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N) throw std::runtime_error("start_idx out of range");
    if (leaf_size < 1) throw std::runtime_error("leaf_size must be >= 1");
    if (max_depth < 0) throw std::runtime_error("max_depth must be >= 0");

    c10::cuda::CUDAGuard device_guard(q.device());
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<float> h_pts((size_t)N * 3);
    CUDA_CHECK(cudaMemcpy(h_pts.data(), q.data_ptr<float>(), (size_t)N * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<int> all(N);
    for (int i = 0; i < N; i++) all[i] = i;
    std::vector<OctLeafHost> leaves;
    leaves.reserve(std::max(1, N / std::max(1, leaf_size)));
    build_oct_leaves_cuda_host(h_pts.data(), all, leaf_size, max_depth, 0, leaves);

    const int L = (int)leaves.size();
    std::vector<int> h_offsets(L), h_counts(L), h_flat;
    std::vector<float> h_mn(L * 3), h_mx(L * 3), h_leaf_max(L, 3.402823466e+38f);
    int off = 0;
    for (int l = 0; l < L; l++) {
        h_offsets[l] = off;
        h_counts[l] = (int)leaves[l].idx.size();
        h_flat.insert(h_flat.end(), leaves[l].idx.begin(), leaves[l].idx.end());
        off += h_counts[l];
        for (int d = 0; d < 3; d++) {
            h_mn[l*3+d] = leaves[l].mn[d];
            h_mx[l*3+d] = leaves[l].mx[d];
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    float *d_dist=nullptr, *d_mn=nullptr, *d_mx=nullptr, *d_leaf_max=nullptr;
    int *d_flat=nullptr, *d_offsets=nullptr, *d_counts=nullptr, *d_out=nullptr, *d_current=nullptr;
    int *d_leaf_best_idx=nullptr;
    unsigned long long *d_distance_evals=nullptr, *d_pruned_leaves=nullptr;
    auto out_tensor = torch::empty({n_samples}, torch::TensorOptions().dtype(torch::kInt64).device(q.device()));

    auto free_all = [&]() {
        cudaFree(d_dist); cudaFree(d_mn); cudaFree(d_mx); cudaFree(d_leaf_max);
        cudaFree(d_flat); cudaFree(d_offsets); cudaFree(d_counts); cudaFree(d_out); cudaFree(d_current);
        cudaFree(d_leaf_best_idx);
        cudaFree(d_distance_evals); cudaFree(d_pruned_leaves);
    };

    try {
        CUDA_CHECK(cudaMalloc(&d_dist, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mn, (size_t)L * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mx, (size_t)L * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_leaf_max, (size_t)L * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_leaf_best_idx, (size_t)L * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_flat, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_offsets, (size_t)L * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_counts, (size_t)L * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_current, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_distance_evals, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_pruned_leaves, sizeof(unsigned long long)));

        CUDA_CHECK(cudaMemcpy(d_mn, h_mn.data(), (size_t)L * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mx, h_mx.data(), (size_t)L * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_leaf_max, h_leaf_max.data(), (size_t)L * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_flat, h_flat.data(), (size_t)N * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offsets, h_offsets.data(), (size_t)L * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_counts, h_counts.data(), (size_t)L * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_distance_evals, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_pruned_leaves, 0, sizeof(unsigned long long)));
        fill_float_kernel<<<(N + 255) / 256, 256>>>(d_dist, N, 3.402823466e+38f);
        CUDA_CHECK(cudaMemcpy(d_current, &start_idx, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out, &start_idx, sizeof(int), cudaMemcpyHostToDevice));

        int block = 32;
        while (block < leaf_size && block < 256) block <<= 1;
        const int arg_block = 1024;
        size_t upd_smem = (size_t)block * sizeof(float) + (size_t)block * sizeof(int) + sizeof(float);
        size_t arg_smem = (size_t)arg_block * sizeof(float) + (size_t)2 * arg_block * sizeof(int);

        auto t2 = std::chrono::high_resolution_clock::now();
        octree_set_selected_kernel<<<1, 1>>>(d_dist, start_idx);
        const float* d_pts = q.data_ptr<float>();
        for (int step = 0; step < n_samples; step++) {
            octree_update_leaves_kernel<<<L, block, upd_smem>>>(
                d_pts, d_flat, d_offsets, d_counts, d_mn, d_mx,
                d_dist, d_leaf_max, d_leaf_best_idx, L, d_current, d_distance_evals, d_pruned_leaves);
            if (step + 1 < n_samples) {
                octree_leaf_argmax_kernel<<<1, arg_block, arg_smem>>>(
                    d_dist, d_flat, d_offsets, d_counts, d_leaf_max, d_leaf_best_idx,
                    L, d_out, step + 1, d_current);
            }
        }
        int_to_int64_kernel<<<(n_samples + 255) / 256, 256>>>(d_out, out_tensor.data_ptr<int64_t>(), n_samples);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t3 = std::chrono::high_resolution_clock::now();

        unsigned long long h_distance_evals = 0, h_pruned_leaves = 0;
        CUDA_CHECK(cudaMemcpy(&h_distance_evals, d_distance_evals, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_pruned_leaves, d_pruned_leaves, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        free_all();

        int64_t full = (int64_t)N * (int64_t)n_samples;
        py::dict d;
        d["indices"] = out_tensor;
        d["distance_evals"] = (int64_t)h_distance_evals;
        d["full_distance_evals"] = full;
        d["visited_nodes"] = (int64_t)L * (int64_t)n_samples;
        d["pruned_nodes"] = (int64_t)h_pruned_leaves;
        d["leaf_updates"] = (int64_t)(L * n_samples) - (int64_t)h_pruned_leaves;
        d["prune_ratio"] = full > 0 ? (1.0 - (double)h_distance_evals / (double)full) : 0.0;
        d["preprocess_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        d["fps_ms"] = std::chrono::duration<double, std::milli>(t3 - t2).count();
        return d;
    } catch (...) { free_all(); throw; }
}

py::dict octree_fps_cuda_strict_tensor(
    torch::Tensor pts,
    int n_samples, int leaf_size, int max_depth, int start_idx)
{
    if (!pts.is_cuda()) throw std::runtime_error("pts tensor must be CUDA");
    if (pts.scalar_type() != at::ScalarType::Float) throw std::runtime_error("pts tensor must be float32");
    if (pts.dim() != 2 || pts.size(1) != 3) throw std::runtime_error("pts tensor must have shape (N, 3)");
    auto q = pts.contiguous();
    const int N = (int)q.size(0);
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N) throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N) throw std::runtime_error("start_idx out of range");
    if (leaf_size < 1) throw std::runtime_error("leaf_size must be >= 1");
    if (max_depth < 0) throw std::runtime_error("max_depth must be >= 0");

    c10::cuda::CUDAGuard device_guard(q.device());
    const int th = 256;
    const int bl = (N + th - 1) / th;
    int depth = 0;
    int target_leaves = (N + leaf_size - 1) / leaf_size;
    int capacity = 1;
    while (capacity < target_leaves && depth < max_depth && depth < 10) {
        depth++;
        capacity *= 8;
    }

    uint32_t* d_codes = nullptr;
    int* d_offsets = nullptr;
    int* d_counts = nullptr;
    int* d_write_offsets = nullptr;
    int* d_flat = nullptr;
    int* d_out = nullptr;
    int* d_current = nullptr;
    int* d_leaf_best_idx = nullptr;
    float* d_bounds = nullptr;
    float* d_bounds_partial = nullptr;
    float* d_dist = nullptr;
    float* d_mn = nullptr;
    float* d_mx = nullptr;
    float* d_leaf_max = nullptr;
    unsigned long long *d_distance_evals = nullptr, *d_pruned_leaves = nullptr;
    auto out_tensor = torch::empty({n_samples}, torch::TensorOptions().dtype(torch::kInt64).device(q.device()));

    auto free_all = [&]() {
        cudaFree(d_codes); cudaFree(d_offsets); cudaFree(d_counts); cudaFree(d_write_offsets); cudaFree(d_flat);
        cudaFree(d_out); cudaFree(d_current); cudaFree(d_leaf_best_idx);
        cudaFree(d_bounds); cudaFree(d_bounds_partial); cudaFree(d_dist);
        cudaFree(d_mn); cudaFree(d_mx); cudaFree(d_leaf_max);
        cudaFree(d_distance_evals); cudaFree(d_pruned_leaves);
    };

    try {
        CUDA_CHECK(cudaMalloc(&d_codes, (size_t)N * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_offsets, (size_t)capacity * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_counts, (size_t)capacity * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_write_offsets, (size_t)capacity * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_flat, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_current, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_leaf_best_idx, (size_t)capacity * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_bounds, 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bounds_partial, (size_t)bl * 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dist, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mn, (size_t)capacity * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mx, (size_t)capacity * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_leaf_max, (size_t)capacity * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_distance_evals, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_pruned_leaves, sizeof(unsigned long long)));

        const float* d_pts = q.data_ptr<float>();
        int bounds_smem = 6 * th * (int)sizeof(float);
        auto t0 = std::chrono::high_resolution_clock::now();
        bounds_partial_kernel<<<bl, th, bounds_smem>>>(d_pts, d_bounds_partial, N);
        bounds_finalize_kernel<<<1, th, bounds_smem>>>(d_bounds_partial, d_bounds, bl);
        octree_code_from_bounds_kernel<<<bl, th>>>(d_pts, d_codes, d_bounds, N, depth);
        CUDA_CHECK(cudaMemset(d_counts, 0, (size_t)capacity * sizeof(int)));
        octree_count_codes_kernel<<<bl, th>>>(d_codes, d_counts, N);
        {
            thrust::device_ptr<int> t_counts(d_counts);
            thrust::device_ptr<int> t_offsets(d_offsets);
            thrust::exclusive_scan(thrust::cuda::par, t_counts, t_counts + capacity, t_offsets);
        }
        CUDA_CHECK(cudaMemcpy(d_write_offsets, d_offsets, (size_t)capacity * sizeof(int), cudaMemcpyDeviceToDevice));
        octree_scatter_indices_by_code_kernel<<<bl, th>>>(d_codes, d_write_offsets, d_flat, N);
        int bbox_block = 256;
        size_t bbox_smem = 6 * (size_t)bbox_block * sizeof(float);
        octree_build_code_indexed_bboxes_kernel<<<capacity, bbox_block, bbox_smem>>>(
            d_pts, d_flat, d_offsets, d_counts, d_mn, d_mx, d_leaf_max, d_leaf_best_idx, capacity);
        auto t1 = std::chrono::high_resolution_clock::now();

        CUDA_CHECK(cudaMemset(d_distance_evals, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_pruned_leaves, 0, sizeof(unsigned long long)));
        fill_float_kernel<<<bl, th>>>(d_dist, N, 3.402823466e+38f);
        CUDA_CHECK(cudaMemcpy(d_current, &start_idx, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out, &start_idx, sizeof(int), cudaMemcpyHostToDevice));

        int block = 32;
        while (block < leaf_size && block < 256) block <<= 1;
        const int arg_block = 1024;
        size_t upd_smem = (size_t)block * sizeof(float) + (size_t)block * sizeof(int) + sizeof(float);
        size_t arg_smem = (size_t)arg_block * sizeof(float) + (size_t)2 * arg_block * sizeof(int);

        auto t2 = std::chrono::high_resolution_clock::now();
        octree_set_selected_kernel<<<1, 1>>>(d_dist, start_idx);
        for (int step = 0; step < n_samples; step++) {
            octree_update_leaves_kernel<<<capacity, block, upd_smem>>>(
                d_pts, d_flat, d_offsets, d_counts, d_mn, d_mx,
                d_dist, d_leaf_max, d_leaf_best_idx, capacity, d_current, d_distance_evals, d_pruned_leaves);
            if (step + 1 < n_samples) {
                octree_leaf_argmax_kernel<<<1, arg_block, arg_smem>>>(
                    d_dist, d_flat, d_offsets, d_counts, d_leaf_max, d_leaf_best_idx,
                    capacity, d_out, step + 1, d_current);
            }
        }
        int_to_int64_kernel<<<(n_samples + th - 1) / th, th>>>(d_out, out_tensor.data_ptr<int64_t>(), n_samples);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t3 = std::chrono::high_resolution_clock::now();

        unsigned long long h_distance_evals = 0, h_pruned_leaves = 0;
        CUDA_CHECK(cudaMemcpy(&h_distance_evals, d_distance_evals, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_pruned_leaves, d_pruned_leaves, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        free_all();

        int64_t full = (int64_t)N * (int64_t)n_samples;
        py::dict d;
        d["indices"] = out_tensor;
        d["distance_evals"] = (int64_t)h_distance_evals;
        d["full_distance_evals"] = full;
        d["visited_nodes"] = (int64_t)capacity * (int64_t)n_samples;
        d["pruned_nodes"] = (int64_t)h_pruned_leaves;
        d["leaf_updates"] = (int64_t)(capacity * n_samples) - (int64_t)h_pruned_leaves;
        d["prune_ratio"] = full > 0 ? (1.0 - (double)h_distance_evals / (double)full) : 0.0;
        d["preprocess_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        d["fps_ms"] = std::chrono::duration<double, std::milli>(t3 - t2).count();
        d["octree_depth"] = depth;
        d["kernel_mode"] = "strict_gpu_native_fixed_depth";
        return d;
    } catch (...) { free_all(); throw; }
}

struct BitExitFPSCUDAResult {
    std::vector<int64_t> indices;
    int64_t exact_evals = 0;
    int64_t bitexit_skips = 0;
    double preprocess_ms = 0.0;
    double fps_ms = 0.0;
};

struct VanillaFPSCUDAResult {
    std::vector<int64_t> indices;
    int64_t exact_evals = 0;
    double preprocess_ms = 0.0;
    double fps_ms = 0.0;
};

struct VanillaFPSCUDAExecResult {
    int64_t exact_evals = 0;
    double preprocess_ms = 0.0;
    double fps_ms = 0.0;
};

struct VanillaFPSBatchCUDAResult {
    std::vector<int> indices;
    int64_t exact_evals = 0;
    double preprocess_ms = 0.0;
    double fps_ms = 0.0;
};

struct VanillaFPSCUDAWorkspace {
    float* d_temp = nullptr;
    float* d_block_best = nullptr;
    int* d_out = nullptr;
    int* d_block_best_idx = nullptr;
    unsigned long long* d_exact = nullptr;
    int cap_n = 0;
    int cap_samples = 0;
    int cap_blocks = 0;

    ~VanillaFPSCUDAWorkspace() { release(); }
    void release() {
        cudaFree(d_temp); d_temp = nullptr;
        cudaFree(d_block_best); d_block_best = nullptr;
        cudaFree(d_out); d_out = nullptr;
        cudaFree(d_block_best_idx); d_block_best_idx = nullptr;
        cudaFree(d_exact); d_exact = nullptr;
        cap_n = cap_samples = cap_blocks = 0;
    }
    void ensure(int N, int n_samples) {
        int need_blocks = (N + 255) / 256;
        if (N > cap_n) {
            cudaFree(d_temp); d_temp = nullptr;
            CUDA_CHECK(cudaMalloc(&d_temp, (size_t)N * sizeof(float)));
            cap_n = N;
        }
        if (need_blocks > cap_blocks) {
            cudaFree(d_block_best); d_block_best = nullptr;
            cudaFree(d_block_best_idx); d_block_best_idx = nullptr;
            CUDA_CHECK(cudaMalloc(&d_block_best, (size_t)need_blocks * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_block_best_idx, (size_t)need_blocks * sizeof(int)));
            cap_blocks = need_blocks;
        }
        if (n_samples > cap_samples) {
            cudaFree(d_out); d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
            cap_samples = n_samples;
        }
        if (!d_exact) CUDA_CHECK(cudaMalloc(&d_exact, sizeof(unsigned long long)));
    }
};

template <typename T>
struct ScopedCudaPtr {
    T* ptr = nullptr;
    ~ScopedCudaPtr() {
        if (ptr) cudaFree(ptr);
    }
};

struct BitExitFPSCUDAWorkspace {
    float* d_pts = nullptr;
    int* d_q = nullptr;
    float* d_temp = nullptr;
    long long* d_threshold = nullptr;
    float* d_block_best = nullptr;
    int* d_out = nullptr;
    int* d_block_best_idx = nullptr;
    unsigned long long* d_exact = nullptr;
    unsigned long long* d_skip = nullptr;
    int cap_n = 0;
    int cap_samples = 0;
    int cap_blocks = 0;

    ~BitExitFPSCUDAWorkspace() { release(); }

    void release() {
        cudaFree(d_pts); d_pts = nullptr;
        cudaFree(d_q); d_q = nullptr;
        cudaFree(d_temp); d_temp = nullptr;
        cudaFree(d_threshold); d_threshold = nullptr;
        cudaFree(d_block_best); d_block_best = nullptr;
        cudaFree(d_out); d_out = nullptr;
        cudaFree(d_block_best_idx); d_block_best_idx = nullptr;
        cudaFree(d_exact); d_exact = nullptr;
        cudaFree(d_skip); d_skip = nullptr;
        cap_n = 0;
        cap_samples = 0;
        cap_blocks = 0;
    }

    void ensure(int N, int n_samples) {
        int need_blocks = (N + 255) / 256;
        if (N > cap_n) {
            cudaFree(d_pts); d_pts = nullptr;
            cudaFree(d_q); d_q = nullptr;
            cudaFree(d_temp); d_temp = nullptr;
            cudaFree(d_threshold); d_threshold = nullptr;
            CUDA_CHECK(cudaMalloc(&d_pts, (size_t)N * 3 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_q, (size_t)N * 3 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_temp, (size_t)N * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_threshold, (size_t)N * sizeof(long long)));
            cap_n = N;
        }
        if (need_blocks > cap_blocks) {
            cudaFree(d_block_best); d_block_best = nullptr;
            cudaFree(d_block_best_idx); d_block_best_idx = nullptr;
            CUDA_CHECK(cudaMalloc(&d_block_best, (size_t)need_blocks * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_block_best_idx, (size_t)need_blocks * sizeof(int)));
            cap_blocks = need_blocks;
        }
        if (n_samples > cap_samples) {
            cudaFree(d_out); d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
            cap_samples = n_samples;
        }
        if (!d_exact) CUDA_CHECK(cudaMalloc(&d_exact, sizeof(unsigned long long)));
        if (!d_skip) CUDA_CHECK(cudaMalloc(&d_skip, sizeof(unsigned long long)));
    }
};

struct BitExitV2QFPSCudaWorkspace {
    int* d_temp32 = nullptr;
    long long* d_temp64 = nullptr;
    long long* d_packed64 = nullptr;
    int* d_block_best32 = nullptr;
    long long* d_block_best64 = nullptr;
    int* d_out = nullptr;
    int* d_block_best_idx = nullptr;
    unsigned long long* d_exact = nullptr;
    unsigned long long* d_skip = nullptr;
    int cap_n32 = 0;
    int cap_n64 = 0;
    int cap_packed = 0;
    int cap_blocks32 = 0;
    int cap_blocks64 = 0;
    int cap_blocks_idx = 0;
    int cap_samples = 0;

    ~BitExitV2QFPSCudaWorkspace() { release(); }

    void release() {
        cudaFree(d_temp32); d_temp32 = nullptr;
        cudaFree(d_temp64); d_temp64 = nullptr;
        cudaFree(d_packed64); d_packed64 = nullptr;
        cudaFree(d_block_best32); d_block_best32 = nullptr;
        cudaFree(d_block_best64); d_block_best64 = nullptr;
        cudaFree(d_out); d_out = nullptr;
        cudaFree(d_block_best_idx); d_block_best_idx = nullptr;
        cudaFree(d_exact); d_exact = nullptr;
        cudaFree(d_skip); d_skip = nullptr;
        cap_n32 = cap_n64 = cap_packed = 0;
        cap_blocks32 = cap_blocks64 = cap_blocks_idx = 0;
        cap_samples = 0;
    }

    void ensure(int N, int n_samples, bool need_int32, bool need_packed64) {
        const int need_blocks = (N + 255) / 256;
        if (need_int32 && N > cap_n32) {
            cudaFree(d_temp32); d_temp32 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_temp32, (size_t)N * sizeof(int)));
            cap_n32 = N;
        }
        if (!need_int32 && N > cap_n64) {
            cudaFree(d_temp64); d_temp64 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_temp64, (size_t)N * sizeof(long long)));
            cap_n64 = N;
        }
        if (need_packed64 && N > cap_packed) {
            cudaFree(d_packed64); d_packed64 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_packed64, (size_t)N * sizeof(long long)));
            cap_packed = N;
        }
        if (need_int32 && need_blocks > cap_blocks32) {
            cudaFree(d_block_best32); d_block_best32 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_block_best32, (size_t)need_blocks * sizeof(int)));
            cap_blocks32 = need_blocks;
        }
        if (!need_int32 && need_blocks > cap_blocks64) {
            cudaFree(d_block_best64); d_block_best64 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_block_best64, (size_t)need_blocks * sizeof(long long)));
            cap_blocks64 = need_blocks;
        }
        if (need_blocks > cap_blocks_idx) {
            cudaFree(d_block_best_idx); d_block_best_idx = nullptr;
            CUDA_CHECK(cudaMalloc(&d_block_best_idx, (size_t)need_blocks * sizeof(int)));
            cap_blocks_idx = need_blocks;
        }
        if (n_samples > cap_samples) {
            cudaFree(d_out); d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
            cap_samples = n_samples;
        }
        if (!d_exact) CUDA_CHECK(cudaMalloc(&d_exact, sizeof(unsigned long long)));
        if (!d_skip) CUDA_CHECK(cudaMalloc(&d_skip, sizeof(unsigned long long)));
    }
};

static BitExitFPSCUDAResult bitexit_fps_cuda_impl_raw(
    const float* h_pts,
    int N,
    int n_samples,
    int bits,
    int start_idx,
    BitExitFPSCUDAWorkspace* workspace);

static BitExitFPSCUDAResult bitexit_fps_cuda_impl_raw(
    const float* h_pts,
    int N,
    int n_samples,
    int bits,
    int start_idx)
{
    BitExitFPSCUDAWorkspace workspace;
    return bitexit_fps_cuda_impl_raw(h_pts, N, n_samples, bits, start_idx, &workspace);
}

static BitExitFPSCUDAResult bitexit_fps_cuda_impl_raw(
    const float* h_pts,
    int N,
    int n_samples,
    int bits,
    int start_idx,
    BitExitFPSCUDAWorkspace* workspace)
{
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bits < 1 || bits > 20)
        throw std::runtime_error("bits must be in [1, 20] for bitexit_FPS");

    auto t0 = std::chrono::high_resolution_clock::now();
    float lo[3] = {h_pts[0], h_pts[1], h_pts[2]};
    float hi[3] = {h_pts[0], h_pts[1], h_pts[2]};
    for (int i = 1; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            float v = h_pts[i * 3 + d];
            lo[d] = std::min(lo[d], v);
            hi[d] = std::max(hi[d], v);
        }
    }
    int grid = (1 << bits) - 1;
    float span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
    span = std::max(span, 1e-9f);
    float scale = span / (float)grid;
    float inv_scale = 1.0f / scale;
    std::vector<int> h_q(N * 3);
    for (int i = 0; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            int q = (int)std::lrint((h_pts[i * 3 + d] - lo[d]) * inv_scale);
            h_q[i * 3 + d] = std::max(0, std::min(grid, q));
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    try {
        const int block = 256;
        const int n_blocks = (N + block - 1) / block;
        const float bound_scale_sq = scale * scale * 0.99f;
        workspace->ensure(N, n_samples);
        CUDA_CHECK(cudaMemcpy(workspace->d_pts, h_pts, (size_t)N * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(workspace->d_q, h_q.data(), (size_t)N * 3 * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<float> h_temp(N, std::numeric_limits<float>::infinity());
        std::vector<long long> h_threshold(N, 9223372036854775807LL);
        CUDA_CHECK(cudaMemcpy(workspace->d_temp, h_temp.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(workspace->d_threshold, h_threshold.data(), (size_t)N * sizeof(long long), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(workspace->d_out, &start_idx, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(workspace->d_exact, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(workspace->d_skip, 0, sizeof(unsigned long long)));

        auto t2 = std::chrono::high_resolution_clock::now();
        if (N < 16384) {
            bitexit_fps_kernel<1024><<<1, 1024>>>(
                N, n_samples, workspace->d_pts, workspace->d_q, bound_scale_sq, start_idx,
                workspace->d_temp, workspace->d_threshold, workspace->d_out, workspace->d_exact, workspace->d_skip);
        } else {
            for (int step = 0; step < n_samples; step++) {
                bitexit_update_blocks_kernel<256><<<n_blocks, block>>>(
                    N, workspace->d_pts, workspace->d_q, bound_scale_sq, workspace->d_out, step, workspace->d_temp, workspace->d_threshold,
                    workspace->d_block_best, workspace->d_block_best_idx, workspace->d_exact, workspace->d_skip);
                if (step + 1 < n_samples) {
                    bitexit_argmax_blocks_kernel<1024><<<1, 1024>>>(
                        workspace->d_block_best, workspace->d_block_best_idx, n_blocks, workspace->d_out, step + 1);
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t3 = std::chrono::high_resolution_clock::now();

        std::vector<int> h_out(n_samples);
        unsigned long long h_exact = 0, h_skip = 0;
        CUDA_CHECK(cudaMemcpy(h_out.data(), workspace->d_out, (size_t)n_samples * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_exact, workspace->d_exact, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_skip, workspace->d_skip, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

        BitExitFPSCUDAResult result;
        result.indices.resize(n_samples);
        for (int i = 0; i < n_samples; i++) result.indices[i] = (int64_t)h_out[i];
        result.exact_evals = (int64_t)h_exact;
        result.bitexit_skips = (int64_t)h_skip;
        result.preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        result.fps_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        return result;
    } catch (...) { throw; }
}

static VanillaFPSCUDAExecResult vanilla_fps_cuda_exec_device_raw(
    const float* d_pts,
    int N,
    int n_samples,
    int start_idx,
    VanillaFPSCUDAWorkspace* workspace)
{
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");

    try {
        const int block = 256;
        const int n_blocks = (N + block - 1) / block;
        workspace->ensure(N, n_samples);
        fill_float_kernel<<<n_blocks, block>>>(workspace->d_temp, N, std::numeric_limits<float>::infinity());
        CUDA_CHECK(cudaMemcpy(workspace->d_out, &start_idx, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(workspace->d_exact, 0, sizeof(unsigned long long)));

        auto t0 = std::chrono::high_resolution_clock::now();
        const bool use_single_block_persistent =
            (N <= 1024) || (N <= 16384 && n_samples <= 512);
        if (use_single_block_persistent) {
            vanilla_fps_kernel<1024><<<1, 1024>>>(
                N, n_samples, d_pts, start_idx, workspace->d_temp, workspace->d_out, workspace->d_exact);
        } else {
            for (int step = 0; step < n_samples; step++) {
                vanilla_update_blocks_kernel<256><<<n_blocks, block>>>(
                    N, d_pts, workspace->d_out, step, workspace->d_temp,
                    workspace->d_block_best, workspace->d_block_best_idx, workspace->d_exact);
                if (step + 1 < n_samples) {
                    vanilla_argmax_blocks_kernel<1024><<<1, 1024>>>(
                        workspace->d_block_best, workspace->d_block_best_idx, n_blocks, workspace->d_out, step + 1);
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();

        unsigned long long h_exact = 0;
        CUDA_CHECK(cudaMemcpy(&h_exact, workspace->d_exact, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

        VanillaFPSCUDAExecResult result;
        result.exact_evals = (int64_t)h_exact;
        result.preprocess_ms = 0.0;
        result.fps_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return result;
    } catch (...) { throw; }
}

static VanillaFPSCUDAResult vanilla_fps_cuda_impl_device_raw(
    const float* d_pts,
    int N,
    int n_samples,
    int start_idx,
    VanillaFPSCUDAWorkspace* workspace)
{
    VanillaFPSCUDAExecResult exec_result =
        vanilla_fps_cuda_exec_device_raw(d_pts, N, n_samples, start_idx, workspace);
    std::vector<int> h_out(n_samples);
    CUDA_CHECK(cudaMemcpy(h_out.data(), workspace->d_out, (size_t)n_samples * sizeof(int), cudaMemcpyDeviceToHost));

    VanillaFPSCUDAResult result;
    result.indices.resize(n_samples);
    for (int i = 0; i < n_samples; i++) result.indices[i] = (int64_t)h_out[i];
    result.exact_evals = exec_result.exact_evals;
    result.preprocess_ms = exec_result.preprocess_ms;
    result.fps_ms = exec_result.fps_ms;
    return result;
}

static VanillaFPSBatchCUDAResult vanilla_fps_cuda_batch_impl_raw(
    const float* h_pts,
    int B,
    int N,
    int n_samples,
    int start_idx)
{
    if (B <= 0) throw std::runtime_error("batch size must be positive");
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");

    float* d_pts = nullptr;
    float* d_temp = nullptr;
    float* d_block_best = nullptr;
    int* d_out = nullptr;
    int* d_block_best_idx = nullptr;
    unsigned long long* d_exact = nullptr;
    auto free_all = [&]() {
        cudaFree(d_pts); d_pts = nullptr;
        cudaFree(d_temp); d_temp = nullptr;
        cudaFree(d_block_best); d_block_best = nullptr;
        cudaFree(d_out); d_out = nullptr;
        cudaFree(d_block_best_idx); d_block_best_idx = nullptr;
        cudaFree(d_exact); d_exact = nullptr;
    };

    try {
        const int block = 256;
        const int n_blocks = (N + block - 1) / block;
        CUDA_CHECK(cudaMalloc(&d_pts, (size_t)B * N * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_temp, (size_t)B * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_block_best, (size_t)B * n_blocks * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_block_best_idx, (size_t)B * n_blocks * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)B * n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_exact, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemcpy(d_pts, h_pts, (size_t)B * N * 3 * sizeof(float), cudaMemcpyHostToDevice));
        fill_float_kernel<<<(B * N + block - 1) / block, block>>>(d_temp, B * N, std::numeric_limits<float>::infinity());
        std::vector<int> h_out_init((size_t)B * n_samples, 0);
        for (int b = 0; b < B; b++) h_out_init[(size_t)b * n_samples] = start_idx;
        CUDA_CHECK(cudaMemcpy(d_out, h_out_init.data(), (size_t)B * n_samples * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_exact, 0, sizeof(unsigned long long)));

        auto t0 = std::chrono::high_resolution_clock::now();
        dim3 update_grid(n_blocks, B);
        for (int step = 0; step < n_samples; step++) {
            vanilla_update_blocks_batch_kernel<256><<<update_grid, block>>>(
                N, n_samples, d_pts, d_out, step, d_temp, d_block_best, d_block_best_idx, d_exact);
            if (step + 1 < n_samples) {
                vanilla_argmax_blocks_batch_kernel<1024><<<B, 1024>>>(
                    d_block_best, d_block_best_idx, n_blocks, n_samples, d_out, step + 1);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();

        VanillaFPSBatchCUDAResult result;
        result.indices.resize((size_t)B * n_samples);
        unsigned long long h_exact = 0;
        CUDA_CHECK(cudaMemcpy(result.indices.data(), d_out, (size_t)B * n_samples * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_exact, d_exact, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        result.exact_evals = (int64_t)h_exact;
        result.preprocess_ms = 0.0;
        result.fps_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        free_all();
        return result;
    } catch (...) {
        free_all();
        throw;
    }
}

struct PNNPUHFPSCudaResult {
    std::vector<int64_t> indices;
    int coarse_calls = 0;
    int local_calls = 0;
    double coarse_preprocess_ms = 0.0;
    double coarse_fps_ms = 0.0;
    double local_preprocess_ms = 0.0;
    double local_fps_ms = 0.0;
    double partition_ms = 0.0;
    double reorder_ms = 0.0;
    double total_ms = 0.0;
};

__global__ void flashfps_mark_selected_kernel(
    const int* __restrict__ leaf_idx,
    int leaf_k,
    unsigned char* __restrict__ selected_mask,
    int prefix_size)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= leaf_k) return;
    const int idx = leaf_idx[i];
    if (idx >= 0 && idx < prefix_size) selected_mask[idx] = 1;
}

__global__ void flashfps_compose_indices_kernel(
    const unsigned char* __restrict__ selected_mask,
    const int* __restrict__ leaf_idx,
    int leaf_k,
    int prefix_size,
    int total_points,
    int target_k,
    int64_t* __restrict__ out)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    int cursor = 0;
    for (int i = 0; i < leaf_k && cursor < target_k; ++i) {
        out[cursor++] = static_cast<int64_t>(leaf_idx[i]);
    }
    for (int i = 0; i < prefix_size && cursor < target_k; ++i) {
        if (!selected_mask[i]) out[cursor++] = static_cast<int64_t>(i);
    }
    for (int i = prefix_size; i < total_points && cursor < target_k; ++i) {
        out[cursor++] = static_cast<int64_t>(i);
    }
}

__global__ void pnnpu_make_block_ids_and_sparse_kernel(
    const float* __restrict__ pts,
    const float* __restrict__ bounds,
    int* __restrict__ block_id,
    int* __restrict__ block_count,
    float* __restrict__ sparse_pts,
    int N,
    int sparse_factor,
    int bx,
    int by,
    int bz)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    auto clamp_coord = [](float v, float lo, float span, int grid) -> int {
        int q = static_cast<int>(floorf((v - lo) / span * static_cast<float>(grid)));
        if (q < 0) q = 0;
        if (q >= grid) q = grid - 1;
        return q;
    };

    const int ix = clamp_coord(pts[i * 3 + 0], bounds[0], bounds[3], bx);
    const int iy = clamp_coord(pts[i * 3 + 1], bounds[1], bounds[4], by);
    const int iz = clamp_coord(pts[i * 3 + 2], bounds[2], bounds[5], bz);
    const int bid = ix * (by * bz) + iy * bz + iz;
    block_id[i] = bid;
    atomicAdd(block_count + bid, 1);

    if (i % sparse_factor == 0) {
        const int si = i / sparse_factor;
        sparse_pts[si * 3 + 0] = pts[i * 3 + 0];
        sparse_pts[si * 3 + 1] = pts[i * 3 + 1];
        sparse_pts[si * 3 + 2] = pts[i * 3 + 2];
    }
}

__global__ void pnnpu_quota_from_coarse_kernel(
    const int* __restrict__ coarse_local_idx,
    const int* __restrict__ block_id,
    int* __restrict__ quota,
    int coarse_npoint,
    int sparse_factor)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= coarse_npoint) return;
    const int global_idx = coarse_local_idx[i] * sparse_factor;
    const int bid = block_id[global_idx];
    atomicAdd(quota + bid, sparse_factor);
}

__global__ void pnnpu_gather_sorted_points_kernel(
    const float* __restrict__ pts,
    const int* __restrict__ sorted_order,
    float* __restrict__ sorted_pts,
    int N)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= N) return;
    const int orig = sorted_order[r];
    sorted_pts[r * 3 + 0] = pts[orig * 3 + 0];
    sorted_pts[r * 3 + 1] = pts[orig * 3 + 1];
    sorted_pts[r * 3 + 2] = pts[orig * 3 + 2];
}

__global__ void pnnpu_write_single_index_kernel(
    const int* __restrict__ sorted_order,
    int block_start,
    int64_t* __restrict__ out,
    int out_offset)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[out_offset] = static_cast<int64_t>(sorted_order[block_start]);
    }
}

__global__ void pnnpu_write_local_selected_kernel(
    const int* __restrict__ local_out,
    const int* __restrict__ sorted_order,
    int block_start,
    int nb,
    int64_t* __restrict__ out,
    int out_offset)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb) return;
    out[out_offset + i] = static_cast<int64_t>(sorted_order[block_start + local_out[i]]);
}

__global__ void pnnpu_pack_group_points_kernel(
    const float* __restrict__ sorted_pts,
    const int* __restrict__ group_starts,
    int B,
    int count,
    float* __restrict__ batch_pts)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * count;
    if (i >= total) return;
    const int b = i / count;
    const int local = i - b * count;
    const int src = group_starts[b] + local;
    batch_pts[i * 3 + 0] = sorted_pts[src * 3 + 0];
    batch_pts[i * 3 + 1] = sorted_pts[src * 3 + 1];
    batch_pts[i * 3 + 2] = sorted_pts[src * 3 + 2];
}

__global__ void pnnpu_write_group_selected_kernel(
    const int* __restrict__ local_out,
    const int* __restrict__ sorted_order,
    const int* __restrict__ group_starts,
    const int* __restrict__ group_out_offsets,
    int B,
    int nb,
    int64_t* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * nb;
    if (i >= total) return;
    const int b = i / nb;
    const int j = i - b * nb;
    const int local = local_out[b * nb + j];
    out[group_out_offsets[b] + j] =
        static_cast<int64_t>(sorted_order[group_starts[b] + local]);
}

__global__ void fractal_write_sample1_group_kernel(
    const int64_t* __restrict__ packed_indices,
    const int64_t* __restrict__ orig_leaf_offsets,
    const int64_t* __restrict__ leaf_restore_order,
    int64_t sorted_leaf_start,
    int64_t point_offset,
    int64_t leaf_size,
    int64_t leaf_count,
    int64_t* __restrict__ out)
{
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= leaf_count) return;
    const int64_t orig_leaf = leaf_restore_order[sorted_leaf_start + b];
    out[orig_leaf_offsets[orig_leaf]] = packed_indices[point_offset + b * leaf_size];
}

__global__ void fractal_write_group_selected_kernel(
    const int* __restrict__ local_out,
    const int64_t* __restrict__ packed_indices,
    const int64_t* __restrict__ orig_leaf_offsets,
    const int64_t* __restrict__ leaf_restore_order,
    int64_t sorted_leaf_start,
    int64_t point_offset,
    int leaf_size,
    int sample_num,
    int leaf_count,
    int64_t* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = leaf_count * sample_num;
    if (i >= total) return;
    const int b = i / sample_num;
    const int j = i - b * sample_num;
    const int local = local_out[b * sample_num + j];
    const int64_t orig_leaf = leaf_restore_order[sorted_leaf_start + b];
    out[orig_leaf_offsets[orig_leaf] + j] =
        packed_indices[point_offset + static_cast<int64_t>(b) * leaf_size + local];
}

torch::Tensor flashfps_cuda_tensor(
    torch::Tensor pts,
    int n_samples,
    double prune_ratio)
{
    if (!pts.is_cuda())
        throw std::runtime_error("pts tensor must be CUDA");
    if (pts.scalar_type() != at::ScalarType::Float)
        throw std::runtime_error("pts tensor must be float32");
    if (pts.dim() != 2 || pts.size(1) != 3)
        throw std::runtime_error("pts tensor must have shape (N, 3)");
    const int N = static_cast<int>(pts.size(0));
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (prune_ratio < 0.0 || prune_ratio > 1.0)
        throw std::runtime_error("prune_ratio must be within [0, 1]");

    c10::cuda::CUDAGuard device_guard(pts.device());
    auto pts_c = pts.contiguous();
    auto out_tensor = torch::empty(
        {n_samples},
        torch::TensorOptions().dtype(torch::kInt64).device(pts.device()));

    const double keep_ratio = 1.0 - prune_ratio;
    const int prefix_size = std::max(0, std::min(N, static_cast<int>(static_cast<double>(N) * keep_ratio)));
    const int sample_rate = std::max(1, N / n_samples);
    const int leaf_k = std::max(0, std::min(prefix_size, static_cast<int>(static_cast<double>(prefix_size) / sample_rate)));
    const int actual_k = N / sample_rate;
    const int target_k = std::min(n_samples, actual_k);
    if (target_k != n_samples)
        throw std::runtime_error("FlashFPS target_k unexpectedly differs from n_samples");

    VanillaFPSCUDAWorkspace leaf_workspace;
    const int block = 256;
    unsigned char* d_selected = nullptr;
    auto free_all = [&]() {
        cudaFree(d_selected); d_selected = nullptr;
    };

    try {
        CUDA_CHECK(cudaMalloc(&d_selected, static_cast<size_t>(std::max(prefix_size, 1)) * sizeof(unsigned char)));
        CUDA_CHECK(cudaMemset(d_selected, 0, static_cast<size_t>(std::max(prefix_size, 1)) * sizeof(unsigned char)));

        if (leaf_k > 0) {
            vanilla_fps_cuda_exec_device_raw(
                pts_c.data_ptr<float>(),
                prefix_size,
                leaf_k,
                0,
                &leaf_workspace);
            flashfps_mark_selected_kernel<<<(leaf_k + block - 1) / block, block>>>(
                leaf_workspace.d_out,
                leaf_k,
                d_selected,
                prefix_size);
            CUDA_CHECK(cudaGetLastError());
        }

        flashfps_compose_indices_kernel<<<1, 1>>>(
            d_selected,
            leaf_workspace.d_out,
            leaf_k,
            prefix_size,
            N,
            target_k,
            out_tensor.data_ptr<int64_t>());
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        free_all();
        return out_tensor;
    } catch (...) {
        free_all();
        throw;
    }
}

torch::Tensor pnnpu_hfps_cuda_tensor(
    torch::Tensor pts,
    int n_samples,
    std::tuple<int, int, int> grid_size,
    int sparse_factor,
    int start_idx)
{
    if (!pts.is_cuda())
        throw std::runtime_error("pts tensor must be CUDA");
    if (pts.scalar_type() != at::ScalarType::Float)
        throw std::runtime_error("pts tensor must be float32");
    if (pts.dim() != 2 || pts.size(1) != 3)
        throw std::runtime_error("pts tensor must have shape (N, 3)");
    const int N = static_cast<int>(pts.size(0));
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 0 || n_samples > N)
        throw std::runtime_error("n_samples out of range [0, N]");
    if (sparse_factor <= 0)
        throw std::runtime_error("sparse_factor must be positive");
    if (N % sparse_factor != 0)
        throw std::runtime_error("Strict PNNPU-HFPS expects N divisible by sparse_factor");
    if (n_samples % sparse_factor != 0)
        throw std::runtime_error("Strict PNNPU-HFPS expects n_samples divisible by sparse_factor");

    const int bx = std::get<0>(grid_size);
    const int by = std::get<1>(grid_size);
    const int bz = std::get<2>(grid_size);
    if (bx <= 0 || by <= 0 || bz <= 0)
        throw std::runtime_error("grid_size entries must be positive");
    const int num_blocks = bx * by * bz;
    if (num_blocks <= 0)
        throw std::runtime_error("invalid grid_size");
    const int sparse_N = N / sparse_factor;
    const int coarse_npoint = n_samples / sparse_factor;
    if (coarse_npoint > sparse_N)
        throw std::runtime_error("coarse n_samples out of range");
    if (start_idx < 0 || start_idx >= sparse_N)
        throw std::runtime_error("start_idx out of range for sparse cloud");

    c10::cuda::CUDAGuard device_guard(pts.device());
    auto pts_c = pts.contiguous();
    auto out_tensor = torch::empty(
        {n_samples},
        torch::TensorOptions().dtype(torch::kInt64).device(pts.device()));
    if (n_samples == 0) return out_tensor;

    const int block = 256;
    const int n_blocks = (N + block - 1) / block;
    const int bounds_smem = 6 * block * static_cast<int>(sizeof(float));

    float* d_bounds_partial = nullptr;
    float* d_bounds = nullptr;
    int* d_block_id = nullptr;
    int* d_block_count = nullptr;
    int* d_quota = nullptr;
    float* d_sparse_pts = nullptr;
    int* d_sort_keys = nullptr;
    int* d_order = nullptr;
    float* d_sorted_pts = nullptr;

    auto free_all = [&]() {
        cudaFree(d_bounds_partial); d_bounds_partial = nullptr;
        cudaFree(d_bounds); d_bounds = nullptr;
        cudaFree(d_block_id); d_block_id = nullptr;
        cudaFree(d_block_count); d_block_count = nullptr;
        cudaFree(d_quota); d_quota = nullptr;
        cudaFree(d_sparse_pts); d_sparse_pts = nullptr;
        cudaFree(d_sort_keys); d_sort_keys = nullptr;
        cudaFree(d_order); d_order = nullptr;
        cudaFree(d_sorted_pts); d_sorted_pts = nullptr;
    };

    try {
        CUDA_CHECK(cudaMalloc(&d_bounds_partial, static_cast<size_t>(n_blocks) * 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bounds, 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_block_id, static_cast<size_t>(N) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_block_count, static_cast<size_t>(num_blocks) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_quota, static_cast<size_t>(num_blocks) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sparse_pts, static_cast<size_t>(sparse_N) * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sort_keys, static_cast<size_t>(N) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_order, static_cast<size_t>(N) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_pts, static_cast<size_t>(N) * 3 * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_block_count, 0, static_cast<size_t>(num_blocks) * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_quota, 0, static_cast<size_t>(num_blocks) * sizeof(int)));

        bounds_partial_kernel<<<n_blocks, block, bounds_smem>>>(pts_c.data_ptr<float>(), d_bounds_partial, N);
        bounds_finalize_kernel<<<1, block, bounds_smem>>>(d_bounds_partial, d_bounds, n_blocks);
        pnnpu_make_block_ids_and_sparse_kernel<<<n_blocks, block>>>(
            pts_c.data_ptr<float>(),
            d_bounds,
            d_block_id,
            d_block_count,
            d_sparse_pts,
            N,
            sparse_factor,
            bx,
            by,
            bz);
        CUDA_CHECK(cudaGetLastError());

        VanillaFPSCUDAWorkspace coarse_workspace;
        if (coarse_npoint > 0) {
            vanilla_fps_cuda_exec_device_raw(
                d_sparse_pts,
                sparse_N,
                coarse_npoint,
                start_idx,
                &coarse_workspace);
            pnnpu_quota_from_coarse_kernel<<<(coarse_npoint + block - 1) / block, block>>>(
                coarse_workspace.d_out,
                d_block_id,
                d_quota,
                coarse_npoint,
                sparse_factor);
            CUDA_CHECK(cudaGetLastError());
        }

        thrust::device_ptr<int> t_keys(d_sort_keys);
        thrust::device_ptr<int> t_order(d_order);
        CUDA_CHECK(cudaMemcpy(d_sort_keys, d_block_id, static_cast<size_t>(N) * sizeof(int), cudaMemcpyDeviceToDevice));
        thrust::sequence(thrust::cuda::par, t_order, t_order + N);
        thrust::sort_by_key(thrust::cuda::par, t_keys, t_keys + N, t_order);
        pnnpu_gather_sorted_points_kernel<<<n_blocks, block>>>(
            pts_c.data_ptr<float>(),
            d_order,
            d_sorted_pts,
            N);
        CUDA_CHECK(cudaGetLastError());

        std::vector<int> h_count(static_cast<size_t>(num_blocks));
        std::vector<int> h_quota(static_cast<size_t>(num_blocks));
        CUDA_CHECK(cudaMemcpy(h_count.data(), d_block_count, static_cast<size_t>(num_blocks) * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_quota.data(), d_quota, static_cast<size_t>(num_blocks) * sizeof(int), cudaMemcpyDeviceToHost));

        std::vector<int> h_block_start(static_cast<size_t>(num_blocks));
        std::vector<int> h_out_offset(static_cast<size_t>(num_blocks), 0);
        std::map<std::pair<int, int>, std::vector<int>> local_groups;
        int out_offset = 0;
        int block_start = 0;
        for (int b = 0; b < num_blocks; ++b) {
            const int count = h_count[static_cast<size_t>(b)];
            const int nb = h_quota[static_cast<size_t>(b)];
            if (nb < 0 || nb > count)
                throw std::runtime_error("Strict PNNPU-HFPS quota exceeds block capacity");
            h_block_start[static_cast<size_t>(b)] = block_start;
            h_out_offset[static_cast<size_t>(b)] = out_offset;
            if (nb > 0) {
                if (nb == 1) {
                    pnnpu_write_single_index_kernel<<<1, 1>>>(
                        d_order,
                        block_start,
                        out_tensor.data_ptr<int64_t>(),
                        out_offset);
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    local_groups[{count, nb}].push_back(b);
                }
                out_offset += nb;
            }
            block_start += count;
        }
        if (out_offset != n_samples)
            throw std::runtime_error("Internal PNNPU-HFPS selection count mismatch");

        int* d_group_starts = nullptr;
        int* d_group_out_offsets = nullptr;
        CUDA_CHECK(cudaMalloc(&d_group_starts, static_cast<size_t>(num_blocks) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_group_out_offsets, static_cast<size_t>(num_blocks) * sizeof(int)));
        auto free_group_meta = [&]() {
            cudaFree(d_group_starts); d_group_starts = nullptr;
            cudaFree(d_group_out_offsets); d_group_out_offsets = nullptr;
        };

        for (const auto& item : local_groups) {
            const int count = item.first.first;
            const int nb = item.first.second;
            const auto& blocks_in_group = item.second;
            const int B = static_cast<int>(blocks_in_group.size());
            if (B <= 0) continue;

            std::vector<int> h_group_starts(static_cast<size_t>(B));
            std::vector<int> h_group_offsets(static_cast<size_t>(B));
            for (int i = 0; i < B; ++i) {
                const int b = blocks_in_group[static_cast<size_t>(i)];
                h_group_starts[static_cast<size_t>(i)] = h_block_start[static_cast<size_t>(b)];
                h_group_offsets[static_cast<size_t>(i)] = h_out_offset[static_cast<size_t>(b)];
            }
            CUDA_CHECK(cudaMemcpy(d_group_starts, h_group_starts.data(), static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_group_out_offsets, h_group_offsets.data(), static_cast<size_t>(B) * sizeof(int), cudaMemcpyHostToDevice));

            float* d_batch_pts = nullptr;
            float* d_temp = nullptr;
            float* d_block_best = nullptr;
            int* d_batch_out = nullptr;
            int* d_block_best_idx = nullptr;
            unsigned long long* d_exact = nullptr;
            auto free_batch = [&]() {
                cudaFree(d_batch_pts); d_batch_pts = nullptr;
                cudaFree(d_temp); d_temp = nullptr;
                cudaFree(d_block_best); d_block_best = nullptr;
                cudaFree(d_batch_out); d_batch_out = nullptr;
                cudaFree(d_block_best_idx); d_block_best_idx = nullptr;
                cudaFree(d_exact); d_exact = nullptr;
            };

            try {
                const int local_blocks = (count + block - 1) / block;
                CUDA_CHECK(cudaMalloc(&d_batch_pts, static_cast<size_t>(B) * count * 3 * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_temp, static_cast<size_t>(B) * count * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_block_best, static_cast<size_t>(B) * local_blocks * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_block_best_idx, static_cast<size_t>(B) * local_blocks * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_batch_out, static_cast<size_t>(B) * nb * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_exact, sizeof(unsigned long long)));
                pnnpu_pack_group_points_kernel<<<(B * count + block - 1) / block, block>>>(
                    d_sorted_pts,
                    d_group_starts,
                    B,
                    count,
                    d_batch_pts);
                fill_float_kernel<<<(B * count + block - 1) / block, block>>>(
                    d_temp,
                    B * count,
                    std::numeric_limits<float>::infinity());
                CUDA_CHECK(cudaMemset(d_batch_out, 0, static_cast<size_t>(B) * nb * sizeof(int)));
                CUDA_CHECK(cudaMemset(d_exact, 0, sizeof(unsigned long long)));
                CUDA_CHECK(cudaGetLastError());

                if (count <= 16384 && nb <= 512) {
                    vanilla_fps_persistent_batch_kernel<1024><<<B, 1024>>>(
                        count,
                        nb,
                        d_batch_pts,
                        d_temp,
                        d_batch_out,
                        d_exact);
                } else {
                    dim3 update_grid(local_blocks, B);
                    for (int step = 0; step < nb; ++step) {
                        vanilla_update_blocks_batch_kernel<256><<<update_grid, block>>>(
                            count,
                            nb,
                            d_batch_pts,
                            d_batch_out,
                            step,
                            d_temp,
                            d_block_best,
                            d_block_best_idx,
                            d_exact);
                        if (step + 1 < nb) {
                            vanilla_argmax_blocks_batch_kernel<1024><<<B, 1024>>>(
                                d_block_best,
                                d_block_best_idx,
                                local_blocks,
                                nb,
                                d_batch_out,
                                step + 1);
                        }
                    }
                }
                pnnpu_write_group_selected_kernel<<<(B * nb + block - 1) / block, block>>>(
                    d_batch_out,
                    d_order,
                    d_group_starts,
                    d_group_out_offsets,
                    B,
                    nb,
                    out_tensor.data_ptr<int64_t>());
                CUDA_CHECK(cudaGetLastError());
                free_batch();
            } catch (...) {
                free_batch();
                free_group_meta();
                throw;
            }
        }
        free_group_meta();

        CUDA_CHECK(cudaDeviceSynchronize());
        free_all();
        return out_tensor;
    } catch (...) {
        free_all();
        throw;
    }
}

torch::Tensor fractal_solve_compact_cuda_tensor(
    torch::Tensor packed_points,
    torch::Tensor packed_indices,
    torch::Tensor leaf_offsets,
    torch::Tensor leaf_sizes,
    torch::Tensor leaf_samples,
    torch::Tensor group_offsets,
    torch::Tensor group_counts,
    torch::Tensor group_leaf_sizes,
    torch::Tensor group_leaf_samples,
    torch::Tensor leaf_restore_order)
{
    if (!packed_points.is_cuda() || !packed_indices.is_cuda())
        throw std::runtime_error("Fractal compact tensors must be CUDA tensors");
    if (packed_points.scalar_type() != at::ScalarType::Float)
        throw std::runtime_error("packed_points must be float32");
    if (packed_indices.scalar_type() != at::ScalarType::Long)
        throw std::runtime_error("packed_indices must be int64");
    if (packed_points.dim() != 2 || packed_points.size(1) != 3)
        throw std::runtime_error("packed_points must have shape (N, 3)");

    auto require_long_cuda_1d = [](const torch::Tensor& t, const char* name) {
        if (!t.is_cuda() || t.scalar_type() != at::ScalarType::Long || t.dim() != 1) {
            throw std::runtime_error(std::string(name) + " must be a CUDA int64 vector");
        }
    };
    require_long_cuda_1d(leaf_offsets, "leaf_offsets");
    require_long_cuda_1d(leaf_sizes, "leaf_sizes");
    require_long_cuda_1d(leaf_samples, "leaf_samples");
    require_long_cuda_1d(group_offsets, "group_offsets");
    require_long_cuda_1d(group_counts, "group_counts");
    require_long_cuda_1d(group_leaf_sizes, "group_leaf_sizes");
    require_long_cuda_1d(group_leaf_samples, "group_leaf_samples");
    require_long_cuda_1d(leaf_restore_order, "leaf_restore_order");

    const int64_t n_leaves = leaf_offsets.size(0);
    if (leaf_sizes.size(0) != n_leaves || leaf_samples.size(0) != n_leaves || leaf_restore_order.size(0) != n_leaves)
        throw std::runtime_error("leaf metadata lengths must match");
    const int64_t n_groups = group_offsets.size(0);
    if (group_counts.size(0) != n_groups || group_leaf_sizes.size(0) != n_groups || group_leaf_samples.size(0) != n_groups)
        throw std::runtime_error("group metadata lengths must match");

    c10::cuda::CUDAGuard device_guard(packed_points.device());
    auto pts_c = packed_points.contiguous();
    auto idx_c = packed_indices.contiguous();
    auto leaf_samples_c = leaf_samples.contiguous();
    auto group_offsets_c = group_offsets.contiguous();
    auto group_counts_c = group_counts.contiguous();
    auto group_leaf_sizes_c = group_leaf_sizes.contiguous();
    auto group_leaf_samples_c = group_leaf_samples.contiguous();
    auto leaf_restore_c = leaf_restore_order.contiguous();

    std::vector<int64_t> h_leaf_samples(static_cast<size_t>(n_leaves));
    std::vector<int64_t> h_leaf_restore(static_cast<size_t>(n_leaves));
    std::vector<int64_t> h_group_offsets(static_cast<size_t>(n_groups));
    std::vector<int64_t> h_group_counts(static_cast<size_t>(n_groups));
    std::vector<int64_t> h_group_leaf_sizes(static_cast<size_t>(n_groups));
    std::vector<int64_t> h_group_leaf_samples(static_cast<size_t>(n_groups));
    if (n_leaves > 0) {
        CUDA_CHECK(cudaMemcpy(h_leaf_samples.data(), leaf_samples_c.data_ptr<int64_t>(), static_cast<size_t>(n_leaves) * sizeof(int64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_leaf_restore.data(), leaf_restore_c.data_ptr<int64_t>(), static_cast<size_t>(n_leaves) * sizeof(int64_t), cudaMemcpyDeviceToHost));
    }
    if (n_groups > 0) {
        CUDA_CHECK(cudaMemcpy(h_group_offsets.data(), group_offsets_c.data_ptr<int64_t>(), static_cast<size_t>(n_groups) * sizeof(int64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_group_counts.data(), group_counts_c.data_ptr<int64_t>(), static_cast<size_t>(n_groups) * sizeof(int64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_group_leaf_sizes.data(), group_leaf_sizes_c.data_ptr<int64_t>(), static_cast<size_t>(n_groups) * sizeof(int64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_group_leaf_samples.data(), group_leaf_samples_c.data_ptr<int64_t>(), static_cast<size_t>(n_groups) * sizeof(int64_t), cudaMemcpyDeviceToHost));
    }

    std::vector<int64_t> h_orig_leaf_samples(static_cast<size_t>(n_leaves), 0);
    for (int64_t sorted_leaf = 0; sorted_leaf < n_leaves; ++sorted_leaf) {
        const int64_t orig_leaf = h_leaf_restore[static_cast<size_t>(sorted_leaf)];
        if (orig_leaf < 0 || orig_leaf >= n_leaves)
            throw std::runtime_error("leaf_restore_order contains out-of-range leaf id");
        h_orig_leaf_samples[static_cast<size_t>(orig_leaf)] = h_leaf_samples[static_cast<size_t>(sorted_leaf)];
    }
    std::vector<int64_t> h_orig_offsets(static_cast<size_t>(n_leaves), 0);
    int64_t total_samples = 0;
    for (int64_t i = 0; i < n_leaves; ++i) {
        h_orig_offsets[static_cast<size_t>(i)] = total_samples;
        total_samples += h_orig_leaf_samples[static_cast<size_t>(i)];
    }

    auto out = torch::empty({total_samples}, torch::TensorOptions().dtype(torch::kInt64).device(packed_points.device()));
    if (total_samples == 0) return out;

    int64_t* d_orig_offsets = nullptr;
    auto free_all = [&]() {
        cudaFree(d_orig_offsets); d_orig_offsets = nullptr;
    };

    try {
        CUDA_CHECK(cudaMalloc(&d_orig_offsets, static_cast<size_t>(std::max<int64_t>(n_leaves, 1)) * sizeof(int64_t)));
        if (n_leaves > 0) {
            CUDA_CHECK(cudaMemcpy(d_orig_offsets, h_orig_offsets.data(), static_cast<size_t>(n_leaves) * sizeof(int64_t), cudaMemcpyHostToDevice));
        }

        const int block = 256;
        int64_t sorted_leaf_start = 0;
        for (int64_t g = 0; g < n_groups; ++g) {
            const int64_t point_offset = h_group_offsets[static_cast<size_t>(g)];
            const int64_t leaf_count_i64 = h_group_counts[static_cast<size_t>(g)];
            const int64_t leaf_size_i64 = h_group_leaf_sizes[static_cast<size_t>(g)];
            const int64_t sample_i64 = h_group_leaf_samples[static_cast<size_t>(g)];
            if (leaf_count_i64 <= 0) {
                continue;
            }
            if (leaf_size_i64 <= 0 || sample_i64 <= 0 || sample_i64 > leaf_size_i64)
                throw std::runtime_error("invalid Fractal group metadata");

            if (sample_i64 == 1) {
                fractal_write_sample1_group_kernel<<<(leaf_count_i64 + block - 1) / block, block>>>(
                    idx_c.data_ptr<int64_t>(),
                    d_orig_offsets,
                    leaf_restore_c.data_ptr<int64_t>(),
                    sorted_leaf_start,
                    point_offset,
                    leaf_size_i64,
                    leaf_count_i64,
                    out.data_ptr<int64_t>());
                CUDA_CHECK(cudaGetLastError());
                sorted_leaf_start += leaf_count_i64;
                continue;
            }

            const int leaf_count = static_cast<int>(leaf_count_i64);
            const int leaf_size = static_cast<int>(leaf_size_i64);
            const int sample_num = static_cast<int>(sample_i64);
            float* d_temp = nullptr;
            float* d_block_best = nullptr;
            int* d_batch_out = nullptr;
            int* d_block_best_idx = nullptr;
            unsigned long long* d_exact = nullptr;
            auto free_group = [&]() {
                cudaFree(d_temp); d_temp = nullptr;
                cudaFree(d_block_best); d_block_best = nullptr;
                cudaFree(d_batch_out); d_batch_out = nullptr;
                cudaFree(d_block_best_idx); d_block_best_idx = nullptr;
                cudaFree(d_exact); d_exact = nullptr;
            };

            try {
                const int local_blocks = (leaf_size + block - 1) / block;
                CUDA_CHECK(cudaMalloc(&d_temp, static_cast<size_t>(leaf_count) * leaf_size * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_block_best, static_cast<size_t>(leaf_count) * local_blocks * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_block_best_idx, static_cast<size_t>(leaf_count) * local_blocks * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_batch_out, static_cast<size_t>(leaf_count) * sample_num * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_exact, sizeof(unsigned long long)));
                fill_float_kernel<<<(leaf_count * leaf_size + block - 1) / block, block>>>(
                    d_temp,
                    leaf_count * leaf_size,
                    std::numeric_limits<float>::infinity());
                CUDA_CHECK(cudaMemset(d_batch_out, 0, static_cast<size_t>(leaf_count) * sample_num * sizeof(int)));
                CUDA_CHECK(cudaMemset(d_exact, 0, sizeof(unsigned long long)));
                CUDA_CHECK(cudaGetLastError());

                const float* group_points = pts_c.data_ptr<float>() + point_offset * 3;
                if (leaf_size <= 16384 && sample_num <= 512) {
                    vanilla_fps_persistent_batch_kernel<1024><<<leaf_count, 1024>>>(
                        leaf_size,
                        sample_num,
                        group_points,
                        d_temp,
                        d_batch_out,
                        d_exact);
                } else {
                    dim3 update_grid(local_blocks, leaf_count);
                    for (int step = 0; step < sample_num; ++step) {
                        vanilla_update_blocks_batch_kernel<256><<<update_grid, block>>>(
                            leaf_size,
                            sample_num,
                            group_points,
                            d_batch_out,
                            step,
                            d_temp,
                            d_block_best,
                            d_block_best_idx,
                            d_exact);
                        if (step + 1 < sample_num) {
                            vanilla_argmax_blocks_batch_kernel<1024><<<leaf_count, 1024>>>(
                                d_block_best,
                                d_block_best_idx,
                                local_blocks,
                                sample_num,
                                d_batch_out,
                                step + 1);
                        }
                    }
                }
                fractal_write_group_selected_kernel<<<(leaf_count * sample_num + block - 1) / block, block>>>(
                    d_batch_out,
                    idx_c.data_ptr<int64_t>(),
                    d_orig_offsets,
                    leaf_restore_c.data_ptr<int64_t>(),
                    sorted_leaf_start,
                    point_offset,
                    leaf_size,
                    sample_num,
                    leaf_count,
                    out.data_ptr<int64_t>());
                CUDA_CHECK(cudaGetLastError());
                free_group();
            } catch (...) {
                free_group();
                throw;
            }
            sorted_leaf_start += leaf_count_i64;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        free_all();
        return out;
    } catch (...) {
        free_all();
        throw;
    }
}

py::dict bitexit_fps_cuda_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    int bits,
    int start_idx)
{
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = (int)buf.shape[0];
    const float* h_pts = (const float*)buf.ptr;
    BitExitFPSCUDAResult result = bitexit_fps_cuda_impl_raw(h_pts, N, n_samples, bits, start_idx);

    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = (int64_t*)out.request().ptr;
    for (int i = 0; i < n_samples; i++) ptr[i] = result.indices[i];
    int64_t full = (int64_t)N * (int64_t)n_samples;

    py::dict d;
    d["indices"] = out;
    d["distance_evals"] = result.exact_evals;
    d["full_distance_evals"] = full;
    d["bitexit_skips"] = result.bitexit_skips;
    d["skip_ratio"] = full > 0 ? (double)result.bitexit_skips / (double)full : 0.0;
    d["preprocess_ms"] = result.preprocess_ms;
    d["fps_ms"] = result.fps_ms;
    d["bits"] = bits;
    return d;
}

py::dict bitexit_fps_cuda_tensor(
    torch::Tensor pts,
    int n_samples,
    int bits,
    int start_idx)
{
    if (!pts.is_cuda())
        throw std::runtime_error("pts tensor must be CUDA");
    if (pts.scalar_type() != at::ScalarType::Float)
        throw std::runtime_error("pts tensor must be float32");
    if (pts.dim() != 2 || pts.size(1) != 3)
        throw std::runtime_error("pts tensor must have shape (N, 3)");
    auto qpts_tensor = pts.contiguous();
    const int N = (int)qpts_tensor.size(0);
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bits < 1 || bits > 20)
        throw std::runtime_error("bits must be in [1, 20] for bitexit_FPS");

    c10::cuda::CUDAGuard device_guard(qpts_tensor.device());
    BitExitFPSCUDAWorkspace workspace;
    const int block = 256;
    const int n_blocks = (N + block - 1) / block;
    const int bounds_smem = 6 * block * (int)sizeof(float);
    float* d_bounds = nullptr;
    float* d_bounds_partial = nullptr;
    float* d_bound_scale_sq = nullptr;
    auto out_tensor = torch::empty(
        {n_samples},
        torch::TensorOptions().dtype(torch::kInt64).device(qpts_tensor.device()));

    auto free_all = [&]() {
        cudaFree(d_bounds); d_bounds = nullptr;
        cudaFree(d_bounds_partial); d_bounds_partial = nullptr;
        cudaFree(d_bound_scale_sq); d_bound_scale_sq = nullptr;
    };

    try {
        workspace.ensure(N, n_samples);
        CUDA_CHECK(cudaMalloc(&d_bounds, 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bounds_partial, (size_t)n_blocks * 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bound_scale_sq, sizeof(float)));

        const float* d_pts = qpts_tensor.data_ptr<float>();
        bounds_partial_kernel<<<n_blocks, block, bounds_smem>>>(d_pts, d_bounds_partial, N);
        bounds_finalize_kernel<<<1, block, bounds_smem>>>(d_bounds_partial, d_bounds, n_blocks);
        quantize_iso_from_bounds_kernel<<<n_blocks, block>>>(
            d_pts, workspace.d_q, d_bounds, d_bound_scale_sq, N, bits);
        fill_float_kernel<<<n_blocks, block>>>(workspace.d_temp, N, std::numeric_limits<float>::infinity());
        fill_long_long_kernel<<<n_blocks, block>>>(workspace.d_threshold, N, 9223372036854775807LL);
        CUDA_CHECK(cudaMemcpy(workspace.d_out, &start_idx, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(workspace.d_exact, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(workspace.d_skip, 0, sizeof(unsigned long long)));

        float h_bound_scale_sq = 0.0f;
        CUDA_CHECK(cudaMemcpy(&h_bound_scale_sq, d_bound_scale_sq, sizeof(float), cudaMemcpyDeviceToHost));

        auto t0 = std::chrono::high_resolution_clock::now();
        if (N < 16384) {
            bitexit_fps_kernel<1024><<<1, 1024>>>(
                N, n_samples, d_pts, workspace.d_q, h_bound_scale_sq, start_idx,
                workspace.d_temp, workspace.d_threshold, workspace.d_out, workspace.d_exact, workspace.d_skip);
        } else {
            for (int step = 0; step < n_samples; step++) {
                bitexit_update_blocks_kernel<256><<<n_blocks, block>>>(
                    N, d_pts, workspace.d_q, h_bound_scale_sq, workspace.d_out, step,
                    workspace.d_temp, workspace.d_threshold,
                    workspace.d_block_best, workspace.d_block_best_idx,
                    workspace.d_exact, workspace.d_skip);
                if (step + 1 < n_samples) {
                    bitexit_argmax_blocks_kernel<1024><<<1, 1024>>>(
                        workspace.d_block_best, workspace.d_block_best_idx, n_blocks, workspace.d_out, step + 1);
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();

        unsigned long long h_exact = 0, h_skip = 0;
        CUDA_CHECK(cudaMemcpy(&h_exact, workspace.d_exact, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_skip, workspace.d_skip, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        int_to_int64_kernel<<<(n_samples + block - 1) / block, block>>>(
            workspace.d_out, out_tensor.data_ptr<int64_t>(), n_samples);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        int64_t full = (int64_t)N * (int64_t)n_samples;
        py::dict d;
        d["indices"] = out_tensor;
        d["distance_evals"] = (int64_t)h_exact;
        d["full_distance_evals"] = full;
        d["bitexit_skips"] = (int64_t)h_skip;
        d["skip_ratio"] = full > 0 ? (double)h_skip / (double)full : 0.0;
        d["preprocess_ms"] = 0.0;
        d["fps_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        d["bits"] = bits;
        free_all();
        return d;
    } catch (...) {
        free_all();
        throw;
    }
}

py::dict bitexit_v2_fps_cuda_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    int bits,
    int start_idx)
{
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = (int)buf.shape[0];
    const float* h_pts = (const float*)buf.ptr;
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bits < 1 || bits > 20)
        throw std::runtime_error("bits must be in [1, 20] for bitexit_v2_FPS");

    auto t0 = std::chrono::high_resolution_clock::now();
    float lo[3] = {h_pts[0], h_pts[1], h_pts[2]};
    float hi[3] = {h_pts[0], h_pts[1], h_pts[2]};
    for (int i = 1; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            float v = h_pts[i * 3 + d];
            lo[d] = std::min(lo[d], v);
            hi[d] = std::max(hi[d], v);
        }
    }
    int grid = (1 << bits) - 1;
    float span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
    span = std::max(span, 1e-9f);
    float inv_scale = (float)grid / span;
    std::vector<int> h_q((size_t)N * 3);
    for (int i = 0; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            int q = (int)std::lrint((h_pts[i * 3 + d] - lo[d]) * inv_scale);
            h_q[i * 3 + d] = std::max(0, std::min(grid, q));
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    int* d_q = nullptr;
    long long* d_temp64 = nullptr;
    long long* d_block_best64 = nullptr;
    int* d_temp32 = nullptr;
    int* d_block_best32 = nullptr;
    int* d_out = nullptr;
    int* d_block_best_idx = nullptr;
    unsigned long long* d_exact = nullptr;
    unsigned long long* d_skip = nullptr;
    auto free_all = [&]() {
        cudaFree(d_q); d_q = nullptr;
        cudaFree(d_temp64); d_temp64 = nullptr;
        cudaFree(d_block_best64); d_block_best64 = nullptr;
        cudaFree(d_temp32); d_temp32 = nullptr;
        cudaFree(d_block_best32); d_block_best32 = nullptr;
        cudaFree(d_out); d_out = nullptr;
        cudaFree(d_block_best_idx); d_block_best_idx = nullptr;
        cudaFree(d_exact); d_exact = nullptr;
        cudaFree(d_skip); d_skip = nullptr;
    };

    try {
        const int block = 256;
        const int n_blocks = (N + block - 1) / block;
        const bool use_int32 = bits <= 14;
        const bool use_int32_persistent = use_int32 && N <= 4096;
        CUDA_CHECK(cudaMalloc(&d_q, (size_t)N * 3 * sizeof(int)));
        if (use_int32) {
            CUDA_CHECK(cudaMalloc(&d_temp32, (size_t)N * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_block_best32, (size_t)n_blocks * sizeof(int)));
        } else {
            CUDA_CHECK(cudaMalloc(&d_temp64, (size_t)N * sizeof(long long)));
            CUDA_CHECK(cudaMalloc(&d_block_best64, (size_t)n_blocks * sizeof(long long)));
        }
        CUDA_CHECK(cudaMalloc(&d_block_best_idx, (size_t)n_blocks * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_exact, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_skip, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), (size_t)N * 3 * sizeof(int), cudaMemcpyHostToDevice));
        if (use_int32) {
            fill_int_kernel<<<n_blocks, block>>>(d_temp32, N, 2147483647);
        } else {
            std::vector<long long> h_temp((size_t)N, 0x1fffffffffffffffLL);
            CUDA_CHECK(cudaMemcpy(d_temp64, h_temp.data(), (size_t)N * sizeof(long long), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_out, &start_idx, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_exact, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_skip, 0, sizeof(unsigned long long)));

        auto t2 = std::chrono::high_resolution_clock::now();
        if (use_int32_persistent) {
            launch_bitexit_v2_persistent_int_kernel(
                N, n_samples, d_q, start_idx, d_temp32, d_out, d_exact, d_skip);
        } else {
            for (int step = 0; step < n_samples; step++) {
                if (use_int32) {
                    bitexit_v2_update_blocks_int_kernel<256><<<n_blocks, block>>>(
                        N, d_q, d_out, step, d_temp32, d_block_best32, d_block_best_idx, d_exact, d_skip);
                } else {
                    bitexit_v2_update_blocks_kernel<256><<<n_blocks, block>>>(
                        N, d_q, d_out, step, d_temp64, d_block_best64, d_block_best_idx, d_exact, d_skip);
                }
                if (step + 1 < n_samples) {
                    if (use_int32) {
                        bitnn_argmax_blocks_int_kernel<1024><<<1, 1024>>>(
                            d_block_best32, d_block_best_idx, n_blocks, d_out, step + 1);
                    } else {
                        bitnn_argmax_blocks_kernel<1024><<<1, 1024>>>(
                            d_block_best64, d_block_best_idx, n_blocks, d_out, step + 1);
                    }
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t3 = std::chrono::high_resolution_clock::now();

        std::vector<int> h_out(n_samples);
        unsigned long long h_exact = 0, h_skip = 0;
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)n_samples * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_exact, d_exact, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_skip, d_skip, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        free_all();

        auto out = py::array_t<int64_t>(n_samples);
        auto* ptr = (int64_t*)out.request().ptr;
        for (int i = 0; i < n_samples; i++) ptr[i] = (int64_t)h_out[i];
        int64_t full = (int64_t)N * (int64_t)n_samples;
        py::dict d;
        d["indices"] = out;
        d["distance_evals"] = (int64_t)h_exact;
        d["full_distance_evals"] = full;
        d["bitexit_skips"] = (int64_t)h_skip;
        d["skip_ratio"] = full > 0 ? (double)h_skip / (double)full : 0.0;
        d["preprocess_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        d["fps_ms"] = std::chrono::duration<double, std::milli>(t3 - t2).count();
        d["bits"] = bits;
        return d;
    } catch (...) {
        free_all();
        throw;
    }
}

static py::dict bitexit_v2_qfps_cuda_core(
    const int* d_q,
    int N,
    int n_samples,
    int start_idx,
    int max_q,
    double preprocess_ms,
    bool return_tensor = false)
{
    try {
        static BitExitV2QFPSCudaWorkspace workspace;
        const int block = 256;
        const int n_blocks = (N + block - 1) / block;
        int effective_bits = 1;
        while (((1 << effective_bits) - 1) < max_q && effective_bits < 30) effective_bits++;
        const bool use_int32 = max_q <= ((1 << 14) - 1);
        const bool use_int32_persistent = use_int32 && N <= 4096;
        const bool use_packed64 = !use_int32 && effective_bits <= 20;
        const bool use_packed64_persistent = use_packed64 && N <= 4096;
        workspace.ensure(N, n_samples, use_int32, use_packed64);
        if (use_int32) {
            fill_int_kernel<<<n_blocks, block>>>(workspace.d_temp32, N, 2147483647);
        } else {
            fill_long_long_kernel<<<n_blocks, block>>>(workspace.d_temp64, N, 0x1fffffffffffffffLL);
            if (use_packed64) {
                pack_qpts64_kernel<<<n_blocks, block>>>(d_q, N, effective_bits, workspace.d_packed64);
            }
        }
        CUDA_CHECK(cudaMemcpy(workspace.d_out, &start_idx, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(workspace.d_exact, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(workspace.d_skip, 0, sizeof(unsigned long long)));

        auto t0 = std::chrono::high_resolution_clock::now();
        if (use_int32_persistent) {
            launch_bitexit_v2_persistent_int_kernel(
                N, n_samples, d_q, start_idx, workspace.d_temp32, workspace.d_out, workspace.d_exact, workspace.d_skip);
        } else if (use_packed64_persistent) {
            launch_bitexit_v2_persistent_packed64_kernel(
                N, n_samples, effective_bits, workspace.d_packed64, start_idx, workspace.d_temp64, workspace.d_out, workspace.d_exact, workspace.d_skip);
        } else {
            for (int step = 0; step < n_samples; step++) {
                if (use_int32) {
                    bitexit_v2_update_blocks_int_kernel<256><<<n_blocks, block>>>(
                        N, d_q, workspace.d_out, step, workspace.d_temp32, workspace.d_block_best32, workspace.d_block_best_idx, workspace.d_exact, workspace.d_skip);
                } else if (use_packed64) {
                    bitexit_v2_update_blocks_packed64_kernel<256><<<n_blocks, block>>>(
                        N, effective_bits, workspace.d_packed64, workspace.d_out, step, workspace.d_temp64, workspace.d_block_best64, workspace.d_block_best_idx, workspace.d_exact, workspace.d_skip);
                } else {
                    bitexit_v2_update_blocks_kernel<256><<<n_blocks, block>>>(
                        N, d_q, workspace.d_out, step, workspace.d_temp64, workspace.d_block_best64, workspace.d_block_best_idx, workspace.d_exact, workspace.d_skip);
                }
                if (step + 1 < n_samples) {
                    if (use_int32) {
                        bitnn_argmax_blocks_int_kernel<1024><<<1, 1024>>>(
                            workspace.d_block_best32, workspace.d_block_best_idx, n_blocks, workspace.d_out, step + 1);
                    } else {
                        bitnn_argmax_blocks_kernel<1024><<<1, 1024>>>(
                            workspace.d_block_best64, workspace.d_block_best_idx, n_blocks, workspace.d_out, step + 1);
                    }
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();

        unsigned long long h_exact = 0, h_skip = 0;
        CUDA_CHECK(cudaMemcpy(&h_exact, workspace.d_exact, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_skip, workspace.d_skip, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

        int64_t full = (int64_t)N * (int64_t)n_samples;
        py::dict d;
        if (return_tensor) {
            auto out_tensor = torch::empty(
                {n_samples},
                torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
            int th = 256;
            int bl = (n_samples + th - 1) / th;
            int_to_int64_kernel<<<bl, th>>>(workspace.d_out, out_tensor.data_ptr<int64_t>(), n_samples);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            d["indices"] = out_tensor;
        } else {
            std::vector<int> h_out(n_samples);
            CUDA_CHECK(cudaMemcpy(h_out.data(), workspace.d_out, (size_t)n_samples * sizeof(int), cudaMemcpyDeviceToHost));
            auto out = py::array_t<int64_t>(n_samples);
            auto* ptr = (int64_t*)out.request().ptr;
            for (int i = 0; i < n_samples; i++) ptr[i] = (int64_t)h_out[i];
            d["indices"] = out;
        }
        d["distance_evals"] = (int64_t)h_exact;
        d["full_distance_evals"] = full;
        d["bitexit_skips"] = (int64_t)h_skip;
        d["skip_ratio"] = full > 0 ? (double)h_skip / (double)full : 0.0;
        d["preprocess_ms"] = preprocess_ms;
        d["fps_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        d["bits"] = effective_bits;
        return d;
    } catch (...) {
        throw;
    }
}

py::dict bitexit_v2_qfps_cuda_py(
    py::array_t<int, py::array::c_style | py::array::forcecast> qpts_arr,
    int n_samples,
    int bits_hint,
    int start_idx)
{
    auto buf = qpts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("qpts must be (N, 3) int32");
    const int N = (int)buf.shape[0];
    if (N <= 0) throw std::runtime_error("qpts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");

    const int* h_q = (const int*)buf.ptr;
    int max_q = 0;
    if (bits_hint >= 1 && bits_hint <= 20) {
        max_q = (1 << bits_hint) - 1;
        for (int i = 0; i < N * 3; i++) {
            if (h_q[i] < 0 || h_q[i] > max_q)
                throw std::runtime_error("qpts values exceed provided bits hint range");
        }
    } else {
        for (int i = 0; i < N * 3; i++) {
            if (h_q[i] < 0) throw std::runtime_error("qpts must be non-negative int32 coordinates");
            max_q = std::max(max_q, h_q[i]);
        }
    }

    int* d_q = nullptr;
    auto free_q = [&]() {
        cudaFree(d_q);
        d_q = nullptr;
    };
    try {
        auto t0 = std::chrono::high_resolution_clock::now();
        CUDA_CHECK(cudaMalloc(&d_q, (size_t)N * 3 * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q, (size_t)N * 3 * sizeof(int), cudaMemcpyHostToDevice));
        auto t1 = std::chrono::high_resolution_clock::now();
        py::dict result = bitexit_v2_qfps_cuda_core(
            d_q, N, n_samples, start_idx, max_q,
            std::chrono::duration<double, std::milli>(t1 - t0).count(), false);
        free_q();
        return result;
    } catch (...) {
        free_q();
        throw;
    }
}

py::dict bitexit_v2_qfps_cuda_tensor(
    torch::Tensor qpts,
    int n_samples,
    int bits_hint,
    int start_idx)
{
    if (!qpts.is_cuda())
        throw std::runtime_error("qpts tensor must be CUDA");
    if (qpts.scalar_type() != at::ScalarType::Int)
        throw std::runtime_error("qpts tensor must be int32");
    if (qpts.dim() != 2 || qpts.size(1) != 3)
        throw std::runtime_error("qpts tensor must have shape (N, 3)");
    auto q = qpts.contiguous();
    const int N = (int)q.size(0);
    if (N <= 0) throw std::runtime_error("qpts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    c10::cuda::CUDAGuard device_guard(q.device());
    if (n_samples == 1) {
        auto out_tensor = torch::empty({1}, torch::TensorOptions().dtype(torch::kInt64).device(q.device()));
        const int64_t h_start = (int64_t)start_idx;
        CUDA_CHECK(cudaMemcpy(out_tensor.data_ptr<int64_t>(), &h_start, sizeof(int64_t), cudaMemcpyHostToDevice));
        py::dict d;
        d["indices"] = out_tensor;
        d["distance_evals"] = py::int_(0);
        d["full_distance_evals"] = (int64_t)N;
        d["bitexit_skips"] = py::int_(0);
        d["skip_ratio"] = 0.0;
        d["preprocess_ms"] = 0.0;
        d["fps_ms"] = 0.0;
        d["bits"] = bits_hint >= 1 && bits_hint <= 20 ? bits_hint : 0;
        return d;
    }
    int max_q = 0;
    if (bits_hint >= 1 && bits_hint <= 20) {
        max_q = (1 << bits_hint) - 1;
    } else {
        max_q = q.max().item<int>();
        if (max_q < 0)
            throw std::runtime_error("qpts tensor must be non-negative int32 coordinates");
    }
    return bitexit_v2_qfps_cuda_core(q.data_ptr<int>(), N, n_samples, start_idx, max_q, 0.0, true);
}

py::dict bitexit_fps_cuda_batch_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    int bits,
    int start_idx)
{
    auto buf = pts_arr.request();
    if (buf.ndim != 3 || buf.shape[2] != 3)
        throw std::runtime_error("pts must be (B, N, 3) float32");
    const int B = (int)buf.shape[0];
    const int N = (int)buf.shape[1];
    const float* h_pts = (const float*)buf.ptr;
    if (B <= 0 || N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bits < 1 || bits > 20)
        throw std::runtime_error("bits must be in [1, 20] for bitexit_FPS");

    auto t0 = std::chrono::high_resolution_clock::now();
    const int grid = (1 << bits) - 1;
    std::vector<int> h_q((size_t)B * N * 3);
    std::vector<float> h_bound_scale_sq(B);
    for (int b = 0; b < B; b++) {
        const float* pts = h_pts + (size_t)b * N * 3;
        float lo[3] = {pts[0], pts[1], pts[2]};
        float hi[3] = {pts[0], pts[1], pts[2]};
        for (int i = 1; i < N; i++) {
            for (int d = 0; d < 3; d++) {
                float v = pts[i * 3 + d];
                lo[d] = std::min(lo[d], v);
                hi[d] = std::max(hi[d], v);
            }
        }
        float span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
        span = std::max(span, 1e-9f);
        float scale = span / (float)grid;
        float inv_scale = 1.0f / scale;
        h_bound_scale_sq[b] = scale * scale * 0.99f;
        int* q = h_q.data() + (size_t)b * N * 3;
        for (int i = 0; i < N; i++) {
            for (int d = 0; d < 3; d++) {
                int v = (int)std::lrint((pts[i * 3 + d] - lo[d]) * inv_scale);
                q[i * 3 + d] = std::max(0, std::min(grid, v));
            }
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    float* d_pts = nullptr;
    int* d_q = nullptr;
    float* d_temp = nullptr;
    float* d_block_best = nullptr;
    float* d_bound_scale_sq = nullptr;
    int* d_out = nullptr;
    int* d_block_best_idx = nullptr;
    unsigned long long* d_exact = nullptr;
    unsigned long long* d_skip = nullptr;
    auto free_all = [&]() {
        cudaFree(d_pts); cudaFree(d_q); cudaFree(d_temp); cudaFree(d_block_best);
        cudaFree(d_bound_scale_sq); cudaFree(d_out); cudaFree(d_block_best_idx);
        cudaFree(d_exact); cudaFree(d_skip);
    };

    try {
        const int block = 256;
        const int n_blocks = (N + block - 1) / block;
        CUDA_CHECK(cudaMalloc(&d_pts, (size_t)B * N * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q, (size_t)B * N * 3 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_temp, (size_t)B * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_block_best, (size_t)B * n_blocks * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_block_best_idx, (size_t)B * n_blocks * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_bound_scale_sq, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)B * n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_exact, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_skip, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemcpy(d_pts, h_pts, (size_t)B * N * 3 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), (size_t)B * N * 3 * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bound_scale_sq, h_bound_scale_sq.data(), (size_t)B * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> h_temp((size_t)B * N, std::numeric_limits<float>::infinity());
        std::vector<int> h_out_init((size_t)B * n_samples, 0);
        for (int b = 0; b < B; b++) h_out_init[(size_t)b * n_samples] = start_idx;
        CUDA_CHECK(cudaMemcpy(d_temp, h_temp.data(), (size_t)B * N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out, h_out_init.data(), (size_t)B * n_samples * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_exact, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_skip, 0, sizeof(unsigned long long)));

        auto t2 = std::chrono::high_resolution_clock::now();
        dim3 update_grid(n_blocks, B);
        cudaDeviceProp prop;
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        int active_blocks_per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks_per_sm, bitexit_coop_batch_kernel<256>, block, 0));
        const int resident_limit = active_blocks_per_sm * prop.multiProcessorCount;
        bool use_coop = prop.cooperativeLaunch
            && active_blocks_per_sm > 0
            && ((int64_t)n_blocks * (int64_t)B <= (int64_t)resident_limit);
        if (use_coop) {
            int arg_N = N;
            int arg_m = n_samples;
            int arg_n_blocks = n_blocks;
            void* args[] = {
                &arg_N, &arg_m, &arg_n_blocks, &d_pts, &d_q, &d_bound_scale_sq,
                &d_temp, &d_block_best, &d_block_best_idx, &d_out, &d_exact, &d_skip
            };
            CUDA_CHECK(cudaLaunchCooperativeKernel(
                (void*)bitexit_coop_batch_kernel<256>, update_grid, block, args));
        } else {
            for (int step = 0; step < n_samples; step++) {
                bitexit_update_blocks_batch_kernel<256><<<update_grid, block>>>(
                    N, n_samples, n_blocks, d_pts, d_q, d_bound_scale_sq, d_out, step,
                    d_temp, d_block_best, d_block_best_idx, d_exact, d_skip);
                if (step + 1 < n_samples) {
                    bitexit_argmax_blocks_batch_kernel<1024><<<B, 1024>>>(
                        d_block_best, d_block_best_idx, n_blocks, n_samples, d_out, step + 1);
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t3 = std::chrono::high_resolution_clock::now();

        std::vector<int> h_out((size_t)B * n_samples);
        unsigned long long h_exact = 0, h_skip = 0;
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)B * n_samples * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_exact, d_exact, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_skip, d_skip, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        free_all();

        auto out = py::array_t<int64_t>({B, n_samples});
        auto* ptr = (int64_t*)out.request().ptr;
        for (size_t i = 0; i < h_out.size(); i++) ptr[i] = (int64_t)h_out[i];
        int64_t full = (int64_t)B * (int64_t)N * (int64_t)n_samples;

        py::dict d;
        d["indices"] = out;
        d["distance_evals"] = (int64_t)h_exact;
        d["full_distance_evals"] = full;
        d["bitexit_skips"] = (int64_t)h_skip;
        d["skip_ratio"] = full > 0 ? (double)h_skip / (double)full : 0.0;
        d["preprocess_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        d["fps_ms"] = std::chrono::duration<double, std::milli>(t3 - t2).count();
        d["bits"] = bits;
        d["kernel_mode"] = use_coop ? "cooperative_persistent" : "multi_launch";
        d["cooperative_used"] = use_coop;
        d["n_blocks"] = n_blocks;
        d["resident_blocks_limit"] = resident_limit;
        return d;
    } catch (...) { free_all(); throw; }
}

py::dict bitnn_fps_cuda_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    int bits,
    int start_idx)
{
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = (int)buf.shape[0];
    const float* h_pts = (const float*)buf.ptr;
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bits < 1 || bits > 20)
        throw std::runtime_error("bits must be in [1, 20] for bitnn_FPS");

    auto t0 = std::chrono::high_resolution_clock::now();
    float lo[3] = {h_pts[0], h_pts[1], h_pts[2]};
    float hi[3] = {h_pts[0], h_pts[1], h_pts[2]};
    for (int i = 1; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            float v = h_pts[i * 3 + d];
            lo[d] = std::min(lo[d], v);
            hi[d] = std::max(hi[d], v);
        }
    }
    int grid = (1 << bits) - 1;
    float span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
    span = std::max(span, 1e-9f);
    float scale = span / (float)grid;
    std::vector<int> h_q(N * 3);
    for (int i = 0; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            int q = (int)std::lrint((h_pts[i * 3 + d] - lo[d]) / scale);
            h_q[i * 3 + d] = std::max(0, std::min(grid, q));
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    int* d_q = nullptr;
    long long* d_temp = nullptr;
    long long* d_block_best = nullptr;
    int* d_block_best_idx = nullptr;
    int* d_out = nullptr;
    unsigned long long *d_steps = nullptr, *d_exits = nullptr, *d_saved = nullptr;
    auto free_all = [&]() {
        cudaFree(d_q); cudaFree(d_temp); cudaFree(d_out);
        cudaFree(d_block_best); cudaFree(d_block_best_idx);
        cudaFree(d_steps); cudaFree(d_exits); cudaFree(d_saved);
    };
    try {
        const int block = 256;
        const int n_blocks = (N + block - 1) / block;
        CUDA_CHECK(cudaMalloc(&d_q, (size_t)N * 3 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_temp, (size_t)N * sizeof(long long)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_block_best, (size_t)n_blocks * sizeof(long long)));
        CUDA_CHECK(cudaMalloc(&d_block_best_idx, (size_t)n_blocks * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_steps, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_exits, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_saved, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), (size_t)N * 3 * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<long long> h_temp(N, 0x1fffffffffffffffLL);
        CUDA_CHECK(cudaMemcpy(d_temp, h_temp.data(), (size_t)N * sizeof(long long), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_steps, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_exits, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_saved, 0, sizeof(unsigned long long)));

        auto t2 = std::chrono::high_resolution_clock::now();
        if (bits == 16 && N > 1024) {
            CUDA_CHECK(cudaMemcpy(d_out, &start_idx, sizeof(int), cudaMemcpyHostToDevice));
            for (int step = 0; step < n_samples; step++) {
                bitnn16_update_blocks_kernel<256><<<n_blocks, block>>>(
                    N, d_q, d_out, step, d_temp,
                    d_block_best, d_block_best_idx,
                    d_steps, d_exits, d_saved);
                if (step + 1 < n_samples) {
                    bitnn_argmax_blocks_kernel<1024><<<1, 1024>>>(
                        d_block_best, d_block_best_idx, n_blocks, d_out, step + 1);
                }
            }
        } else {
            bitnn_fps_kernel<1024><<<1, 1024>>>(N, n_samples, bits, d_q, start_idx, d_temp, d_out, d_steps, d_exits, d_saved);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t3 = std::chrono::high_resolution_clock::now();

        std::vector<int> h_out(n_samples);
        unsigned long long h_steps = 0, h_exits = 0, h_saved = 0;
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)n_samples * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_steps, d_steps, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_exits, d_exits, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_saved, d_saved, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        free_all();

        auto out = py::array_t<int64_t>(n_samples);
        auto* ptr = (int64_t*)out.request().ptr;
        for (int i = 0; i < n_samples; i++) ptr[i] = (int64_t)h_out[i];
        int64_t full = (int64_t)N * (int64_t)n_samples;
        int64_t full_bits = full * (int64_t)bits;
        py::dict d;
        d["indices"] = out;
        d["full_distance_evals"] = full;
        d["bit_steps"] = (int64_t)h_steps;
        d["full_bit_steps"] = full_bits;
        d["early_exits"] = (int64_t)h_exits;
        d["saved_bits"] = (int64_t)h_saved;
        d["bit_skip_ratio"] = full_bits > 0 ? (double)h_saved / (double)full_bits : 0.0;
        d["preprocess_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        d["fps_ms"] = std::chrono::duration<double, std::milli>(t3 - t2).count();
        d["bits"] = bits;
        return d;
    } catch (...) { free_all(); throw; }
}

py::dict bitnn_fps_cuda_tensor(
    torch::Tensor pts,
    int n_samples,
    int bits,
    int start_idx)
{
    if (!pts.is_cuda())
        throw std::runtime_error("pts tensor must be CUDA");
    if (pts.scalar_type() != at::ScalarType::Float)
        throw std::runtime_error("pts tensor must be float32");
    if (pts.dim() != 2 || pts.size(1) != 3)
        throw std::runtime_error("pts tensor must have shape (N, 3)");
    auto qpts_tensor = pts.contiguous();
    const int N = (int)qpts_tensor.size(0);
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bits < 1 || bits > 20)
        throw std::runtime_error("bits must be in [1, 20] for bitnn_FPS");

    c10::cuda::CUDAGuard device_guard(qpts_tensor.device());
    const int block = 256;
    const int n_blocks = (N + block - 1) / block;
    const int bounds_smem = 6 * block * (int)sizeof(float);

    int* d_q = nullptr;
    long long* d_temp = nullptr;
    long long* d_block_best = nullptr;
    int* d_block_best_idx = nullptr;
    int* d_out = nullptr;
    unsigned long long *d_steps = nullptr, *d_exits = nullptr, *d_saved = nullptr;
    float* d_bounds = nullptr;
    float* d_bounds_partial = nullptr;
    float* d_bound_scale_sq = nullptr;
    auto out_tensor = torch::empty(
        {n_samples},
        torch::TensorOptions().dtype(torch::kInt64).device(qpts_tensor.device()));

    auto free_all = [&]() {
        cudaFree(d_q); cudaFree(d_temp); cudaFree(d_out);
        cudaFree(d_block_best); cudaFree(d_block_best_idx);
        cudaFree(d_steps); cudaFree(d_exits); cudaFree(d_saved);
        cudaFree(d_bounds); cudaFree(d_bounds_partial); cudaFree(d_bound_scale_sq);
    };

    try {
        CUDA_CHECK(cudaMalloc(&d_q, (size_t)N * 3 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_temp, (size_t)N * sizeof(long long)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_block_best, (size_t)n_blocks * sizeof(long long)));
        CUDA_CHECK(cudaMalloc(&d_block_best_idx, (size_t)n_blocks * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_steps, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_exits, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_saved, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_bounds, 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bounds_partial, (size_t)n_blocks * 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bound_scale_sq, sizeof(float)));

        const float* d_pts = qpts_tensor.data_ptr<float>();
        bounds_partial_kernel<<<n_blocks, block, bounds_smem>>>(d_pts, d_bounds_partial, N);
        bounds_finalize_kernel<<<1, block, bounds_smem>>>(d_bounds_partial, d_bounds, n_blocks);
        quantize_iso_from_bounds_kernel<<<n_blocks, block>>>(
            d_pts, d_q, d_bounds, d_bound_scale_sq, N, bits);
        fill_long_long_kernel<<<n_blocks, block>>>(d_temp, N, 0x1fffffffffffffffLL);
        CUDA_CHECK(cudaMemset(d_steps, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_exits, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_saved, 0, sizeof(unsigned long long)));

        auto t0 = std::chrono::high_resolution_clock::now();
        if (bits == 16 && N > 1024) {
            CUDA_CHECK(cudaMemcpy(d_out, &start_idx, sizeof(int), cudaMemcpyHostToDevice));
            for (int step = 0; step < n_samples; step++) {
                bitnn16_update_blocks_kernel<256><<<n_blocks, block>>>(
                    N, d_q, d_out, step, d_temp,
                    d_block_best, d_block_best_idx,
                    d_steps, d_exits, d_saved);
                if (step + 1 < n_samples) {
                    bitnn_argmax_blocks_kernel<1024><<<1, 1024>>>(
                        d_block_best, d_block_best_idx, n_blocks, d_out, step + 1);
                }
            }
        } else {
            bitnn_fps_kernel<1024><<<1, 1024>>>(
                N, n_samples, bits, d_q, start_idx, d_temp, d_out, d_steps, d_exits, d_saved);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();

        unsigned long long h_steps = 0, h_exits = 0, h_saved = 0;
        CUDA_CHECK(cudaMemcpy(&h_steps, d_steps, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_exits, d_exits, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_saved, d_saved, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        int_to_int64_kernel<<<(n_samples + block - 1) / block, block>>>(
            d_out, out_tensor.data_ptr<int64_t>(), n_samples);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        int64_t full = (int64_t)N * (int64_t)n_samples;
        int64_t full_bits = full * (int64_t)bits;
        py::dict d;
        d["indices"] = out_tensor;
        d["full_distance_evals"] = full;
        d["bit_steps"] = (int64_t)h_steps;
        d["full_bit_steps"] = full_bits;
        d["early_exits"] = (int64_t)h_exits;
        d["saved_bits"] = (int64_t)h_saved;
        d["bit_skip_ratio"] = full_bits > 0 ? (double)h_saved / (double)full_bits : 0.0;
        d["preprocess_ms"] = 0.0;
        d["fps_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        d["bits"] = bits;
        free_all();
        return d;
    } catch (...) {
        free_all();
        throw;
    }
}

py::dict bitnn_fps_cuda_batch_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    int bits,
    int start_idx)
{
    auto buf = pts_arr.request();
    if (buf.ndim != 3 || buf.shape[2] != 3)
        throw std::runtime_error("pts must be (B, N, 3) float32");
    const int B = (int)buf.shape[0];
    const int N = (int)buf.shape[1];
    const float* h_pts = (const float*)buf.ptr;
    if (B <= 0 || N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bits != 16)
        throw std::runtime_error("batched bitnn_FPS_cuda currently supports bits=16 only");

    auto t0 = std::chrono::high_resolution_clock::now();
    const int grid = (1 << bits) - 1;
    std::vector<int> h_q((size_t)B * N * 3);
    for (int b = 0; b < B; b++) {
        const float* pts = h_pts + (size_t)b * N * 3;
        float lo[3] = {pts[0], pts[1], pts[2]};
        float hi[3] = {pts[0], pts[1], pts[2]};
        for (int i = 1; i < N; i++) {
            for (int d = 0; d < 3; d++) {
                float v = pts[i * 3 + d];
                lo[d] = std::min(lo[d], v);
                hi[d] = std::max(hi[d], v);
            }
        }
        float span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
        span = std::max(span, 1e-9f);
        float scale = span / (float)grid;
        int* q = h_q.data() + (size_t)b * N * 3;
        for (int i = 0; i < N; i++) {
            for (int d = 0; d < 3; d++) {
                int v = (int)std::lrint((pts[i * 3 + d] - lo[d]) / scale);
                q[i * 3 + d] = std::max(0, std::min(grid, v));
            }
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    int* d_q = nullptr;
    long long* d_temp = nullptr;
    long long* d_block_best = nullptr;
    int* d_block_best_idx = nullptr;
    int* d_out = nullptr;
    unsigned long long *d_steps = nullptr, *d_exits = nullptr, *d_saved = nullptr;
    auto free_all = [&]() {
        cudaFree(d_q); cudaFree(d_temp); cudaFree(d_block_best); cudaFree(d_block_best_idx);
        cudaFree(d_out); cudaFree(d_steps); cudaFree(d_exits); cudaFree(d_saved);
    };
    try {
        const int block = 256;
        const int n_blocks = (N + block - 1) / block;
        CUDA_CHECK(cudaMalloc(&d_q, (size_t)B * N * 3 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_temp, (size_t)B * N * sizeof(long long)));
        CUDA_CHECK(cudaMalloc(&d_block_best, (size_t)B * n_blocks * sizeof(long long)));
        CUDA_CHECK(cudaMalloc(&d_block_best_idx, (size_t)B * n_blocks * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)B * n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_steps, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_exits, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_saved, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), (size_t)B * N * 3 * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<long long> h_temp((size_t)B * N, 0x1fffffffffffffffLL);
        std::vector<int> h_out_init((size_t)B * n_samples, 0);
        for (int b = 0; b < B; b++) h_out_init[(size_t)b * n_samples] = start_idx;
        CUDA_CHECK(cudaMemcpy(d_temp, h_temp.data(), (size_t)B * N * sizeof(long long), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out, h_out_init.data(), (size_t)B * n_samples * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_steps, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_exits, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_saved, 0, sizeof(unsigned long long)));

        auto t2 = std::chrono::high_resolution_clock::now();
        dim3 update_grid(n_blocks, B);
        cudaDeviceProp prop;
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        int active_blocks_per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks_per_sm, bitnn16_coop_batch_kernel<256>, block, 0));
        const int resident_limit = active_blocks_per_sm * prop.multiProcessorCount;
        bool use_coop = prop.cooperativeLaunch
            && active_blocks_per_sm > 0
            && ((int64_t)n_blocks * (int64_t)B <= (int64_t)resident_limit);
        if (use_coop) {
            int arg_N = N;
            int arg_m = n_samples;
            int arg_n_blocks = n_blocks;
            void* args[] = {
                &arg_N, &arg_m, &arg_n_blocks, &d_q, &d_temp, &d_out,
                &d_block_best, &d_block_best_idx, &d_steps, &d_exits, &d_saved
            };
            CUDA_CHECK(cudaLaunchCooperativeKernel(
                (void*)bitnn16_coop_batch_kernel<256>, update_grid, block, args));
        } else {
            for (int step = 0; step < n_samples; step++) {
                bitnn16_update_blocks_batch_kernel<256><<<update_grid, block>>>(
                    N, n_samples, n_blocks, d_q, d_out, step, d_temp,
                    d_block_best, d_block_best_idx,
                    d_steps, d_exits, d_saved);
                if (step + 1 < n_samples) {
                    bitnn_argmax_blocks_batch_kernel<1024><<<B, 1024>>>(
                        d_block_best, d_block_best_idx, n_blocks, n_samples, d_out, step + 1);
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t3 = std::chrono::high_resolution_clock::now();

        std::vector<int> h_out((size_t)B * n_samples);
        unsigned long long h_steps = 0, h_exits = 0, h_saved = 0;
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)B * n_samples * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_steps, d_steps, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_exits, d_exits, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_saved, d_saved, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        free_all();

        auto out = py::array_t<int64_t>({B, n_samples});
        auto* ptr = (int64_t*)out.request().ptr;
        for (size_t i = 0; i < h_out.size(); i++) ptr[i] = (int64_t)h_out[i];
        int64_t full = (int64_t)B * (int64_t)N * (int64_t)n_samples;
        int64_t full_bits = full * (int64_t)bits;
        py::dict d;
        d["indices"] = out;
        d["full_distance_evals"] = full;
        d["bit_steps"] = (int64_t)h_steps;
        d["full_bit_steps"] = full_bits;
        d["early_exits"] = (int64_t)h_exits;
        d["saved_bits"] = (int64_t)h_saved;
        d["bit_skip_ratio"] = full_bits > 0 ? (double)h_saved / (double)full_bits : 0.0;
        d["preprocess_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        d["fps_ms"] = std::chrono::duration<double, std::milli>(t3 - t2).count();
        d["bits"] = bits;
        d["kernel_mode"] = use_coop ? "cooperative_persistent" : "multi_launch";
        d["cooperative_used"] = use_coop;
        d["n_blocks"] = n_blocks;
        d["resident_blocks_limit"] = resident_limit;
        return d;
    } catch (...) { free_all(); throw; }
}

py::array_t<int64_t> bucket_fps_cuda_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int bits)
{

    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = (int)buf.shape[0];
    const float* h_pts = (const float*)buf.ptr;
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bucket_size <= 0 || bucket_size % 32 != 0)
        throw std::runtime_error("bucket_size must be a positive multiple of 32");

    const bool use_hilbert = (curve == "hilbert");
    if (!use_hilbert && curve != "morton")
        throw std::runtime_error("curve must be 'hilbert' or 'morton'");
    if (bits < 1 || bits > 10)
        throw std::runtime_error("curve bits must be in [1, 10]");
    const int  B        = (N + bucket_size - 1) / bucket_size;
    const int  SB_GROUP = 8;
    const int  NumSB    = (B + SB_GROUP - 1) / SB_GROUP;

    int argmax_threads = 32;
    while (argmax_threads < B || argmax_threads < bucket_size) argmax_threads <<= 1;
    if (argmax_threads > 1024) argmax_threads = 1024;

    const int smem_upd = bucket_size * ((int)sizeof(float) + (int)sizeof(int))
        + (int)sizeof(float);
    const int  smem_argmax = 2 * argmax_threads * (int)sizeof(float);

    float*    d_pts=nullptr; uint32_t* d_codes=nullptr; int* d_order=nullptr;
    float*    d_sx=nullptr; float* d_sy=nullptr; float* d_sz=nullptr; int* d_s2o=nullptr;
    float*    d_sdm=nullptr;
    float *d_bmn_x=nullptr,*d_bmn_y=nullptr,*d_bmn_z=nullptr;
    float *d_bmx_x=nullptr,*d_bmx_y=nullptr,*d_bmx_z=nullptr,*d_bmax=nullptr;
    int* d_bbest_idx=nullptr;
    float *d_sb_mnx=nullptr,*d_sb_mny=nullptr,*d_sb_mnz=nullptr;
    float *d_sb_mxx=nullptr,*d_sb_mxy=nullptr,*d_sb_mxz=nullptr,*d_sb_bmax=nullptr;
    int*   d_out=nullptr; float* d_ref=nullptr;
    cudaStream_t stream = nullptr;

    auto free_all = [&]() {
        if (stream) cudaStreamDestroy(stream);
        cudaFree(d_pts); cudaFree(d_codes); cudaFree(d_order);
        cudaFree(d_sx); cudaFree(d_sy); cudaFree(d_sz); cudaFree(d_s2o);
        cudaFree(d_sdm);
        cudaFree(d_bmn_x); cudaFree(d_bmn_y); cudaFree(d_bmn_z);
        cudaFree(d_bmx_x); cudaFree(d_bmx_y); cudaFree(d_bmx_z); cudaFree(d_bmax);
        cudaFree(d_bbest_idx);
        cudaFree(d_sb_mnx); cudaFree(d_sb_mny); cudaFree(d_sb_mnz);
        cudaFree(d_sb_mxx); cudaFree(d_sb_mxy); cudaFree(d_sb_mxz); cudaFree(d_sb_bmax);
        cudaFree(d_out); cudaFree(d_ref);
    };

    try {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMalloc(&d_pts,   (size_t)N*3*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_codes, (size_t)N  *sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_order, (size_t)N  *sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sx,    (size_t)N  *sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sy,    (size_t)N  *sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sz,    (size_t)N  *sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s2o,   (size_t)N  *sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sdm,   (size_t)N  *sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_x, (size_t)B  *sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_y, (size_t)B  *sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_z, (size_t)B  *sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_x, (size_t)B  *sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_y, (size_t)B  *sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_z, (size_t)B  *sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmax,  (size_t)B  *sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bbest_idx, (size_t)B * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sb_mnx,(size_t)NumSB*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mny,(size_t)NumSB*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mnz,(size_t)NumSB*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxx,(size_t)NumSB*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxy,(size_t)NumSB*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxz,(size_t)NumSB*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_bmax,(size_t)NumSB*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out,   (size_t)n_samples*sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ref,   3*sizeof(float)));

        CUDA_CHECK(cudaMemcpyAsync(d_pts, h_pts, (size_t)N*3*sizeof(float),
                                   cudaMemcpyHostToDevice, stream));

        float lo[3], hi[3];
        for (int d = 0; d < 3; d++) lo[d] = hi[d] = h_pts[d];
        for (int i = 1; i < N; i++)
            for (int d = 0; d < 3; d++) {
                float v = h_pts[i*3+d];
                if (v < lo[d]) lo[d] = v; if (v > hi[d]) hi[d] = v;
            }
        float span[3];
        for (int d = 0; d < 3; d++) {
            float sp = hi[d] - lo[d];
            span[d] = sp < 1e-9f ? 1e-9f : sp;
        }

        int th = 256, bl = (N + th - 1) / th;
        encode_kernel<<<bl, th, 0, stream>>>(d_pts, d_codes,
            lo[0], lo[1], lo[2], span[0], span[1], span[2], N, bits, (int)use_hilbert);

        {
            thrust::device_ptr<uint32_t> t_c(d_codes);
            thrust::device_ptr<int>      t_o(d_order);
            thrust::sequence(thrust::cuda::par.on(stream), t_o, t_o + N);
            thrust::sort_by_key(thrust::cuda::par.on(stream), t_c, t_c + N, t_o);
        }

        reorder_soa_kernel<<<bl, th, 0, stream>>>(
            d_pts, d_order, d_sx, d_sy, d_sz, d_s2o, N);

        int bbox_smem = (bucket_size / 32) * 6 * (int)sizeof(float);
        build_bbox_kernel<<<B, bucket_size, bbox_smem, stream>>>(
            d_sx, d_sy, d_sz,
            d_bmn_x, d_bmn_y, d_bmn_z,
            d_bmx_x, d_bmx_y, d_bmx_z, N, bucket_size);

        int sb_bl = (NumSB + th - 1) / th;
        build_sb_bbox_kernel<<<sb_bl, th, 0, stream>>>(
            d_bmn_x, d_bmn_y, d_bmn_z, d_bmx_x, d_bmx_y, d_bmx_z,
            d_sb_mnx, d_sb_mny, d_sb_mnz, d_sb_mxx, d_sb_mxy, d_sb_mxz,
            B, SB_GROUP, NumSB);

        CUDA_CHECK(cudaMemsetAsync(d_sdm,    0x7f, (size_t)N    *sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_bmax,   0x7f, (size_t)B    *sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_sb_bmax,0x7f, (size_t)NumSB*sizeof(float), stream));

        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int> h_order(N);
        CUDA_CHECK(cudaMemcpy(h_order.data(), d_order, (size_t)N*sizeof(int),
                              cudaMemcpyDeviceToHost));
        int start_sorted = -1;
        for (int r = 0; r < N; r++)
            if (h_order[r] == start_idx) { start_sorted = r; break; }
        if (start_sorted < 0) throw std::runtime_error("start_idx not found");

        std::vector<float> h_sdm(N, 3.402823466e+38f);
        h_sdm[start_sorted] = -1.f;
        CUDA_CHECK(cudaMemcpy(d_sdm, h_sdm.data(), (size_t)N*sizeof(float),
                              cudaMemcpyHostToDevice));

        int b0s = start_sorted / bucket_size;
        int bss = b0s * bucket_size, bes = std::min(bss + bucket_size, N);
        float bmax_init = 0.f;
        for (int r = bss; r < bes; r++) if (h_sdm[r] > bmax_init) bmax_init = h_sdm[r];
        CUDA_CHECK(cudaMemcpy(d_bmax + b0s, &bmax_init, sizeof(float), cudaMemcpyHostToDevice));

        {
            std::vector<int> h_out(n_samples, 0);
            h_out[0] = start_idx;
            CUDA_CHECK(cudaMemcpy(d_out, h_out.data(), (size_t)n_samples*sizeof(int),
                                  cudaMemcpyHostToDevice));
        }
        float h_ref[3] = { h_pts[start_idx*3], h_pts[start_idx*3+1], h_pts[start_idx*3+2] };
        CUDA_CHECK(cudaMemcpy(d_ref, h_ref, 3*sizeof(float), cudaMemcpyHostToDevice));

        for (int step = 1; step < n_samples; step++) {
            fps_update_kernel<<<B, bucket_size, smem_upd, stream>>>(
                d_ref, d_sx, d_sy, d_sz, d_sdm,
                d_bmn_x, d_bmn_y, d_bmn_z, d_bmx_x, d_bmx_y, d_bmx_z, d_bmax,
                d_bbest_idx, d_s2o,
                d_sb_mnx, d_sb_mny, d_sb_mnz, d_sb_mxx, d_sb_mxy, d_sb_mxz, d_sb_bmax,
                N, bucket_size, B, SB_GROUP);

            fps_argmax_kernel<<<1, argmax_threads, smem_argmax, stream>>>(
                d_bmax, d_bbest_idx, d_sdm, d_sx, d_sy, d_sz,
                d_ref, d_out, d_s2o, d_sb_bmax,
                step, B, bucket_size, N, SB_GROUP);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int> h_out(n_samples);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)n_samples*sizeof(int),
                              cudaMemcpyDeviceToHost));

        free_all();

        auto result = py::array_t<int64_t>(n_samples);
        auto* ptr = (int64_t*)result.request().ptr;
        for (int i = 0; i < n_samples; i++) ptr[i] = (int64_t)h_out[i];
        return result;

    } catch (...) { free_all(); throw; }
}

torch::Tensor bucket_fps_cuda_tensor(
    torch::Tensor pts,
    int n_samples,
    const std::string& curve,
    int bucket_size,
    int start_idx,
    int bits)
{
    if (!pts.is_cuda())
        throw std::runtime_error("pts tensor must be CUDA");
    if (pts.scalar_type() != at::ScalarType::Float)
        throw std::runtime_error("pts tensor must be float32");
    if (pts.dim() != 2 || pts.size(1) != 3)
        throw std::runtime_error("pts tensor must have shape (N, 3)");
    auto q = pts.contiguous();
    const int N = (int)q.size(0);
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bucket_size <= 0 || bucket_size % 32 != 0)
        throw std::runtime_error("bucket_size must be a positive multiple of 32");

    c10::cuda::CUDAGuard device_guard(q.device());
    if (bits < 1 || bits > 10)
        throw std::runtime_error("curve bits must be in [1, 10]");
    const bool use_hilbert = (curve == "hilbert");
    if (!use_hilbert && curve != "morton")
        throw std::runtime_error("curve must be 'hilbert' or 'morton'");

    const int B = (N + bucket_size - 1) / bucket_size;
    const int SB_GROUP = 8;
    const int NumSB = (B + SB_GROUP - 1) / SB_GROUP;
    int argmax_threads = 32;
    while (argmax_threads < B || argmax_threads < bucket_size) argmax_threads <<= 1;
    if (argmax_threads > 1024) argmax_threads = 1024;

    const int smem_upd = bucket_size * ((int)sizeof(float) + (int)sizeof(int))
        + (int)sizeof(float);
    const int smem_argmax = 2 * argmax_threads * (int)sizeof(float);
    const int th = 256;
    const int bl = (N + th - 1) / th;
    const int bounds_smem = 6 * th * (int)sizeof(float);
    const int bbox_smem = (bucket_size / 32) * 6 * (int)sizeof(float);

    uint32_t* d_codes = nullptr; int* d_order = nullptr;
    float* d_sx = nullptr; float* d_sy = nullptr; float* d_sz = nullptr; int* d_s2o = nullptr;
    float* d_sdm = nullptr;
    float *d_bmn_x = nullptr, *d_bmn_y = nullptr, *d_bmn_z = nullptr;
    float *d_bmx_x = nullptr, *d_bmx_y = nullptr, *d_bmx_z = nullptr, *d_bmax = nullptr;
    int* d_bbest_idx = nullptr;
    float *d_sb_mnx = nullptr, *d_sb_mny = nullptr, *d_sb_mnz = nullptr;
    float *d_sb_mxx = nullptr, *d_sb_mxy = nullptr, *d_sb_mxz = nullptr, *d_sb_bmax = nullptr;
    int* d_out = nullptr; float* d_ref = nullptr; int* d_start_sorted = nullptr;
    float* d_bounds = nullptr; float* d_bounds_partial = nullptr;
    cudaStream_t stream = nullptr;

    auto out_tensor = torch::empty(
        {n_samples},
        torch::TensorOptions().dtype(torch::kInt64).device(q.device()));

    auto free_all = [&]() {
        if (stream) cudaStreamDestroy(stream);
        cudaFree(d_codes); cudaFree(d_order);
        cudaFree(d_sx); cudaFree(d_sy); cudaFree(d_sz); cudaFree(d_s2o);
        cudaFree(d_sdm);
        cudaFree(d_bmn_x); cudaFree(d_bmn_y); cudaFree(d_bmn_z);
        cudaFree(d_bmx_x); cudaFree(d_bmx_y); cudaFree(d_bmx_z); cudaFree(d_bmax);
        cudaFree(d_bbest_idx);
        cudaFree(d_sb_mnx); cudaFree(d_sb_mny); cudaFree(d_sb_mnz);
        cudaFree(d_sb_mxx); cudaFree(d_sb_mxy); cudaFree(d_sb_mxz); cudaFree(d_sb_bmax);
        cudaFree(d_out); cudaFree(d_ref); cudaFree(d_start_sorted);
        cudaFree(d_bounds); cudaFree(d_bounds_partial);
    };

    try {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMalloc(&d_codes, (size_t)N * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_order, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sx, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sy, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sz, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s2o, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sdm, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_x, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_y, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_z, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_x, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_y, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_z, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmax, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bbest_idx, (size_t)B * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sb_mnx, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mny, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mnz, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxx, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxy, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxz, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_bmax, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ref, 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_start_sorted, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_bounds, 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bounds_partial, (size_t)bl * 6 * sizeof(float)));

        const float* d_pts = q.data_ptr<float>();
        bounds_partial_kernel<<<bl, th, bounds_smem, stream>>>(d_pts, d_bounds_partial, N);
        bounds_finalize_kernel<<<1, th, bounds_smem, stream>>>(d_bounds_partial, d_bounds, bl);
        encode_kernel_from_bounds<<<bl, th, 0, stream>>>(
            d_pts, d_codes, d_bounds, N, bits, (int)use_hilbert);

        {
            thrust::device_ptr<uint32_t> t_c(d_codes);
            thrust::device_ptr<int> t_o(d_order);
            thrust::sequence(thrust::cuda::par.on(stream), t_o, t_o + N);
            thrust::sort_by_key(thrust::cuda::par.on(stream), t_c, t_c + N, t_o);
        }

        reorder_soa_kernel<<<bl, th, 0, stream>>>(d_pts, d_order, d_sx, d_sy, d_sz, d_s2o, N);
        build_bbox_kernel<<<B, bucket_size, bbox_smem, stream>>>(
            d_sx, d_sy, d_sz,
            d_bmn_x, d_bmn_y, d_bmn_z,
            d_bmx_x, d_bmx_y, d_bmx_z, N, bucket_size);
        int sb_bl = (NumSB + th - 1) / th;
        build_sb_bbox_kernel<<<sb_bl, th, 0, stream>>>(
            d_bmn_x, d_bmn_y, d_bmn_z, d_bmx_x, d_bmx_y, d_bmx_z,
            d_sb_mnx, d_sb_mny, d_sb_mnz, d_sb_mxx, d_sb_mxy, d_sb_mxz,
            B, SB_GROUP, NumSB);

        CUDA_CHECK(cudaMemsetAsync(d_bmax, 0x7f, (size_t)B * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_sb_bmax, 0x7f, (size_t)NumSB * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_start_sorted, 0xff, sizeof(int), stream));
        init_bucket_tensor_state_kernel<<<bl, th, 0, stream>>>(
            d_order, d_sdm, d_start_sorted, N, start_idx);
        finalize_bucket_tensor_start_kernel<<<1, 1, 0, stream>>>(
            d_pts, d_sdm, d_start_sorted, d_out, d_ref, start_idx);

        for (int step = 1; step < n_samples; step++) {
            fps_update_kernel<<<B, bucket_size, smem_upd, stream>>>(
                d_ref, d_sx, d_sy, d_sz, d_sdm,
                d_bmn_x, d_bmn_y, d_bmn_z, d_bmx_x, d_bmx_y, d_bmx_z, d_bmax,
                d_bbest_idx, d_s2o,
                d_sb_mnx, d_sb_mny, d_sb_mnz, d_sb_mxx, d_sb_mxy, d_sb_mxz, d_sb_bmax,
                N, bucket_size, B, SB_GROUP);
            fps_argmax_kernel<<<1, argmax_threads, smem_argmax, stream>>>(
                d_bmax, d_bbest_idx, d_sdm, d_sx, d_sy, d_sz,
                d_ref, d_out, d_s2o, d_sb_bmax,
                step, B, bucket_size, N, SB_GROUP);
        }
        int cast_bl = (n_samples + th - 1) / th;
        int_to_int64_kernel<<<cast_bl, th, 0, stream>>>(
            d_out, out_tensor.data_ptr<int64_t>(), n_samples);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        free_all();
        return out_tensor;
    } catch (...) {
        free_all();
        throw;
    }
}

py::array_t<int64_t> bucket_fps_cuda_batch_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int bits)
{
    auto buf = pts_arr.request();
    if (buf.ndim != 3 || buf.shape[2] != 3)
        throw std::runtime_error("pts must be (B, N, 3) float32");
    const int Batch = (int)buf.shape[0];
    const int N = (int)buf.shape[1];
    const float* h_pts = (const float*)buf.ptr;
    if (Batch <= 0 || N <= 0)
        throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");

    auto result = py::array_t<int64_t>({Batch, n_samples});
    auto* out_ptr = (int64_t*)result.request().ptr;
    for (int b = 0; b < Batch; b++) {
        const float* pc = h_pts + (size_t)b * N * 3;
        py::array_t<float> pc_view(
            {N, 3},
            {3 * (py::ssize_t)sizeof(float), (py::ssize_t)sizeof(float)},
            pc,
            pts_arr);
        py::array_t<int64_t> idx = bucket_fps_cuda_py(
            pc_view, n_samples, curve, bucket_size, start_idx, bits);
        auto ibuf = idx.request();
        const int64_t* iptr = (const int64_t*)ibuf.ptr;
        std::copy(iptr, iptr + n_samples, out_ptr + (size_t)b * n_samples);
    }
    return result;
}

py::array_t<int64_t> bucket_fps_cuda_persistent_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int bits)
{
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = (int)buf.shape[0];
    const float* h_pts = (const float*)buf.ptr;
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bucket_size <= 0 || bucket_size % 32 != 0 || bucket_size > 1024)
        throw std::runtime_error("bucket_size must be a positive multiple of 32 and <= 1024");

    const bool use_hilbert = (curve == "hilbert");
    if (bits < 1 || bits > 10)
        throw std::runtime_error("curve bits must be in [1, 10]");
    if (!use_hilbert && curve != "morton")
        throw std::runtime_error("curve must be 'hilbert' or 'morton'");
    const int B = (N + bucket_size - 1) / bucket_size;
    const int SB_GROUP = 8;
    const int NumSB = (B + SB_GROUP - 1) / SB_GROUP;
    const int block = bucket_size;
    const size_t coop_smem = (size_t)block * sizeof(float) + (size_t)block * sizeof(int);

    float* d_pts = nullptr;
    uint32_t* d_codes = nullptr;
    int* d_order = nullptr;
    float *d_sx = nullptr, *d_sy = nullptr, *d_sz = nullptr;
    int* d_s2o = nullptr;
    float* d_sdm = nullptr;
    float *d_bmn_x = nullptr, *d_bmn_y = nullptr, *d_bmn_z = nullptr;
    float *d_bmx_x = nullptr, *d_bmx_y = nullptr, *d_bmx_z = nullptr, *d_bmax = nullptr;
    float *d_sb_mnx = nullptr, *d_sb_mny = nullptr, *d_sb_mnz = nullptr;
    float *d_sb_mxx = nullptr, *d_sb_mxy = nullptr, *d_sb_mxz = nullptr, *d_sb_bmax = nullptr;
    int* d_out = nullptr;
    float* d_ref = nullptr;
    cudaStream_t stream = nullptr;

    auto free_all = [&]() {
        if (stream) cudaStreamDestroy(stream);
        cudaFree(d_pts); cudaFree(d_codes); cudaFree(d_order);
        cudaFree(d_sx); cudaFree(d_sy); cudaFree(d_sz); cudaFree(d_s2o);
        cudaFree(d_sdm);
        cudaFree(d_bmn_x); cudaFree(d_bmn_y); cudaFree(d_bmn_z);
        cudaFree(d_bmx_x); cudaFree(d_bmx_y); cudaFree(d_bmx_z); cudaFree(d_bmax);
        cudaFree(d_sb_mnx); cudaFree(d_sb_mny); cudaFree(d_sb_mnz);
        cudaFree(d_sb_mxx); cudaFree(d_sb_mxy); cudaFree(d_sb_mxz); cudaFree(d_sb_bmax);
        cudaFree(d_out); cudaFree(d_ref);
    };

    try {
        cudaDeviceProp prop;
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        if (!prop.cooperativeLaunch)
            throw std::runtime_error("device does not support cooperative launch");

        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMalloc(&d_pts, (size_t)N * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_codes, (size_t)N * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_order, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sx, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sy, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sz, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s2o, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sdm, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_x, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_y, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_z, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_x, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_y, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_z, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmax, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mnx, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mny, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mnz, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxx, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxy, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxz, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_bmax, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ref, 3 * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_pts, h_pts, (size_t)N * 3 * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));

        float lo[3], hi[3];
        for (int d = 0; d < 3; d++) lo[d] = hi[d] = h_pts[d];
        for (int i = 1; i < N; i++) {
            for (int d = 0; d < 3; d++) {
                float v = h_pts[i * 3 + d];
                if (v < lo[d]) lo[d] = v;
                if (v > hi[d]) hi[d] = v;
            }
        }
        float span[3];
        for (int d = 0; d < 3; d++) {
            float sp = hi[d] - lo[d];
            span[d] = sp < 1e-9f ? 1e-9f : sp;
        }

        int th = 256;
        int bl = (N + th - 1) / th;
        encode_kernel<<<bl, th, 0, stream>>>(
            d_pts, d_codes, lo[0], lo[1], lo[2], span[0], span[1], span[2],
            N, bits, (int)use_hilbert);
        {
            thrust::device_ptr<uint32_t> t_c(d_codes);
            thrust::device_ptr<int> t_o(d_order);
            thrust::sequence(thrust::cuda::par.on(stream), t_o, t_o + N);
            thrust::sort_by_key(thrust::cuda::par.on(stream), t_c, t_c + N, t_o);
        }
        reorder_soa_kernel<<<bl, th, 0, stream>>>(
            d_pts, d_order, d_sx, d_sy, d_sz, d_s2o, N);

        int bbox_smem = (bucket_size / 32) * 6 * (int)sizeof(float);
        build_bbox_kernel<<<B, bucket_size, bbox_smem, stream>>>(
            d_sx, d_sy, d_sz, d_bmn_x, d_bmn_y, d_bmn_z,
            d_bmx_x, d_bmx_y, d_bmx_z, N, bucket_size);
        int sb_bl = (NumSB + th - 1) / th;
        build_sb_bbox_kernel<<<sb_bl, th, 0, stream>>>(
            d_bmn_x, d_bmn_y, d_bmn_z, d_bmx_x, d_bmx_y, d_bmx_z,
            d_sb_mnx, d_sb_mny, d_sb_mnz, d_sb_mxx, d_sb_mxy, d_sb_mxz,
            B, SB_GROUP, NumSB);
        CUDA_CHECK(cudaMemsetAsync(d_bmax, 0x7f, (size_t)B * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_sb_bmax, 0x7f, (size_t)NumSB * sizeof(float), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int> h_order(N);
        CUDA_CHECK(cudaMemcpy(h_order.data(), d_order, (size_t)N * sizeof(int),
                              cudaMemcpyDeviceToHost));
        int start_sorted = -1;
        for (int r = 0; r < N; r++) {
            if (h_order[r] == start_idx) {
                start_sorted = r;
                break;
            }
        }
        if (start_sorted < 0) throw std::runtime_error("start_idx not found");
        std::vector<float> h_sdm(N, 3.402823466e+38f);
        h_sdm[start_sorted] = -1.f;
        CUDA_CHECK(cudaMemcpy(d_sdm, h_sdm.data(), (size_t)N * sizeof(float),
                              cudaMemcpyHostToDevice));
        int b0 = start_sorted / bucket_size;
        int bs = b0 * bucket_size;
        int be = std::min(bs + bucket_size, N);
        float bmax_init = 0.f;
        for (int r = bs; r < be; r++) if (h_sdm[r] > bmax_init) bmax_init = h_sdm[r];
        CUDA_CHECK(cudaMemcpy(d_bmax + b0, &bmax_init, sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int> h_out_init(n_samples, 0);
        h_out_init[0] = start_idx;
        CUDA_CHECK(cudaMemcpy(d_out, h_out_init.data(), (size_t)n_samples * sizeof(int),
                              cudaMemcpyHostToDevice));
        float h_ref[3] = {
            h_pts[start_idx * 3 + 0],
            h_pts[start_idx * 3 + 1],
            h_pts[start_idx * 3 + 2],
        };
        CUDA_CHECK(cudaMemcpy(d_ref, h_ref, 3 * sizeof(float), cudaMemcpyHostToDevice));

        int active_blocks_per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks_per_sm, bucket_fps_persistent_kernel, block, coop_smem));
        int worker_blocks = active_blocks_per_sm * prop.multiProcessorCount;
        if (worker_blocks <= 0)
            throw std::runtime_error("cooperative persistent kernel has zero occupancy");
        if (worker_blocks > B) worker_blocks = B;

        int arg_n_samples = n_samples;
        int arg_N = N;
        int arg_bucket_size = bucket_size;
        int arg_B = B;
        int arg_SB_GROUP = SB_GROUP;
        int arg_NumSB = NumSB;
        void* args[] = {
            &d_sx, &d_sy, &d_sz, &d_sdm,
            &d_bmn_x, &d_bmn_y, &d_bmn_z, &d_bmx_x, &d_bmx_y, &d_bmx_z, &d_bmax,
            &d_sb_mnx, &d_sb_mny, &d_sb_mnz, &d_sb_mxx, &d_sb_mxy, &d_sb_mxz, &d_sb_bmax,
            &d_ref, &d_out, &d_s2o,
            &arg_n_samples, &arg_N, &arg_bucket_size, &arg_B, &arg_SB_GROUP, &arg_NumSB
        };
        CUDA_CHECK(cudaLaunchCooperativeKernel(
            (void*)bucket_fps_persistent_kernel, worker_blocks, block, args, coop_smem, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int> h_out(n_samples);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)n_samples * sizeof(int),
                              cudaMemcpyDeviceToHost));
        free_all();
        auto result = py::array_t<int64_t>(n_samples);
        auto* ptr = (int64_t*)result.request().ptr;
        for (int i = 0; i < n_samples; i++) ptr[i] = (int64_t)h_out[i];
        return result;
    } catch (...) {
        free_all();
        throw;
    }
}

py::dict bitexit_curve_fps_cuda_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int curve_bits, int bitexit_bits,
    bool collect_stats)
{
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = (int)buf.shape[0];
    const float* h_pts = (const float*)buf.ptr;
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bucket_size <= 0 || bucket_size % 32 != 0)
        throw std::runtime_error("bucket_size must be a positive multiple of 32");
    if (curve_bits < 1 || curve_bits > 10)
        throw std::runtime_error("curve_bits must be in [1, 10]");
    if (bitexit_bits < 1 || bitexit_bits > 20)
        throw std::runtime_error("bitexit_bits must be in [1, 20]");

    if (n_samples == 1) {
        auto out = py::array_t<int64_t>(1);
        auto* ptr = (int64_t*)out.request().ptr;
        ptr[0] = (int64_t)start_idx;
        py::dict d;
        d["indices"] = out;
        d["distance_evals"] = py::int_(0);
        d["full_distance_evals"] = (int64_t)N;
        d["candidate_points"] = py::int_(0);
        d["updated_buckets"] = py::int_(0);
        d["pruned_super_buckets"] = py::int_(0);
        d["pruned_buckets"] = py::int_(0);
        d["bucket_pruned_points"] = py::int_(0);
        d["bucket_prune_ratio"] = 0.0;
        d["bitexit_skips"] = py::int_(0);
        d["bitexit_skip_ratio"] = 0.0;
        d["total_prune_ratio"] = 0.0;
        d["preprocess_ms"] = 0.0;
        d["fps_ms"] = 0.0;
        d["total_ms"] = 0.0;
        d["curve_bits"] = curve_bits;
        d["bitexit_bits"] = bitexit_bits;
        d["kernel_mode"] = "fast_return";
        return d;
    }

    const bool use_hilbert = (curve == "hilbert");
    if (!use_hilbert && curve != "morton")
        throw std::runtime_error("curve must be 'hilbert' or 'morton'");

    auto t0 = std::chrono::high_resolution_clock::now();
    const int B = (N + bucket_size - 1) / bucket_size;
    const int SB_GROUP = 8;
    const int NumSB = (B + SB_GROUP - 1) / SB_GROUP;
    int argmax_threads = 32;
    while (argmax_threads < B || argmax_threads < bucket_size) argmax_threads <<= 1;
    if (argmax_threads > 1024) argmax_threads = 1024;
    const int smem_fused = bucket_size * (int)sizeof(float)
        + (int)sizeof(int)
        + 3 * bucket_size * (int)sizeof(unsigned int);
    const int smem_fast = (bucket_size + 1) * (int)sizeof(float);
    const int smem_argmax = 2 * argmax_threads * (int)sizeof(float);

    float lo[3], hi[3];
    for (int d = 0; d < 3; d++) lo[d] = hi[d] = h_pts[d];
    for (int i = 1; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            float v = h_pts[i * 3 + d];
            if (v < lo[d]) lo[d] = v;
            if (v > hi[d]) hi[d] = v;
        }
    }
    float span[3];
    for (int d = 0; d < 3; d++) {
        float sp = hi[d] - lo[d];
        span[d] = sp < 1e-9f ? 1e-9f : sp;
    }
    const int qgrid = (1 << bitexit_bits) - 1;
    float iso_span = std::max(std::max(span[0], span[1]), span[2]);
    iso_span = std::max(iso_span, 1e-9f);
    const float qscale = iso_span / (float)qgrid;
    const float inv_qscale = 1.0f / qscale;
    const float bound_scale_sq = qscale * qscale * 0.99f;
    auto t1 = std::chrono::high_resolution_clock::now();

    float* d_pts = nullptr;
    uint32_t* d_codes = nullptr;
    int* d_order = nullptr;
    float *d_sx = nullptr, *d_sy = nullptr, *d_sz = nullptr;
    int *d_s2o = nullptr, *d_qx = nullptr, *d_qy = nullptr, *d_qz = nullptr;
    float* d_sdm = nullptr;
    float *d_bmn_x = nullptr, *d_bmn_y = nullptr, *d_bmn_z = nullptr;
    float *d_bmx_x = nullptr, *d_bmx_y = nullptr, *d_bmx_z = nullptr, *d_bmax = nullptr;
    float *d_sb_mnx = nullptr, *d_sb_mny = nullptr, *d_sb_mnz = nullptr;
    float *d_sb_mxx = nullptr, *d_sb_mxy = nullptr, *d_sb_mxz = nullptr, *d_sb_bmax = nullptr;
    int* d_out = nullptr;
    float* d_ref = nullptr;
    int* d_qref = nullptr;
    unsigned long long *d_distance_evals = nullptr, *d_bitexit_skips = nullptr;
    unsigned long long *d_bucket_pruned_points = nullptr, *d_candidate_points = nullptr;
    cudaStream_t stream = nullptr;

    auto free_all = [&]() {
        if (stream) cudaStreamDestroy(stream);
        cudaFree(d_pts); cudaFree(d_codes); cudaFree(d_order);
        cudaFree(d_sx); cudaFree(d_sy); cudaFree(d_sz); cudaFree(d_s2o);
        cudaFree(d_qx); cudaFree(d_qy); cudaFree(d_qz);
        cudaFree(d_sdm);
        cudaFree(d_bmn_x); cudaFree(d_bmn_y); cudaFree(d_bmn_z);
        cudaFree(d_bmx_x); cudaFree(d_bmx_y); cudaFree(d_bmx_z); cudaFree(d_bmax);
        cudaFree(d_sb_mnx); cudaFree(d_sb_mny); cudaFree(d_sb_mnz);
        cudaFree(d_sb_mxx); cudaFree(d_sb_mxy); cudaFree(d_sb_mxz); cudaFree(d_sb_bmax);
        cudaFree(d_out); cudaFree(d_ref); cudaFree(d_qref);
        cudaFree(d_distance_evals); cudaFree(d_bitexit_skips);
        cudaFree(d_bucket_pruned_points); cudaFree(d_candidate_points);
    };

    try {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMalloc(&d_pts, (size_t)N * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_codes, (size_t)N * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_order, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sx, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sy, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sz, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s2o, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_qx, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_qy, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_qz, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sdm, (size_t)N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_x, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_y, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmn_z, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_x, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_y, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmx_z, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bmax, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mnx, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mny, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mnz, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxx, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxy, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_mxz, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb_bmax, (size_t)NumSB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ref, 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qref, 3 * sizeof(int)));
        if (collect_stats) {
            CUDA_CHECK(cudaMalloc(&d_distance_evals, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_bitexit_skips, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_bucket_pruned_points, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_candidate_points, sizeof(unsigned long long)));
        }

        CUDA_CHECK(cudaMemcpyAsync(d_pts, h_pts, (size_t)N * 3 * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        const int th = 256;
        const int bl = (N + th - 1) / th;
        encode_kernel<<<bl, th, 0, stream>>>(
            d_pts, d_codes, lo[0], lo[1], lo[2], span[0], span[1], span[2],
            N, curve_bits, (int)use_hilbert);
        {
            thrust::device_ptr<uint32_t> t_c(d_codes);
            thrust::device_ptr<int> t_o(d_order);
            thrust::sequence(thrust::cuda::par.on(stream), t_o, t_o + N);
            thrust::sort_by_key(thrust::cuda::par.on(stream), t_c, t_c + N, t_o);
        }
        reorder_soa_kernel<<<bl, th, 0, stream>>>(
            d_pts, d_order, d_sx, d_sy, d_sz, d_s2o, N);

        int bbox_smem = (bucket_size / 32) * 6 * (int)sizeof(float);
        build_bbox_kernel<<<B, bucket_size, bbox_smem, stream>>>(
            d_sx, d_sy, d_sz,
            d_bmn_x, d_bmn_y, d_bmn_z,
            d_bmx_x, d_bmx_y, d_bmx_z, N, bucket_size);
        int sb_bl = (NumSB + th - 1) / th;
        build_sb_bbox_kernel<<<sb_bl, th, 0, stream>>>(
            d_bmn_x, d_bmn_y, d_bmn_z, d_bmx_x, d_bmx_y, d_bmx_z,
            d_sb_mnx, d_sb_mny, d_sb_mnz, d_sb_mxx, d_sb_mxy, d_sb_mxz,
            B, SB_GROUP, NumSB);
        CUDA_CHECK(cudaMemsetAsync(d_bmax, 0x7f, (size_t)B * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_sb_bmax, 0x7f, (size_t)NumSB * sizeof(float), stream));
        if (collect_stats) {
            CUDA_CHECK(cudaMemsetAsync(d_distance_evals, 0, sizeof(unsigned long long), stream));
            CUDA_CHECK(cudaMemsetAsync(d_bitexit_skips, 0, sizeof(unsigned long long), stream));
            CUDA_CHECK(cudaMemsetAsync(d_bucket_pruned_points, 0, sizeof(unsigned long long), stream));
            CUDA_CHECK(cudaMemsetAsync(d_candidate_points, 0, sizeof(unsigned long long), stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int> h_order(N);
        CUDA_CHECK(cudaMemcpy(h_order.data(), d_order, (size_t)N * sizeof(int),
                              cudaMemcpyDeviceToHost));
        std::vector<int> h_qx(N), h_qy(N), h_qz(N);
        int start_sorted = -1;
        for (int r = 0; r < N; r++) {
            int orig = h_order[r];
            if (orig == start_idx) start_sorted = r;
            int q0 = (int)std::lrint((h_pts[orig * 3 + 0] - lo[0]) * inv_qscale);
            int q1 = (int)std::lrint((h_pts[orig * 3 + 1] - lo[1]) * inv_qscale);
            int q2 = (int)std::lrint((h_pts[orig * 3 + 2] - lo[2]) * inv_qscale);
            h_qx[r] = std::max(0, std::min(qgrid, q0));
            h_qy[r] = std::max(0, std::min(qgrid, q1));
            h_qz[r] = std::max(0, std::min(qgrid, q2));
        }
        if (start_sorted < 0) throw std::runtime_error("start_idx not found");
        CUDA_CHECK(cudaMemcpy(d_qx, h_qx.data(), (size_t)N * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qy, h_qy.data(), (size_t)N * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qz, h_qz.data(), (size_t)N * sizeof(int), cudaMemcpyHostToDevice));

        std::vector<float> h_sdm(N, 3.402823466e+38f);
        h_sdm[start_sorted] = -1.f;
        CUDA_CHECK(cudaMemcpy(d_sdm, h_sdm.data(), (size_t)N * sizeof(float),
                              cudaMemcpyHostToDevice));
        int b0 = start_sorted / bucket_size;
        int bs = b0 * bucket_size;
        int be = std::min(bs + bucket_size, N);
        float bmax_init = 0.f;
        for (int r = bs; r < be; r++) if (h_sdm[r] > bmax_init) bmax_init = h_sdm[r];
        CUDA_CHECK(cudaMemcpy(d_bmax + b0, &bmax_init, sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int> h_out_init(n_samples, 0);
        h_out_init[0] = start_idx;
        CUDA_CHECK(cudaMemcpy(d_out, h_out_init.data(), (size_t)n_samples * sizeof(int),
                              cudaMemcpyHostToDevice));
        float h_ref[3] = {
            h_pts[start_idx * 3 + 0],
            h_pts[start_idx * 3 + 1],
            h_pts[start_idx * 3 + 2],
        };
        int h_qref[3] = {h_qx[start_sorted], h_qy[start_sorted], h_qz[start_sorted]};
        CUDA_CHECK(cudaMemcpy(d_ref, h_ref, 3 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qref, h_qref, 3 * sizeof(int), cudaMemcpyHostToDevice));

        auto t2 = std::chrono::high_resolution_clock::now();
        for (int step = 1; step < n_samples; step++) {
            if (collect_stats) {
                bitexit_curve_update_kernel<<<B, bucket_size, smem_fused, stream>>>(
                    d_ref, d_qref, d_sx, d_sy, d_sz, d_qx, d_qy, d_qz, d_sdm,
                    d_bmn_x, d_bmn_y, d_bmn_z, d_bmx_x, d_bmx_y, d_bmx_z, d_bmax,
                    d_sb_mnx, d_sb_mny, d_sb_mnz, d_sb_mxx, d_sb_mxy, d_sb_mxz, d_sb_bmax,
                    bound_scale_sq, N, bucket_size, B, SB_GROUP,
                    d_distance_evals, d_bitexit_skips, d_bucket_pruned_points, d_candidate_points);
            } else {
                bitexit_curve_update_fast_kernel<<<B, bucket_size, smem_fast, stream>>>(
                    d_ref, d_qref, d_sx, d_sy, d_sz, d_qx, d_qy, d_qz, d_sdm,
                    d_bmn_x, d_bmn_y, d_bmn_z, d_bmx_x, d_bmx_y, d_bmx_z, d_bmax,
                    d_sb_mnx, d_sb_mny, d_sb_mnz, d_sb_mxx, d_sb_mxy, d_sb_mxz, d_sb_bmax,
                    bound_scale_sq, N, bucket_size, B, SB_GROUP);
            }
            bitexit_curve_argmax_kernel<<<1, argmax_threads, smem_argmax, stream>>>(
                d_bmax, d_sdm, d_sx, d_sy, d_sz, d_qx, d_qy, d_qz,
                d_ref, d_qref, d_out, d_s2o, d_sb_bmax,
                step, B, bucket_size, N, SB_GROUP);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t3 = std::chrono::high_resolution_clock::now();

        std::vector<int> h_out(n_samples);
        unsigned long long h_distance_evals = 0, h_bitexit_skips = 0;
        unsigned long long h_bucket_pruned_points = 0, h_candidate_points = 0;
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)n_samples * sizeof(int),
                              cudaMemcpyDeviceToHost));
        if (collect_stats) {
            CUDA_CHECK(cudaMemcpy(&h_distance_evals, d_distance_evals, sizeof(unsigned long long),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&h_bitexit_skips, d_bitexit_skips, sizeof(unsigned long long),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&h_bucket_pruned_points, d_bucket_pruned_points,
                                  sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&h_candidate_points, d_candidate_points,
                                  sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        }
        free_all();

        auto out = py::array_t<int64_t>(n_samples);
        auto* ptr = (int64_t*)out.request().ptr;
        for (int i = 0; i < n_samples; i++) ptr[i] = (int64_t)h_out[i];
        const int64_t full = (int64_t)N * (int64_t)n_samples;
        const double fps_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        const double preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const int64_t total_pruned = (int64_t)h_bucket_pruned_points + (int64_t)h_bitexit_skips;

        py::dict d;
        d["indices"] = out;
        d["distance_evals"] = (int64_t)h_distance_evals;
        d["full_distance_evals"] = full;
        d["candidate_points"] = (int64_t)h_candidate_points;
        d["updated_buckets"] = 0;
        d["pruned_super_buckets"] = 0;
        d["pruned_buckets"] = 0;
        d["bucket_pruned_points"] = (int64_t)h_bucket_pruned_points;
        d["bucket_prune_ratio"] = full > 0 ? (double)h_bucket_pruned_points / (double)full : 0.0;
        d["bitexit_skips"] = (int64_t)h_bitexit_skips;
        d["bitexit_skip_ratio"] = h_candidate_points > 0
            ? (double)h_bitexit_skips / (double)h_candidate_points : 0.0;
        d["total_prune_ratio"] = full > 0 ? (double)total_pruned / (double)full : 0.0;
        d["preprocess_ms"] = preprocess_ms;
        d["fps_ms"] = fps_ms;
        d["total_ms"] = preprocess_ms + fps_ms;
        d["curve_bits"] = curve_bits;
        d["bitexit_bits"] = bitexit_bits;
        d["kernel_mode"] = "multi_launch";
        return d;
    } catch (...) { free_all(); throw; }
}

py::dict bitexit_v2_curve_fps_cuda_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int curve_bits, int bitexit_bits,
    bool collect_stats)
{
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = (int)buf.shape[0];
    const float* h_pts = (const float*)buf.ptr;
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bucket_size <= 0 || bucket_size % 32 != 0)
        throw std::runtime_error("bucket_size must be a positive multiple of 32");
    if (curve_bits < 1 || curve_bits > 10)
        throw std::runtime_error("curve_bits must be in [1, 10]");
    if (bitexit_bits < 1 || bitexit_bits > 20)
        throw std::runtime_error("bitexit_bits must be in [1, 20]");

    const bool use_hilbert = (curve == "hilbert");
    if (!use_hilbert && curve != "morton")
        throw std::runtime_error("curve must be 'hilbert' or 'morton'");

    auto t0 = std::chrono::high_resolution_clock::now();
    const int B = (N + bucket_size - 1) / bucket_size;
    const int SB_GROUP = 8;
    const int NumSB = (B + SB_GROUP - 1) / SB_GROUP;
    int argmax_threads = 32;
    while (argmax_threads < B || argmax_threads < bucket_size) argmax_threads <<= 1;
    if (argmax_threads > 1024) argmax_threads = 1024;
    const int smem_update_nostats = bucket_size * (int)sizeof(long long)
        + bucket_size * (int)sizeof(int)
        + (int)sizeof(int);
    const int smem_update_stats = smem_update_nostats
        + 2 * bucket_size * (int)sizeof(unsigned int);
    const int smem_argmax = argmax_threads * (int)sizeof(long long)
        + argmax_threads * (int)sizeof(int);

    float lo[3], hi[3];
    for (int d = 0; d < 3; d++) lo[d] = hi[d] = h_pts[d];
    for (int i = 1; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            float v = h_pts[i * 3 + d];
            if (v < lo[d]) lo[d] = v;
            if (v > hi[d]) hi[d] = v;
        }
    }
    float span[3];
    for (int d = 0; d < 3; d++) {
        float sp = hi[d] - lo[d];
        span[d] = sp < 1e-9f ? 1e-9f : sp;
    }
    float iso_span = std::max(std::max(span[0], span[1]), span[2]);
    iso_span = std::max(iso_span, 1e-9f);
    auto t1 = std::chrono::high_resolution_clock::now();

    struct BitExitV2CurveCUDAWorkspace {
        float* d_pts = nullptr;
        uint32_t* d_codes = nullptr;
        int* d_order = nullptr;
        int* d_s2o = nullptr;
        int* d_uqx = nullptr;
        int* d_uqy = nullptr;
        int* d_uqz = nullptr;
        int* d_qx = nullptr;
        int* d_qy = nullptr;
        int* d_qz = nullptr;
        long long* d_sdm = nullptr;
        int4* d_bmn = nullptr;
        int4* d_bmx = nullptr;
        long long* d_bmax = nullptr;
        int* d_bbest_idx = nullptr;
        int4* d_sb_mn = nullptr;
        int4* d_sb_mx = nullptr;
        long long* d_sb_bmax = nullptr;
        int* d_out = nullptr;
        int* d_qref = nullptr;
        unsigned long long* d_bitexit_skips = nullptr;
        unsigned long long* d_bucket_pruned_points = nullptr;
        unsigned long long* d_candidate_points = nullptr;
        cudaStream_t stream = nullptr;
        int n_cap = 0;
        int b_cap = 0;
        int sb_cap = 0;
        int samples_cap = 0;
        bool has_stats = false;

        ~BitExitV2CurveCUDAWorkspace() { release(); }

        void release() {
            if (stream) cudaStreamDestroy(stream);
            stream = nullptr;
            cudaFree(d_pts); d_pts = nullptr;
            cudaFree(d_codes); d_codes = nullptr;
            cudaFree(d_order); d_order = nullptr;
            cudaFree(d_s2o); d_s2o = nullptr;
            cudaFree(d_uqx); d_uqx = nullptr;
            cudaFree(d_uqy); d_uqy = nullptr;
            cudaFree(d_uqz); d_uqz = nullptr;
            cudaFree(d_qx); d_qx = nullptr;
            cudaFree(d_qy); d_qy = nullptr;
            cudaFree(d_qz); d_qz = nullptr;
            cudaFree(d_sdm); d_sdm = nullptr;
            cudaFree(d_bmn); d_bmn = nullptr;
            cudaFree(d_bmx); d_bmx = nullptr;
            cudaFree(d_bmax); d_bmax = nullptr;
            cudaFree(d_bbest_idx); d_bbest_idx = nullptr;
            cudaFree(d_sb_mn); d_sb_mn = nullptr;
            cudaFree(d_sb_mx); d_sb_mx = nullptr;
            cudaFree(d_sb_bmax); d_sb_bmax = nullptr;
            cudaFree(d_out); d_out = nullptr;
            cudaFree(d_qref); d_qref = nullptr;
            cudaFree(d_bitexit_skips); d_bitexit_skips = nullptr;
            cudaFree(d_bucket_pruned_points); d_bucket_pruned_points = nullptr;
            cudaFree(d_candidate_points); d_candidate_points = nullptr;
            n_cap = 0;
            b_cap = 0;
            sb_cap = 0;
            samples_cap = 0;
            has_stats = false;
        }

        void ensure(int n, int buckets, int super_buckets, int n_samples, bool need_stats) {
            if (!stream) CUDA_CHECK(cudaStreamCreate(&stream));
            if (n > n_cap) {
                cudaFree(d_pts); d_pts = nullptr;
                cudaFree(d_codes); d_codes = nullptr;
                cudaFree(d_order); d_order = nullptr;
                cudaFree(d_s2o); d_s2o = nullptr;
                cudaFree(d_uqx); d_uqx = nullptr;
                cudaFree(d_uqy); d_uqy = nullptr;
                cudaFree(d_uqz); d_uqz = nullptr;
                cudaFree(d_qx); d_qx = nullptr;
                cudaFree(d_qy); d_qy = nullptr;
                cudaFree(d_qz); d_qz = nullptr;
                cudaFree(d_sdm); d_sdm = nullptr;
                CUDA_CHECK(cudaMalloc(&d_pts, (size_t)n * 3 * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_codes, (size_t)n * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_order, (size_t)n * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_s2o, (size_t)n * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_uqx, (size_t)n * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_uqy, (size_t)n * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_uqz, (size_t)n * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_qx, (size_t)n * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_qy, (size_t)n * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_qz, (size_t)n * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_sdm, (size_t)n * sizeof(long long)));
                n_cap = n;
            }
            if (buckets > b_cap) {
                cudaFree(d_bmn); d_bmn = nullptr;
                cudaFree(d_bmx); d_bmx = nullptr;
                cudaFree(d_bmax); d_bmax = nullptr;
                cudaFree(d_bbest_idx); d_bbest_idx = nullptr;
                CUDA_CHECK(cudaMalloc(&d_bmn, (size_t)buckets * sizeof(int4)));
                CUDA_CHECK(cudaMalloc(&d_bmx, (size_t)buckets * sizeof(int4)));
                CUDA_CHECK(cudaMalloc(&d_bmax, (size_t)buckets * sizeof(long long)));
                CUDA_CHECK(cudaMalloc(&d_bbest_idx, (size_t)buckets * sizeof(int)));
                b_cap = buckets;
            }
            if (super_buckets > sb_cap) {
                cudaFree(d_sb_mn); d_sb_mn = nullptr;
                cudaFree(d_sb_mx); d_sb_mx = nullptr;
                cudaFree(d_sb_bmax); d_sb_bmax = nullptr;
                CUDA_CHECK(cudaMalloc(&d_sb_mn, (size_t)super_buckets * sizeof(int4)));
                CUDA_CHECK(cudaMalloc(&d_sb_mx, (size_t)super_buckets * sizeof(int4)));
                CUDA_CHECK(cudaMalloc(&d_sb_bmax, (size_t)super_buckets * sizeof(long long)));
                sb_cap = super_buckets;
            }
            if (n_samples > samples_cap) {
                cudaFree(d_out); d_out = nullptr;
                CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
                samples_cap = n_samples;
            }
            if (!d_qref) CUDA_CHECK(cudaMalloc(&d_qref, 3 * sizeof(int)));
            if (need_stats && !has_stats) {
                CUDA_CHECK(cudaMalloc(&d_bitexit_skips, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMalloc(&d_bucket_pruned_points, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMalloc(&d_candidate_points, sizeof(unsigned long long)));
                has_stats = true;
            }
        }
    };
    static BitExitV2CurveCUDAWorkspace workspace;

    try {
        workspace.ensure(N, B, NumSB, n_samples, collect_stats);
        cudaStream_t stream = workspace.stream;
        CUDA_CHECK(cudaMemcpyAsync(workspace.d_pts, h_pts, (size_t)N * 3 * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));

        int th = 256;
        int bl = (N + th - 1) / th;
        encode_quantize_kernel<<<bl, th, 0, stream>>>(
            workspace.d_pts, workspace.d_codes,
            workspace.d_uqx, workspace.d_uqy, workspace.d_uqz,
            lo[0], lo[1], lo[2], iso_span,
            N, curve_bits, bitexit_bits, (int)use_hilbert);
        {
            thrust::device_ptr<uint32_t> t_c(workspace.d_codes);
            thrust::device_ptr<int> t_o(workspace.d_order);
            thrust::sequence(thrust::cuda::par.on(stream), t_o, t_o + N);
            thrust::sort_by_key(thrust::cuda::par.on(stream), t_c, t_c + N, t_o);
        }

        reorder_quantized_soa_from_prequantized_kernel<<<bl, th, 0, stream>>>(
            workspace.d_uqx, workspace.d_uqy, workspace.d_uqz,
            workspace.d_order,
            workspace.d_qx, workspace.d_qy, workspace.d_qz, workspace.d_s2o,
            N);
        int bbox_int_smem = 6 * bucket_size * (int)sizeof(int);
        build_bbox_int_kernel<<<B, bucket_size, bbox_int_smem, stream>>>(
            workspace.d_qx, workspace.d_qy, workspace.d_qz,
            workspace.d_bmn, workspace.d_bmx,
            N, bucket_size);
        int sb_bl = (NumSB + th - 1) / th;
        build_sb_bbox_int_kernel<<<sb_bl, th, 0, stream>>>(
            workspace.d_bmn, workspace.d_bmx,
            workspace.d_sb_mn, workspace.d_sb_mx,
            B, SB_GROUP, NumSB);
        const long long INF = 0x1fffffffffffffffLL;
        fill_long_long_kernel<<<bl, th, 0, stream>>>(workspace.d_sdm, N, INF);
        fill_long_long_kernel<<<(B + th - 1) / th, th, 0, stream>>>(workspace.d_bmax, B, INF);
        fill_long_long_kernel<<<(NumSB + th - 1) / th, th, 0, stream>>>(workspace.d_sb_bmax, NumSB, INF);
        CUDA_CHECK(cudaMemsetAsync(workspace.d_out, 0, (size_t)n_samples * sizeof(int), stream));
        init_bitexit_v2_curve_state_kernel<<<bl, th, 0, stream>>>(
            workspace.d_s2o, workspace.d_qx, workspace.d_qy, workspace.d_qz,
            N, start_idx, workspace.d_sdm, workspace.d_qref, workspace.d_out);
        if (collect_stats) {
            CUDA_CHECK(cudaMemsetAsync(workspace.d_bitexit_skips, 0, sizeof(unsigned long long), stream));
            CUDA_CHECK(cudaMemsetAsync(workspace.d_bucket_pruned_points, 0, sizeof(unsigned long long), stream));
            CUDA_CHECK(cudaMemsetAsync(workspace.d_candidate_points, 0, sizeof(unsigned long long), stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto t2 = std::chrono::high_resolution_clock::now();
        for (int step = 1; step < n_samples; step++) {
            if (collect_stats) {
                bitexit_v2_curve_update_kernel<true><<<B, bucket_size, smem_update_stats, stream>>>(
                    workspace.d_qref, workspace.d_qx, workspace.d_qy, workspace.d_qz,
                    workspace.d_s2o, workspace.d_sdm,
                    workspace.d_bmn, workspace.d_bmx,
                    workspace.d_bmax, workspace.d_bbest_idx,
                    workspace.d_sb_mn, workspace.d_sb_mx, workspace.d_sb_bmax,
                    N, bucket_size, SB_GROUP,
                    workspace.d_bitexit_skips, workspace.d_bucket_pruned_points, workspace.d_candidate_points);
            } else {
                bitexit_v2_curve_update_kernel<false><<<B, bucket_size, smem_update_nostats, stream>>>(
                    workspace.d_qref, workspace.d_qx, workspace.d_qy, workspace.d_qz,
                    workspace.d_s2o, workspace.d_sdm,
                    workspace.d_bmn, workspace.d_bmx,
                    workspace.d_bmax, workspace.d_bbest_idx,
                    workspace.d_sb_mn, workspace.d_sb_mx, workspace.d_sb_bmax,
                    N, bucket_size, SB_GROUP,
                    nullptr, nullptr, nullptr);
            }
            bitexit_v2_curve_argmax_kernel<<<1, argmax_threads, smem_argmax, stream>>>(
                workspace.d_bmax, workspace.d_bbest_idx, workspace.d_sdm,
                workspace.d_qx, workspace.d_qy, workspace.d_qz,
                workspace.d_s2o, workspace.d_qref, workspace.d_out, workspace.d_sb_bmax,
                step, B, bucket_size, N, SB_GROUP);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t3 = std::chrono::high_resolution_clock::now();

        std::vector<int> h_out(n_samples);
        unsigned long long h_bitexit_skips = 0, h_bucket_pruned_points = 0, h_candidate_points = 0;
        CUDA_CHECK(cudaMemcpy(h_out.data(), workspace.d_out, (size_t)n_samples * sizeof(int), cudaMemcpyDeviceToHost));
        if (collect_stats) {
            CUDA_CHECK(cudaMemcpy(&h_bitexit_skips, workspace.d_bitexit_skips, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&h_bucket_pruned_points, workspace.d_bucket_pruned_points, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&h_candidate_points, workspace.d_candidate_points, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        }

        auto out = py::array_t<int64_t>(n_samples);
        auto* ptr = (int64_t*)out.request().ptr;
        for (int i = 0; i < n_samples; i++) ptr[i] = (int64_t)h_out[i];
        const int64_t full = (int64_t)N * (int64_t)n_samples;
        const double fps_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        const double preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const int64_t total_pruned = (int64_t)h_bucket_pruned_points + (int64_t)h_bitexit_skips;

        py::dict d;
        d["indices"] = out;
        d["distance_evals"] = py::int_(0);
        d["full_distance_evals"] = full;
        d["candidate_points"] = (int64_t)h_candidate_points;
        d["updated_buckets"] = py::int_(0);
        d["pruned_super_buckets"] = py::int_(0);
        d["pruned_buckets"] = py::int_(0);
        d["bucket_pruned_points"] = (int64_t)h_bucket_pruned_points;
        d["bucket_prune_ratio"] = full > 0 ? (double)h_bucket_pruned_points / (double)full : 0.0;
        d["bitexit_skips"] = (int64_t)h_bitexit_skips;
        d["bitexit_skip_ratio"] = h_candidate_points > 0
            ? (double)h_bitexit_skips / (double)h_candidate_points : 0.0;
        d["total_prune_ratio"] = full > 0 ? (double)total_pruned / (double)full : 0.0;
        d["preprocess_ms"] = preprocess_ms;
        d["fps_ms"] = fps_ms;
        d["total_ms"] = preprocess_ms + fps_ms;
        d["curve_bits"] = curve_bits;
        d["bitexit_bits"] = bitexit_bits;
        d["kernel_mode"] = "multi_launch";
        return d;
    } catch (...) { throw; }
}

torch::Tensor bitexit_v2_curve_fps_cuda_tensor(
    torch::Tensor pts,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int curve_bits, int bitexit_bits)
{
    if (!pts.is_cuda()) throw std::runtime_error("pts tensor must be CUDA");
    if (pts.scalar_type() != at::ScalarType::Float) throw std::runtime_error("pts tensor must be float32");
    if (pts.dim() != 2 || pts.size(1) != 3) throw std::runtime_error("pts tensor must have shape (N, 3)");
    auto q = pts.contiguous();
    const int N = (int)q.size(0);
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N) throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N) throw std::runtime_error("start_idx out of range");
    if (bucket_size <= 0 || bucket_size % 32 != 0) throw std::runtime_error("bucket_size must be a positive multiple of 32");
    if (curve_bits < 1 || curve_bits > 10) throw std::runtime_error("curve_bits must be in [1, 10]");
    if (bitexit_bits < 1 || bitexit_bits > 20) throw std::runtime_error("bitexit_bits must be in [1, 20]");
    const bool use_hilbert = (curve == "hilbert");
    if (!use_hilbert && curve != "morton") throw std::runtime_error("curve must be 'hilbert' or 'morton'");

    c10::cuda::CUDAGuard device_guard(q.device());
    if (n_samples == 1) {
        auto out_tensor = torch::empty({1}, torch::TensorOptions().dtype(torch::kInt64).device(q.device()));
        const int64_t h_start = (int64_t)start_idx;
        CUDA_CHECK(cudaMemcpy(out_tensor.data_ptr<int64_t>(), &h_start, sizeof(int64_t), cudaMemcpyHostToDevice));
        return out_tensor;
    }
    const int B = (N + bucket_size - 1) / bucket_size;
    const int SB_GROUP = 8;
    const int NumSB = (B + SB_GROUP - 1) / SB_GROUP;
    int argmax_threads = 32;
    while (argmax_threads < B || argmax_threads < bucket_size) argmax_threads <<= 1;
    if (argmax_threads > 1024) argmax_threads = 1024;
    const int smem_update_nostats = bucket_size * (int)sizeof(long long)
        + bucket_size * (int)sizeof(int)
        + (int)sizeof(int);
    const int smem_argmax = argmax_threads * (int)sizeof(long long)
        + argmax_threads * (int)sizeof(int);

    const int th = 256;
    const int bl = (N + th - 1) / th;
    uint32_t* d_codes = nullptr; int* d_order = nullptr; int* d_s2o = nullptr;
    int* d_uqx = nullptr; int* d_uqy = nullptr; int* d_uqz = nullptr;
    int* d_qx = nullptr; int* d_qy = nullptr; int* d_qz = nullptr;
    long long* d_sdm = nullptr; int4* d_bmn = nullptr; int4* d_bmx = nullptr;
    long long* d_bmax = nullptr; int* d_bbest_idx = nullptr;
    int4* d_sb_mn = nullptr; int4* d_sb_mx = nullptr; long long* d_sb_bmax = nullptr;
    int* d_out = nullptr; int* d_qref = nullptr;
    float* d_bounds = nullptr; float* d_bounds_partial = nullptr;
    cudaStream_t stream = nullptr;
    auto out_tensor = torch::empty({n_samples}, torch::TensorOptions().dtype(torch::kInt64).device(q.device()));

    auto free_all = [&]() {
        if (stream) cudaStreamDestroy(stream);
        cudaFree(d_codes); cudaFree(d_order); cudaFree(d_s2o);
        cudaFree(d_uqx); cudaFree(d_uqy); cudaFree(d_uqz);
        cudaFree(d_qx); cudaFree(d_qy); cudaFree(d_qz); cudaFree(d_sdm);
        cudaFree(d_bmn); cudaFree(d_bmx); cudaFree(d_bmax); cudaFree(d_bbest_idx);
        cudaFree(d_sb_mn); cudaFree(d_sb_mx); cudaFree(d_sb_bmax);
        cudaFree(d_out); cudaFree(d_qref);
        cudaFree(d_bounds); cudaFree(d_bounds_partial);
    };

    try {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMalloc(&d_codes, (size_t)N * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_order, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_s2o, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_uqx, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_uqy, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_uqz, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_qx, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_qy, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_qz, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sdm, (size_t)N * sizeof(long long)));
        CUDA_CHECK(cudaMalloc(&d_bmn, (size_t)B * sizeof(int4)));
        CUDA_CHECK(cudaMalloc(&d_bmx, (size_t)B * sizeof(int4)));
        CUDA_CHECK(cudaMalloc(&d_bmax, (size_t)B * sizeof(long long)));
        CUDA_CHECK(cudaMalloc(&d_bbest_idx, (size_t)B * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sb_mn, (size_t)NumSB * sizeof(int4)));
        CUDA_CHECK(cudaMalloc(&d_sb_mx, (size_t)NumSB * sizeof(int4)));
        CUDA_CHECK(cudaMalloc(&d_sb_bmax, (size_t)NumSB * sizeof(long long)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)n_samples * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_qref, 3 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_bounds, 6 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bounds_partial, (size_t)bl * 6 * sizeof(float)));

        const float* d_pts = q.data_ptr<float>();
        int bounds_smem = 6 * th * (int)sizeof(float);
        bounds_partial_kernel<<<bl, th, bounds_smem, stream>>>(d_pts, d_bounds_partial, N);
        bounds_finalize_kernel<<<1, th, bounds_smem, stream>>>(d_bounds_partial, d_bounds, bl);
        encode_quantize_kernel_from_bounds<<<bl, th, 0, stream>>>(
            d_pts, d_codes, d_uqx, d_uqy, d_uqz, d_bounds,
            N, curve_bits, bitexit_bits, (int)use_hilbert);
        {
            thrust::device_ptr<uint32_t> t_c(d_codes);
            thrust::device_ptr<int> t_o(d_order);
            thrust::sequence(thrust::cuda::par.on(stream), t_o, t_o + N);
            thrust::sort_by_key(thrust::cuda::par.on(stream), t_c, t_c + N, t_o);
        }
        reorder_quantized_soa_from_prequantized_kernel<<<bl, th, 0, stream>>>(
            d_uqx, d_uqy, d_uqz, d_order, d_qx, d_qy, d_qz, d_s2o, N);
        int bbox_int_smem = 6 * bucket_size * (int)sizeof(int);
        build_bbox_int_kernel<<<B, bucket_size, bbox_int_smem, stream>>>(d_qx, d_qy, d_qz, d_bmn, d_bmx, N, bucket_size);
        build_sb_bbox_int_kernel<<<(NumSB + th - 1) / th, th, 0, stream>>>(d_bmn, d_bmx, d_sb_mn, d_sb_mx, B, SB_GROUP, NumSB);
        const long long INF = 0x1fffffffffffffffLL;
        fill_long_long_kernel<<<bl, th, 0, stream>>>(d_sdm, N, INF);
        fill_long_long_kernel<<<(B + th - 1) / th, th, 0, stream>>>(d_bmax, B, INF);
        fill_long_long_kernel<<<(NumSB + th - 1) / th, th, 0, stream>>>(d_sb_bmax, NumSB, INF);
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, (size_t)n_samples * sizeof(int), stream));
        init_bitexit_v2_curve_state_kernel<<<bl, th, 0, stream>>>(d_s2o, d_qx, d_qy, d_qz, N, start_idx, d_sdm, d_qref, d_out);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaDeviceProp prop;
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        int active_blocks_per_sm = 0;
        if (prop.cooperativeLaunch) {
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active_blocks_per_sm, bitexit_v2_curve_persistent_kernel, bucket_size, smem_update_nostats));
        }
        const bool use_coop = prop.cooperativeLaunch && active_blocks_per_sm > 0 && B <= 128;
        if (use_coop) {
            int worker_blocks = active_blocks_per_sm * prop.multiProcessorCount;
            if (worker_blocks > B) worker_blocks = B;
            int arg_n_samples = n_samples;
            int arg_N = N;
            int arg_bucket_size = bucket_size;
            int arg_B = B;
            int arg_SB_GROUP = SB_GROUP;
            int arg_NumSB = NumSB;
            void* args[] = {
                &d_qx, &d_qy, &d_qz, &d_s2o, &d_sdm,
                &d_bmn, &d_bmx, &d_bmax, &d_bbest_idx,
                &d_sb_mn, &d_sb_mx, &d_sb_bmax,
                &d_qref, &d_out,
                &arg_n_samples, &arg_N, &arg_bucket_size, &arg_B, &arg_SB_GROUP, &arg_NumSB
            };
            CUDA_CHECK(cudaLaunchCooperativeKernel(
                (void*)bitexit_v2_curve_persistent_kernel,
                worker_blocks, bucket_size, args, smem_update_nostats, stream));
        } else {
            for (int step = 1; step < n_samples; step++) {
                bitexit_v2_curve_update_kernel<false><<<B, bucket_size, smem_update_nostats, stream>>>(
                    d_qref, d_qx, d_qy, d_qz, d_s2o, d_sdm, d_bmn, d_bmx, d_bmax, d_bbest_idx,
                    d_sb_mn, d_sb_mx, d_sb_bmax, N, bucket_size, SB_GROUP, nullptr, nullptr, nullptr);
                bitexit_v2_curve_argmax_kernel<<<1, argmax_threads, smem_argmax, stream>>>(
                    d_bmax, d_bbest_idx, d_sdm, d_qx, d_qy, d_qz, d_s2o, d_qref, d_out, d_sb_bmax,
                    step, B, bucket_size, N, SB_GROUP);
            }
        }
        int_to_int64_kernel<<<(n_samples + th - 1) / th, th, 0, stream>>>(d_out, out_tensor.data_ptr<int64_t>(), n_samples);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        free_all();
        return out_tensor;
    } catch (...) {
        free_all();
        throw;
    }
}

static PNNPUHFPSCudaResult pnnpu_hfps_cuda_impl(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    std::tuple<int, int, int> grid_size,
    int sparse_factor,
    int start_idx,
    py::object xyz_min_obj,
    py::object xyz_max_obj,
    int bits)
{
    auto t_total0 = std::chrono::high_resolution_clock::now();
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = (int)buf.shape[0];
    const float* pts = (const float*)buf.ptr;
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 0 || n_samples > N)
        throw std::runtime_error("n_samples out of range [0, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (sparse_factor <= 0)
        throw std::runtime_error("sparse_factor must be positive");
    if (N % sparse_factor != 0)
        throw std::runtime_error("Strict PNNPU-HFPS expects N divisible by sparse_factor");
    if (n_samples % sparse_factor != 0)
        throw std::runtime_error("Strict PNNPU-HFPS expects n_samples divisible by sparse_factor");

    int bx, by, bz;
    std::tie(bx, by, bz) = grid_size;
    if (bx <= 0 || by <= 0 || bz <= 0)
        throw std::runtime_error("grid_size entries must be positive");
    const int num_blocks = bx * by * bz;

    float lo[3], hi[3];
    if (!xyz_min_obj.is_none()) {
        auto arr = py::array_t<float, py::array::c_style | py::array::forcecast>(xyz_min_obj);
        auto req = arr.request();
        if (req.ndim != 1 || req.shape[0] != 3)
            throw std::runtime_error("xyz_min must be shape (3,)");
        const float* p = (const float*)req.ptr;
        for (int d = 0; d < 3; d++) lo[d] = p[d];
    } else {
        lo[0] = pts[0]; lo[1] = pts[1]; lo[2] = pts[2];
        for (int i = 1; i < N; i++) {
            for (int d = 0; d < 3; d++) lo[d] = std::min(lo[d], pts[i * 3 + d]);
        }
    }
    if (!xyz_max_obj.is_none()) {
        auto arr = py::array_t<float, py::array::c_style | py::array::forcecast>(xyz_max_obj);
        auto req = arr.request();
        if (req.ndim != 1 || req.shape[0] != 3)
            throw std::runtime_error("xyz_max must be shape (3,)");
        const float* p = (const float*)req.ptr;
        for (int d = 0; d < 3; d++) hi[d] = p[d];
    } else {
        hi[0] = pts[0]; hi[1] = pts[1]; hi[2] = pts[2];
        for (int i = 1; i < N; i++) {
            for (int d = 0; d < 3; d++) hi[d] = std::max(hi[d], pts[i * 3 + d]);
        }
    }

    float denom[3];
    for (int d = 0; d < 3; d++) denom[d] = std::max(hi[d] - lo[d], 1e-12f);
    auto t_part0 = std::chrono::high_resolution_clock::now();
    const int sparse_N = N / sparse_factor;
    std::vector<int> block_id(N);
    std::vector<int> block_count(num_blocks, 0);
    std::vector<float> sparse_pts((size_t)sparse_N * 3);
    for (int i = 0; i < N; i++) {
        int cx = (int)std::floor((pts[i * 3 + 0] - lo[0]) / denom[0] * (float)bx);
        int cy = (int)std::floor((pts[i * 3 + 1] - lo[1]) / denom[1] * (float)by);
        int cz = (int)std::floor((pts[i * 3 + 2] - lo[2]) / denom[2] * (float)bz);
        cx = std::max(0, std::min(bx - 1, cx));
        cy = std::max(0, std::min(by - 1, cy));
        cz = std::max(0, std::min(bz - 1, cz));
        int bid = cx * (by * bz) + cy * bz + cz;
        block_id[i] = bid;
        block_count[bid]++;
        if (i % sparse_factor == 0) {
            int si = i / sparse_factor;
            sparse_pts[(size_t)si * 3 + 0] = pts[(size_t)i * 3 + 0];
            sparse_pts[(size_t)si * 3 + 1] = pts[(size_t)i * 3 + 1];
            sparse_pts[(size_t)si * 3 + 2] = pts[(size_t)i * 3 + 2];
        }
    }

    auto t_part1 = std::chrono::high_resolution_clock::now();

    const int coarse_npoint = n_samples / sparse_factor;
    VanillaFPSCUDAWorkspace coarse_workspace;
    ScopedCudaPtr<float> d_sparse_pts;
    CUDA_CHECK(cudaMalloc(&d_sparse_pts.ptr, (size_t)sparse_N * 3 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(
        d_sparse_pts.ptr,
        sparse_pts.data(),
        (size_t)sparse_N * 3 * sizeof(float),
        cudaMemcpyHostToDevice));
    VanillaFPSCUDAResult coarse_result =
        vanilla_fps_cuda_impl_device_raw(
            d_sparse_pts.ptr,
            sparse_N,
            coarse_npoint,
            start_idx % sparse_N,
            &coarse_workspace);
    const int64_t* coarse_local = coarse_result.indices.data();

    std::vector<int> quota(num_blocks, 0);
    for (int i = 0; i < coarse_npoint; i++) {
        int g = (int)coarse_local[i] * sparse_factor;
        quota[block_id[g]] += sparse_factor;
    }

    int quota_sum = 0;
    for (int b = 0; b < num_blocks; b++) {
        quota_sum += quota[b];
        if (quota[b] > block_count[b])
            throw std::runtime_error("Strict PNNPU-HFPS quota exceeds block capacity");
    }
    if (quota_sum != n_samples)
        throw std::runtime_error("Internal PNNPU-HFPS quota mismatch");

    auto t_reorder0 = std::chrono::high_resolution_clock::now();
    std::vector<int> block_offsets(num_blocks + 1, 0);
    for (int b = 0; b < num_blocks; b++) block_offsets[b + 1] = block_offsets[b] + block_count[b];
    std::vector<int> block_write = block_offsets;
    std::vector<int> reordered_orig_idx(N);
    std::vector<float> reordered_pts((size_t)N * 3);
    for (int i = 0; i < N; i++) {
        int bid = block_id[i];
        int dst = block_write[bid]++;
        reordered_orig_idx[dst] = i;
        reordered_pts[(size_t)dst * 3 + 0] = pts[(size_t)i * 3 + 0];
        reordered_pts[(size_t)dst * 3 + 1] = pts[(size_t)i * 3 + 1];
        reordered_pts[(size_t)dst * 3 + 2] = pts[(size_t)i * 3 + 2];
    }
    auto t_reorder1 = std::chrono::high_resolution_clock::now();
    std::map<std::pair<int, int>, std::vector<int>> local_groups;
    for (int b = 0; b < num_blocks; b++) {
        int nb = quota[b];
        if (nb == 0) continue;
        local_groups[{block_count[b], nb}].push_back(b);
    }

    double local_preprocess_ms = 0.0;
    double local_fps_ms = 0.0;
    int selected_offset = 0;
    std::vector<int64_t> selected(n_samples);
    for (const auto& kv : local_groups) {
        int count = kv.first.first;
        int nb = kv.first.second;
        const std::vector<int>& group_blocks = kv.second;
        int B = (int)group_blocks.size();
        std::vector<float> group_pts((size_t)B * count * 3);
        for (int gi = 0; gi < B; gi++) {
            int begin = block_offsets[group_blocks[gi]];
            std::copy_n(
                reordered_pts.data() + (size_t)begin * 3,
                (size_t)count * 3,
                group_pts.data() + (size_t)gi * count * 3);
        }

        VanillaFPSBatchCUDAResult batch_result =
            vanilla_fps_cuda_batch_impl_raw(group_pts.data(), B, count, nb, 0);
        local_preprocess_ms += batch_result.preprocess_ms;
        local_fps_ms += batch_result.fps_ms;
        for (int gi = 0; gi < B; gi++) {
            int begin = block_offsets[group_blocks[gi]];
            for (int i = 0; i < nb; i++) {
                int local_idx = batch_result.indices[(size_t)gi * nb + i];
                selected[selected_offset++] = (int64_t)reordered_orig_idx[begin + local_idx];
            }
        }
    }

    if (selected_offset != n_samples)
        throw std::runtime_error("Internal PNNPU-HFPS selection size mismatch");

    CUDA_CHECK(cudaDeviceSynchronize());

    auto t_total1 = std::chrono::high_resolution_clock::now();
    PNNPUHFPSCudaResult result;
    result.indices = std::move(selected);
    result.coarse_calls = 1;
    result.local_calls = 0;
    for (int b = 0; b < num_blocks; b++) if (quota[b] > 0) result.local_calls++;
    result.coarse_preprocess_ms = coarse_result.preprocess_ms;
    result.coarse_fps_ms = coarse_result.fps_ms;
    result.local_preprocess_ms = local_preprocess_ms;
    result.local_fps_ms = local_fps_ms;
    result.partition_ms = std::chrono::duration<double, std::milli>(t_part1 - t_part0).count();
    result.reorder_ms = std::chrono::duration<double, std::milli>(t_reorder1 - t_reorder0).count();
    result.total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
    return result;
}

py::array_t<int64_t> pnnpu_hfps_cuda_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    std::tuple<int, int, int> grid_size,
    int sparse_factor,
    int start_idx,
    py::object xyz_min_obj,
    py::object xyz_max_obj,
    int bits)
{
    PNNPUHFPSCudaResult result =
        pnnpu_hfps_cuda_impl(pts_arr, n_samples, grid_size, sparse_factor, start_idx, xyz_min_obj, xyz_max_obj, bits);
    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = (int64_t*)out.request().ptr;
    for (int i = 0; i < n_samples; i++) ptr[i] = result.indices[i];
    return out;
}

py::dict pnnpu_hfps_cuda_stats_py(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    std::tuple<int, int, int> grid_size,
    int sparse_factor,
    int start_idx,
    py::object xyz_min_obj,
    py::object xyz_max_obj,
    int bits)
{
    PNNPUHFPSCudaResult result =
        pnnpu_hfps_cuda_impl(pts_arr, n_samples, grid_size, sparse_factor, start_idx, xyz_min_obj, xyz_max_obj, bits);
    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = (int64_t*)out.request().ptr;
    for (int i = 0; i < n_samples; i++) ptr[i] = result.indices[i];
    py::dict d;
    d["indices"] = out;
    d["coarse_calls"] = result.coarse_calls;
    d["local_calls"] = result.local_calls;
    d["coarse_preprocess_ms"] = result.coarse_preprocess_ms;
    d["coarse_fps_ms"] = result.coarse_fps_ms;
    d["local_preprocess_ms"] = result.local_preprocess_ms;
    d["local_fps_ms"] = result.local_fps_ms;
    d["partition_ms"] = result.partition_ms;
    d["reorder_ms"] = result.reorder_ms;
    d["total_preprocess_ms"] = result.coarse_preprocess_ms + result.local_preprocess_ms + result.partition_ms + result.reorder_ms;
    d["total_fps_ms"] = result.coarse_fps_ms + result.local_fps_ms;
    d["wrapper_ms"] = std::max(0.0, result.total_ms - (result.coarse_preprocess_ms + result.coarse_fps_ms + result.local_preprocess_ms + result.local_fps_ms + result.partition_ms + result.reorder_ms));
    d["total_ms"] = result.total_ms;
    return d;
}

PYBIND11_MODULE(_fps_curve_cuda, m) {
    m.doc() = "Morton/Hilbert bucket FPS – two-kernel-per-step CUDA implementation";
    m.def("bucket_fps_cuda", &bucket_fps_cuda_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("curve")       = "hilbert",
        py::arg("bucket_size") = 64,
        py::arg("start_idx")   = 0,
        py::arg("bits")        = 10,
        R"doc(
GPU bucket FPS via space-filling-curve partitioning.
Same algorithm and sample SET as bucket_fps_cpp; runs on CUDA GPU.
Two kernels per FPS step: distance update (B blocks) + argmax (1 block).
All steps enqueued in one CUDA stream without host-device sync in the loop.

Args:
    pts         : (N, 3) float32 numpy array  (host memory)
    n_samples   : k
    curve       : "hilbert" | "morton"
    bucket_size : points per sub-bucket, multiple of 32 (default 64)
    start_idx   : first selected point index (default 0)
    bits        : quantisation grid per axis (default 10 → 1024³)

    Returns:
    (n_samples,) int64 numpy array  (host memory)
        )doc");
    m.def("bucket_fps_cuda_tensor", &bucket_fps_cuda_tensor,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("curve")       = "hilbert",
        py::arg("bucket_size") = 64,
        py::arg("start_idx")   = 0,
        py::arg("bits")        = 10,
        "CUDA Morton/Hilbert bucket FPS with CUDA tensor input and CUDA tensor indices");
    m.def("bucket_fps_cuda_batch", &bucket_fps_cuda_batch_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("curve")       = "hilbert",
        py::arg("bucket_size") = 64,
        py::arg("start_idx")   = 0,
        py::arg("bits")        = 10,
        "Batch wrapper for CUDA Morton/Hilbert bucket FPS; preserves single-sample kernel semantics");
    m.def("bucket_fps_cuda_persistent", &bucket_fps_cuda_persistent_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("curve")       = "hilbert",
        py::arg("bucket_size") = 64,
        py::arg("start_idx")   = 0,
        py::arg("bits")        = 10,
        "Cooperative persistent CUDA Morton/Hilbert bucket FPS; no fallback");
    m.def("octree_fps_cuda", &octree_fps_cuda_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("leaf_size") = 32,
        py::arg("max_depth") = 10,
        py::arg("start_idx") = 0,
        "Octree leaf bbox-pruned FPS on CUDA with counters");
    m.def("octree_fps_cuda_tensor", &octree_fps_cuda_tensor,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("leaf_size") = 32,
        py::arg("max_depth") = 10,
        py::arg("start_idx") = 0,
        "Octree leaf bbox-pruned FPS with CUDA tensor input and CUDA tensor indices; tree metadata is built on host");
    m.def("octree_fps_cuda_strict_tensor", &octree_fps_cuda_strict_tensor,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("leaf_size") = 32,
        py::arg("max_depth") = 10,
        py::arg("start_idx") = 0,
        "Strict GPU-native fixed-depth octree leaf bbox-pruned FPS with CUDA tensor input/output");
    m.def("bitexit_curve_fps_cuda", &bitexit_curve_fps_cuda_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("curve") = "hilbert",
        py::arg("bucket_size") = 64,
        py::arg("start_idx") = 0,
        py::arg("curve_bits") = 10,
        py::arg("bitexit_bits") = 12,
        py::arg("collect_stats") = true,
        "CUDA curve-bucket FPS fused with conservative bit-exit distance skips");
    m.def("bitexit_v2_curve_fps_cuda", &bitexit_v2_curve_fps_cuda_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("curve") = "hilbert",
        py::arg("bucket_size") = 64,
        py::arg("start_idx") = 0,
        py::arg("curve_bits") = 10,
        py::arg("bitexit_bits") = 16,
        py::arg("collect_stats") = true,
        "CUDA curve-bucket FPS fused with strict BitExit v2 quantized-distance updates");
    m.def("bitexit_v2_curve_fps_cuda_tensor", &bitexit_v2_curve_fps_cuda_tensor,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("curve") = "hilbert",
        py::arg("bucket_size") = 64,
        py::arg("start_idx") = 0,
        py::arg("curve_bits") = 10,
        py::arg("bitexit_bits") = 16,
        "CUDA tensor-input/output curve-bucket FPS fused with strict BitExit v2 quantized-distance updates");
    m.def("bitexit_fps_cuda", &bitexit_fps_cuda_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("bits") = 12,
        py::arg("start_idx") = 0,
        "Float-exact FPS with conservative quantized-bit early-exit skips on CUDA");
    m.def("bitexit_fps_cuda_tensor", &bitexit_fps_cuda_tensor,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("bits") = 12,
        py::arg("start_idx") = 0,
        "Float-exact FPS with conservative quantized-bit early-exit skips on CUDA tensor input/output");
    m.def("bitexit_v2_fps_cuda", &bitexit_v2_fps_cuda_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("bits") = 12,
        py::arg("start_idx") = 0,
        "Strict quantized-distance BitExit v2 without float fallback on CUDA");
    m.def("bitexit_v2_qfps_cuda", &bitexit_v2_qfps_cuda_py,
        py::arg("qpts"),
        py::arg("n_samples"),
        py::arg("bits_hint") = -1,
        py::arg("start_idx") = 0,
        "Strict quantized-distance BitExit v2 on pre-quantized int32 coordinates via CUDA");
    m.def("bitexit_v2_qfps_cuda_tensor", &bitexit_v2_qfps_cuda_tensor,
        py::arg("qpts"),
        py::arg("n_samples"),
        py::arg("bits_hint") = -1,
        py::arg("start_idx") = 0,
        "Strict quantized-distance BitExit v2 on pre-quantized CUDA int32 tensor coordinates");
    m.def("bitexit_fps_cuda_batch", &bitexit_fps_cuda_batch_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("bits") = 12,
        py::arg("start_idx") = 0,
        "Batched float-exact FPS with conservative quantized-bit early-exit skips on CUDA");
    m.def("bitnn_fps_cuda", &bitnn_fps_cuda_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("bits") = 12,
        py::arg("start_idx") = 0,
        "Quantized bit-serial FPS with early-exit distance update on CUDA");
    m.def("bitnn_fps_cuda_tensor", &bitnn_fps_cuda_tensor,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("bits") = 12,
        py::arg("start_idx") = 0,
        "Quantized bit-serial FPS with CUDA tensor input and CUDA tensor indices");
    m.def("bitnn_fps_cuda_batch", &bitnn_fps_cuda_batch_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("bits") = 16,
        py::arg("start_idx") = 0,
        "Batched 16-bit quantized bit-serial FPS on CUDA");
    m.def("pnnpu_hfps_cuda", &pnnpu_hfps_cuda_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("grid_size") = std::make_tuple(4, 4, 4),
        py::arg("sparse_factor") = 2,
        py::arg("start_idx") = 0,
        py::arg("xyz_min") = py::none(),
        py::arg("xyz_max") = py::none(),
        py::arg("bits") = 12,
        "Strict PNNPU-HFPS on CUDA using exact bit-exit FPS subroutines");
    m.def("pnnpu_hfps_cuda_stats", &pnnpu_hfps_cuda_stats_py,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("grid_size") = std::make_tuple(4, 4, 4),
        py::arg("sparse_factor") = 2,
        py::arg("start_idx") = 0,
        py::arg("xyz_min") = py::none(),
        py::arg("xyz_max") = py::none(),
        py::arg("bits") = 12,
        "Strict PNNPU-HFPS on CUDA with compiled timing breakdown");
    m.def("pnnpu_hfps_cuda_tensor", &pnnpu_hfps_cuda_tensor,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("grid_size") = std::make_tuple(4, 4, 4),
        py::arg("sparse_factor") = 2,
        py::arg("start_idx") = 0,
        "Strict PNNPU-HFPS CUDA tensor input/output path with device-side partition and output mapping");
    m.def("fractal_solve_compact_cuda_tensor", &fractal_solve_compact_cuda_tensor,
        py::arg("packed_points"),
        py::arg("packed_indices"),
        py::arg("leaf_offsets"),
        py::arg("leaf_sizes"),
        py::arg("leaf_samples"),
        py::arg("group_offsets"),
        py::arg("group_counts"),
        py::arg("group_leaf_sizes"),
        py::arg("group_leaf_samples"),
        py::arg("leaf_restore_order"),
        "Solve compact FractalCloud leaf tasks with CUDA tensor input/output");
    m.def("flashfps_cuda_tensor", &flashfps_cuda_tensor,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("prune_ratio") = 0.25,
        "FlashFPS prune-prefix CUDA tensor input/output path with device-side fill composition");
}
