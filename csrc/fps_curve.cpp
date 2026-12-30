
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#ifdef __AVX2__
#  include <immintrin.h>
#endif
#ifdef _OPENMP
#  include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

static inline void reduce_best_candidate(
    int candidate_idx,
    int64_t candidate_value,
    int& best_idx,
    int64_t& best_value
) {
    if (candidate_value > best_value || (candidate_value == best_value && candidate_idx < best_idx)) {
        best_value = candidate_value;
        best_idx = candidate_idx;
    }
}

static inline int bitexit_mss_abs_lb(int d) {
    if (d <= 0) return 0;
    int p = 31 - __builtin_clz(static_cast<unsigned int>(d));
    int second = (p >= 1) ? ((d >> (p - 1)) & 1) : 0;
    return second == 0 ? (1 << p) : (3 << (p - 1));
}

static inline int64_t bitexit_lower_bound_units_sq(
    int qx, int qy, int qz,
    int px, int py, int pz
) {
    int lx = std::max(0, bitexit_mss_abs_lb(std::abs(qx - px)) - 1);
    int ly = std::max(0, bitexit_mss_abs_lb(std::abs(qy - py)) - 1);
    int lz = std::max(0, bitexit_mss_abs_lb(std::abs(qz - pz)) - 1);
    return static_cast<int64_t>(lx) * lx + static_cast<int64_t>(ly) * ly + static_cast<int64_t>(lz) * lz;
}

static std::vector<int> build_bitexit_mss_lut(int max_diff) {
    std::vector<int> lut(std::max(1, max_diff + 1));
    for (int d = 0; d <= max_diff; ++d) {
        lut[d] = std::max(0, bitexit_mss_abs_lb(d) - 1);
    }
    return lut;
}

static inline int64_t bitexit_lower_bound_units_sq_lut(
    int qx, int qy, int qz,
    int px, int py, int pz,
    const int* __restrict__ mss_lut
) {
    int lx = mss_lut[std::abs(qx - px)];
    int ly = mss_lut[std::abs(qy - py)];
    int lz = mss_lut[std::abs(qz - pz)];
    return static_cast<int64_t>(lx) * lx + static_cast<int64_t>(ly) * ly + static_cast<int64_t>(lz) * lz;
}

static inline int32_t bitexit_lower_bound_units_sq_lut_i32(
    int qx, int qy, int qz,
    int px, int py, int pz,
    const int* __restrict__ mss_lut
) {
    int lx = mss_lut[std::abs(qx - px)];
    int ly = mss_lut[std::abs(qy - py)];
    int lz = mss_lut[std::abs(qz - pz)];
    return static_cast<int32_t>(lx * lx + ly * ly + lz * lz);
}

static inline int64_t bitserial_update_dist2(
    int qx, int qy, int qz,
    int px, int py, int pz,
    int bits,
    int64_t prev,
    int64_t& bit_steps,
    int64_t& early_exits,
    int64_t& saved_bits
) {
    int64_t dist2 = 0;
    int64_t sx = 0, sy = 0, sz = 0;
    const bool can_exit = prev < std::numeric_limits<int64_t>::max() / 4;
    for (int step = 1; step <= bits; step++) {
        int bit = bits - step;
        int dx = ((qx >> bit) & 1) - ((px >> bit) & 1);
        int dy = ((qy >> bit) & 1) - ((py >> bit) & 1);
        int dz = ((qz >> bit) & 1) - ((pz >> bit) & 1);
        int64_t cross = static_cast<int64_t>(dx) * sx + static_cast<int64_t>(dy) * sy + static_cast<int64_t>(dz) * sz;
        dist2 = (dist2 << 2) + (dx * dx + dy * dy + dz * dz) + (cross << 2);
        sx = (sx << 1) + dx;
        sy = (sy << 1) + dy;
        sz = (sz << 1) + dz;
        bit_steps++;

        int64_t h = (sx == 0 ? 0 : 2 * std::llabs(sx) - 1)
                  + (sy == 0 ? 0 : 2 * std::llabs(sy) - 1)
                  + (sz == 0 ? 0 : 2 * std::llabs(sz) - 1);
        int rem = bits - step;
        int64_t lowbound = (dist2 - h) << (2 * rem);
        if (can_exit && lowbound >= prev) {
            early_exits++;
            saved_bits += rem;
            return prev;
        }
    }
    return std::min(prev, dist2);
}

static inline int64_t quantized_dist2_3d_i64(
    int qx, int qy, int qz,
    int px, int py, int pz
) {
    int64_t dx = static_cast<int64_t>(qx) - static_cast<int64_t>(px);
    int64_t dy = static_cast<int64_t>(qy) - static_cast<int64_t>(py);
    int64_t dz = static_cast<int64_t>(qz) - static_cast<int64_t>(pz);
    return dx * dx + dy * dy + dz * dz;
}

static inline int64_t quantized_bbox_lower_sq_i64(
    int qx, int qy, int qz,
    int mnx, int mny, int mnz,
    int mxx, int mxy, int mxz
) {
    int64_t dx = 0, dy = 0, dz = 0;
    if (qx < mnx) dx = static_cast<int64_t>(mnx) - static_cast<int64_t>(qx);
    else if (qx > mxx) dx = static_cast<int64_t>(qx) - static_cast<int64_t>(mxx);
    if (qy < mny) dy = static_cast<int64_t>(mny) - static_cast<int64_t>(qy);
    else if (qy > mxy) dy = static_cast<int64_t>(qy) - static_cast<int64_t>(mxy);
    if (qz < mnz) dz = static_cast<int64_t>(mnz) - static_cast<int64_t>(qz);
    else if (qz > mxz) dz = static_cast<int64_t>(qz) - static_cast<int64_t>(mxz);
    return dx * dx + dy * dy + dz * dz;
}

static inline int64_t bitserial_update_dist2_16(
    int qx, int qy, int qz,
    int px, int py, int pz,
    int64_t prev,
    int64_t& bit_steps,
    int64_t& early_exits,
    int64_t& saved_bits
) {
    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    if (prev >= INF) {
        bit_steps += 16;
        return quantized_dist2_3d_i64(qx, qy, qz, px, py, pz);
    }
    int64_t dist2 = 0;
    int64_t sx = 0, sy = 0, sz = 0;
    for (int step = 1; step <= 16; step++) {
        int bit = 16 - step;
        int dx = ((qx >> bit) & 1) - ((px >> bit) & 1);
        int dy = ((qy >> bit) & 1) - ((py >> bit) & 1);
        int dz = ((qz >> bit) & 1) - ((pz >> bit) & 1);
        int64_t cross = static_cast<int64_t>(dx) * sx + static_cast<int64_t>(dy) * sy + static_cast<int64_t>(dz) * sz;
        dist2 = (dist2 << 2) + (dx * dx + dy * dy + dz * dz) + (cross << 2);
        sx = (sx << 1) + dx;
        sy = (sy << 1) + dy;
        sz = (sz << 1) + dz;
        bit_steps++;

        int64_t h = (sx == 0 ? 0 : 2 * std::llabs(sx) - 1)
                  + (sy == 0 ? 0 : 2 * std::llabs(sy) - 1)
                  + (sz == 0 ? 0 : 2 * std::llabs(sz) - 1);
        int rem = 16 - step;
        int64_t lowbound = (dist2 - h) << (2 * rem);
        if (lowbound >= prev) {
            early_exits++;
            saved_bits += rem;
            return prev;
        }
    }
    return std::min(prev, dist2);
}

static inline int64_t bitserial_update_dist2_16_prefix4(
    int qx, int qy, int qz,
    int px, int py, int pz,
    int64_t prev,
    int64_t& bit_steps,
    int64_t& early_exits,
    int64_t& saved_bits
) {
    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    if (prev >= INF) {
        bit_steps += 16;
        return quantized_dist2_3d_i64(qx, qy, qz, px, py, pz);
    }
    int64_t dist2 = 0;
    int64_t sx = 0, sy = 0, sz = 0;
    for (int step = 1; step <= 4; step++) {
        int bit = 16 - step;
        int dx = ((qx >> bit) & 1) - ((px >> bit) & 1);
        int dy = ((qy >> bit) & 1) - ((py >> bit) & 1);
        int dz = ((qz >> bit) & 1) - ((pz >> bit) & 1);
        int64_t cross = static_cast<int64_t>(dx) * sx + static_cast<int64_t>(dy) * sy + static_cast<int64_t>(dz) * sz;
        dist2 = (dist2 << 2) + (dx * dx + dy * dy + dz * dz) + (cross << 2);
        sx = (sx << 1) + dx;
        sy = (sy << 1) + dy;
        sz = (sz << 1) + dz;
    }
    bit_steps += 4;
    int64_t h = (sx == 0 ? 0 : 2 * std::llabs(sx) - 1)
              + (sy == 0 ? 0 : 2 * std::llabs(sy) - 1)
              + (sz == 0 ? 0 : 2 * std::llabs(sz) - 1);
    int64_t lowbound = (dist2 - h) << 24;
    if (lowbound >= prev) {
        early_exits++;
        saved_bits += 12;
        return prev;
    }
    bit_steps += 4;
    int64_t full = quantized_dist2_3d_i64(qx, qy, qz, px, py, pz);
    return std::min(prev, full);
}

static inline uint32_t spread_bits(uint32_t x) {
    x &= 0x3FFu;
    x = (x | (x << 16u)) & 0x030000FFu;
    x = (x | (x <<  8u)) & 0x0300F00Fu;
    x = (x | (x <<  4u)) & 0x030C30C3u;
    x = (x | (x <<  2u)) & 0x09249249u;
    return x;
}
static inline uint32_t morton3d(uint32_t x, uint32_t y, uint32_t z) {
    return spread_bits(x) | (spread_bits(y) << 1u) | (spread_bits(z) << 2u);
}

static inline uint32_t hilbert3d(uint32_t x, uint32_t y, uint32_t z, int bits) {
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
            uint32_t b = (X[dim] >> (bits - 1 - bit)) & 1u;
            code |= b << (3 * bits - 1 - (bit * 3 + dim));
        }
    return code;
}

#ifdef __AVX2__
static inline float hmax8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
#endif

// Demo-only specializations record one decision per original point. Untouched
// curve buckets stay 'r' (region exit), including those skipped by a parent.
struct UpdateTrace {
    std::vector<std::string> frames;
    std::vector<int> order;
};

template<bool Trace = false>
py::dict bucket_fps_cpp_impl(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int bits, UpdateTrace* trace = nullptr
) {
    auto t_start = std::chrono::high_resolution_clock::now();

    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be shape (N, 3)");
    const int N = static_cast<int>(buf.shape[0]);
    const float* pts = static_cast<const float*>(buf.ptr);
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");

    const bool use_hilbert = (curve == "hilbert");
    if (!use_hilbert && curve != "morton")
        throw std::runtime_error("curve must be 'hilbert' or 'morton'");
    if (bits < 1 || bits > 10)
        throw std::runtime_error("curve bits must be in [1, 10]");
    const int  GRID = (1 << bits) - 1;

    float lo[3], hi[3];
    for (int d = 0; d < 3; d++) lo[d] = hi[d] = pts[d];
    for (int i = 1; i < N; i++)
        for (int d = 0; d < 3; d++) {
            float v = pts[i * 3 + d];
            if (v < lo[d]) lo[d] = v;
            if (v > hi[d]) hi[d] = v;
        }
    float span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
    span = std::max(span, 1e-9f);

    std::vector<std::pair<uint32_t, int>> code_idx(N);
    for (int i = 0; i < N; i++) {
        auto qi = [&](int d) {
            uint32_t q = static_cast<uint32_t>(
                std::lroundf((pts[i*3+d] - lo[d]) / span * GRID));
            return std::min(q, static_cast<uint32_t>(GRID));
        };
        uint32_t code = use_hilbert
            ? hilbert3d(qi(0), qi(1), qi(2), bits)
            : morton3d (qi(0), qi(1), qi(2));
        code_idx[i] = {code, i};
    }
    std::sort(code_idx.begin(), code_idx.end());

    std::vector<float> sx(N), sy(N), sz(N);
    std::vector<int>   s2o(N), o2s(N);
    for (int r = 0; r < N; r++) {
        int i = code_idx[r].second;
        sx[r] = pts[i*3]; sy[r] = pts[i*3+1]; sz[r] = pts[i*3+2];
        s2o[r] = i; o2s[i] = r;
    }

    const float INF = std::numeric_limits<float>::max();
    std::vector<float> sdm(N, INF);

    const int B = (N + bucket_size - 1) / bucket_size;
    std::vector<float> bmn_x(B, 1e30f), bmn_y(B, 1e30f), bmn_z(B, 1e30f);
    std::vector<float> bmx_x(B,-1e30f), bmx_y(B,-1e30f), bmx_z(B,-1e30f);

    for (int b = 0; b < B; b++) {
        int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
        for (int r = bs; r < be; r++) {
            if (sx[r] < bmn_x[b]) bmn_x[b] = sx[r];
            if (sx[r] > bmx_x[b]) bmx_x[b] = sx[r];
            if (sy[r] < bmn_y[b]) bmn_y[b] = sy[r];
            if (sy[r] > bmx_y[b]) bmx_y[b] = sy[r];
            if (sz[r] < bmn_z[b]) bmn_z[b] = sz[r];
            if (sz[r] > bmx_z[b]) bmx_z[b] = sz[r];
        }
    }
    std::vector<float> bmax(B, INF);
    int64_t distance_evals = 0;
    int64_t updated_buckets = 0;
    int64_t pruned_super_buckets = 0;
    int64_t pruned_buckets = 0;

    const int SB_GROUP = 8;
    const int NumSB = (B + SB_GROUP - 1) / SB_GROUP;

    std::vector<float> sb_mnx(NumSB, 1e30f), sb_mny(NumSB, 1e30f), sb_mnz(NumSB, 1e30f);
    std::vector<float> sb_mxx(NumSB,-1e30f), sb_mxy(NumSB,-1e30f), sb_mxz(NumSB,-1e30f);
    std::vector<float> sb_bmax(NumSB, INF);

    for (int s = 0; s < NumSB; s++) {
        int b0 = s * SB_GROUP, b1 = std::min(b0 + SB_GROUP, B);
        for (int b = b0; b < b1; b++) {
            if (bmn_x[b] < sb_mnx[s]) sb_mnx[s] = bmn_x[b];
            if (bmx_x[b] > sb_mxx[s]) sb_mxx[s] = bmx_x[b];
            if (bmn_y[b] < sb_mny[s]) sb_mny[s] = bmn_y[b];
            if (bmx_y[b] > sb_mxy[s]) sb_mxy[s] = bmx_y[b];
            if (bmn_z[b] < sb_mnz[s]) sb_mnz[s] = bmn_z[b];
            if (bmx_z[b] > sb_mxz[s]) sb_mxz[s] = bmx_z[b];
        }
    }

    float* sdm_ptr = sdm.data();
    const float* sx_ptr = sx.data();
    const float* sy_ptr = sy.data();
    const float* sz_ptr = sz.data();

    auto rescan_bmax = [&](int b) {
        int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
        float m = 0.0f;
        int r = bs;
#ifdef __AVX2__
        __m256 vm = _mm256_setzero_ps();
        for (; r + 8 <= be; r += 8)
            vm = _mm256_max_ps(vm, _mm256_loadu_ps(sdm_ptr + r));
        m = hmax8(vm);
#endif
        for (; r < be; r++) { float d = sdm_ptr[r]; if (d > m) m = d; }
        bmax[b] = m;
    };

    auto rescan_sb_bmax = [&](int s) {
        int b0 = s * SB_GROUP, b1 = std::min(b0 + SB_GROUP, B);
        float m = 0.0f;
        for (int b = b0; b < b1; b++) { float v = bmax[b]; if (v > m) m = v; }
        sb_bmax[s] = m;
    };

    std::vector<int> selected(n_samples);
    selected[0] = start_idx;
    int r0 = o2s[start_idx];
    sdm_ptr[r0] = -1.0f;
    int b0_init = r0 / bucket_size;
    rescan_bmax(b0_init);
    rescan_sb_bmax(b0_init / SB_GROUP);

    for (int step = 1; step < n_samples; step++) {
        int   cur = selected[step - 1];
        float rx  = pts[cur*3], ry = pts[cur*3+1], rz = pts[cur*3+2];

        for (int s = 0; s < NumSB; s++) {

            float sex = std::max(0.0f, std::max(sb_mnx[s]-rx, rx-sb_mxx[s]));
            float sey = std::max(0.0f, std::max(sb_mny[s]-ry, ry-sb_mxy[s]));
            float sez = std::max(0.0f, std::max(sb_mnz[s]-rz, rz-sb_mxz[s]));
            if (sex*sex + sey*sey + sez*sez >= sb_bmax[s]) {
                int b0 = s * SB_GROUP, b1 = std::min(b0 + SB_GROUP, B);
                pruned_super_buckets += static_cast<int64_t>(b1 - b0);
                continue;
            }

            int b0 = s * SB_GROUP, b1 = std::min(b0 + SB_GROUP, B);
            for (int b = b0; b < b1; b++) {
                float ex = std::max(0.0f, std::max(bmn_x[b]-rx, rx-bmx_x[b]));
                float ey = std::max(0.0f, std::max(bmn_y[b]-ry, ry-bmx_y[b]));
                float ez = std::max(0.0f, std::max(bmn_z[b]-rz, rz-bmx_z[b]));
                if (ex*ex + ey*ey + ez*ez >= bmax[b]) {
                    pruned_buckets++;
                    continue;
                }

                int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
                distance_evals += static_cast<int64_t>(be - bs);
                updated_buckets++;
                if constexpr (Trace) {
                    for (int i = bs; i < be; ++i) trace->frames[step-1][s2o[i]] = 'e';
                }
                float new_bmax = 0.0f;
                int r = bs;

#ifdef __AVX2__
                __m256 vrx   = _mm256_set1_ps(rx);
                __m256 vry   = _mm256_set1_ps(ry);
                __m256 vrz   = _mm256_set1_ps(rz);
                __m256 vzero = _mm256_setzero_ps();
                __m256 vbm   = vzero;

                for (; r + 8 <= be; r += 8) {
                    __m256 px = _mm256_loadu_ps(sx_ptr + r);
                    __m256 py = _mm256_loadu_ps(sy_ptr + r);
                    __m256 pz = _mm256_loadu_ps(sz_ptr + r);
                    __m256 dm = _mm256_loadu_ps(sdm_ptr + r);

                    __m256 dx = _mm256_sub_ps(px, vrx);
                    __m256 dy = _mm256_sub_ps(py, vry);
                    __m256 dz = _mm256_sub_ps(pz, vrz);
                    __m256 sq = _mm256_fmadd_ps(dz, dz,
                                _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));

                    __m256 ndm = _mm256_min_ps(dm, sq);
                    _mm256_storeu_ps(sdm_ptr + r, ndm);

                    vbm = _mm256_max_ps(vbm, _mm256_max_ps(ndm, vzero));
                }
                new_bmax = hmax8(vbm);
#endif

                for (; r < be; r++) {
                    float dm = sdm_ptr[r];
                    if (dm < 0.0f) continue;
                    float dx = sx_ptr[r]-rx, dy = sy_ptr[r]-ry, dz = sz_ptr[r]-rz;
                    float sq = dx*dx + dy*dy + dz*dz;
                    if (sq < dm) { sdm_ptr[r] = sq; dm = sq; }
                    if (dm > new_bmax) new_bmax = dm;
                }
                bmax[b] = new_bmax;
            }

            rescan_sb_bmax(s);
        }

        int next_r = -1;
        {

            float gmax_b = -1.0f;
            int b_top = -1;
            const float* bmax_ptr = bmax.data();
            int b = 0;
#ifdef __AVX2__
            {
                __m256 vm = _mm256_setzero_ps();
                for (; b + 8 <= B; b += 8)
                    vm = _mm256_max_ps(vm, _mm256_loadu_ps(bmax_ptr + b));
                gmax_b = hmax8(vm);
                for (; b < B; b++) if (bmax_ptr[b] > gmax_b) gmax_b = bmax_ptr[b];

                __m256 vtgt = _mm256_set1_ps(gmax_b);
                b = 0;
                for (; b + 8 <= B && b_top < 0; b += 8) {
                    int mask = _mm256_movemask_ps(
                        _mm256_cmp_ps(_mm256_loadu_ps(bmax_ptr + b), vtgt, _CMP_EQ_OQ));
                    if (mask) b_top = b + __builtin_ctz(mask);
                }
                for (; b < B && b_top < 0; b++)
                    if (bmax_ptr[b] == gmax_b) b_top = b;
            }
#else
            for (; b < B; b++)
                if (bmax_ptr[b] > gmax_b) { gmax_b = bmax_ptr[b]; b_top = b; }
#endif

            int next_orig = std::numeric_limits<int>::max();
            for (int candidate_b = 0; candidate_b < B; candidate_b++) {
                if (bmax_ptr[candidate_b] != gmax_b) continue;
                int bs = candidate_b * bucket_size;
                int be = std::min(bs + bucket_size, N);
                for (int r = bs; r < be; r++) {
                    float v = sdm_ptr[r];
                    if (v != gmax_b || v < 0.0f) continue;
                    int orig = s2o[r];
                    if (next_r < 0 || orig < next_orig) {
                        next_r = r;
                        next_orig = orig;
                    }
                }
            }
        }
        selected[step] = s2o[next_r];
        sdm_ptr[next_r] = -1.0f;

        int b_sel = next_r / bucket_size;
        rescan_bmax(b_sel);
        rescan_sb_bmax(b_sel / SB_GROUP);
    }

    if constexpr (Trace) trace->order = std::move(s2o);
    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = static_cast<int64_t*>(out.request().ptr);
    for (int i = 0; i < n_samples; i++) ptr[i] = selected[i];
    auto t_end = std::chrono::high_resolution_clock::now();
    int64_t full = static_cast<int64_t>(N) * static_cast<int64_t>(n_samples);
    py::dict d;
    d["indices"] = out;
    d["distance_evals"] = distance_evals;
    d["full_distance_evals"] = full;
    d["updated_buckets"] = updated_buckets;
    d["pruned_super_buckets"] = pruned_super_buckets;
    d["pruned_buckets"] = pruned_buckets;
    d["prune_ratio"] = full > 0 ? (1.0 - static_cast<double>(distance_evals) / static_cast<double>(full)) : 0.0;
    d["total_ms"] = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return d;
}

py::array_t<int64_t> bucket_fps_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int bits
) {
    py::dict d = bucket_fps_cpp_impl(pts_arr, n_samples, curve, bucket_size, start_idx, bits);
    return d["indices"].cast<py::array_t<int64_t>>();
}

py::dict bucket_fps_cpp_stats(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int bits
) {
    return bucket_fps_cpp_impl(pts_arr, n_samples, curve, bucket_size, start_idx, bits);
}

py::dict bucket_bitexit_fps_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int curve_bits, int bitexit_bits
) {
    auto t_start = std::chrono::high_resolution_clock::now();
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be shape (N, 3)");
    const int N = static_cast<int>(buf.shape[0]);
    const float* pts = static_cast<const float*>(buf.ptr);
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bucket_size <= 0)
        throw std::runtime_error("bucket_size must be positive");
    if (curve_bits < 1 || curve_bits > 10)
        throw std::runtime_error("curve_bits must be in [1, 10]");
    if (bitexit_bits < 1 || bitexit_bits > 20)
        throw std::runtime_error("bitexit_bits must be in [1, 20]");

    if (n_samples == 1) {
        auto out = py::array_t<int64_t>(1);
        auto* ptr = static_cast<int64_t*>(out.request().ptr);
        ptr[0] = start_idx;
        auto t_end = std::chrono::high_resolution_clock::now();
        py::dict d;
        d["indices"] = out;
        d["distance_evals"] = 0;
        d["full_distance_evals"] = static_cast<int64_t>(N);
        d["candidate_points"] = 0;
        d["updated_buckets"] = 0;
        d["pruned_super_buckets"] = 0;
        d["pruned_buckets"] = 0;
        d["bucket_pruned_points"] = 0;
        d["bucket_prune_ratio"] = 0.0;
        d["bitexit_skips"] = 0;
        d["bitexit_skip_ratio"] = 0.0;
        d["total_prune_ratio"] = 0.0;
        d["total_ms"] = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        d["curve_bits"] = curve_bits;
        d["bitexit_bits"] = bitexit_bits;
        return d;
    }

    const bool use_hilbert = (curve == "hilbert");
    if (!use_hilbert && curve != "morton")
        throw std::runtime_error("curve must be 'hilbert' or 'morton'");

    float lo[3], hi[3];
    for (int d = 0; d < 3; d++) lo[d] = hi[d] = pts[d];
    for (int i = 1; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            float v = pts[i * 3 + d];
            if (v < lo[d]) lo[d] = v;
            if (v > hi[d]) hi[d] = v;
        }
    }

    const int curve_grid = (1 << curve_bits) - 1;
    float curve_span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
    curve_span = std::max(curve_span, 1e-9f);

    std::vector<std::pair<uint32_t, int>> code_idx(N);
    for (int i = 0; i < N; i++) {
        auto qi = [&](int d) {
            uint32_t q = static_cast<uint32_t>(
                std::lroundf((pts[i*3+d] - lo[d]) / curve_span * curve_grid));
            return std::min(q, static_cast<uint32_t>(curve_grid));
        };
        uint32_t code = use_hilbert
            ? hilbert3d(qi(0), qi(1), qi(2), curve_bits)
            : morton3d(qi(0), qi(1), qi(2));
        code_idx[i] = {code, i};
    }
    std::sort(code_idx.begin(), code_idx.end());

    const int bit_grid = (1 << bitexit_bits) - 1;
    float iso_span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
    iso_span = std::max(iso_span, 1e-9f);
    float bit_scale = iso_span / static_cast<float>(bit_grid);
    float inv_bit_scale = 1.0f / bit_scale;
    float bound_scale_sq = bit_scale * bit_scale * 0.99f;

    std::vector<float> sx(N), sy(N), sz(N);
    std::vector<int> s2o(N), o2s(N), qxv(N), qyv(N), qzv(N);
    for (int r = 0; r < N; r++) {
        int i = code_idx[r].second;
        sx[r] = pts[i*3+0]; sy[r] = pts[i*3+1]; sz[r] = pts[i*3+2];
        s2o[r] = i; o2s[i] = r;
        int qx = static_cast<int>(std::lrint((pts[i*3+0] - lo[0]) * inv_bit_scale));
        int qy = static_cast<int>(std::lrint((pts[i*3+1] - lo[1]) * inv_bit_scale));
        int qz = static_cast<int>(std::lrint((pts[i*3+2] - lo[2]) * inv_bit_scale));
        qxv[r] = std::max(0, std::min(bit_grid, qx));
        qyv[r] = std::max(0, std::min(bit_grid, qy));
        qzv[r] = std::max(0, std::min(bit_grid, qz));
    }

    const float INF = std::numeric_limits<float>::max();
    std::vector<float> sdm(N, INF);
    const int B = (N + bucket_size - 1) / bucket_size;
    std::vector<float> bmn_x(B, 1e30f), bmn_y(B, 1e30f), bmn_z(B, 1e30f);
    std::vector<float> bmx_x(B,-1e30f), bmx_y(B,-1e30f), bmx_z(B,-1e30f);
    for (int b = 0; b < B; b++) {
        int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
        for (int r = bs; r < be; r++) {
            bmn_x[b] = std::min(bmn_x[b], sx[r]); bmx_x[b] = std::max(bmx_x[b], sx[r]);
            bmn_y[b] = std::min(bmn_y[b], sy[r]); bmx_y[b] = std::max(bmx_y[b], sy[r]);
            bmn_z[b] = std::min(bmn_z[b], sz[r]); bmx_z[b] = std::max(bmx_z[b], sz[r]);
        }
    }

    std::vector<float> bmax(B, INF);
    const int SB_GROUP = 8;
    const int NumSB = (B + SB_GROUP - 1) / SB_GROUP;
    std::vector<float> sb_mnx(NumSB, 1e30f), sb_mny(NumSB, 1e30f), sb_mnz(NumSB, 1e30f);
    std::vector<float> sb_mxx(NumSB,-1e30f), sb_mxy(NumSB,-1e30f), sb_mxz(NumSB,-1e30f);
    std::vector<float> sb_bmax(NumSB, INF);
    for (int s = 0; s < NumSB; s++) {
        int b0 = s * SB_GROUP, b1 = std::min(b0 + SB_GROUP, B);
        for (int b = b0; b < b1; b++) {
            sb_mnx[s] = std::min(sb_mnx[s], bmn_x[b]); sb_mxx[s] = std::max(sb_mxx[s], bmx_x[b]);
            sb_mny[s] = std::min(sb_mny[s], bmn_y[b]); sb_mxy[s] = std::max(sb_mxy[s], bmx_y[b]);
            sb_mnz[s] = std::min(sb_mnz[s], bmn_z[b]); sb_mxz[s] = std::max(sb_mxz[s], bmx_z[b]);
        }
    }

    float* sdm_ptr = sdm.data();
    auto rescan_bmax = [&](int b) {
        int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
        float m = 0.0f;
        for (int r = bs; r < be; r++) if (sdm_ptr[r] > m) m = sdm_ptr[r];
        bmax[b] = m;
    };
    auto rescan_sb_bmax = [&](int s) {
        int b0 = s * SB_GROUP, b1 = std::min(b0 + SB_GROUP, B);
        float m = 0.0f;
        for (int b = b0; b < b1; b++) if (bmax[b] > m) m = bmax[b];
        sb_bmax[s] = m;
    };

    std::vector<int> selected(n_samples);
    selected[0] = start_idx;
    int r0 = o2s[start_idx];
    sdm_ptr[r0] = -1.0f;
    rescan_bmax(r0 / bucket_size);
    rescan_sb_bmax((r0 / bucket_size) / SB_GROUP);

    int64_t distance_evals = 0;
    int64_t bitexit_skips = 0;
    int64_t updated_buckets = 0;
    int64_t pruned_super_buckets = 0;
    int64_t pruned_buckets = 0;
    int64_t candidate_points = 0;
    int64_t bucket_pruned_points = 0;

    for (int step = 1; step < n_samples; step++) {
        int cur = selected[step - 1];
        int cur_r = o2s[cur];
        float rx = pts[cur*3+0], ry = pts[cur*3+1], rz = pts[cur*3+2];
        int rq_x = qxv[cur_r], rq_y = qyv[cur_r], rq_z = qzv[cur_r];

        for (int s = 0; s < NumSB; s++) {
            float sex = std::max(0.0f, std::max(sb_mnx[s]-rx, rx-sb_mxx[s]));
            float sey = std::max(0.0f, std::max(sb_mny[s]-ry, ry-sb_mxy[s]));
            float sez = std::max(0.0f, std::max(sb_mnz[s]-rz, rz-sb_mxz[s]));
            int sb0 = s * SB_GROUP, sb1 = std::min(sb0 + SB_GROUP, B);
            if (sex*sex + sey*sey + sez*sez >= sb_bmax[s]) {
                pruned_super_buckets += static_cast<int64_t>(sb1 - sb0);
                for (int b = sb0; b < sb1; b++) {
                    int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
                    bucket_pruned_points += static_cast<int64_t>(be - bs);
                }
                continue;
            }

            for (int b = sb0; b < sb1; b++) {
                int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
                float ex = std::max(0.0f, std::max(bmn_x[b]-rx, rx-bmx_x[b]));
                float ey = std::max(0.0f, std::max(bmn_y[b]-ry, ry-bmx_y[b]));
                float ez = std::max(0.0f, std::max(bmn_z[b]-rz, rz-bmx_z[b]));
                if (ex*ex + ey*ey + ez*ez >= bmax[b]) {
                    pruned_buckets++;
                    bucket_pruned_points += static_cast<int64_t>(be - bs);
                    continue;
                }

                updated_buckets++;
                float new_bmax = 0.0f;
                for (int r = bs; r < be; r++) {
                    float dm = sdm_ptr[r];
                    if (dm < 0.0f) continue;
                    candidate_points++;
                    bool skip = false;
                    if (dm < INF) {
                        int64_t lb_units = bitexit_lower_bound_units_sq(rq_x, rq_y, rq_z, qxv[r], qyv[r], qzv[r]);
                        skip = static_cast<float>(lb_units) * bound_scale_sq >= dm;
                    }
                    if (skip) {
                        bitexit_skips++;
                    } else {
                        float dx = sx[r]-rx, dy = sy[r]-ry, dz = sz[r]-rz;
                        float sq = dx*dx + dy*dy + dz*dz;
                        if (sq < dm) { sdm_ptr[r] = sq; dm = sq; }
                        distance_evals++;
                    }
                    if (dm > new_bmax) new_bmax = dm;
                }
                bmax[b] = new_bmax;
            }
            rescan_sb_bmax(s);
        }

        float gmax_b = -1.0f;
        int b_top = -1;
        for (int b = 0; b < B; b++) {
            if (bmax[b] > gmax_b) { gmax_b = bmax[b]; b_top = b; }
        }
        int next_r = -1;
        float lmax = -1.0f;
        int bs = b_top * bucket_size, be = std::min(bs + bucket_size, N);
        for (int r = bs; r < be; r++) {
            float v = sdm_ptr[r];
            if (v > lmax) { lmax = v; next_r = r; }
        }
        selected[step] = s2o[next_r];
        sdm_ptr[next_r] = -1.0f;
        int b_sel = next_r / bucket_size;
        rescan_bmax(b_sel);
        rescan_sb_bmax(b_sel / SB_GROUP);
    }

    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = static_cast<int64_t*>(out.request().ptr);
    for (int i = 0; i < n_samples; i++) ptr[i] = selected[i];
    auto t_end = std::chrono::high_resolution_clock::now();
    int64_t full = static_cast<int64_t>(N) * static_cast<int64_t>(n_samples);
    int64_t bucket_pruned_total = bucket_pruned_points;
    int64_t total_pruned = bucket_pruned_total + bitexit_skips;
    py::dict d;
    d["indices"] = out;
    d["distance_evals"] = distance_evals;
    d["full_distance_evals"] = full;
    d["candidate_points"] = candidate_points;
    d["updated_buckets"] = updated_buckets;
    d["pruned_super_buckets"] = pruned_super_buckets;
    d["pruned_buckets"] = pruned_buckets;
    d["bucket_pruned_points"] = bucket_pruned_total;
    d["bucket_prune_ratio"] = full > 0 ? static_cast<double>(bucket_pruned_total) / static_cast<double>(full) : 0.0;
    d["bitexit_skips"] = bitexit_skips;
    d["bitexit_skip_ratio"] = candidate_points > 0 ? static_cast<double>(bitexit_skips) / static_cast<double>(candidate_points) : 0.0;
    d["total_prune_ratio"] = full > 0 ? static_cast<double>(total_pruned) / static_cast<double>(full) : 0.0;
    d["total_ms"] = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    d["curve_bits"] = curve_bits;
    d["bitexit_bits"] = bitexit_bits;
    return d;
}

template<bool Trace = false>
py::dict bucket_bitexit_v2_impl(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int curve_bits, int bitexit_bits, UpdateTrace* trace = nullptr
) {
    auto t_start = std::chrono::high_resolution_clock::now();
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be shape (N, 3)");
    const int N = static_cast<int>(buf.shape[0]);
    const float* pts = static_cast<const float*>(buf.ptr);
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bucket_size <= 0)
        throw std::runtime_error("bucket_size must be positive");
    if (curve_bits < 1 || curve_bits > 10)
        throw std::runtime_error("curve_bits must be in [1, 10]");
    if (bitexit_bits < 1 || bitexit_bits > 20)
        throw std::runtime_error("bitexit_bits must be in [1, 20]");

    const bool use_hilbert = (curve == "hilbert");
    if (!use_hilbert && curve != "morton")
        throw std::runtime_error("curve must be 'hilbert' or 'morton'");

    float lo[3], hi[3];
    for (int d = 0; d < 3; d++) lo[d] = hi[d] = pts[d];
    for (int i = 1; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            float v = pts[i * 3 + d];
            if (v < lo[d]) lo[d] = v;
            if (v > hi[d]) hi[d] = v;
        }
    }

    const int curve_grid = (1 << curve_bits) - 1;
    float curve_span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
    curve_span = std::max(curve_span, 1e-9f);

    std::vector<std::pair<uint32_t, int>> code_idx(N);
    for (int i = 0; i < N; i++) {
        auto qi = [&](int d) {
            uint32_t q = static_cast<uint32_t>(
                std::lroundf((pts[i*3+d] - lo[d]) / curve_span * curve_grid));
            return std::min(q, static_cast<uint32_t>(curve_grid));
        };
        uint32_t code = use_hilbert
            ? hilbert3d(qi(0), qi(1), qi(2), curve_bits)
            : morton3d(qi(0), qi(1), qi(2));
        code_idx[i] = {code, i};
    }
    std::sort(code_idx.begin(), code_idx.end());

    const int bit_grid = (1 << bitexit_bits) - 1;
    float iso_span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
    iso_span = std::max(iso_span, 1e-9f);
    float bit_scale = iso_span / static_cast<float>(bit_grid);
    float inv_bit_scale = 1.0f / bit_scale;

    std::vector<int> s2o(N), o2s(N), qxv(N), qyv(N), qzv(N);
    for (int r = 0; r < N; r++) {
        int i = code_idx[r].second;
        s2o[r] = i;
        o2s[i] = r;
        int qx = static_cast<int>(std::lrint((pts[i*3+0] - lo[0]) * inv_bit_scale));
        int qy = static_cast<int>(std::lrint((pts[i*3+1] - lo[1]) * inv_bit_scale));
        int qz = static_cast<int>(std::lrint((pts[i*3+2] - lo[2]) * inv_bit_scale));
        qxv[r] = std::max(0, std::min(bit_grid, qx));
        qyv[r] = std::max(0, std::min(bit_grid, qy));
        qzv[r] = std::max(0, std::min(bit_grid, qz));
    }
    std::vector<int> mss_lut = build_bitexit_mss_lut(bit_grid);
    const int* __restrict__ mss_lut_ptr = mss_lut.data();

    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> sdm(N, INF);
    const int B = (N + bucket_size - 1) / bucket_size;
    std::vector<int> bmn_x(B, std::numeric_limits<int>::max());
    std::vector<int> bmn_y(B, std::numeric_limits<int>::max());
    std::vector<int> bmn_z(B, std::numeric_limits<int>::max());
    std::vector<int> bmx_x(B, std::numeric_limits<int>::min());
    std::vector<int> bmx_y(B, std::numeric_limits<int>::min());
    std::vector<int> bmx_z(B, std::numeric_limits<int>::min());
    for (int b = 0; b < B; b++) {
        int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
        for (int r = bs; r < be; r++) {
            bmn_x[b] = std::min(bmn_x[b], qxv[r]); bmx_x[b] = std::max(bmx_x[b], qxv[r]);
            bmn_y[b] = std::min(bmn_y[b], qyv[r]); bmx_y[b] = std::max(bmx_y[b], qyv[r]);
            bmn_z[b] = std::min(bmn_z[b], qzv[r]); bmx_z[b] = std::max(bmx_z[b], qzv[r]);
        }
    }

    std::vector<int64_t> bmax(B, INF);
    const int SB_GROUP = 8;
    const int NumSB = (B + SB_GROUP - 1) / SB_GROUP;
    std::vector<int> sb_mnx(NumSB, std::numeric_limits<int>::max());
    std::vector<int> sb_mny(NumSB, std::numeric_limits<int>::max());
    std::vector<int> sb_mnz(NumSB, std::numeric_limits<int>::max());
    std::vector<int> sb_mxx(NumSB, std::numeric_limits<int>::min());
    std::vector<int> sb_mxy(NumSB, std::numeric_limits<int>::min());
    std::vector<int> sb_mxz(NumSB, std::numeric_limits<int>::min());
    std::vector<int64_t> sb_bmax(NumSB, INF);
    for (int s = 0; s < NumSB; s++) {
        int b0 = s * SB_GROUP, b1 = std::min(b0 + SB_GROUP, B);
        for (int b = b0; b < b1; b++) {
            sb_mnx[s] = std::min(sb_mnx[s], bmn_x[b]); sb_mxx[s] = std::max(sb_mxx[s], bmx_x[b]);
            sb_mny[s] = std::min(sb_mny[s], bmn_y[b]); sb_mxy[s] = std::max(sb_mxy[s], bmx_y[b]);
            sb_mnz[s] = std::min(sb_mnz[s], bmn_z[b]); sb_mxz[s] = std::max(sb_mxz[s], bmx_z[b]);
        }
    }

    int64_t* sdm_ptr = sdm.data();
    auto rescan_bmax = [&](int b) {
        int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
        int64_t m = 0;
        for (int r = bs; r < be; r++) if (sdm_ptr[r] > m) m = sdm_ptr[r];
        bmax[b] = m;
    };
    auto rescan_sb_bmax = [&](int s) {
        int b0 = s * SB_GROUP, b1 = std::min(b0 + SB_GROUP, B);
        int64_t m = 0;
        for (int b = b0; b < b1; b++) if (bmax[b] > m) m = bmax[b];
        sb_bmax[s] = m;
    };
    auto select_next_r = [&]() {
        int64_t global_bmax = bmax[0];
        for (int b = 1; b < B; b++) {
            if (bmax[b] > global_bmax) global_bmax = bmax[b];
        }
        int next_r = -1;
        int next_orig = std::numeric_limits<int>::max();
        for (int b = 0; b < B; b++) {
            if (bmax[b] != global_bmax) continue;
            int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
            for (int r = bs; r < be; r++) {
                int64_t v = sdm_ptr[r];
                if (v != global_bmax || v < 0) continue;
                int orig = s2o[r];
                if (next_r < 0 || orig < next_orig) {
                    next_r = r;
                    next_orig = orig;
                }
            }
        }
        return next_r >= 0 ? next_r : 0;
    };

    std::vector<int> selected(n_samples);
    selected[0] = start_idx;
    int r0 = o2s[start_idx];
    sdm_ptr[r0] = -1;
    rescan_bmax(r0 / bucket_size);
    rescan_sb_bmax((r0 / bucket_size) / SB_GROUP);

    int64_t distance_evals = 0;
    int64_t bitexit_skips = 0;
    int64_t updated_buckets = 0;
    int64_t pruned_super_buckets = 0;
    int64_t pruned_buckets = 0;
    int64_t candidate_points = 0;
    int64_t bucket_pruned_points = 0;

    for (int step = 1; step < n_samples; step++) {
        int cur = selected[step - 1];
        int cur_r = o2s[cur];
        int rq_x = qxv[cur_r], rq_y = qyv[cur_r], rq_z = qzv[cur_r];

        for (int s = 0; s < NumSB; s++) {
            int sb0 = s * SB_GROUP, sb1 = std::min(sb0 + SB_GROUP, B);
            int64_t sb_lb = quantized_bbox_lower_sq_i64(
                rq_x, rq_y, rq_z,
                sb_mnx[s], sb_mny[s], sb_mnz[s],
                sb_mxx[s], sb_mxy[s], sb_mxz[s]);
            if (sb_lb >= sb_bmax[s]) {
                pruned_super_buckets += static_cast<int64_t>(sb1 - sb0);
                for (int b = sb0; b < sb1; b++) {
                    int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
                    bucket_pruned_points += static_cast<int64_t>(be - bs);
                }
                continue;
            }

            for (int b = sb0; b < sb1; b++) {
                int bs = b * bucket_size, be = std::min(bs + bucket_size, N);
                int64_t b_lb = quantized_bbox_lower_sq_i64(
                    rq_x, rq_y, rq_z,
                    bmn_x[b], bmn_y[b], bmn_z[b],
                    bmx_x[b], bmx_y[b], bmx_z[b]);
                if (b_lb >= bmax[b]) {
                    pruned_buckets++;
                    bucket_pruned_points += static_cast<int64_t>(be - bs);
                    continue;
                }

                updated_buckets++;
                int64_t new_bmax = 0;
                for (int r = bs; r < be; r++) {
                    int64_t dm = sdm_ptr[r];
                    if constexpr (Trace) trace->frames[step-1][s2o[r]] = 's';
                    if (dm < 0) continue;
                    candidate_points++;
                    int64_t lb_units = bitexit_lower_bound_units_sq_lut(
                        rq_x, rq_y, rq_z, qxv[r], qyv[r], qzv[r], mss_lut_ptr);
                    if (lb_units >= dm) {
                        if constexpr (Trace) trace->frames[step-1][s2o[r]] = 'b';
                        bitexit_skips++;
                    } else {
                        if constexpr (Trace) trace->frames[step-1][s2o[r]] = 'e';
                        int64_t sq = quantized_dist2_3d_i64(
                            rq_x, rq_y, rq_z, qxv[r], qyv[r], qzv[r]);
                        if (sq < dm) {
                            sdm_ptr[r] = sq;
                            dm = sq;
                        }
                        distance_evals++;
                    }
                    if (dm > new_bmax) new_bmax = dm;
                }
                bmax[b] = new_bmax;
            }
            rescan_sb_bmax(s);
        }

        int next_r = select_next_r();
        selected[step] = s2o[next_r];
        sdm_ptr[next_r] = -1;
        int b_sel = next_r / bucket_size;
        rescan_bmax(b_sel);
        rescan_sb_bmax(b_sel / SB_GROUP);
    }

    if constexpr (Trace) trace->order = std::move(s2o);
    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = static_cast<int64_t*>(out.request().ptr);
    for (int i = 0; i < n_samples; i++) ptr[i] = selected[i];
    auto t_end = std::chrono::high_resolution_clock::now();
    int64_t full = static_cast<int64_t>(N) * static_cast<int64_t>(n_samples);
    int64_t bucket_pruned_total = bucket_pruned_points;
    int64_t total_pruned = bucket_pruned_total + bitexit_skips;
    py::dict d;
    d["indices"] = out;
    d["distance_evals"] = distance_evals;
    d["full_distance_evals"] = full;
    d["candidate_points"] = candidate_points;
    d["updated_buckets"] = updated_buckets;
    d["pruned_super_buckets"] = pruned_super_buckets;
    d["pruned_buckets"] = pruned_buckets;
    d["bucket_pruned_points"] = bucket_pruned_total;
    d["bucket_prune_ratio"] = full > 0 ? static_cast<double>(bucket_pruned_total) / static_cast<double>(full) : 0.0;
    d["bitexit_skips"] = bitexit_skips;
    d["bitexit_skip_ratio"] = candidate_points > 0 ? static_cast<double>(bitexit_skips) / static_cast<double>(candidate_points) : 0.0;
    d["total_prune_ratio"] = full > 0 ? static_cast<double>(total_pruned) / static_cast<double>(full) : 0.0;
    d["total_ms"] = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    d["curve_bits"] = curve_bits;
    d["bitexit_bits"] = bitexit_bits;
    return d;
}

py::dict bucket_bitexit_v2_fps_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts,
    int n_samples, const std::string& curve,
    int bucket_size, int start_idx, int curve_bits, int bitexit_bits
) {
    return bucket_bitexit_v2_impl(pts, n_samples, curve, bucket_size, start_idx, curve_bits, bitexit_bits);
}

struct OctNode {
    std::vector<int> idx;
    float mn[3], mx[3];
    std::vector<int> children;
    float max_dist;
};

static inline float bbox_lower_sq3(const float* ref, const float* mn, const float* mx) {
    float acc = 0.0f;
    for (int d = 0; d < 3; d++) {
        float hi = std::max(ref[d] - mx[d], 0.0f);
        float lo = std::max(mn[d] - ref[d], 0.0f);
        acc += hi * hi + lo * lo;
    }
    return acc;
}

static int build_octree_node(
    const float* pts,
    std::vector<OctNode>& nodes,
    const std::vector<int>& idx,
    int leaf_size,
    int max_depth,
    int depth
) {
    OctNode node;
    node.idx = idx;
    node.children.clear();
    node.max_dist = std::numeric_limits<float>::max();

    for (int d = 0; d < 3; d++) {
        node.mn[d] = std::numeric_limits<float>::max();
        node.mx[d] = -std::numeric_limits<float>::max();
    }
    for (int id : idx) {
        const float* p = pts + id * 3;
        for (int d = 0; d < 3; d++) {
            if (p[d] < node.mn[d]) node.mn[d] = p[d];
            if (p[d] > node.mx[d]) node.mx[d] = p[d];
        }
    }

    int node_id = static_cast<int>(nodes.size());
    nodes.push_back(std::move(node));

    if (static_cast<int>(idx.size()) <= leaf_size || depth >= max_depth) {
        return node_id;
    }

    float center[3] = {
        0.5f * (nodes[node_id].mn[0] + nodes[node_id].mx[0]),
        0.5f * (nodes[node_id].mn[1] + nodes[node_id].mx[1]),
        0.5f * (nodes[node_id].mn[2] + nodes[node_id].mx[2]),
    };
    std::vector<int> bins[8];
    for (int id : idx) {
        const float* p = pts + id * 3;
        int code = (p[0] >= center[0])
                 | ((p[1] >= center[1]) << 1)
                 | ((p[2] >= center[2]) << 2);
        bins[code].push_back(id);
    }

    for (int code = 0; code < 8; code++) {
        if (bins[code].empty()) continue;
        if (bins[code].size() == idx.size()) {
            nodes[node_id].children.clear();
            return node_id;
        }
        int child = build_octree_node(pts, nodes, bins[code], leaf_size, max_depth, depth + 1);
        nodes[node_id].children.push_back(child);
    }
    return node_id;
}

static float update_octree_node(
    int node_id,
    const float* pts,
    std::vector<OctNode>& nodes,
    const float* ref,
    std::vector<float>& dist_min,
    int64_t& distance_evals,
    int64_t& visited_nodes,
    int64_t& pruned_nodes,
    int64_t& leaf_updates
) {
    OctNode& node = nodes[node_id];
    visited_nodes++;
    float lower = bbox_lower_sq3(ref, node.mn, node.mx);
    if (lower >= node.max_dist) {
        pruned_nodes++;
        return node.max_dist;
    }

    if (node.children.empty()) {
        float m = -1.0f;
        for (int id : node.idx) {
            const float* p = pts + id * 3;
            float dx = p[0] - ref[0];
            float dy = p[1] - ref[1];
            float dz = p[2] - ref[2];
            float d = dx * dx + dy * dy + dz * dz;
            if (d < dist_min[id]) dist_min[id] = d;
            if (dist_min[id] > m) m = dist_min[id];
        }
        distance_evals += static_cast<int64_t>(node.idx.size());
        leaf_updates++;
        node.max_dist = m;
        return node.max_dist;
    }

    float m = -1.0f;
    const std::vector<int> children = node.children;
    for (int child : children) {
        float cm = update_octree_node(
            child, pts, nodes, ref, dist_min,
            distance_evals, visited_nodes, pruned_nodes, leaf_updates);
        if (cm > m) m = cm;
    }
    nodes[node_id].max_dist = m;
    return m;
}

py::dict octree_fps_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    int leaf_size,
    int start_idx,
    int max_depth
) {
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be shape (N, 3)");
    const int N = static_cast<int>(buf.shape[0]);
    const float* pts = static_cast<const float*>(buf.ptr);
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
    std::vector<OctNode> nodes;
    nodes.reserve(std::max(1, N / std::max(1, leaf_size)) * 2);
    int root = build_octree_node(pts, nodes, all, leaf_size, max_depth, 0);
    auto t1 = std::chrono::high_resolution_clock::now();

    const float INF = std::numeric_limits<float>::max();
    std::vector<float> dist_min(N, INF);
    std::vector<int64_t> selected(n_samples);
    int current = start_idx;
    int64_t distance_evals = 0;
    int64_t visited_nodes = 0;
    int64_t pruned_nodes = 0;
    int64_t leaf_updates = 0;

    auto t2 = std::chrono::high_resolution_clock::now();
    for (int step = 0; step < n_samples; step++) {
        selected[step] = current;
        update_octree_node(
            root, pts, nodes, pts + current * 3, dist_min,
            distance_evals, visited_nodes, pruned_nodes, leaf_updates);
        dist_min[current] = -1.0f;
        float best = -1.0f;
        int next = 0;
        for (int i = 0; i < N; i++) {
            if (dist_min[i] > best) {
                best = dist_min[i];
                next = i;
            }
        }
        current = next;
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = static_cast<int64_t*>(out.request().ptr);
    for (int i = 0; i < n_samples; i++) ptr[i] = selected[i];

    double preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double fps_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    int64_t full = static_cast<int64_t>(N) * static_cast<int64_t>(n_samples);

    py::dict d;
    d["indices"] = out;
    d["distance_evals"] = distance_evals;
    d["full_distance_evals"] = full;
    d["visited_nodes"] = visited_nodes;
    d["pruned_nodes"] = pruned_nodes;
    d["leaf_updates"] = leaf_updates;
    d["prune_ratio"] = full > 0 ? (1.0 - static_cast<double>(distance_evals) / static_cast<double>(full)) : 0.0;
    d["preprocess_ms"] = preprocess_ms;
    d["fps_ms"] = fps_ms;
    return d;
}

struct QuickBucket {
    std::vector<int> idx;
    float mn[3], mx[3];
    int best_idx;
    float best_dist;
};

static int widest_dim_for_indices(const float* pts, const std::vector<int>& idx) {
    float mn[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    float mx[3] = {-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
    for (int id : idx) {
        const float* p = pts + id * 3;
        for (int d = 0; d < 3; d++) {
            if (p[d] < mn[d]) mn[d] = p[d];
            if (p[d] > mx[d]) mx[d] = p[d];
        }
    }
    int best = 0;
    float span = mx[0] - mn[0];
    for (int d = 1; d < 3; d++) {
        float s = mx[d] - mn[d];
        if (s > span) { span = s; best = d; }
    }
    return best;
}

static void make_quick_bucket(const float* pts, const std::vector<int>& idx, std::vector<QuickBucket>& buckets) {
    QuickBucket b;
    b.idx = idx;
    b.best_idx = -1;
    b.best_dist = std::numeric_limits<float>::max();
    for (int d = 0; d < 3; d++) {
        b.mn[d] = std::numeric_limits<float>::max();
        b.mx[d] = -std::numeric_limits<float>::max();
    }
    for (int id : idx) {
        const float* p = pts + id * 3;
        for (int d = 0; d < 3; d++) {
            if (p[d] < b.mn[d]) b.mn[d] = p[d];
            if (p[d] > b.mx[d]) b.mx[d] = p[d];
        }
    }
    buckets.push_back(std::move(b));
}

static void build_quick_kdline_mean(
    const float* pts,
    const std::vector<int>& idx,
    int h,
    int depth,
    std::vector<QuickBucket>& buckets
) {
    if (depth >= h || idx.size() <= 1) {
        make_quick_bucket(pts, idx, buckets);
        return;
    }

    int split_dim = widest_dim_for_indices(pts, idx);
    double sum = 0.0;
    for (int id : idx) sum += pts[id * 3 + split_dim];
    float split_val = static_cast<float>(sum / static_cast<double>(idx.size()));

    std::vector<int> left, right;
    left.reserve(idx.size());
    right.reserve(idx.size());
    for (int id : idx) {
        if (pts[id * 3 + split_dim] < split_val) left.push_back(id);
        else right.push_back(id);
    }
    if (left.empty() || right.empty()) {
        std::vector<int> ordered = idx;
        std::stable_sort(ordered.begin(), ordered.end(), [&](int a, int b) {
            return pts[a * 3 + split_dim] < pts[b * 3 + split_dim];
        });
        int split_at = static_cast<int>(ordered.size() / 2);
        if (split_at <= 0) split_at = 1;
        if (split_at >= static_cast<int>(ordered.size())) split_at = static_cast<int>(ordered.size()) - 1;
        left.assign(ordered.begin(), ordered.begin() + split_at);
        right.assign(ordered.begin() + split_at, ordered.end());
    }

    build_quick_kdline_mean(pts, left, h, depth + 1, buckets);
    build_quick_kdline_mean(pts, right, h, depth + 1, buckets);
}

static inline float point_distance_sq3(const float* pts, int a, int b) {
    const float* pa = pts + a * 3;
    const float* pb = pts + b * 3;
    float dx = pa[0] - pb[0];
    float dy = pa[1] - pb[1];
    float dz = pa[2] - pb[2];
    return dx * dx + dy * dy + dz * dz;
}

static inline float point_to_ref_distance_sq3(const float* p, const float* ref) {
    float dx = p[0] - ref[0];
    float dy = p[1] - ref[1];
    float dz = p[2] - ref[2];
    return dx * dx + dy * dy + dz * dz;
}

static void refresh_quick_bucket(
    QuickBucket& bucket,
    const float* pts,
    const float* ref,
    std::vector<float>& dist_min,
    const std::vector<unsigned char>& selected_mask,
    int64_t& distance_evals,
    int64_t& memory_ops,
    int64_t& bucket_updates
) {
    float best_dist = -1.0f;
    int best_idx = bucket.idx.empty() ? -1 : bucket.idx[0];
    for (int id : bucket.idx) {
        if (selected_mask[id]) {
            dist_min[id] = -1.0f;
        } else {
            float d = point_to_ref_distance_sq3(pts + id * 3, ref);
            if (d < dist_min[id]) dist_min[id] = d;
        }
        if (dist_min[id] > best_dist) {
            best_dist = dist_min[id];
            best_idx = id;
        }
    }
    distance_evals += static_cast<int64_t>(bucket.idx.size());
    memory_ops += static_cast<int64_t>(bucket.idx.size());
    bucket_updates++;
    bucket.best_idx = best_idx;
    bucket.best_dist = best_dist;
}

py::dict quickfps_kdline_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    int h,
    int start_idx
) {
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be shape (N, 3)");
    const int N = static_cast<int>(buf.shape[0]);
    const float* pts = static_cast<const float*>(buf.ptr);
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (h < 0)
        throw std::runtime_error("h must be >= 0");

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<int> all(N);
    for (int i = 0; i < N; i++) all[i] = i;
    std::vector<QuickBucket> buckets;
    buckets.reserve(1u << std::min(h, 20));
    build_quick_kdline_mean(pts, all, h, 0, buckets);
    auto t1 = std::chrono::high_resolution_clock::now();

    std::vector<float> dist_min(N, std::numeric_limits<float>::max());
    std::vector<unsigned char> selected_mask(N, 0);
    std::vector<int64_t> selected(n_samples);
    selected[0] = start_idx;
    selected_mask[start_idx] = 1;

    int64_t distance_evals = 0;
    int64_t memory_ops = 0;
    int64_t mult_ops = 0;
    int64_t bucket_updates = 0;
    int64_t skipped_bucket_updates = 0;

    auto t2 = std::chrono::high_resolution_clock::now();
    const float* seed = pts + start_idx * 3;
    for (auto& bucket : buckets) {
        refresh_quick_bucket(
            bucket, pts, seed, dist_min, selected_mask,
            distance_evals, memory_ops, bucket_updates);
    }

    for (int out_idx = 1; out_idx < n_samples; out_idx++) {
        float best_dist = -1.0f;
        int winner_bucket = 0;
        int winner_idx = 0;
        for (int b = 0; b < static_cast<int>(buckets.size()); b++) {
            if (buckets[b].best_dist > best_dist) {
                best_dist = buckets[b].best_dist;
                winner_bucket = b;
                winner_idx = buckets[b].best_idx;
            }
        }
        (void)winner_bucket;
        selected[out_idx] = winner_idx;
        selected_mask[winner_idx] = 1;
        const float* ref = pts + winner_idx * 3;

        for (auto& bucket : buckets) {
            float last_dist = bucket.best_dist;
            int best_idx = bucket.best_idx;
            float cur_dist = point_distance_sq3(pts, winner_idx, best_idx);
            mult_ops++;
            float bound_dist = bbox_lower_sq3(ref, bucket.mn, bucket.mx);
            mult_ops++;
            if (cur_dist <= last_dist || bound_dist < last_dist) {
                refresh_quick_bucket(
                    bucket, pts, ref, dist_min, selected_mask,
                    distance_evals, memory_ops, bucket_updates);
            } else {
                skipped_bucket_updates++;
            }
        }
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = static_cast<int64_t*>(out.request().ptr);
    for (int i = 0; i < n_samples; i++) ptr[i] = selected[i];

    double preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double fps_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    int64_t full = static_cast<int64_t>(N) * static_cast<int64_t>(n_samples);

    py::dict d;
    d["indices"] = out;
    d["distance_evals"] = distance_evals;
    d["full_distance_evals"] = full;
    d["memory_ops"] = memory_ops;
    d["mult_ops"] = mult_ops;
    d["bucket_updates"] = bucket_updates;
    d["skipped_bucket_updates"] = skipped_bucket_updates;
    d["prune_ratio"] = full > 0 ? (1.0 - static_cast<double>(distance_evals) / static_cast<double>(full)) : 0.0;
    d["visited_ratio"] = full > 0 ? (static_cast<double>(memory_ops) / static_cast<double>(full)) : 0.0;
    d["preprocess_ms"] = preprocess_ms;
    d["fps_ms"] = fps_ms;
    return d;
}

struct BitExitFPSCPUResult {
    std::vector<int64_t> indices;
    int64_t exact_evals = 0;
    int64_t bitexit_skips = 0;
    int64_t selected_skips = 0;
    double preprocess_ms = 0.0;
    double fps_ms = 0.0;
};

struct VanillaFPSCPUResult {
    std::vector<int64_t> indices;
    int64_t exact_evals = 0;
    double preprocess_ms = 0.0;
    double fps_ms = 0.0;
};

static VanillaFPSCPUResult vanilla_fps_cpp_impl_raw(
    const float* pts,
    int N,
    int n_samples,
    int start_idx
) {
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");

    std::vector<float> dist_min(N, std::numeric_limits<float>::infinity());
    std::vector<int64_t> selected(n_samples);
    int current = start_idx;
    int64_t exact_evals = 0;

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int s = 0; s < n_samples; s++) {
        selected[s] = current;
        const float rx = pts[current * 3 + 0];
        const float ry = pts[current * 3 + 1];
        const float rz = pts[current * 3 + 2];
        for (int i = 0; i < N; i++) {
            float old = dist_min[i];
            if (old < 0.0f) continue;
            float dx = pts[i * 3 + 0] - rx;
            float dy = pts[i * 3 + 1] - ry;
            float dz = pts[i * 3 + 2] - rz;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < old) dist_min[i] = d2;
            exact_evals++;
        }
        dist_min[current] = -1.0f;
        current = 0;
        float best = dist_min[0];
        for (int i = 1; i < N; i++) {
            if (dist_min[i] > best) {
                best = dist_min[i];
                current = i;
            }
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    VanillaFPSCPUResult result;
    result.indices = std::move(selected);
    result.exact_evals = exact_evals;
    result.preprocess_ms = 0.0;
    result.fps_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return result;
}

static BitExitFPSCPUResult bitexit_fps_cpp_impl_raw(
    const float* pts,
    int N,
    int n_samples,
    int bits,
    int start_idx
) {
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bits < 1 || bits > 20)
        throw std::runtime_error("bits must be in [1, 20] for bitexit_FPS");

    auto t0 = std::chrono::high_resolution_clock::now();
    float lo[3] = {pts[0], pts[1], pts[2]};
    float hi[3] = {pts[0], pts[1], pts[2]};
    for (int i = 1; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            float v = pts[i * 3 + d];
            lo[d] = std::min(lo[d], v);
            hi[d] = std::max(hi[d], v);
        }
    }
    int grid = (1 << bits) - 1;
    float span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
    span = std::max(span, 1e-9f);
    float scale = span / static_cast<float>(grid);
    float inv_scale = 1.0f / scale;

    const float bound_scale_sq = scale * scale * 0.99f;

    std::vector<int> qxv(N), qyv(N), qzv(N);
    for (int i = 0; i < N; i++) {
        int qx = static_cast<int>(std::lrint((pts[i * 3 + 0] - lo[0]) * inv_scale));
        int qy = static_cast<int>(std::lrint((pts[i * 3 + 1] - lo[1]) * inv_scale));
        int qz = static_cast<int>(std::lrint((pts[i * 3 + 2] - lo[2]) * inv_scale));
        qxv[i] = std::max(0, std::min(grid, qx));
        qyv[i] = std::max(0, std::min(grid, qy));
        qzv[i] = std::max(0, std::min(grid, qz));
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    std::vector<float> dist_min(N, std::numeric_limits<float>::infinity());
    std::vector<int64_t> selected(n_samples);
    int current = start_idx;
    int64_t exact_evals = 0;
    int64_t bitexit_skips = 0;
    int64_t selected_skips = 0;

    auto t2 = std::chrono::high_resolution_clock::now();
    for (int s = 0; s < n_samples; s++) {
        selected[s] = current;
        const float rx = pts[current * 3 + 0];
        const float ry = pts[current * 3 + 1];
        const float rz = pts[current * 3 + 2];
        const int qx = qxv[current];
        const int qy = qyv[current];
        const int qz = qzv[current];

        for (int i = 0; i < N; i++) {
            float old = dist_min[i];
            if (old < 0.0f) {
                selected_skips++;
                continue;
            }
            if (s > 0) {
                int64_t lb_units = bitexit_lower_bound_units_sq(qx, qy, qz, qxv[i], qyv[i], qzv[i]);
                double lb = static_cast<double>(lb_units) * static_cast<double>(bound_scale_sq);
                if (lb >= static_cast<double>(old)) {
                    bitexit_skips++;
                    continue;
                }
            }

            float dx = pts[i * 3 + 0] - rx;
            float dy = pts[i * 3 + 1] - ry;
            float dz = pts[i * 3 + 2] - rz;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < old) dist_min[i] = d2;
            exact_evals++;
        }
        dist_min[current] = -1.0f;
        current = 0;
        float best = dist_min[0];
        for (int i = 1; i < N; i++) {
            if (dist_min[i] > best) {
                best = dist_min[i];
                current = i;
            }
        }
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    BitExitFPSCPUResult result;
    result.indices = std::move(selected);
    result.exact_evals = exact_evals;
    result.bitexit_skips = bitexit_skips;
    result.selected_skips = selected_skips;
    result.preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    result.fps_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    return result;
}

template<bool Trace = false>
static BitExitFPSCPUResult bitexit_v2_fps_cpp_impl_raw(
    const float* pts,
    int N,
    int n_samples,
    int bits,
    int start_idx, UpdateTrace* trace = nullptr
) {
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bits < 1 || bits > 20)
        throw std::runtime_error("bits must be in [1, 20] for bitexit_v2_FPS");

    auto t0 = std::chrono::high_resolution_clock::now();
    float lo[3] = {pts[0], pts[1], pts[2]};
    float hi[3] = {pts[0], pts[1], pts[2]};
    for (int i = 1; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            float v = pts[i * 3 + d];
            lo[d] = std::min(lo[d], v);
            hi[d] = std::max(hi[d], v);
        }
    }
    int grid = (1 << bits) - 1;
    float span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
    span = std::max(span, 1e-9f);
    float scale = span / static_cast<float>(grid);
    float inv_scale = 1.0f / scale;

    std::vector<int> qxv(N), qyv(N), qzv(N);
    for (int i = 0; i < N; i++) {
        int qx = static_cast<int>(std::lrint((pts[i * 3 + 0] - lo[0]) * inv_scale));
        int qy = static_cast<int>(std::lrint((pts[i * 3 + 1] - lo[1]) * inv_scale));
        int qz = static_cast<int>(std::lrint((pts[i * 3 + 2] - lo[2]) * inv_scale));
        qxv[i] = std::max(0, std::min(grid, qx));
        qyv[i] = std::max(0, std::min(grid, qy));
        qzv[i] = std::max(0, std::min(grid, qz));
    }
    std::vector<int> mss_lut = build_bitexit_mss_lut(grid);
    const int* __restrict__ mss_lut_ptr = mss_lut.data();
    auto t1 = std::chrono::high_resolution_clock::now();

    if (bits <= 14) {
        const int32_t INF32 = std::numeric_limits<int32_t>::max();
        std::vector<int32_t> dist_min(N, INF32);
        std::vector<int64_t> selected(n_samples);
        int current = start_idx;
        int64_t quantized_evals = 0;
        int64_t bitexit_skips = 0;
        int64_t selected_skips = 0;

        auto t2 = std::chrono::high_resolution_clock::now();
        for (int s = 0; s < n_samples; s++) {
            selected[s] = current;
            const int qx = qxv[current];
            const int qy = qyv[current];
            const int qz = qzv[current];
            int next_current = 0;
            int32_t best = -1;

            for (int i = 0; i < N; i++) {
                int32_t old = dist_min[i];
                if (old < 0) {
                    selected_skips++;
                    continue;
                }
                int32_t candidate = old;
                if (s > 0) {
                    int32_t lb_units = bitexit_lower_bound_units_sq_lut_i32(
                        qx, qy, qz, qxv[i], qyv[i], qzv[i], mss_lut_ptr);
                    if (lb_units >= old) {
                        bitexit_skips++;
                        if (i != current && candidate > best) {
                            best = candidate;
                            next_current = i;
                        }
                        continue;
                    }
                }

                int dx = qxv[i] - qx;
                int dy = qyv[i] - qy;
                int dz = qzv[i] - qz;
                int32_t d2 = static_cast<int32_t>(dx * dx + dy * dy + dz * dz);
                if (d2 < old) {
                    dist_min[i] = d2;
                    candidate = d2;
                }
                quantized_evals++;
                if (i != current && candidate > best) {
                    best = candidate;
                    next_current = i;
                }
            }
            dist_min[current] = -1;
            current = next_current;
        }
        auto t3 = std::chrono::high_resolution_clock::now();

        BitExitFPSCPUResult result;
        result.indices = std::move(selected);
        result.exact_evals = quantized_evals;
        result.bitexit_skips = bitexit_skips;
        result.selected_skips = selected_skips;
        result.preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        result.fps_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        return result;
    }

    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> dist_min(N, INF);
    std::vector<int64_t> selected(n_samples);
    int current = start_idx;
    int64_t quantized_evals = 0;
    int64_t bitexit_skips = 0;
    int64_t selected_skips = 0;

    auto t2 = std::chrono::high_resolution_clock::now();
    for (int s = 0; s < n_samples; s++) {
        selected[s] = current;
        const int qx = qxv[current];
        const int qy = qyv[current];
        const int qz = qzv[current];
        int next_current = 0;
        int64_t best = -1;

        if (N >= 32768) {
            int64_t step_evals = 0;
            int64_t step_bitexit_skips = 0;
            int64_t step_selected_skips = 0;
            int step_best_idx = N;
            int64_t step_best = -1;
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                int local_best_idx = N;
                int64_t local_best = -1;
                int64_t local_evals = 0;
                int64_t local_bitexit_skips = 0;
                int64_t local_selected_skips = 0;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int i = 0; i < N; i++) {
                    int64_t old = dist_min[i];
                    if (old < 0) {
                        local_selected_skips++;
                        continue;
                    }
                    int64_t candidate = old;
                    if (s > 0) {
                        int64_t lb_units = bitexit_lower_bound_units_sq_lut(qx, qy, qz, qxv[i], qyv[i], qzv[i], mss_lut_ptr);
                        if (lb_units >= old) {
                            local_bitexit_skips++;
                            if (i != current) reduce_best_candidate(i, candidate, local_best_idx, local_best);
                            continue;
                        }
                    }

                    int64_t dx = static_cast<int64_t>(qxv[i]) - static_cast<int64_t>(qx);
                    int64_t dy = static_cast<int64_t>(qyv[i]) - static_cast<int64_t>(qy);
                    int64_t dz = static_cast<int64_t>(qzv[i]) - static_cast<int64_t>(qz);
                    int64_t d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < old) {
                        dist_min[i] = d2;
                        candidate = d2;
                    }
                    local_evals++;
                    if (i != current) reduce_best_candidate(i, candidate, local_best_idx, local_best);
                }
#ifdef _OPENMP
#pragma omp critical
#endif
                {
                    step_evals += local_evals;
                    step_bitexit_skips += local_bitexit_skips;
                    step_selected_skips += local_selected_skips;
                    reduce_best_candidate(local_best_idx, local_best, step_best_idx, step_best);
                }
            }
            quantized_evals += step_evals;
            bitexit_skips += step_bitexit_skips;
            selected_skips += step_selected_skips;
            if (step_best_idx < N) {
                best = step_best;
                next_current = step_best_idx;
            }
        } else {
            for (int i = 0; i < N; i++) {
                int64_t old = dist_min[i];
                if (old < 0) {
                    selected_skips++;
                    continue;
                }
                int64_t candidate = old;
                if (s > 0) {
                    int64_t lb_units = bitexit_lower_bound_units_sq_lut(qx, qy, qz, qxv[i], qyv[i], qzv[i], mss_lut_ptr);
                    if (lb_units >= old) {
                        if constexpr (Trace) trace->frames[s][i] = 'b';
                        bitexit_skips++;
                        if (i != current && candidate > best) {
                            best = candidate;
                            next_current = i;
                        }
                        continue;
                    }
                }

                if constexpr (Trace) trace->frames[s][i] = 'e';
                int64_t dx = static_cast<int64_t>(qxv[i]) - static_cast<int64_t>(qx);
                int64_t dy = static_cast<int64_t>(qyv[i]) - static_cast<int64_t>(qy);
                int64_t dz = static_cast<int64_t>(qzv[i]) - static_cast<int64_t>(qz);
                int64_t d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < old) {
                    dist_min[i] = d2;
                    candidate = d2;
                }
                quantized_evals++;
                if (i != current && candidate > best) {
                    best = candidate;
                    next_current = i;
                }
            }
        }
        dist_min[current] = -1;
        current = next_current;
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    BitExitFPSCPUResult result;
    result.indices = std::move(selected);
    result.exact_evals = quantized_evals;
    result.bitexit_skips = bitexit_skips;
    result.selected_skips = selected_skips;
    result.preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    result.fps_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    return result;
}

static BitExitFPSCPUResult bitexit_v2_qfps_cpp_impl_raw(
    const int* qpts,
    int N,
    int n_samples,
    int start_idx
) {
    if (N <= 0) throw std::runtime_error("qpts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");

    auto t0 = std::chrono::high_resolution_clock::now();
    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> dist_min(N, INF);
    std::vector<int64_t> selected(n_samples);
    int current = start_idx;
    int64_t quantized_evals = 0;
    int64_t bitexit_skips = 0;
    int64_t selected_skips = 0;
    int max_diff = 0;
    for (int i = 0; i < N; i++) {
        max_diff = std::max(max_diff, qpts[i * 3 + 0]);
        max_diff = std::max(max_diff, qpts[i * 3 + 1]);
        max_diff = std::max(max_diff, qpts[i * 3 + 2]);
    }
    std::vector<int> mss_lut = build_bitexit_mss_lut(max_diff);
    const int* __restrict__ mss_lut_ptr = mss_lut.data();
    auto t1 = std::chrono::high_resolution_clock::now();

    if (max_diff <= 16383) {
        const int32_t INF32 = std::numeric_limits<int32_t>::max();
        std::vector<int32_t> dist_min32(N, INF32);

        for (int s = 0; s < n_samples; s++) {
            selected[s] = current;
            const int qx = qpts[current * 3 + 0];
            const int qy = qpts[current * 3 + 1];
            const int qz = qpts[current * 3 + 2];
            int next_current = 0;
            int32_t best = -1;

            for (int i = 0; i < N; i++) {
                int32_t old = dist_min32[i];
                if (old < 0) {
                    selected_skips++;
                    continue;
                }
                int32_t candidate = old;
                if (s > 0) {
                    int32_t lb_units = bitexit_lower_bound_units_sq_lut_i32(
                        qx, qy, qz,
                        qpts[i * 3 + 0], qpts[i * 3 + 1], qpts[i * 3 + 2],
                        mss_lut_ptr);
                    if (lb_units >= old) {
                        bitexit_skips++;
                        if (i != current && candidate > best) {
                            best = candidate;
                            next_current = i;
                        }
                        continue;
                    }
                }

                int dx = qpts[i * 3 + 0] - qx;
                int dy = qpts[i * 3 + 1] - qy;
                int dz = qpts[i * 3 + 2] - qz;
                int32_t d2 = static_cast<int32_t>(dx * dx + dy * dy + dz * dz);
                if (d2 < old) {
                    dist_min32[i] = d2;
                    candidate = d2;
                }
                quantized_evals++;
                if (i != current && candidate > best) {
                    best = candidate;
                    next_current = i;
                }
            }
            dist_min32[current] = -1;
            current = next_current;
        }
        auto t2 = std::chrono::high_resolution_clock::now();

        BitExitFPSCPUResult result;
        result.indices = std::move(selected);
        result.exact_evals = quantized_evals;
        result.bitexit_skips = bitexit_skips;
        result.selected_skips = selected_skips;
        result.preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        result.fps_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        return result;
    }

    for (int s = 0; s < n_samples; s++) {
        selected[s] = current;
        const int qx = qpts[current * 3 + 0];
        const int qy = qpts[current * 3 + 1];
        const int qz = qpts[current * 3 + 2];
        int next_current = 0;
        int64_t best = -1;

        if (N >= 32768) {
            int64_t step_evals = 0;
            int64_t step_bitexit_skips = 0;
            int64_t step_selected_skips = 0;
            int step_best_idx = N;
            int64_t step_best = -1;
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                int local_best_idx = N;
                int64_t local_best = -1;
                int64_t local_evals = 0;
                int64_t local_bitexit_skips = 0;
                int64_t local_selected_skips = 0;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int i = 0; i < N; i++) {
                    int64_t old = dist_min[i];
                    if (old < 0) {
                        local_selected_skips++;
                        continue;
                    }
                    int64_t candidate = old;
                    if (s > 0) {
                        int64_t lb_units = bitexit_lower_bound_units_sq_lut(
                            qx, qy, qz,
                            qpts[i * 3 + 0], qpts[i * 3 + 1], qpts[i * 3 + 2],
                            mss_lut_ptr);
                        if (lb_units >= old) {
                            local_bitexit_skips++;
                            if (i != current) reduce_best_candidate(i, candidate, local_best_idx, local_best);
                            continue;
                        }
                    }

                    int64_t dx = static_cast<int64_t>(qpts[i * 3 + 0]) - static_cast<int64_t>(qx);
                    int64_t dy = static_cast<int64_t>(qpts[i * 3 + 1]) - static_cast<int64_t>(qy);
                    int64_t dz = static_cast<int64_t>(qpts[i * 3 + 2]) - static_cast<int64_t>(qz);
                    int64_t d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < old) {
                        dist_min[i] = d2;
                        candidate = d2;
                    }
                    local_evals++;
                    if (i != current) reduce_best_candidate(i, candidate, local_best_idx, local_best);
                }
#ifdef _OPENMP
#pragma omp critical
#endif
                {
                    step_evals += local_evals;
                    step_bitexit_skips += local_bitexit_skips;
                    step_selected_skips += local_selected_skips;
                    reduce_best_candidate(local_best_idx, local_best, step_best_idx, step_best);
                }
            }
            quantized_evals += step_evals;
            bitexit_skips += step_bitexit_skips;
            selected_skips += step_selected_skips;
            if (step_best_idx < N) {
                best = step_best;
                next_current = step_best_idx;
            }
        } else {
            for (int i = 0; i < N; i++) {
                int64_t old = dist_min[i];
                if (old < 0) {
                    selected_skips++;
                    continue;
                }
                int64_t candidate = old;
                if (s > 0) {
                    int64_t lb_units = bitexit_lower_bound_units_sq_lut(
                        qx, qy, qz,
                        qpts[i * 3 + 0], qpts[i * 3 + 1], qpts[i * 3 + 2],
                        mss_lut_ptr);
                    if (lb_units >= old) {
                        bitexit_skips++;
                        if (i != current && candidate > best) {
                            best = candidate;
                            next_current = i;
                        }
                        continue;
                    }
                }

                int64_t dx = static_cast<int64_t>(qpts[i * 3 + 0]) - static_cast<int64_t>(qx);
                int64_t dy = static_cast<int64_t>(qpts[i * 3 + 1]) - static_cast<int64_t>(qy);
                int64_t dz = static_cast<int64_t>(qpts[i * 3 + 2]) - static_cast<int64_t>(qz);
                int64_t d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < old) {
                    dist_min[i] = d2;
                    candidate = d2;
                }
                quantized_evals++;
                if (i != current && candidate > best) {
                    best = candidate;
                    next_current = i;
                }
            }
        }
        dist_min[current] = -1;
        current = next_current;
    }
    auto t2 = std::chrono::high_resolution_clock::now();

    BitExitFPSCPUResult result;
    result.indices = std::move(selected);
    result.exact_evals = quantized_evals;
    result.bitexit_skips = bitexit_skips;
    result.selected_skips = selected_skips;
    result.preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    result.fps_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return result;
}

py::dict bitexit_fps_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    int bits,
    int start_idx
) {
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = static_cast<int>(buf.shape[0]);
    const float* pts = static_cast<const float*>(buf.ptr);
    BitExitFPSCPUResult result = bitexit_fps_cpp_impl_raw(pts, N, n_samples, bits, start_idx);

    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = static_cast<int64_t*>(out.request().ptr);
    for (int i = 0; i < n_samples; i++) ptr[i] = result.indices[i];

    int64_t full = static_cast<int64_t>(N) * static_cast<int64_t>(n_samples);
    py::dict d;
    d["indices"] = out;
    d["distance_evals"] = result.exact_evals;
    d["full_distance_evals"] = full;
    d["bitexit_skips"] = result.bitexit_skips;
    d["selected_skips"] = result.selected_skips;
    d["skip_ratio"] = full > 0 ? static_cast<double>(result.bitexit_skips) / static_cast<double>(full) : 0.0;
    d["preprocess_ms"] = result.preprocess_ms;
    d["fps_ms"] = result.fps_ms;
    d["bits"] = bits;
    return d;
}

py::dict bitexit_v2_fps_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    int bits,
    int start_idx
) {
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = static_cast<int>(buf.shape[0]);
    const float* pts = static_cast<const float*>(buf.ptr);
    BitExitFPSCPUResult result = bitexit_v2_fps_cpp_impl_raw(pts, N, n_samples, bits, start_idx);

    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = static_cast<int64_t*>(out.request().ptr);
    for (int i = 0; i < n_samples; i++) ptr[i] = result.indices[i];

    int64_t full = static_cast<int64_t>(N) * static_cast<int64_t>(n_samples);
    py::dict d;
    d["indices"] = out;
    d["distance_evals"] = result.exact_evals;
    d["full_distance_evals"] = full;
    d["bitexit_skips"] = result.bitexit_skips;
    d["skip_ratio"] = full > 0 ? static_cast<double>(result.bitexit_skips) / static_cast<double>(full) : 0.0;
    d["preprocess_ms"] = result.preprocess_ms;
    d["fps_ms"] = result.fps_ms;
    d["bits"] = bits;
    return d;
}

py::dict bitexit_v2_qfps_cpp(
    py::array_t<int, py::array::c_style | py::array::forcecast> qpts_arr,
    int n_samples,
    int start_idx
) {
    auto buf = qpts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("qpts must be (N, 3) int32");
    const int N = static_cast<int>(buf.shape[0]);
    const int* qpts = static_cast<const int*>(buf.ptr);
    BitExitFPSCPUResult result = bitexit_v2_qfps_cpp_impl_raw(qpts, N, n_samples, start_idx);

    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = static_cast<int64_t*>(out.request().ptr);
    for (int i = 0; i < n_samples; i++) ptr[i] = result.indices[i];

    int64_t full = static_cast<int64_t>(N) * static_cast<int64_t>(n_samples);
    py::dict d;
    d["indices"] = out;
    d["distance_evals"] = result.exact_evals;
    d["full_distance_evals"] = full;
    d["bitexit_skips"] = result.bitexit_skips;
    d["skip_ratio"] = full > 0 ? static_cast<double>(result.bitexit_skips) / static_cast<double>(full) : 0.0;
    d["preprocess_ms"] = result.preprocess_ms;
    d["fps_ms"] = result.fps_ms;
    d["bits"] = 0;
    return d;
}

py::array_t<int64_t> flashfps_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    double prune_ratio,
    int start_idx
) {
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = static_cast<int>(buf.shape[0]);
    const float* pts = static_cast<const float*>(buf.ptr);
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (prune_ratio < 0.0 || prune_ratio > 1.0)
        throw std::runtime_error("prune_ratio must be within [0, 1]");

    const double keep_ratio = 1.0 - prune_ratio;
    const int prefix_size = static_cast<int>(static_cast<double>(N) * keep_ratio);
    const int sample_rate = std::max(1, N / n_samples);
    const int leaf_k = static_cast<int>(static_cast<double>(prefix_size) / static_cast<double>(sample_rate));
    const int actual_k = N / sample_rate;
    const int target_k = std::min(n_samples, actual_k);

    auto out = py::array_t<int64_t>(target_k);
    auto* out_ptr = static_cast<int64_t*>(out.request().ptr);
    if (target_k == 0) return out;

    std::vector<int64_t> leaf_idx;
    if (leaf_k > 0 && prefix_size >= leaf_k) {
        const int leaf_start = prefix_size > 0 ? ((start_idx % prefix_size) + prefix_size) % prefix_size : 0;
        VanillaFPSCPUResult leaf = vanilla_fps_cpp_impl_raw(pts, prefix_size, leaf_k, leaf_start);
        leaf_idx = std::move(leaf.indices);
    }

    std::vector<uint8_t> selected_mask(std::max(prefix_size, 0), 0);
    int write = 0;
    for (int64_t idx : leaf_idx) {
        if (write >= target_k) break;
        if (idx < 0 || idx >= prefix_size) continue;
        if (selected_mask[(size_t)idx]) continue;
        selected_mask[(size_t)idx] = 1;
        out_ptr[write++] = idx;
    }
    for (int i = 0; i < prefix_size && write < target_k; ++i) {
        if (!selected_mask[(size_t)i]) out_ptr[write++] = i;
    }
    for (int i = prefix_size; i < N && write < target_k; ++i) {
        out_ptr[write++] = i;
    }
    if (write != target_k) throw std::runtime_error("FlashFPS output assembly count mismatch");
    return out;
}

py::dict bitnn_fps_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    int bits,
    int start_idx
) {
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = static_cast<int>(buf.shape[0]);
    const float* pts = static_cast<const float*>(buf.ptr);
    if (N <= 0) throw std::runtime_error("pts must be non-empty");
    if (n_samples < 1 || n_samples > N)
        throw std::runtime_error("n_samples out of range [1, N]");
    if (start_idx < 0 || start_idx >= N)
        throw std::runtime_error("start_idx out of range");
    if (bits < 1 || bits > 20)
        throw std::runtime_error("bits must be in [1, 20] for bitnn_FPS");

    auto t0 = std::chrono::high_resolution_clock::now();
    float lo[3] = {pts[0], pts[1], pts[2]};
    float hi[3] = {pts[0], pts[1], pts[2]};
    for (int i = 1; i < N; i++) {
        for (int d = 0; d < 3; d++) {
            float v = pts[i * 3 + d];
            lo[d] = std::min(lo[d], v);
            hi[d] = std::max(hi[d], v);
        }
    }
    int grid = (1 << bits) - 1;
    float span = std::max(std::max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]);
    span = std::max(span, 1e-9f);
    float scale = span / static_cast<float>(grid);
    std::vector<int> qxv(N), qyv(N), qzv(N);
    for (int i = 0; i < N; i++) {
        int qx = static_cast<int>(std::lrint((pts[i * 3 + 0] - lo[0]) / scale));
        int qy = static_cast<int>(std::lrint((pts[i * 3 + 1] - lo[1]) / scale));
        int qz = static_cast<int>(std::lrint((pts[i * 3 + 2] - lo[2]) / scale));
        qxv[i] = std::max(0, std::min(grid, qx));
        qyv[i] = std::max(0, std::min(grid, qy));
        qzv[i] = std::max(0, std::min(grid, qz));
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<int64_t> dist_min(N, INF);
    std::vector<int64_t> selected(n_samples);
    int current = start_idx;
    int64_t bit_steps = 0;
    int64_t early_exits = 0;
    int64_t saved_bits = 0;

    auto t2 = std::chrono::high_resolution_clock::now();
    for (int s = 0; s < n_samples; s++) {
        selected[s] = current;
        int qx = qxv[current], qy = qyv[current], qz = qzv[current];
        for (int i = 0; i < N; i++) {
            if (dist_min[i] < 0) continue;
            if (bits == 16) {
                dist_min[i] = bitserial_update_dist2_16_prefix4(
                    qx, qy, qz, qxv[i], qyv[i], qzv[i], dist_min[i],
                    bit_steps, early_exits, saved_bits
                );
            } else {
                dist_min[i] = bitserial_update_dist2(
                    qx, qy, qz, qxv[i], qyv[i], qzv[i], bits, dist_min[i],
                    bit_steps, early_exits, saved_bits
                );
            }
        }
        dist_min[current] = -1;
        current = 0;
        int64_t best = dist_min[0];
        for (int i = 1; i < N; i++) {
            if (dist_min[i] > best) {
                best = dist_min[i];
                current = i;
            }
        }
    }
    auto t3 = std::chrono::high_resolution_clock::now();

    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = static_cast<int64_t*>(out.request().ptr);
    for (int i = 0; i < n_samples; i++) ptr[i] = selected[i];

    int64_t full = static_cast<int64_t>(N) * static_cast<int64_t>(n_samples);
    int64_t full_bit_steps = full * bits;
    py::dict d;
    d["indices"] = out;
    d["full_distance_evals"] = full;
    d["bit_steps"] = bit_steps;
    d["full_bit_steps"] = full_bit_steps;
    d["early_exits"] = early_exits;
    d["saved_bits"] = saved_bits;
    d["bit_skip_ratio"] = full_bit_steps > 0 ? static_cast<double>(saved_bits) / static_cast<double>(full_bit_steps) : 0.0;
    d["preprocess_ms"] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    d["fps_ms"] = std::chrono::duration<double, std::milli>(t3 - t2).count();
    d["bits"] = bits;
    return d;
}

py::array_t<int64_t> pnnpu_hfps_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    std::tuple<int, int, int> grid_size,
    int sparse_factor,
    int start_idx,
    py::object xyz_min_obj,
    py::object xyz_max_obj,
    int bits
) {
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = static_cast<int>(buf.shape[0]);
    const float* pts = static_cast<const float*>(buf.ptr);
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
        const float* p = static_cast<const float*>(req.ptr);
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
        const float* p = static_cast<const float*>(req.ptr);
        for (int d = 0; d < 3; d++) hi[d] = p[d];
    } else {
        hi[0] = pts[0]; hi[1] = pts[1]; hi[2] = pts[2];
        for (int i = 1; i < N; i++) {
            for (int d = 0; d < 3; d++) hi[d] = std::max(hi[d], pts[i * 3 + d]);
        }
    }

    float denom[3];
    for (int d = 0; d < 3; d++) denom[d] = std::max(hi[d] - lo[d], 1e-12f);
    std::vector<int> block_id(N);
    std::vector<int> block_count(num_blocks, 0);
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
    }

    std::vector<int> sparse_global_idx;
    sparse_global_idx.reserve((N + sparse_factor - 1) / sparse_factor);
    std::vector<float> sparse_pts;
    sparse_pts.reserve((size_t)sparse_global_idx.capacity() * 3);
    for (int i = 0; i < N; i += sparse_factor) {
        sparse_global_idx.push_back(i);
        sparse_pts.push_back(pts[i * 3 + 0]);
        sparse_pts.push_back(pts[i * 3 + 1]);
        sparse_pts.push_back(pts[i * 3 + 2]);
    }

    const int coarse_npoint = n_samples / sparse_factor;
    VanillaFPSCPUResult coarse_result =
        vanilla_fps_cpp_impl_raw(sparse_pts.data(), (int)sparse_global_idx.size(), coarse_npoint, start_idx % (int)sparse_global_idx.size());
    const int64_t* coarse_local = coarse_result.indices.data();

    std::vector<int> quota(num_blocks, 0);
    for (int i = 0; i < coarse_npoint; i++) {
        int g = sparse_global_idx[(int)coarse_local[i]];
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

    std::vector<int> block_offsets(num_blocks + 1, 0);
    for (int b = 0; b < num_blocks; b++) block_offsets[b + 1] = block_offsets[b] + block_count[b];
    std::vector<int> block_write = block_offsets;
    std::vector<int> reordered_orig_idx(N);
    std::vector<float> reordered_pts((size_t)N * 3);
    for (int i = 0; i < N; i++) {
        int bid = block_id[i];
        int dst = block_write[bid]++;
        reordered_orig_idx[dst] = i;
        reordered_pts[(size_t)dst * 3 + 0] = pts[i * 3 + 0];
        reordered_pts[(size_t)dst * 3 + 1] = pts[i * 3 + 1];
        reordered_pts[(size_t)dst * 3 + 2] = pts[i * 3 + 2];
    }

    std::vector<int64_t> selected;
    selected.reserve(n_samples);
    for (int b = 0; b < num_blocks; b++) {
        int nb = quota[b];
        if (nb == 0) continue;
        int begin = block_offsets[b];
        int count = block_count[b];
        VanillaFPSCPUResult local_result =
            vanilla_fps_cpp_impl_raw(reordered_pts.data() + (size_t)begin * 3, count, nb, 0);
        const int64_t* local_idx = local_result.indices.data();
        for (int i = 0; i < nb; i++) selected.push_back((int64_t)reordered_orig_idx[begin + (int)local_idx[i]]);
    }

    if ((int)selected.size() != n_samples)
        throw std::runtime_error("Internal PNNPU-HFPS selection size mismatch");

    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = static_cast<int64_t*>(out.request().ptr);
    for (int i = 0; i < n_samples; i++) ptr[i] = selected[i];
    return out;
}

py::dict pnnpu_hfps_cpp_stats(
    py::array_t<float, py::array::c_style | py::array::forcecast> pts_arr,
    int n_samples,
    std::tuple<int, int, int> grid_size,
    int sparse_factor,
    int start_idx,
    py::object xyz_min_obj,
    py::object xyz_max_obj,
    int bits
) {
    auto t_total0 = std::chrono::high_resolution_clock::now();
    auto buf = pts_arr.request();
    if (buf.ndim != 2 || buf.shape[1] != 3)
        throw std::runtime_error("pts must be (N, 3) float32");
    const int N = static_cast<int>(buf.shape[0]);
    const float* pts = static_cast<const float*>(buf.ptr);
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
    const int num_blocks = bx * by * bz;

    float lo[3], hi[3];
    if (!xyz_min_obj.is_none()) {
        auto arr = py::array_t<float, py::array::c_style | py::array::forcecast>(xyz_min_obj);
        auto req = arr.request();
        const float* p = static_cast<const float*>(req.ptr);
        for (int d = 0; d < 3; d++) lo[d] = p[d];
    } else {
        lo[0] = pts[0]; lo[1] = pts[1]; lo[2] = pts[2];
        for (int i = 1; i < N; i++) for (int d = 0; d < 3; d++) lo[d] = std::min(lo[d], pts[i * 3 + d]);
    }
    if (!xyz_max_obj.is_none()) {
        auto arr = py::array_t<float, py::array::c_style | py::array::forcecast>(xyz_max_obj);
        auto req = arr.request();
        const float* p = static_cast<const float*>(req.ptr);
        for (int d = 0; d < 3; d++) hi[d] = p[d];
    } else {
        hi[0] = pts[0]; hi[1] = pts[1]; hi[2] = pts[2];
        for (int i = 1; i < N; i++) for (int d = 0; d < 3; d++) hi[d] = std::max(hi[d], pts[i * 3 + d]);
    }

    auto t_part0 = std::chrono::high_resolution_clock::now();
    float denom[3];
    for (int d = 0; d < 3; d++) denom[d] = std::max(hi[d] - lo[d], 1e-12f);
    std::vector<int> block_id(N);
    std::vector<int> block_count(num_blocks, 0);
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
    }
    auto t_part1 = std::chrono::high_resolution_clock::now();

    std::vector<int> sparse_global_idx;
    sparse_global_idx.reserve((N + sparse_factor - 1) / sparse_factor);
    std::vector<float> sparse_pts;
    sparse_pts.reserve((size_t)sparse_global_idx.capacity() * 3);
    for (int i = 0; i < N; i += sparse_factor) {
        sparse_global_idx.push_back(i);
        sparse_pts.push_back(pts[i * 3 + 0]);
        sparse_pts.push_back(pts[i * 3 + 1]);
        sparse_pts.push_back(pts[i * 3 + 2]);
    }

    const int coarse_npoint = n_samples / sparse_factor;
    VanillaFPSCPUResult coarse_result =
        vanilla_fps_cpp_impl_raw(sparse_pts.data(), (int)sparse_global_idx.size(), coarse_npoint, start_idx % (int)sparse_global_idx.size());
    const int64_t* coarse_local = coarse_result.indices.data();

    std::vector<int> quota(num_blocks, 0);
    for (int i = 0; i < coarse_npoint; i++) quota[block_id[sparse_global_idx[(int)coarse_local[i]]]] += sparse_factor;
    for (int b = 0; b < num_blocks; b++) if (quota[b] > block_count[b]) throw std::runtime_error("Strict PNNPU-HFPS quota exceeds block capacity");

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
        reordered_pts[(size_t)dst * 3 + 0] = pts[i * 3 + 0];
        reordered_pts[(size_t)dst * 3 + 1] = pts[i * 3 + 1];
        reordered_pts[(size_t)dst * 3 + 2] = pts[i * 3 + 2];
    }
    auto t_reorder1 = std::chrono::high_resolution_clock::now();

    double local_fps_ms = 0.0;
    std::vector<int64_t> selected;
    selected.reserve(n_samples);
    int local_calls = 0;
    for (int b = 0; b < num_blocks; b++) {
        int nb = quota[b];
        if (nb == 0) continue;
        int begin = block_offsets[b];
        int count = block_count[b];
        VanillaFPSCPUResult local_result =
            vanilla_fps_cpp_impl_raw(reordered_pts.data() + (size_t)begin * 3, count, nb, 0);
        local_fps_ms += local_result.fps_ms;
        local_calls++;
        const int64_t* local_idx = local_result.indices.data();
        for (int i = 0; i < nb; i++) selected.push_back((int64_t)reordered_orig_idx[begin + (int)local_idx[i]]);
    }
    auto t_total1 = std::chrono::high_resolution_clock::now();

    auto out = py::array_t<int64_t>(n_samples);
    auto* ptr = static_cast<int64_t*>(out.request().ptr);
    for (int i = 0; i < n_samples; i++) ptr[i] = selected[i];
    double partition_ms = std::chrono::duration<double, std::milli>(t_part1 - t_part0).count();
    double reorder_ms = std::chrono::duration<double, std::milli>(t_reorder1 - t_reorder0).count();
    double total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
    py::dict d;
    d["indices"] = out;
    d["coarse_calls"] = 1;
    d["local_calls"] = local_calls;
    d["coarse_preprocess_ms"] = 0.0;
    d["coarse_fps_ms"] = coarse_result.fps_ms;
    d["local_preprocess_ms"] = 0.0;
    d["local_fps_ms"] = local_fps_ms;
    d["partition_ms"] = partition_ms;
    d["reorder_ms"] = reorder_ms;
    d["total_preprocess_ms"] = partition_ms + reorder_ms;
    d["total_fps_ms"] = coarse_result.fps_ms + local_fps_ms;
    d["wrapper_ms"] = std::max(0.0, total_ms - (partition_ms + reorder_ms + coarse_result.fps_ms + local_fps_ms));
    d["total_ms"] = total_ms;
    return d;
}

PYBIND11_MODULE(_fps_curve_cpp, m) {
    m.def("_demo_updates", [](py::array_t<float, py::array::c_style | py::array::forcecast> pts,
                              const std::string& method, int steps, int bucket) {
        // Fixed 20-bit serial BitExit path; cap storage before allocating frames.
        if (pts.ndim() != 2 || pts.shape(1) != 3 || pts.shape(0) > 4096 ||
            steps < 1 || steps >= pts.shape(0) || bucket < 1 || bucket > pts.shape(0))
            throw py::value_error("Invalid demo trace dimensions");
        UpdateTrace trace;
        trace.frames.assign(steps, std::string(pts.shape(0), method == "bitexit" ? 's' : 'r'));
        if (method == "bitexit")
            bitexit_v2_fps_cpp_impl_raw<true>(pts.data(), pts.shape(0), steps, 20, 0, &trace);
        else if (method == "curveexit")
            bucket_bitexit_v2_impl<true>(pts, steps+1, "hilbert", bucket, 0, 10, 20, &trace);
        else
            bucket_fps_cpp_impl<true>(pts, steps+1, method, bucket, 0, 10, &trace);
        return py::make_tuple(trace.frames, trace.order);
    });
    m.doc() = "Morton/Hilbert bucket FPS – AVX2 + two-level hierarchy + O(B) argmax";
    m.def(
        "bucket_fps_cpp", &bucket_fps_cpp,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("curve")       = "hilbert",
        py::arg("bucket_size") = 64,
        py::arg("start_idx")   = 0,
        py::arg("bits")        = 10,
        R"doc(
Bucket FPS via space-filling curve partitioning.
Two-level bbox hierarchy + AVX2 SIMD inner loops.

Args:
    pts         : (N, 3) float32 numpy array
    n_samples   : number of points to sample
    curve       : "hilbert" or "morton"
    bucket_size : points per sub-bucket (default 64)
    start_idx   : first selected point (default 0)
    bits        : grid resolution per axis (default 10 → 1024^3)

Returns:
    (n_samples,) int64 numpy array of sampled original indices
        )doc"
    );
    m.def(
        "bucket_fps_cpp_stats", &bucket_fps_cpp_stats,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("curve")       = "hilbert",
        py::arg("bucket_size") = 64,
        py::arg("start_idx")   = 0,
        py::arg("bits")        = 10,
        "Bucket FPS via SFC partitioning with distance-evaluation counters"
    );
    m.def(
        "bucket_bitexit_fps_cpp", &bucket_bitexit_fps_cpp,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("curve") = "hilbert",
        py::arg("bucket_size") = 64,
        py::arg("start_idx") = 0,
        py::arg("curve_bits") = 10,
        py::arg("bitexit_bits") = 12,
        "Fused curve-bucket FPS plus conservative bit-exit distance skips"
    );
    m.def(
        "bucket_bitexit_v2_fps_cpp", &bucket_bitexit_v2_fps_cpp,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("curve") = "hilbert",
        py::arg("bucket_size") = 64,
        py::arg("start_idx") = 0,
        py::arg("curve_bits") = 10,
        py::arg("bitexit_bits") = 16,
        "Fused curve-bucket FPS plus BitExit v2 quantized-distance updates"
    );
    m.def(
        "octree_fps_cpp", &octree_fps_cpp,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("leaf_size") = 32,
        py::arg("start_idx") = 0,
        py::arg("max_depth") = 10,
        "Exact octree bbox-pruned FPS with distance-evaluation counters"
    );
    m.def(
        "quickfps_kdline_cpp", &quickfps_kdline_cpp,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("h") = 6,
        py::arg("start_idx") = 0,
        "Official-style mean-split KDLine QuickFPS CPU with pruning counters"
    );
    m.def(
        "bitexit_fps_cpp", &bitexit_fps_cpp,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("bits") = 12,
        py::arg("start_idx") = 0,
        "Float-exact FPS with conservative quantized-bit early-exit distance skips"
    );
    m.def(
        "bitexit_v2_fps_cpp", &bitexit_v2_fps_cpp,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("bits") = 16,
        py::arg("start_idx") = 0,
        "Strict quantized-distance BitExit v2 without float fallback"
    );
    m.def(
        "bitexit_v2_qfps_cpp", &bitexit_v2_qfps_cpp,
        py::arg("qpts"),
        py::arg("n_samples"),
        py::arg("start_idx") = 0,
        "Strict quantized-distance BitExit v2 on pre-quantized int32 coordinates"
    );
    m.def(
        "flashfps_cpp", &flashfps_cpp,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("prune_ratio") = 0.25,
        py::arg("start_idx") = 0,
        "Dedicated CPU FlashFPS composition with compiled vanilla-FPS leaf sampling"
    );
    m.def(
        "bitnn_fps_cpp", &bitnn_fps_cpp,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("bits") = 12,
        py::arg("start_idx") = 0,
        "Quantized bit-serial FPS with early-exit distance update"
    );
    m.def(
        "pnnpu_hfps_cpp", &pnnpu_hfps_cpp,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("grid_size") = std::make_tuple(4, 4, 4),
        py::arg("sparse_factor") = 2,
        py::arg("start_idx") = 0,
        py::arg("xyz_min") = py::none(),
        py::arg("xyz_max") = py::none(),
        py::arg("bits") = 12,
        "Strict PNNPU-HFPS on CPU using exact vanilla FPS subroutines"
    );
    m.def(
        "pnnpu_hfps_cpp_stats", &pnnpu_hfps_cpp_stats,
        py::arg("pts"),
        py::arg("n_samples"),
        py::arg("grid_size") = std::make_tuple(4, 4, 4),
        py::arg("sparse_factor") = 2,
        py::arg("start_idx") = 0,
        py::arg("xyz_min") = py::none(),
        py::arg("xyz_max") = py::none(),
        py::arg("bits") = 12,
        "Strict PNNPU-HFPS on CPU with compiled timing breakdown"
    );
}
