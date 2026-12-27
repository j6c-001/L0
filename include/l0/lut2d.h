#pragma once
// L0 Generic 2D Self-Verifying Bicubic Chebyshev Lookup Table (Hugepage-backed, AVX2 Prefetch+Eval)
// Works seamlessly with L0 `lut: lut2d` handles and `let val, ok = lut.eval(u, v);` auto-pipelining.

#include <l0/exec_simd_f.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace l0 {

template <int NumU, int NumV>
class BicubicTable2D {
    static_assert(NumU > 0 && NumV > 0 && std::has_single_bit(static_cast<unsigned>(NumV)),
                  "l0::BicubicTable2D: NumV must be a power of two");
    static constexpr int kNumVShift = std::countr_zero(static_cast<unsigned>(NumV));

public:
    struct alignas(64) Cell {
        float r0[4]; // [c00_hi, c01, c02, c03] (c00_hi < 0 => self-verification fallback flag)
        float r1[4]; // [c10,    c11, c12, c13]
        float r2[4]; // [c20,    c21, c22, c23]
        float r3[4]; // [c30,    c31, c32, c00_lo]
    };
    static_assert(sizeof(Cell) == 64);

#if defined(__AVX2__)
    struct PrefetchState {
        __m256 xy_vec; // lo128 = x_vec, hi128 = y_vec (1 YMM instead of 2 XMMs)
        const Cell* p0;
        const Cell* p1;
        const Cell* p2;
        const Cell* p3;
        int oob_mask;
    };
#endif

    ~BicubicTable2D() {
#if defined(__linux__)
        if (hugepage_ptr_ != nullptr) ::munmap(hugepage_ptr_, kHugePageBytes);
#endif
    }

    template <typename SurfaceFn, typename VerifyErrFn>
    void build(double u_min, double u_max, double v_min, double v_max,
               SurfaceFn&& surface_fn, VerifyErrFn&& verify_err_fn, double err_limit) noexcept {
        if (built_) return;
        u_min_ = u_min;
        v_min_ = v_min;
        inv_du_ = static_cast<double>(NumU) / (u_max - u_min);
        inv_dv_ = static_cast<double>(NumV) / (v_max - v_min);

#if defined(__linux__)
        if constexpr (sizeof(Cell) * NumU * NumV <= kHugePageBytes) {
            void* p = ::mmap(nullptr, kHugePageBytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
            if (p != MAP_FAILED) {
                hugepage_ptr_ = p;
                cells_ = static_cast<Cell*>(p);
            }
        }
#endif

        constexpr double kChebToMono[4][4] = {
            { 1,  0,  0,  0},
            { 0,  1,  0,  0},
            {-1,  0,  2,  0},
            { 0, -3,  0,  4}
        };
        double nodes[4], cos_t[4][4];
        for (int i = 0; i < 4; ++i) {
            const double th = (2 * i + 1) * std::numbers::pi / 8.0;
            nodes[i] = std::cos(th);
            for (int p = 0; p < 4; ++p) cos_t[p][i] = std::cos(p * th);
        }

        const double du = (u_max - u_min) / static_cast<double>(NumU);
        const double dv = (v_max - v_min) / static_cast<double>(NumV);
        const double hu = 0.5 * du, hv = 0.5 * dv;

        for (int iu = 0; iu < NumU; ++iu) {
            const double u_mid = u_min + (iu + 0.5) * du;
            for (int iv = 0; iv < NumV; ++iv) {
                const double v_mid = v_min + (iv + 0.5) * dv;
                double f[4][4];
                for (int i = 0; i < 4; ++i) {
                    const double u = u_mid + hu * nodes[i];
                    for (int j = 0; j < 4; ++j) {
                        f[i][j] = surface_fn(u, v_mid + hv * nodes[j]);
                    }
                }
                double A[4][4] = {};
                for (int p = 0; p < 4; ++p) {
                    const double sp = (p == 0) ? 0.25 : 0.5;
                    for (int q = 0; q < 4; ++q) {
                        const double sq = (q == 0) ? 0.25 : 0.5;
                        double sum = 0.0;
                        for (int i = 0; i < 4; ++i) {
                            const double tp = cos_t[p][i];
                            for (int j = 0; j < 4; ++j) sum += f[i][j] * tp * cos_t[q][j];
                        }
                        A[p][q] = sum * sp * sq;
                    }
                }
                double M[4][4] = {};
                for (int p = 0; p < 4; ++p)
                    for (int q = 0; q < 4; ++q)
                        for (int a = 0; a <= p; ++a)
                            for (int b = 0; b <= q; ++b)
                                M[a][b] += A[p][q] * kChebToMono[p][a] * kChebToMono[q][b];

                Cell cell{};
                const float c00_hi = static_cast<float>(M[0][0]);
                cell.r0[0] = c00_hi;
                cell.r0[1] = static_cast<float>(M[0][1]);
                cell.r0[2] = static_cast<float>(M[0][2]);
                cell.r0[3] = static_cast<float>(M[0][3]);
                for (int j = 0; j < 4; ++j) {
                    cell.r1[j] = static_cast<float>(M[1][j]);
                    cell.r2[j] = static_cast<float>(M[2][j]);
                }
                cell.r3[0] = static_cast<float>(M[3][0]);
                cell.r3[1] = static_cast<float>(M[3][1]);
                cell.r3[2] = static_cast<float>(M[3][2]);
                cell.r3[3] = static_cast<float>(M[0][0] - static_cast<double>(c00_hi));

                double worst = 0.0;
                constexpr double kPts[3] = {-1.0, 0.0, 1.0};
                for (double x : kPts) {
                    for (double y : kPts) {
                        const double s = eval_scalar_cell(cell, x, y);
                        const double e = verify_err_fn(u_mid + hu * x, v_mid + hv * y, s);
                        if (e > worst) worst = e;
                    }
                }
                if (worst > err_limit) cell.r0[0] = -1.0f;
                cells_[iu * NumV + iv] = cell;
            }
        }
        built_ = true;
    }

#if defined(__AVX2__)
    [[gnu::always_inline]] PrefetchState prep_and_prefetch(SimdF64 u, SimdF64 v) const noexcept {
        const __m256d zero = _mm256_setzero_pd();
        const __m256d one  = _mm256_set1_pd(1.0);
        const __m256d fu   = _mm256_mul_pd(_mm256_sub_pd(u.v, _mm256_set1_pd(u_min_)), _mm256_set1_pd(inv_du_));
        const __m256d fv   = _mm256_mul_pd(_mm256_sub_pd(v.v, _mm256_set1_pd(v_min_)), _mm256_set1_pd(inv_dv_));

        const __m256d oob = _mm256_or_pd(
            _mm256_or_pd(_mm256_cmp_pd(fu, zero, _CMP_LT_OQ),
                         _mm256_cmp_pd(fu, _mm256_set1_pd(static_cast<double>(NumU)), _CMP_GE_OQ)),
            _mm256_or_pd(_mm256_cmp_pd(fv, zero, _CMP_LT_OQ),
                         _mm256_cmp_pd(fv, _mm256_set1_pd(static_cast<double>(NumV)), _CMP_GE_OQ)));

        constexpr double kMaxFu = static_cast<double>(NumU) - 1e-6;
        constexpr double kMaxFv = static_cast<double>(NumV) - 1e-6;
        const __m256d fu_c = _mm256_min_pd(_mm256_max_pd(fu, zero), _mm256_set1_pd(kMaxFu));
        const __m256d fv_c = _mm256_min_pd(_mm256_max_pd(fv, zero), _mm256_set1_pd(kMaxFv));

        const __m128i iu = _mm256_cvttpd_epi32(fu_c);
        const __m128i iv = _mm256_cvttpd_epi32(fv_c);
        const __m256d x  = _mm256_fmsub_pd(_mm256_set1_pd(2.0), _mm256_sub_pd(fu_c, _mm256_cvtepi32_pd(iu)), one);
        const __m256d y  = _mm256_fmsub_pd(_mm256_set1_pd(2.0), _mm256_sub_pd(fv_c, _mm256_cvtepi32_pd(iv)), one);

        const __m128i idx = _mm_add_epi32(_mm_slli_epi32(iu, kNumVShift), iv);
        const uint64_t idx01 = static_cast<uint64_t>(_mm_cvtsi128_si64(idx));
        const uint64_t idx23 = static_cast<uint64_t>(_mm_extract_epi64(idx, 1));
        const Cell* p0 = cells_ + static_cast<uint32_t>(idx01);
        const Cell* p1 = cells_ + static_cast<uint32_t>(idx01 >> 32);
        const Cell* p2 = cells_ + static_cast<uint32_t>(idx23);
        const Cell* p3 = cells_ + static_cast<uint32_t>(idx23 >> 32);

        __builtin_prefetch(p0, 0, 3); __builtin_prefetch(p1, 0, 3);
        __builtin_prefetch(p2, 0, 3); __builtin_prefetch(p3, 0, 3);

        const __m256 xy = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(x)), _mm256_cvtpd_ps(y), 1);
        return {xy, p0, p1, p2, p3, _mm256_movemask_pd(oob)};
    }

    [[gnu::always_inline]] void eval(const PrefetchState& st, SimdF64& out_val, SimdF64& out_ok) const noexcept {
        const Cell& c0 = *st.p0; const Cell& c1 = *st.p1;
        const Cell& c2 = *st.p2; const Cell& c3 = *st.p3;

        const __m128 c00_hi_f = _mm_set_ps(c3.r0[0], c2.r0[0], c1.r0[0], c0.r0[0]);
        const __m128 xv = _mm256_castps256_ps128(st.xy_vec);
        const __m128 y1 = _mm256_extractf128_ps(st.xy_vec, 1);
        const __m128 x0 = _mm_shuffle_ps(xv, xv, _MM_SHUFFLE(0, 0, 0, 0));
        const __m128 x1 = _mm_shuffle_ps(xv, xv, _MM_SHUFFLE(1, 1, 1, 1));
        const __m128 x2 = _mm_shuffle_ps(xv, xv, _MM_SHUFFLE(2, 2, 2, 2));
        const __m128 x3 = _mm_shuffle_ps(xv, xv, _MM_SHUFFLE(3, 3, 3, 3));

        __m128 p0 = eval_cell_x_f32(c0, x0);
        __m128 p1 = eval_cell_x_f32(c1, x1);
        __m128 p2 = eval_cell_x_f32(c2, x2);
        __m128 p3 = eval_cell_x_f32(c3, x3);
        _MM_TRANSPOSE4_PS(p0, p1, p2, p3);

        const __m128 y2 = _mm_mul_ps(y1, y1);
        const __m128 delta_f = _mm_fmadd_ps(y2, _mm_fmadd_ps(y1, p3, p2), _mm_fmadd_ps(y1, p1, p0));

        const __m256d c00_hi = _mm256_cvtps_pd(c00_hi_f);
        const __m256d c00_lo = _mm256_cvtps_pd(_mm_set_ps(c3.r3[3], c2.r3[3], c1.r3[3], c0.r3[3]));
        const __m256d delta  = _mm256_cvtps_pd(delta_f);

        out_val = {_mm256_add_pd(_mm256_add_pd(c00_hi, c00_lo), delta)};
        const int ok_bits = (~(st.oob_mask | _mm_movemask_ps(c00_hi_f))) & 0xF;
        const __m256i bit = _mm256_setr_epi64x(1, 2, 4, 8);
        out_ok  = {_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x(ok_bits), bit), bit))};
    }
#endif

private:
#if defined(__AVX2__)
    [[gnu::always_inline]] static __m128 eval_cell_x_f32(const Cell& cell, __m128 x1) noexcept {
        const __m128 mask_no0 = _mm_castsi128_ps(_mm_set_epi32(-1, -1, -1, 0));
        const __m128 mask_no3 = _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1));
        const __m128 x2  = _mm_mul_ps(x1, x1);
        const __m128 r0  = _mm_and_ps(_mm_load_ps(cell.r0), mask_no0);
        const __m128 r3  = _mm_and_ps(_mm_load_ps(cell.r3), mask_no3);
        const __m128 p01 = _mm_fmadd_ps(x1, _mm_load_ps(cell.r1), r0);
        const __m128 p23 = _mm_fmadd_ps(x1, r3, _mm_load_ps(cell.r2));
        return _mm_fmadd_ps(x2, p23, p01);
    }
#endif

    static double eval_scalar_cell(const Cell& cell, double x, double y) noexcept {
        const float xf = static_cast<float>(x), yf = static_cast<float>(y);
        float px[4];
        for (int j = 0; j < 4; ++j) {
            const float c0 = (j == 0) ? 0.0f : cell.r0[j];
            const float c3 = (j == 3) ? 0.0f : cell.r3[j];
            px[j] = ((c3 * xf + cell.r2[j]) * xf + cell.r1[j]) * xf + c0;
        }
        const float delta = ((px[3] * yf + px[2]) * yf + px[1]) * yf + px[0];
        return (static_cast<double>(cell.r0[0]) + static_cast<double>(cell.r3[3])) + static_cast<double>(delta);
    }

    static constexpr std::size_t kHugePageBytes = 2u * 1024u * 1024u;
    Cell* cells_ = fallback_cells_;
    void* hugepage_ptr_ = nullptr;
    double u_min_ = 0.0, v_min_ = 0.0, inv_du_ = 1.0, inv_dv_ = 1.0;
    alignas(64) Cell fallback_cells_[NumU * NumV]{};
    bool built_ = false;
};

} // namespace l0
