#pragma once
// L01Q Generic 2D Self-Verifying Bicubic Chebyshev Lookup Table (Hugepage-backed, AVX2 Prefetch+Eval)
// Works seamlessly with L01Q `lut: lut2d` handles and `let val, ok = lut.eval(u, v);` auto-pipelining.

#include <l01q/exec_simd_f.h>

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

namespace l01q {

template <int NumU, int NumV>
class BicubicTable2D {
    static_assert(NumU > 0 && NumV > 0 && std::has_single_bit(static_cast<unsigned>(NumV)),
                  "l01q::BicubicTable2D: NumV must be a power of two");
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
    [[gnu::always_inline]] void prep_and_prefetch(SimdF64 u, SimdF64 v, PrefetchState& out) const noexcept {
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

        out.xy_vec   = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(x)), _mm256_cvtpd_ps(y), 1);
        out.p0       = p0; out.p1 = p1; out.p2 = p2; out.p3 = p3;
        out.oob_mask = _mm256_movemask_pd(oob);
    }

    [[gnu::always_inline]] PrefetchState prep_and_prefetch(SimdF64 u, SimdF64 v) const noexcept {
        PrefetchState out; prep_and_prefetch(u, v, out); return out;
    }

    [[gnu::always_inline]] int eval_masked(const PrefetchState& st, SimdF64& out_val) const noexcept {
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
        return st.oob_mask | _mm_movemask_ps(c00_hi_f);
    }

    [[gnu::always_inline]] void eval(const PrefetchState& st, SimdF64& out_val, SimdF64& out_ok) const noexcept {
        const int ok_bits = (~eval_masked(st, out_val)) & 0xF;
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

/// Generic 2D Self-Verifying Log-Mantissa Compact Cubic Chebyshev LUT (32B cells, Hugepage-backed, AVX2).
/// Indexes axis 0 linearly (`fu = u * 2^InvDuShift`, centered x in [-0.5, 0.5]) and axis 1 directly from
/// IEEE-754 exponent + top mantissa bits of `z_scaled = z * 2^InvDuShift` (centered y in [-1, 1]).
template <int NumU, int InvDuShift, int SubBits, int NumOctaves, int MinExp,
          int CubicScaleShift = 30, bool ZeroFloor = false>
class LogBicubicTable2D {
public:
    static constexpr int kNumU       = NumU;
    static constexpr int kInvDuShift = InvDuShift;
    static constexpr int kSubBits    = SubBits;
    static constexpr int kNumOctaves = NumOctaves;
    static constexpr int kMinExp     = MinExp;
    static constexpr int kNumV       = NumOctaves << SubBits;
    static_assert(NumU > 0 && kNumV > 0 && std::has_single_bit(static_cast<unsigned>(kNumV)),
                  "l01q::LogBicubicTable2D: NumOctaves << SubBits must be a power of two");

    static constexpr double  kInvDu       = static_cast<double>(1 << InvDuShift);
    static constexpr double  kUMax        = static_cast<double>(NumU) / kInvDu;
    static constexpr int     kNumVShift   = std::countr_zero(static_cast<unsigned>(kNumV));
    static constexpr int     kZIdxShift32 = 20 - SubBits;
    static constexpr int     kZFracShift  = 52 - SubBits - 23;
    static constexpr int32_t kZIdxBias32  = (1023 + MinExp + InvDuShift) << SubBits;
    static constexpr int32_t kZIdxMask32  = kNumV - 1;

    static constexpr double  kC00Scale    = 1073741824.0;          // 2^30 (covers c00 in (0, 2.0))
    static constexpr double  kC00Inv      = 1.0 / 1073741824.0;    // 2^-30
    static constexpr float   kHScale      = static_cast<float>(1u << CubicScaleShift);
    static constexpr float   kHInvScale   = 1.0f / kHScale;
    static constexpr float   kLo16Inv     = 1.0f / 65536.0f;

    struct alignas(32) Cell {
        float   f[5];   // {c10, c01, c11, c02, c20}
        int16_t h[4];   // {c30, c21, c12, c03} * 2^CubicScaleShift
        int32_t c00_q;  // round(c00 * 2^30); < 0 => fallback
    };
    static_assert(sizeof(Cell) == 32);

    static constexpr std::size_t kTableBytes    = sizeof(Cell) * NumU * kNumV;
    static constexpr std::size_t kHugePageBytes = ((kTableBytes + (2u * 1024u * 1024u - 1)) / (2u * 1024u * 1024u)) * (2u * 1024u * 1024u);

    LogBicubicTable2D() = default;
    LogBicubicTable2D(const LogBicubicTable2D&) = delete;
    LogBicubicTable2D& operator=(const LogBicubicTable2D&) = delete;
    ~LogBicubicTable2D() noexcept {
#if defined(__linux__)
        if (hugepage_ptr_) ::munmap(hugepage_ptr_, kHugePageBytes);
#endif
    }

    template <typename DomainValidFn, typename SurfaceFn, typename VerifyErrFn>
    void build(DomainValidFn&& domain_valid_fn, SurfaceFn&& surface_fn,
               VerifyErrFn&& verify_err_fn, double err_limit, double max_denom = 0.0) noexcept {
        if (built_) return;
        min_inv_denom_ = (max_denom > 0.0) ? (kInvDu / max_denom) : 1e-300;

#if defined(__linux__)
        void* p = ::mmap(nullptr, kHugePageBytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        if (p != MAP_FAILED) {
            hugepage_ptr_ = p;
            cells_ = static_cast<Cell*>(p);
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

        const int subs = 1 << SubBits;
        const double dm = 1.0 / static_cast<double>(subs);
        const double hm = 0.5 * dm;
        const double du = kUMax / static_cast<double>(NumU);
        const double hu = 0.5 * du;

        for (int iu = 0; iu < NumU; ++iu) {
            const double u_mid = (iu == 0) ? (0.25 * du) : (static_cast<double>(iu) * du);
            const double hu_c  = (iu == 0) ? (0.25 * du) : hu;
            for (int iv = 0; iv < kNumV; ++iv) {
                const int oct = iv >> SubBits;
                const int sub = iv & (subs - 1);
                const double scale = std::ldexp(1.0, MinExp + oct);
                const double m_mid = (sub + 0.5) * dm;

                if constexpr (ZeroFloor) {
                    if (iv == 0) {
                        Cell cell{};
                        cell.c00_q = 1;
                        double worst0 = 0.0;
                        constexpr double kPts0[5] = {-1.0, -0.7071067811865475, 0.0, 0.7071067811865475, 1.0};
                        const double z_hi = scale * (1.0 + dm);
                        for (double xc : kPts0) {
                            const double u_eval = u_mid + hu_c * xc;
                            const double e0 = verify_err_fn(u_eval, 0.0, kC00Inv);
                            const double e1 = verify_err_fn(u_eval, z_hi, kC00Inv);
                            if (e0 > worst0) worst0 = e0;
                            if (e1 > worst0) worst0 = e1;
                        }
                        if (!(worst0 <= err_limit)) cell.c00_q = -1;
                        cells_[iu * kNumV] = cell;
                        continue;
                    }
                }

                double f[4][4];
                bool bad_cell = false;
                for (int i = 0; i < 4; ++i) {
                    const double u = u_mid + hu_c * nodes[i];
                    for (int j = 0; j < 4; ++j) {
                        const double z = scale * (1.0 + m_mid + hm * nodes[j]);
                        if (!domain_valid_fn(u, z)) {
                            bad_cell = true;
                            f[i][j] = 0.0;
                        } else {
                            f[i][j] = surface_fn(u, z);
                        }
                    }
                }

                Cell cell{};
                if (bad_cell) {
                    cell.c00_q = -1;
                    cells_[iu * kNumV + iv] = cell;
                    continue;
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

                double M_mid[4][4] = {};
                for (int p = 0; p < 4; ++p) {
                    for (int q = 0; q < 4; ++q) {
                        if (p + q > 3) continue;
                        for (int a = 0; a <= p; ++a)
                            for (int b = 0; b <= q; ++b)
                                M_mid[a][b] += A[p][q] * kChebToMono[p][a] * kChebToMono[q][b];
                    }
                }

                double M[4][4] = {};
                if (iu == 0) {
                    constexpr double kShift0[4][4] = {
                        { 1,  0,   0,  0},
                        {-1,  4,   0,  0},
                        { 1, -8,  16,  0},
                        {-1, 12, -48, 64}
                    };
                    for (int a = 0; a < 4; ++a)
                        for (int k = 0; k <= a; ++k)
                            for (int b = 0; b < 4; ++b)
                                M[k][b] += M_mid[a][b] * kShift0[a][k];
                } else {
                    for (int a = 0; a < 4; ++a) {
                        const double pw = static_cast<double>(1 << a);
                        for (int b = 0; b < 4; ++b) M[a][b] = M_mid[a][b] * pw;
                    }
                }

                const double qd = std::round(M[0][0] * kC00Scale);
                if (!(qd > 0.0 && qd < 2147483647.0)) {
                    cell.c00_q = -1;
                    cells_[iu * kNumV + iv] = cell;
                    continue;
                }
                cell.c00_q = static_cast<int32_t>(qd);
                cell.f[0] = static_cast<float>(M[1][0]);
                cell.f[1] = static_cast<float>(M[0][1]);
                cell.f[2] = static_cast<float>(M[1][1]);
                cell.f[3] = static_cast<float>(M[0][2]);
                cell.f[4] = static_cast<float>(M[2][0]);

                const double hraw[4] = {M[3][0], M[2][1], M[1][2], M[0][3]};
                bool ovf = false;
                for (int k = 0; k < 4; ++k) {
                    const double hs = std::round(hraw[k] * static_cast<double>(kHScale));
                    if (!(std::abs(hs) <= 32767.0)) { ovf = true; break; }
                    cell.h[k] = static_cast<int16_t>(hs);
                }
                if (ovf) {
                    cell.c00_q = -1;
                    cells_[iu * kNumV + iv] = cell;
                    continue;
                }

                double worst = 0.0;
                constexpr double kPts[5] = {-1.0, -0.7071067811865475, 0.0, 0.7071067811865475, 1.0};
                for (double xc : kPts) {
                    const double xv = (iu == 0) ? (0.25 * (xc + 1.0)) : (0.5 * xc);
                    const double u_eval = u_mid + hu_c * xc;
                    for (double yc : kPts) {
                        const double s = eval_scalar_cell(cell, xv, yc);
                        const double z = scale * (1.0 + m_mid + hm * yc);
                        const double e = verify_err_fn(u_eval, z, s);
                        if (e > worst) worst = e;
                    }
                }
                if (!(worst <= err_limit)) {
                    cell.c00_q = -1;
                }
                cells_[iu * kNumV + iv] = cell;
            }
        }
        built_ = true;
    }

    [[gnu::always_inline]] const char* table_bytes() const noexcept {
        return reinterpret_cast<const char*>(cells_);
    }

#if defined(__AVX2__)
    [[gnu::always_inline]] int prep_store_8_vecs(
        __m256d fu0, __m256d fu1, __m256d z0, __m256d z1, __m256i extra_oob,
        float* __restrict out_x, float* __restrict out_y, uint32_t* __restrict out_off) const noexcept {
        static_assert(kZIdxShift32 >= 5);
        constexpr int32_t kOffMask32 = kZIdxMask32 << 5;
        constexpr int32_t kOobMask32 = ~(kOffMask32 | 31);

        const __m256  z_hi32_p = _mm256_shuffle_ps(_mm256_castpd_ps(z0), _mm256_castpd_ps(z1), 0xDD);
        const __m256i z_hi32   = _mm256_permute4x64_epi64(_mm256_castps_si256(z_hi32_p), 0xD8);
        const __m256i z_sh     = _mm256_srli_epi32(z_hi32, kZIdxShift32 - 5);
        const __m256i bias_s5  = _mm256_set1_epi32(kZIdxBias32 << 5);
        const __m256i iv_s5    = _mm256_sub_epi32(
            ZeroFloor ? _mm256_max_epu32(z_sh, bias_s5) : z_sh, bias_s5);
        const __m256i iv_off   = _mm256_and_si256(iv_s5, _mm256_set1_epi32(kOffMask32));
        const __m256i iv_oob   = _mm256_and_si256(iv_s5, _mm256_set1_epi32(kOobMask32));

        const __m256  y0_s = _mm256_castsi256_ps(_mm256_srli_epi64(_mm256_castpd_si256(z0), kZFracShift));
        const __m256  y1_s = _mm256_castsi256_ps(_mm256_srli_epi64(_mm256_castpd_si256(z1), kZFracShift));
        const __m256i y_pk = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(y0_s, y1_s, 0x88)), 0xD8);
        const __m256  y8   = _mm256_sub_ps(_mm256_castsi256_ps(_mm256_or_si256(
                                 _mm256_and_si256(y_pk, _mm256_set1_epi32(0x7FFFFF)),
                                 _mm256_set1_epi32(0x40000000))), _mm256_set1_ps(3.0f));

        const __m128i iu0    = _mm256_cvtpd_epi32(fu0);
        const __m128i iu1    = _mm256_cvtpd_epi32(fu1);
        const __m256i iu_raw = _mm256_inserti128_si256(_mm256_castsi128_si256(iu0), iu1, 1);
        const __m256i iu     = _mm256_min_epu32(iu_raw, _mm256_set1_epi32(NumU - 1));
        const __m256i iu_oob = _mm256_xor_si256(iu, iu_raw);

        const __m256d fu0_r = _mm256_round_pd(fu0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256d fu1_r = _mm256_round_pd(fu1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128  xv0   = _mm256_cvtpd_ps(_mm256_sub_pd(fu0, fu0_r));
        const __m128  xv1   = _mm256_cvtpd_ps(_mm256_sub_pd(fu1, fu1_r));
        const __m256  x8    = _mm256_insertf128_ps(_mm256_castps128_ps256(xv0), xv1, 1);

        const __m256i off8 = _mm256_or_si256(_mm256_slli_epi32(iu, kNumVShift + 5), iv_off);
        const __m256i ok8  = _mm256_cmpeq_epi32(
            _mm256_or_si256(_mm256_or_si256(iv_oob, iu_oob), extra_oob), _mm256_setzero_si256());

        _mm256_store_ps(out_x, x8);
        _mm256_store_ps(out_y, y8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_off), off8);
        return _mm256_movemask_ps(_mm256_castsi256_ps(ok8)) ^ 0xFF;
    }

    [[gnu::always_inline]] int prep_store_8(
        const double* __restrict in_fu, const double* __restrict in_zs,
        float* __restrict out_x, float* __restrict out_y, uint32_t* __restrict out_off) const noexcept {
        return prep_store_8_vecs(
            _mm256_load_pd(in_fu), _mm256_load_pd(in_fu + 4),
            _mm256_load_pd(in_zs), _mm256_load_pd(in_zs + 4),
            _mm256_setzero_si256(), out_x, out_y, out_off);
    }

    [[gnu::always_inline]] int prep_store_pipe_8(
        const double* __restrict in_nu, const double* __restrict in_nv,
        __m256d& inv_d0, __m256d& inv_d1, const double* __restrict next_den, __m256d inv_du,
        float* __restrict out_x, float* __restrict out_y, uint32_t* __restrict out_off) const noexcept {
        const __m256d min_iv = _mm256_set1_pd(min_inv_denom_);
        const __m256d bd0    = _mm256_cmp_pd(inv_d0, min_iv, _CMP_NGE_UQ);
        const __m256d bd1    = _mm256_cmp_pd(inv_d1, min_iv, _CMP_NGE_UQ);
        const __m256d fu0    = _mm256_mul_pd(_mm256_load_pd(in_nu), inv_d0);
        const __m256d z0     = _mm256_mul_pd(_mm256_load_pd(in_nv), inv_d0);
        const __m256d fu1    = _mm256_mul_pd(_mm256_load_pd(in_nu + 4), inv_d1);
        const __m256d z1     = _mm256_mul_pd(_mm256_load_pd(in_nv + 4), inv_d1);
        if (next_den) {
            inv_d0 = _mm256_div_pd(inv_du, _mm256_load_pd(next_den));
            inv_d1 = _mm256_div_pd(inv_du, _mm256_load_pd(next_den + 4));
        }
        const __m256i bad_d8 = _mm256_permute4x64_epi64(
            _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castpd_ps(bd0), _mm256_castpd_ps(bd1), 0x88)), 0xD8);
        return prep_store_8_vecs(fu0, fu1, z0, z1, bad_d8, out_x, out_y, out_off);
    }

    [[gnu::always_inline]] static void prefetch_offs_8(const uint32_t* __restrict off, const char* __restrict tbytes) noexcept {
        for (int k = 0; k < 8; ++k) __builtin_prefetch(tbytes + off[k], 0, 3);
    }

    [[gnu::always_inline]] int eval_masked_8(
        const float* __restrict in_x, const float* __restrict in_y,
        const uint32_t* __restrict in_off, const char* __restrict tbytes,
        SimdF64& out0, SimdF64& out1) const noexcept {
        const __m256 v0 = _mm256_load_ps(reinterpret_cast<const float*>(tbytes + in_off[0]));
        const __m256 v1 = _mm256_load_ps(reinterpret_cast<const float*>(tbytes + in_off[1]));
        const __m256 v2 = _mm256_load_ps(reinterpret_cast<const float*>(tbytes + in_off[2]));
        const __m256 v3 = _mm256_load_ps(reinterpret_cast<const float*>(tbytes + in_off[3]));
        const __m256 t0 = _mm256_unpacklo_ps(v0, v1), t1 = _mm256_unpackhi_ps(v0, v1);
        const __m256 t2 = _mm256_unpacklo_ps(v2, v3), t3 = _mm256_unpackhi_ps(v2, v3);
        const __m256 r0 = _mm256_shuffle_ps(t0, t2, 0x44);
        const __m256 r1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        const __m256 r2 = _mm256_shuffle_ps(t1, t3, 0x44);
        const __m256 r3 = _mm256_shuffle_ps(t1, t3, 0xEE);

        const __m256 u0 = _mm256_load_ps(reinterpret_cast<const float*>(tbytes + in_off[4]));
        const __m256 u1 = _mm256_load_ps(reinterpret_cast<const float*>(tbytes + in_off[5]));
        const __m256 u2 = _mm256_load_ps(reinterpret_cast<const float*>(tbytes + in_off[6]));
        const __m256 u3 = _mm256_load_ps(reinterpret_cast<const float*>(tbytes + in_off[7]));
        const __m256 q0 = _mm256_unpacklo_ps(u0, u1), q1 = _mm256_unpackhi_ps(u0, u1);
        const __m256 q2 = _mm256_unpacklo_ps(u2, u3), q3 = _mm256_unpackhi_ps(u2, u3);
        const __m256 s0 = _mm256_shuffle_ps(q0, q2, 0x44);
        const __m256 s1 = _mm256_shuffle_ps(q0, q2, 0xEE);
        const __m256 s2 = _mm256_shuffle_ps(q1, q3, 0x44);
        const __m256 s3 = _mm256_shuffle_ps(q1, q3, 0xEE);

        const __m256 x8  = _mm256_load_ps(in_x);
        const __m256 y8  = _mm256_load_ps(in_y);
        const __m256 c10 = _mm256_permute2f128_ps(r0, s0, 0x20);
        const __m256 c01 = _mm256_permute2f128_ps(r1, s1, 0x20);
        const __m256 c11 = _mm256_permute2f128_ps(r2, s2, 0x20);
        const __m256 c02 = _mm256_permute2f128_ps(r3, s3, 0x20);
        const __m256 c20 = _mm256_permute2f128_ps(r0, s0, 0x31);

        const __m256 qx   = _mm256_fmadd_ps(x8, c20, _mm256_fmadd_ps(y8, c11, c10));
        const __m256 qy   = _mm256_fmadd_ps(y8, c02, c01);
        const __m256 d_lo = _mm256_fmadd_ps(y8, qy, _mm256_mul_ps(x8, qx));

        const __m256i h1  = _mm256_permute2f128_si256(_mm256_castps_si256(r1), _mm256_castps_si256(s1), 0x31);
        const __m256i h2  = _mm256_permute2f128_si256(_mm256_castps_si256(r2), _mm256_castps_si256(s2), 0x31);
        const __m256  c30 = _mm256_cvtepi32_ps(_mm256_slli_epi32(h1, 16));
        const __m256  c21 = _mm256_cvtepi32_ps(_mm256_srai_epi32(h1, 16));
        const __m256  c12 = _mm256_cvtepi32_ps(_mm256_slli_epi32(h2, 16));
        const __m256  c03 = _mm256_cvtepi32_ps(_mm256_srai_epi32(h2, 16));

        const __m256 xs   = _mm256_mul_ps(x8, _mm256_set1_ps(kLo16Inv));
        const __m256 x2   = _mm256_mul_ps(x8, x8);
        const __m256 y2   = _mm256_mul_ps(y8, y8);
        const __m256 cx   = _mm256_fmadd_ps(y8, c21, _mm256_mul_ps(xs, c30));
        const __m256 cy   = _mm256_fmadd_ps(y8, c03, _mm256_mul_ps(xs, c12));
        const __m256 d_hi = _mm256_fmadd_ps(y2, cy, _mm256_mul_ps(x2, cx));

        const __m256 delta8 = _mm256_fmadd_ps(_mm256_set1_ps(kHInvScale), d_hi, d_lo);
        const __m256i c00_8 = _mm256_permute2f128_si256(_mm256_castps_si256(r3), _mm256_castps_si256(s3), 0x31);
        const __m256d inv_c00 = _mm256_set1_pd(kC00Inv);
        out0 = {_mm256_fmadd_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(c00_8)), inv_c00,
                                _mm256_cvtps_pd(_mm256_castps256_ps128(delta8)))};
        out1 = {_mm256_fmadd_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(c00_8, 1)), inv_c00,
                                _mm256_cvtps_pd(_mm256_extractf128_ps(delta8, 1)))};
        return _mm256_movemask_ps(_mm256_castsi256_ps(c00_8));
    }
#endif

private:
    static double eval_scalar_cell(const Cell& cell, double x, double y) noexcept {
        const float xf = static_cast<float>(x);
        const float yf = static_cast<float>(y);
        const float qx = std::fmaf(xf, cell.f[4], std::fmaf(yf, cell.f[2], cell.f[0]));
        const float qy = std::fmaf(yf, cell.f[3], cell.f[1]);
        const float d_lo = std::fmaf(yf, qy, xf * qx);
        const float c30 = static_cast<float>(cell.h[0]) * 65536.0f;
        const float c21 = static_cast<float>(cell.h[1]);
        const float c12 = static_cast<float>(cell.h[2]) * 65536.0f;
        const float c03 = static_cast<float>(cell.h[3]);
        const float xs = xf * kLo16Inv;
        const float x2 = xf * xf, y2 = yf * yf;
        const float cx = std::fmaf(yf, c21, xs * c30);
        const float cy = std::fmaf(yf, c03, xs * c12);
        const float d_hi = std::fmaf(y2, cy, x2 * cx);
        const float delta = std::fmaf(kHInvScale, d_hi, d_lo);
        return std::fma(static_cast<double>(cell.c00_q), kC00Inv, static_cast<double>(delta));
    }

    Cell* cells_ = fallback_cells_;
    void* hugepage_ptr_ = nullptr;
    double min_inv_denom_ = 1e-300;
    bool built_ = false;
    alignas(64) Cell fallback_cells_[NumU * kNumV]{};
};

} // namespace l01q
