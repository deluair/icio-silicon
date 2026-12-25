/*
 * Fair, matched-algorithm, matched-blocking NEON-C baseline for `icio-silicon`.
 *
 * Implements the exact same algorithm, 4-row x 4-wide (2 x float64x2_t) NEON register
 * blocking, 2-pair dual-accumulator FP64 dot product, and binary wire format as
 * `dist/icio_arm64`:
 *   1. Technical coefficients M = I - A and value-added shares v = VA / X
 *   2. In-place partial-pivoting LU factorization P * M = L * U (4-row blocked NEON updates)
 *   3. Row-major forward (L Y = P) and backward (U B = Y) triangular solves -> B = (I - A)^{-1}
 *   4. OECD TiVA-style Value-Added in Gross Exports decomposition:
 *        vB = v^T B, DVA_j, FVA_j (backward GVC),
 *        DVX_i (domestic VA embodied in foreign gross exports; forward GVC), country totals
 *   5. Multi-scenario counterfactual final-demand shock batching:
 *        dX^{(k)} = B * dY^{(k)}, dVA^{(k)}_c = sum_{i in c} v_i * dX^{(k)}_i
 *
 * Compiled strictly IEEE-754 with `clang -O3 -mcpu=native` (zero `-ffast-math`).
 * On ARM64, uses matched `<arm_neon.h>` 128-bit FP64 intrinsics so LLVM emits the same
 * 4-wide `ldp q` + 8x `fmls.2d` + `stp q` inner loops as `dist/icio_arm64` (define
 * `-DICIO_NO_NEON_INTRINSICS` to reproduce the plain auto-vectorized C baseline).
 */

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if (defined(__aarch64__) || defined(__ARM_NEON)) && !defined(ICIO_NO_NEON_INTRINSICS)
#include <arm_neon.h>
#define ICIO_USE_NEON 1
#else
#define ICIO_USE_NEON 0
#endif

#define INPUT_MAGIC  0x4F49434930303031ULL
#define OUTPUT_MAGIC 0x54554F4F49434931ULL
#define HEADER_BYTES 64U

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

#if ICIO_USE_NEON

static inline void row_axpy_neg(double *restrict dst, const double *restrict src, size_t n, double scale) {
    float64x2_t vs = vdupq_n_f64(scale);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        float64x2_t s0 = vld1q_f64(src + j);
        float64x2_t s1 = vld1q_f64(src + j + 2);
        float64x2_t d0 = vld1q_f64(dst + j);
        float64x2_t d1 = vld1q_f64(dst + j + 2);
        d0 = vfmsq_f64(d0, s0, vs);
        d1 = vfmsq_f64(d1, s1, vs);
        vst1q_f64(dst + j, d0);
        vst1q_f64(dst + j + 2, d1);
    }
    if (j + 2 <= n) {
        float64x2_t s0 = vld1q_f64(src + j);
        float64x2_t d0 = vld1q_f64(dst + j);
        vst1q_f64(dst + j, vfmsq_f64(d0, s0, vs));
        j += 2;
    }
    if (j < n) {
        dst[j] = fma(-scale, src[j], dst[j]);
    }
}

/* 4-row x 4-wide NEON rank-1 update matching `icio_arm64`'s `_row_axpy_neg_4` kernel */
static inline void row_axpy_neg_4(
    double *restrict d0,
    double *restrict d1,
    double *restrict d2,
    double *restrict d3,
    const double *restrict src,
    size_t n,
    double s0,
    double s1,
    double s2,
    double s3
) {
    float64x2_t vs0 = vdupq_n_f64(s0);
    float64x2_t vs1 = vdupq_n_f64(s1);
    float64x2_t vs2 = vdupq_n_f64(s2);
    float64x2_t vs3 = vdupq_n_f64(s3);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        float64x2_t p0 = vld1q_f64(src + j);
        float64x2_t p1 = vld1q_f64(src + j + 2);
        float64x2_t a0 = vld1q_f64(d0 + j);
        float64x2_t a1 = vld1q_f64(d0 + j + 2);
        float64x2_t b0 = vld1q_f64(d1 + j);
        float64x2_t b1 = vld1q_f64(d1 + j + 2);
        float64x2_t c0 = vld1q_f64(d2 + j);
        float64x2_t c1 = vld1q_f64(d2 + j + 2);
        float64x2_t e0 = vld1q_f64(d3 + j);
        float64x2_t e1 = vld1q_f64(d3 + j + 2);
        a0 = vfmsq_f64(a0, p0, vs0);
        a1 = vfmsq_f64(a1, p1, vs0);
        b0 = vfmsq_f64(b0, p0, vs1);
        b1 = vfmsq_f64(b1, p1, vs1);
        c0 = vfmsq_f64(c0, p0, vs2);
        c1 = vfmsq_f64(c1, p1, vs2);
        e0 = vfmsq_f64(e0, p0, vs3);
        e1 = vfmsq_f64(e1, p1, vs3);
        vst1q_f64(d0 + j, a0);
        vst1q_f64(d0 + j + 2, a1);
        vst1q_f64(d1 + j, b0);
        vst1q_f64(d1 + j + 2, b1);
        vst1q_f64(d2 + j, c0);
        vst1q_f64(d2 + j + 2, c1);
        vst1q_f64(d3 + j, e0);
        vst1q_f64(d3 + j + 2, e1);
    }
    if (j + 2 <= n) {
        float64x2_t p0 = vld1q_f64(src + j);
        vst1q_f64(d0 + j, vfmsq_f64(vld1q_f64(d0 + j), p0, vs0));
        vst1q_f64(d1 + j, vfmsq_f64(vld1q_f64(d1 + j), p0, vs1));
        vst1q_f64(d2 + j, vfmsq_f64(vld1q_f64(d2 + j), p0, vs2));
        vst1q_f64(d3 + j, vfmsq_f64(vld1q_f64(d3 + j), p0, vs3));
        j += 2;
    }
    if (j < n) {
        double p = src[j];
        d0[j] = fma(-s0, p, d0[j]);
        d1[j] = fma(-s1, p, d1[j]);
        d2[j] = fma(-s2, p, d2[j]);
        d3[j] = fma(-s3, p, d3[j]);
    }
}

static inline void row_axpy_pos(double *restrict dst, const double *restrict src, size_t n, double scale) {
    float64x2_t vs = vdupq_n_f64(scale);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        float64x2_t s0 = vld1q_f64(src + j);
        float64x2_t s1 = vld1q_f64(src + j + 2);
        float64x2_t d0 = vld1q_f64(dst + j);
        float64x2_t d1 = vld1q_f64(dst + j + 2);
        d0 = vfmaq_f64(d0, s0, vs);
        d1 = vfmaq_f64(d1, s1, vs);
        vst1q_f64(dst + j, d0);
        vst1q_f64(dst + j + 2, d1);
    }
    if (j + 2 <= n) {
        float64x2_t s0 = vld1q_f64(src + j);
        float64x2_t d0 = vld1q_f64(dst + j);
        vst1q_f64(dst + j, vfmaq_f64(d0, s0, vs));
        j += 2;
    }
    if (j < n) {
        dst[j] = fma(scale, src[j], dst[j]);
    }
}

static inline void row_scale(double *restrict dst, size_t n, double scale) {
    float64x2_t vs = vdupq_n_f64(scale);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        float64x2_t d0 = vld1q_f64(dst + j);
        float64x2_t d1 = vld1q_f64(dst + j + 2);
        vst1q_f64(dst + j, vmulq_f64(d0, vs));
        vst1q_f64(dst + j + 2, vmulq_f64(d1, vs));
    }
    if (j + 2 <= n) {
        vst1q_f64(dst + j, vmulq_f64(vld1q_f64(dst + j), vs));
        j += 2;
    }
    if (j < n) {
        dst[j] *= scale;
    }
}

static inline void row_swap(double *restrict a, double *restrict b, size_t n) {
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        float64x2_t a0 = vld1q_f64(a + j);
        float64x2_t a1 = vld1q_f64(a + j + 2);
        float64x2_t b0 = vld1q_f64(b + j);
        float64x2_t b1 = vld1q_f64(b + j + 2);
        vst1q_f64(a + j, b0);
        vst1q_f64(a + j + 2, b1);
        vst1q_f64(b + j, a0);
        vst1q_f64(b + j + 2, a1);
    }
    if (j + 2 <= n) {
        float64x2_t a0 = vld1q_f64(a + j);
        float64x2_t b0 = vld1q_f64(b + j);
        vst1q_f64(a + j, b0);
        vst1q_f64(b + j, a0);
        j += 2;
    }
    if (j < n) {
        double tmp = a[j];
        a[j] = b[j];
        b[j] = tmp;
    }
}

/* 2-pair (4-lane) NEON FP64 dot product matching `icio_arm64`'s `_dot_neon` dual-accumulator layout */
static inline double dot_vec(const double *restrict a, const double *restrict b, size_t n) {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + j),     vld1q_f64(b + j));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + j + 2), vld1q_f64(b + j + 2));
    }
    acc0 = vaddq_f64(acc0, acc1);
    if (j + 2 <= n) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + j), vld1q_f64(b + j));
        j += 2;
    }
    double acc = vpaddd_f64(acc0);
    if (j < n) {
        acc = fma(a[j], b[j], acc);
    }
    return acc;
}

#else

static inline void row_axpy_neg(double *restrict dst, const double *restrict src, size_t n, double scale) {
    for (size_t j = 0; j < n; ++j) {
        dst[j] -= scale * src[j];
    }
}

/* 4-row blocked rank-1 update (plain auto-vectorized C fallback) */
static inline void row_axpy_neg_4(
    double *restrict d0,
    double *restrict d1,
    double *restrict d2,
    double *restrict d3,
    const double *restrict src,
    size_t n,
    double s0,
    double s1,
    double s2,
    double s3
) {
    for (size_t j = 0; j < n; ++j) {
        double p = src[j];
        d0[j] -= s0 * p;
        d1[j] -= s1 * p;
        d2[j] -= s2 * p;
        d3[j] -= s3 * p;
    }
}

static inline void row_axpy_pos(double *restrict dst, const double *restrict src, size_t n, double scale) {
    for (size_t j = 0; j < n; ++j) {
        dst[j] += scale * src[j];
    }
}

static inline void row_scale(double *restrict dst, size_t n, double scale) {
    for (size_t j = 0; j < n; ++j) {
        dst[j] *= scale;
    }
}

static inline void row_swap(double *restrict a, double *restrict b, size_t n) {
    for (size_t j = 0; j < n; ++j) {
        double tmp = a[j];
        a[j] = b[j];
        b[j] = tmp;
    }
}

/* 2-pair (4-lane) FP64 dot product matching `icio_arm64`'s `_dot_neon` dual-accumulator layout */
static inline double dot_vec(const double *restrict a, const double *restrict b, size_t n) {
    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        acc0 = fma(a[j],     b[j],     acc0);
        acc1 = fma(a[j + 1], b[j + 1], acc1);
        acc2 = fma(a[j + 2], b[j + 2], acc2);
        acc3 = fma(a[j + 3], b[j + 3], acc3);
    }
    double pair0 = acc0 + acc2;
    double pair1 = acc1 + acc3;
    if (j + 2 <= n) {
        pair0 = fma(a[j],     b[j],     pair0);
        pair1 = fma(a[j + 1], b[j + 1], pair1);
        j += 2;
    }
    double acc = pair0 + pair1;
    if (j < n) {
        acc = fma(a[j], b[j], acc);
    }
    return acc;
}

#endif

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.out.bin>\n", argv[0]);
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open input");
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)HEADER_BYTES) {
        close(fd);
        return 2;
    }
    size_t fsize = (size_t)st.st_size;
    void *in_map = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (in_map == MAP_FAILED) {
        return 2;
    }

    const uint64_t *ihdr = (const uint64_t *)in_map;
    if (ihdr[0] != INPUT_MAGIC) {
        munmap(in_map, fsize);
        return 3;
    }
    size_t N = (size_t)ihdr[1];
    size_t C = (size_t)ihdr[2];
    size_t S = (size_t)ihdr[3];
    size_t K = (size_t)ihdr[4];
    if (N == 0 || C * S != N) {
        munmap(in_map, fsize);
        return 3;
    }
    size_t exp_in = HEADER_BYTES + (N * N + 3 * N + K * N) * sizeof(double);
    if (fsize < exp_in) {
        munmap(in_map, fsize);
        return 3;
    }

    const double *Z  = (const double *)((const uint8_t *)in_map + HEADER_BYTES);
    const double *X  = Z + N * N;
    const double *VA = X + N;
    const double *E  = VA + N;
    const double *dY = E + N;

    /* Workspace allocation */
    double *M = (double *)malloc(N * N * sizeof(double));
    double *invX = (double *)malloc(N * sizeof(double));
    double *dva_share = (double *)calloc(N, sizeof(double));
    double *fva_share = (double *)calloc(N, sizeof(double));
    size_t *piv = (size_t *)malloc(N * sizeof(size_t));

    /* Output buffer */
    size_t out_bytes = HEADER_BYTES + (N * N + 5 * N + 4 * C + K * N + K * C) * sizeof(double);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    if (!M || !invX || !dva_share || !fva_share || !piv || !out_buf) {
        return 4;
    }

    double *B     = (double *)(out_buf + HEADER_BYTES);
    double *v     = B + N * N;
    double *vB    = v + N;
    double *DVA   = vB + N;
    double *FVA   = DVA + N;
    double *DVX   = FVA + N;
    double *c_E   = DVX + N;
    double *c_DVA = c_E + C;
    double *c_FVA = c_DVA + C;
    double *c_DVX = c_FVA + C;
    double *dX    = c_DVX + C;
    double *dVA   = dX + K * N;

    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    /* Stage 1: invX, v, and M = I - A */
    for (size_t j = 0; j < N; ++j) {
        double xj = X[j];
        double ix = (xj > 0.0) ? (1.0 / xj) : 0.0;
        invX[j] = ix;
        v[j] = VA[j] * ix;
        piv[j] = j;
    }
    for (size_t i = 0; i < N; ++i) {
        const double *zi = Z + i * N;
        double *mi = M + i * N;
        for (size_t j = 0; j < N; ++j) {
            mi[j] = -zi[j] * invX[j];
        }
        mi[i] += 1.0;
    }

    /* Stage 2: Partial-pivoting LU factorization P * M = L * U (4-row blocked) */
    for (size_t k = 0; k < N; ++k) {
        size_t p = k;
        double max_abs = fabs(M[k * N + k]);
        for (size_t i = k + 1; i < N; ++i) {
            double val = fabs(M[i * N + k]);
            if (val > max_abs) {
                max_abs = val;
                p = i;
            }
        }
        if (p != k) {
            double *rk = M + k * N;
            double *rp = M + p * N;
            row_swap(rk, rp, N);
            size_t tp = piv[k];
            piv[k] = piv[p];
            piv[p] = tp;
        }
        double inv_piv = 1.0 / M[k * N + k];
        const double *rk = M + k * N;
        size_t rem_cols = N - (k + 1);
        size_t i = k + 1;
        for (; i + 4 <= N; i += 4) {
            double *r0 = M + i * N;
            double *r1 = r0 + N;
            double *r2 = r1 + N;
            double *r3 = r2 + N;
            double f0 = r0[k] * inv_piv;
            double f1 = r1[k] * inv_piv;
            double f2 = r2[k] * inv_piv;
            double f3 = r3[k] * inv_piv;
            r0[k] = f0;
            r1[k] = f1;
            r2[k] = f2;
            r3[k] = f3;
            row_axpy_neg_4(
                r0 + k + 1, r1 + k + 1, r2 + k + 1, r3 + k + 1,
                rk + k + 1, rem_cols, f0, f1, f2, f3
            );
        }
        for (; i < N; ++i) {
            double *ri = M + i * N;
            double factor = ri[k] * inv_piv;
            ri[k] = factor;
            row_axpy_neg(ri + k + 1, rk + k + 1, rem_cols, factor);
        }
    }

    /* Stage 3: Solve L Y = P and U B = Y for B = (I - A)^{-1} (4-row blocked) */
    for (size_t r = 0; r < N; ++r) {
        B[r * N + piv[r]] = 1.0;
    }
    /* Forward substitution L Y = P */
    for (size_t k = 0; k < N; ++k) {
        const double *bk = B + k * N;
        size_t i = k + 1;
        for (; i + 4 <= N; i += 4) {
            double l0 = M[i * N + k];
            double l1 = M[(i + 1) * N + k];
            double l2 = M[(i + 2) * N + k];
            double l3 = M[(i + 3) * N + k];
            row_axpy_neg_4(
                B + i * N, B + (i + 1) * N, B + (i + 2) * N, B + (i + 3) * N,
                bk, N, l0, l1, l2, l3
            );
        }
        for (; i < N; ++i) {
            double lik = M[i * N + k];
            row_axpy_neg(B + i * N, bk, N, lik);
        }
    }
    /* Backward substitution U B = Y */
    for (size_t kk = N; kk > 0; --kk) {
        size_t k = kk - 1;
        double inv_ukk = 1.0 / M[k * N + k];
        double *bk = B + k * N;
        row_scale(bk, N, inv_ukk);
        size_t i = 0;
        for (; i + 4 <= k; i += 4) {
            double u0 = M[i * N + k];
            double u1 = M[(i + 1) * N + k];
            double u2 = M[(i + 2) * N + k];
            double u3 = M[(i + 3) * N + k];
            row_axpy_neg_4(
                B + i * N, B + (i + 1) * N, B + (i + 2) * N, B + (i + 3) * N,
                bk, N, u0, u1, u2, u3
            );
        }
        for (; i < k; ++i) {
            double uik = M[i * N + k];
            row_axpy_neg(B + i * N, bk, N, uik);
        }
    }

    /* Stage 4: OECD TiVA-Style Value-Added in Gross Exports & Accounting Identity */
    for (size_t ci = 0; ci < C; ++ci) {
        size_t lo = ci * S;
        size_t hi = lo + S;
        for (size_t i = lo; i < hi; ++i) {
            double vi = v[i];
            const double *bi = B + i * N;
            row_axpy_pos(vB, bi, N, vi);
            row_axpy_pos(dva_share + lo, bi + lo, S, vi);
            if (lo > 0) {
                row_axpy_pos(fva_share, bi, lo, vi);
            }
            if (hi < N) {
                row_axpy_pos(fva_share + hi, bi + hi, N - hi, vi);
            }
            double acc = 0.0;
            if (lo > 0) {
                acc += dot_vec(bi, E, lo);
            }
            if (hi < N) {
                acc += dot_vec(bi + hi, E + hi, N - hi);
            }
            DVX[i] = vi * acc;
        }
    }

    double max_id_err = 0.0;
    for (size_t j = 0; j < N; ++j) {
        DVA[j] = dva_share[j] * E[j];
        FVA[j] = fva_share[j] * E[j];
        double err = fabs(vB[j] - 1.0);
        if (err > max_id_err) {
            max_id_err = err;
        }
    }

    for (size_t ci = 0; ci < C; ++ci) {
        size_t lo = ci * S;
        double se = 0.0, sdva = 0.0, sfva = 0.0, sdvx = 0.0;
        for (size_t j = 0; j < S; ++j) {
            se   += E[lo + j];
            sdva += DVA[lo + j];
            sfva += FVA[lo + j];
            sdvx += DVX[lo + j];
        }
        c_E[ci]   = se;
        c_DVA[ci] = sdva;
        c_FVA[ci] = sfva;
        c_DVX[ci] = sdvx;
    }

    /* Stage 5: Counterfactual final-demand shock batching */
    for (size_t k = 0; k < K; ++k) {
        const double *dy_k = dY + k * N;
        double *dx_k = dX + k * N;
        double *dva_k = dVA + k * C;
        for (size_t i = 0; i < N; ++i) {
            dx_k[i] = dot_vec(B + i * N, dy_k, N);
        }
        for (size_t ci = 0; ci < C; ++ci) {
            dva_k[ci] = dot_vec(v + ci * S, dx_k + ci * S, S);
        }
    }

    uint64_t t1 = read_cntvct();
    uint64_t ticks = t1 - t0;

    /* Populate 64-byte output header */
    uint64_t *ohdr = (uint64_t *)out_buf;
    ohdr[0] = OUTPUT_MAGIC;
    ohdr[1] = (uint64_t)N;
    ohdr[2] = (uint64_t)C;
    ohdr[3] = (uint64_t)S;
    ohdr[4] = (uint64_t)K;
    memcpy(&ohdr[5], &max_id_err, sizeof(double));
    ohdr[6] = ticks;
    ohdr[7] = freq;

    int out_fd = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        perror("open output");
        return 5;
    }
    size_t rem = out_bytes;
    const uint8_t *cur = out_buf;
    while (rem > 0) {
        ssize_t w = write(out_fd, cur, rem);
        if (w <= 0) {
            close(out_fd);
            return 6;
        }
        cur += (size_t)w;
        rem -= (size_t)w;
    }
    close(out_fd);

    free(M);
    free(invX);
    free(dva_share);
    free(fva_share);
    free(piv);
    free(out_buf);
    munmap(in_map, fsize);
    return 0;
}
