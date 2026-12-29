/*
 * sha0_dvstar_cpu.cpp - Arbitrary-CV two-block SHA-0 collision solver on CPU.
 *
 * Pairs block 1 (injecting dCV = (0, 0, 0, 2^31, 0)) and block 2 (cancelling dCV
 * across 12 early-round differential variants) along an 80-step disturbance vector.
 * Caches preprocessed Kissat Round-1 (steps 0..15) CNF skeletons across Biham-Chen
 * neutral-bit tiers (optionally pinning JPEG COM marker bytes at offset 37..38)
 * and sweeps Rounds 2..4 (steps 16..79) across AVX-512 / AVX2 / ARM NEON threads.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <signal.h>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX512F__) && defined(__AVX512VL__)
#include <immintrin.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#include "r1_sat.h"

#define K0 0x5a827999u
#define K1 0x6ed9eba1u
#define K2 0x8f1bbcdcu
#define K3 0xca62c1d6u

#define SHA0_W15_DEP_LO 0x8c3649a4u
#define SHA0_W15_DEP_HI 0x2d085bebu
#define W15_DEP(t) (((t) < 48) ? ((SHA0_W15_DEP_LO >> ((t) - 16)) & 1u) : ((SHA0_W15_DEP_HI >> ((t) - 48)) & 1u))

/* ============================================================================
 * Timing helpers
 * ============================================================================ */
static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ============================================================================
 * Scalar SHA-0 primitives & PRNG
 * ============================================================================ */
static inline uint32_t rol32(uint32_t x, unsigned s) {
    return (x << s) | (x >> (32u - s));
}

static inline uint32_t f_if_s(uint32_t b, uint32_t c, uint32_t d) {
    return (b & c) | (~b & d);
}

static inline uint32_t f_xor_s(uint32_t b, uint32_t c, uint32_t d) {
    return b ^ c ^ d;
}

static inline uint32_t f_maj_s(uint32_t b, uint32_t c, uint32_t d) {
    return (b & c) | (d & (b | c));
}

static inline uint32_t sha0_f_s(int t, uint32_t b, uint32_t c, uint32_t d) {
    if (t < 20) return f_if_s(b, c, d);
    if (t < 40) return f_xor_s(b, c, d);
    if (t < 60) return f_maj_s(b, c, d);
    return f_xor_s(b, c, d);
}

static inline uint32_t sha0_k(int t) {
    if (t < 20) return K0;
    if (t < 40) return K1;
    if (t < 60) return K2;
    return K3;
}

static inline uint32_t xorshift32_s(uint32_t &x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

static inline uint64_t splitmix64_s(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void sha0_expand_host(const uint32_t m16[16], uint32_t w[80]) {
    for (int i = 0; i < 16; i++) w[i] = m16[i];
    for (int i = 16; i < 80; i++) w[i] = w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16];
}

static void sha0_compress_full_host(const uint32_t cv[5], const uint32_t m16[16], uint32_t out[5]) {
    uint32_t w[80];
    sha0_expand_host(m16, w);
    uint32_t a = cv[0], b = cv[1], c = cv[2], d = cv[3], e = cv[4];
    for (int t = 0; t < 80; t++) {
        uint32_t nv = rol32(a, 5) + sha0_f_s(t, b, c, d) + e + w[t] + sha0_k(t);
        e = d; d = c; c = rol32(b, 30); b = a; a = nv;
    }
    out[0] = cv[0] + a; out[1] = cv[1] + b; out[2] = cv[2] + c;
    out[3] = cv[3] + d; out[4] = cv[4] + e;
}

static void sha0_trace_full_host(const uint32_t cv[5], const uint32_t w[80], uint32_t A[85]) {
    A[0] = rol32(cv[4], 2); A[1] = rol32(cv[3], 2); A[2] = rol32(cv[2], 2);
    A[3] = cv[1]; A[4] = cv[0];
    for (int t = 0; t < 80; t++) {
        A[t + 5] = rol32(A[t + 4], 5)
                 + sha0_f_s(t, A[t + 3], rol32(A[t + 2], 30), rol32(A[t + 1], 30))
                 + rol32(A[t], 30) + w[t] + sha0_k(t);
    }
}

static uint32_t g_want_da[81];

static void init_static_tables(void) {
    static const uint8_t X_ST[80] = {
        1,1,1,1,1, 0,1,0,1,1, 0,1,1,1,0, 0,0,1,0,0,
        0,1,0,1,0, 1,0,0,0,0, 0,0,0,0,0, 1,0,0,1,0,
        0,0,0,1,0, 0,0,0,0,1, 0,0,0,0,1, 0,0,1,0,1,
        1,0,0,0,0, 0,0,1,0,0, 0,1,0,0,0, 0,1,0,0,0
    };
    g_want_da[0] = 0u;
    for (int r = 1; r <= 80; r++) g_want_da[r] = X_ST[r - 1] ? 2u : 0u;
}

/* ============================================================================
 * Portable Multi-ISA SIMD Abstraction (AVX-512 / AVX2 / Scalar)
 * ============================================================================ */
#if defined(__AVX512F__) && defined(__AVX512VL__)
#define SHA0_SIMD_AVX512 1
static constexpr uint32_t SIMD_W = 16u;
static constexpr const char *BACKEND_NAME = "cpu_avx512";
using vec_t = __m512i;

static inline vec_t v_set1(uint32_t x) { return _mm512_set1_epi32((int)x); }
static inline vec_t v_load(const uint32_t *p) { return _mm512_load_si512((const void *)p); }
static inline vec_t v_loadu(const uint32_t *p) { return _mm512_loadu_si512((const void *)p); }
static inline void v_store(uint32_t *p, vec_t v) { _mm512_store_si512((void *)p, v); }
static inline vec_t v_add(vec_t a, vec_t b) { return _mm512_add_epi32(a, b); }
static inline vec_t v_sub(vec_t a, vec_t b) { return _mm512_sub_epi32(a, b); }
static inline vec_t v_and(vec_t a, vec_t b) { return _mm512_and_si512(a, b); }
static inline vec_t v_or(vec_t a, vec_t b) { return _mm512_or_si512(a, b); }
static inline vec_t v_xor(vec_t a, vec_t b) { return _mm512_xor_si512(a, b); }
template <int N> static inline vec_t v_shl(vec_t x) { return _mm512_slli_epi32(x, N); }
template <int N> static inline vec_t v_shr(vec_t x) { return _mm512_srli_epi32(x, N); }
template <int N> static inline vec_t v_rol(vec_t x) { return _mm512_rol_epi32(x, N); }

static inline vec_t v_f_if(vec_t b, vec_t c, vec_t d) {
    return _mm512_ternarylogic_epi32(b, c, d, 0xca);
}
static inline vec_t v_f_xor(vec_t b, vec_t c, vec_t d) {
    return _mm512_ternarylogic_epi32(b, c, d, 0x96);
}
static inline uint32_t v_mask_test_zero(vec_t x, vec_t bitmask) {
    return (uint32_t)_mm512_testn_epi32_mask(x, bitmask);
}
static inline uint32_t v_mask_test_nz(vec_t x, vec_t bitmask) {
    return (uint32_t)_mm512_test_epi32_mask(x, bitmask);
}
template <bool HAS_T1>
static inline vec_t v_lookup_t1(const uint32_t row[16], vec_t vm1) {
    if constexpr (!HAS_T1) {
        (void)vm1;
        return _mm512_set1_epi32((int)row[0]);
    } else {
        return _mm512_permutexvar_epi32(vm1, _mm512_load_si512((const void *)row));
    }
}
static inline vec_t v_pair_bcast8(uint32_t lo, uint32_t hi) {
    return _mm512_inserti64x4(_mm512_set1_epi32((int)lo), _mm256_set1_epi32((int)hi), 1);
}
static inline vec_t v_quad_bcast4(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
    __m512i z = _mm512_set1_epi32((int)v0);
    z = _mm512_inserti32x4(z, _mm_set1_epi32((int)v1), 1);
    z = _mm512_inserti32x4(z, _mm_set1_epi32((int)v2), 2);
    z = _mm512_inserti32x4(z, _mm_set1_epi32((int)v3), 3);
    return z;
}
static inline uint32_t m1_encode_s(uint32_t m1) { return m1; }
static inline uint32_t m1_decode_s(uint32_t m1) { return m1; }

#elif defined(__AVX2__)
#define SHA0_SIMD_AVX2 1
static constexpr uint32_t SIMD_W = 8u;
static constexpr const char *BACKEND_NAME = "cpu_avx2";
using vec_t = __m256i;

struct CompactLut8 {
    alignas(64) uint8_t perm[256][8];
    alignas(64) uint8_t pop[256];
    constexpr CompactLut8() : perm{}, pop{} {
        for (uint32_t m = 0; m < 256u; m++) {
            uint8_t k = 0;
            for (uint8_t b = 0; b < 8u; b++) {
                if ((m >> b) & 1u) perm[m][k++] = b;
            }
            pop[m] = k;
            while (k < 8u) perm[m][k++] = 0;
        }
    }
};
static constexpr CompactLut8 g_compact8{};

static inline vec_t v_set1(uint32_t x) { return _mm256_set1_epi32((int)x); }
static inline vec_t v_bcast_mem(const uint32_t *p) {
    return _mm256_broadcastd_epi32(_mm_loadu_si32(p));
}
static inline vec_t v_load(const uint32_t *p) { return _mm256_load_si256((const __m256i *)p); }
static inline vec_t v_loadu(const uint32_t *p) { return _mm256_loadu_si256((const __m256i *)p); }
static inline void v_store(uint32_t *p, vec_t v) { _mm256_store_si256((__m256i *)p, v); }
static inline vec_t v_add(vec_t a, vec_t b) { return _mm256_add_epi32(a, b); }
static inline vec_t v_sub(vec_t a, vec_t b) { return _mm256_sub_epi32(a, b); }
static inline vec_t v_and(vec_t a, vec_t b) { return _mm256_and_si256(a, b); }
static inline vec_t v_or(vec_t a, vec_t b) { return _mm256_or_si256(a, b); }
static inline vec_t v_xor(vec_t a, vec_t b) { return _mm256_xor_si256(a, b); }
template <int N> static inline vec_t v_shl(vec_t x) { return _mm256_slli_epi32(x, N); }
template <int N> static inline vec_t v_shr(vec_t x) { return _mm256_srli_epi32(x, N); }
template <int N> static inline vec_t v_rol(vec_t x) {
    return _mm256_or_si256(_mm256_slli_epi32(x, N), _mm256_srli_epi32(x, 32 - N));
}

static inline vec_t v_f_if(vec_t b, vec_t c, vec_t d) {
    return _mm256_or_si256(_mm256_and_si256(b, c), _mm256_andnot_si256(b, d));
}
static inline vec_t v_f_xor(vec_t b, vec_t c, vec_t d) {
    return _mm256_xor_si256(_mm256_xor_si256(b, c), d);
}
static inline uint32_t v_mask_test_zero(vec_t x, vec_t bitmask) {
    vec_t eq = _mm256_cmpeq_epi32(_mm256_and_si256(x, bitmask), _mm256_setzero_si256());
    return (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(eq));
}
static inline uint32_t v_mask_test_nz(vec_t x, vec_t bitmask) {
    return 0xffu ^ v_mask_test_zero(x, bitmask);
}
static inline vec_t v_pair_bcast4(uint32_t lo, uint32_t hi) {
    return _mm256_inserti128_si256(_mm256_set1_epi32((int)lo), _mm_set1_epi32((int)hi), 1);
}
static inline uint32_t m1_encode_s(uint32_t m1) { return m1; }
static inline uint32_t m1_decode_s(uint32_t m1) { return m1; }
template <bool HAS_T1>
static inline vec_t v_lookup_t1(const uint32_t row[16], vec_t vm1) {
    if constexpr (!HAS_T1) {
        (void)vm1;
        return _mm256_set1_epi32((int)row[0]);
    } else {
        return _mm256_permutevar8x32_epi32(_mm256_load_si256((const __m256i *)row), vm1);
    }
}

#elif defined(__aarch64__) || defined(_M_ARM64)
#define SHA0_SIMD_NEON 1
static constexpr uint32_t SIMD_W = 4u;
static constexpr const char *BACKEND_NAME = "cpu_neon";
using vec_t = uint32x4_t;

struct CompactLut4 {
    alignas(64) uint8_t perm[16][16];
    alignas(64) uint8_t pop[16];
    constexpr CompactLut4() : perm{}, pop{} {
        for (uint32_t m = 0; m < 16u; m++) {
            uint8_t k = 0;
            for (uint8_t lane = 0; lane < 4u; lane++) {
                if ((m >> lane) & 1u) {
                    perm[m][4u * k + 0u] = (uint8_t)(4u * lane + 0u);
                    perm[m][4u * k + 1u] = (uint8_t)(4u * lane + 1u);
                    perm[m][4u * k + 2u] = (uint8_t)(4u * lane + 2u);
                    perm[m][4u * k + 3u] = (uint8_t)(4u * lane + 3u);
                    k++;
                }
            }
            pop[m] = k;
            while (k < 4u) {
                perm[m][4u * k + 0u] = 0u;
                perm[m][4u * k + 1u] = 1u;
                perm[m][4u * k + 2u] = 2u;
                perm[m][4u * k + 3u] = 3u;
                k++;
            }
        }
    }
};
static constexpr CompactLut4 g_compact4{};

static inline uint32_t m1_encode_s(uint32_t m1) { return (m1 * 0x04040404u) | 0x03020100u; }
static inline uint32_t m1_decode_s(uint32_t enc) { return (enc & 0xffu) >> 2; }

static inline vec_t v_set1(uint32_t x) { return vdupq_n_u32(x); }
static inline vec_t v_load(const uint32_t *p) { return vld1q_u32(p); }
static inline vec_t v_loadu(const uint32_t *p) { return vld1q_u32(p); }
static inline void v_store(uint32_t *p, vec_t v) { vst1q_u32(p, v); }
static inline vec_t v_add(vec_t a, vec_t b) { return vaddq_u32(a, b); }
static inline vec_t v_sub(vec_t a, vec_t b) { return vsubq_u32(a, b); }
static inline vec_t v_and(vec_t a, vec_t b) { return vandq_u32(a, b); }
static inline vec_t v_or(vec_t a, vec_t b) { return vorrq_u32(a, b); }
static inline vec_t v_xor(vec_t a, vec_t b) { return veorq_u32(a, b); }
template <int N> static inline vec_t v_shl(vec_t x) { return vshlq_n_u32(x, N); }
template <int N> static inline vec_t v_shr(vec_t x) { return vshrq_n_u32(x, N); }
template <int N> static inline vec_t v_rol(vec_t x) {
    if constexpr (N == 16) {
        return vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x)));
    } else {
        return vsliq_n_u32(vshrq_n_u32(x, 32 - N), x, N);
    }
}

static inline vec_t v_f_if(vec_t b, vec_t c, vec_t d) { return vbslq_u32(b, c, d); }
static inline vec_t v_f_xor(vec_t b, vec_t c, vec_t d) {
#if defined(__ARM_FEATURE_SHA3)
    return veor3q_u32(b, c, d);
#else
    return veorq_u32(veorq_u32(b, c), d);
#endif
}
static inline uint32_t v_neon_mask4(uint32x4_t cmp) {
    uint64_t b = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(cmp)), 0);
    return (uint32_t)(((b & 0x0001000100010001ULL) * 0x0001000200040008ULL) >> 48);
}
static inline uint32_t v_mask_test_nz(vec_t x, vec_t bitmask) {
    return v_neon_mask4(vtstq_u32(x, bitmask));
}
static inline uint32_t v_mask_test_zero(vec_t x, vec_t bitmask) {
    return 0xfu ^ v_neon_mask4(vtstq_u32(x, bitmask));
}
static inline uint8x16x2_t v_neon_load_tbl(const uint32_t row[16]) {
    uint8x16x2_t tbl;
    tbl.val[0] = vreinterpretq_u8_u32(vld1q_u32(row));
    tbl.val[1] = vreinterpretq_u8_u32(vld1q_u32(row + 4));
    return tbl;
}
static inline vec_t v_neon_tbl_lookup(uint8x16x2_t tbl, vec_t vm1_enc) {
    return vreinterpretq_u32_u8(vqtbl2q_u8(tbl, vreinterpretq_u8_u32(vm1_enc)));
}
template <bool HAS_T1>
static inline vec_t v_lookup_t1(const uint32_t row[16], vec_t vm1_enc) {
    if constexpr (!HAS_T1) {
        (void)vm1_enc;
        return vdupq_n_u32(row[0]);
    } else {
        return v_neon_tbl_lookup(v_neon_load_tbl(row), vm1_enc);
    }
}

#else
static constexpr uint32_t SIMD_W = 1u;
static constexpr const char *BACKEND_NAME = "cpu_scalar";
using vec_t = uint32_t;
static inline uint32_t m1_encode_s(uint32_t m1) { return m1; }
static inline uint32_t m1_decode_s(uint32_t m1) { return m1; }

static inline vec_t v_set1(uint32_t x) { return x; }
static inline vec_t v_load(const uint32_t *p) { return *p; }
static inline vec_t v_loadu(const uint32_t *p) { return *p; }
static inline void v_store(uint32_t *p, vec_t v) { *p = v; }
static inline vec_t v_add(vec_t a, vec_t b) { return a + b; }
static inline vec_t v_sub(vec_t a, vec_t b) { return a - b; }
static inline vec_t v_and(vec_t a, vec_t b) { return a & b; }
static inline vec_t v_or(vec_t a, vec_t b) { return a | b; }
static inline vec_t v_xor(vec_t a, vec_t b) { return a ^ b; }
template <int N> static inline vec_t v_shl(vec_t x) { return x << N; }
template <int N> static inline vec_t v_shr(vec_t x) { return x >> N; }
template <int N> static inline vec_t v_rol(vec_t x) { return (x << N) | (x >> (32 - N)); }

static inline vec_t v_f_if(vec_t b, vec_t c, vec_t d) { return (b & c) | (~b & d); }
static inline vec_t v_f_xor(vec_t b, vec_t c, vec_t d) { return b ^ c ^ d; }
static inline uint32_t v_mask_test_zero(vec_t x, vec_t bitmask) { return ((x & bitmask) == 0u) ? 1u : 0u; }
static inline uint32_t v_mask_test_nz(vec_t x, vec_t bitmask) { return ((x & bitmask) != 0u) ? 1u : 0u; }
template <bool HAS_T1>
static inline vec_t v_lookup_t1(const uint32_t row[16], vec_t vm1) {
    if constexpr (!HAS_T1) {
        (void)vm1;
        return row[0];
    } else {
        return row[vm1];
    }
}
#endif

static inline vec_t v_xorshift32(vec_t &x) {
    x = v_xor(x, v_shl<13>(x));
    x = v_xor(x, v_shr<17>(x));
    x = v_xor(x, v_shl<5>(x));
    return x;
}

/* ============================================================================
 * L1-Resident Ping-Pong Batch Buffers & Remainder Carry Buffers
 * Active working set ~10 KiB total per thread (L1d-resident even under SMT).
 * ============================================================================ */
static constexpr uint32_t BATCH_MAX_SUBSETS = 512u;
static constexpr uint32_t BATCH_BUF_CAP = BATCH_MAX_SUBSETS + 4u * SIMD_W;

struct alignas(64) BatchBuf {
    alignas(64) uint32_t f0[BATCH_BUF_CAP];
    alignas(64) uint32_t f1[BATCH_BUF_CAP];
    alignas(64) uint32_t f2[BATCH_BUF_CAP];
    alignas(64) uint32_t f3[BATCH_BUF_CAP];
    alignas(64) uint32_t f4[BATCH_BUF_CAP];
    alignas(64) uint32_t f5[BATCH_BUF_CAP];
    alignas(64) uint32_t m1[BATCH_BUF_CAP];
    uint32_t cnt = 0u;
};

struct alignas(64) RemBuf {
    alignas(64) uint32_t f0[SIMD_W];
    alignas(64) uint32_t f1[SIMD_W];
    alignas(64) uint32_t f2[SIMD_W];
    alignas(64) uint32_t f3[SIMD_W];
    alignas(64) uint32_t f4[SIMD_W];
    alignas(64) uint32_t f5[SIMD_W];
    alignas(64) uint32_t m1[SIMD_W];
    uint32_t cnt = 0u;
};

template <bool HAS_T1>
static inline void seed_buf_from_rem(BatchBuf &dst, const RemBuf &rem) {
    dst.cnt = rem.cnt;
    if (rem.cnt) {
        v_store(dst.f0, v_load(rem.f0));
        v_store(dst.f1, v_load(rem.f1));
        v_store(dst.f2, v_load(rem.f2));
        v_store(dst.f3, v_load(rem.f3));
        v_store(dst.f4, v_load(rem.f4));
        v_store(dst.f5, v_load(rem.f5));
        if constexpr (HAS_T1) v_store(dst.m1, v_load(rem.m1));
    }
}

template <bool HAS_T1>
static inline void save_rem_from_buf(RemBuf &rem, const BatchBuf &src, uint32_t full_n) {
    uint32_t left = src.cnt - full_n;
    rem.cnt = left;
    if (left) {
        v_store(rem.f0, v_loadu(src.f0 + full_n));
        v_store(rem.f1, v_loadu(src.f1 + full_n));
        v_store(rem.f2, v_loadu(src.f2 + full_n));
        v_store(rem.f3, v_loadu(src.f3 + full_n));
        v_store(rem.f4, v_loadu(src.f4 + full_n));
        v_store(rem.f5, v_loadu(src.f5 + full_n));
        if constexpr (HAS_T1) v_store(rem.m1, v_loadu(src.m1 + full_n));
    }
}

/* 100% branchless stream-compaction push with register-resident counter `n`! */
template <bool HAS_T1>
static inline void b_push(BatchBuf & __restrict__ q, uint32_t &n, uint32_t mask,
                          vec_t v0, vec_t v1, vec_t v2, vec_t v3, vec_t v4, vec_t v5, vec_t vm1) {
#if defined(SHA0_SIMD_AVX512)
    __mmask16 km = (__mmask16)mask;
    _mm512_mask_compressstoreu_epi32(q.f0 + n, km, v0);
    _mm512_mask_compressstoreu_epi32(q.f1 + n, km, v1);
    _mm512_mask_compressstoreu_epi32(q.f2 + n, km, v2);
    _mm512_mask_compressstoreu_epi32(q.f3 + n, km, v3);
    _mm512_mask_compressstoreu_epi32(q.f4 + n, km, v4);
    _mm512_mask_compressstoreu_epi32(q.f5 + n, km, v5);
    if constexpr (HAS_T1) _mm512_mask_compressstoreu_epi32(q.m1 + n, km, vm1);
    else (void)vm1;
    n += (uint32_t)__builtin_popcount(mask);
#elif defined(SHA0_SIMD_AVX2)
    __m256i p = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)g_compact8.perm[mask]));
    _mm256_storeu_si256((__m256i *)(q.f0 + n), _mm256_permutevar8x32_epi32(v0, p));
    _mm256_storeu_si256((__m256i *)(q.f1 + n), _mm256_permutevar8x32_epi32(v1, p));
    _mm256_storeu_si256((__m256i *)(q.f2 + n), _mm256_permutevar8x32_epi32(v2, p));
    _mm256_storeu_si256((__m256i *)(q.f3 + n), _mm256_permutevar8x32_epi32(v3, p));
    _mm256_storeu_si256((__m256i *)(q.f4 + n), _mm256_permutevar8x32_epi32(v4, p));
    _mm256_storeu_si256((__m256i *)(q.f5 + n), _mm256_permutevar8x32_epi32(v5, p));
    if constexpr (HAS_T1) _mm256_storeu_si256((__m256i *)(q.m1 + n), _mm256_permutevar8x32_epi32(vm1, p));
    else (void)vm1;
    n += (uint32_t)g_compact8.pop[mask];
#elif defined(SHA0_SIMD_NEON)
    uint32_t m = mask & 0xfu;
    uint8x16_t p = vld1q_u8(g_compact4.perm[m]);
    auto store1 = [&](uint32_t *dst, vec_t v) {
        vst1q_u32(dst, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(v), p)));
    };
    store1(q.f0 + n, v0);
    store1(q.f1 + n, v1);
    store1(q.f2 + n, v2);
    store1(q.f3 + n, v3);
    store1(q.f4 + n, v4);
    store1(q.f5 + n, v5);
    if constexpr (HAS_T1) store1(q.m1 + n, vm1);
    else (void)vm1;
    n += (uint32_t)g_compact4.pop[m];
#else
    q.f0[n] = v0; q.f1[n] = v1; q.f2[n] = v2;
    q.f3[n] = v3; q.f4[n] = v4; q.f5[n] = v5;
    if constexpr (HAS_T1) q.m1[n] = vm1;
    else (void)vm1;
    n += mask;
#endif
}

/* ============================================================================
 * Search configuration & shared output structures
 * ============================================================================ */
typedef struct {
    int block;
    uint32_t cv[5];
    uint32_t cvp[5];
    uint32_t m16_base[12];
    uint32_t a_base[17];     /* A[-4..12] at index r+4 */
    uint32_t x12;
    uint32_t a_fix[4];
    uint32_t a_val[4];
    uint32_t w_fix[4];
    uint32_t w_val[4];
    uint32_t n_t1_sub;       /* 1..8 */
} dvstar_cfg_t;

typedef struct {
    alignas(64) uint32_t wb_t1[33][16]; /* t = 19..51 at [t-19][m1], K folded on W15_DEP==0 (t>=22) */
    uint32_t swb[29];                   /* raw un-folded wb[23..51] */
    uint32_t su[14];
    uint32_t w21_b1;
    uint32_t w26_b6_at1;
    uint32_t w27_b1;
    uint32_t wb28_k1;
    uint32_t w35_b1;
    uint32_t w37_b1;
    uint32_t w38_b1;
    uint32_t w43_b1;
    uint32_t w49_b1;
} outer_ctx_t;

struct alignas(64) dvstar_search_out_t {
    std::atomic<int> found{0};
    std::atomic<int> stop{0};
    uint32_t m16[16]{};
    std::atomic<uint64_t> reach_29{0};
    std::atomic<uint64_t> sha0_steps{0};
};

/* ============================================================================
 * Outer seed setup & dual tail verification
 * ============================================================================ */
typedef struct {
    uint32_t ok;
    uint32_t rng;
    uint32_t steps;
} outer_setup_ret_t;

template <int HAS_T1>
static outer_setup_ret_t setup_outer_seed(
    const dvstar_cfg_t &cfg,
    const uint32_t t1_sub_T[80][1 << SHA0_MAX_T1],
    uint32_t rng,
    outer_ctx_t &octx) {
    uint32_t setup_steps = 0u;
    const uint32_t x12 = cfg.x12;
    const uint32_t wf12 = cfg.w_fix[0], wv12 = cfg.w_val[0];
    const uint32_t wf13 = cfg.w_fix[1], wv13 = cfg.w_val[1];
    const uint32_t wf14 = cfg.w_fix[2], wv14 = cfg.w_val[2];
    const uint32_t af13 = cfg.a_fix[0], av13 = cfg.a_val[0];
    const uint32_t af14 = cfg.a_fix[1], av14 = cfg.a_val[1];
    const uint32_t af15 = cfg.a_fix[2], av15 = cfg.a_val[2];
    const uint32_t a9_r30 = rol32(cfg.a_base[9 + 4], 30);
    const uint32_t a10_r30 = rol32(cfg.a_base[10 + 4], 30);
    const uint32_t a11_r30 = rol32(cfg.a_base[11 + 4], 30);
    const uint32_t a12 = cfg.a_base[12 + 4];
    const uint32_t a12_r30 = rol32(a12, 30);
    const uint32_t c13_fixed = f_if_s(a12, a11_r30, a10_r30) + a9_r30 + K0;

    uint32_t a13 = 0u, a14 = 0u, a15 = 0u, w12 = 0u, w13 = 0u, w14 = 0u;
    for (int outer_att = 0; outer_att < 32; outer_att++) {
        int ok = 0;
        uint32_t x13 = 0u;
        for (int att = 0; att < 512; att++) {
            a13 = (xorshift32_s(rng) & ~af13) | av13;
            w12 = a13 - x12;
            setup_steps++;
            if ((w12 & wf12) != wv12) continue;
            x13 = rol32(a13, 5) + c13_fixed;
            if ((af14 & 2u) && !(x13 & 1u) && (((x13 ^ wv13 ^ av14) & 2u) != 0u)) continue;
            ok = 1;
            break;
        }
        if (!ok) continue;
        ok = 0;
        for (int att = 0; att < 128; att++) {
            a14 = (xorshift32_s(rng) & ~af14) | av14;
            w13 = a14 - x13;
            setup_steps++;
            if ((w13 & wf13) == wv13) { ok = 1; break; }
        }
        if (!ok) continue;
        uint32_t x14 = rol32(a14, 5) + f_if_s(a13, a12_r30, a11_r30) + a10_r30 + K0;
        ok = 0;
        for (int att = 0; att < 512; att++) {
            a15 = (xorshift32_s(rng) & ~af15) | av15;
            w14 = a15 - x14;
            setup_steps++;
            if ((w14 & wf14) == wv14) { ok = 1; break; }
        }
        if (!ok) continue;

        uint32_t wb16 = w13 ^ cfg.m16_base[8] ^ cfg.m16_base[2] ^ cfg.m16_base[0];
        uint32_t wb17 = w14 ^ cfg.m16_base[9] ^ cfg.m16_base[3] ^ cfg.m16_base[1];
        uint32_t wb18 = cfg.m16_base[10] ^ cfg.m16_base[4] ^ cfg.m16_base[2];
        uint32_t wb19 = wb16 ^ cfg.m16_base[11] ^ cfg.m16_base[5] ^ cfg.m16_base[3];
        uint32_t want_a17_b3 = ((wb17 ^ wb19) >> 1) & 1u;
        uint32_t want_a16_b3 = want_a17_b3 ^ 1u;
        if (((cfg.a_fix[3] >> 3) & 1u) && (((cfg.a_val[3] >> 3) & 1u) != want_a16_b3)) {
            continue;
        }

        uint32_t a13_r30 = rol32(a13, 30);
        uint32_t a14_r30 = rol32(a14, 30);
        uint32_t a15_r30 = rol32(a15, 30);
        uint32_t x15 = rol32(a15, 5) + f_if_s(a14, a13_r30, a12_r30) + a11_r30 + K0;
        uint32_t c16 = f_if_s(a15, a14_r30, a13_r30) + a12_r30 + wb16 + K0;
        uint32_t wb20 = wb17 ^ w12 ^ cfg.m16_base[6] ^ cfg.m16_base[4];
        uint32_t wb21 = wb18 ^ w13 ^ cfg.m16_base[7] ^ cfg.m16_base[5];
        uint32_t wb22 = wb19 ^ w14 ^ cfg.m16_base[8] ^ cfg.m16_base[6];

        uint32_t ring[16];
        for (int i = 0; i < 12; i++) ring[i] = cfg.m16_base[i];
        ring[12] = w12; ring[13] = w13; ring[14] = w14; ring[15] = 0u;
        ring[0] = wb16; ring[1] = wb17; ring[2] = wb18; ring[3] = wb19;
        ring[4] = wb20; ring[5] = wb21; ring[6] = wb22;
        for (int t = 23; t <= 51; t++) {
            uint32_t wt = ring[(t - 3) & 15] ^ ring[(t - 8) & 15] ^ ring[(t - 14) & 15] ^ ring[(t - 16) & 15];
            ring[t & 15] = wt;
            octx.swb[t - 23] = wt;
        }

        uint32_t wb24 = octx.swb[1];
        uint32_t wv15 = cfg.w_val[3];
        uint32_t f_pack = (want_a16_b3 ^ ((x15 >> 3) & 1u))
                        | ((want_a17_b3 ^ ((c16 >> 3) & 1u)) << 1)
                        | (((wb17 >> 1) & 1u) << 2)
                        | (((1u ^ ((wb21 ^ wv15) >> 1) ^ ((wb24 ^ wv15) >> 6)) & 1u) << 3)
                        | (want_a16_b3 << 4)
                        | (want_a17_b3 << 5);
        octx.su[0] = x15;
        octx.su[1] = c16;
        octx.su[2] = a13_r30 + wb17 + K0;
        octx.su[3] = f_pack;
        octx.su[4] = wb18;
        octx.su[5] = w12;
        octx.su[6] = HAS_T1 ? wb19 : (a15_r30 + wb19 + K0);
        octx.su[7] = HAS_T1 ? wb20 : (wb20 + K1);
        octx.su[8] = wb21;
        octx.su[9] = HAS_T1 ? wb22 : (wb22 + K1);
        octx.su[10] = a14_r30;
        octx.su[11] = a15_r30;
        octx.su[12] = w13;
        octx.su[13] = w14;

        uint32_t nsub = HAS_T1 ? cfg.n_t1_sub : 1u;
        for (uint32_t m = 0u; m < nsub; m++) {
            uint32_t t19 = HAS_T1 ? t1_sub_T[19][m] : 0u;
            uint32_t t20 = HAS_T1 ? t1_sub_T[20][m] : 0u;
            uint32_t t21 = HAS_T1 ? t1_sub_T[21][m] : 0u;
            uint32_t t22 = HAS_T1 ? t1_sub_T[22][m] : 0u;
            octx.wb_t1[0][m] = wb19 ^ t19;
            octx.wb_t1[1][m] = wb20 ^ t20;
            octx.wb_t1[2][m] = wb21 ^ t21;
            octx.wb_t1[3][m] = (wb22 ^ t22) + K1;
            for (int t = 23; t <= 51; t++) {
                uint32_t wt = octx.swb[t - 23] ^ (HAS_T1 ? t1_sub_T[t][m] : 0u);
                if (!W15_DEP(t)) wt += (t < 40) ? K1 : K2;
                octx.wb_t1[t - 19][m] = wt;
            }
        }
        for (int r = 0; r < 33; r++) {
            for (uint32_t m = nsub; m < 8u; m++) octx.wb_t1[r][m] = octx.wb_t1[r][m & (nsub - 1u)];
            for (uint32_t m = 0u; m < 8u; m++) octx.wb_t1[r][m + 8u] = octx.wb_t1[r][m];
        }

        octx.w21_b1 = (wb21 ^ wv15) & 2u;
        octx.w26_b6_at1 = ((octx.swb[26 - 23] >> 6) & 1u) << 1;
        octx.w27_b1 = (octx.swb[27 - 23] ^ wv15) & 2u;
        octx.wb28_k1 = octx.swb[28 - 23] + K1;
        octx.w35_b1 = octx.swb[35 - 23] & 2u;
        octx.w37_b1 = (octx.swb[37 - 23] ^ wv15) & 2u;
        octx.w38_b1 = octx.swb[38 - 23] & 2u;
        octx.w43_b1 = (octx.swb[43 - 23] ^ wv15) & 2u;
        octx.w49_b1 = (octx.swb[49 - 23] ^ wv15) & 2u;
        return {1u, rng, setup_steps};
    }
    return {0u, rng, setup_steps};
}

typedef struct {
    uint32_t hit;
    uint32_t steps;
} stage_ret_t;

template <int HAS_T1>
static stage_ret_t verify_dual_tail(
    const dvstar_cfg_t &cfg,
    const uint32_t t1_sub_T[80][1 << SHA0_MAX_T1],
    uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e,
    uint32_t w12, uint32_t w13, uint32_t w14, uint32_t w15,
    uint32_t m1,
    dvstar_search_out_t &out) {
    uint32_t wr[16];
    for (int i = 0; i < 12; i++) {
        uint32_t wi = cfg.m16_base[i];
        if constexpr (HAS_T1) wi ^= t1_sub_T[i][m1];
        wr[i] = wi;
    }
    wr[12] = w12 ^ (HAS_T1 ? t1_sub_T[12][m1] : 0u);
    wr[13] = w13 ^ (HAS_T1 ? t1_sub_T[13][m1] : 0u);
    wr[14] = w14 ^ (HAS_T1 ? t1_sub_T[14][m1] : 0u);
    wr[15] = w15 ^ (HAS_T1 ? t1_sub_T[15][m1] : 0u);

    for (int t = 16; t < 52; t++) {
        wr[t & 15] = wr[(t - 3) & 15] ^ wr[(t - 8) & 15] ^ wr[(t - 14) & 15] ^ wr[(t - 16) & 15];
    }
    uint32_t st = 36u;

    uint32_t ap = a ^ g_want_da[52];
    uint32_t bp = b ^ g_want_da[51];
    uint32_t cp = c ^ rol32(g_want_da[50], 30);
    uint32_t dp = d ^ rol32(g_want_da[49], 30);
    uint32_t ep = e ^ rol32(g_want_da[48], 30);

    for (int t = 52; t < 80; t++) {
        uint32_t wt = wr[(t - 3) & 15] ^ wr[(t - 8) & 15] ^ wr[(t - 14) & 15] ^ wr[(t - 16) & 15];
        wr[t & 15] = wt;
        uint32_t kt = sha0_k(t);
        uint32_t na = rol32(a, 5) + sha0_f_s(t, b, c, d) + e + wt + kt;
        uint32_t nap = rol32(ap, 5) + sha0_f_s(t, bp, cp, dp) + ep + (wt ^ DVSTAR_DW80_HOST[t]) + kt;
        st += 2u;
        if ((na ^ nap) != g_want_da[t + 1]) {
            return {0u, st};
        }
        e = d; d = c; c = rol32(b, 30); b = a; a = na;
        ep = dp; dp = cp; cp = rol32(bp, 30); bp = ap; ap = nap;
    }
    uint32_t h0[5] = {cfg.cv[0] + a, cfg.cv[1] + b, cfg.cv[2] + c, cfg.cv[3] + d, cfg.cv[4] + e};
    uint32_t h1[5] = {cfg.cvp[0] + ap, cfg.cvp[1] + bp, cfg.cvp[2] + cp, cfg.cvp[3] + dp, cfg.cvp[4] + ep};
    if (cfg.block == 1) {
        for (int i = 0; i < 5; i++)
            if ((h1[i] - h0[i]) != DVSTAR_DCV_OUT_HOST[i]) return {0u, st};
    } else {
        for (int i = 0; i < 5; i++)
            if (h1[i] != h0[i]) return {0u, st};
    }
    if (out.found.exchange(1, std::memory_order_acq_rel) == 0) {
        for (int i = 0; i < 12; i++) {
            uint32_t wi = cfg.m16_base[i];
            if constexpr (HAS_T1) wi ^= t1_sub_T[i][m1];
            out.m16[i] = wi;
        }
        out.m16[12] = w12 ^ (HAS_T1 ? t1_sub_T[12][m1] : 0u);
        out.m16[13] = w13 ^ (HAS_T1 ? t1_sub_T[13][m1] : 0u);
        out.m16[14] = w14 ^ (HAS_T1 ? t1_sub_T[14][m1] : 0u);
        out.m16[15] = w15 ^ (HAS_T1 ? t1_sub_T[15][m1] : 0u);
    }
    out.stop.store(1, std::memory_order_release);
    return {1u, st};
}

/* ============================================================================
 * Stage C tail (t=36..51 + verify_dual_tail t=52..79)
 * ============================================================================ */
template <int HAS_T1>
static __attribute__((noinline)) stage_ret_t eval_stage_c_tail(
    const dvstar_cfg_t &cfg,
    const uint32_t t1_sub_T[80][1 << SHA0_MAX_T1],
    const outer_ctx_t &octx,
    uint32_t w15, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e,
    uint32_t m1, dvstar_search_out_t &out) {
    uint32_t st = 0u;
    const uint32_t mi = HAS_T1 ? m1 : 0u;

    {
        uint32_t nv = rol32(a, 5) + f_xor_s(b, c, d) + e + (octx.wb_t1[36 - 19][mi] ^ w15) + K1;
        st += 1u;
        e = d; d = c; c = rol32(b, 30); b = a; a = nv;
    }
    {
        uint32_t fval = f_xor_s(b, c, d);
        if (!((fval ^ octx.w37_b1) & 2u)) return {0u, st};
        uint32_t nv = rol32(a, 5) + fval + e + (octx.wb_t1[37 - 19][mi] ^ w15) + K1;
        st += 1u;
        e = d; d = c; c = rol32(b, 30); b = a; a = nv;
    }
    {
        if (!((a ^ b) & 8u)) return {0u, st};
        uint32_t nv = rol32(a, 5) + f_xor_s(b, c, d) + e + octx.wb_t1[38 - 19][mi];
        st += 1u;
        if ((nv ^ octx.w38_b1) & 2u) return {0u, st};
        e = d; d = c; c = rol32(b, 30); b = a; a = nv;
    }
    {
        uint32_t nv = rol32(a, 5) + f_xor_s(b, c, d) + e + octx.wb_t1[39 - 19][mi];
        st += 1u;
        if (!(((nv >> 31) ^ ((b >> 1) & 1u)) & 1u)) return {0u, st};
        e = d; d = c; c = rol32(b, 30); b = a; a = nv;
    }
    for (int t = 40; t <= 51; t++) {
        if (t == 43 || t == 49) {
            if (!((a ^ b) & 8u)) return {0u, st};
        }
        uint32_t fval = f_maj_s(b, c, d);
        uint32_t nv = W15_DEP(t)
            ? (rol32(a, 5) + fval + e + (octx.wb_t1[t - 19][mi] ^ w15) + K2)
            : (rol32(a, 5) + fval + e + octx.wb_t1[t - 19][mi]);
        st += 1u;
        if (t == 40 || t == 45 || t == 51) {
            if (!(((nv >> 31) ^ ((a >> 1) & 1u)) & 1u)) return {0u, st};
        } else if (t == 43) {
            if ((nv ^ octx.w43_b1) & 2u) return {0u, st};
        } else if (t == 49) {
            if ((nv ^ octx.w49_b1) & 2u) return {0u, st};
        } else if (t == 44 || t == 50) {
            if (!(((nv >> 31) ^ ((b >> 1) & 1u)) & 1u)) return {0u, st};
        }
        e = d; d = c; c = rol32(b, 30); b = a; a = nv;
    }
    stage_ret_t tr = verify_dual_tail<HAS_T1>(
        cfg, t1_sub_T, a, b, c, d, e,
        octx.su[5], octx.su[12], octx.su[13], w15, mi, out);
    return {tr.hit, st + tr.steps};
}

/* ============================================================================
 * Scalar remainder flusher (0..SIMD_W-1 leftover items once per outer seed)
 * ============================================================================ */
template <int HAS_T1>
static int eval_from_t27_scalar(
    const dvstar_cfg_t &cfg, const uint32_t t1_sub_T[80][1 << SHA0_MAX_T1],
    const outer_ctx_t &octx,
    uint32_t w15, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t m1,
    dvstar_search_out_t &out,
    uint64_t &loc_r29, uint64_t &loc_steps) {
    const uint32_t mi = HAS_T1 ? m1 : 0u;
    loc_r29 += 1ULL;
    loc_steps += 9ULL;

    uint32_t nv = rol32(a, 5) + f_xor_s(b, c, d) + e + (octx.wb_t1[27 - 19][mi] ^ w15) + K1;
    e = d; d = c; c = rol32(b, 30); b = a; a = nv;
    nv = rol32(a, 5) + f_xor_s(b, c, d) + e + octx.wb28_k1;
    e = d; d = c; c = rol32(b, 30); b = a; a = nv;
    for (int t = 29; t <= 35; t++) {
        nv = W15_DEP(t)
            ? (rol32(a, 5) + f_xor_s(b, c, d) + e + (octx.wb_t1[t - 19][mi] ^ w15) + K1)
            : (rol32(a, 5) + f_xor_s(b, c, d) + e + octx.wb_t1[t - 19][mi]);
        e = d; d = c; c = rol32(b, 30); b = a; a = nv;
    }
    if (((a ^ octx.w35_b1) & 2u) != 0u) return 0;
    stage_ret_t tr = eval_stage_c_tail<HAS_T1>(
        cfg, t1_sub_T, octx, w15, a, b, c, d, e, mi, out);
    loc_steps += tr.steps;
    return (int)tr.hit;
}

template <int HAS_T1>
static int eval_from_t26_scalar(
    const dvstar_cfg_t &cfg, const uint32_t t1_sub_T[80][1 << SHA0_MAX_T1],
    const outer_ctx_t &octx,
    uint32_t w15, uint32_t a26, uint32_t a25, uint32_t a24, uint32_t a23_r30, uint32_t a22_r30, uint32_t m1,
    dvstar_search_out_t &out,
    uint64_t &loc_r29, uint64_t &loc_steps) {
    const uint32_t mi = HAS_T1 ? m1 : 0u;
    uint32_t a24_r30 = rol32(a24, 30);
    uint32_t a27 = rol32(a26, 5) + f_xor_s(a25, a24_r30, a23_r30) + a22_r30 + octx.wb_t1[26 - 19][mi];
    loc_steps += 1ULL;
    uint32_t a25_r30 = rol32(a25, 30);
    uint32_t fv27 = f_xor_s(a26, a25_r30, a24_r30);
    if (!((fv27 ^ octx.w27_b1) & 2u)) return 0;
    return eval_from_t27_scalar<HAS_T1>(
        cfg, t1_sub_T, octx, w15, a27, a26, a25_r30, a24_r30, a23_r30, mi,
        out, loc_r29, loc_steps);
}

template <int HAS_T1>
static int eval_from_t24_scalar(
    const dvstar_cfg_t &cfg, const uint32_t t1_sub_T[80][1 << SHA0_MAX_T1],
    const outer_ctx_t &octx,
    uint32_t w15, uint32_t a24, uint32_t a23, uint32_t a22, uint32_t a21_r30, uint32_t a20_r30, uint32_t m1,
    dvstar_search_out_t &out,
    uint64_t &loc_r29, uint64_t &loc_steps) {
    const uint32_t mi = HAS_T1 ? m1 : 0u;
    uint32_t a22_r30 = rol32(a22, 30);
    uint32_t a25 = rol32(a24, 5) + f_xor_s(a23, a22_r30, a21_r30) + a20_r30 + (octx.wb_t1[24 - 19][mi] ^ w15) + K1;
    uint32_t a23_r30 = rol32(a23, 30);
    uint32_t fv25 = f_xor_s(a24, a23_r30, a22_r30);
    uint32_t a26 = rol32(a25, 5) + fv25 + a21_r30 + octx.wb_t1[25 - 19][mi];
    loc_steps += 2ULL;
    if (!((fv25 ^ octx.w26_b6_at1) & 2u)) return 0;
    if ((a26 ^ fv25) & 2u) return 0;
    return eval_from_t26_scalar<HAS_T1>(
        cfg, t1_sub_T, octx, w15, a26, a25, a24, a23_r30, a22_r30, mi,
        out, loc_r29, loc_steps);
}

template <int HAS_T1>
static int eval_from_t22_scalar(
    const dvstar_cfg_t &cfg, const uint32_t t1_sub_T[80][1 << SHA0_MAX_T1],
    const outer_ctx_t &octx,
    uint32_t w15, uint32_t a22, uint32_t a21, uint32_t a20, uint32_t a19_r30, uint32_t a18_r30, uint32_t m1,
    dvstar_search_out_t &out,
    uint64_t &loc_r29, uint64_t &loc_steps) {
    const uint32_t mi = HAS_T1 ? m1 : 0u;
    uint32_t a20_r30 = rol32(a20, 30);
    uint32_t a21_r30 = rol32(a21, 30);
    uint32_t a23 = rol32(a22, 5) + f_xor_s(a21, a20_r30, a19_r30) + a18_r30 + octx.wb_t1[22 - 19][mi];
    uint32_t fv23 = f_xor_s(a22, a21_r30, a20_r30);
    uint32_t a24 = rol32(a23, 5) + fv23 + a19_r30 + (octx.wb_t1[23 - 19][mi] ^ w15) + K1;
    loc_steps += 2ULL;
    if ((a24 ^ fv23) & 2u) return 0;
    return eval_from_t24_scalar<HAS_T1>(
        cfg, t1_sub_T, octx, w15, a24, a23, a22, a21_r30, a20_r30, mi,
        out, loc_r29, loc_steps);
}

/* ============================================================================
 * Decoupled Zero-Spill SIMD Pipeline Stage Functions
 * Each stage runs a tight, aligned, branchless loop over an L1-resident batch.
 * ============================================================================ */
/* --progress: emit PROGRESS lines on stdout (JSON after the prefix) for the driver's live display. */
static int g_progress = 0;

struct alignas(64) StageA1Buf {
    alignas(64) uint32_t w15[256];
    alignas(64) uint32_t a18[256];
    alignas(64) uint32_t a19[256];
    alignas(64) uint32_t a20b[256];
    alignas(64) uint32_t a21b[256];
    alignas(64) uint32_t a22b[256];
    alignas(64) uint32_t a19x18[256];   /* a19_r30 ^ a18_r30 (lets Stage A2 broadcast from memory) */
};

template <bool HAS_T1>
static __attribute__((noinline)) void stage_a1_batch(
    const dvstar_cfg_t &cfg, const outer_ctx_t &octx,
    vec_t &vrng0, vec_t &vrng1, uint32_t n_trials, StageA1Buf & __restrict__ a1) {
    const vec_t vx15 = v_set1(octx.su[0]);
    const vec_t vx15_and7 = v_set1(octx.su[0] & 7u);
    const vec_t vc16 = v_set1(octx.su[1]);
    const vec_t vc16_and7 = v_set1(octx.su[1] & 7u);
    const vec_t vc17_base = v_set1(octx.su[2]);
    const vec_t vc17_and3 = v_set1(octx.su[2] & 3u);
    const uint32_t flags = octx.su[3];
    const vec_t vf_b0_shl3 = v_set1((flags & 1u) << 3);
    const vec_t vf_b1_shl3 = v_set1(((flags >> 1) & 1u) << 3);
    const vec_t vf_b2 = v_set1((flags >> 2) & 1u);
    const vec_t vwb18 = v_set1(octx.su[4]);
    const vec_t va14_r30 = v_set1(octx.su[10]);
    const vec_t va15_r30 = v_set1(octx.su[11]);
    const vec_t va14_k0 = v_set1(octx.su[10] + K0);
    const vec_t vc20_add = v_set1(HAS_T1 ? (octx.su[11] + K0) : octx.su[6]);
    const vec_t vc21_add = v_set1(HAS_T1 ? K1 : octx.su[7]);
    const vec_t vK1 = v_set1(K1);
    const vec_t vwv15 = v_set1(cfg.w_val[3]);
    const vec_t v0x35 = v_set1(0x35u);
    const vec_t v7 = v_set1(7u);
    const vec_t v8 = v_set1(8u);
    const vec_t v1 = v_set1(1u);
    const vec_t v3 = v_set1(3u);
    const vec_t v0x7f = v_set1(0x7fu);
    const vec_t v0x3f7fff80 = v_set1(0x3f7fff80u);

    vec_t rng0 = vrng0;
    uint32_t i = 0u;
#if defined(SHA0_SIMD_NEON) || defined(SHA0_SIMD_AVX512)
    /* 2x-stream interleaved Stage A1 (2x4 = 8 lanes/iter on NEON) hides 2-cycle SIMD ALU latency within 32 regs. */
    vec_t rng1 = vrng1;
    for (; i + 2u * SIMD_W <= n_trials; i += 2u * SIMD_W) {
        vec_t r0 = v_xorshift32(rng0);
        vec_t r1 = v_xorshift32(rng1);
        vec_t wlo0 = v_or(v_and(r0, v0x35), vwv15);
        vec_t wlo1 = v_or(v_and(r1, v0x35), vwv15);
        vec_t c3_0 = v_and(v_add(vx15_and7, v_and(wlo0, v7)), v8);
        vec_t c3_1 = v_and(v_add(vx15_and7, v_and(wlo1, v7)), v8);
        wlo0 = v_or(wlo0, v_xor(vf_b0_shl3, c3_0));
        wlo1 = v_or(wlo1, v_xor(vf_b0_shl3, c3_1));
        vec_t a16_lo7_0 = v_and(v_add(vx15, wlo0), v0x7f);
        vec_t a16_lo7_1 = v_and(v_add(vx15, wlo1), v0x7f);

        vec_t a16_0 = v_or(a16_lo7_0, v_and(r0, v0x3f7fff80));
        vec_t a16_1 = v_or(a16_lo7_1, v_and(r1, v0x3f7fff80));
        vec_t lo3_0 = v_add(v_shr<27>(a16_0), vc16_and7);
        vec_t lo3_1 = v_add(v_shr<27>(a16_1), vc16_and7);
        a16_0 = v_or(a16_0, v_shl<27>(v_xor(vf_b1_shl3, v_and(lo3_0, v8))));
        a16_1 = v_or(a16_1, v_shl<27>(v_xor(vf_b1_shl3, v_and(lo3_1, v8))));

        vec_t a17_0 = v_add(v_rol<5>(a16_0), vc16);
        vec_t a17_1 = v_add(v_rol<5>(a16_1), vc16);

        vec_t t17_0 = v_add(v_and(v_f_if(a16_lo7_0, va15_r30, va14_r30), v3), vc17_and3);
        vec_t t17_1 = v_add(v_and(v_f_if(a16_lo7_1, va15_r30, va14_r30), v3), vc17_and3);
        vec_t s27_0 = v_shr<27>(a17_0);
        vec_t s27_1 = v_shr<27>(a17_1);
        vec_t wb28_0 = v_xor(v_xor(vf_b2, v_and(v_shr<1>(t17_0), v1)), v_and(v_and(s27_0, t17_0), v1));
        vec_t wb28_1 = v_xor(v_xor(vf_b2, v_and(v_shr<1>(t17_1), v1)), v_and(v_and(s27_1, t17_1), v1));
        vec_t fl23_0 = v_and(v_xor(v_shr<1>(s27_0), wb28_0), v1);
        vec_t fl23_1 = v_and(v_xor(v_shr<1>(s27_1), wb28_1), v1);
        a16_0 = v_xor(a16_0, v_shl<23>(fl23_0));
        a16_1 = v_xor(a16_1, v_shl<23>(fl23_1));
        a17_0 = v_add(a17_0, v_shl<28>(fl23_0));
        a17_1 = v_add(a17_1, v_shl<28>(fl23_1));

        vec_t w15_0 = v_sub(a16_0, vx15);
        vec_t w15_1 = v_sub(a16_1, vx15);
        vec_t a18_0 = v_add(v_add(v_rol<5>(a17_0), v_f_if(a16_0, va15_r30, va14_r30)), vc17_base);
        vec_t a18_1 = v_add(v_add(v_rol<5>(a17_1), v_f_if(a16_1, va15_r30, va14_r30)), vc17_base);
        vec_t a16r_0 = v_rol<30>(a16_0);
        vec_t a16r_1 = v_rol<30>(a16_1);
        vec_t a17r_0 = v_rol<30>(a17_0);
        vec_t a17r_1 = v_rol<30>(a17_1);
        vec_t a19_0 = v_add(v_add(v_rol<5>(a18_0), v_f_if(a17_0, a16r_0, va15_r30)), v_add(va14_k0, v_xor(vwb18, w15_0)));
        vec_t a19_1 = v_add(v_add(v_rol<5>(a18_1), v_f_if(a17_1, a16r_1, va15_r30)), v_add(va14_k0, v_xor(vwb18, w15_1)));
        vec_t a18r_0 = v_rol<30>(a18_0);
        vec_t a18r_1 = v_rol<30>(a18_1);
        vec_t a19r_0 = v_rol<30>(a19_0);
        vec_t a19r_1 = v_rol<30>(a19_1);

        vec_t a20b_0 = v_add(v_add(v_rol<5>(a19_0), v_f_if(a18_0, a17r_0, a16r_0)), vc20_add);
        vec_t a20b_1 = v_add(v_add(v_rol<5>(a19_1), v_f_if(a18_1, a17r_1, a16r_1)), vc20_add);
        vec_t a21b_0 = v_add(v_add(v_f_xor(a19_0, a18r_0, a17r_0), a16r_0), vc21_add);
        vec_t a21b_1 = v_add(v_add(v_f_xor(a19_1, a18r_1, a17r_1), a16r_1), vc21_add);
        vec_t a22b_0 = v_add(a17r_0, vK1);
        vec_t a22b_1 = v_add(a17r_1, vK1);

        const uint32_t j = i + SIMD_W;
        v_store(a1.w15 + i, w15_0);               v_store(a1.w15 + j, w15_1);
        v_store(a1.a18 + i, a18r_0);              v_store(a1.a18 + j, a18r_1);
        v_store(a1.a19 + i, a19r_0);              v_store(a1.a19 + j, a19r_1);
        v_store(a1.a20b + i, a20b_0);             v_store(a1.a20b + j, a20b_1);
        v_store(a1.a21b + i, a21b_0);             v_store(a1.a21b + j, a21b_1);
        v_store(a1.a22b + i, a22b_0);             v_store(a1.a22b + j, a22b_1);
        v_store(a1.a19x18 + i, v_xor(a19r_0, a18r_0));
        v_store(a1.a19x18 + j, v_xor(a19r_1, a18r_1));
    }
    vrng1 = rng1;
#else
    (void)vrng1;
#endif
    for (; i < n_trials; i += SIMD_W) {
        vec_t r = v_xorshift32(rng0);
        vec_t wlo = v_or(v_and(r, v0x35), vwv15);
        vec_t c3_bit3 = v_and(v_add(vx15_and7, v_and(wlo, v7)), v8);
        wlo = v_or(wlo, v_xor(vf_b0_shl3, c3_bit3));
        vec_t a16_lo7 = v_and(v_add(vx15, wlo), v0x7f);

        vec_t a16 = v_or(a16_lo7, v_and(r, v0x3f7fff80));
        vec_t lo3 = v_add(v_shr<27>(a16), vc16_and7);
        vec_t want30_bit30 = v_shl<27>(v_xor(vf_b1_shl3, v_and(lo3, v8)));
        a16 = v_or(a16, want30_bit30);

        vec_t a17 = v_add(v_rol<5>(a16), vc16);

        vec_t t17_lo2 = v_add(v_and(v_f_if(a16_lo7, va15_r30, va14_r30), v3), vc17_and3);
        vec_t a17_s27 = v_shr<27>(a17);
        vec_t want_a17_b28 = v_xor(v_xor(vf_b2, v_and(v_shr<1>(t17_lo2), v1)),
                                   v_and(v_and(a17_s27, t17_lo2), v1));
        vec_t flip23 = v_and(v_xor(v_shr<1>(a17_s27), want_a17_b28), v1);
        a16 = v_xor(a16, v_shl<23>(flip23));
        a17 = v_add(a17, v_shl<28>(flip23));

        vec_t w15 = v_sub(a16, vx15);
        vec_t a18 = v_add(v_add(v_rol<5>(a17), v_f_if(a16, va15_r30, va14_r30)), vc17_base);
        vec_t a16_r30 = v_rol<30>(a16);
        vec_t a17_r30 = v_rol<30>(a17);
        vec_t a19 = v_add(v_add(v_rol<5>(a18), v_f_if(a17, a16_r30, va15_r30)),
                          v_add(va14_k0, v_xor(vwb18, w15)));
        vec_t a18_r30 = v_rol<30>(a18);
        vec_t a19_r30 = v_rol<30>(a19);

        vec_t a20_base = v_add(v_add(v_rol<5>(a19), v_f_if(a18, a17_r30, a16_r30)), vc20_add);
        vec_t a21_base = v_add(v_add(v_f_xor(a19, a18_r30, a17_r30), a16_r30), vc21_add);
        vec_t a22_base = v_add(a17_r30, vK1);

        v_store(a1.w15 + i, w15);
        v_store(a1.a18 + i, a18_r30);
        v_store(a1.a19 + i, a19_r30);
        v_store(a1.a20b + i, a20_base);
        v_store(a1.a21b + i, a21_base);
        v_store(a1.a22b + i, a22_base);
        v_store(a1.a19x18 + i, v_xor(a19_r30, a18_r30));
    }
    vrng0 = rng0;
}

/* Fused Stage A2: t=19..21 (pg_mask & m22 combined -> eliminates bufA, rem_pg, and w21 permute!) */
template <int T1_MODE>
static __attribute__((noinline)) void stage_a2_fused(
    const dvstar_cfg_t &cfg, const outer_ctx_t &octx,
    const StageA1Buf & __restrict__ a1, uint32_t n_trials, BatchBuf & __restrict__ dst) {
    constexpr bool HAS_T1 = (T1_MODE != 0);
    const vec_t vfpack  = v_set1(octx.su[3]);
    const vec_t vw21_b1 = v_set1(octx.w21_b1);
    const vec_t v8 = v_set1(8u);
    const vec_t v2 = v_set1(2u);
    uint32_t n = dst.cnt;

    if constexpr (T1_MODE == 2 && (SIMD_W == 4u || SIMD_W == 8u || SIMD_W == 16u)) {
        (void)cfg;
#if defined(SHA0_SIMD_AVX512)
        alignas(64) static constexpr uint32_t M1_07_07[16] = {
            0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,7
        };
        const vec_t vm1_07_07 = v_load(M1_07_07);
        const vec_t vw19_sub  = v_load(octx.wb_t1[0]);
        const vec_t vw20_sub  = v_load(octx.wb_t1[1]);
        const vec_t vw21_sub  = v_load(octx.wb_t1[2]);
        for (uint32_t k = 0u; k < n_trials; k += 2u) {
            vec_t vw15    = v_pair_bcast8(a1.w15[k], a1.w15[k + 1u]);
            vec_t va20    = v_add(v_pair_bcast8(a1.a20b[k], a1.a20b[k + 1u]), vw19_sub);
            vec_t va21    = v_add(v_add(v_rol<5>(va20), v_pair_bcast8(a1.a21b[k], a1.a21b[k + 1u])), vw20_sub);
            vec_t va19x18 = v_pair_bcast8(a1.a19[k] ^ a1.a18[k], a1.a19[k + 1u] ^ a1.a18[k + 1u]);
            vec_t va22    = v_add(v_add(v_rol<5>(va21), v_xor(va20, va19x18)),
                                  v_add(v_pair_bcast8(a1.a22b[k], a1.a22b[k + 1u]), v_xor(vw21_sub, vw15)));
            uint32_t mask = v_mask_test_zero(v_f_xor(va21, va20, vfpack), v8)
                          & v_mask_test_zero(v_xor(va22, vw21_b1), v2);
            b_push<true>(dst, n, mask,
                         vw15, va22, va21, va20,
                         v_pair_bcast8(a1.a19[k], a1.a19[k + 1u]),
                         v_pair_bcast8(a1.a18[k], a1.a18[k + 1u]),
                         vm1_07_07);
        }
#elif defined(SHA0_SIMD_AVX2)
        const vec_t vw19_sub = v_load(octx.wb_t1[0]);
        const vec_t vw20_sub = v_load(octx.wb_t1[1]);
        const vec_t vw21_sub = v_load(octx.wb_t1[2]);
        (void)v8; (void)v2;
        /* All per-trial scalars are broadcast straight from memory (1 load uop each) instead of
         * GPR->xmm->ymm (2 shuffle uops each), and the two bit conditions (bit 3 of
         * a21^a20^fpack, bit 1 of a22^w21) are moved to the sign bit and OR-ed so one movemask
         * yields the failing lanes without a compare. Fewer uops per trial; the filtering is
         * unchanged (same steps per reach-29). */
        for (uint32_t k = 0u; k < n_trials; k++) {
            const vec_t vw15     = v_bcast_mem(&a1.w15[k]);
            const vec_t va20     = v_add(v_bcast_mem(&a1.a20b[k]), vw19_sub);
            const vec_t va21     = v_add(v_add(v_rol<5>(va20), v_bcast_mem(&a1.a21b[k])), vw20_sub);
            const vec_t va22     = v_add(v_add(v_rol<5>(va21), v_xor(va20, v_bcast_mem(&a1.a19x18[k]))),
                                         v_add(v_bcast_mem(&a1.a22b[k]), v_xor(vw21_sub, vw15)));
            const vec_t vbad     = v_or(v_shl<28>(v_xor(v_xor(va21, va20), vfpack)),
                                        v_shl<30>(v_xor(va22, vw21_b1)));
            const uint32_t mask  = 0xffu ^ (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(vbad));
            __m256i p = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)g_compact8.perm[mask]));
            _mm256_storeu_si256((__m256i *)(dst.f0 + n), vw15);
            _mm256_storeu_si256((__m256i *)(dst.f1 + n), _mm256_permutevar8x32_epi32(va22, p));
            _mm256_storeu_si256((__m256i *)(dst.f2 + n), _mm256_permutevar8x32_epi32(va21, p));
            _mm256_storeu_si256((__m256i *)(dst.f3 + n), _mm256_permutevar8x32_epi32(va20, p));
            _mm256_storeu_si256((__m256i *)(dst.f4 + n), v_bcast_mem(&a1.a19[k]));
            _mm256_storeu_si256((__m256i *)(dst.f5 + n), v_bcast_mem(&a1.a18[k]));
            _mm256_storeu_si256((__m256i *)(dst.m1 + n), p);
            n += (uint32_t)g_compact8.pop[mask];
        }
#elif defined(SHA0_SIMD_NEON)
        static constexpr uint32_t kM1EncLo[4] = {0x03020100u, 0x07060504u, 0x0b0a0908u, 0x0f0e0d0cu};
        static constexpr uint32_t kM1EncHi[4] = {0x13121110u, 0x17161514u, 0x1b1a1918u, 0x1f1e1d1cu};
        const uint8x16_t vm1_lo = vreinterpretq_u8_u32(vld1q_u32(kM1EncLo));
        const uint8x16_t vm1_hi = vreinterpretq_u8_u32(vld1q_u32(kM1EncHi));
        const vec_t vw19_0 = vld1q_u32(octx.wb_t1[0]),     vw19_1 = vld1q_u32(octx.wb_t1[0] + 4);
        const vec_t vw20_0 = vld1q_u32(octx.wb_t1[1]),     vw20_1 = vld1q_u32(octx.wb_t1[1] + 4);
        const vec_t vw21_0 = vld1q_u32(octx.wb_t1[2]),     vw21_1 = vld1q_u32(octx.wb_t1[2] + 4);
        const vec_t vzero  = vdupq_n_u32(0u);
        for (uint32_t k = 0u; k < n_trials; k++) {
            const vec_t vw15    = vdupq_n_u32(a1.w15[k]);
            const vec_t va20b   = vdupq_n_u32(a1.a20b[k]);
            const vec_t va21b   = vdupq_n_u32(a1.a21b[k]);
            const vec_t va22b   = vdupq_n_u32(a1.a22b[k]);
            const vec_t va19    = vdupq_n_u32(a1.a19[k]);
            const vec_t va18    = vdupq_n_u32(a1.a18[k]);
            const vec_t va19x18 = vdupq_n_u32(a1.a19x18[k]);

            /* Interleave Half 0 (subsets 0..3) and Half 1 (subsets 4..7) across NEON pipes */
            vec_t va20_0 = vaddq_u32(va20b, vw19_0);
            vec_t va20_1 = vaddq_u32(va20b, vw19_1);
            vec_t va21_0 = vaddq_u32(vaddq_u32(v_rol<5>(va20_0), va21b), vw20_0);
            vec_t va21_1 = vaddq_u32(vaddq_u32(v_rol<5>(va20_1), va21b), vw20_1);
            vec_t va22_0 = vaddq_u32(vaddq_u32(v_rol<5>(va21_0), veorq_u32(va20_0, va19x18)),
                                     vaddq_u32(va22b, veorq_u32(vw21_0, vw15)));
            vec_t va22_1 = vaddq_u32(vaddq_u32(v_rol<5>(va21_1), veorq_u32(va20_1, va19x18)),
                                     vaddq_u32(va22b, veorq_u32(vw21_1, vw15)));
            vec_t chk0   = vorrq_u32(vandq_u32(v_f_xor(va21_0, va20_0, vfpack), v8),
                                     vandq_u32(veorq_u32(va22_0, vw21_b1), v2));
            vec_t chk1   = vorrq_u32(vandq_u32(v_f_xor(va21_1, va20_1, vfpack), v8),
                                     vandq_u32(veorq_u32(va22_1, vw21_b1), v2));
            uint32_t m0  = v_neon_mask4(vceqq_u32(chk0, vzero));
            uint32_t m1  = v_neon_mask4(vceqq_u32(chk1, vzero));
            uint8x16_t p0 = vld1q_u8(g_compact4.perm[m0]);
            uint8x16_t p1 = vld1q_u8(g_compact4.perm[m1]);

            vst1q_u32(dst.f0 + n, vw15);
            vst1q_u32(dst.f1 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va22_0), p0)));
            vst1q_u32(dst.f2 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va21_0), p0)));
            vst1q_u32(dst.f3 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va20_0), p0)));
            vst1q_u32(dst.f4 + n, va19);
            vst1q_u32(dst.f5 + n, va18);
            vst1q_u32(dst.m1 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vm1_lo, p0)));
            n += (uint32_t)g_compact4.pop[m0];

            vst1q_u32(dst.f0 + n, vw15);
            vst1q_u32(dst.f1 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va22_1), p1)));
            vst1q_u32(dst.f2 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va21_1), p1)));
            vst1q_u32(dst.f3 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va20_1), p1)));
            vst1q_u32(dst.f4 + n, va19);
            vst1q_u32(dst.f5 + n, va18);
            vst1q_u32(dst.m1 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vm1_hi, p1)));
            n += (uint32_t)g_compact4.pop[m1];
        }
#endif
    } else if constexpr (T1_MODE == 1 && (SIMD_W == 4u || SIMD_W == 8u || SIMD_W == 16u)) {
        if (cfg.n_t1_sub == 4u) {
#if defined(SHA0_SIMD_AVX512)
            alignas(64) static constexpr uint32_t M1_03x4[16] = {
                0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3
            };
            const vec_t vm1_03x4 = v_load(M1_03x4);
            const vec_t vw19_sub = v_load(octx.wb_t1[0]);
            const vec_t vw20_sub = v_load(octx.wb_t1[1]);
            const vec_t vw21_sub = v_load(octx.wb_t1[2]);
            for (uint32_t k = 0u; k < n_trials; k += 4u) {
                vec_t vw15    = v_quad_bcast4(a1.w15[k], a1.w15[k+1], a1.w15[k+2], a1.w15[k+3]);
                vec_t va20    = v_add(v_quad_bcast4(a1.a20b[k], a1.a20b[k+1], a1.a20b[k+2], a1.a20b[k+3]), vw19_sub);
                vec_t va21    = v_add(v_add(v_rol<5>(va20), v_quad_bcast4(a1.a21b[k], a1.a21b[k+1], a1.a21b[k+2], a1.a21b[k+3])), vw20_sub);
                vec_t va19x18 = v_quad_bcast4(a1.a19[k]^a1.a18[k], a1.a19[k+1]^a1.a18[k+1],
                                              a1.a19[k+2]^a1.a18[k+2], a1.a19[k+3]^a1.a18[k+3]);
                vec_t va22    = v_add(v_add(v_rol<5>(va21), v_xor(va20, va19x18)),
                                      v_add(v_quad_bcast4(a1.a22b[k], a1.a22b[k+1], a1.a22b[k+2], a1.a22b[k+3]),
                                            v_xor(vw21_sub, vw15)));
                uint32_t mask = v_mask_test_zero(v_f_xor(va21, va20, vfpack), v8)
                              & v_mask_test_zero(v_xor(va22, vw21_b1), v2);
                b_push<true>(dst, n, mask,
                             vw15, va22, va21, va20,
                             v_quad_bcast4(a1.a19[k], a1.a19[k+1], a1.a19[k+2], a1.a19[k+3]),
                             v_quad_bcast4(a1.a18[k], a1.a18[k+1], a1.a18[k+2], a1.a18[k+3]),
                             vm1_03x4);
            }
#elif defined(SHA0_SIMD_AVX2)
            alignas(64) static constexpr uint32_t M1_03x2[8] = {0,1,2,3, 0,1,2,3};
            const vec_t vm1_03x2 = v_load(M1_03x2);
            const vec_t vw19_sub = v_load(octx.wb_t1[0]);
            const vec_t vw20_sub = v_load(octx.wb_t1[1]);
            const vec_t vw21_sub = v_load(octx.wb_t1[2]);
            const vec_t vzero    = _mm256_setzero_si256();
            for (uint32_t k = 0u; k < n_trials; k += 2u) {
                vec_t vw15    = v_pair_bcast4(a1.w15[k], a1.w15[k + 1u]);
                vec_t va20    = v_add(v_pair_bcast4(a1.a20b[k], a1.a20b[k + 1u]), vw19_sub);
                vec_t va21    = v_add(v_add(v_rol<5>(va20), v_pair_bcast4(a1.a21b[k], a1.a21b[k + 1u])), vw20_sub);
                vec_t va19x18 = v_pair_bcast4(a1.a19[k] ^ a1.a18[k], a1.a19[k + 1u] ^ a1.a18[k + 1u]);
                vec_t va22    = v_add(v_add(v_rol<5>(va21), v_xor(va20, va19x18)),
                                      v_add(v_pair_bcast4(a1.a22b[k], a1.a22b[k + 1u]), v_xor(vw21_sub, vw15)));
                vec_t chk     = v_or(v_and(v_f_xor(va21, va20, vfpack), v8),
                                     v_and(v_xor(va22, vw21_b1), v2));
                uint32_t mask = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(
                                    _mm256_cmpeq_epi32(chk, vzero)));
                b_push<true>(dst, n, mask,
                             vw15, va22, va21, va20,
                             v_pair_bcast4(a1.a19[k], a1.a19[k + 1u]),
                             v_pair_bcast4(a1.a18[k], a1.a18[k + 1u]),
                             vm1_03x2);
            }
#elif defined(SHA0_SIMD_NEON)
            static constexpr uint32_t kM1EncLo[4] = {0x03020100u, 0x07060504u, 0x0b0a0908u, 0x0f0e0d0cu};
            const uint8x16_t vm1_lo = vreinterpretq_u8_u32(vld1q_u32(kM1EncLo));
            const vec_t vw19_0 = vld1q_u32(octx.wb_t1[0]);
            const vec_t vw20_0 = vld1q_u32(octx.wb_t1[1]);
            const vec_t vw21_0 = vld1q_u32(octx.wb_t1[2]);
            const vec_t v10 = vdupq_n_u32(10u);
            for (uint32_t k = 0u; k < n_trials; k++) {
                const vec_t vw15    = vdupq_n_u32(a1.w15[k]);
                const vec_t va20    = vaddq_u32(vdupq_n_u32(a1.a20b[k]), vw19_0);
                const vec_t va21    = vaddq_u32(vaddq_u32(v_rol<5>(va20), vdupq_n_u32(a1.a21b[k])), vw20_0);
                const vec_t va19x18 = vdupq_n_u32(a1.a19[k] ^ a1.a18[k]);
                const vec_t va22    = vaddq_u32(vaddq_u32(v_rol<5>(va21), veorq_u32(va20, va19x18)),
                                                vaddq_u32(vdupq_n_u32(a1.a22b[k]), veorq_u32(vw21_0, vw15)));
                const vec_t chk     = vorrq_u32(vandq_u32(v_f_xor(va21, va20, vfpack), v8),
                                                vandq_u32(veorq_u32(va22, vw21_b1), v2));
                uint32_t m0 = 0xfu ^ v_neon_mask4(vtstq_u32(chk, v10));
                uint8x16_t p0 = vld1q_u8(g_compact4.perm[m0]);
                vst1q_u32(dst.f0 + n, vw15);
                vst1q_u32(dst.f1 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va22), p0)));
                vst1q_u32(dst.f2 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va21), p0)));
                vst1q_u32(dst.f3 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va20), p0)));
                vst1q_u32(dst.f4 + n, vdupq_n_u32(a1.a19[k]));
                vst1q_u32(dst.f5 + n, vdupq_n_u32(a1.a18[k]));
                vst1q_u32(dst.m1 + n, vreinterpretq_u32_u8(vqtbl1q_u8(vm1_lo, p0)));
                n += (uint32_t)g_compact4.pop[m0];
            }
#endif
        } else {
            const uint32_t n_t1_lim = cfg.n_t1_sub;
            for (uint32_t m1 = 0u; m1 < n_t1_lim; m1++) {
                const vec_t vm1  = v_set1(m1_encode_s(m1));
                const vec_t vw19 = v_set1(octx.wb_t1[0][m1]);
                const vec_t vw20 = v_set1(octx.wb_t1[1][m1]);
                const vec_t vw21 = v_set1(octx.wb_t1[2][m1]);
                for (uint32_t i = 0u; i < n_trials; i += SIMD_W) {
                    vec_t w15 = v_load(a1.w15 + i);
                    vec_t a19 = v_load(a1.a19 + i);
                    vec_t a18 = v_load(a1.a18 + i);
                    vec_t va20 = v_add(v_load(a1.a20b + i), vw19);
                    vec_t va21 = v_add(v_add(v_rol<5>(va20), v_load(a1.a21b + i)), vw20);
                    vec_t va22 = v_add(v_add(v_rol<5>(va21), v_f_xor(va20, a19, a18)),
                                       v_add(v_load(a1.a22b + i), v_xor(vw21, w15)));
                    uint32_t mask = v_mask_test_zero(v_f_xor(va21, va20, vfpack), v8)
                                  & v_mask_test_zero(v_xor(va22, vw21_b1), v2);
                    b_push<true>(dst, n, mask, w15, va22, va21, va20, a19, a18, vm1);
                }
            }
        }
    } else {
        const uint32_t n_t1_lim = (T1_MODE == 0) ? 1u : ((T1_MODE == 2) ? 8u : cfg.n_t1_sub);
        for (uint32_t m1 = 0u; m1 < n_t1_lim; m1++) {
            const vec_t vm1  = v_set1(m1_encode_s(m1));
            const vec_t vw19 = v_set1(octx.wb_t1[0][m1]);
            const vec_t vw20 = v_set1(octx.wb_t1[1][m1]);
            const vec_t vw21 = v_set1(octx.wb_t1[2][m1]);
            for (uint32_t i = 0u; i < n_trials; i += SIMD_W) {
                vec_t w15 = v_load(a1.w15 + i);
                vec_t a19 = v_load(a1.a19 + i);
                vec_t a18 = v_load(a1.a18 + i);
                vec_t va20, va21;
                if constexpr (HAS_T1) {
                    va20 = v_add(v_load(a1.a20b + i), vw19);
                    va21 = v_add(v_add(v_rol<5>(va20), v_load(a1.a21b + i)), vw20);
                } else {
                    (void)vw19; (void)vw20;
                    va20 = v_load(a1.a20b + i);
                    va21 = v_add(v_rol<5>(va20), v_load(a1.a21b + i));
                }
                vec_t va22 = v_add(v_add(v_rol<5>(va21), v_f_xor(va20, a19, a18)),
                                   v_add(v_load(a1.a22b + i), v_xor(vw21, w15)));
                uint32_t mask = v_mask_test_zero(v_f_xor(va21, va20, vfpack), v8)
                              & v_mask_test_zero(v_xor(va22, vw21_b1), v2);
                b_push<HAS_T1>(dst, n, mask, w15, va22, va21, va20, a19, a18, vm1);
            }
        }
    }
    dst.cnt = n;
}

template <bool HAS_T1>
static __attribute__((noinline)) void stage_b1_batch(
    const outer_ctx_t &octx, const BatchBuf & __restrict__ src, uint32_t full_n, BatchBuf & __restrict__ dst) {
    const vec_t vK1 = v_set1(K1);
    const vec_t v2 = v_set1(2u);
#if defined(SHA0_SIMD_NEON)
    const uint8x16x2_t tbl22 = v_neon_load_tbl(octx.wb_t1[22 - 19]);
    const uint8x16x2_t tbl23 = v_neon_load_tbl(octx.wb_t1[23 - 19]);
#else
    const vec_t vw22_row = v_load(octx.wb_t1[22 - 19]);
    const vec_t vw23_row = v_load(octx.wb_t1[23 - 19]);
#endif
    uint32_t n = dst.cnt;
    for (uint32_t i = 0u; i < full_n; i += SIMD_W) {
        vec_t w15 = v_load(src.f0 + i);
        vec_t a22 = v_load(src.f1 + i);
        vec_t a21 = v_load(src.f2 + i);
        vec_t a20 = v_load(src.f3 + i);
        vec_t a19_r30 = v_load(src.f4 + i);
        vec_t a18_r30 = v_load(src.f5 + i);
        vec_t vm1 = HAS_T1 ? v_load(src.m1 + i) : v_set1(0u);

        vec_t a20_r30 = v_rol<30>(a20);
        vec_t a21_r30 = v_rol<30>(a21);
        vec_t w22_k1, w23_m;
        if constexpr (!HAS_T1) {
            w22_k1 = v_set1(octx.wb_t1[22 - 19][0]);
            w23_m = v_set1(octx.wb_t1[23 - 19][0]);
#if defined(SHA0_SIMD_NEON)
            (void)tbl22; (void)tbl23;
#else
            (void)vw22_row; (void)vw23_row;
#endif
        } else {
#if defined(SHA0_SIMD_AVX512)
            w22_k1 = _mm512_permutexvar_epi32(vm1, vw22_row);
            w23_m = _mm512_permutexvar_epi32(vm1, vw23_row);
#elif defined(SHA0_SIMD_AVX2)
            w22_k1 = _mm256_permutevar8x32_epi32(vw22_row, vm1);
            w23_m = _mm256_permutevar8x32_epi32(vw23_row, vm1);
#elif defined(SHA0_SIMD_NEON)
            w22_k1 = v_neon_tbl_lookup(tbl22, vm1);
            w23_m = v_neon_tbl_lookup(tbl23, vm1);
#else
            w22_k1 = octx.wb_t1[22 - 19][vm1];
            w23_m = octx.wb_t1[23 - 19][vm1];
            (void)vw22_row; (void)vw23_row;
#endif
        }
        vec_t a23 = v_add(v_add(v_rol<5>(a22), v_f_xor(a21, a20_r30, a19_r30)), v_add(a18_r30, w22_k1));
        vec_t fv23 = v_f_xor(a22, a21_r30, a20_r30);
        vec_t w23 = v_xor(w23_m, w15);
        vec_t a24 = v_add(v_add(v_add(v_rol<5>(a23), fv23), v_add(a19_r30, w23)), vK1);
        uint32_t m23 = v_mask_test_zero(v_xor(a24, fv23), v2);
        b_push<HAS_T1>(dst, n, m23, w15, a24, a23, a22, a21_r30, a20_r30, vm1);
    }
    dst.cnt = n;
}

/* Fused Stage B2+B3: t=24..25 (eliminates rem_25, 7-vec store/load, and redundant fv25!) */
template <bool HAS_T1>
static __attribute__((noinline)) void stage_b23_fused(
    const outer_ctx_t &octx, const BatchBuf & __restrict__ src, uint32_t full_n, BatchBuf & __restrict__ dst) {
    const vec_t vK1 = v_set1(K1);
    const vec_t vw26_b6_at1_inv = v_set1(octx.w26_b6_at1 ^ 2u);
    const vec_t v2 = v_set1(2u);
#if defined(SHA0_SIMD_NEON)
    const uint8x16x2_t tbl24 = v_neon_load_tbl(octx.wb_t1[24 - 19]);
    const uint8x16x2_t tbl25 = v_neon_load_tbl(octx.wb_t1[25 - 19]);
#else
    const vec_t vw24_row = v_load(octx.wb_t1[24 - 19]);
    const vec_t vw25_row = v_load(octx.wb_t1[25 - 19]);
#endif
    uint32_t n = dst.cnt;
    for (uint32_t i = 0u; i < full_n; i += SIMD_W) {
        vec_t w15 = v_load(src.f0 + i);
        vec_t a24 = v_load(src.f1 + i);
        vec_t a23 = v_load(src.f2 + i);
        vec_t a22 = v_load(src.f3 + i);
        vec_t a21_r30 = v_load(src.f4 + i);
        vec_t a20_r30 = v_load(src.f5 + i);
        vec_t vm1 = HAS_T1 ? v_load(src.m1 + i) : v_set1(0u);

        vec_t a22_r30 = v_rol<30>(a22);
        vec_t w24_m, w25_k1;
        if constexpr (!HAS_T1) {
            w24_m = v_set1(octx.wb_t1[24 - 19][0]);
            w25_k1 = v_set1(octx.wb_t1[25 - 19][0]);
#if defined(SHA0_SIMD_NEON)
            (void)tbl24; (void)tbl25;
#else
            (void)vw24_row; (void)vw25_row;
#endif
        } else {
#if defined(SHA0_SIMD_AVX512)
            w24_m  = _mm512_permutexvar_epi32(vm1, vw24_row);
            w25_k1 = _mm512_permutexvar_epi32(vm1, vw25_row);
#elif defined(SHA0_SIMD_AVX2)
            w24_m  = _mm256_permutevar8x32_epi32(vw24_row, vm1);
            w25_k1 = _mm256_permutevar8x32_epi32(vw25_row, vm1);
#elif defined(SHA0_SIMD_NEON)
            w24_m  = v_neon_tbl_lookup(tbl24, vm1);
            w25_k1 = v_neon_tbl_lookup(tbl25, vm1);
#else
            w24_m  = octx.wb_t1[24 - 19][vm1];
            w25_k1 = octx.wb_t1[25 - 19][vm1];
            (void)vw24_row; (void)vw25_row;
#endif
        }
        vec_t w24 = v_xor(w24_m, w15);
        vec_t a25 = v_add(v_add(v_add(v_rol<5>(a24), v_f_xor(a23, a22_r30, a21_r30)), v_add(a20_r30, w24)), vK1);
        vec_t a23_r30 = v_rol<30>(a23);
        vec_t fv25 = v_f_xor(a24, a23_r30, a22_r30);
        vec_t a26 = v_add(v_add(v_rol<5>(a25), fv25), v_add(a21_r30, w25_k1));
        uint32_t m25 = v_mask_test_zero(v_or(v_xor(fv25, vw26_b6_at1_inv), v_xor(a26, fv25)), v2);
        b_push<HAS_T1>(dst, n, m25, w15, a26, a25, a24, a23_r30, a22_r30, vm1);
    }
    dst.cnt = n;
}

template <bool HAS_T1>
static __attribute__((noinline)) void stage_b4_batch(
    const outer_ctx_t &octx, const BatchBuf & __restrict__ src, uint32_t full_n, BatchBuf & __restrict__ dst) {
    const vec_t vw27_b1 = v_set1(octx.w27_b1);
    const vec_t v2 = v_set1(2u);
#if defined(SHA0_SIMD_NEON)
    const uint8x16x2_t tbl26 = v_neon_load_tbl(octx.wb_t1[26 - 19]);
#else
    const vec_t vw26_row = v_load(octx.wb_t1[26 - 19]);
#endif
    uint32_t n = dst.cnt;
    for (uint32_t i = 0u; i < full_n; i += SIMD_W) {
        vec_t w15 = v_load(src.f0 + i);
        vec_t a26 = v_load(src.f1 + i);
        vec_t a25 = v_load(src.f2 + i);
        vec_t a24 = v_load(src.f3 + i);
        vec_t a23_r30 = v_load(src.f4 + i);
        vec_t a22_r30 = v_load(src.f5 + i);
        vec_t vm1 = HAS_T1 ? v_load(src.m1 + i) : v_set1(0u);

        vec_t a24_r30 = v_rol<30>(a24);
        vec_t w26_k1;
        if constexpr (!HAS_T1) {
            w26_k1 = v_set1(octx.wb_t1[26 - 19][0]);
#if defined(SHA0_SIMD_NEON)
            (void)tbl26;
#else
            (void)vw26_row;
#endif
        } else {
#if defined(SHA0_SIMD_AVX512)
            w26_k1 = _mm512_permutexvar_epi32(vm1, vw26_row);
#elif defined(SHA0_SIMD_AVX2)
            w26_k1 = _mm256_permutevar8x32_epi32(vw26_row, vm1);
#elif defined(SHA0_SIMD_NEON)
            w26_k1 = v_neon_tbl_lookup(tbl26, vm1);
#else
            w26_k1 = octx.wb_t1[26 - 19][vm1];
            (void)vw26_row;
#endif
        }
        vec_t a27 = v_add(v_add(v_rol<5>(a26), v_f_xor(a25, a24_r30, a23_r30)), v_add(a22_r30, w26_k1));
        vec_t a25_r30 = v_rol<30>(a25);
        vec_t fv27 = v_f_xor(a26, a25_r30, a24_r30);
        uint32_t m27 = v_mask_test_nz(v_xor(fv27, vw27_b1), v2);
        b_push<HAS_T1>(dst, n, m27, w15, a27, a26, a25_r30, a24_r30, a23_r30, vm1);
    }
    dst.cnt = n;
}

template <bool HAS_T1>
static __attribute__((noinline)) int stage_b5_c_batch(
    const dvstar_cfg_t &cfg, const uint32_t t1_sub_T[80][1 << SHA0_MAX_T1],
    const outer_ctx_t &octx, const BatchBuf & __restrict__ src, uint32_t full_n,
    dvstar_search_out_t &out, uint64_t &loc_steps) {
    const vec_t vK1 = v_set1(K1);
    const vec_t vwb28_k1 = v_set1(octx.wb28_k1);
    const vec_t vw35_b1 = v_set1(octx.w35_b1);
    const vec_t v2 = v_set1(2u);

    for (uint32_t i = 0u; i < full_n; i += SIMD_W) {
        vec_t w15 = v_load(src.f0 + i);
        vec_t a = v_load(src.f1 + i);
        vec_t b = v_load(src.f2 + i);
        vec_t c = v_load(src.f3 + i);
        vec_t d = v_load(src.f4 + i);
        vec_t e = v_load(src.f5 + i);
        vec_t vm1 = HAS_T1 ? v_load(src.m1 + i) : v_set1(0u);

        {
            vec_t wt = v_xor(v_lookup_t1<HAS_T1>(octx.wb_t1[27 - 19], vm1), w15);
            vec_t nv = v_add(v_add(v_add(v_rol<5>(a), v_f_xor(b, c, d)), v_add(e, wt)), vK1);
            e = d; d = c; c = v_rol<30>(b); b = a; a = nv;
        }
        {
            vec_t nv = v_add(v_add(v_rol<5>(a), v_f_xor(b, c, d)), v_add(e, vwb28_k1));
            e = d; d = c; c = v_rol<30>(b); b = a; a = nv;
        }
        {
            vec_t wt = v_lookup_t1<HAS_T1>(octx.wb_t1[29 - 19], vm1);
            vec_t nv = v_add(v_add(v_rol<5>(a), v_f_xor(b, c, d)), v_add(e, wt));
            e = d; d = c; c = v_rol<30>(b); b = a; a = nv;
        }
        {
            vec_t wt = v_xor(v_lookup_t1<HAS_T1>(octx.wb_t1[30 - 19], vm1), w15);
            vec_t nv = v_add(v_add(v_add(v_rol<5>(a), v_f_xor(b, c, d)), v_add(e, wt)), vK1);
            e = d; d = c; c = v_rol<30>(b); b = a; a = nv;
        }
        {
            vec_t wt = v_lookup_t1<HAS_T1>(octx.wb_t1[31 - 19], vm1);
            vec_t nv = v_add(v_add(v_rol<5>(a), v_f_xor(b, c, d)), v_add(e, wt));
            e = d; d = c; c = v_rol<30>(b); b = a; a = nv;
        }
        {
            vec_t wt = v_lookup_t1<HAS_T1>(octx.wb_t1[32 - 19], vm1);
            vec_t nv = v_add(v_add(v_rol<5>(a), v_f_xor(b, c, d)), v_add(e, wt));
            e = d; d = c; c = v_rol<30>(b); b = a; a = nv;
        }
        {
            vec_t wt = v_xor(v_lookup_t1<HAS_T1>(octx.wb_t1[33 - 19], vm1), w15);
            vec_t nv = v_add(v_add(v_add(v_rol<5>(a), v_f_xor(b, c, d)), v_add(e, wt)), vK1);
            e = d; d = c; c = v_rol<30>(b); b = a; a = nv;
        }
        {
            vec_t wt = v_xor(v_lookup_t1<HAS_T1>(octx.wb_t1[34 - 19], vm1), w15);
            vec_t nv = v_add(v_add(v_add(v_rol<5>(a), v_f_xor(b, c, d)), v_add(e, wt)), vK1);
            e = d; d = c; c = v_rol<30>(b); b = a; a = nv;
        }
        {
            vec_t wt = v_lookup_t1<HAS_T1>(octx.wb_t1[35 - 19], vm1);
            vec_t nv = v_add(v_add(v_rol<5>(a), v_f_xor(b, c, d)), v_add(e, wt));
            e = d; d = c; c = v_rol<30>(b); b = a; a = nv;
        }

        uint32_t m35 = v_mask_test_zero(v_xor(a, vw35_b1), v2);
        if (m35) {
            alignas(64) uint32_t sw[SIMD_W], sa[SIMD_W], sb[SIMD_W], sc[SIMD_W], sd[SIMD_W], se[SIMD_W], sm[SIMD_W];
            v_store(sw, w15); v_store(sa, a); v_store(sb, b);
            v_store(sc, c); v_store(sd, d); v_store(se, e);
            if constexpr (HAS_T1) v_store(sm, vm1);
            while (m35) {
                int lane = __builtin_ctz(m35);
                m35 &= m35 - 1u;
                stage_ret_t tr = eval_stage_c_tail<HAS_T1 ? 1 : 0>(
                    cfg, t1_sub_T, octx,
                    sw[lane], sa[lane], sb[lane], sc[lane], sd[lane], se[lane],
                    HAS_T1 ? m1_decode_s(sm[lane]) : 0u, out);
                loc_steps += tr.steps;
                if (tr.hit) return 1;
            }
        }
    }
    return 0;
}

template <int T1_MODE>
static void run_outer_chunk_simd(
    const dvstar_cfg_t &cfg,
    const uint32_t t1_sub_T[80][1 << SHA0_MAX_T1],
    uint64_t chunk_seed,
    uint32_t inner_iters,
    double deadline_wall,
    dvstar_search_out_t &out) {
    constexpr bool HAS_T1 = (T1_MODE != 0);
    constexpr uint32_t B_TRIALS = (T1_MODE == 0) ? 256u : ((T1_MODE == 1) ? 128u : 64u);
    const uint32_t n_t1_lim = (T1_MODE == 0) ? 1u : ((T1_MODE == 2) ? 8u : cfg.n_t1_sub);

    uint64_t s64 = chunk_seed;
    uint32_t outer_rng = (uint32_t)(splitmix64_s(&s64) ^ (splitmix64_s(&s64) >> 17));
    if (outer_rng == 0u) outer_rng = 0x9e3779b9u;

    outer_ctx_t octx;
    outer_setup_ret_t sr = setup_outer_seed<HAS_T1 ? 1 : 0>(cfg, t1_sub_T, outer_rng, octx);
    uint64_t loc_r29 = 0ULL;
    uint64_t loc_steps = sr.steps;
    if (!sr.ok) {
        out.sha0_steps.fetch_add(loc_steps, std::memory_order_relaxed);
        return;
    }

    alignas(64) uint32_t init_rng[2u * SIMD_W];
    for (uint32_t i = 0; i < 2u * SIMD_W; i++) {
        uint32_t r = (uint32_t)(splitmix64_s(&s64) ^ (splitmix64_s(&s64) >> 17));
        init_rng[i] = r ? r : (i + 1u);
    }
    vec_t vrng0 = v_load(init_rng);
    vec_t vrng1 = v_load(init_rng + SIMD_W);

    StageA1Buf a1_buf;
    BatchBuf bufA, bufB;
    RemBuf rem_r23, rem_24, rem_26, rem_27;
    int hit_any = 0;

    uint32_t done_trials = 0u;
    uint32_t batch_idx = 0u;
    while (done_trials < inner_iters) {
        if ((batch_idx & 31u) == 0u) {
            if (out.stop.load(std::memory_order_relaxed)) break;
            if (deadline_wall > 0.0 && wall_sec() >= deadline_wall) {
                out.stop.store(1, std::memory_order_relaxed);
                break;
            }
        }
        batch_idx++;

        uint32_t rem_t = inner_iters - done_trials;
        uint32_t n_trials = (rem_t >= B_TRIALS) ? B_TRIALS : ((rem_t + SIMD_W - 1u) & ~(SIMD_W - 1u));
        if (n_trials == 0u) break;
        done_trials += n_trials;

        /* Stage A1: W-wide branchless direct-a16 bijection */
        stage_a1_batch<HAS_T1>(cfg, octx, vrng0, vrng1, n_trials, a1_buf);
        loc_steps += 4ULL * (uint64_t)n_trials;

        /* Fused Stage A2 (t=19..21 + pg_mask & m22 combined) -> bufB */
        seed_buf_from_rem<HAS_T1>(bufB, rem_r23);
        stage_a2_fused<T1_MODE>(cfg, octx, a1_buf, n_trials, bufB);
        uint64_t n_sub_tot = (uint64_t)n_trials * (uint64_t)n_t1_lim;
        loc_steps += 3ULL * n_sub_tot;

        /* Stage B1 (t=22..23: a23, a24) bufB -> bufA */
        uint32_t full_r23 = bufB.cnt & ~(SIMD_W - 1u);
        save_rem_from_buf<HAS_T1>(rem_r23, bufB, full_r23);
        seed_buf_from_rem<HAS_T1>(bufA, rem_24);
        if (full_r23) {
            stage_b1_batch<HAS_T1>(octx, bufB, full_r23, bufA);
            loc_steps += 2ULL * (uint64_t)full_r23;
        }

        /* Fused Stage B2+B3 (t=24..25 + m25a & m25b combined) bufA -> bufB */
        uint32_t full_24 = bufA.cnt & ~(SIMD_W - 1u);
        save_rem_from_buf<HAS_T1>(rem_24, bufA, full_24);
        seed_buf_from_rem<HAS_T1>(bufB, rem_26);
        if (full_24) {
            stage_b23_fused<HAS_T1>(octx, bufA, full_24, bufB);
            loc_steps += 2ULL * (uint64_t)full_24;
        }

        /* Stage B4 (t=26 + t=27 pre-check) bufB -> bufA */
        uint32_t full_26 = bufB.cnt & ~(SIMD_W - 1u);
        save_rem_from_buf<HAS_T1>(rem_26, bufB, full_26);
        seed_buf_from_rem<HAS_T1>(bufA, rem_27);
        if (full_26) {
            stage_b4_batch<HAS_T1>(octx, bufB, full_26, bufA);
            loc_steps += (uint64_t)full_26;
        }

        /* Stage B5 + Stage C head (t=27..35 + tail) drains bufA */
        uint32_t full_27 = bufA.cnt & ~(SIMD_W - 1u);
        save_rem_from_buf<HAS_T1>(rem_27, bufA, full_27);
        if (full_27) {
            loc_r29 += (uint64_t)full_27;
            loc_steps += 9ULL * (uint64_t)full_27;
            if (stage_b5_c_batch<HAS_T1>(cfg, t1_sub_T, octx, bufA, full_27, out, loc_steps)) {
                hit_any = 1;
                break;
            }
        }
    }

    /* Flush remaining partial queues (< SIMD_W items each) once per outer seed */
    if (!hit_any && !out.stop.load(std::memory_order_relaxed)) {
        constexpr int H1 = HAS_T1 ? 1 : 0;
        for (uint32_t i = 0; i < rem_r23.cnt && !hit_any; i++) {
            hit_any = eval_from_t22_scalar<H1>(
                cfg, t1_sub_T, octx,
                rem_r23.f0[i], rem_r23.f1[i], rem_r23.f2[i], rem_r23.f3[i], rem_r23.f4[i], rem_r23.f5[i],
                HAS_T1 ? m1_decode_s(rem_r23.m1[i]) : 0u, out, loc_r29, loc_steps);
        }
        for (uint32_t i = 0; i < rem_24.cnt && !hit_any; i++) {
            hit_any = eval_from_t24_scalar<H1>(
                cfg, t1_sub_T, octx,
                rem_24.f0[i], rem_24.f1[i], rem_24.f2[i], rem_24.f3[i], rem_24.f4[i], rem_24.f5[i],
                HAS_T1 ? m1_decode_s(rem_24.m1[i]) : 0u, out, loc_r29, loc_steps);
        }
        for (uint32_t i = 0; i < rem_26.cnt && !hit_any; i++) {
            hit_any = eval_from_t26_scalar<H1>(
                cfg, t1_sub_T, octx,
                rem_26.f0[i], rem_26.f1[i], rem_26.f2[i], rem_26.f3[i], rem_26.f4[i], rem_26.f5[i],
                HAS_T1 ? m1_decode_s(rem_26.m1[i]) : 0u, out, loc_r29, loc_steps);
        }
        for (uint32_t i = 0; i < rem_27.cnt && !hit_any; i++) {
            hit_any = eval_from_t27_scalar<H1>(
                cfg, t1_sub_T, octx,
                rem_27.f0[i], rem_27.f1[i], rem_27.f2[i], rem_27.f3[i], rem_27.f4[i], rem_27.f5[i],
                HAS_T1 ? m1_decode_s(rem_27.m1[i]) : 0u, out, loc_r29, loc_steps);
        }
    }

    if (loc_r29) out.reach_29.fetch_add(loc_r29, std::memory_order_relaxed);
    if (loc_steps) out.sha0_steps.fetch_add(loc_steps, std::memory_order_relaxed);
}

/* ============================================================================
 * Persistent std::thread Search Pool
 * ============================================================================ */
class SearchPool {
public:
    explicit SearchPool(int max_workers) : max_workers_(std::max(1, max_workers)) {
        workers_.reserve((size_t)max_workers_);
        for (int i = 0; i < max_workers_; i++) {
            workers_.emplace_back(&SearchPool::worker_loop, this, i);
        }
    }

    ~SearchPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            shutdown_ = true;
            gen_++;
        }
        cv_start_.notify_all();
        for (auto &th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    void run_search(int active_threads,
                    const dvstar_cfg_t *cfg,
                    const uint32_t (*t1_sub_T)[1 << SHA0_MAX_T1],
                    int n_t1,
                    uint64_t seed, uint32_t inner_iters,
                    double max_s,
                    dvstar_search_out_t *out,
                    double *wall_s_out) {
        int n_act = std::max(1, std::min(active_threads, max_workers_));
        out->found.store(0, std::memory_order_relaxed);
        out->stop.store(0, std::memory_order_relaxed);
        out->reach_29.store(0, std::memory_order_relaxed);
        out->sha0_steps.store(0, std::memory_order_relaxed);
        memset(out->m16, 0, sizeof(out->m16));

        double tw0 = wall_sec();
        double deadline = (max_s > 0.0) ? (tw0 + max_s) : 0.0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            job_active_ = n_act;
            job_cfg_ = cfg;
            job_t1_ = t1_sub_T;
            job_n_t1_ = n_t1;
            job_seed_ = seed;
            job_inner_ = inner_iters;
            job_deadline_ = deadline;
            job_out_ = out;
            next_chunk_.store(0ULL, std::memory_order_relaxed);
            done_workers_ = 0;
            gen_++;
        }
        cv_start_.notify_all();

        {
            std::unique_lock<std::mutex> lk(mu_);
            while (!cv_done_.wait_for(lk, std::chrono::milliseconds(500),
                                      [&]() { return done_workers_ == job_active_; })) {
                if (!g_progress) continue;
                lk.unlock();
                printf("PROGRESS {\"block\":%d,\"phase\":\"search\",\"t\":%.2f,\"r29\":%" PRIu64 ",\"steps\":%" PRIu64 "}\n",
                       cfg->block, wall_sec() - tw0,
                       out->reach_29.load(std::memory_order_relaxed),
                       out->sha0_steps.load(std::memory_order_relaxed));
                fflush(stdout);
                lk.lock();
            }
        }

        if (wall_s_out) *wall_s_out = wall_sec() - tw0;
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return shutdown_ || (gen_ != my_gen); });
                if (shutdown_) return;
                my_gen = gen_;
                if (tid >= job_active_) continue;
            }

            const dvstar_cfg_t &cfg = *job_cfg_;
            const uint32_t (*t1)[1 << SHA0_MAX_T1] = job_t1_;
            const int n_t1 = job_n_t1_;
            const uint64_t base_seed = job_seed_;
            const uint32_t inner = job_inner_;
            const double deadline = job_deadline_;
            dvstar_search_out_t &out = *job_out_;

            while (!out.stop.load(std::memory_order_relaxed)) {
                if (deadline > 0.0 && wall_sec() >= deadline) {
                    out.stop.store(1, std::memory_order_relaxed);
                    break;
                }
                uint64_t cid = next_chunk_.fetch_add(1ULL, std::memory_order_relaxed);
                uint64_t cseed = base_seed ^ (0x517cc1b727220a95ULL * (cid + 1ULL)) ^ ((uint64_t)cfg.block << 48);
                if (n_t1 >= 3) {
                    run_outer_chunk_simd<2>(cfg, t1, cseed, inner, deadline, out);
                } else if (n_t1 > 0) {
                    run_outer_chunk_simd<1>(cfg, t1, cseed, inner, deadline, out);
                } else {
                    run_outer_chunk_simd<0>(cfg, t1, cseed, inner, deadline, out);
                }
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                done_workers_++;
                if (done_workers_ == job_active_) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int max_workers_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    bool shutdown_ = false;
    uint64_t gen_ = 0;
    int job_active_ = 0;
    int done_workers_ = 0;

    const dvstar_cfg_t *job_cfg_ = nullptr;
    const uint32_t (*job_t1_)[1 << SHA0_MAX_T1] = nullptr;
    int job_n_t1_ = 0;
    uint64_t job_seed_ = 0;
    uint32_t job_inner_ = 8192;
    double job_deadline_ = 0.0;
    dvstar_search_out_t *job_out_ = nullptr;
    std::atomic<uint64_t> next_chunk_{0};
};

/* ============================================================================
 * Round-1 configuration
 * ============================================================================ */
static void derive_cfg_from_r1(int block, const uint32_t cv[5], const uint32_t cvp[5],
                               const uint32_t m16_base[16], const sha0_r1_stats_t *r1_st,
                               dvstar_cfg_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->block = block;
    for (int i = 0; i < 5; i++) { cfg->cv[i] = cv[i]; cfg->cvp[i] = cvp[i]; }
    for (int i = 0; i < 12; i++) cfg->m16_base[i] = m16_base[i];

    uint32_t mp16[16], w0[80], w1[80], A0[85], A1[85];
    for (int i = 0; i < 16; i++) mp16[i] = m16_base[i] ^ DVSTAR_DW80_HOST[i];
    sha0_expand_host(m16_base, w0);
    sha0_expand_host(mp16, w1);
    sha0_trace_full_host(cv, w0, A0);
    sha0_trace_full_host(cvp, w1, A1);
    for (int r = -4; r <= 12; r++) cfg->a_base[r + 4] = A0[r + 4];
    cfg->x12 = rol32(A0[12 + 4], 5)
             + f_if_s(A0[11 + 4], rol32(A0[10 + 4], 30), rol32(A0[9 + 4], 30))
             + rol32(A0[8 + 4], 30) + K0;

    uint32_t dA[22];
    for (int r = -4; r <= 17; r++) dA[r + 4] = A0[r + 4] ^ A1[r + 4];
    if (dA[12 + 4] != 0 || dA[13 + 4] != 2 || dA[14 + 4] != 2 ||
        dA[15 + 4] != 0 || dA[16 + 4] != 0 || dA[17 + 4] != 0) {
        fprintf(stderr, "FATAL: base trace dA[12..17] invalid\n");
        exit(3);
    }

    uint32_t wf[4] = { 0x42u, 0x42u, 0x42u, 0x42u };
    uint32_t af[4] = { 0u, 0u, 0u, 0u };
    for (int t = 12; t <= 17; t++) {
        uint32_t dxb = dA[t - 1 + 4];
        uint32_t dxc = rol32(dA[t - 2 + 4], 30);
        uint32_t dxd = rol32(dA[t - 3 + 4], 30);
        for (int j = 0; j < 32; j++) {
            int db = (int)((dxb >> j) & 1u), dc = (int)((dxc >> j) & 1u), dd = (int)((dxd >> j) & 1u);
            if (!db && !dc && !dd) continue;
            int rb = t - 1, pb = j, rc = t - 2, pc = (j + 2) & 31, rd = t - 3, pd = (j + 2) & 31;
            int vb0 = (int)((A0[rb + 4] >> pb) & 1u);
            int vc0 = (int)((A0[rc + 4] >> pc) & 1u);
            int vd0 = (int)((A0[rd + 4] >> pd) & 1u);
            int f0 = (vb0 & vc0) | ((vb0 ^ 1) & vd0);
            int f1 = ((vb0 ^ db) & (vc0 ^ dc)) | (((vb0 ^ db) ^ 1) & (vd0 ^ dd));
            int df0 = f1 - f0;
            if (rb >= 13 && rb <= 16) {
                int vb = vb0 ^ 1;
                if (((((vb ^ db) & (vc0 ^ dc)) | (((vb ^ db) ^ 1) & (vd0 ^ dd))) - ((vb & vc0) | ((vb ^ 1) & vd0))) != df0)
                    af[rb - 13] |= (1u << pb);
            }
            if (rc >= 13 && rc <= 16) {
                int vc = vc0 ^ 1;
                if (((((vb0 ^ db) & (vc ^ dc)) | (((vb0 ^ db) ^ 1) & (vd0 ^ dd))) - ((vb0 & vc) | ((vb0 ^ 1) & vd0))) != df0)
                    af[rc - 13] |= (1u << pc);
            }
            if (rd >= 13 && rd <= 16) {
                int vd = vd0 ^ 1;
                if (((((vb0 ^ db) & (vc0 ^ dc)) | (((vb0 ^ db) ^ 1) & (vd ^ dd))) - ((vb0 & vc0) | ((vb0 ^ 1) & vd))) != df0)
                    af[rd - 13] |= (1u << pd);
            }
        }
    }
    af[0] |= (1u << 1);
    af[1] |= (1u << 1);
    af[3] |= (1u << 31);

    for (int i = 0; i < 4; i++) {
        cfg->a_fix[i] = af[i];
        cfg->a_val[i] = A0[13 + i + 4] & af[i];
        cfg->w_fix[i] = wf[i];
        cfg->w_val[i] = m16_base[12 + i] & wf[i];
    }
    cfg->a_val[3] &= ~(1u << 31);
    if (cfg->a_fix[3] != 0x80000000u || cfg->a_val[3] != 0u || cfg->w_fix[3] != 0x42u) {
        fprintf(stderr, "FATAL: unexpected af16=%08x av16=%08x wf15=%08x for direct-a16 path\n",
                cfg->a_fix[3], cfg->a_val[3], cfg->w_fix[3]);
        exit(3);
    }
    if (r1_st && r1_st->n_t1 > 0) {
        int nsub = 1 << r1_st->n_t1;
        for (int m = 0; m < nsub; m++) {
            for (int t = 19; t <= 51; t++) {
                if (r1_st->t1_sub_T[t][m] & 0x80000042u) {
                    fprintf(stderr, "FATAL: AP1 subset %d touches protected bits {1,6,31} at t=%d\n", m, t);
                    exit(3);
                }
            }
            if (r1_st->t1_sub_T[28][m] != 0u) {
                fprintf(stderr, "FATAL: AP1 subset %d non-zero at t=28\n", m);
                exit(3);
            }
        }
    }
    cfg->n_t1_sub = (r1_st && r1_st->n_t1 > 0) ? (1u << r1_st->n_t1) : 1u;
}

typedef struct {
    uint32_t m16[16];
    uint32_t h0[5];
    uint32_t h1[5];
    double cdcl_s;
    double search_s;
    uint64_t reach_29;
    uint64_t sha0_steps;
    int ref_idx;
    int t0;
    int n_t1;
} block_result_t;

static int solve_block_cpu(int block, const uint32_t cv[5], const uint32_t cvp[5],
                           uint64_t seed, int w9_marker, int max_ap1,
                           int ap1_race, int ap1_target, int ap1_grace_ms,
                           int cdcl_threads, int search_threads,
                           uint32_t inner_iters, double max_s,
                           SearchPool &pool, block_result_t *res) {
    memset(res, 0, sizeof(*res));
    res->ref_idx = -1;
    double tc0 = wall_sec();
    if (g_progress) {
        printf("PROGRESS {\"block\":%d,\"phase\":\"cdcl\",\"threads\":%d}\n", block, cdcl_threads);
        fflush(stdout);
    }
    uint32_t r1_m16[16];
    sha0_r1_stats_t r1_st;
    memset(&r1_st, 0, sizeof(r1_st));
    int ok = sha0_dvstar_solve_r1(cv, cvp, seed, cdcl_threads, w9_marker, max_ap1,
                                  ap1_race, ap1_target, ap1_grace_ms,
                                  (max_s > 0.0 && max_s < 25.0) ? max_s : 25.0,
                                  r1_m16, &r1_st);
    res->cdcl_s = wall_sec() - tc0;
    res->ref_idx = r1_st.ref_idx;
    res->t0 = r1_st.t0;
    res->n_t1 = r1_st.n_t1;
    if (!ok) {
        fprintf(stderr, "Block %d Round-1 SAT failed after %.2fs\n", block, res->cdcl_s);
        return 0;
    }

    if (g_progress) {
        printf("PROGRESS {\"block\":%d,\"phase\":\"search\",\"t\":0.00,\"r29\":0,\"steps\":0,\"cdcl_s\":%.2f,\"ap1\":%d,\"threads\":%d}\n",
               block, res->cdcl_s, r1_st.n_t1, search_threads);
        fflush(stdout);
    }

    dvstar_cfg_t cfg;
    derive_cfg_from_r1(block, cv, cvp, r1_m16, &r1_st, &cfg);

    dvstar_search_out_t sout;
    pool.run_search(search_threads, &cfg, r1_st.t1_sub_T,
                    r1_st.n_t1, seed, inner_iters, max_s,
                    &sout, &res->search_s);

    res->reach_29 = sout.reach_29.load(std::memory_order_relaxed);
    res->sha0_steps = sout.sha0_steps.load(std::memory_order_relaxed);
    if (g_progress) {
        printf("PROGRESS {\"block\":%d,\"phase\":\"done\",\"found\":%d,\"cdcl_s\":%.2f,\"search_s\":%.2f,\"r29\":%" PRIu64 ",\"steps\":%" PRIu64 ",\"ap1\":%d}\n",
               block, sout.found.load(std::memory_order_acquire) ? 1 : 0, res->cdcl_s, res->search_s,
               res->reach_29, res->sha0_steps, r1_st.n_t1);
        fflush(stdout);
    }

    if (!sout.found.load(std::memory_order_acquire)) {
        fprintf(stderr, "Block %d CPU search timeout after %.2fs (r29=%" PRIu64 ", steps=%" PRIu64 ")\n",
                block, res->search_s, res->reach_29, res->sha0_steps);
        return 0;
    }

    uint32_t mp16[16];
    for (int i = 0; i < 16; i++) {
        res->m16[i] = sout.m16[i];
        mp16[i] = sout.m16[i] ^ DVSTAR_DW80_HOST[i];
    }
    sha0_compress_full_host(cv, res->m16, res->h0);
    sha0_compress_full_host(cvp, mp16, res->h1);
    res->sha0_steps += 160ULL;
    if (block == 1) {
        for (int i = 0; i < 5; i++) {
            if ((res->h1[i] - res->h0[i]) != DVSTAR_DCV_OUT_HOST[i]) {
                fprintf(stderr, "FATAL: host verify failed on Block 1 word %d\n", i);
                return 0;
            }
        }
        if (w9_marker && (res->m16[9] & 0x00ffff80u) != 0x00fffe80u) {
            fprintf(stderr, "FATAL: w9_marker lost W9=%08x\n", res->m16[9]);
            return 0;
        }
    } else {
        for (int i = 0; i < 5; i++) {
            if (res->h1[i] != res->h0[i]) {
                fprintf(stderr, "FATAL: host verify failed on Block 2 word %d\n", i);
                return 0;
            }
        }
    }
    return 1;
}

static void append_be_hex(const uint32_t m16[16], std::string &out) {
    char buf[9];
    for (int i = 0; i < 16; i++) {
        snprintf(buf, sizeof(buf), "%08x", m16[i]);
        out += buf;
    }
}

static int parse_cv40(const char *s, uint32_t cv[5]) {
    if (strlen(s) != 40) return 0;
    char tmp[9] = {0};
    for (int i = 0; i < 5; i++) {
        memcpy(tmp, s + i * 8, 8);
        cv[i] = (uint32_t)strtoul(tmp, nullptr, 16);
    }
    return 1;
}

static int run_one_level(const uint32_t cv0[5], uint64_t seed, int w9_marker,
                         int max_ap1, int ap1_race, int ap1_target, int ap1_grace_ms,
                         int cdcl_threads, int search_threads,
                         uint32_t inner_iters,
                         double max_s, SearchPool &pool, int fail_rc) {
    double t_all0 = wall_sec();
    block_result_t b1, b2;
    if (!solve_block_cpu(1, cv0, cv0, seed, w9_marker, max_ap1, ap1_race, ap1_target, ap1_grace_ms,
                         cdcl_threads, search_threads, inner_iters, max_s, pool, &b1)) {
        printf("LEVEL_JSON {\"ok\":false,\"stage\":\"b1\",\"cdcl_b1_s\":%.4f,\"search_b1_s\":%.4f}\n",
               b1.cdcl_s, b1.search_s);
        fflush(stdout);
        return fail_rc ? 1 : 0;
    }
    const int b2_grace_ms = std::min(ap1_grace_ms, 350);
    if (!solve_block_cpu(2, b1.h0, b1.h1, seed ^ 0x9988776655443322ULL, 0, max_ap1,
                         ap1_race, ap1_target, b2_grace_ms, cdcl_threads, search_threads,
                         inner_iters, max_s, pool, &b2)) {
        printf("LEVEL_JSON {\"ok\":false,\"stage\":\"b2\",\"cdcl_b1_s\":%.4f,\"search_b1_s\":%.4f,\"cdcl_b2_s\":%.4f,\"search_b2_s\":%.4f}\n",
               b1.cdcl_s, b1.search_s, b2.cdcl_s, b2.search_s);
        fflush(stdout);
        return fail_rc ? 1 : 0;
    }

    double wall_s = wall_sec() - t_all0;
    uint32_t b1p[16], b2p[16];
    for (int i = 0; i < 16; i++) {
        b1p[i] = b1.m16[i] ^ DVSTAR_DW80_HOST[i];
        b2p[i] = b2.m16[i] ^ DVSTAR_DW80_HOST[i];
    }
    std::string a_hex, b_hex;
    a_hex.reserve(256); b_hex.reserve(256);
    append_be_hex(b1.m16, a_hex); append_be_hex(b2.m16, a_hex);
    append_be_hex(b1p, b_hex); append_be_hex(b2p, b_hex);

    char next_cv[41];
    snprintf(next_cv, sizeof(next_cv), "%08x%08x%08x%08x%08x",
             b2.h0[0], b2.h0[1], b2.h0[2], b2.h0[3], b2.h0[4]);
    uint64_t sha0_steps = b1.sha0_steps + b2.sha0_steps;
    double sha0_ce = (double)sha0_steps / 80.0;

    printf("LEVEL_JSON {\"ok\":true,\"backend\":\"%s\",\"search_threads\":%d,"
           "\"a_hex\":\"%s\",\"b_hex\":\"%s\",\"next_cv\":\"%s\","
           "\"n_t1_b1\":%d,\"n_t1_b2\":%d,"
           "\"cdcl_b1_s\":%.4f,\"search_b1_s\":%.4f,\"cdcl_b2_s\":%.4f,\"search_b2_s\":%.4f,"
           "\"wall_s\":%.4f,\"sha0_steps\":%" PRIu64 ",\"sha0_ce\":%.2f}\n",
           BACKEND_NAME, search_threads, a_hex.c_str(), b_hex.c_str(), next_cv,
           b1.n_t1, b2.n_t1,
           b1.cdcl_s, b1.search_s, b2.cdcl_s, b2.search_s, wall_s, sha0_steps, sha0_ce);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    init_static_tables();

    int do_level = 0, daemon = 0, w9_marker = 0;
    int cdcl_threads = 16;
    int hw = (int)std::thread::hardware_concurrency();
    int search_threads = (hw > 0) ? hw : 16;
    int max_ap1 = 0, max_ap1_set = 0;
    int ap1_race = 0;
    int ap1_target = 3, ap1_target_set = 0;
    int ap1_grace_ms = 400;
    uint32_t inner_iters = 8192;
    uint64_t seed = 1001;
    double max_s = 180.0;
    const char *cv_hex = "67452301efcdab8998badcfe10325476c3d2e1f0";

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--level")) do_level = 1;
        else if (!strcmp(argv[i], "--progress")) g_progress = 1;
        else if (!strcmp(argv[i], "--tree-daemon") || !strcmp(argv[i], "--daemon")) daemon = 1;
        else if (!strcmp(argv[i], "--w9-marker")) {
            if (i + 1 < argc && (argv[i + 1][0] == '0' || argv[i + 1][0] == '1') && argv[i + 1][1] == '\0')
                w9_marker = atoi(argv[++i]);
            else
                w9_marker = 1;
        }
        else if ((!strcmp(argv[i], "--cv") || !strcmp(argv[i], "--prefix-cv")) && i + 1 < argc) {
            cv_hex = argv[++i];
            if (!daemon) do_level = 1;
        }
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) cdcl_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--search-threads") && i + 1 < argc) search_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-ap1") && i + 1 < argc) { max_ap1 = std::min(3, atoi(argv[++i])); max_ap1_set = 1; }
        else if (!strcmp(argv[i], "--ap1-race")) {
            if (i + 1 < argc && (argv[i + 1][0] == '0' || argv[i + 1][0] == '1') && argv[i + 1][1] == '\0')
                ap1_race = atoi(argv[++i]);
            else
                ap1_race = 1;
        }
        else if (!strcmp(argv[i], "--ap1-target") && i + 1 < argc) { ap1_target = std::min(3, atoi(argv[++i])); ap1_target_set = 1; }
        else if (!strcmp(argv[i], "--ap1-grace-ms") && i + 1 < argc) ap1_grace_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inner") && i + 1 < argc) inner_iters = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--max-s") && i + 1 < argc) max_s = atof(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 2; }
    }
    if (search_threads < 1) search_threads = 1;
    if (cdcl_threads < 1) cdcl_threads = 1;
    if (inner_iters < SIMD_W) inner_iters = SIMD_W;
    if (!ap1_target_set && ap1_race && max_ap1_set && max_ap1 > 0) ap1_target = max_ap1;

    if (!do_level && !daemon) {
        fprintf(stderr, "Usage: %s --tree-daemon | --level --cv <40hex> [--progress] [--w9-marker] [--threads T] [--search-threads N] [--inner I] [--seed S] [--max-s S]\n", argv[0]);
        return 2;
    }

    SearchPool pool(search_threads);
    if (daemon) {
        printf("DAEMON_READY backend=%s simd_w=%u threads=%d search_threads=%d inner=%u ap1=%d\n",
               BACKEND_NAME, SIMD_W, cdcl_threads, search_threads, inner_iters, max_ap1);
        fflush(stdout);
        char line[1024];
        while (fgets(line, sizeof(line), stdin)) {
            char cmd[32], cv_s[64];
            unsigned long long lseed = 0;
            int lw9 = 0;
            double lmax = max_s;
            int nf = sscanf(line, "%31s %63s %llu %d %lf", cmd, cv_s, &lseed, &lw9, &lmax);
            if (nf < 1) continue;
            if (!strcmp(cmd, "QUIT")) break;
            uint32_t cv0[5];
            if (!strcmp(cmd, "LEVEL") && nf >= 4 && parse_cv40(cv_s, cv0)) {
                run_one_level(cv0, (uint64_t)lseed, lw9, max_ap1, ap1_race, ap1_target, ap1_grace_ms,
                              cdcl_threads, search_threads, inner_iters, lmax, pool, 0);
            } else {
                printf("LEVEL_JSON {\"ok\":false,\"err\":\"bad_cmd\"}\n");
                fflush(stdout);
            }
        }
        return 0;
    }

    uint32_t cv0[5];
    if (!parse_cv40(cv_hex, cv0)) { fprintf(stderr, "Bad --cv\n"); return 2; }
    return run_one_level(cv0, seed, w9_marker, max_ap1, ap1_race, ap1_target, ap1_grace_ms,
                         cdcl_threads, search_threads, inner_iters, max_s, pool, 1);
}
