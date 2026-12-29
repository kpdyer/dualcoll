/*
 * solve_block_cpu.cpp - Multi-ISA SIMD MD5 near-collision block solver.
 *
 * Starting from an 11-word Round-1 connection (M_0..M_10), chooses M_11..M_15
 * with branchless Round-2 message modifications satisfying steps 16..22 directly
 * in Q_12..Q_15, analytically narrows the dual-branch Q_8 tunnel sweep across
 * steps 24..27, and compacts surviving SIMD lanes (AVX-512, AVX2, ARM NEON, or
 * scalar fallback) through round 4 to query all remaining target differences in
 * W simultaneously at ~1.6-1.8 MD5 compression equivalents per step-48 candidate.
 */
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <thread>
#include <vector>

#if (defined(__AVX512F__) && defined(__AVX512VL__)) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#include "md5_common.h"

#ifndef DEFAULT_CPU_THREADS
#define DEFAULT_CPU_THREADS 32
#endif
#ifndef PF_MARGIN_SHIFT
#define PF_MARGIN_SHIFT 26
#endif

typedef uint8_t  u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

static inline u32 msb_eq3_bit(u32 sb0, u32 q24, u32 q25, u32 q26) {
    u32 t = (sb0 ^ q24) | (sb0 ^ q25) | (sb0 ^ q26);
    return (~t) >> 31;
}

static inline u32 ctz32(u32 x) {
#if defined(__GNUC__) || defined(__clang__)
    return (u32)__builtin_ctz(x);
#else
    u32 n = 0u;
    while ((x & 1u) == 0u) { x >>= 1; n++; }
    return n;
#endif
}

static inline u32 popcnt32(u32 x) {
#if defined(__GNUC__) || defined(__clang__)
    return (u32)__builtin_popcount(x);
#else
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
#endif
}

static inline u32 rng32_h(u64 &s) { return (u32)splitmix64(s); }

static inline u64 xorshift64(u64 &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static inline u64 hash4(u32 a, u32 b, u32 c, u32 d) {
    u64 h = ((u64)a << 32) | b;
    u64 g = ((u64)c << 32) | d;
    h ^= g * 0x9e3779b97f4a7c15ULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return h;
}

static inline u64 bloom64_mask(u64 hv) {
    return (1ULL << ((u32)(hv >> 32) & 63u)) | (1ULL << ((u32)(hv >> 38) & 63u));
}

static inline u64 v0_bloom_mask(u32 v0) {
    u32 h = (v0 ^ (v0 >> 16)) * 0x9e3779b1u;
    return (1ULL << (h >> 26)) | (1ULL << ((h >> 20) & 63u));
}

/* ============================================================================
 * Portable Multi-ISA SIMD Abstraction: AVX-512 (W=16) / AVX2 (W=8) / Scalar (W=1)
 * ============================================================================ */
#if defined(__AVX512F__) && defined(__AVX512VL__)

static constexpr u32 SIMD_W = 16u;
static constexpr u32 SIMD_FULL_MASK = 0xFFFFu;
static constexpr const char *SIMD_BACKEND = "cpu_avx512";

struct SimdU32 {
    __m512i v;
    static inline SimdU32 set1(u32 x) { return SimdU32{ _mm512_set1_epi32((int)x) }; }
    static inline SimdU32 iota() {
        return SimdU32{ _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15) };
    }
    static inline SimdU32 loadu(const u32 *p)        { return SimdU32{ _mm512_loadu_si512((const void *)p) }; }
    static inline SimdU32 load_aligned(const u32 *p) { return SimdU32{ _mm512_load_si512((const void *)p) }; }
    inline void storeu(u32 *p) const                 { _mm512_storeu_si512((void *)p, v); }
    inline void store_aligned(u32 *p) const          { _mm512_store_si512((void *)p, v); }

    inline SimdU32 operator+(SimdU32 o) const { return SimdU32{ _mm512_add_epi32(v, o.v) }; }
    inline SimdU32 operator-(SimdU32 o) const { return SimdU32{ _mm512_sub_epi32(v, o.v) }; }
    inline SimdU32 operator&(SimdU32 o) const { return SimdU32{ _mm512_and_si512(v, o.v) }; }
    inline SimdU32 operator|(SimdU32 o) const { return SimdU32{ _mm512_or_si512(v, o.v) }; }
    inline SimdU32 operator^(SimdU32 o) const { return SimdU32{ _mm512_xor_si512(v, o.v) }; }
};

template <int S> static inline SimdU32 simd_slli(SimdU32 x) { return SimdU32{ _mm512_slli_epi32(x.v, S) }; }
template <int S> static inline SimdU32 simd_srli(SimdU32 x) { return SimdU32{ _mm512_srli_epi32(x.v, S) }; }
static inline SimdU32 simd_srai31(SimdU32 x) { return SimdU32{ _mm512_srai_epi32(x.v, 31) }; }
static inline SimdU32 simd_andnot(SimdU32 a, SimdU32 b) { return SimdU32{ _mm512_andnot_si512(a.v, b.v) }; }
static inline SimdU32 simd_select(SimdU32 m, SimdU32 a, SimdU32 b) {
    return SimdU32{ _mm512_ternarylogic_epi32(m.v, a.v, b.v, 0xCA) };
}
template <int S> static inline SimdU32 simd_rotl(SimdU32 x) { return SimdU32{ _mm512_rol_epi32(x.v, S) }; }
template <int S> static inline SimdU32 simd_rotr(SimdU32 x) { return SimdU32{ _mm512_ror_epi32(x.v, S) }; }

static inline SimdU32 simd_F(SimdU32 b, SimdU32 c, SimdU32 d) {
    return SimdU32{ _mm512_ternarylogic_epi32(b.v, c.v, d.v, 0xCA) };
}
static inline SimdU32 simd_F_const_cd(SimdU32 b, SimdU32 c, SimdU32 d, SimdU32 /*c_xor_d*/) {
    return SimdU32{ _mm512_ternarylogic_epi32(b.v, c.v, d.v, 0xCA) };
}
static inline SimdU32 simd_G(SimdU32 b, SimdU32 c, SimdU32 d) {
    return SimdU32{ _mm512_ternarylogic_epi32(b.v, c.v, d.v, 0xE4) };
}
static inline SimdU32 simd_G_const_cd(SimdU32 b, SimdU32 c, SimdU32 d, SimdU32 /*not_d_and_c*/) {
    return SimdU32{ _mm512_ternarylogic_epi32(b.v, c.v, d.v, 0xE4) };
}
static inline SimdU32 simd_H(SimdU32 b, SimdU32 c, SimdU32 d) {
    return SimdU32{ _mm512_ternarylogic_epi32(b.v, c.v, d.v, 0x96) };
}
static inline SimdU32 simd_I(SimdU32 b, SimdU32 c, SimdU32 d) {
    return SimdU32{ _mm512_ternarylogic_epi32(b.v, c.v, d.v, 0x39) };
}
static inline u32 simd_movemask_msb_one(SimdU32 x) {
    return (u32)_mm512_cmplt_epi32_mask(x.v, _mm512_setzero_si512());
}
static inline u32 simd_movemask_msb_zero(SimdU32 x) {
    return (u32)_mm512_cmpge_epi32_mask(x.v, _mm512_setzero_si512());
}
static inline u32 simd_msb_eq3_mask(SimdU32 sb0, SimdU32 q24, SimdU32 q25, SimdU32 q26) {
    __m512i t1 = _mm512_ternarylogic_epi32(sb0.v, q24.v, q25.v, 0x7E);
    __m512i t2 = _mm512_ternarylogic_epi32(t1, q26.v, sb0.v, 0xF6);
    return (u32)_mm512_cmpge_epi32_mask(t2, _mm512_setzero_si512());
}
static inline u32 simd_cmplt_u32_mask(SimdU32 a, SimdU32 b) {
    return (u32)_mm512_cmplt_epu32_mask(a.v, b.v);
}
static inline u32 simd_cmpneq_mask(SimdU32 a, SimdU32 b) {
    return (u32)_mm512_cmpneq_epi32_mask(a.v, b.v);
}
static inline SimdU32 simd_gt_bit6_vec(SimdU32 a, SimdU32 b) {
    __mmask16 m = _mm512_cmpgt_epu32_mask(a.v, b.v);
    return SimdU32{ _mm512_maskz_set1_epi32(m, 0x40) };
}
static inline void expand_qb_to_q8(const u32 * __restrict__ qb, u32 n_valid, u32 * __restrict__ q8_out) {
    const __m512i perm = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i hi2  = _mm512_setr_epi32(0,0x80,0x100,0x180, 0,0x80,0x100,0x180,
                                           0,0x80,0x100,0x180, 0,0x80,0x100,0x180);
    for (u32 i = 0u; i < n_valid; i += 4u) {
        __m128i q4 = _mm_loadu_si128((const __m128i *)(qb + i));
        __m512i rep = _mm512_permutexvar_epi32(perm, _mm512_castsi128_si512(q4));
        _mm512_store_si512((void *)(q8_out + (i << 2)), _mm512_or_si512(rep, hi2));
    }
}

struct CompressPrep {
    __mmask16 k;
    static inline CompressPrep make(u32 mask) { return CompressPrep{ (__mmask16)mask }; }
    inline void store(u32 *dst, SimdU32 x) const {
        _mm512_mask_compressstoreu_epi32((void *)dst, k, x.v);
    }
};

#elif defined(__AVX2__)

static constexpr u32 SIMD_W = 8u;
static constexpr u32 SIMD_FULL_MASK = 0xFFu;
static constexpr const char *SIMD_BACKEND = "cpu_avx2";

alignas(64) static u8 AVX2_COMPRESS_LUT[256][8];
static void init_simd_tables() {
    for (u32 m = 0u; m < 256u; m++) {
        u32 idx = 0u;
        for (u32 b = 0u; b < 8u; b++) {
            if ((m >> b) & 1u) AVX2_COMPRESS_LUT[m][idx++] = (u8)b;
        }
        while (idx < 8u) AVX2_COMPRESS_LUT[m][idx++] = 0u;
    }
}

struct SimdU32 {
    __m256i v;
    static inline SimdU32 set1(u32 x) { return SimdU32{ _mm256_set1_epi32((int)x) }; }
    static inline SimdU32 iota() {
        return SimdU32{ _mm256_setr_epi32(0,1,2,3,4,5,6,7) };
    }
    static inline SimdU32 loadu(const u32 *p)        { return SimdU32{ _mm256_loadu_si256((const __m256i *)p) }; }
    static inline SimdU32 load_aligned(const u32 *p) { return SimdU32{ _mm256_load_si256((const __m256i *)p) }; }
    inline void storeu(u32 *p) const                 { _mm256_storeu_si256((__m256i *)p, v); }
    inline void store_aligned(u32 *p) const          { _mm256_store_si256((__m256i *)p, v); }

    inline SimdU32 operator+(SimdU32 o) const { return SimdU32{ _mm256_add_epi32(v, o.v) }; }
    inline SimdU32 operator-(SimdU32 o) const { return SimdU32{ _mm256_sub_epi32(v, o.v) }; }
    inline SimdU32 operator&(SimdU32 o) const { return SimdU32{ _mm256_and_si256(v, o.v) }; }
    inline SimdU32 operator|(SimdU32 o) const { return SimdU32{ _mm256_or_si256(v, o.v) }; }
    inline SimdU32 operator^(SimdU32 o) const { return SimdU32{ _mm256_xor_si256(v, o.v) }; }
};

template <int S> static inline SimdU32 simd_slli(SimdU32 x) { return SimdU32{ _mm256_slli_epi32(x.v, S) }; }
template <int S> static inline SimdU32 simd_srli(SimdU32 x) { return SimdU32{ _mm256_srli_epi32(x.v, S) }; }
static inline SimdU32 simd_srai31(SimdU32 x) { return SimdU32{ _mm256_srai_epi32(x.v, 31) }; }
static inline SimdU32 simd_andnot(SimdU32 a, SimdU32 b) { return SimdU32{ _mm256_andnot_si256(a.v, b.v) }; }
static inline SimdU32 simd_select(SimdU32 m, SimdU32 a, SimdU32 b) {
    return SimdU32{ _mm256_blendv_epi8(b.v, a.v, m.v) };
}

template <int S> static inline SimdU32 simd_rotl(SimdU32 x) {
    if constexpr (S == 16) {
        const __m256i shuf = _mm256_setr_epi8(
            2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13,
            2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13);
        return SimdU32{ _mm256_shuffle_epi8(x.v, shuf) };
    } else {
        return SimdU32{ _mm256_or_si256(_mm256_slli_epi32(x.v, S), _mm256_srli_epi32(x.v, 32 - S)) };
    }
}
template <int S> static inline SimdU32 simd_rotr(SimdU32 x) {
    return simd_rotl<32 - S>(x);
}

static inline SimdU32 simd_F(SimdU32 b, SimdU32 c, SimdU32 d) {
    return SimdU32{ _mm256_or_si256(_mm256_and_si256(b.v, c.v), _mm256_andnot_si256(b.v, d.v)) };
}
static inline SimdU32 simd_F_const_cd(SimdU32 b, SimdU32 /*c*/, SimdU32 d, SimdU32 c_xor_d) {
    return SimdU32{ _mm256_xor_si256(d.v, _mm256_and_si256(b.v, c_xor_d.v)) };
}
static inline SimdU32 simd_G(SimdU32 b, SimdU32 c, SimdU32 d) {
    return SimdU32{ _mm256_or_si256(_mm256_and_si256(d.v, b.v), _mm256_andnot_si256(d.v, c.v)) };
}
static inline SimdU32 simd_G_const_cd(SimdU32 b, SimdU32 /*c*/, SimdU32 d, SimdU32 not_d_and_c) {
    return SimdU32{ _mm256_or_si256(_mm256_and_si256(b.v, d.v), not_d_and_c.v) };
}
static inline SimdU32 simd_H(SimdU32 b, SimdU32 c, SimdU32 d) {
    return SimdU32{ _mm256_xor_si256(b.v, _mm256_xor_si256(c.v, d.v)) };
}
static inline SimdU32 simd_I(SimdU32 b, SimdU32 c, SimdU32 d) {
    const __m256i ones = _mm256_set1_epi32(-1);
    return SimdU32{ _mm256_xor_si256(c.v, _mm256_or_si256(b.v, _mm256_xor_si256(d.v, ones))) };
}
static inline u32 simd_movemask_msb_one(SimdU32 x) {
    return (u32)_mm256_movemask_ps(_mm256_castsi256_ps(x.v));
}
static inline u32 simd_movemask_msb_zero(SimdU32 x) {
    return ((u32)_mm256_movemask_ps(_mm256_castsi256_ps(x.v))) ^ 0xFFu;
}
static inline u32 simd_msb_eq3_mask(SimdU32 sb0, SimdU32 q24, SimdU32 q25, SimdU32 q26) {
    __m256i t1 = _mm256_or_si256(_mm256_xor_si256(sb0.v, q24.v), _mm256_xor_si256(sb0.v, q25.v));
    __m256i t2 = _mm256_or_si256(t1, _mm256_xor_si256(sb0.v, q26.v));
    return ((u32)_mm256_movemask_ps(_mm256_castsi256_ps(t2))) ^ 0xFFu;
}
static inline u32 simd_cmplt_u32_mask(SimdU32 a, SimdU32 b) {
    const __m256i msb = _mm256_set1_epi32((int)0x80000000u);
    __m256i cmp = _mm256_cmpgt_epi32(_mm256_xor_si256(b.v, msb), _mm256_xor_si256(a.v, msb));
    return (u32)_mm256_movemask_ps(_mm256_castsi256_ps(cmp));
}
static inline u32 simd_cmpneq_mask(SimdU32 a, SimdU32 b) {
    __m256i eq = _mm256_cmpeq_epi32(a.v, b.v);
    return ((u32)_mm256_movemask_ps(_mm256_castsi256_ps(eq))) ^ 0xFFu;
}
static inline SimdU32 simd_gt_bit6_vec(SimdU32 a, SimdU32 b) {
    __m256i le = _mm256_cmpeq_epi32(_mm256_max_epu32(a.v, b.v), b.v);
    return SimdU32{ _mm256_andnot_si256(le, _mm256_set1_epi32(0x40)) };
}
static inline void expand_qb_to_q8(const u32 * __restrict__ qb, u32 n_valid, u32 * __restrict__ q8_out) {
    const __m256i perm = _mm256_setr_epi32(0,0,0,0, 1,1,1,1);
    const __m256i hi2  = _mm256_setr_epi32(0,0x80,0x100,0x180, 0,0x80,0x100,0x180);
    for (u32 i = 0u; i < n_valid; i += 2u) {
        __m128i q2 = _mm_loadl_epi64((const __m128i *)(qb + i));
        __m256i rep = _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(q2), perm);
        _mm256_store_si256((__m256i *)(q8_out + (i << 2)), _mm256_or_si256(rep, hi2));
    }
}

struct CompressPrep {
    __m256i perm;
    static inline CompressPrep make(u32 mask) {
        __m128i bytes = _mm_loadl_epi64((const __m128i *)AVX2_COMPRESS_LUT[mask & 0xFFu]);
        return CompressPrep{ _mm256_cvtepu8_epi32(bytes) };
    }
    inline void store(u32 *dst, SimdU32 x) const {
        _mm256_storeu_si256((__m256i *)dst, _mm256_permutevar8x32_epi32(x.v, perm));
    }
};

#elif defined(__aarch64__) || defined(_M_ARM64)

/* 2x4 = 8 lanes per SimdU32 to saturate Apple Silicon's four 128-bit NEON pipes within 32 regs. */
static constexpr u32 SIMD_W = 8u;
static constexpr u32 SIMD_FULL_MASK = 0xFFu;
static constexpr const char *SIMD_BACKEND = "cpu_neon";

struct NeonCompactLut4 {
    alignas(64) u8 perm[16][16];
    constexpr NeonCompactLut4() : perm{} {
        for (u32 m = 0u; m < 16u; m++) {
            u8 k = 0u;
            for (u8 lane = 0u; lane < 4u; lane++) {
                if ((m >> lane) & 1u) {
                    perm[m][4u * k + 0u] = (u8)(4u * lane + 0u);
                    perm[m][4u * k + 1u] = (u8)(4u * lane + 1u);
                    perm[m][4u * k + 2u] = (u8)(4u * lane + 2u);
                    perm[m][4u * k + 3u] = (u8)(4u * lane + 3u);
                    k++;
                }
            }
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
static constexpr NeonCompactLut4 g_neon_compact4{};

struct SimdU32 {
    uint32x4_t v0, v1;
    static inline SimdU32 set1(u32 x) {
        uint32x4_t t = vdupq_n_u32(x);
        return SimdU32{ t, t };
    }
    static inline SimdU32 iota() {
        static constexpr u32 k0[4] = {0u, 1u, 2u, 3u};
        static constexpr u32 k1[4] = {4u, 5u, 6u, 7u};
        return SimdU32{ vld1q_u32(k0), vld1q_u32(k1) };
    }
    static inline SimdU32 loadu(const u32 *p)        { return SimdU32{ vld1q_u32(p), vld1q_u32(p + 4) }; }
    static inline SimdU32 load_aligned(const u32 *p) { return SimdU32{ vld1q_u32(p), vld1q_u32(p + 4) }; }
    inline void storeu(u32 *p) const                 { vst1q_u32(p, v0); vst1q_u32(p + 4, v1); }
    inline void store_aligned(u32 *p) const          { vst1q_u32(p, v0); vst1q_u32(p + 4, v1); }

    inline SimdU32 operator+(SimdU32 o) const { return SimdU32{ vaddq_u32(v0, o.v0), vaddq_u32(v1, o.v1) }; }
    inline SimdU32 operator-(SimdU32 o) const { return SimdU32{ vsubq_u32(v0, o.v0), vsubq_u32(v1, o.v1) }; }
    inline SimdU32 operator&(SimdU32 o) const { return SimdU32{ vandq_u32(v0, o.v0), vandq_u32(v1, o.v1) }; }
    inline SimdU32 operator|(SimdU32 o) const { return SimdU32{ vorrq_u32(v0, o.v0), vorrq_u32(v1, o.v1) }; }
    inline SimdU32 operator^(SimdU32 o) const { return SimdU32{ veorq_u32(v0, o.v0), veorq_u32(v1, o.v1) }; }
};

template <int S> static inline SimdU32 simd_slli(SimdU32 x) {
    return SimdU32{ vshlq_n_u32(x.v0, S), vshlq_n_u32(x.v1, S) };
}
template <int S> static inline SimdU32 simd_srli(SimdU32 x) {
    return SimdU32{ vshrq_n_u32(x.v0, S), vshrq_n_u32(x.v1, S) };
}
static inline SimdU32 simd_srai31(SimdU32 x) {
    return SimdU32{
        vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(x.v0), 31)),
        vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(x.v1), 31))
    };
}
static inline SimdU32 simd_andnot(SimdU32 a, SimdU32 b) {
    return SimdU32{ vbicq_u32(b.v0, a.v0), vbicq_u32(b.v1, a.v1) };
}
static inline SimdU32 simd_select(SimdU32 m, SimdU32 a, SimdU32 b) {
    return SimdU32{ vbslq_u32(m.v0, a.v0, b.v0), vbslq_u32(m.v1, a.v1, b.v1) };
}
template <int S> static inline SimdU32 simd_rotl(SimdU32 x) {
    if constexpr (S == 16) {
        return SimdU32{
            vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x.v0))),
            vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x.v1)))
        };
    } else {
        return SimdU32{
            vsliq_n_u32(vshrq_n_u32(x.v0, 32 - S), x.v0, S),
            vsliq_n_u32(vshrq_n_u32(x.v1, 32 - S), x.v1, S)
        };
    }
}
template <int S> static inline SimdU32 simd_rotr(SimdU32 x) {
    return simd_rotl<32 - S>(x);
}

static inline SimdU32 simd_F(SimdU32 b, SimdU32 c, SimdU32 d) {
    return SimdU32{ vbslq_u32(b.v0, c.v0, d.v0), vbslq_u32(b.v1, c.v1, d.v1) };
}
static inline SimdU32 simd_F_const_cd(SimdU32 b, SimdU32 c, SimdU32 d, SimdU32 /*c_xor_d*/) {
    return SimdU32{ vbslq_u32(b.v0, c.v0, d.v0), vbslq_u32(b.v1, c.v1, d.v1) };
}
static inline SimdU32 simd_G(SimdU32 b, SimdU32 c, SimdU32 d) {
    return SimdU32{ vbslq_u32(d.v0, b.v0, c.v0), vbslq_u32(d.v1, b.v1, c.v1) };
}
static inline SimdU32 simd_G_const_cd(SimdU32 b, SimdU32 c, SimdU32 d, SimdU32 /*not_d_and_c*/) {
    return SimdU32{ vbslq_u32(d.v0, b.v0, c.v0), vbslq_u32(d.v1, b.v1, c.v1) };
}
static inline SimdU32 simd_H(SimdU32 b, SimdU32 c, SimdU32 d) {
#if defined(__ARM_FEATURE_SHA3)
    return SimdU32{ veor3q_u32(b.v0, c.v0, d.v0), veor3q_u32(b.v1, c.v1, d.v1) };
#else
    return SimdU32{
        veorq_u32(b.v0, veorq_u32(c.v0, d.v0)),
        veorq_u32(b.v1, veorq_u32(c.v1, d.v1))
    };
#endif
}
static inline SimdU32 simd_I(SimdU32 b, SimdU32 c, SimdU32 d) {
    return SimdU32{
        veorq_u32(c.v0, vornq_u32(b.v0, d.v0)),
        veorq_u32(c.v1, vornq_u32(b.v1, d.v1))
    };
}
static inline u32 neon_mask4_bit01(uint32x4_t bit01) {
    u64 b = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(bit01)), 0);
    return (u32)((b * 0x0001000200040008ULL) >> 48);
}
static inline u32 neon_mask4_cmp(uint32x4_t cmp) {
    u64 b = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(cmp)), 0);
    return (u32)(((b & 0x0001000100010001ULL) * 0x0001000200040008ULL) >> 48);
}
static inline u32 simd_movemask_msb_one(SimdU32 x) {
    return neon_mask4_bit01(vshrq_n_u32(x.v0, 31))
         | (neon_mask4_bit01(vshrq_n_u32(x.v1, 31)) << 4);
}
static inline u32 simd_movemask_msb_zero(SimdU32 x) {
    return simd_movemask_msb_one(x) ^ 0xFFu;
}
static inline u32 simd_msb_eq3_mask(SimdU32 sb0, SimdU32 q24, SimdU32 q25, SimdU32 q26) {
    SimdU32 t = ((sb0 ^ q24) | (sb0 ^ q25)) | (sb0 ^ q26);
    return simd_movemask_msb_zero(t);
}
static inline u32 simd_cmplt_u32_mask(SimdU32 a, SimdU32 b) {
    return neon_mask4_cmp(vcltq_u32(a.v0, b.v0))
         | (neon_mask4_cmp(vcltq_u32(a.v1, b.v1)) << 4);
}
static inline u32 simd_cmpneq_mask(SimdU32 a, SimdU32 b) {
    return 0xFFu ^ (neon_mask4_cmp(vceqq_u32(a.v0, b.v0))
                  | (neon_mask4_cmp(vceqq_u32(a.v1, b.v1)) << 4));
}
static inline SimdU32 simd_gt_bit6_vec(SimdU32 a, SimdU32 b) {
    uint32x4_t m = vdupq_n_u32(0x40u);
    return SimdU32{
        vandq_u32(vcgtq_u32(a.v0, b.v0), m),
        vandq_u32(vcgtq_u32(a.v1, b.v1), m)
    };
}
static inline void expand_qb_to_q8(const u32 * __restrict__ qb, u32 n_valid, u32 * __restrict__ q8_out) {
    static constexpr u32 kHi2[4] = {0u, 0x80u, 0x100u, 0x180u};
    const uint32x4_t hi2 = vld1q_u32(kHi2);
    u32 i = 0u;
    for (; i + 2u <= n_valid; i += 2u) {
        uint32x4_t v0 = vorrq_u32(vdupq_n_u32(qb[i]),      hi2);
        uint32x4_t v1 = vorrq_u32(vdupq_n_u32(qb[i + 1u]), hi2);
        vst1q_u32(q8_out + (i << 2),       v0);
        vst1q_u32(q8_out + (i << 2) + 4u,  v1);
    }
    for (; i < n_valid; i++) {
        vst1q_u32(q8_out + (i << 2), vorrq_u32(vdupq_n_u32(qb[i]), hi2));
    }
}

struct CompressPrep {
    uint8x16_t p0, p1;
    u32 off1;
    static inline CompressPrep make(u32 mask) {
        u32 m0 = mask & 0xFu;
        u32 m1 = (mask >> 4) & 0xFu;
        return CompressPrep{
            vld1q_u8(g_neon_compact4.perm[m0]),
            vld1q_u8(g_neon_compact4.perm[m1]),
            popcnt32(m0)
        };
    }
    inline void store(u32 *dst, SimdU32 x) const {
        vst1q_u32(dst,        vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(x.v0), p0)));
        vst1q_u32(dst + off1, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(x.v1), p1)));
    }
};

#else

static constexpr u32 SIMD_W = 1u;
static constexpr u32 SIMD_FULL_MASK = 1u;
static constexpr const char *SIMD_BACKEND = "cpu_scalar";

struct SimdU32 {
    u32 v;
    static inline SimdU32 set1(u32 x)                { return SimdU32{ x }; }
    static inline SimdU32 iota()                     { return SimdU32{ 0u }; }
    static inline SimdU32 loadu(const u32 *p)        { return SimdU32{ p[0] }; }
    static inline SimdU32 load_aligned(const u32 *p) { return SimdU32{ p[0] }; }
    inline void storeu(u32 *p) const                 { p[0] = v; }
    inline void store_aligned(u32 *p) const          { p[0] = v; }

    inline SimdU32 operator+(SimdU32 o) const { return SimdU32{ v + o.v }; }
    inline SimdU32 operator-(SimdU32 o) const { return SimdU32{ v - o.v }; }
    inline SimdU32 operator&(SimdU32 o) const { return SimdU32{ v & o.v }; }
    inline SimdU32 operator|(SimdU32 o) const { return SimdU32{ v | o.v }; }
    inline SimdU32 operator^(SimdU32 o) const { return SimdU32{ v ^ o.v }; }
};

template <int S> static inline SimdU32 simd_slli(SimdU32 x) { return SimdU32{ x.v << S }; }
template <int S> static inline SimdU32 simd_srli(SimdU32 x) { return SimdU32{ x.v >> S }; }
static inline SimdU32 simd_srai31(SimdU32 x) { return SimdU32{ (u32)((int32_t)x.v >> 31) }; }
static inline SimdU32 simd_andnot(SimdU32 a, SimdU32 b) { return SimdU32{ (~a.v) & b.v }; }
static inline SimdU32 simd_select(SimdU32 m, SimdU32 a, SimdU32 b) { return SimdU32{ (m.v & a.v) | ((~m.v) & b.v) }; }
template <int S> static inline SimdU32 simd_rotl(SimdU32 x) { return SimdU32{ rotl32(x.v, (unsigned)S) }; }
template <int S> static inline SimdU32 simd_rotr(SimdU32 x) { return SimdU32{ rotr32(x.v, (unsigned)S) }; }

static inline SimdU32 simd_F(SimdU32 b, SimdU32 c, SimdU32 d) { return SimdU32{ F_fn(b.v, c.v, d.v) }; }
static inline SimdU32 simd_F_const_cd(SimdU32 b, SimdU32 c, SimdU32 d, SimdU32) { return SimdU32{ F_fn(b.v, c.v, d.v) }; }
static inline SimdU32 simd_G(SimdU32 b, SimdU32 c, SimdU32 d) { return SimdU32{ G_fn(b.v, c.v, d.v) }; }
static inline SimdU32 simd_G_const_cd(SimdU32 b, SimdU32 c, SimdU32 d, SimdU32) { return SimdU32{ G_fn(b.v, c.v, d.v) }; }
static inline SimdU32 simd_H(SimdU32 b, SimdU32 c, SimdU32 d) { return SimdU32{ H_fn(b.v, c.v, d.v) }; }
static inline SimdU32 simd_I(SimdU32 b, SimdU32 c, SimdU32 d) { return SimdU32{ I_fn(b.v, c.v, d.v) }; }
static inline u32 simd_movemask_msb_one(SimdU32 x)  { return ((int)x.v < 0) ? 1u : 0u; }
static inline u32 simd_movemask_msb_zero(SimdU32 x) { return ((int)x.v >= 0) ? 1u : 0u; }
static inline u32 simd_msb_eq3_mask(SimdU32 sb0, SimdU32 q24, SimdU32 q25, SimdU32 q26) {
    return msb_eq3_bit(sb0.v, q24.v, q25.v, q26.v);
}
static inline u32 simd_cmplt_u32_mask(SimdU32 a, SimdU32 b) { return (a.v < b.v) ? 1u : 0u; }
static inline u32 simd_cmpneq_mask(SimdU32 a, SimdU32 b)    { return (a.v != b.v) ? 1u : 0u; }
static inline SimdU32 simd_gt_bit6_vec(SimdU32 a, SimdU32 b) { return SimdU32{ (a.v > b.v) ? 0x40u : 0u }; }
static inline void expand_qb_to_q8(const u32 * __restrict__ qb, u32 n_valid, u32 * __restrict__ q8_out) {
    for (u32 i = 0u; i < n_valid; i++) {
        u32 v = qb[i], base = i << 2;
        q8_out[base + 0u] = v;
        q8_out[base + 1u] = v | 0x080u;
        q8_out[base + 2u] = v | 0x100u;
        q8_out[base + 3u] = v | 0x180u;
    }
}

struct CompressPrep {
    u32 m;
    static inline CompressPrep make(u32 mask) { return CompressPrep{ mask & 1u }; }
    inline void store(u32 *dst, SimdU32 x) const { if (m) dst[0] = x.v; }
};

#endif

#if !(defined(__AVX2__) && !(defined(__AVX512F__) && defined(__AVX512VL__)))
static void init_simd_tables() {}
#endif

/* ============================================================================
 * Problem Params, TargetSet, and Result Counters (result schema)
 * ============================================================================ */
struct Params {
    int K, n_tbits, contig_tbits;
    int fast_r1, fast_interval;
    int t_abort, v0_count;
    u32 n_var;
    u32 tbits_mask;
    u8 tbits[32];
    u32 H1[4], H2[4];
    u32 base_q1[20], base_q2[20]; /* +4 offset */
    u32 M_pre[16];
    u32 base_q8, q8_hi, C8, C9, C11, need_x11_bit9;
    u32 q1_6, q1_7, q1_9, q1_10;
    u32 k27_sub_C8;
    u32 w16, w17, w19, w20, w21, w23;
    u32 w26, w29, w30;
    u32 r3_w32, r3_w36, r3_w37, r3_w38, r3_w39, r3_w41, r3_w42, r3_w43, r3_w47;
    u32 r4_w48, r4_w49, r4_w51, r4_w53, r4_w55, r4_w58, r4_w60, r4_w62;
    int n_ex_loop;
    int n_pf_lo;
    int n_pf_hi;
    int fix27_mode; /* 0=none, 1=bit-18 dual-quadrant, 2=bit-9 fallback */
    u32 min_pairs;
    u32 pf_margin;
    u32 pf_range;
    u32 ex_lo_bit0, ex_lo_bit1;
    u32 ex_hi_bit0, ex_hi_bit1;
    u64 ex_dm0_pack, ex_dm9_pack;
    u32 ht_mask;
    u64 bloom64;
    u64 v0_bloom64;
    u32 v0_list[32];
};

struct TargetSlot { u32 a, b, c, d; u8 used; };

struct TargetSet {
    TargetSlot *slots;
    size_t cap;
    size_t count;
    u64 bloom64;
    u64 v0_bloom64;
    int v0_count;
    u32 v0_list[32];
    int t_abort;
};

struct ThreadStats {
    u64 tot_s48        = 0ULL;
    u64 tot_r12_steps  = 0ULL;
    u64 tot_r4_steps   = 0ULL;
    u64 tot_dev_checks = 0ULL;
};

struct SharedJob {
    const Params *P;
    const TargetSet *ts;
    u64 seed;
    std::atomic<u64> next_chunk{0};
    std::atomic<int> stop_flag{0};
    std::atomic<int> found{0};
    u32 M[16];
    u32 v[4];
};

static int is_safe_v0_ge57(u32 v0) {
    switch (v0) {
        case 0x80000000u:
        case 0x7fffffe0u: case 0x80000020u:
        case 0x80100000u: case 0x7ff00000u:
        case 0x83f00000u: case 0x7c100000u:
        case 0x7fefffe0u: case 0x80100020u:
        case 0x7ff00020u: case 0x800fffe0u:
        case 0x84100000u: case 0x7bf00000u:
        case 0x88100000u: case 0x87f00000u:
        case 0x77f00000u: case 0x78100000u:
        case 0x7fffc000u: case 0x80004000u:
        case 0x7ff04000u: case 0x800fc000u:
        case 0x7fe04000u: case 0x801fc000u:
        case 0x7fffbfe0u: case 0x80003fe0u:
        case 0x80004020u: case 0x7fffc020u:
        case 0x7ffffe00u: case 0x80000200u:
        case 0x80007e00u: case 0xfffffe00u:
        case 0x7fff8200u: case 0x00000200u:
        case 0x40000200u: case 0xbffffe00u:
        case 0x3fff8200u:
            return 1;
        default:
            return 0;
    }
}

static int build_targets_set(const u32 (*arr)[4], size_t n, TargetSet *ts) {
    memset(ts, 0, sizeof(*ts));
    if (n == 0) return 0;
    size_t hcap = 16;
    while (hcap < 4 * n) hcap <<= 1;
    TargetSlot *slots = (TargetSlot *)calloc(hcap, sizeof(TargetSlot));
    if (!slots) return 0;
    size_t mask = hcap - 1;
    u64 bloom64 = 0ULL;
    u64 v0_bloom64 = 0ULL;
    int all_v0_ge57 = 1;
    int v0_cnt = 0;
    u32 v0_list[32];
    memset(v0_list, 0, sizeof(v0_list));

    for (size_t i = 0; i < n; i++) {
        u32 a = arr[i][0], b = arr[i][1], c = arr[i][2], d = arr[i][3];
        if (!is_safe_v0_ge57(a)) all_v0_ge57 = 0;
        v0_bloom64 |= v0_bloom_mask(a);
        if (v0_cnt <= 32) {
            int seen = 0;
            for (int j = 0; j < v0_cnt && j < 32; j++) {
                if (v0_list[j] == a) { seen = 1; break; }
            }
            if (!seen) {
                if (v0_cnt < 32) v0_list[v0_cnt] = a;
                v0_cnt++;
            }
        }
        u64 hv = hash4(a, b, c, d);
        bloom64 |= bloom64_mask(hv);
        size_t idx = (size_t)hv & mask;
        while (slots[idx].used) idx = (idx + 1) & mask;
        slots[idx].a = a; slots[idx].b = b; slots[idx].c = c; slots[idx].d = d;
        slots[idx].used = 1;
    }

    ts->slots = slots;
    ts->cap = hcap;
    ts->count = n;
    ts->bloom64 = bloom64;
    ts->v0_bloom64 = v0_bloom64;
    ts->v0_count = v0_cnt;
    memcpy(ts->v0_list, v0_list, sizeof(v0_list));
    ts->t_abort = all_v0_ge57 ? 56 : 55;
    return 1;
}

static inline int ht_contains_host(const TargetSlot *slots, size_t cap, u32 a, u32 b, u32 c, u32 d) {
    size_t mask = cap - 1;
    size_t idx = (size_t)hash4(a, b, c, d) & mask;
    for (;;) {
        if (!slots[idx].used) return 0;
        if (slots[idx].a == a && slots[idx].b == b && slots[idx].c == c && slots[idx].d == d) return 1;
        idx = (idx + 1) & mask;
    }
}

static inline int ht_contains_bloom(const Params &P, const TargetSlot *slots,
                                    u32 a, u32 b, u32 c, u32 d) {
    u64 hv = hash4(a, b, c, d);
    u64 bm = bloom64_mask(hv);
    if ((P.bloom64 & bm) != bm) return 0;
    u32 mask = P.ht_mask;
    u32 idx = (u32)hv & mask;
    for (;;) {
        if (!slots[idx].used) return 0;
        if (slots[idx].a == a && slots[idx].b == b && slots[idx].c == c && slots[idx].d == d) return 1;
        idx = (idx + 1u) & mask;
    }
}

static int verify_M_full_host(const u32 H1[4], const u32 H2[4], const u32 M[16],
                              const TargetSlot *slots, size_t cap, u32 v_out[4]) {
    u32 o1[4], o2[4];
    md5_compress_scalar(H1, M, o1);
    md5_compress_scalar(H2, M, o2);
    u32 v[4] = {
        (o2[0] - o1[0]) - (H2[0] - H1[0]),
        (o2[1] - o1[1]) - (H2[1] - H1[1]),
        (o2[2] - o1[2]) - (H2[2] - H1[2]),
        (o2[3] - o1[3]) - (H2[3] - H1[3]),
    };
    if (ht_contains_host(slots, cap, v[0], v[1], v[2], v[3])) {
        memcpy(v_out, v, sizeof(v));
        return 1;
    }
    return 0;
}

static void md5_compress_check_worker(const Params &P, const TargetSlot *slots,
                                      u32 m8, u32 m9, u32 m10, u32 m11,
                                      u32 m12, u32 m13, u32 m14, u32 m15,
                                      SharedJob &job, ThreadStats &st) {
    st.tot_dev_checks++;
    u32 curM[16];
    for (int i = 0; i < 8; i++) curM[i] = P.M_pre[i];
    curM[8] = m8; curM[9] = m9; curM[10] = m10; curM[11] = m11;
    curM[12] = m12; curM[13] = m13; curM[14] = m14; curM[15] = m15;

    u32 o1[4], o2[4];
    md5_compress_scalar(P.H1, curM, o1);
    md5_compress_scalar(P.H2, curM, o2);
    u32 dv[4] = {
        (o2[0] - o1[0]) - (P.H2[0] - P.H1[0]),
        (o2[1] - o1[1]) - (P.H2[1] - P.H1[1]),
        (o2[2] - o1[2]) - (P.H2[2] - P.H1[2]),
        (o2[3] - o1[3]) - (P.H2[3] - P.H1[3]),
    };
    if (ht_contains_bloom(P, slots, dv[0], dv[1], dv[2], dv[3])) {
        int expected = 0;
        if (job.found.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            for (int i = 0; i < 16; i++) job.M[i] = curM[i];
            for (int i = 0; i < 4; i++) job.v[i] = dv[i];
            job.stop_flag.store(1, std::memory_order_release);
        }
    }
}

static int check_q8_mask_valid(int K, const u32 *q1, const u32 *q2, const u32 *M_pre,
                               u32 C8, u32 C9, u32 delta_mask, u64 *steps_out) {
    u32 tq8 = q1[8] ^ delta_mask;
    u32 tm8 = rotr32(tq8 - q1[7], 7) - C8;
    u32 tm9 = rotr32(q1[9] - tq8, 12) - C9 - F_fn(tq8, q1[7], q1[6]);
    u32 a1 = q1[4], b1 = q1[7], c1 = q1[6], d1 = q1[5];
    u32 a2 = q2[4], b2 = q2[7], c2 = q2[6], d2 = q2[5];
    for (int t = 8; t < K; t++) {
        u32 mt = (t == 8) ? tm8 : (t == 9) ? tm9 : M_pre[t];
        u32 nb1 = b1 + rotl32(a1 + F_fn(b1, c1, d1) + mt + H_MD5_K[t], H_MD5_S[t]);
        u32 nb2 = b2 + rotl32(a2 + F_fn(b2, c2, d2) + mt + H_MD5_K[t], H_MD5_S[t]);
        if (steps_out) *steps_out += 2ULL;
        a1 = d1; d1 = c1; c1 = b1; b1 = nb1;
        a2 = d2; d2 = c2; c2 = b2; b2 = nb2;
        if (t == 8) { if (nb1 != tq8 || nb2 != tq8) return 0; }
        else { if (nb1 != q1[t] || nb2 != q2[t]) return 0; }
    }
    return 1;
}

/* ============================================================================
 * Round 3 & Round 4 Evaluation Helpers (SIMD + Scalar)
 * ============================================================================ */
static inline void r3_step_s(u32 &a, u32 &b, u32 &c, u32 &d, u32 w, unsigned s) {
    u32 nb = b + rotl32((a + w) + H_fn(b, c, d), s);
    a = d; d = c; c = b; b = nb;
}
static inline void r4_step1_s(u32 &a, u32 &b, u32 &c, u32 &d, u32 w, unsigned s) {
    u32 nb = b + rotl32((a + w) + I_fn(b, c, d), s);
    a = d; d = c; c = b; b = nb;
}
static inline void r4_step2_s(u32 &a1, u32 &b1, u32 &c1, u32 &d1,
                              u32 &a2, u32 &b2, u32 &c2, u32 &d2,
                              u32 w, unsigned s) {
    u32 nb1 = b1 + rotl32((a1 + w) + I_fn(b1, c1, d1), s);
    u32 nb2 = b2 + rotl32((a2 + w) + I_fn(b2, c2, d2), s);
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1;
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2;
}

template <int S>
static inline void r3_step(SimdU32 &a0, SimdU32 &b0, SimdU32 &c0, SimdU32 &d0, SimdU32 w0,
                              SimdU32 &a1, SimdU32 &b1, SimdU32 &c1, SimdU32 &d1, SimdU32 w1) {
    SimdU32 t0 = (a0 + w0) + simd_H(b0, c0, d0);
    SimdU32 t1 = (a1 + w1) + simd_H(b1, c1, d1);
    SimdU32 nb0 = b0 + simd_rotl<S>(t0);
    SimdU32 nb1 = b1 + simd_rotl<S>(t1);
    a0 = d0; d0 = c0; c0 = b0; b0 = nb0;
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1;
}

template <int S>
static inline void r4_step1_v(SimdU32 &a, SimdU32 &b, SimdU32 &c, SimdU32 &d, SimdU32 w) {
    SimdU32 nb = b + simd_rotl<S>((a + w) + simd_I(b, c, d));
    a = d; d = c; c = b; b = nb;
}

static void eval_r4_tail_scalar(const Params &P, const TargetSlot *slots,
                                u32 a1, u32 b1, u32 c1, u32 d1,
                                u32 m8, u32 m9, u32 m10, u32 m11,
                                u32 m12, u32 m13, u32 m14, u32 m15,
                                SharedJob &job, ThreadStats &st) {
    const u32 MSB = 0x80000000u;
    u32 a2 = a1 ^ MSB, b2 = b1 ^ MSB, c2 = c1 ^ MSB, d2 = d1 ^ MSB;

    if (P.t_abort < 56) {
        r4_step2_s(a1,b1,c1,d1, a2,b2,c2,d2, m8 + 0x6fa87e4fu, 6);
        st.tot_r4_steps += 2ULL;
    }
    r4_step2_s(a1,b1,c1,d1, a2,b2,c2,d2, m15 + 0xfe2ce6e0u, 10);
    r4_step2_s(a1,b1,c1,d1, a2,b2,c2,d2, P.r4_w58,          15);
    r4_step2_s(a1,b1,c1,d1, a2,b2,c2,d2, m13 + 0x4e0811a1u, 21);
    r4_step2_s(a1,b1,c1,d1, a2,b2,c2,d2, P.r4_w60,           6);
    st.tot_r4_steps += 8ULL;

    u32 v0 = b2 - b1;
    u64 vm = v0_bloom_mask(v0);
    if ((P.v0_bloom64 & vm) != vm) return;
    if (P.v0_count <= 32) {
        int v0_ok = 0;
        for (int i = 0; i < P.v0_count; i++) {
            if (P.v0_list[i] == v0) { v0_ok = 1; break; }
        }
        if (!v0_ok) return;
    }

    r4_step2_s(a1,b1,c1,d1, a2,b2,c2,d2, m11 + 0xbd3af235u, 10);
    r4_step2_s(a1,b1,c1,d1, a2,b2,c2,d2, P.r4_w62,          15);
    r4_step2_s(a1,b1,c1,d1, a2,b2,c2,d2, m9  + 0xeb86d391u, 21);
    st.tot_r4_steps += 6ULL;

    if (ht_contains_bloom(P, slots, a2 - a1, b2 - b1, c2 - c1, d2 - d1)) {
        md5_compress_check_worker(P, slots, m8, m9, m10, m11, m12, m13, m14, m15, job, st);
    }
}

static inline void eval_r4_from50_scalar(const Params &P, const TargetSlot *slots,
                                         u32 a1, u32 b1, u32 c1, u32 d1,
                                         u32 m8, u32 m9, u32 m10, u32 m11,
                                         u32 m12, u32 m13, u32 m14, u32 m15,
                                         SharedJob &job, ThreadStats &st) {
    r4_step1_s(a1,b1,c1,d1, m14 + 0xab9423a7u, 15); st.tot_r4_steps++;
    if ((int)(b1 ^ d1) < 0) return;
    r4_step1_s(a1,b1,c1,d1, P.r4_w51,          21); st.tot_r4_steps++;
    if ((int)(b1 ^ d1) < 0) return;
    r4_step1_s(a1,b1,c1,d1, m12 + 0x655b59c3u,  6); st.tot_r4_steps++;
    if ((int)(b1 ^ d1) < 0) return;
    r4_step1_s(a1,b1,c1,d1, P.r4_w53,          10); st.tot_r4_steps++;
    if ((int)(b1 ^ d1) < 0) return;
    r4_step1_s(a1,b1,c1,d1, m10 + 0xffeff47du, 15); st.tot_r4_steps++;
    if ((int)(b1 ^ d1) < 0) return;
    r4_step1_s(a1,b1,c1,d1, P.r4_w55,          21); st.tot_r4_steps++;
    if (P.t_abort >= 56) {
        if ((int)(b1 ^ d1) < 0) return;
        r4_step1_s(a1,b1,c1,d1, m8 + 0x6fa87e4fu, 6); st.tot_r4_steps++;
    }
    eval_r4_tail_scalar(P, slots, a1, b1, c1, d1, m8, m9, m10, m11, m12, m13, m14, m15, job, st);
}

static inline void eval_r4_from48_scalar(const Params &P, const TargetSlot *slots,
                                         u32 a1, u32 b1, u32 c1, u32 d1,
                                         u32 m8, u32 m9, u32 m10, u32 m11,
                                         u32 m12, u32 m13, u32 m14, u32 m15,
                                         SharedJob &job, ThreadStats &st) {
    r4_step1_s(a1,b1,c1,d1, P.r4_w48, 6); st.tot_r4_steps++;
    if ((int)(b1 ^ d1) < 0) return;
    r4_step1_s(a1,b1,c1,d1, P.r4_w49, 10); st.tot_r4_steps++;
    if ((int)(b1 ^ d1) < 0) return;
    eval_r4_from50_scalar(P, slots, a1, b1, c1, d1, m8, m9, m10, m11, m12, m13, m14, m15, job, st);
}

static void eval_r3_r4_scalar(const Params &P, const TargetSlot *slots,
                              u32 a1, u32 b1, u32 c1, u32 d1,
                              u32 m8, u32 m9, u32 m10, u32 m11,
                              u32 m12, u32 m13, u32 m14, u32 m15,
                              SharedJob &job, ThreadStats &st) {
    r3_step_s(a1,b1,c1,d1, P.r3_w32,          4);
    r3_step_s(a1,b1,c1,d1, m8  + 0x8771f681u, 11);
    r3_step_s(a1,b1,c1,d1, m11 + 0x6d9d6122u, 16);
    r3_step_s(a1,b1,c1,d1, m14 + 0xfde5380cu, 23);
    r3_step_s(a1,b1,c1,d1, P.r3_w36,          4);
    r3_step_s(a1,b1,c1,d1, P.r3_w37,         11);
    r3_step_s(a1,b1,c1,d1, P.r3_w38,         16);
    r3_step_s(a1,b1,c1,d1, m10 + 0xbebfbc70u, 23);
    r3_step_s(a1,b1,c1,d1, m13 + 0x289b7ec6u,  4);
    r3_step_s(a1,b1,c1,d1, P.r3_w41,         11);
    r3_step_s(a1,b1,c1,d1, P.r3_w42,         16);
    r3_step_s(a1,b1,c1,d1, P.r3_w43,         23);
    r3_step_s(a1,b1,c1,d1, m9  + 0xd9d4d039u,  4);
    r3_step_s(a1,b1,c1,d1, m12 + 0xe6db99e5u, 11);
    r3_step_s(a1,b1,c1,d1, m15 + 0x1fa27cf8u, 16);
    r3_step_s(a1,b1,c1,d1, P.r3_w47,         23);

    if ((int)(b1 ^ d1) < 0) return;
    eval_r4_from48_scalar(P, slots, a1, b1, c1, d1, m8, m9, m10, m11, m12, m13, m14, m15, job, st);
}

/* ============================================================================
 * Zero-Alias, Fused Batched L1-Resident SIMD Stage Passes (t=24..30)
 * ============================================================================ */

/* Fused Pass 1: t=24..28 (eliminates b27 & b28 intermediate buffers and compactions!) */
template <int FIX27_MODE, bool ALLOW_RETRY>
static inline void pass_t24_28_fused(
    const u32 * __restrict__ q8_in, u32 n_in,
    u32 q1_9, u32 q1_7, u32 q1_6, u32 sb0, u32 sc0,
    u32 u14, u32 u13, u32 u11, u32 u15, u32 u12,
    u32 * __restrict__ o_q8, u32 * __restrict__ o_q25,
    u32 * __restrict__ o_q26, u32 * __restrict__ o_q27, u32 * __restrict__ o_q28,
    u32 &n_out, u32 * __restrict__ retry_out, u32 &n_retry)
{
    u32 k = 0u;
    const u32 m2_r27 = (FIX27_MODE == 2 && ALLOW_RETRY) ? ((sc0 >> 2) & 1u) : 0u;
    const u32 m2_r28 = (FIX27_MODE == 2 && ALLOW_RETRY) ? (1u ^ m2_r27) : 0u;

    if constexpr (SIMD_W > 1u) {
        const SimdU32 v_q1_9 = SimdU32::set1(q1_9);
        const SimdU32 v_q1_7 = SimdU32::set1(q1_7);
        const SimdU32 v_q1_6 = SimdU32::set1(q1_6);
        const SimdU32 v_q7x6 = SimdU32::set1(q1_7 ^ q1_6);
        const SimdU32 v_sb0  = SimdU32::set1(sb0);
        const SimdU32 v_sc0  = SimdU32::set1(sc0);
        const SimdU32 v_ncb  = SimdU32::set1((~sc0) & sb0);
        const SimdU32 v_u14  = SimdU32::set1(u14);
        const SimdU32 v_u13  = SimdU32::set1(u13);
        const SimdU32 v_u11  = SimdU32::set1(u11);
        const SimdU32 v_u15  = SimdU32::set1(u15);
        const SimdU32 v_u12  = SimdU32::set1(u12);
        const SimdU32 v_f18  = SimdU32::set1(1u << 18);
        const SimdU32 v_f9   = SimdU32::set1(1u << 9);
        (void)v_f18; (void)v_f9;

#if !defined(__aarch64__) && !defined(_M_ARM64)
        for (; k + 2u * SIMD_W <= n_in; k += 2u * SIMD_W) {
            SimdU32 q8_0 = SimdU32::loadu(q8_in + k);
            SimdU32 q8_1 = SimdU32::loadu(q8_in + k + SIMD_W);

            SimdU32 q24_0 = v_sb0 + simd_rotl<5>((v_u14 - simd_F_const_cd(q8_0, v_q1_7, v_q1_6, v_q7x6)) + simd_rotr<12>(v_q1_9 - q8_0));
            SimdU32 q24_1 = v_sb0 + simd_rotl<5>((v_u14 - simd_F_const_cd(q8_1, v_q1_7, v_q1_6, v_q7x6)) + simd_rotr<12>(v_q1_9 - q8_1));

            SimdU32 q25_0 = q24_0 + simd_rotl<9>(simd_G_const_cd(q24_0, v_sb0, v_sc0, v_ncb) + v_u13);
            SimdU32 q25_1 = q24_1 + simd_rotl<9>(simd_G_const_cd(q24_1, v_sb0, v_sc0, v_ncb) + v_u13);

            SimdU32 q26_0 = q25_0 + simd_rotl<14>(simd_G(q25_0, q24_0, v_sb0) + v_u11);
            SimdU32 q26_1 = q25_1 + simd_rotl<14>(simd_G(q25_1, q24_1, v_sb0) + v_u11);

            SimdU32 q27_0 = q26_0 + simd_rotl<20>((v_u15 + simd_rotr<7>(q8_0 - v_q1_7)) + simd_G(q26_0, q25_0, q24_0));
            SimdU32 q27_1 = q26_1 + simd_rotl<20>((v_u15 + simd_rotr<7>(q8_1 - v_q1_7)) + simd_G(q26_1, q25_1, q24_1));

            SimdU32 q28_0 = q27_0 + simd_rotl<5>((q24_0 + v_u12) + simd_G(q27_0, q26_0, q25_0));
            SimdU32 q28_1 = q27_1 + simd_rotl<5>((q24_1 + v_u12) + simd_G(q27_1, q26_1, q25_1));

            if constexpr (ALLOW_RETRY) {
                u32 m24_0 = simd_msb_eq3_mask(v_sb0, q24_0, q25_0, q26_0);
                u32 m24_1 = simd_msb_eq3_mask(v_sb0, q24_1, q25_1, q26_1);
                u32 ok27_0 = simd_movemask_msb_zero(q27_0 ^ q26_0);
                u32 ok27_1 = simd_movemask_msb_zero(q27_1 ^ q26_1);

                if constexpr (FIX27_MODE == 1) {
                    u32 rm0 = m24_0 & (ok27_0 ^ simd_movemask_msb_one(simd_slli<20>(q26_0 ^ q25_0)));
                    CompressPrep::make(rm0).store(retry_out + n_retry, q8_0 ^ v_f18);
                    n_retry += popcnt32(rm0);
                    u32 rm1 = m24_1 & (ok27_1 ^ simd_movemask_msb_one(simd_slli<20>(q26_1 ^ q25_1)));
                    CompressPrep::make(rm1).store(retry_out + n_retry, q8_1 ^ v_f18);
                    n_retry += popcnt32(rm1);
                } else if constexpr (FIX27_MODE == 2) {
                    if (m2_r27) {
                        u32 rm0 = m24_0 & (~ok27_0 & SIMD_FULL_MASK);
                        CompressPrep::make(rm0).store(retry_out + n_retry, q8_0 ^ v_f9);
                        n_retry += popcnt32(rm0);
                        u32 rm1 = m24_1 & (~ok27_1 & SIMD_FULL_MASK);
                        CompressPrep::make(rm1).store(retry_out + n_retry, q8_1 ^ v_f9);
                        n_retry += popcnt32(rm1);
                    }
                }

                u32 ok0 = m24_0 & ok27_0 & simd_movemask_msb_zero(q28_0 ^ q27_0);
                {
                    CompressPrep cp0 = CompressPrep::make(ok0);
                    u32 pc0 = popcnt32(ok0);
                    if constexpr (FIX27_MODE == 2) {
                        if (m2_r28) { cp0.store(retry_out + n_retry, q8_0 ^ v_f9); n_retry += pc0; }
                    }
                    cp0.store(o_q8  + n_out, q8_0);
                    cp0.store(o_q25 + n_out, q25_0);
                    cp0.store(o_q26 + n_out, q26_0);
                    cp0.store(o_q27 + n_out, q27_0);
                    cp0.store(o_q28 + n_out, q28_0);
                    n_out += pc0;
                }
                u32 ok1 = m24_1 & ok27_1 & simd_movemask_msb_zero(q28_1 ^ q27_1);
                {
                    CompressPrep cp1 = CompressPrep::make(ok1);
                    u32 pc1 = popcnt32(ok1);
                    if constexpr (FIX27_MODE == 2) {
                        if (m2_r28) { cp1.store(retry_out + n_retry, q8_1 ^ v_f9); n_retry += pc1; }
                    }
                    cp1.store(o_q8  + n_out, q8_1);
                    cp1.store(o_q25 + n_out, q25_1);
                    cp1.store(o_q26 + n_out, q26_1);
                    cp1.store(o_q27 + n_out, q27_1);
                    cp1.store(o_q28 + n_out, q28_1);
                    n_out += pc1;
                }
            } else {
                SimdU32 d0 = ((v_sb0 ^ q24_0) | (v_sb0 ^ q25_0)) | ((v_sb0 ^ q26_0) | (v_sb0 ^ q27_0)) | (v_sb0 ^ q28_0);
                SimdU32 d1 = ((v_sb0 ^ q24_1) | (v_sb0 ^ q25_1)) | ((v_sb0 ^ q26_1) | (v_sb0 ^ q27_1)) | (v_sb0 ^ q28_1);
                u32 ok0 = simd_movemask_msb_zero(d0);
                {
                    CompressPrep cp0 = CompressPrep::make(ok0);
                    cp0.store(o_q8  + n_out, q8_0);
                    cp0.store(o_q25 + n_out, q25_0);
                    cp0.store(o_q26 + n_out, q26_0);
                    cp0.store(o_q27 + n_out, q27_0);
                    cp0.store(o_q28 + n_out, q28_0);
                    n_out += popcnt32(ok0);
                }
                u32 ok1 = simd_movemask_msb_zero(d1);
                {
                    CompressPrep cp1 = CompressPrep::make(ok1);
                    cp1.store(o_q8  + n_out, q8_1);
                    cp1.store(o_q25 + n_out, q25_1);
                    cp1.store(o_q26 + n_out, q26_1);
                    cp1.store(o_q27 + n_out, q27_1);
                    cp1.store(o_q28 + n_out, q28_1);
                    n_out += popcnt32(ok1);
                }
            }
        }
#endif

        for (; k + SIMD_W <= n_in; k += SIMD_W) {
            SimdU32 q8  = SimdU32::loadu(q8_in + k);
            SimdU32 q24 = v_sb0 + simd_rotl<5>((v_u14 - simd_F_const_cd(q8, v_q1_7, v_q1_6, v_q7x6)) + simd_rotr<12>(v_q1_9 - q8));
            SimdU32 q25 = q24 + simd_rotl<9>(simd_G_const_cd(q24, v_sb0, v_sc0, v_ncb) + v_u13);
            SimdU32 q26 = q25 + simd_rotl<14>(simd_G(q25, q24, v_sb0) + v_u11);
            SimdU32 q27 = q26 + simd_rotl<20>((v_u15 + simd_rotr<7>(q8 - v_q1_7)) + simd_G(q26, q25, q24));
            SimdU32 q28 = q27 + simd_rotl<5>((q24 + v_u12) + simd_G(q27, q26, q25));

            u32 ok;
            if constexpr (ALLOW_RETRY) {
                u32 m24 = simd_msb_eq3_mask(v_sb0, q24, q25, q26);
                u32 ok27 = simd_movemask_msb_zero(q27 ^ q26);
                if constexpr (FIX27_MODE == 1) {
                    u32 rm = m24 & (ok27 ^ simd_movemask_msb_one(simd_slli<20>(q26 ^ q25)));
                    CompressPrep::make(rm).store(retry_out + n_retry, q8 ^ v_f18);
                    n_retry += popcnt32(rm);
                } else if constexpr (FIX27_MODE == 2) {
                    if (m2_r27) {
                        u32 rm = m24 & (~ok27 & SIMD_FULL_MASK);
                        CompressPrep::make(rm).store(retry_out + n_retry, q8 ^ v_f9);
                        n_retry += popcnt32(rm);
                    }
                }
                ok = m24 & ok27 & simd_movemask_msb_zero(q28 ^ q27);
            } else {
                SimdU32 d = ((v_sb0 ^ q24) | (v_sb0 ^ q25)) | ((v_sb0 ^ q26) | (v_sb0 ^ q27)) | (v_sb0 ^ q28);
                ok = simd_movemask_msb_zero(d);
            }
            {
                CompressPrep cp = CompressPrep::make(ok);
                u32 pc = popcnt32(ok);
                if constexpr (FIX27_MODE == 2 && ALLOW_RETRY) {
                    if (m2_r28) { cp.store(retry_out + n_retry, q8 ^ v_f9); n_retry += pc; }
                }
                cp.store(o_q8  + n_out, q8);
                cp.store(o_q25 + n_out, q25);
                cp.store(o_q26 + n_out, q26);
                cp.store(o_q27 + n_out, q27);
                cp.store(o_q28 + n_out, q28);
                n_out += pc;
            }
        }
    }

    /* 100% branchless scalar tail */
    for (; k < n_in; k++) {
        u32 q8  = q8_in[k];
        u32 q24 = sb0 + rotl32((u14 - F_fn(q8, q1_7, q1_6)) + rotr32(q1_9 - q8, 12), 5);
        u32 q25 = q24 + rotl32(G_fn(q24, sb0, sc0) + u13, 9);
        u32 q26 = q25 + rotl32(G_fn(q25, q24, sb0) + u11, 14);
        u32 q27 = q26 + rotl32((u15 + rotr32(q8 - q1_7, 7)) + G_fn(q26, q25, q24), 20);
        u32 q28 = q27 + rotl32((q24 + u12) + G_fn(q27, q26, q25), 5);
        u32 ok24 = msb_eq3_bit(sb0, q24, q25, q26);
        u32 ok27 = (~(q27 ^ q26)) >> 31;
        u32 ok28 = ok24 & ok27 & ((~(q28 ^ q27)) >> 31);
        if constexpr (FIX27_MODE == 1 && ALLOW_RETRY) {
            u32 c11 = ((q26 ^ q25) >> 11) & 1u;
            u32 do_r = ok24 & (ok27 ^ c11);
            retry_out[n_retry] = q8 ^ (1u << 18);
            n_retry += do_r;
        } else if constexpr (FIX27_MODE == 2 && ALLOW_RETRY) {
            u32 do_r = (m2_r27 & ok24 & (1u ^ ok27)) | (m2_r28 & ok28);
            retry_out[n_retry] = q8 ^ (1u << 9);
            n_retry += do_r;
        }
        o_q8[n_out]  = q8;
        o_q25[n_out] = q25;
        o_q26[n_out] = q26;
        o_q27[n_out] = q27;
        o_q28[n_out] = q28;
        n_out += ok28;
    }
    (void)sc0; (void)retry_out; (void)n_retry; (void)m2_r27; (void)m2_r28;
}

/* Fused Pass 2: t=29..30 (2x-unrolled SIMD, eliminates b30 intermediate buffer & compaction!) */
static inline u32 pass_t29_30_fused(
    const u32 * __restrict__ i_q8, const u32 * __restrict__ i_q25,
    const u32 * __restrict__ i_q26, const u32 * __restrict__ i_q27,
    const u32 * __restrict__ i_q28, u32 n_in, u32 w29, u32 w30,
    u32 * __restrict__ o_q8, u32 * __restrict__ o_q27,
    u32 * __restrict__ o_q28, u32 * __restrict__ o_q29, u32 * __restrict__ o_q30)
{
    u32 n_out = 0u;
    u32 k = 0u;

    if constexpr (SIMD_W > 1u) {
        const SimdU32 v_w29 = SimdU32::set1(w29);
        const SimdU32 v_w30 = SimdU32::set1(w30);

#if !defined(__aarch64__) && !defined(_M_ARM64)
        for (; k + 2u * SIMD_W <= n_in; k += 2u * SIMD_W) {
            SimdU32 q8_0  = SimdU32::loadu(i_q8  + k);
            SimdU32 q25_0 = SimdU32::loadu(i_q25 + k);
            SimdU32 q26_0 = SimdU32::loadu(i_q26 + k);
            SimdU32 q27_0 = SimdU32::loadu(i_q27 + k);
            SimdU32 q28_0 = SimdU32::loadu(i_q28 + k);

            SimdU32 q8_1  = SimdU32::loadu(i_q8  + k + SIMD_W);
            SimdU32 q25_1 = SimdU32::loadu(i_q25 + k + SIMD_W);
            SimdU32 q26_1 = SimdU32::loadu(i_q26 + k + SIMD_W);
            SimdU32 q27_1 = SimdU32::loadu(i_q27 + k + SIMD_W);
            SimdU32 q28_1 = SimdU32::loadu(i_q28 + k + SIMD_W);

            SimdU32 q29_0 = q28_0 + simd_rotl<9>((q25_0 + v_w29) + simd_G(q28_0, q27_0, q26_0));
            SimdU32 q29_1 = q28_1 + simd_rotl<9>((q25_1 + v_w29) + simd_G(q28_1, q27_1, q26_1));

            SimdU32 q30_0 = q29_0 + simd_rotl<14>((q26_0 + v_w30) + simd_G(q29_0, q28_0, q27_0));
            SimdU32 q30_1 = q29_1 + simd_rotl<14>((q26_1 + v_w30) + simd_G(q29_1, q28_1, q27_1));

            u32 ok0 = simd_movemask_msb_zero((q29_0 ^ q28_0) | (q30_0 ^ q29_0));
            {
                CompressPrep cp0 = CompressPrep::make(ok0);
                cp0.store(o_q8  + n_out, q8_0);
                cp0.store(o_q27 + n_out, q27_0);
                cp0.store(o_q28 + n_out, q28_0);
                cp0.store(o_q29 + n_out, q29_0);
                cp0.store(o_q30 + n_out, q30_0);
                n_out += popcnt32(ok0);
            }
            u32 ok1 = simd_movemask_msb_zero((q29_1 ^ q28_1) | (q30_1 ^ q29_1));
            {
                CompressPrep cp1 = CompressPrep::make(ok1);
                cp1.store(o_q8  + n_out, q8_1);
                cp1.store(o_q27 + n_out, q27_1);
                cp1.store(o_q28 + n_out, q28_1);
                cp1.store(o_q29 + n_out, q29_1);
                cp1.store(o_q30 + n_out, q30_1);
                n_out += popcnt32(ok1);
            }
        }
#endif

        for (; k + SIMD_W <= n_in; k += SIMD_W) {
            SimdU32 q8  = SimdU32::loadu(i_q8  + k);
            SimdU32 q25 = SimdU32::loadu(i_q25 + k);
            SimdU32 q26 = SimdU32::loadu(i_q26 + k);
            SimdU32 q27 = SimdU32::loadu(i_q27 + k);
            SimdU32 q28 = SimdU32::loadu(i_q28 + k);
            SimdU32 q29 = q28 + simd_rotl<9>((q25 + v_w29) + simd_G(q28, q27, q26));
            SimdU32 q30 = q29 + simd_rotl<14>((q26 + v_w30) + simd_G(q29, q28, q27));
            u32 ok = simd_movemask_msb_zero((q29 ^ q28) | (q30 ^ q29));
            {
                CompressPrep cp = CompressPrep::make(ok);
                cp.store(o_q8  + n_out, q8);
                cp.store(o_q27 + n_out, q27);
                cp.store(o_q28 + n_out, q28);
                cp.store(o_q29 + n_out, q29);
                cp.store(o_q30 + n_out, q30);
                n_out += popcnt32(ok);
            }
        }
    }

    for (; k < n_in; k++) {
        u32 q8 = i_q8[k], q25 = i_q25[k], q26 = i_q26[k], q27 = i_q27[k], q28 = i_q28[k];
        u32 q29 = q28 + rotl32((q25 + w29) + G_fn(q28, q27, q26), 9);
        u32 q30 = q29 + rotl32((q26 + w30) + G_fn(q29, q28, q27), 14);
        u32 ok = (~((q29 ^ q28) | (q30 ^ q29))) >> 31;
        o_q8[n_out]  = q8;
        o_q27[n_out] = q27;
        o_q28[n_out] = q28;
        o_q29[n_out] = q29;
        o_q30[n_out] = q30;
        n_out += ok;
    }
    return n_out;
}

/* ============================================================================
 * Thread-Local L1-Resident Fast-Path Context (Zero Contention, Zero Divergence)
 * ============================================================================ */
static constexpr u32 SB_CAP    = (SIMD_W >= 4u) ? (8u * SIMD_W) : 1u;
static constexpr u32 SB_ALLOC  = SB_CAP + SIMD_W;
static constexpr u32 TOPEX_CAP = 256u;
static constexpr u32 PASS_CAP  = TOPEX_CAP * 4u + SIMD_W;
static constexpr u32 PASS2_CAP = TOPEX_CAP * 8u + SIMD_W;

struct FastWorkerCtx {
    const Params &P;
    const TargetSlot *slots;
    SharedJob &job;
    ThreadStats st;

    u32 u_q1_11 = 0u, u_M11 = 0u, u_m_b1 = 0u, u_C12 = 0u, u_K18 = 0u;
    u32 r3_w34 = 0u;

    /* Persistent sB batch (SB_CAP active + SIMD_W overflow slack for branchless SIMD t=31 push!) */
    alignas(64) u32 sB[10][SB_ALLOC];
    u32 b_cnt = 0u;

    /* L1-resident batched stage buffers (fused passes eliminate b27, b28, b30!) */
    alignas(64) u32 qb_list[TOPEX_CAP + SIMD_W];
    alignas(64) u32 q8_list[PASS_CAP];
    alignas(64) u32 retry_list[PASS_CAP];
    alignas(64) u32 b29[5][PASS2_CAP];
    alignas(64) u32 b31[5][PASS2_CAP];

    FastWorkerCtx(const Params &P_, const TargetSlot *slots_, SharedJob &job_)
        : P(P_), slots(slots_), job(job_) {}

    void flush_sB_full() {
        if constexpr (SIMD_W == 1u) {
            eval_r3_r4_scalar(P, slots,
                              sB[0][0], sB[1][0], sB[2][0], sB[3][0],
                              sB[4][0], sB[5][0], P.M_pre[10], u_M11,
                              sB[6][0], sB[7][0], sB[8][0], sB[9][0],
                              job, st);
            return;
        } else {
            const u32 (* __restrict__ sb)[SB_ALLOC] = sB;
            const SimdU32 k32 = SimdU32::set1(P.r3_w32);
            const SimdU32 k33 = SimdU32::set1(0x8771f681u);
            const SimdU32 k34 = SimdU32::set1(r3_w34);
            const SimdU32 k35 = SimdU32::set1(0xfde5380cu);
            const SimdU32 k36 = SimdU32::set1(P.r3_w36);
            const SimdU32 k37 = SimdU32::set1(P.r3_w37);
            const SimdU32 k38 = SimdU32::set1(P.r3_w38);
            const SimdU32 k39 = SimdU32::set1(P.r3_w39);
            const SimdU32 k40 = SimdU32::set1(0x289b7ec6u);
            const SimdU32 k41 = SimdU32::set1(P.r3_w41);
            const SimdU32 k42 = SimdU32::set1(P.r3_w42);
            const SimdU32 k43 = SimdU32::set1(P.r3_w43);
            const SimdU32 k44 = SimdU32::set1(0xd9d4d039u);
            const SimdU32 k45 = SimdU32::set1(0xe6db99e5u);
            const SimdU32 k46 = SimdU32::set1(0x1fa27cf8u);
            const SimdU32 k47 = SimdU32::set1(P.r3_w47);

            alignas(64) u32 r4a[SB_CAP + SIMD_W];
            alignas(64) u32 r4b[SB_CAP + SIMD_W];
            alignas(64) u32 r4c[SB_CAP + SIMD_W];
            alignas(64) u32 r4d[SB_CAP + SIMD_W];
            alignas(64) u32 r4i[SB_CAP + SIMD_W];
            u32 n48 = 0u;
            const SimdU32 v_iota = SimdU32::iota();

            for (u32 g = 0u; g < (SB_CAP / (2u * SIMD_W)); g++) {
                const u32 o0 = g * (2u * SIMD_W);
                const u32 o1 = o0 + SIMD_W;
                SimdU32 a0 = SimdU32::loadu(&sb[0][o0]), a1 = SimdU32::loadu(&sb[0][o1]);
                SimdU32 b0 = SimdU32::loadu(&sb[1][o0]), b1 = SimdU32::loadu(&sb[1][o1]);
                SimdU32 c0 = SimdU32::loadu(&sb[2][o0]), c1 = SimdU32::loadu(&sb[2][o1]);
                SimdU32 d0 = SimdU32::loadu(&sb[3][o0]), d1 = SimdU32::loadu(&sb[3][o1]);

                r3_step< 4>(a0,b0,c0,d0, k32, a1,b1,c1,d1, k32);
                r3_step<11>(a0,b0,c0,d0, SimdU32::loadu(&sb[4][o0]) + k33,
                               a1,b1,c1,d1, SimdU32::loadu(&sb[4][o1]) + k33);
                r3_step<16>(a0,b0,c0,d0, k34, a1,b1,c1,d1, k34);
                r3_step<23>(a0,b0,c0,d0, SimdU32::loadu(&sb[8][o0]) + k35,
                               a1,b1,c1,d1, SimdU32::loadu(&sb[8][o1]) + k35);
                r3_step< 4>(a0,b0,c0,d0, k36, a1,b1,c1,d1, k36);
                r3_step<11>(a0,b0,c0,d0, k37, a1,b1,c1,d1, k37);
                r3_step<16>(a0,b0,c0,d0, k38, a1,b1,c1,d1, k38);
                r3_step<23>(a0,b0,c0,d0, k39, a1,b1,c1,d1, k39);
                r3_step< 4>(a0,b0,c0,d0, SimdU32::loadu(&sb[7][o0]) + k40,
                               a1,b1,c1,d1, SimdU32::loadu(&sb[7][o1]) + k40);
                r3_step<11>(a0,b0,c0,d0, k41, a1,b1,c1,d1, k41);
                r3_step<16>(a0,b0,c0,d0, k42, a1,b1,c1,d1, k42);
                r3_step<23>(a0,b0,c0,d0, k43, a1,b1,c1,d1, k43);
                r3_step< 4>(a0,b0,c0,d0, SimdU32::loadu(&sb[5][o0]) + k44,
                               a1,b1,c1,d1, SimdU32::loadu(&sb[5][o1]) + k44);
                r3_step<11>(a0,b0,c0,d0, SimdU32::loadu(&sb[6][o0]) + k45,
                               a1,b1,c1,d1, SimdU32::loadu(&sb[6][o1]) + k45);
                r3_step<16>(a0,b0,c0,d0, SimdU32::loadu(&sb[9][o0]) + k46,
                               a1,b1,c1,d1, SimdU32::loadu(&sb[9][o1]) + k46);
                r3_step<23>(a0,b0,c0,d0, k47, a1,b1,c1,d1, k47);

                u32 m0 = simd_movemask_msb_zero(b0 ^ d0);
                CompressPrep cp0 = CompressPrep::make(m0);
                cp0.store(&r4a[n48], a0);
                cp0.store(&r4b[n48], b0);
                cp0.store(&r4c[n48], c0);
                cp0.store(&r4d[n48], d0);
                cp0.store(&r4i[n48], v_iota + SimdU32::set1(o0));
                n48 += popcnt32(m0);

                u32 m1 = simd_movemask_msb_zero(b1 ^ d1);
                CompressPrep cp1 = CompressPrep::make(m1);
                cp1.store(&r4a[n48], a1);
                cp1.store(&r4b[n48], b1);
                cp1.store(&r4c[n48], c1);
                cp1.store(&r4d[n48], d1);
                cp1.store(&r4i[n48], v_iota + SimdU32::set1(o1));
                n48 += popcnt32(m1);
            }

            alignas(64) u32 p49a[SB_CAP + SIMD_W];
            alignas(64) u32 p49b[SB_CAP + SIMD_W];
            alignas(64) u32 p49c[SB_CAP + SIMD_W];
            alignas(64) u32 p49d[SB_CAP + SIMD_W];
            alignas(64) u32 p49i[SB_CAP + SIMD_W];
            u32 n49 = 0u;

            const SimdU32 v_w48 = SimdU32::set1(P.r4_w48);
            for (u32 pos = 0u; pos < n48; pos += SIMD_W) {
                const u32 rem = n48 - pos;
                const u32 valid = (rem >= SIMD_W) ? SIMD_FULL_MASK : ((1u << rem) - 1u);
                SimdU32 a = SimdU32::loadu(&r4a[pos]);
                SimdU32 b = SimdU32::loadu(&r4b[pos]);
                SimdU32 c = SimdU32::loadu(&r4c[pos]);
                SimdU32 d = SimdU32::loadu(&r4d[pos]);
                SimdU32 idx = SimdU32::loadu(&r4i[pos]);
                r4_step1_v<6>(a, b, c, d, v_w48);
                st.tot_r4_steps += (rem >= SIMD_W) ? SIMD_W : rem;
                u32 m = simd_movemask_msb_zero(b ^ d) & valid;
                CompressPrep cp = CompressPrep::make(m);
                cp.store(&p49a[n49], a);
                cp.store(&p49b[n49], b);
                cp.store(&p49c[n49], c);
                cp.store(&p49d[n49], d);
                cp.store(&p49i[n49], idx);
                n49 += popcnt32(m);
            }

            const SimdU32 v_w49 = SimdU32::set1(P.r4_w49);
            for (u32 p2 = 0u; p2 < n49; p2 += SIMD_W) {
                const u32 rem = n49 - p2;
                const u32 valid = (rem >= SIMD_W) ? SIMD_FULL_MASK : ((1u << rem) - 1u);
                SimdU32 a = SimdU32::loadu(&p49a[p2]);
                SimdU32 b = SimdU32::loadu(&p49b[p2]);
                SimdU32 c = SimdU32::loadu(&p49c[p2]);
                SimdU32 d = SimdU32::loadu(&p49d[p2]);
                r4_step1_v<10>(a, b, c, d, v_w49);
                st.tot_r4_steps += (rem >= SIMD_W) ? SIMD_W : rem;
                u32 m = simd_movemask_msb_zero(b ^ d) & valid;
                if (m) {
                    alignas(64) u32 ta[SIMD_W], tb[SIMD_W], tc[SIMD_W], td[SIMD_W];
                    a.store_aligned(ta); b.store_aligned(tb);
                    c.store_aligned(tc); d.store_aligned(td);
                    while (m) {
                        u32 ln = ctz32(m);
                        m &= m - 1u;
                        u32 sl = p49i[p2 + ln];
                        eval_r4_from50_scalar(P, slots, ta[ln], tb[ln], tc[ln], td[ln],
                                              sb[4][sl], sb[5][sl], P.M_pre[10], u_M11,
                                              sb[6][sl], sb[7][sl], sb[8][sl], sb[9][sl], job, st);
                    }
                }
            }
        }
    }

    inline void flush_sB_partial() {
        for (u32 i = 0u; i < b_cnt; i++) {
            eval_r3_r4_scalar(P, slots,
                              sB[0][i], sB[1][i], sB[2][i], sB[3][i],
                              sB[4][i], sB[5][i], P.M_pre[10], u_M11,
                              sB[6][i], sB[7][i], sB[8][i], sB[9][i],
                              job, st);
        }
        b_cnt = 0u;
    }

    /* Vectorized t=31 + m8/m9/m12 push straight into sB (zero per-element scalar loops!) */
    inline void push_b31_to_sB(u32 n31, u32 S12, u32 M13, u32 M14, u32 M15) {
        st.tot_r12_steps += n31;
        st.tot_s48 += n31;
        u32 k = 0u;
        const u32 S12_sub_C12 = S12 - u_C12;

        if constexpr (SIMD_W > 1u) {
            const SimdU32 v_S12C  = SimdU32::set1(S12_sub_C12);
            const SimdU32 v_K31   = SimdU32::set1(H_MD5_K[31]);
            const SimdU32 v_q1_7  = SimdU32::set1(P.q1_7);
            const SimdU32 v_q1_9  = SimdU32::set1(P.q1_9);
            const SimdU32 v_q1_6  = SimdU32::set1(P.q1_6);
            const SimdU32 v_q7x6  = SimdU32::set1(P.q1_7 ^ P.q1_6);
            const SimdU32 v_C8    = SimdU32::set1(P.C8);
            const SimdU32 v_C9    = SimdU32::set1(P.C9);
            const SimdU32 v_M13   = SimdU32::set1(M13);
            const SimdU32 v_M14   = SimdU32::set1(M14);
            const SimdU32 v_M15   = SimdU32::set1(M15);

            for (; k + SIMD_W <= n31; k += SIMD_W) {
                SimdU32 q8  = SimdU32::loadu(&b31[0][k]);
                SimdU32 q27 = SimdU32::loadu(&b31[1][k]);
                SimdU32 q28 = SimdU32::loadu(&b31[2][k]);
                SimdU32 q29 = SimdU32::loadu(&b31[3][k]);
                SimdU32 q30 = SimdU32::loadu(&b31[4][k]);

                SimdU32 m12 = v_S12C - q8;
                SimdU32 nb  = q30 + simd_rotl<20>(((q27 + v_K31) + m12) + simd_G(q30, q29, q28));
                SimdU32 m8  = simd_rotr<7>(q8 - v_q1_7) - v_C8;
                SimdU32 m9  = simd_rotr<12>(v_q1_9 - q8) - v_C9 - simd_F_const_cd(q8, v_q1_7, v_q1_6, v_q7x6);

                u32 bc = b_cnt;
                q28.storeu(&sB[0][bc]);
                nb.storeu(&sB[1][bc]);
                q30.storeu(&sB[2][bc]);
                q29.storeu(&sB[3][bc]);
                m8.storeu(&sB[4][bc]);
                m9.storeu(&sB[5][bc]);
                m12.storeu(&sB[6][bc]);
                v_M13.storeu(&sB[7][bc]);
                v_M14.storeu(&sB[8][bc]);
                v_M15.storeu(&sB[9][bc]);
                bc += SIMD_W;

                if (bc >= SB_CAP) {
                    flush_sB_full();
                    u32 rem = bc - SB_CAP;
                    if (rem > 0u) {
                        for (int j = 0; j < 10; j++) {
                            SimdU32::loadu(&sB[j][SB_CAP]).storeu(&sB[j][0]);
                        }
                    }
                    b_cnt = rem;
                } else {
                    b_cnt = bc;
                }
            }
        }

        for (; k < n31; k++) {
            u32 q8_m = b31[0][k], q27 = b31[1][k], q28 = b31[2][k], q29 = b31[3][k], q30 = b31[4][k];
            u32 m12 = S12_sub_C12 - q8_m;
            u32 nb  = q30 + rotl32(q27 + G_fn(q30, q29, q28) + m12 + H_MD5_K[31], 20);
            u32 m8  = rotr32(q8_m - P.q1_7, 7) - P.C8;
            u32 m9  = rotr32(P.q1_9 - q8_m, 12) - P.C9 - F_fn(q8_m, P.q1_7, P.q1_6);
            u32 sl  = b_cnt++;
            sB[0][sl] = q28; sB[1][sl] = nb;  sB[2][sl] = q30; sB[3][sl] = q29;
            sB[4][sl] = m8;  sB[5][sl] = m9;  sB[6][sl] = m12;
            sB[7][sl] = M13; sB[8][sl] = M14; sB[9][sl] = M15;
            if (b_cnt == SB_CAP) {
                flush_sB_full();
                b_cnt = 0u;
            }
        }
    }

    /* Run branchless SIMD I_25 prefilter + Batched L1-Resident SIMD passes t=24..31 + Twin Harvest */
    template <int FIX27_MODE>
    void process_r1_survivor(u32 a0, u32 d0, u32 c0, u32 b0,
                             u32 S12, u32 M13, u32 M14, u32 M15) {
        const u32 MSB = 0x80000000u;

        /* lo6 = 1 probe (3 MD5 steps) */
        u32 w25    = M14 + H_MD5_K[25];
        u32 base24 = a0 + G_fn(b0, c0, d0) + H_MD5_K[24];
        u32 q8_p   = P.q8_hi | 1u;
        u32 m9_p   = rotr32(P.q1_9 - q8_p, 12) - P.C9 - F_fn(q8_p, P.q1_7, P.q1_6);
        u32 q24_p  = b0 + rotl32(base24 + m9_p, 5);
        u32 bit6_0 = ((q24_p ^ b0) >> 31);
        u32 q24_a  = (q24_p & 0x7FFFFFFFu) | (b0 & MSB);
        u32 r25_0  = rotl32(d0 + G_fn(q24_a, b0, c0) + w25, 9);
        u32 q25_a  = ((q24_a + r25_0) & 0x7FFFFFFFu) | (b0 & MSB);
        u32 r26_0  = rotl32(c0 + G_fn(q25_a, q24_a, b0) + P.w26, 14);
        st.tot_r12_steps += 3ULL;

        u32 q24_l  = q24_a & 0x7FFFFFFFu;
        u32 a_top  = q24_l >> 25;
        u32 a_rem  = q24_l & 0x01FFFFFFu;
        u32 r25_lo = r25_0 & 0x7FFFFFFFu;
        u32 Q25_lo = (r25_0 & MSB) ? (0x80000000u - r25_lo) : 0u;
        u32 Q25_hi = (r25_0 & MSB) ? 0x80000000u : (0x80000000u - r25_lo);
        u32 t25_lo  = (Q25_lo <= a_rem) ? 0u : ((Q25_lo - a_rem + 0x01FFFFFFu) >> 25);
        u32 t25_end = (Q25_hi <= a_rem) ? 0u : (((Q25_hi - 1u - a_rem) >> 25) + 1u);
        if (t25_end > 64u) t25_end = 64u;
        if (t25_end <= t25_lo) return;

        const u32 sb0 = b0;
        const u32 sc0 = c0;
        const u32 u11 = c0 + P.w26;
        const u32 u12 = M13 + H_MD5_K[28];
        const u32 u13 = d0 + w25;
        const u32 u14 = base24 - P.C9;
        const u32 u15 = b0 + P.k27_sub_C8;

        const u32 q25_l    = q24_l + r25_0;
        const u32 q25_base = a_rem + r25_0 + r26_0;
        const u32 skip_top = (a_top + 1u) & 63u;
        const u32 n_hi     = 1u << P.n_pf_hi;
        const u32 n_lo     = 1u << P.n_pf_lo;

        const SimdU32 v_iota      = SimdU32::iota();
        const SimdU32 v_a_top     = SimdU32::set1(a_top);
        const SimdU32 v_a_top_p1  = SimdU32::set1(a_top + 1u);
        const SimdU32 v_bit6_0_s  = SimdU32::set1(bit6_0 << 6);
        const SimdU32 v_skip_top  = SimdU32::set1(skip_top);
        const SimdU32 v_63        = SimdU32::set1(63u);
        const SimdU32 v_15        = SimdU32::set1(15u);
        const SimdU32 v_q25_base  = SimdU32::set1(q25_base);
        const SimdU32 v_pf_marg   = SimdU32::set1(P.pf_margin);
        const SimdU32 v_pf_rng    = SimdU32::set1(P.pf_range);
        const SimdU32 v_q1_7      = SimdU32::set1(P.q1_7);
        const SimdU32 v_q1_6      = SimdU32::set1(P.q1_6);
        const SimdU32 v_q7_xor_q6 = SimdU32::set1(P.q1_7 ^ P.q1_6);

        const u32 q24_5  = (q24_l >> 5) & 0xFu;
        const u32 q24_14 = (q24_l >> 14) & 0xFu;
        const u32 q25_14 = (q25_l >> 14) & 0xFu;
        const u32 c0_5   = (c0 >> 5) & 0xFu;
        const u32 b0_14  = (b0 >> 14) & 0xFu;
        const u32 g25_0  = q24_5 & c0_5;
        const u32 g26_0  = G_fn(q25_14, q24_14, b0_14) & 0xFu;

        const SimdU32 v_c0_5   = SimdU32::set1(c0_5);
        const SimdU32 v_b0_14  = SimdU32::set1(b0_14);
        const SimdU32 v_g25_0  = SimdU32::set1(g25_0);
        const SimdU32 v_q25_14 = SimdU32::set1(q25_14);
        const SimdU32 v_g26_0  = SimdU32::set1(g26_0);

        for (u32 ex_hi = 0u; ex_hi < n_hi; ex_hi++) {
            const u32 q8_hi_ex_u = P.q8_hi
                                 ^ ((ex_hi & 1u) ? P.ex_hi_bit0 : 0u)
                                 ^ ((ex_hi & 2u) ? P.ex_hi_bit1 : 0u);
            u32 n_valid = 0u;
            u32 * __restrict__ qbp = qb_list;

            const u32 ex_base = ex_hi << P.n_pf_lo;
            const u32 dm0_16  = (u32)(P.ex_dm0_pack >> (ex_base << 2));
            const u32 dm9_16  = (u32)(P.ex_dm9_pack >> (ex_base << 2));

            for (u32 ex_lo = 0u; ex_lo < n_lo; ex_lo++) {
                const u32 sh = ex_lo << 2;
                const u32 dm0 = (dm0_16 >> sh) & 0xFu;
                const u32 dm9 = (dm9_16 >> sh) & 0xFu;
                const u32 ex_m = ((ex_lo & 1u) ? P.ex_lo_bit0 : 0u)
                               | ((ex_lo & 2u) ? P.ex_lo_bit1 : 0u);
                const SimdU32 v_q8_hi_ex_lo = SimdU32::set1(q8_hi_ex_u ^ ex_m);
                const SimdU32 v_q24_5_dm0   = SimdU32::set1(q24_5 + dm0);
                const SimdU32 v_q24_14n     = SimdU32::set1((q24_14 + dm9) & 0xFu);

                /* 100% branchless SIMD prefilter: writes surviving qb directly via CompressPrep! */
                for (u32 top = t25_lo; top < t25_end; top += SIMD_W) {
                    const u32 rem = t25_end - top;
                    const u32 in_rng = (rem >= SIMD_W) ? SIMD_FULL_MASK : ((1u << rem) - 1u);
                    const SimdU32 v_top = SimdU32::set1(top) + v_iota;
                    const u32 not_skip  = simd_cmpneq_mask(v_top, v_skip_top);
                    const SimdU32 v_lo6 = (v_a_top_p1 - v_top) & v_63;
                    const SimdU32 v_fc  = simd_F_const_cd(v_lo6, v_q1_7, v_q1_6, v_q7_xor_q6) & v_15;
                    const SimdU32 v_q24_5n  = (v_q24_5_dm0 - v_fc) & v_15;
                    const SimdU32 v_dG25    = (v_q24_5n & v_c0_5) - v_g25_0;
                    const SimdU32 v_q25_14n = (v_q25_14 + v_dG25) & v_15;
                    const SimdU32 v_dG26    = (simd_G(v_q25_14n, v_q24_14n, v_b0_14) & v_15) - v_g26_0;
                    const SimdU32 v_q26_e   = simd_slli<25>(v_top) + v_q25_base + simd_slli<28>(v_dG26);
                    u32 pok_m = simd_cmplt_u32_mask(v_q26_e - v_pf_marg, v_pf_rng) & in_rng & not_skip;
                    SimdU32 v_b6 = simd_gt_bit6_vec(v_top, v_a_top) ^ v_bit6_0_s;
                    SimdU32 v_qb = (v_q8_hi_ex_lo | v_b6) | v_lo6;
                    CompressPrep::make(pok_m).store(qbp + n_valid, v_qb);
                    n_valid += popcnt32(pok_m);
                }
            }

            if (n_valid > TOPEX_CAP) n_valid = TOPEX_CAP;
            constexpr u32 VALID_ROUND = (SIMD_W >= 4u) ? ((SIMD_W / 4u) - 1u) : 0u;
            n_valid &= ~VALID_ROUND;
            if (n_valid < P.min_pairs) continue;

            /* SIMD 4x hi2 expansion: qb_list[0..n_valid] -> q8_list[0..4*n_valid] */
            expand_qb_to_q8(qbp, n_valid, q8_list);

            const u32 n_loop = n_valid << 2;

            /* Fused Pass 1: t=24..28 (normal batch + retry harvest directly into b29!) */
            u32 n_retry = 0u;
            u32 n29 = 0u;
            pass_t24_28_fused<FIX27_MODE, true>(
                q8_list, n_loop, P.q1_9, P.q1_7, P.q1_6, sb0, sc0, u14, u13, u11, u15, u12,
                b29[0], b29[1], b29[2], b29[3], b29[4], n29, retry_list, n_retry);
            st.tot_r12_steps += 5ULL * n_loop;

            /* Fused Pass 2: Twin Harvest Retry batch t=24..28 directly into b29! */
            if constexpr (FIX27_MODE != 0) {
                if (n_retry > 0u) {
                    u32 dummy_nr = 0u;
                    pass_t24_28_fused<0, false>(
                        retry_list, n_retry, P.q1_9, P.q1_7, P.q1_6, sb0, sc0, u14, u13, u11, u15, u12,
                        b29[0], b29[1], b29[2], b29[3], b29[4], n29, static_cast<u32 *>(nullptr), dummy_nr);
                    st.tot_r12_steps += 5ULL * n_retry;
                }
            }

            if (n29 > 0u) {
                /* Fused Pass 3: t=29..30 directly into b31 + SIMD t=31 -> sB */
                u32 n31 = pass_t29_30_fused(b29[0], b29[1], b29[2], b29[3], b29[4], n29, P.w29, P.w30,
                                            b31[0], b31[1], b31[2], b31[3], b31[4]);
                st.tot_r12_steps += 2ULL * n29;
                if (n31 > 0u) push_b31_to_sB(n31, S12, M13, M14, M15);
            }

            if (job.stop_flag.load(std::memory_order_relaxed)) break;
        }
    }

    template <int FIX27_MODE>
    void run_worker(int worker_id) {
        const u32 MSB = 0x80000000u;
        const u64 seed = job.seed;
        const int outer_per_chunk = (P.n_ex_loop >= 2) ? 256 : 512;

        while (!job.stop_flag.load(std::memory_order_relaxed)) {
            u64 chunk = job.next_chunk.fetch_add(1ULL, std::memory_order_relaxed);

            u64 ws = seed ^ ((u64)(worker_id + 1) * 0x9e3779b97f4a7c15ULL) ^ ((chunk + 1ULL) * 0x94d049bb133111ebULL);
            u64 wr = splitmix64(ws);
            u32 x11 = ((u32)wr & ~(1u << 9)) | P.need_x11_bit9;
            u_q1_11 = P.q1_10 + rotl32(x11, 22);
            u_M11   = x11 - P.C11;
            u_m_b1  = (u_q1_11 & MSB) ^ MSB;
            u_C12   = F_fn(u_q1_11, P.q1_10, P.q1_9) + H_MD5_K[12];
            u_K18   = u_M11 + H_MD5_K[18];
            r3_w34  = u_M11 + 0x6d9d6122u;

            u64 s64 = seed ^ ((u64)(worker_id + 1) * 0x9e3779b97f4a7c15ULL) ^ ((chunk + 1ULL) * 0xbf58476d1ce4e5b9ULL);
            u64 rng = splitmix64(s64);
            if (!rng) rng = (u64)(worker_id + 1) ^ ((chunk + 1ULL) << 32) ^ 1ULL;

            if constexpr (SIMD_W > 1u) {
                static constexpr u32 OUT_B = 64u;
                alignas(64) u32 rseed[4][SIMD_W];
                for (int rk = 0; rk < 4; rk++) {
                    for (u32 ln = 0u; ln < SIMD_W; ln++) {
                        u32 rv = (u32)splitmix64(rng);
                        rng += 0x9e3779b97f4a7c15ULL;
                        if (!rv) rv = 1u + ln + (u32)(rk << 4);
                        rseed[rk][ln] = rv;
                    }
                }
                SimdU32 vr0 = SimdU32::load_aligned(rseed[0]);
                SimdU32 vr1 = SimdU32::load_aligned(rseed[1]);
                SimdU32 vr2 = SimdU32::load_aligned(rseed[2]);
                SimdU32 vr3 = SimdU32::load_aligned(rseed[3]);

                auto xsh32 = [](SimdU32 &s) -> SimdU32 {
                    s = s ^ simd_slli<13>(s);
                    s = s ^ simd_srli<17>(s);
                    s = s ^ simd_slli<5>(s);
                    return s;
                };

                const SimdU32 v_MSB    = SimdU32::set1(MSB);
                const SimdU32 v_LO31   = SimdU32::set1(0x7FFFFFFFu);
                const SimdU32 v_m_b1   = SimdU32::set1(u_m_b1);
                const SimdU32 v_w16    = SimdU32::set1(P.w16);
                const SimdU32 v_w17    = SimdU32::set1(P.w17);
                const SimdU32 v_K18    = SimdU32::set1(u_K18);
                const SimdU32 v_w19    = SimdU32::set1(P.w19);
                const SimdU32 v_w20    = SimdU32::set1(P.w20);
                const SimdU32 v_w21    = SimdU32::set1(P.w21);
                const SimdU32 v_w23    = SimdU32::set1(P.w23);
                const SimdU32 v_q1_9   = SimdU32::set1(P.q1_9);
                const SimdU32 v_q1_10  = SimdU32::set1(P.q1_10);
                const SimdU32 v_q1_11  = SimdU32::set1(u_q1_11);
                const SimdU32 v_K13    = SimdU32::set1(H_MD5_K[13]);
                const SimdU32 v_K14    = SimdU32::set1(H_MD5_K[14]);
                const SimdU32 v_K15    = SimdU32::set1(H_MD5_K[15]);
                const SimdU32 v_K22    = SimdU32::set1(H_MD5_K[22]);

                const SimdU32 v_q13_or  = SimdU32::set1((1u << 17) | (1u << 12));
                const SimdU32 v_q13_and = SimdU32::set1(0x7FFFFFFFu & ~(1u << 11));
                const SimdU32 v_q14_or  = SimdU32::set1((1u << 11) | (1u << 2));
                const SimdU32 v_q14_and = SimdU32::set1(0x7FFFFFFFu & ~((1u << 26) | (1u << 22)));
                const SimdU32 v_MEQ     = SimdU32::set1((1u << 22) | (1u << 2) | (1u << 25));
                const SimdU32 v_nMEQ    = SimdU32::set1(0x7FFFFFFFu & ~((1u << 22) | (1u << 2) | (1u << 25)));
                const SimdU32 v_b26 = SimdU32::set1(1u << 26);
                const SimdU32 v_b17 = SimdU32::set1(1u << 17);
                const SimdU32 v_b11 = SimdU32::set1(1u << 11);
                const SimdU32 v_b2  = SimdU32::set1(1u << 2);
                const SimdU32 v_b22 = SimdU32::set1(1u << 22);

                alignas(64) u32 b19[8][OUT_B + SIMD_W];
                alignas(64) u32 b20[9][OUT_B + SIMD_W];
                alignas(64) u32 b21[10][OUT_B + SIMD_W];

                for (int it = 0; it < outer_per_chunk; it += (int)OUT_B) {
                    if (job.stop_flag.load(std::memory_order_relaxed)) break;

                    /* Pass A: t=16..19 (100% branchless SIMD, compacts survivors into b19) */
                    u32 n19 = 0u;
                    for (u32 i = 0u; i < OUT_B; i += SIMD_W) {
                        SimdU32 r0 = xsh32(vr0);
                        SimdU32 r1 = xsh32(vr1);
                        SimdU32 r2 = xsh32(vr2);
                        SimdU32 r3 = xsh32(vr3);

                        SimdU32 m_c = r0 & v_MSB;
                        SimdU32 q12 = (r0 & v_LO31) | v_m_b1;
                        SimdU32 q13 = ((r1 & v_q13_and) | v_q13_or) | v_m_b1;
                        SimdU32 q14 = ((r2 & v_q14_and) | v_q14_or) | m_c;
                        SimdU32 q15 = ((r3 & v_nMEQ) | (q14 & v_MEQ)) | v_b26;
                        q15 = simd_andnot(v_b17, q15) | m_c;

                        /* t=16: branchless multi-bit fixup (all 4 bit offsets equal +5) */
                        SimdU32 c16 = simd_G(q15, q14, q13) + v_w16;
                        SimdU32 q16 = q15 + simd_rotl<5>(q12 + c16);
                        SimdU32 d16 = q16 ^ q15;
                        SimdU32 f16 = simd_srli<5>((d16 & SimdU32::set1(0x80021000u)) | simd_andnot(q16, SimdU32::set1(0x00400000u)));
                        q12 = q12 ^ f16;
                        q16 = q15 + simd_rotl<5>(q12 + c16);
                        SimdU32 f16b = simd_srli<5>((q16 ^ q15) & v_MSB);
                        q12 = q12 ^ f16b;
                        q16 = q15 + simd_rotl<5>(q12 + c16);

                        /* t=17: branchless multi-bit fixup (rotr<9> maps bits 11,2,31 -> 2,25,22) */
                        SimdU32 c17 = simd_G(q16, q15, q14) + v_w17;
                        SimdU32 q17 = q16 + simd_rotl<9>(q13 + c17);
                        SimdU32 d17 = q17 ^ q16;
                        SimdU32 f17 = simd_rotr<9>(d17 & SimdU32::set1(0x80000804u));
                        q13 = q13 ^ f17;
                        q17 = q16 + simd_rotl<9>(q13 + c17);
                        SimdU32 f17b = simd_srli<9>((q17 ^ q16) & v_MSB);
                        q13 = q13 ^ f17b;
                        q17 = q16 + simd_rotl<9>(q13 + c17);

                        /* t=18: branchless dual-bit fixup */
                        SimdU32 c18 = simd_G(q17, q16, q15) + v_K18;
                        SimdU32 q18 = q17 + simd_rotl<14>(q14 + c18);
                        SimdU32 f18 = simd_andnot(q16 ^ q15, simd_srli<14>(q18 ^ q17)) & SimdU32::set1((1u << 12) | (1u << 17));
                        q14 = q14 ^ f18;
                        q18 = q17 + simd_rotl<14>(q14 + c18);

                        /* t=19: branchless bit2 + bit11 MSB repairs */
                        SimdU32 c19 = simd_G(q18, q17, q16) + v_w19;
                        SimdU32 q19 = q18 + simd_rotl<20>(q15 + c19);
                        {
                            SimdU32 q15_n = q15 ^ v_b2;
                            SimdU32 q12_n = simd_rotr<5>(q16 - q15_n) - (simd_G(q15_n, q14, q13) + v_w16);
                            SimdU32 t2_msb = simd_andnot(simd_slli<29>(q17 ^ q16) | (q12_n ^ q12), simd_slli<9>(q19 ^ q18));
                            SimdU32 m2 = simd_srai31(t2_msb);
                            q15 = simd_select(m2, q15_n, q15);
                            q12 = simd_select(m2, q12_n, q12);
                            q19 = q18 + simd_rotl<20>(q15 + c19);
                        }
                        {
                            SimdU32 q15_n = q15 ^ v_b11;
                            SimdU32 q12_n = simd_rotr<5>(q16 - q15_n) - (simd_G(q15_n, q14, q13) + v_w16);
                            SimdU32 t11_msb = simd_andnot(simd_slli<20>(q17 ^ q16) | (q12_n ^ q12), q19 ^ q18);
                            SimdU32 m11 = simd_srai31(t11_msb);
                            q15 = simd_select(m11, q15_n, q15);
                            q12 = simd_select(m11, q12_n, q12);
                            q19 = q18 + simd_rotl<20>(q15 + c19);
                        }

                        u32 m19 = simd_movemask_msb_zero((q16 ^ q15) | (q17 ^ q16) | (q18 ^ q17) | (q19 ^ q18));
                        CompressPrep cp = CompressPrep::make(m19);
                        cp.store(&b19[0][n19], q12);
                        cp.store(&b19[1][n19], q13);
                        cp.store(&b19[2][n19], q14);
                        cp.store(&b19[3][n19], q15);
                        cp.store(&b19[4][n19], q16);
                        cp.store(&b19[5][n19], q17);
                        cp.store(&b19[6][n19], q18);
                        cp.store(&b19[7][n19], q19);
                        n19 += popcnt32(m19);
                    }
                    st.tot_r12_steps += 13ULL * OUT_B;
                    if (!n19) continue;

                    /* Pass B: t=20 (branchless SIMD, compacts survivors into b20) */
                    u32 n20 = 0u;
                    for (u32 i = 0u; i < n19; i += SIMD_W) {
                        const u32 rem = n19 - i;
                        const u32 valid = (rem >= SIMD_W) ? SIMD_FULL_MASK : ((1u << rem) - 1u);
                        SimdU32 q12 = SimdU32::loadu(&b19[0][i]);
                        SimdU32 q13 = SimdU32::loadu(&b19[1][i]);
                        SimdU32 q14 = SimdU32::loadu(&b19[2][i]);
                        SimdU32 q15 = SimdU32::loadu(&b19[3][i]);
                        SimdU32 q16 = SimdU32::loadu(&b19[4][i]);
                        SimdU32 q17 = SimdU32::loadu(&b19[5][i]);
                        SimdU32 q18 = SimdU32::loadu(&b19[6][i]);
                        SimdU32 q19 = SimdU32::loadu(&b19[7][i]);

                        SimdU32 c20 = simd_G(q19, q18, q17) + v_w20;
                        SimdU32 q20 = q19 + simd_rotl<5>(q16 + c20);
                        SimdU32 q16_n = q16 ^ v_b26;
                        SimdU32 q13_n = simd_rotr<9>(q17 - q16_n) - (simd_G(q16_n, q15, q14) + v_w17);
                        SimdU32 q12_n = simd_rotr<5>(q16_n - q15) - (simd_G(q15, q14, q13_n) + v_w16);
                        SimdU32 t20_msb = simd_andnot(simd_slli<5>(q18 ^ q17) | (q13_n ^ q13) | (q12_n ^ q12), q20 ^ q19);
                        SimdU32 m20 = simd_srai31(t20_msb);
                        q16 = simd_select(m20, q16_n, q16);
                        q13 = simd_select(m20, q13_n, q13);
                        q12 = simd_select(m20, q12_n, q12);
                        q20 = q19 + simd_rotl<5>(q16 + c20);

                        u32 ok20 = simd_movemask_msb_zero(q20 ^ q19) & valid;
                        CompressPrep cp = CompressPrep::make(ok20);
                        cp.store(&b20[0][n20], q12);
                        cp.store(&b20[1][n20], q13);
                        cp.store(&b20[2][n20], q14);
                        cp.store(&b20[3][n20], q15);
                        cp.store(&b20[4][n20], q16);
                        cp.store(&b20[5][n20], q17);
                        cp.store(&b20[6][n20], q18);
                        cp.store(&b20[7][n20], q19);
                        cp.store(&b20[8][n20], q20);
                        n20 += popcnt32(ok20);
                    }
                    st.tot_r12_steps += 4ULL * n19;
                    if (!n20) continue;

                    /* Pass C: t=21 (branchless SIMD, compacts survivors into b21) */
                    u32 n21 = 0u;
                    for (u32 i = 0u; i < n20; i += SIMD_W) {
                        const u32 rem = n20 - i;
                        const u32 valid = (rem >= SIMD_W) ? SIMD_FULL_MASK : ((1u << rem) - 1u);
                        SimdU32 q12 = SimdU32::loadu(&b20[0][i]);
                        SimdU32 q13 = SimdU32::loadu(&b20[1][i]);
                        SimdU32 q14 = SimdU32::loadu(&b20[2][i]);
                        SimdU32 q15 = SimdU32::loadu(&b20[3][i]);
                        SimdU32 q16 = SimdU32::loadu(&b20[4][i]);
                        SimdU32 q17 = SimdU32::loadu(&b20[5][i]);
                        SimdU32 q18 = SimdU32::loadu(&b20[6][i]);
                        SimdU32 q19 = SimdU32::loadu(&b20[7][i]);
                        SimdU32 q20 = SimdU32::loadu(&b20[8][i]);

                        SimdU32 c21 = simd_G(q20, q19, q18) + v_w21;
                        SimdU32 q21 = q20 + simd_rotl<9>(q17 + c21);
                        SimdU32 q17_n = q17 ^ v_b22;
                        SimdU32 q14_n = simd_rotr<14>(q18 - q17_n) - (simd_G(q17_n, q16, q15) + v_K18);
                        SimdU32 q13_n = simd_rotr<9>(q17_n - q16) - (simd_G(q16, q15, q14_n) + v_w17);
                        SimdU32 q12_n = simd_rotr<5>(q16 - q15) - (simd_G(q15, q14_n, q13_n) + v_w16);
                        SimdU32 t21_msb = simd_andnot(
                            simd_slli<9>(q19 ^ q18) | (q14_n ^ q14) | (q13_n ^ q13) | (q12_n ^ q12),
                            (q21 ^ q20) & simd_slli<9>(q16));
                        SimdU32 m21 = simd_srai31(t21_msb);
                        q17 = simd_select(m21, q17_n, q17);
                        q14 = simd_select(m21, q14_n, q14);
                        q13 = simd_select(m21, q13_n, q13);
                        q12 = simd_select(m21, q12_n, q12);
                        q21 = q20 + simd_rotl<9>(q17 + c21);
                        u32 ok21 = simd_movemask_msb_zero(q21 ^ q20) & valid;
                        CompressPrep cp = CompressPrep::make(ok21);
                        cp.store(&b21[0][n21], q12);
                        cp.store(&b21[1][n21], q13);
                        cp.store(&b21[2][n21], q14);
                        cp.store(&b21[3][n21], q15);
                        cp.store(&b21[4][n21], q16);
                        cp.store(&b21[5][n21], q17);
                        cp.store(&b21[6][n21], q18);
                        cp.store(&b21[7][n21], q19);
                        cp.store(&b21[8][n21], q20);
                        cp.store(&b21[9][n21], q21);
                        n21 += popcnt32(ok21);
                    }
                    st.tot_r12_steps += 5ULL * n20;
                    if (!n21) continue;

                    /* Pass D: t=22..23 + S12/M13/M14 -> dispatch R1 survivors */
                    for (u32 i = 0u; i < n21; i += SIMD_W) {
                        const u32 rem = n21 - i;
                        const u32 valid = (rem >= SIMD_W) ? SIMD_FULL_MASK : ((1u << rem) - 1u);
                        SimdU32 q12 = SimdU32::loadu(&b21[0][i]);
                        SimdU32 q13 = SimdU32::loadu(&b21[1][i]);
                        SimdU32 q14 = SimdU32::loadu(&b21[2][i]);
                        SimdU32 q15 = SimdU32::loadu(&b21[3][i]);
                        SimdU32 q16 = SimdU32::loadu(&b21[4][i]);
                        SimdU32 q17 = SimdU32::loadu(&b21[5][i]);
                        SimdU32 q18 = SimdU32::loadu(&b21[6][i]);
                        SimdU32 q19 = SimdU32::loadu(&b21[7][i]);
                        SimdU32 q20 = SimdU32::loadu(&b21[8][i]);
                        SimdU32 q21 = SimdU32::loadu(&b21[9][i]);

                        SimdU32 M15 = simd_rotr<22>(q15 - q14) - v_q1_11 - simd_F(q14, q13, q12) - v_K15;
                        SimdU32 c22 = simd_G(q21, q20, q19) + v_K22;
                        SimdU32 q22 = q21 + simd_rotl<14>(q18 + c22 + M15);
                        st.tot_r12_steps += (rem >= SIMD_W) ? SIMD_W : rem;
                        SimdU32 cand22_msb = simd_andnot(
                            simd_slli<14>(q16) | simd_slli<14>(q20 ^ q19),
                            (q22 ^ q21) & simd_slli<14>(q17));
                        if (simd_movemask_msb_one(cand22_msb) & valid) {
                            SimdU32 q18_n = q18 ^ v_b17;
                            SimdU32 q15_n = simd_rotr<20>(q19 - q18_n) - (simd_G(q18_n, q17, q16) + v_w19);
                            SimdU32 q14_n = simd_rotr<14>(q18_n - q17) - (simd_G(q17, q16, q15_n) + v_K18);
                            SimdU32 q13_n = simd_rotr<9>(q17 - q16) - (simd_G(q16, q15_n, q14_n) + v_w17);
                            SimdU32 q12_n = simd_rotr<5>(q16 - q15_n) - (simd_G(q15_n, q14_n, q13_n) + v_w16);
                            SimdU32 m15_n = simd_rotr<22>(q15_n - q14_n) - v_q1_11 - simd_F(q14_n, q13_n, q12_n) - v_K15;
                            SimdU32 q22_n = q21 + simd_rotl<14>(q18_n + c22 + m15_n);
                            SimdU32 t22_msb = simd_andnot(
                                (q15_n ^ q15) | (q14_n ^ q14) | (q13_n ^ q13) | (q12_n ^ q12) | (q22_n ^ q21),
                                cand22_msb);
                            SimdU32 m22 = simd_srai31(t22_msb);
                            q15 = simd_select(m22, q15_n, q15);
                            q14 = simd_select(m22, q14_n, q14);
                            q13 = simd_select(m22, q13_n, q13);
                            q12 = simd_select(m22, q12_n, q12);
                            M15 = simd_select(m22, m15_n, M15);
                            q22 = simd_select(m22, q22_n, q22);
                            st.tot_r12_steps += 5ULL * ((rem >= SIMD_W) ? SIMD_W : rem);
                        }
                        SimdU32 q23 = q22 + simd_rotl<20>(q19 + simd_G(q22, q21, q20) + v_w23);
                        st.tot_r12_steps += (rem >= SIMD_W) ? SIMD_W : rem;
                        u32 ok23 = simd_movemask_msb_zero((q22 ^ q21) | (q23 ^ q22)) & valid;
                        if (ok23) {
                            SimdU32 S12 = simd_rotr<7>(q12 - v_q1_11);
                            SimdU32 M13 = simd_rotr<12>(q13 - q12) - v_q1_9 - simd_F(q12, v_q1_11, v_q1_10) - v_K13;
                            SimdU32 M14 = simd_rotr<17>(q14 - q13) - v_q1_10 - simd_F(q13, q12, v_q1_11) - v_K14;

                            alignas(64) u32 t_q20[SIMD_W], t_q21[SIMD_W], t_q22[SIMD_W], t_q23[SIMD_W];
                            alignas(64) u32 t_S12[SIMD_W], t_M13[SIMD_W], t_M14[SIMD_W], t_M15[SIMD_W];
                            q20.store_aligned(t_q20); q21.store_aligned(t_q21);
                            q22.store_aligned(t_q22); q23.store_aligned(t_q23);
                            S12.store_aligned(t_S12); M13.store_aligned(t_M13);
                            M14.store_aligned(t_M14); M15.store_aligned(t_M15);

                            while (ok23) {
                                u32 ln = ctz32(ok23);
                                ok23 &= ok23 - 1u;
                                process_r1_survivor<FIX27_MODE>(
                                    t_q20[ln], t_q21[ln], t_q22[ln], t_q23[ln],
                                    t_S12[ln], t_M13[ln], t_M14[ln], t_M15[ln]);
                                if (job.stop_flag.load(std::memory_order_relaxed)) break;
                            }
                            if (job.stop_flag.load(std::memory_order_relaxed)) break;
                        }
                    }
                }
            } else for (int it = 0; it < outer_per_chunk; it++) {
                if ((it & 3) == 0 && job.stop_flag.load(std::memory_order_relaxed)) break;

                u64 r1 = xorshift64(rng);
                u64 r2 = xorshift64(rng);
                u32 m_c = (u32)r1 & MSB;
                u32 q1_12 = ((u32)r1 & 0x7FFFFFFFu) | u_m_b1;
                u32 q1_13 = ((((u32)(r1 >> 32) & 0x7FFFFFFFu) | (1u << 17) | (1u << 12)) & ~(1u << 11)) | u_m_b1;
                u32 q1_14 = (((((u32)r2 & 0x7FFFFFFFu) | (1u << 11) | (1u << 2)) & ~((1u << 26) | (1u << 22)))) | m_c;
                const u32 M_EQ = (1u << 22) | (1u << 2) | (1u << 25);
                u32 q1_15 = ((((((u32)(r2 >> 32) & 0x7FFFFFFFu) & ~M_EQ) | (q1_14 & M_EQ)) | (1u << 26)) & ~(1u << 17)) | m_c;

                /* t = 16: one-shot multi-bit fixup (cuts 4 random 50/50 branches -> 1 predictable branch!) */
                u32 c16_base = G_fn(q1_15, q1_14, q1_13) + P.w16;
                u32 q1_16 = q1_15 + rotl32(q1_12 + c16_base, 5); st.tot_r12_steps++;
                {
                    u32 d16 = q1_16 ^ q1_15;
                    u32 f16 = (((d16 >> 12) & 1u) << 7)
                            | (((d16 >> 17) & 1u) << 12)
                            | ((((~q1_16) >> 22) & 1u) << 17)
                            | ((d16 >> 31) << 26);
                    if (f16) {
                        q1_12 ^= f16;
                        q1_16 = q1_15 + rotl32(q1_12 + c16_base, 5); st.tot_r12_steps++;
                        if ((int)(q1_16 ^ q1_15) < 0) {
                            q1_12 ^= (1u << 26);
                            q1_16 = q1_15 + rotl32(q1_12 + c16_base, 5); st.tot_r12_steps++;
                        }
                    }
                }
                if ((int)(q1_16 ^ q1_15) < 0) continue;

                /* t = 17: one-shot multi-bit fixup */
                u32 c17_base = G_fn(q1_16, q1_15, q1_14) + P.w17;
                u32 q1_17 = q1_16 + rotl32(q1_13 + c17_base, 9); st.tot_r12_steps++;
                {
                    u32 d17 = q1_17 ^ q1_16;
                    u32 f17 = (((d17 >> 11) & 1u) << 2)
                            | (((d17 >> 2) & 1u) << 25)
                            | ((d17 >> 31) << 22);
                    if (f17) {
                        q1_13 ^= f17;
                        q1_17 = q1_16 + rotl32(q1_13 + c17_base, 9); st.tot_r12_steps++;
                        if ((int)(q1_17 ^ q1_16) < 0) {
                            q1_13 ^= (1u << 22);
                            q1_17 = q1_16 + rotl32(q1_13 + c17_base, 9); st.tot_r12_steps++;
                        }
                    }
                }
                if ((int)(q1_17 ^ q1_16) < 0) continue;

                /* t = 18: one-shot dual-bit fixup */
                u32 c18_base = G_fn(q1_17, q1_16, q1_15) + u_K18;
                u32 q1_18 = q1_17 + rotl32(q1_14 + c18_base, 14); st.tot_r12_steps++;
                {
                    u32 d18 = q1_18 ^ q1_17;
                    u32 e1615 = q1_16 ^ q1_15;
                    u32 f18 = (((d18 >> 26) & (~(e1615 >> 12)) & 1u) << 12)
                            | (((d18 >> 31) & (~(e1615 >> 17)) & 1u) << 17);
                    if (f18) {
                        q1_14 ^= f18;
                        q1_18 = q1_17 + rotl32(q1_14 + c18_base, 14); st.tot_r12_steps++;
                    }
                }
                if ((int)(q1_18 ^ q1_17) < 0) continue;

                /* t = 19 */
                u32 c19_base = G_fn(q1_18, q1_17, q1_16) + P.w19;
                u32 q1_19 = q1_18 + rotl32(q1_15 + c19_base, 20); st.tot_r12_steps++;
                if (((q1_19 ^ q1_18) & (1u << 22)) && (((q1_17 ^ q1_16) & (1u << 2)) == 0u)) {
                    u32 q15_n = q1_15 ^ (1u << 2);
                    u32 q12_n = rotr32(q1_16 - q15_n, 5) - (G_fn(q15_n, q1_14, q1_13) + P.w16);
                    st.tot_r12_steps++;
                    if ((int)(q12_n ^ q1_12) >= 0) {
                        q1_15 = q15_n; q1_12 = q12_n;
                        q1_19 = q1_18 + rotl32(q1_15 + c19_base, 20); st.tot_r12_steps++;
                    }
                }
                if ((int)(q1_19 ^ q1_18) < 0) {
                    if (((q1_17 ^ q1_16) & (1u << 11)) == 0u) {
                        u32 q15_n = q1_15 ^ (1u << 11);
                        u32 q12_n = rotr32(q1_16 - q15_n, 5) - (G_fn(q15_n, q1_14, q1_13) + P.w16);
                        st.tot_r12_steps++;
                        if ((int)(q12_n ^ q1_12) >= 0) {
                            q1_15 = q15_n; q1_12 = q12_n;
                            q1_19 = q1_18 + rotl32(q1_15 + c19_base, 20); st.tot_r12_steps++;
                        }
                    }
                    if ((int)(q1_19 ^ q1_18) < 0) continue;
                }

                /* t = 20 */
                u32 c20_base = G_fn(q1_19, q1_18, q1_17) + P.w20;
                u32 q1_20 = q1_19 + rotl32(q1_16 + c20_base, 5); st.tot_r12_steps++;
                if ((int)(q1_20 ^ q1_19) < 0) {
                    if (((q1_18 ^ q1_17) & (1u << 26)) == 0u) {
                        u32 q16_n = q1_16 ^ (1u << 26);
                        u32 q13_n = rotr32(q1_17 - q16_n, 9) - (G_fn(q16_n, q1_15, q1_14) + P.w17);
                        st.tot_r12_steps++;
                        if ((int)(q13_n ^ q1_13) >= 0) {
                            u32 q12_n = rotr32(q16_n - q1_15, 5) - (G_fn(q1_15, q1_14, q13_n) + P.w16);
                            st.tot_r12_steps++;
                            if ((int)(q12_n ^ q1_12) >= 0) {
                                q1_16 = q16_n; q1_13 = q13_n; q1_12 = q12_n;
                                q1_20 = q1_19 + rotl32(q1_16 + c20_base, 5); st.tot_r12_steps++;
                            }
                        }
                    }
                    if ((int)(q1_20 ^ q1_19) < 0) continue;
                }

                /* t = 21 */
                u32 c21_base = G_fn(q1_20, q1_19, q1_18) + P.w21;
                u32 q1_21 = q1_20 + rotl32(q1_17 + c21_base, 9); st.tot_r12_steps++;
                if ((int)(q1_21 ^ q1_20) < 0) {
                    if ((q1_16 & (1u << 22)) && (((q1_19 ^ q1_18) & (1u << 22)) == 0u)) {
                        u32 q17_n = q1_17 ^ (1u << 22);
                        u32 q14_n = rotr32(q1_18 - q17_n, 14) - (G_fn(q17_n, q1_16, q1_15) + u_K18);
                        st.tot_r12_steps++;
                        if ((int)(q14_n ^ q1_14) >= 0) {
                            u32 q13_n = rotr32(q17_n - q1_16, 9) - (G_fn(q1_16, q1_15, q14_n) + P.w17);
                            st.tot_r12_steps++;
                            if ((int)(q13_n ^ q1_13) >= 0) {
                                u32 q12_n = rotr32(q1_16 - q1_15, 5) - (G_fn(q1_15, q14_n, q13_n) + P.w16);
                                st.tot_r12_steps++;
                                if ((int)(q12_n ^ q1_12) >= 0) {
                                    q1_17 = q17_n; q1_14 = q14_n; q1_13 = q13_n; q1_12 = q12_n;
                                    q1_21 = q1_20 + rotl32(q1_17 + c21_base, 9); st.tot_r12_steps++;
                                }
                            }
                        }
                    }
                }
                if ((int)(q1_21 ^ q1_20) < 0) continue;

                /* t = 22..23 */
                u32 M15 = rotr32(q1_15 - q1_14, 22) - u_q1_11 - F_fn(q1_14, q1_13, q1_12) - H_MD5_K[15];
                u32 c22_base = G_fn(q1_21, q1_20, q1_19) + H_MD5_K[22];
                u32 q1_22 = q1_21 + rotl32(q1_18 + c22_base + M15, 14);
                st.tot_r12_steps++;
                if ((int)(q1_22 ^ q1_21) < 0) {
                    if (((q1_16 & (1u << 17)) == 0u) && (q1_17 & (1u << 17)) && (((q1_20 ^ q1_19) & (1u << 17)) == 0u)) {
                        u32 q18_n = q1_18 ^ (1u << 17);
                        u32 q15_n = rotr32(q1_19 - q18_n, 20) - (G_fn(q18_n, q1_17, q1_16) + P.w19);
                        st.tot_r12_steps++;
                        if ((int)(q15_n ^ q1_15) >= 0) {
                            u32 q14_n = rotr32(q18_n - q1_17, 14) - (G_fn(q1_17, q1_16, q15_n) + u_K18);
                            st.tot_r12_steps++;
                            if ((int)(q14_n ^ q1_14) >= 0) {
                                u32 q13_n = rotr32(q1_17 - q1_16, 9) - (G_fn(q1_16, q15_n, q14_n) + P.w17);
                                st.tot_r12_steps++;
                                if ((int)(q13_n ^ q1_13) >= 0) {
                                    u32 q12_n = rotr32(q1_16 - q15_n, 5) - (G_fn(q15_n, q14_n, q13_n) + P.w16);
                                    st.tot_r12_steps++;
                                    if ((int)(q12_n ^ q1_12) >= 0) {
                                        u32 m15_n = rotr32(q15_n - q14_n, 22) - u_q1_11 - F_fn(q14_n, q13_n, q12_n) - H_MD5_K[15];
                                        u32 q22_n = q1_21 + rotl32(q18_n + c22_base + m15_n, 14);
                                        st.tot_r12_steps++;
                                        if ((int)(q22_n ^ q1_21) >= 0) {
                                            q1_15 = q15_n; q1_14 = q14_n; q1_13 = q13_n; q1_12 = q12_n;
                                            M15 = m15_n; q1_22 = q22_n;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if ((int)(q1_22 ^ q1_21) < 0) continue;

                u32 q1_23 = q1_22 + rotl32(q1_19 + G_fn(q1_22, q1_21, q1_20) + P.w23, 20);
                st.tot_r12_steps++;
                if ((int)(q1_23 ^ q1_22) < 0) continue;

                u32 S12 = rotr32(q1_12 - u_q1_11, 7);
                u32 M13 = rotr32(q1_13 - q1_12, 12) - P.q1_9 - F_fn(q1_12, u_q1_11, P.q1_10) - H_MD5_K[13];
                u32 M14 = rotr32(q1_14 - q1_13, 17) - P.q1_10 - F_fn(q1_13, q1_12, u_q1_11) - H_MD5_K[14];

                process_r1_survivor<FIX27_MODE>(q1_20, q1_21, q1_22, q1_23, S12, M13, M14, M15);
            }

            if (b_cnt > 0u) flush_sB_partial();
        }
    }
};

/* ============================================================================
 * Generic Fallback Worker (non-lo9 bridge shapes)
 * ============================================================================ */
static void run_generic_worker(const Params &P, const TargetSlot *slots,
                               SharedJob &job, int worker_id, ThreadStats &st) {
    const u32 MSB = 0x80000000u;
    const u32 n_var = P.n_var;
    const u32 base_q8 = P.base_q8;
    const u32 C8 = P.C8;
    const u32 C9 = P.C9;
    const int n_tbits = P.n_tbits;
    const int contig = P.contig_tbits;
    const u32 *q1 = P.base_q1 + 4;
    const u32 *q2 = P.base_q2 + 4;

    while (!job.stop_flag.load(std::memory_order_relaxed)) {
        u64 chunk = job.next_chunk.fetch_add(1ULL, std::memory_order_relaxed);
        u64 s64 = job.seed ^ ((u64)(worker_id + 1) * 0x9e3779b97f4a7c15ULL) ^ ((chunk + 1ULL) * 0xbf58476d1ce4e5b9ULL);
        u64 rng = splitmix64(s64);
        if (!rng) rng = (u64)(worker_id + 1) ^ ((chunk + 1ULL) << 32) ^ 1ULL;

        for (int it = 0; it < 1024; it++) {
            if ((it & 15) == 0 && job.stop_flag.load(std::memory_order_relaxed)) break;

            u32 M10 = P.M_pre[10], M11 = 0u, M12 = 0u, M13 = 0u, M14 = 0u, M15 = 0u;
            u32 q1_10 = q1[10], q2_10 = q2[10], q1_11 = 0u, q2_11 = 0u;
            u32 q1_12 = 0u, q1_13 = 0u, q1_14 = 0u, q1_15 = 0u;
            u32 q1_16 = 0u, q1_17 = 0u, q1_18 = 0u, q1_19 = 0u;
            u32 q1_20 = 0u, q1_21 = 0u, q1_22 = 0u, q1_23 = 0u;

            u64 r0 = xorshift64(rng);
            u32 rb = (u32)r0;
            u32 r_q11 = (u32)(r0 >> 32);
            u32 m_b = (rb & 1u) << 31;
            u32 m_b1 = m_b ^ MSB;
            u32 m_c = ((rb >> 1) & 1u) << 31;

            q1_11 = (r_q11 & 0x7FFFFFFFu) | m_b;
            M11 = rotr32(q1_11 - q1_10, 22) - q1[7] - F_fn(q1_10, q1[9], q1[8]) - H_MD5_K[11];
            q2_11 = q2_10 + rotl32(q2[7] + F_fn(q2_10, q2[9], q2[8]) + M11 + H_MD5_K[11], 22);
            st.tot_r12_steps += 2ULL;
            if (q2_11 - q1_11 != MSB) continue;

            u64 r1 = xorshift64(rng);
            u64 r2 = xorshift64(rng);
            q1_12 = ((u32)r1 & 0x7FFFFFFFu) | m_b1;
            q1_13 = ((u32)(r1 >> 32) & 0x7FFFFFFFu) | m_b1;
            q1_14 = ((u32)r2 & 0x7FFFFFFFu) | m_c;
            q1_15 = ((((u32)(r2 >> 32) & 0x7FFFFFFFu) & ~(1u << 22)) | (q1_14 & (1u << 22))) | m_c;

            u32 c16_base = G_fn(q1_15, q1_14, q1_13) + P.w16;
            q1_16 = q1_15 + rotl32(q1_12 + c16_base, 5); st.tot_r12_steps++;
            if ((q1_16 ^ q1_15) & MSB) {
                q1_12 ^= (1u << 26);
                q1_16 = q1_15 + rotl32(q1_12 + c16_base, 5); st.tot_r12_steps++;
                if ((q1_16 ^ q1_15) & MSB) continue;
            }
            u32 c17_base = G_fn(q1_16, q1_15, q1_14) + P.w17;
            q1_17 = q1_16 + rotl32(q1_13 + c17_base, 9); st.tot_r12_steps++;
            if ((q1_17 ^ q1_16) & MSB) {
                q1_13 ^= (1u << 22);
                q1_17 = q1_16 + rotl32(q1_13 + c17_base, 9); st.tot_r12_steps++;
                if ((q1_17 ^ q1_16) & MSB) continue;
            }
            q1_18 = q1_17 + rotl32(q1_14 + G_fn(q1_17, q1_16, q1_15) + M11 + H_MD5_K[18], 14); st.tot_r12_steps++;
            if ((q1_18 ^ q1_17) & MSB) continue;
            q1_19 = q1_18 + rotl32(q1_15 + G_fn(q1_18, q1_17, q1_16) + P.w19, 20); st.tot_r12_steps++;
            if ((q1_19 ^ q1_18) & MSB) continue;
            q1_20 = q1_19 + rotl32(q1_16 + G_fn(q1_19, q1_18, q1_17) + P.w20, 5); st.tot_r12_steps++;
            if ((q1_20 ^ q1_19) & MSB) continue;
            q1_21 = q1_20 + rotl32(q1_17 + G_fn(q1_20, q1_19, q1_18) + M10 + H_MD5_K[21], 9); st.tot_r12_steps++;
            if ((q1_21 ^ q1_20) & MSB) continue;
            M15 = rotr32(q1_15 - q1_14, 22) - q1_11 - F_fn(q1_14, q1_13, q1_12) - H_MD5_K[15];
            q1_22 = q1_21 + rotl32(q1_18 + G_fn(q1_21, q1_20, q1_19) + M15 + H_MD5_K[22], 14); st.tot_r12_steps++;
            if ((q1_22 ^ q1_21) & MSB) continue;
            q1_23 = q1_22 + rotl32(q1_19 + G_fn(q1_22, q1_21, q1_20) + P.w23, 20); st.tot_r12_steps++;
            if ((q1_23 ^ q1_22) & MSB) continue;

            const u32 C12 = F_fn(q1_11, q1_10, q1[9]) + H_MD5_K[12];
            u32 S12 = rotr32(q1_12 - q1_11, 7);
            M12 = S12 - base_q8 - C12;
            M13 = rotr32(q1_13 - q1_12, 12) - q1[9] - F_fn(q1_12, q1_11, q1_10) - H_MD5_K[13];
            M14 = rotr32(q1_14 - q1_13, 17) - q1_10 - F_fn(q1_13, q1_12, q1_11) - H_MD5_K[14];

            u32 q2_12 = q2_11 + rotl32(q2[8] + F_fn(q2_11, q2_10, q2[9]) + M12 + H_MD5_K[12], 7); st.tot_r12_steps++;
            if (q2_12 - q1_12 != MSB) continue;
            u32 q2_13 = q2_12 + rotl32(q2[9] + F_fn(q2_12, q2_11, q2_10) + M13 + H_MD5_K[13], 12); st.tot_r12_steps++;
            if (q2_13 - q1_13 != MSB) continue;
            u32 q2_14 = q2_13 + rotl32(q2_10 + F_fn(q2_13, q2_12, q2_11) + M14 + H_MD5_K[14], 17); st.tot_r12_steps++;
            if (q2_14 - q1_14 != MSB) continue;
            u32 q2_15 = q2_14 + rotl32(q2_11 + F_fn(q2_14, q2_13, q2_12) + M15 + H_MD5_K[15], 22); st.tot_r12_steps++;
            if (q2_15 - q1_15 != MSB) continue;

            const u32 w25 = M14 + H_MD5_K[25];
            const u32 w28 = M13 + H_MD5_K[28];
            const u32 base24 = q1_20 + G_fn(q1_23, q1_22, q1_21) + H_MD5_K[24];

            for (u32 idx = 0u; idx < n_var; idx++) {
                if ((idx & 255u) == 0u && job.stop_flag.load(std::memory_order_relaxed)) break;
                u32 q8_cur;
                if (contig) q8_cur = base_q8 ^ idx;
                else {
                    u32 d = 0u;
                    for (int b = 0; b < n_tbits; b++) if ((idx >> b) & 1u) d |= (1u << P.tbits[b]);
                    q8_cur = base_q8 ^ d;
                }
                u32 a1 = q1_20, b1 = q1_23, c1 = q1_22, d1 = q1_21;
                u32 m9 = rotr32(q1[9] - q8_cur, 12) - C9 - F_fn(q8_cur, q1[7], q1[6]);
                u32 nb = b1 + rotl32(base24 + m9, 5); st.tot_r12_steps++;
                if ((nb ^ b1) & MSB) continue;
                a1 = d1; d1 = c1; c1 = b1; b1 = nb;
                nb = b1 + rotl32(a1 + G_fn(b1, c1, d1) + w25, 9); st.tot_r12_steps++;
                if ((nb ^ b1) & MSB) continue;
                a1 = d1; d1 = c1; c1 = b1; b1 = nb;
                nb = b1 + rotl32(a1 + G_fn(b1, c1, d1) + P.w26, 14); st.tot_r12_steps++;
                if ((nb ^ b1) & MSB) continue;
                a1 = d1; d1 = c1; c1 = b1; b1 = nb;
                u32 m8 = rotr32(q8_cur - q1[7], 7) - C8;
                nb = b1 + rotl32(a1 + G_fn(b1, c1, d1) + m8 + H_MD5_K[27], 20); st.tot_r12_steps++;
                if ((nb ^ b1) & MSB) continue;
                a1 = d1; d1 = c1; c1 = b1; b1 = nb;
                nb = b1 + rotl32(a1 + G_fn(b1, c1, d1) + w28, 5); st.tot_r12_steps++;
                if ((nb ^ b1) & MSB) continue;
                a1 = d1; d1 = c1; c1 = b1; b1 = nb;
                nb = b1 + rotl32(a1 + G_fn(b1, c1, d1) + P.w29, 9); st.tot_r12_steps++;
                if ((nb ^ b1) & MSB) continue;
                a1 = d1; d1 = c1; c1 = b1; b1 = nb;
                nb = b1 + rotl32(a1 + G_fn(b1, c1, d1) + P.w30, 14); st.tot_r12_steps++;
                if ((nb ^ b1) & MSB) continue;
                a1 = d1; d1 = c1; c1 = b1; b1 = nb;
                u32 m12 = S12 - q8_cur - C12;
                nb = b1 + rotl32(a1 + G_fn(b1, c1, d1) + m12 + H_MD5_K[31], 20); st.tot_r12_steps++;
                a1 = d1; d1 = c1; c1 = b1; b1 = nb;
                st.tot_s48++;
                eval_r3_r4_scalar(P, slots, a1, b1, c1, d1, m8, m9, M10, M11, m12, M13, M14, M15, job, st);
            }
        }
    }
}

/* ============================================================================
 * Persistent Thread Pool (Zero idle CPU, sub-ms wakeup & early stop)
 * ============================================================================ */
struct WorkerPool {
    int n_threads = 1;
    std::vector<std::thread> workers;
    std::vector<ThreadStats> tstats;

    std::mutex mtx;
    std::condition_variable start_cv;
    std::condition_variable done_cv;
    u64 epoch = 0ULL;
    int active_workers = 0;
    bool shutdown = false;
    SharedJob *cur_job = nullptr;

    void start(int nt) {
        if (nt < 1) nt = 1;
        n_threads = nt;
        tstats.resize((size_t)nt);
        workers.reserve((size_t)nt);
        for (int wid = 0; wid < nt; wid++) {
            workers.emplace_back([this, wid]() { worker_loop(wid); });
        }
    }

    void worker_loop(int wid) {
        u64 seen_epoch = 0ULL;
        for (;;) {
            SharedJob *job = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx);
                start_cv.wait(lk, [&]() { return shutdown || epoch != seen_epoch; });
                if (shutdown) return;
                seen_epoch = epoch;
                job = cur_job;
            }

            ThreadStats local_st;
            const Params &P = *job->P;
            const TargetSlot *slots = job->ts->slots;

            if (P.fast_interval) {
                FastWorkerCtx ctx(P, slots, *job);
                if (P.fix27_mode == 1)      ctx.run_worker<1>(wid);
                else if (P.fix27_mode == 2) ctx.run_worker<2>(wid);
                else                        ctx.run_worker<0>(wid);
                local_st = ctx.st;
            } else {
                run_generic_worker(P, slots, *job, wid, local_st);
            }

            tstats[(size_t)wid] = local_st;
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (--active_workers == 0) done_cv.notify_one();
            }
        }
    }

    void run_job(SharedJob &job, double timeout_s, ThreadStats &tot) {
        tot = ThreadStats{};
        {
            std::lock_guard<std::mutex> lk(mtx);
            cur_job = &job;
            active_workers = n_threads;
            epoch++;
        }
        start_cv.notify_all();

        auto deadline = std::chrono::steady_clock::now()
                      + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                            std::chrono::duration<double>(timeout_s > 0.0 ? timeout_s : 0.0));
        {
            std::unique_lock<std::mutex> lk(mtx);
            if (!done_cv.wait_until(lk, deadline, [&]() { return active_workers == 0; })) {
                job.stop_flag.store(1, std::memory_order_release);
                done_cv.wait(lk, [&]() { return active_workers == 0; });
            }
        }

        for (int i = 0; i < n_threads; i++) {
            const ThreadStats &s = tstats[(size_t)i];
            tot.tot_s48        += s.tot_s48;
            tot.tot_r12_steps  += s.tot_r12_steps;
            tot.tot_r4_steps   += s.tot_r4_steps;
            tot.tot_dev_checks += s.tot_dev_checks;
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            shutdown = true;
        }
        start_cv.notify_all();
        for (auto &t : workers) {
            if (t.joinable()) t.join();
        }
        workers.clear();
    }
};

/* ============================================================================
 * Daemon Context, Job Setup (current predicates), and Protocol Loop
 * ============================================================================ */
struct DaemonCtx {
    int threads = DEFAULT_CPU_THREADS;
    int has_loaded = 0;
    TargetSet loaded{};
    WorkerPool pool;
};

static int daemon_load_targets_inline(DaemonCtx *ctx, int n_lines) {
    if (n_lines <= 0 || n_lines > 1000000) return 0;
    u32 (*arr)[4] = (u32 (*)[4])malloc((size_t)n_lines * sizeof(*arr));
    if (!arr) return 0;
    size_t n = 0;
    char ln[256];
    for (int i = 0; i < n_lines; i++) {
        if (!fgets(ln, sizeof(ln), stdin)) { free(arr); return 0; }
        u32 a, b, c, d;
        if (sscanf(ln, "%x %x %x %x", &a, &b, &c, &d) == 4) {
            arr[n][0] = a; arr[n][1] = b; arr[n][2] = c; arr[n][3] = d;
            n++;
        }
    }
    TargetSet ts;
    int ok = build_targets_set(arr, n, &ts);
    free(arr);
    if (!ok) return 0;
    if (ctx->has_loaded && ctx->loaded.slots) free(ctx->loaded.slots);
    ctx->loaded = ts;
    ctx->has_loaded = 1;
    return 1;
}

static int solve_one_job(DaemonCtx *ctx, const u32 H1[4], const u32 H2[4],
                         const u32 M_pre[16], double timeout_s, u64 seed) {
    static constexpr int K = 11;
    struct timespec t_job0, t_job1;
    clock_gettime(CLOCK_MONOTONIC, &t_job0);

    if (!ctx->has_loaded) {
        printf("RESULT_JSON {\"ok\":false,\"err\":\"no_targets_loaded\"}\n");
        fflush(stdout);
        return 1;
    }
    const TargetSet *ts = &ctx->loaded;

    Params P;
    memset(&P, 0, sizeof(P));
    for (int i = 0; i < 4; i++) { P.H1[i] = H1[i]; P.H2[i] = H2[i]; }
    P.K = K;
    for (int i = 0; i < K; i++) P.M_pre[i] = M_pre[i];
    P.ht_mask = (u32)(ts->cap - 1);
    P.bloom64 = ts->bloom64;
    P.v0_bloom64 = ts->v0_bloom64;
    P.v0_count = ts->v0_count;
    memcpy(P.v0_list, ts->v0_list, sizeof(P.v0_list));
    P.t_abort = ts->t_abort;

    u64 host_setup_steps = 0ULL;
    u32 *bq1 = P.base_q1, *bq2 = P.base_q2;
    bq1[0] = P.H1[0]; bq1[1] = P.H1[3]; bq1[2] = P.H1[2]; bq1[3] = P.H1[1];
    bq2[0] = P.H2[0]; bq2[1] = P.H2[3]; bq2[2] = P.H2[2]; bq2[3] = P.H2[1];
    for (int t = 0; t < K; t++) {
        bq1[t + 4] = bq1[t + 3] + rotl32(bq1[t] + F_fn(bq1[t + 3], bq1[t + 2], bq1[t + 1]) + P.M_pre[t] + H_MD5_K[t], H_MD5_S[t]);
        bq2[t + 4] = bq2[t + 3] + rotl32(bq2[t] + F_fn(bq2[t + 3], bq2[t + 2], bq2[t + 1]) + P.M_pre[t] + H_MD5_K[t], H_MD5_S[t]);
        host_setup_steps += 2ULL;
    }
    u32 *q1 = bq1 + 4, *q2 = bq2 + 4;
    P.base_q8 = q1[8];
    P.q8_hi = q1[8] & ~0x1FFu;
    P.q1_6 = q1[6]; P.q1_7 = q1[7]; P.q1_9 = q1[9]; P.q1_10 = q1[10];
    P.C8 = q1[4] + F_fn(q1[7], q1[6], q1[5]) + H_MD5_K[8];
    P.C9 = q1[5] + H_MD5_K[9];
    P.C11 = q1[7] + F_fn(q1[10], q1[9], q1[8]) + H_MD5_K[11];
    P.k27_sub_C8 = H_MD5_K[27] - P.C8;

    P.w16 = P.M_pre[1]  + H_MD5_K[16];
    P.w17 = P.M_pre[6]  + H_MD5_K[17];
    P.w19 = P.M_pre[0]  + H_MD5_K[19];
    P.w20 = P.M_pre[5]  + H_MD5_K[20];
    P.w21 = P.M_pre[10] + H_MD5_K[21];
    P.w23 = P.M_pre[4]  + H_MD5_K[23];
    P.w26 = P.M_pre[3]  + H_MD5_K[26];
    P.w29 = P.M_pre[2]  + H_MD5_K[29];
    P.w30 = P.M_pre[7]  + H_MD5_K[30];
    P.r3_w32 = P.M_pre[5]  + H_MD5_K[32];
    P.r3_w36 = P.M_pre[1]  + H_MD5_K[36];
    P.r3_w37 = P.M_pre[4]  + H_MD5_K[37];
    P.r3_w38 = P.M_pre[7]  + H_MD5_K[38];
    P.r3_w39 = P.M_pre[10] + H_MD5_K[39];
    P.r3_w41 = P.M_pre[0]  + H_MD5_K[41];
    P.r3_w42 = P.M_pre[3]  + H_MD5_K[42];
    P.r3_w43 = P.M_pre[6]  + H_MD5_K[43];
    P.r3_w47 = P.M_pre[2]  + H_MD5_K[47];
    P.r4_w48 = P.M_pre[0]  + H_MD5_K[48];
    P.r4_w49 = P.M_pre[7]  + H_MD5_K[49];
    P.r4_w51 = P.M_pre[5]  + H_MD5_K[51];
    P.r4_w53 = P.M_pre[3]  + H_MD5_K[53];
    P.r4_w55 = P.M_pre[1]  + H_MD5_K[55];
    P.r4_w58 = P.M_pre[6]  + H_MD5_K[58];
    P.r4_w60 = P.M_pre[4]  + H_MD5_K[60];
    P.r4_w62 = P.M_pre[2]  + H_MD5_K[62];

    u32 dQ7 = q2[7] - q1[7];
    P.fast_r1 = (q2[8] == q1[8] && q2[9] == q1[9] && q2[10] == q1[10]
                 && (q1[9] & 0x80000000u) == 0u && (q1[10] & 0x80000000u) == 0u
                 && (dQ7 == 0x00000200u || dQ7 == 0xFFFFFE00u)) ? 1 : 0;
    P.need_x11_bit9 = (dQ7 == 0xFFFFFE00u) ? (1u << 9) : 0u;

    u32 f_neut = ((~(q1[6] ^ q2[6])) & (~(q1[7] ^ q2[7])))
               | ((~(q1[6] ^ q1[7])) & (~(q2[6] ^ q2[7])));
    u32 pre_cond = (~q1[9]) & q1[10] & f_neut & (~(q1[8] ^ q2[8])) & 0x7FFFFFFFu;

    int lo9_ok = 0;
    if (P.fast_r1 && ((pre_cond & 0x1FFu) == 0x1FFu) && ((q1[9] & 0x1FFu) == 0u)) {
        lo9_ok = 1;
        const u32 eps[3] = { 0u, 1u, 0x1FFu };
        const u32 q8_lo9 = q1[8] & 0x1FFu;
        for (int e = 0; e < 3 && lo9_ok; e++) {
            if (!check_q8_mask_valid(K, q1, q2, P.M_pre, P.C8, P.C9, eps[e], &host_setup_steps)) lo9_ok = 0;
            if (lo9_ok && !check_q8_mask_valid(K, q1, q2, P.M_pre, P.C8, P.C9, q8_lo9 ^ eps[e], &host_setup_steps)) lo9_ok = 0;
        }
        for (int b = 0; b < 9 && lo9_ok; b++) {
            if (!check_q8_mask_valid(K, q1, q2, P.M_pre, P.C8, P.C9, 1u << b, &host_setup_steps)) lo9_ok = 0;
        }
    }

    if (P.fast_r1 && lo9_ok) {
        P.fast_interval = 1;
        for (int b = 0; b < 9; b++) { P.tbits[P.n_tbits++] = (u8)b; P.tbits_mask |= (1u << b); }
        const u32 eps[3] = { 0u, 1u, 0x1FFu };
        const u32 q8_lo9 = q1[8] & 0x1FFu;
        int cand_order[16];
        int n_cand = 0;
        cand_order[n_cand++] = 18;
        cand_order[n_cand++] = 9;
        for (int j = 10; j <= 30; j++) {
            if (j == 18 || (j >= 23 && j <= 29)) continue;
            cand_order[n_cand++] = j;
        }
        int safe_ex[4] = { -1, -1, -1, -1 };
        int n_ex = 0;
        const int max_ex = 4;
        for (int ci = 0; ci < n_cand && n_ex < max_ex; ci++) {
            int j = cand_order[ci];
            if (!((pre_cond >> j) & 1u)) continue;
            int ok_j = 1;
            u32 mj = 1u << j;
            int n_sub_chk = 1 << n_ex;
            for (int sub = 0; sub < n_sub_chk && ok_j; sub++) {
                u32 msub = mj;
                for (int b = 0; b < n_ex; b++) if ((sub >> b) & 1) msub |= (1u << safe_ex[b]);
                for (int e = 0; e < 3 && ok_j; e++) {
                    if (!check_q8_mask_valid(K, q1, q2, P.M_pre, P.C8, P.C9, msub ^ eps[e], &host_setup_steps)) ok_j = 0;
                    if (ok_j && !check_q8_mask_valid(K, q1, q2, P.M_pre, P.C8, P.C9, msub ^ q8_lo9 ^ eps[e], &host_setup_steps)) ok_j = 0;
                }
            }
            if (ok_j) {
                safe_ex[n_ex++] = j;
                P.tbits[P.n_tbits++] = (u8)j;
                P.tbits_mask |= mj;
            }
        }

        int fix27_bit = -1;
        P.fix27_mode = 0;
        for (int b = 0; b < n_ex; b++) {
            if (safe_ex[b] == 18) {
                fix27_bit = 18; P.fix27_mode = 1;
                break;
            }
        }
        if (P.fix27_mode == 0 && n_ex >= 2) {
            for (int b = 0; b < n_ex; b++) {
                if (safe_ex[b] == 9 && (((q1[7] ^ q1[6]) & (1u << 9)) == 0u)) {
                    fix27_bit = 9; P.fix27_mode = 2;
                    break;
                }
            }
        }

        int loop_ex[4] = { -1, -1, -1, -1 };
        int n_loop_ex = 0;
        for (int b = 0; b < n_ex; b++) {
            if (safe_ex[b] == fix27_bit) continue;
            if (n_loop_ex < 3) loop_ex[n_loop_ex++] = safe_ex[b];
        }

        P.n_ex_loop = n_loop_ex;
        P.n_pf_lo = (n_loop_ex <= 2) ? n_loop_ex : 2;
        P.n_pf_hi = n_loop_ex - P.n_pf_lo;
        P.min_pairs = (n_loop_ex >= 2) ? 16u : 8u;

        int use_margin = (PF_MARGIN_SHIFT > 0) && ((n_loop_ex >= 2) || (P.fix27_mode != 0 && n_loop_ex >= 1));
        P.pf_margin = use_margin ? (1u << PF_MARGIN_SHIFT) : 0u;
        P.pf_range  = 0x80000000u - 2u * P.pf_margin;

        P.ex_lo_bit0 = (P.n_pf_lo >= 1) ? (1u << loop_ex[0]) : 0u;
        P.ex_lo_bit1 = (P.n_pf_lo >= 2) ? (1u << loop_ex[1]) : 0u;
        P.ex_hi_bit0 = (P.n_pf_hi >= 1) ? (1u << loop_ex[P.n_pf_lo + 0]) : 0u;
        P.ex_hi_bit1 = (P.n_pf_hi >= 2) ? (1u << loop_ex[P.n_pf_lo + 1]) : 0u;

        u32 q8_p0 = P.q8_hi | 1u;
        u32 q9_sub_p0 = P.q1_9 - q8_p0;
        u32 fp0 = F_fn(q8_p0, P.q1_7, P.q1_6);
        u32 m9_0_p0 = (q9_sub_p0 >> 12) & 0xFu;
        u32 m9_9_p0 = ((q9_sub_p0 >> 21) - (fp0 >> 9)) & 0xFu;
        P.ex_dm0_pack = 0ULL;
        P.ex_dm9_pack = 0ULL;
        int n_hi = 1 << P.n_pf_hi;
        int n_lo = 1 << P.n_pf_lo;
        for (int eh = 0; eh < n_hi; eh++) {
            for (int el = 0; el < n_lo; el++) {
                int ei = (eh << P.n_pf_lo) | el;
                u32 em = 0u;
                for (int b = 0; b < n_loop_ex; b++) if ((ei >> b) & 1) em |= (1u << loop_ex[b]);
                u32 q8_e = (P.q8_hi ^ em) | 1u;
                u32 q9_sub_e = P.q1_9 - q8_e;
                u32 fe = F_fn(q8_e, P.q1_7, P.q1_6);
                u64 dm0 = (u64)((((q9_sub_e >> 12) - m9_0_p0) + (fp0 & 0xFu)) & 0xFu);
                u64 dm9 = (u64)((((q9_sub_e >> 21) - (fe >> 9)) - m9_9_p0) & 0xFu);
                P.ex_dm0_pack |= (dm0 << (ei * 4));
                P.ex_dm9_pack |= (dm9 << (ei * 4));
            }
        }
        P.n_var = (1u << (9 + n_ex));
        P.contig_tbits = (n_ex == 0) ? 1 : 0;
    } else {
        P.fast_interval = 0;
        u64 trng = 0x517cc1b727220a95ULL ^ seed;
        for (int j = 0; j < 31 && P.n_tbits < 18; j++) {
            if (!((pre_cond >> j) & 1u)) continue;
            if (!check_q8_mask_valid(K, q1, q2, P.M_pre, P.C8, P.C9, 1u << j, &host_setup_steps)) continue;
            int sub_ok = 1;
            if (P.n_tbits > 0) {
                int n_test = (P.n_tbits <= 8) ? (1 << P.n_tbits) : 256;
                for (int it = 0; it < n_test; it++) {
                    u32 msk = 1u << j;
                    u32 pick = (P.n_tbits <= 8) ? (u32)it : (rng32_h(trng) & ((1u << P.n_tbits) - 1u));
                    for (int b = 0; b < P.n_tbits; b++)
                        if ((pick >> b) & 1u) msk |= (1u << P.tbits[b]);
                    if (!check_q8_mask_valid(K, q1, q2, P.M_pre, P.C8, P.C9, msk, &host_setup_steps)) { sub_ok = 0; break; }
                }
            }
            if (sub_ok) { P.tbits[P.n_tbits++] = (u8)j; P.tbits_mask |= (1u << j); }
        }
        if (P.n_tbits < 1) {
            printf("RESULT_JSON {\"ok\":false,\"err\":\"n_tbits_0\",\"n_tbits\":0}\n");
            fflush(stdout);
            return 2;
        }
        P.n_var = (P.n_tbits >= 18) ? (1u << 18) : (1u << P.n_tbits);
        P.contig_tbits = (P.n_tbits < 32 && P.tbits_mask == ((1u << P.n_tbits) - 1u)) ? 1 : 0;
    }

    SharedJob job{};
    job.P = &P;
    job.ts = ts;
    job.seed = seed;
    memset(job.M, 0, sizeof(job.M));
    memset(job.v, 0, sizeof(job.v));

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    ThreadStats tot;
    ctx->pool.run_job(job, timeout_s, tot);

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double dt = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);

    int found = job.found.load(std::memory_order_acquire);
    u32 v_ok[4] = { 0u, 0u, 0u, 0u };
    int verified = 0;
    u64 host_verify_steps = 0ULL;
    if (found) {
        verified = verify_M_full_host(P.H1, P.H2, job.M, ts->slots, ts->cap, v_ok);
        host_verify_steps = 128ULL;
    }

    u64 exact_md5_steps = host_setup_steps
                        + tot.tot_r12_steps
                        + 16ULL * tot.tot_s48
                        + tot.tot_r4_steps
                        + 128ULL * tot.tot_dev_checks
                        + host_verify_steps;
    double exact_md5_ce = (double)exact_md5_steps / 64.0;

    if (!found) {
        clock_gettime(CLOCK_MONOTONIC, &t_job1);
        double tot_s = (t_job1.tv_sec - t_job0.tv_sec) + 1e-9 * (t_job1.tv_nsec - t_job0.tv_nsec);
        printf("RESULT_JSON {\"ok\":false,\"err\":\"timeout\",\"dt_s\":%.4f,\"tot_s\":%.4f,"
               "\"tot_s48\":%llu,\"exact_md5_steps\":%llu}\n",
               dt, tot_s, (unsigned long long)tot.tot_s48, (unsigned long long)exact_md5_steps);
        fflush(stdout);
        return 3;
    }

    if (!verified) {
        printf("RESULT_JSON {\"ok\":false,\"err\":\"verify_failed\",\"dt_s\":%.4f}\n", dt);
        fflush(stdout);
        return 4;
    }

    clock_gettime(CLOCK_MONOTONIC, &t_job1);
    double tot_s = (t_job1.tv_sec - t_job0.tv_sec) + 1e-9 * (t_job1.tv_nsec - t_job0.tv_nsec);
    printf("RESULT_JSON {\"ok\":true,\"dt_s\":%.4f,\"tot_s\":%.4f,"
           "\"step48\":%llu,\"tot_s48\":%llu,\"exact_md5_steps\":%llu,\"exact_md5_ce\":%.2f,"
           "\"v\":[\"%08x\",\"%08x\",\"%08x\",\"%08x\"],\"M\":[",
           dt, tot_s, (unsigned long long)tot.tot_s48, (unsigned long long)tot.tot_s48,
           (unsigned long long)exact_md5_steps, exact_md5_ce,
           v_ok[0], v_ok[1], v_ok[2], v_ok[3]);
    for (int i = 0; i < 16; i++) printf("%s\"%08x\"", i ? "," : "", job.M[i]);
    printf("]}\n");
    fflush(stdout);
    return 0;
}

static void free_ctx(DaemonCtx *ctx) {
    ctx->pool.stop();
    if (ctx->has_loaded && ctx->loaded.slots) free(ctx->loaded.slots);
}

int main(int argc, char **argv) {
    init_simd_tables();

    int daemon = 0;
    int threads = DEFAULT_CPU_THREADS;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--daemon")) daemon = 1;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 2; }
    }
    if (!daemon) {
        fprintf(stderr, "Usage: %s --daemon [--threads N]\n", argv[0]);
        return 2;
    }
    if (threads < 1) threads = 1;

    DaemonCtx ctx;
    ctx.threads = threads;
    ctx.pool.start(threads);

    printf("DAEMON_READY threads=%d backend=%s simd_w=%u\n", threads, SIMD_BACKEND, SIMD_W);
    fflush(stdout);
    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        char *toks[64];
        int nt = 0;
        char *p = strtok(line, " \t\r\n");
        while (p && nt < 64) { toks[nt++] = p; p = strtok(NULL, " \t\r\n"); }
        if (nt == 0) continue;
        if (!strcmp(toks[0], "QUIT")) break;
        if (!strcmp(toks[0], "TARGETS")) {
            if (nt < 2 || !daemon_load_targets_inline(&ctx, atoi(toks[1]))) {
                printf("LOAD_JSON {\"ok\":false}\n");
                fflush(stdout);
                continue;
            }
            printf("LOAD_JSON {\"ok\":true,\"targets\":%zu}\n", ctx.loaded.count);
            fflush(stdout);
        } else if (!strcmp(toks[0], "SOLVE")) {
            u32 H1[4], H2[4], M_pre[16];
            memset(M_pre, 0, sizeof(M_pre));
            int K = (nt >= 10) ? atoi(toks[9]) : 0;
            if (K != 11 || nt < 23) {
                printf("RESULT_JSON {\"ok\":false,\"err\":\"bad_args\"}\n");
                fflush(stdout);
                continue;
            }
            for (int i = 0; i < 4; i++) H1[i] = (u32)strtoul(toks[1 + i], NULL, 16);
            for (int i = 0; i < 4; i++) H2[i] = (u32)strtoul(toks[5 + i], NULL, 16);
            for (int i = 0; i < 11; i++) M_pre[i] = (u32)strtoul(toks[10 + i], NULL, 16);
            double job_timeout_s = atof(toks[21]);
            u64 job_seed = strtoull(toks[22], NULL, 10);
            solve_one_job(&ctx, H1, H2, M_pre, job_timeout_s, job_seed);
        } else {
            printf("RESULT_JSON {\"ok\":false,\"err\":\"unknown_cmd\"}\n");
            fflush(stdout);
        }
    }
    free_ctx(&ctx);
    return 0;
}
