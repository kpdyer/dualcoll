/*
 * m_rerand_cpu.cpp - SIMD scan for decomposable MD5 rerandomization blocks R.
 *
 * Evaluates candidate identical 64-byte blocks R across (H_A, H_B) in parallel
 * SIMD batches and uses register-resident Bloom/bitmap filters over the a_table
 * and d_table coverage sets to discard non-decomposable differences -dH_R before
 * forwarding surviving candidates to eval_cleanup for full plan costing.
 */

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "md5_common.h"

#if defined(__AVX512F__) && defined(__AVX512VL__)
#include <immintrin.h>
#define RERAND_BACKEND_AVX512 1
#define RERAND_BACKEND_NAME "cpu_avx512"
#elif defined(__AVX2__)
#include <immintrin.h>
#define RERAND_BACKEND_AVX2 1
#define RERAND_BACKEND_NAME "cpu_avx2"
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define RERAND_BACKEND_NEON 1
#define RERAND_BACKEND_NAME "cpu_neon"
#else
#define RERAND_BACKEND_NAME "cpu_scalar"
#endif

typedef uint8_t  u8;
typedef uint32_t u32;
typedef uint64_t u64;

static const u32 BLK_BLOOM_WORDS = 16384u; // 16384 x 8B = 128 KiB (L2-resident per core, stays 4-bit up to 480K A entries)
static const u32 BLK_BLOOM_MASK  = BLK_BLOOM_WORDS - 1u;
static const u32 DEFAULT_MAX_HITS = 2048u;
static const u32 DEFAULT_TILE_PAIRS = 24576u; // Divisible by 1, 8, 16, 32 (~0.5ms/tile/thread)

struct alignas(8)  BloomWord { u32 x, y; };
struct alignas(16) SlotA     { u32 key, a_idx, dv_d, n_blks; };
struct alignas(8)  SlotD     { u32 key, d_idx; };
struct HitRec                { u32 m[16]; u32 a_idx, d_idx; };

struct alignas(64) ChunkConst {
    u32 m[15];
    u32 mk[64];
    u32 bb1, bc1, c15_1;
    u32 bb2, bc2, c15_2;
    u32 s16_1, s16_2;
    u32 g16_ndc1, g16_ndc2;
    u32 dh0, dh3;
    u32 m15_base;
};

struct alignas(64) WorkerStats {
    u64 pairs = 0;
    u64 ht_probes = 0;
    u64 a_hits = 0;
    u64 bloom_probes = 0;
};

struct Tables {
    u32 a_cap = 0, a_n = 0, a_mask = 0;
    u32 d_cap = 0, d_n = 0, d_mask = 0;
    u32 min_tz = 0, da_tz_mask = 0;
    int bloom_bits = 6;
    BloomWord *blk_bloom = nullptr;
    SlotA *h_a = nullptr;
    void *d_mmap = nullptr;
    size_t d_mmap_sz = 0;
    const SlotD *h_d = nullptr;

    void cleanup() {
        if (blk_bloom) { free(blk_bloom); blk_bloom = nullptr; }
        if (h_a) { free(h_a); h_a = nullptr; }
        if (d_mmap && d_mmap != MAP_FAILED) { munmap(d_mmap, d_mmap_sz); d_mmap = nullptr; }
        h_d = nullptr;
    }
};

static inline u32 d_ht_hash(u32 k, u32 mask) {
    return ((k ^ (k >> 16)) * 0x7feb352du) & mask;
}

template <int BLOOM_BITS>
static inline void a_bloom_and_hash(
    u32 ks, u32 a_mask, u32 &widx, u32 &mlo, u32 &mhi, u32 &a_pos)
{
    u32 h1 = (ks ^ (ks >> 15)) * 0x85ebca6bu;
    u32 h2 = (h1 ^ (h1 >> 13)) * 0xc2b2ae35u;
    widx = (h1 >> 18) & BLK_BLOOM_MASK;
    if constexpr (BLOOM_BITS == 2) {
        mlo = (1u << (h1 & 31u));
        mhi = (1u << (h2 & 31u));
    } else if constexpr (BLOOM_BITS == 4) {
        mlo = (1u << (h1 & 31u)) | (1u << ((h1 >> 5) & 31u));
        mhi = (1u << (h2 & 31u)) | (1u << ((h2 >> 5) & 31u));
    } else {
        mlo = (1u << (h1 & 31u)) | (1u << ((h1 >> 5) & 31u)) | (1u << ((h1 >> 10) & 31u));
        mhi = (1u << (h2 & 31u)) | (1u << ((h2 >> 5) & 31u)) | (1u << ((h2 >> 10) & 31u));
    }
    a_pos = ((h2 ^ (h2 >> 16)) >> 11) & a_mask;
}

#define R1P(a,b,c,d,m,k,s) do { u32 nb_ = b + rotl32(a + F_fn(b,c,d) + m + k, s); a = d; d = c; c = b; b = nb_; } while (0)

static void prepare_chunk_const(const u32 H1[4], const u32 H2[4], u64 seed, u64 chunk, ChunkConst &cc) {
    u64 s = seed ^ ((chunk + 1ULL) * 0xbf58476d1ce4e5b9ULL) ^ 0x9e3779b97f4a7c15ULL;
    u64 r0 = splitmix64_val(s);
    u64 r1 = splitmix64_val(r0);
    u64 r2 = splitmix64_val(r1);
    u64 r3 = splitmix64_val(r2);
    u64 r4 = splitmix64_val(r3);
    u64 r5 = splitmix64_val(r4);
    u64 r6 = splitmix64_val(r5);
    u64 r7 = splitmix64_val(r6);

    cc.m[0]  = (u32)r0;        cc.m[1]  = (u32)(r0 >> 32);
    cc.m[2]  = (u32)r1;        cc.m[3]  = (u32)(r1 >> 32);
    cc.m[4]  = (u32)r2;        cc.m[5]  = (u32)(r2 >> 32);
    cc.m[6]  = (u32)r3;        cc.m[7]  = (u32)(r3 >> 32);
    cc.m[8]  = (u32)r4;        cc.m[9]  = (u32)(r4 >> 32);
    cc.m[10] = (u32)r5;        cc.m[11] = (u32)(r5 >> 32);
    cc.m[12] = (u32)r6;        cc.m[13] = (u32)(r6 >> 32);
    cc.m[14] = (u32)r7;
    cc.m15_base = (u32)(r7 >> 32);

    for (int st = 0; st < 64; st++) {
        unsigned g = H_MD5_G[st];
        cc.mk[st] = (g < 15u) ? (cc.m[g] + H_MD5_K[st]) : H_MD5_K[st];
    }

    u32 ba1 = H1[0], bb1 = H1[1], bc1 = H1[2], bd1 = H1[3];
    for (int st = 0; st < 15; st++) R1P(ba1, bb1, bc1, bd1, cc.m[st], H_MD5_K[st], H_MD5_S[st]);
    u32 ba2 = H2[0], bb2 = H2[1], bc2 = H2[2], bd2 = H2[3];
    for (int st = 0; st < 15; st++) R1P(ba2, bb2, bc2, bd2, cc.m[st], H_MD5_K[st], H_MD5_S[st]);

    cc.bb1 = bb1; cc.bc1 = bc1;
    cc.c15_1 = ba1 + F_fn(bb1, bc1, bd1) + 0x49b40821u;
    cc.bb2 = bb2; cc.bc2 = bc2;
    cc.c15_2 = ba2 + F_fn(bb2, bc2, bd2) + 0x49b40821u;
    cc.s16_1 = bd1 + cc.mk[16];
    cc.s16_2 = bd2 + cc.mk[16];
    cc.g16_ndc1 = (~bc1) & bb1;
    cc.g16_ndc2 = (~bc2) & bb2;
    cc.dh0 = H1[0] - H2[0];
    cc.dh3 = H2[3] - H1[3];
}

static bool load_tables(const char *a_path, const char *d_path, Tables *T) {
    // 1. mmap(MAP_PRIVATE) read-only load of a_table_default.bin -> dynamic min_tz -> rehash + 64 KiB blocked Bloom
    int afd = open(a_path, O_RDONLY);
    if (afd < 0) { perror(a_path); return false; }
    struct stat ast{};
    if (fstat(afd, &ast) != 0 || ast.st_size < 16) { perror("fstat a_table"); close(afd); return false; }
    size_t a_mmap_sz = (size_t)ast.st_size;
    void *a_mmap = mmap(nullptr, a_mmap_sz, PROT_READ, MAP_PRIVATE, afd, 0);
    close(afd);
    if (a_mmap == MAP_FAILED) { perror("mmap a_table"); return false; }
    madvise(a_mmap, a_mmap_sz, MADV_SEQUENTIAL);

    const u32 *ahdr = reinterpret_cast<const u32 *>(a_mmap);
    if (ahdr[0] != A5_MAGIC || ahdr[3] != FILE_BLOOM_WORDS) {
        fprintf(stderr, "Bad A header in %s\n", a_path);
        munmap(a_mmap, a_mmap_sz);
        return false;
    }
    T->a_cap = ahdr[1]; T->a_n = ahdr[2]; T->a_mask = T->a_cap - 1u;
    size_t a_hdr_bytes = 16u + (size_t)FILE_BLOOM_WORDS * 4u;
    size_t a_expect_sz = a_hdr_bytes + (size_t)T->a_cap * sizeof(SlotA);
    if (a_mmap_sz < a_expect_sz || T->a_cap == 0u || (T->a_cap & T->a_mask) != 0u) {
        fprintf(stderr, "Truncated or non-pow2 A file %s\n", a_path);
        munmap(a_mmap, a_mmap_sz);
        return false;
    }
    const SlotA *raw_a = reinterpret_cast<const SlotA *>(reinterpret_cast<const u8 *>(a_mmap) + a_hdr_bytes);

    u32 tz_or = 0u;
    u32 live_a = 0u;
    for (u32 i = 0; i < T->a_cap; i++) {
        if (raw_a[i].a_idx != EMPTY_SENT) {
            tz_or |= raw_a[i].key;
            live_a++;
        }
    }
    T->min_tz = tz_or ? (u32)__builtin_ctz(tz_or) : 0u;
    T->da_tz_mask = (T->min_tz > 0u && T->min_tz < 32u) ? ((1u << T->min_tz) - 1u) : 0u;
    for (u32 i = 0; i < T->a_cap; i++) {
        if (raw_a[i].a_idx != EMPTY_SENT && (raw_a[i].key & T->da_tz_mask) != 0u) {
            T->min_tz = 0u;
            T->da_tz_mask = 0u;
            break;
        }
    }

    T->bloom_bits = (live_a > 480000u) ? 2 : ((live_a > 200000u) ? 4 : 6);
    const size_t a_bytes = (size_t)T->a_cap * sizeof(SlotA);
    void *p_bloom = nullptr, *p_ha = nullptr;
    if (posix_memalign(&p_bloom, 64, (size_t)BLK_BLOOM_WORDS * sizeof(BloomWord)) != 0 ||
        (posix_memalign(&p_ha, 1u << 21, a_bytes) != 0 &&
         posix_memalign(&p_ha, 64, a_bytes) != 0)) {
        free(p_bloom);
        fprintf(stderr, "OOM allocating A tables\n");
        munmap(a_mmap, a_mmap_sz);
        return false;
    }
    T->blk_bloom = static_cast<BloomWord *>(p_bloom);
    T->h_a = static_cast<SlotA *>(p_ha);
#ifdef MADV_HUGEPAGE
    madvise(T->h_a, a_bytes, MADV_HUGEPAGE);
#endif
    memset(T->blk_bloom, 0, (size_t)BLK_BLOOM_WORDS * sizeof(BloomWord));
    for (u32 i = 0; i < T->a_cap; i++) {
        T->h_a[i] = SlotA{0u, EMPTY_SENT, 0u, 0u};
    }
    for (u32 i = 0; i < T->a_cap; i++) {
        if (raw_a[i].a_idx != EMPTY_SENT) {
            u32 ks = raw_a[i].key >> T->min_tz;
            u32 widx, mlo, mhi, pos;
            if (T->bloom_bits == 2) a_bloom_and_hash<2>(ks, T->a_mask, widx, mlo, mhi, pos);
            else if (T->bloom_bits == 4) a_bloom_and_hash<4>(ks, T->a_mask, widx, mlo, mhi, pos);
            else a_bloom_and_hash<6>(ks, T->a_mask, widx, mlo, mhi, pos);
            T->blk_bloom[widx].x |= mlo;
            T->blk_bloom[widx].y |= mhi;
            while (T->h_a[pos].a_idx != EMPTY_SENT) pos = (pos + 1u) & T->a_mask;
            T->h_a[pos] = raw_a[i];
        }
    }
    munmap(a_mmap, a_mmap_sz);

    // 2. Zero-copy mmap(MAP_PRIVATE) read-only load of d_table_default.bin (128 MiB, MADV_RANDOM)
    int dfd = open(d_path, O_RDONLY);
    if (dfd < 0) { perror(d_path); return false; }
    struct stat dst{};
    if (fstat(dfd, &dst) != 0 || dst.st_size < 16) { perror("fstat d_table"); close(dfd); return false; }
    T->d_mmap_sz = (size_t)dst.st_size;
    T->d_mmap = mmap(nullptr, T->d_mmap_sz, PROT_READ, MAP_PRIVATE, dfd, 0);
    close(dfd);
    if (T->d_mmap == MAP_FAILED) { perror("mmap d_table"); T->d_mmap = nullptr; return false; }
    madvise(T->d_mmap, T->d_mmap_sz, MADV_RANDOM);
#ifdef MADV_HUGEPAGE
    madvise(T->d_mmap, T->d_mmap_sz, MADV_HUGEPAGE);
#endif

    const u32 *dhdr = reinterpret_cast<const u32 *>(T->d_mmap);
    if (dhdr[0] != D10_MAGIC) {
        fprintf(stderr, "Bad D header in %s\n", d_path);
        return false;
    }
    T->d_cap = dhdr[1]; T->d_n = dhdr[2]; T->d_mask = T->d_cap - 1u;
    size_t d_expect_sz = 16u + (size_t)T->d_cap * sizeof(SlotD);
    if (T->d_mmap_sz < d_expect_sz || T->d_cap == 0u || (T->d_cap & T->d_mask) != 0u) {
        fprintf(stderr, "Truncated or non-pow2 D file %s (%zu < %zu)\n", d_path, T->d_mmap_sz, d_expect_sz);
        return false;
    }
    T->h_d = reinterpret_cast<const SlotD *>(reinterpret_cast<const u8 *>(T->d_mmap) + 16u);
    return true;
}

template <bool FAST_TZ5, int BLOOM_BITS>
static inline const SlotA *probe_a_hit(
    u32 want_da, u32 tz_shift,
    const BloomWord * __restrict__ g_bloom,
    const SlotA * __restrict__ a_tbl, u32 a_mask,
    u64 &loc_bl, u64 &loc_ht)
{
    loc_bl += 1ULL;
    u32 ks = FAST_TZ5 ? (want_da >> 5) : (want_da >> tz_shift);
    u32 widx, mlo, mhi, pos;
    a_bloom_and_hash<BLOOM_BITS>(ks, a_mask, widx, mlo, mhi, pos);
    const BloomWord bw = g_bloom[widx];
    if ((((~bw.x) & mlo) | ((~bw.y) & mhi)) != 0u) return nullptr;

    while (true) {
        loc_ht += 1ULL;
        const SlotA &sl = a_tbl[pos];
        if (sl.a_idx == EMPTY_SENT) return nullptr;
        if (sl.key == want_da) return &sl;
        pos = (pos + 1u) & a_mask;
    }
}

__attribute__((noinline))
static void handle_a_hit(
    const ChunkConst &cc, u32 m15,
    u32 a_fin1, u32 b1, u32 c1, u32 d1,
    u32 a_fin2, u32 b2, u32 c2, u32 d2,
    const SlotA &sl,
    const SlotD * __restrict__ d_tbl, u32 d_mask,
    u64 &loc_a, u64 &loc_ht,
    HitRec *hits, std::atomic<u32> &n_hits, u32 max_hits,
    std::atomic<bool> &stop_flag)
{
    loc_a += 1ULL;
    // Step 61 only (2 MD5 steps per actual A-table hit)
    u32 d_fin1 = a_fin1 + rotl32(d1 + I_fn(a_fin1, b1, c1) + cc.mk[61], 10);
    u32 d_fin2 = a_fin2 + rotl32(d2 + I_fn(a_fin2, b2, c2) + cc.mk[61], 10);
    u32 dD = cc.dh3 + (d_fin2 - d_fin1);
    u32 want_dd = 0u - (dD + sl.dv_d);
    u32 pd = d_ht_hash(want_dd, d_mask);
    while (true) {
        loc_ht += 1ULL;
        const SlotD &sd = d_tbl[pd];
        if (sd.d_idx == EMPTY_SENT) break;
        if (sd.key == want_dd) {
            u32 hidx = n_hits.fetch_add(1u, std::memory_order_relaxed);
            if (hidx < max_hits) {
                HitRec &hr = hits[hidx];
                for (int j = 0; j < 15; j++) hr.m[j] = cc.m[j];
                hr.m[15] = m15;
                hr.a_idx = sl.a_idx;
                hr.d_idx = sd.d_idx;
            }
            if (hidx + 1u >= max_hits) {
                stop_flag.store(true, std::memory_order_relaxed);
            }
            break;
        }
        pd = (pd + 1u) & d_mask;
    }
}

// ============================================================================
// Backend 1: AVX-512 (2x16 = 32 lanes per iteration)
// ============================================================================
#if defined(RERAND_BACKEND_AVX512)

template <int S>
static inline __m512i rotl32_512(__m512i x) {
    return _mm512_rol_epi32(x, S);
}

static inline __m512i G_512(__m512i b, __m512i c, __m512i d) {
    return _mm512_ternarylogic_epi32(b, c, d, 0xE4);
}
static inline __m512i H_512(__m512i b, __m512i c, __m512i d) {
    return _mm512_ternarylogic_epi32(b, c, d, 0x96);
}
static inline __m512i I_512(__m512i b, __m512i c, __m512i d) {
    return _mm512_ternarylogic_epi32(b, c, d, 0x39);
}

#define R512_STEP_PAIR(FN, a1,b1,c1,d1, a2,b2,c2,d2, mkv, S) do { \
    __m512i t1_ = _mm512_add_epi32(_mm512_add_epi32(a1, mkv), FN(b1, c1, d1)); \
    __m512i t2_ = _mm512_add_epi32(_mm512_add_epi32(a2, mkv), FN(b2, c2, d2)); \
    __m512i nb1_ = _mm512_add_epi32(b1, rotl32_512<S>(t1_)); \
    __m512i nb2_ = _mm512_add_epi32(b2, rotl32_512<S>(t2_)); \
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1_; \
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2_; \
} while (0)

#define R512_2C(step, S) do { \
    __m512i mk_ = _mm512_set1_epi32((int)cc.mk[step]); \
    R512_STEP_PAIR(G_512, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk_, S); \
    R512_STEP_PAIR(G_512, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk_, S); \
} while (0)

#define R512_2M15(KVAL, S) do { \
    __m512i kv_ = _mm512_set1_epi32((int)(KVAL)); \
    __m512i mk0_ = _mm512_add_epi32(m15_0, kv_); \
    __m512i mk1_ = _mm512_add_epi32(m15_1, kv_); \
    R512_STEP_PAIR(G_512, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk0_, S); \
    R512_STEP_PAIR(G_512, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk1_, S); \
} while (0)

#define R512_3C(step, S) do { \
    __m512i mk_ = _mm512_set1_epi32((int)cc.mk[step]); \
    R512_STEP_PAIR(H_512, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk_, S); \
    R512_STEP_PAIR(H_512, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk_, S); \
} while (0)

#define R512_3M15(KVAL, S) do { \
    __m512i kv_ = _mm512_set1_epi32((int)(KVAL)); \
    __m512i mk0_ = _mm512_add_epi32(m15_0, kv_); \
    __m512i mk1_ = _mm512_add_epi32(m15_1, kv_); \
    R512_STEP_PAIR(H_512, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk0_, S); \
    R512_STEP_PAIR(H_512, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk1_, S); \
} while (0)

#define R512_4C(step, S) do { \
    __m512i mk_ = _mm512_set1_epi32((int)cc.mk[step]); \
    R512_STEP_PAIR(I_512, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk_, S); \
    R512_STEP_PAIR(I_512, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk_, S); \
} while (0)

#define R512_4M15(KVAL, S) do { \
    __m512i kv_ = _mm512_set1_epi32((int)(KVAL)); \
    __m512i mk0_ = _mm512_add_epi32(m15_0, kv_); \
    __m512i mk1_ = _mm512_add_epi32(m15_1, kv_); \
    R512_STEP_PAIR(I_512, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk0_, S); \
    R512_STEP_PAIR(I_512, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk1_, S); \
} while (0)

template <bool FAST_TZ5, int BLOOM_BITS>
__attribute__((always_inline))
static inline void process_lanes_512(
    const ChunkConst &cc, u32 m15_base, __mmask16 pm,
    __m512i want_da, __m512i a_fin1, __m512i b1, __m512i c1, __m512i d1,
    __m512i a_fin2, __m512i b2, __m512i c2, __m512i d2,
    u32 tz_shift, const BloomWord * __restrict__ g_bloom,
    const SlotA * __restrict__ a_tbl, u32 a_mask,
    const SlotD * __restrict__ d_tbl, u32 d_mask,
    u64 &loc_bl, u64 &loc_ht, u64 &loc_a,
    HitRec *hits, std::atomic<u32> &n_hits, u32 max_hits, std::atomic<bool> &stop_flag)
{
    alignas(64) u32 da_s[16];
    _mm512_store_si512(reinterpret_cast<__m512i *>(da_s), want_da);
    bool unpacked = false;
    alignas(64) u32 af1_s[16], b1_s[16], c1_s[16], d1_s[16];
    alignas(64) u32 af2_s[16], b2_s[16], c2_s[16], d2_s[16];
    unsigned m = (unsigned)pm;
    while (m) {
        unsigned lane = (unsigned)__builtin_ctz(m);
        m &= m - 1u;
        const SlotA *sl = probe_a_hit<FAST_TZ5, BLOOM_BITS>(
            da_s[lane], tz_shift, g_bloom, a_tbl, a_mask, loc_bl, loc_ht);
        if (__builtin_expect(sl != nullptr, 0)) {
            if (!unpacked) {
                _mm512_store_si512(reinterpret_cast<__m512i *>(af1_s), a_fin1);
                _mm512_store_si512(reinterpret_cast<__m512i *>(b1_s),  b1);
                _mm512_store_si512(reinterpret_cast<__m512i *>(c1_s),  c1);
                _mm512_store_si512(reinterpret_cast<__m512i *>(d1_s),  d1);
                _mm512_store_si512(reinterpret_cast<__m512i *>(af2_s), a_fin2);
                _mm512_store_si512(reinterpret_cast<__m512i *>(b2_s),  b2);
                _mm512_store_si512(reinterpret_cast<__m512i *>(c2_s),  c2);
                _mm512_store_si512(reinterpret_cast<__m512i *>(d2_s),  d2);
                unpacked = true;
            }
            handle_a_hit(cc, m15_base + lane,
                         af1_s[lane], b1_s[lane], c1_s[lane], d1_s[lane],
                         af2_s[lane], b2_s[lane], c2_s[lane], d2_s[lane],
                         *sl, d_tbl, d_mask, loc_a, loc_ht,
                         hits, n_hits, max_hits, stop_flag);
        }
    }
}

template <bool FAST_TZ5, int BLOOM_BITS>
static void scan_tile_kernel(
    const ChunkConst &cc, u32 m15_start, u32 count,
    u32 tz_mask, u32 tz_shift,
    const BloomWord * __restrict__ g_bloom,
    const SlotA * __restrict__ a_tbl, u32 a_mask,
    const SlotD * __restrict__ d_tbl, u32 d_mask,
    HitRec *hits, std::atomic<u32> &n_hits, u32 max_hits, std::atomic<bool> &stop_flag,
    WorkerStats &st)
{
    const __m512i lane_off0 = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m512i lane_off1 = _mm512_setr_epi32(16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31);
    const __m512i step32    = _mm512_set1_epi32(32);
    const __m512i v_bb1     = _mm512_set1_epi32((int)cc.bb1);
    const __m512i v_bc1     = _mm512_set1_epi32((int)cc.bc1);
    const __m512i v_c15_1   = _mm512_set1_epi32((int)cc.c15_1);
    const __m512i v_s16_1   = _mm512_set1_epi32((int)cc.s16_1);
    const __m512i v_bb2     = _mm512_set1_epi32((int)cc.bb2);
    const __m512i v_bc2     = _mm512_set1_epi32((int)cc.bc2);
    const __m512i v_c15_2   = _mm512_set1_epi32((int)cc.c15_2);
    const __m512i v_s16_2   = _mm512_set1_epi32((int)cc.s16_2);
    const __m512i v_dh0     = _mm512_set1_epi32((int)cc.dh0);
    const __m512i v_tz_mask = _mm512_set1_epi32((int)(FAST_TZ5 ? 0x1Fu : tz_mask));
    const __m512i v_zero    = _mm512_setzero_si512();

    __m512i m15_0 = _mm512_add_epi32(_mm512_set1_epi32((int)m15_start), lane_off0);
    __m512i m15_1 = _mm512_add_epi32(_mm512_set1_epi32((int)m15_start), lane_off1);

    u64 loc_bl = 0, loc_ht = 0, loc_a = 0;
    u32 m15_cur = m15_start;
    for (u32 i = 0; i < count; i += 32u, m15_cur += 32u) {
        // Step 15
        __m512i b1_0 = _mm512_add_epi32(v_bb1, rotl32_512<22>(_mm512_add_epi32(v_c15_1, m15_0)));
        __m512i b2_0 = _mm512_add_epi32(v_bb2, rotl32_512<22>(_mm512_add_epi32(v_c15_2, m15_0)));
        __m512i b1_1 = _mm512_add_epi32(v_bb1, rotl32_512<22>(_mm512_add_epi32(v_c15_1, m15_1)));
        __m512i b2_1 = _mm512_add_epi32(v_bb2, rotl32_512<22>(_mm512_add_epi32(v_c15_2, m15_1)));
        __m512i c1_0 = v_bb1, d1_0 = v_bc1, c2_0 = v_bb2, d2_0 = v_bc2;
        __m512i c1_1 = v_bb1, d1_1 = v_bc1, c2_1 = v_bb2, d2_1 = v_bc2;

        // Step 16
        __m512i a1_0 = d1_0, a2_0 = d2_0, a1_1 = d1_1, a2_1 = d2_1;
        {
            __m512i t1_0 = _mm512_add_epi32(b1_0, rotl32_512<5>(_mm512_add_epi32(v_s16_1, G_512(b1_0, c1_0, d1_0))));
            __m512i t2_0 = _mm512_add_epi32(b2_0, rotl32_512<5>(_mm512_add_epi32(v_s16_2, G_512(b2_0, c2_0, d2_0))));
            __m512i t1_1 = _mm512_add_epi32(b1_1, rotl32_512<5>(_mm512_add_epi32(v_s16_1, G_512(b1_1, c1_1, d1_1))));
            __m512i t2_1 = _mm512_add_epi32(b2_1, rotl32_512<5>(_mm512_add_epi32(v_s16_2, G_512(b2_1, c2_1, d2_1))));
            d1_0 = c1_0; c1_0 = b1_0; b1_0 = t1_0;
            d2_0 = c2_0; c2_0 = b2_0; b2_0 = t2_0;
            d1_1 = c1_1; c1_1 = b1_1; b1_1 = t1_1;
            d2_1 = c2_1; c2_1 = b2_1; b2_1 = t2_1;
        }

        // Round 2 (steps 17..31)
        R512_2C(17,  9); R512_2C(18, 14); R512_2C(19, 20); R512_2C(20,  5);
        R512_2C(21,  9); R512_2M15(0xd8a1e681u, 14); R512_2C(23, 20); R512_2C(24,  5);
        R512_2C(25,  9); R512_2C(26, 14); R512_2C(27, 20); R512_2C(28,  5);
        R512_2C(29,  9); R512_2C(30, 14); R512_2C(31, 20);

        // Round 3 (steps 32..47)
        R512_3C(32,  4); R512_3C(33, 11); R512_3C(34, 16); R512_3C(35, 23);
        R512_3C(36,  4); R512_3C(37, 11); R512_3C(38, 16); R512_3C(39, 23);
        R512_3C(40,  4); R512_3C(41, 11); R512_3C(42, 16); R512_3C(43, 23);
        R512_3C(44,  4); R512_3C(45, 11); R512_3M15(0x1fa27cf8u, 16); R512_3C(47, 23);

        // Round 4 (steps 48..59)
        R512_4C(48,  6); R512_4C(49, 10); R512_4C(50, 15); R512_4C(51, 21);
        R512_4C(52,  6); R512_4C(53, 10); R512_4C(54, 15); R512_4C(55, 21);
        R512_4C(56,  6); R512_4M15(0xfe2ce6e0u, 10); R512_4C(58, 15); R512_4C(59, 21);

        // Step 60 + vectorized min_tz check
        __m512i mk60 = _mm512_set1_epi32((int)cc.mk[60]);
        __m512i a_fin1_0 = _mm512_add_epi32(b1_0, rotl32_512<6>(_mm512_add_epi32(_mm512_add_epi32(a1_0, mk60), I_512(b1_0, c1_0, d1_0))));
        __m512i a_fin2_0 = _mm512_add_epi32(b2_0, rotl32_512<6>(_mm512_add_epi32(_mm512_add_epi32(a2_0, mk60), I_512(b2_0, c2_0, d2_0))));
        __m512i a_fin1_1 = _mm512_add_epi32(b1_1, rotl32_512<6>(_mm512_add_epi32(_mm512_add_epi32(a1_1, mk60), I_512(b1_1, c1_1, d1_1))));
        __m512i a_fin2_1 = _mm512_add_epi32(b2_1, rotl32_512<6>(_mm512_add_epi32(_mm512_add_epi32(a2_1, mk60), I_512(b2_1, c2_1, d2_1))));

        __m512i want_da0 = _mm512_add_epi32(v_dh0, _mm512_sub_epi32(a_fin1_0, a_fin2_0));
        __m512i want_da1 = _mm512_add_epi32(v_dh0, _mm512_sub_epi32(a_fin1_1, a_fin2_1));

        __mmask16 pm0 = _mm512_cmpeq_epi32_mask(_mm512_and_si512(want_da0, v_tz_mask), v_zero);
        __mmask16 pm1 = _mm512_cmpeq_epi32_mask(_mm512_and_si512(want_da1, v_tz_mask), v_zero);
        if (__builtin_expect(pm0 != 0, 0)) {
            process_lanes_512<FAST_TZ5, BLOOM_BITS>(
                cc, m15_cur, pm0, want_da0, a_fin1_0, b1_0, c1_0, d1_0, a_fin2_0, b2_0, c2_0, d2_0,
                tz_shift, g_bloom, a_tbl, a_mask, d_tbl, d_mask, loc_bl, loc_ht, loc_a,
                hits, n_hits, max_hits, stop_flag);
        }
        if (__builtin_expect(pm1 != 0, 0)) {
            process_lanes_512<FAST_TZ5, BLOOM_BITS>(
                cc, m15_cur + 16u, pm1, want_da1, a_fin1_1, b1_1, c1_1, d1_1, a_fin2_1, b2_1, c2_1, d2_1,
                tz_shift, g_bloom, a_tbl, a_mask, d_tbl, d_mask, loc_bl, loc_ht, loc_a,
                hits, n_hits, max_hits, stop_flag);
        }

        m15_0 = _mm512_add_epi32(m15_0, step32);
        m15_1 = _mm512_add_epi32(m15_1, step32);
    }

    st.pairs += (u64)count;
    st.bloom_probes += loc_bl;
    st.ht_probes += loc_ht;
    st.a_hits += loc_a;
}

// ============================================================================
// Backend 2: AVX2 (1x8 = 8 lanes/iter, zero spills in 16 YMM regs + DSB-resident)
// ============================================================================
#elif defined(RERAND_BACKEND_AVX2)

template <int S>
static inline __m256i rotl32_256(__m256i x, __m256i shuf16) {
    if constexpr (S == 16) {
        return _mm256_shuffle_epi8(x, shuf16);
    } else {
        (void)shuf16;
        return _mm256_or_si256(_mm256_slli_epi32(x, S), _mm256_srli_epi32(x, 32 - S));
    }
}

static inline __m256i G_256(__m256i b, __m256i c, __m256i d) {
    return _mm256_or_si256(_mm256_and_si256(d, b), _mm256_andnot_si256(d, c));
}
static inline __m256i H_256(__m256i b, __m256i c, __m256i d) {
    return _mm256_xor_si256(b, _mm256_xor_si256(c, d));
}
static inline __m256i I_256(__m256i b, __m256i c, __m256i d, __m256i ones) {
    return _mm256_xor_si256(c, _mm256_or_si256(b, _mm256_xor_si256(d, ones)));
}

template <bool FAST_TZ5, int BLOOM_BITS>
__attribute__((always_inline))
static inline void process_lanes_256(
    const ChunkConst &cc, u32 m15_base, int pm,
    __m256i want_da, __m256i a_fin1, __m256i b1, __m256i c1, __m256i d1,
    __m256i a_fin2, __m256i b2, __m256i c2, __m256i d2,
    u32 tz_shift, const BloomWord * __restrict__ g_bloom,
    const SlotA * __restrict__ a_tbl, u32 a_mask,
    const SlotD * __restrict__ d_tbl, u32 d_mask,
    u64 &loc_bl, u64 &loc_ht, u64 &loc_a,
    HitRec *hits, std::atomic<u32> &n_hits, u32 max_hits, std::atomic<bool> &stop_flag)
{
    alignas(32) u32 da_s[8];
    _mm256_store_si256(reinterpret_cast<__m256i *>(da_s), want_da);
    bool unpacked = false;
    alignas(32) u32 af1_s[8], b1_s[8], c1_s[8], d1_s[8];
    alignas(32) u32 af2_s[8], b2_s[8], c2_s[8], d2_s[8];
    unsigned m = (unsigned)pm;
    while (m) {
        unsigned lane = (unsigned)__builtin_ctz(m);
        m &= m - 1u;
        const SlotA *sl = probe_a_hit<FAST_TZ5, BLOOM_BITS>(
            da_s[lane], tz_shift, g_bloom, a_tbl, a_mask, loc_bl, loc_ht);
        if (__builtin_expect(sl != nullptr, 0)) {
            if (!unpacked) {
                _mm256_store_si256(reinterpret_cast<__m256i *>(af1_s), a_fin1);
                _mm256_store_si256(reinterpret_cast<__m256i *>(b1_s),  b1);
                _mm256_store_si256(reinterpret_cast<__m256i *>(c1_s),  c1);
                _mm256_store_si256(reinterpret_cast<__m256i *>(d1_s),  d1);
                _mm256_store_si256(reinterpret_cast<__m256i *>(af2_s), a_fin2);
                _mm256_store_si256(reinterpret_cast<__m256i *>(b2_s),  b2);
                _mm256_store_si256(reinterpret_cast<__m256i *>(c2_s),  c2);
                _mm256_store_si256(reinterpret_cast<__m256i *>(d2_s),  d2);
                unpacked = true;
            }
            handle_a_hit(cc, m15_base + lane,
                         af1_s[lane], b1_s[lane], c1_s[lane], d1_s[lane],
                         af2_s[lane], b2_s[lane], c2_s[lane], d2_s[lane],
                         *sl, d_tbl, d_mask, loc_a, loc_ht,
                         hits, n_hits, max_hits, stop_flag);
        }
    }
}

#define R256_STEP_G(a1,b1,c1,d1, a2,b2,c2,d2, mkv, S) do { \
    __m256i t1_ = _mm256_add_epi32(_mm256_add_epi32(a1, mkv), G_256(b1, c1, d1)); \
    __m256i t2_ = _mm256_add_epi32(_mm256_add_epi32(a2, mkv), G_256(b2, c2, d2)); \
    __m256i nb1_ = _mm256_add_epi32(b1, rotl32_256<S>(t1_, shuf16)); \
    __m256i nb2_ = _mm256_add_epi32(b2, rotl32_256<S>(t2_, shuf16)); \
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1_; \
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2_; \
} while (0)

#define R256_STEP_H(a1,b1,c1,d1, a2,b2,c2,d2, mkv, S) do { \
    __m256i t1_ = _mm256_add_epi32(_mm256_add_epi32(a1, mkv), H_256(b1, c1, d1)); \
    __m256i t2_ = _mm256_add_epi32(_mm256_add_epi32(a2, mkv), H_256(b2, c2, d2)); \
    __m256i nb1_ = _mm256_add_epi32(b1, rotl32_256<S>(t1_, shuf16)); \
    __m256i nb2_ = _mm256_add_epi32(b2, rotl32_256<S>(t2_, shuf16)); \
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1_; \
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2_; \
} while (0)

#define R256_STEP_I(a1,b1,c1,d1, a2,b2,c2,d2, mkv, S) do { \
    __m256i t1_ = _mm256_add_epi32(_mm256_add_epi32(a1, mkv), I_256(b1, c1, d1, ones)); \
    __m256i t2_ = _mm256_add_epi32(_mm256_add_epi32(a2, mkv), I_256(b2, c2, d2, ones)); \
    __m256i nb1_ = _mm256_add_epi32(b1, rotl32_256<S>(t1_, shuf16)); \
    __m256i nb2_ = _mm256_add_epi32(b2, rotl32_256<S>(t2_, shuf16)); \
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1_; \
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2_; \
} while (0)

#define R256_2C(st, S)    do { __m256i mk_ = _mm256_set1_epi32((int)cc.mk[st]); R256_STEP_G(a1,b1,c1,d1,a2,b2,c2,d2, mk_, S); } while (0)
#define R256_2M15(KV, S)  do { __m256i mk_ = _mm256_add_epi32(m15, _mm256_set1_epi32((int)(KV))); R256_STEP_G(a1,b1,c1,d1,a2,b2,c2,d2, mk_, S); } while (0)
#define R256_3C(st, S)    do { __m256i mk_ = _mm256_set1_epi32((int)cc.mk[st]); R256_STEP_H(a1,b1,c1,d1,a2,b2,c2,d2, mk_, S); } while (0)
#define R256_3M15(KV, S)  do { __m256i mk_ = _mm256_add_epi32(m15, _mm256_set1_epi32((int)(KV))); R256_STEP_H(a1,b1,c1,d1,a2,b2,c2,d2, mk_, S); } while (0)
#define R256_4C(st, S)    do { __m256i mk_ = _mm256_set1_epi32((int)cc.mk[st]); R256_STEP_I(a1,b1,c1,d1,a2,b2,c2,d2, mk_, S); } while (0)
#define R256_4M15(KV, S)  do { __m256i mk_ = _mm256_add_epi32(m15, _mm256_set1_epi32((int)(KV))); R256_STEP_I(a1,b1,c1,d1,a2,b2,c2,d2, mk_, S); } while (0)

template <bool FAST_TZ5, int BLOOM_BITS>
static void scan_tile_kernel(
    const ChunkConst &cc, u32 m15_start, u32 count,
    u32 tz_mask, u32 tz_shift,
    const BloomWord * __restrict__ g_bloom,
    const SlotA * __restrict__ a_tbl, u32 a_mask,
    const SlotD * __restrict__ d_tbl, u32 d_mask,
    HitRec *hits, std::atomic<u32> &n_hits, u32 max_hits, std::atomic<bool> &stop_flag,
    WorkerStats &st)
{
    const __m256i shuf16 = _mm256_setr_epi8(
        2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13,
        2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13);
    const __m256i ones      = _mm256_set1_epi32(-1);
    const __m256i zero      = _mm256_setzero_si256();
    const __m256i lane_off  = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i step8     = _mm256_set1_epi32(8);
    const __m256i v_tz_mask = _mm256_set1_epi32((int)(FAST_TZ5 ? 0x1Fu : tz_mask));

    __m256i m15 = _mm256_add_epi32(_mm256_set1_epi32((int)m15_start), lane_off);
    u64 loc_bl = 0, loc_ht = 0, loc_a = 0;
    u32 m15_cur = m15_start;

    for (u32 i = 0; i < count; i += 8u, m15_cur += 8u) {
        // Step 15
        __m256i c1 = _mm256_set1_epi32((int)cc.bb1);
        __m256i c2 = _mm256_set1_epi32((int)cc.bb2);
        __m256i b1 = _mm256_add_epi32(c1, rotl32_256<22>(_mm256_add_epi32(_mm256_set1_epi32((int)cc.c15_1), m15), shuf16));
        __m256i b2 = _mm256_add_epi32(c2, rotl32_256<22>(_mm256_add_epi32(_mm256_set1_epi32((int)cc.c15_2), m15), shuf16));
        __m256i d1 = _mm256_set1_epi32((int)cc.bc1);
        __m256i d2 = _mm256_set1_epi32((int)cc.bc2);

        // Step 16 (fused g16_ndc = (~bc) & bb)
        __m256i a1 = d1, a2 = d2;
        {
            __m256i g1 = _mm256_or_si256(_mm256_and_si256(d1, b1), _mm256_set1_epi32((int)cc.g16_ndc1));
            __m256i g2 = _mm256_or_si256(_mm256_and_si256(d2, b2), _mm256_set1_epi32((int)cc.g16_ndc2));
            __m256i t1 = _mm256_add_epi32(b1, rotl32_256<5>(_mm256_add_epi32(_mm256_set1_epi32((int)cc.s16_1), g1), shuf16));
            __m256i t2 = _mm256_add_epi32(b2, rotl32_256<5>(_mm256_add_epi32(_mm256_set1_epi32((int)cc.s16_2), g2), shuf16));
            d1 = c1; c1 = b1; b1 = t1;
            d2 = c2; c2 = b2; b2 = t2;
        }

        // Round 2 (steps 17..31)
        R256_2C(17,  9); R256_2C(18, 14); R256_2C(19, 20); R256_2C(20,  5);
        R256_2C(21,  9); R256_2M15(0xd8a1e681u, 14); R256_2C(23, 20); R256_2C(24,  5);
        R256_2C(25,  9); R256_2C(26, 14); R256_2C(27, 20); R256_2C(28,  5);
        R256_2C(29,  9); R256_2C(30, 14); R256_2C(31, 20);

        // Round 3 (steps 32..47)
        R256_3C(32,  4); R256_3C(33, 11); R256_3C(34, 16); R256_3C(35, 23);
        R256_3C(36,  4); R256_3C(37, 11); R256_3C(38, 16); R256_3C(39, 23);
        R256_3C(40,  4); R256_3C(41, 11); R256_3C(42, 16); R256_3C(43, 23);
        R256_3C(44,  4); R256_3C(45, 11); R256_3M15(0x1fa27cf8u, 16); R256_3C(47, 23);

        // Round 4 (steps 48..59)
        R256_4C(48,  6); R256_4C(49, 10); R256_4C(50, 15); R256_4C(51, 21);
        R256_4C(52,  6); R256_4C(53, 10); R256_4C(54, 15); R256_4C(55, 21);
        R256_4C(56,  6); R256_4M15(0xfe2ce6e0u, 10); R256_4C(58, 15); R256_4C(59, 21);

        // Step 60 + vectorized min_tz check
        __m256i mk60 = _mm256_set1_epi32((int)cc.mk[60]);
        __m256i a_fin1 = _mm256_add_epi32(b1, rotl32_256<6>(_mm256_add_epi32(_mm256_add_epi32(a1, mk60), I_256(b1, c1, d1, ones)), shuf16));
        __m256i a_fin2 = _mm256_add_epi32(b2, rotl32_256<6>(_mm256_add_epi32(_mm256_add_epi32(a2, mk60), I_256(b2, c2, d2, ones)), shuf16));
        __m256i want_da = _mm256_add_epi32(_mm256_set1_epi32((int)cc.dh0), _mm256_sub_epi32(a_fin1, a_fin2));
        __m256i eq = _mm256_cmpeq_epi32(_mm256_and_si256(want_da, v_tz_mask), zero);
        int pm = _mm256_movemask_ps(_mm256_castsi256_ps(eq));
        if (__builtin_expect(pm != 0, 0)) {
            process_lanes_256<FAST_TZ5, BLOOM_BITS>(
                cc, m15_cur, pm, want_da, a_fin1, b1, c1, d1, a_fin2, b2, c2, d2,
                tz_shift, g_bloom, a_tbl, a_mask, d_tbl, d_mask, loc_bl, loc_ht, loc_a,
                hits, n_hits, max_hits, stop_flag);
        }
        m15 = _mm256_add_epi32(m15, step8);
    }

    st.pairs += (u64)count;
    st.bloom_probes += loc_bl;
    st.ht_probes += loc_ht;
    st.a_hits += loc_a;
}

// ============================================================================
// Backend 2b: ARM64 NEON (2x4 = 8 lanes/iter, zero spills in 32 NEON regs)
// ============================================================================
#elif defined(RERAND_BACKEND_NEON)

template <int S>
static inline uint32x4_t rotl32_neon(uint32x4_t x) {
    if constexpr (S == 16) {
        return vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x)));
    } else {
        return vsliq_n_u32(vshrq_n_u32(x, 32 - S), x, S);
    }
}

static inline uint32x4_t G_neon(uint32x4_t b, uint32x4_t c, uint32x4_t d) {
    return vbslq_u32(d, b, c);
}
static inline uint32x4_t H_neon(uint32x4_t b, uint32x4_t c, uint32x4_t d) {
#if defined(__ARM_FEATURE_SHA3)
    return veor3q_u32(b, c, d);
#else
    return veorq_u32(b, veorq_u32(c, d));
#endif
}
static inline uint32x4_t I_neon(uint32x4_t b, uint32x4_t c, uint32x4_t d) {
    return veorq_u32(c, vornq_u32(b, d));
}

#define RNEON_STEP_PAIR(FN, a1,b1,c1,d1, a2,b2,c2,d2, mkv, S) do { \
    uint32x4_t t1_ = vaddq_u32(vaddq_u32(a1, mkv), FN(b1, c1, d1)); \
    uint32x4_t t2_ = vaddq_u32(vaddq_u32(a2, mkv), FN(b2, c2, d2)); \
    uint32x4_t nb1_ = vaddq_u32(b1, rotl32_neon<S>(t1_)); \
    uint32x4_t nb2_ = vaddq_u32(b2, rotl32_neon<S>(t2_)); \
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1_; \
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2_; \
} while (0)

#define RNEON_2C(step, S) do { \
    uint32x4_t mk_ = vdupq_n_u32(cc.mk[step]); \
    RNEON_STEP_PAIR(G_neon, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk_, S); \
    RNEON_STEP_PAIR(G_neon, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk_, S); \
} while (0)

#define RNEON_2M15(KVAL, S) do { \
    uint32x4_t kv_ = vdupq_n_u32((u32)(KVAL)); \
    uint32x4_t mk0_ = vaddq_u32(m15_0, kv_); \
    uint32x4_t mk1_ = vaddq_u32(m15_1, kv_); \
    RNEON_STEP_PAIR(G_neon, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk0_, S); \
    RNEON_STEP_PAIR(G_neon, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk1_, S); \
} while (0)

#define RNEON_3C(step, S) do { \
    uint32x4_t mk_ = vdupq_n_u32(cc.mk[step]); \
    RNEON_STEP_PAIR(H_neon, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk_, S); \
    RNEON_STEP_PAIR(H_neon, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk_, S); \
} while (0)

#define RNEON_3M15(KVAL, S) do { \
    uint32x4_t kv_ = vdupq_n_u32((u32)(KVAL)); \
    uint32x4_t mk0_ = vaddq_u32(m15_0, kv_); \
    uint32x4_t mk1_ = vaddq_u32(m15_1, kv_); \
    RNEON_STEP_PAIR(H_neon, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk0_, S); \
    RNEON_STEP_PAIR(H_neon, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk1_, S); \
} while (0)

#define RNEON_4C(step, S) do { \
    uint32x4_t mk_ = vdupq_n_u32(cc.mk[step]); \
    RNEON_STEP_PAIR(I_neon, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk_, S); \
    RNEON_STEP_PAIR(I_neon, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk_, S); \
} while (0)

#define RNEON_4M15(KVAL, S) do { \
    uint32x4_t kv_ = vdupq_n_u32((u32)(KVAL)); \
    uint32x4_t mk0_ = vaddq_u32(m15_0, kv_); \
    uint32x4_t mk1_ = vaddq_u32(m15_1, kv_); \
    RNEON_STEP_PAIR(I_neon, a1_0,b1_0,c1_0,d1_0, a2_0,b2_0,c2_0,d2_0, mk0_, S); \
    RNEON_STEP_PAIR(I_neon, a1_1,b1_1,c1_1,d1_1, a2_1,b2_1,c2_1,d2_1, mk1_, S); \
} while (0)

template <bool FAST_TZ5, int BLOOM_BITS>
__attribute__((always_inline))
static inline void process_lanes_neon(
    const ChunkConst &cc, u32 m15_base, unsigned pm,
    uint32x4_t want_da, uint32x4_t a_fin1, uint32x4_t b1, uint32x4_t c1, uint32x4_t d1,
    uint32x4_t a_fin2, uint32x4_t b2, uint32x4_t c2, uint32x4_t d2,
    u32 tz_shift, const BloomWord * __restrict__ g_bloom,
    const SlotA * __restrict__ a_tbl, u32 a_mask,
    const SlotD * __restrict__ d_tbl, u32 d_mask,
    u64 &loc_bl, u64 &loc_ht, u64 &loc_a,
    HitRec *hits, std::atomic<u32> &n_hits, u32 max_hits, std::atomic<bool> &stop_flag)
{
    alignas(16) u32 da_s[4];
    vst1q_u32(da_s, want_da);
    bool unpacked = false;
    alignas(16) u32 af1_s[4], b1_s[4], c1_s[4], d1_s[4];
    alignas(16) u32 af2_s[4], b2_s[4], c2_s[4], d2_s[4];
    unsigned m = pm;
    while (m) {
        unsigned lane = (unsigned)__builtin_ctz(m);
        m &= m - 1u;
        const SlotA *sl = probe_a_hit<FAST_TZ5, BLOOM_BITS>(
            da_s[lane], tz_shift, g_bloom, a_tbl, a_mask, loc_bl, loc_ht);
        if (__builtin_expect(sl != nullptr, 0)) {
            if (!unpacked) {
                vst1q_u32(af1_s, a_fin1); vst1q_u32(b1_s, b1);
                vst1q_u32(c1_s,  c1);     vst1q_u32(d1_s, d1);
                vst1q_u32(af2_s, a_fin2); vst1q_u32(b2_s, b2);
                vst1q_u32(c2_s,  c2);     vst1q_u32(d2_s, d2);
                unpacked = true;
            }
            handle_a_hit(cc, m15_base + lane,
                         af1_s[lane], b1_s[lane], c1_s[lane], d1_s[lane],
                         af2_s[lane], b2_s[lane], c2_s[lane], d2_s[lane],
                         *sl, d_tbl, d_mask, loc_a, loc_ht,
                         hits, n_hits, max_hits, stop_flag);
        }
    }
}

template <bool FAST_TZ5, int BLOOM_BITS>
static void scan_tile_kernel(
    const ChunkConst &cc, u32 m15_start, u32 count,
    u32 tz_mask, u32 tz_shift,
    const BloomWord * __restrict__ g_bloom,
    const SlotA * __restrict__ a_tbl, u32 a_mask,
    const SlotD * __restrict__ d_tbl, u32 d_mask,
    HitRec *hits, std::atomic<u32> &n_hits, u32 max_hits, std::atomic<bool> &stop_flag,
    WorkerStats &st)
{
    static constexpr u32 kOff0[4] = {0u, 1u, 2u, 3u};
    static constexpr u32 kOff1[4] = {4u, 5u, 6u, 7u};
    const uint32x4_t lane_off0 = vld1q_u32(kOff0);
    const uint32x4_t lane_off1 = vld1q_u32(kOff1);
    const uint32x4_t step8     = vdupq_n_u32(8u);
    const uint32x4_t v_bb1     = vdupq_n_u32(cc.bb1);
    const uint32x4_t v_bc1     = vdupq_n_u32(cc.bc1);
    const uint32x4_t v_c15_1   = vdupq_n_u32(cc.c15_1);
    const uint32x4_t v_s16_1   = vdupq_n_u32(cc.s16_1);
    const uint32x4_t v_bb2     = vdupq_n_u32(cc.bb2);
    const uint32x4_t v_bc2     = vdupq_n_u32(cc.bc2);
    const uint32x4_t v_c15_2   = vdupq_n_u32(cc.c15_2);
    const uint32x4_t v_s16_2   = vdupq_n_u32(cc.s16_2);
    const uint32x4_t v_dh0     = vdupq_n_u32(cc.dh0);
    const uint32x4_t v_tz_mask = vdupq_n_u32(FAST_TZ5 ? 0x1Fu : tz_mask);
    const uint32x4_t v_zero    = vdupq_n_u32(0u);

    uint32x4_t m15_0 = vaddq_u32(vdupq_n_u32(m15_start), lane_off0);
    uint32x4_t m15_1 = vaddq_u32(vdupq_n_u32(m15_start), lane_off1);

    u64 loc_bl = 0, loc_ht = 0, loc_a = 0;
    u32 m15_cur = m15_start;
    for (u32 i = 0; i < count; i += 8u, m15_cur += 8u) {
        // Step 15
        uint32x4_t b1_0 = vaddq_u32(v_bb1, rotl32_neon<22>(vaddq_u32(v_c15_1, m15_0)));
        uint32x4_t b2_0 = vaddq_u32(v_bb2, rotl32_neon<22>(vaddq_u32(v_c15_2, m15_0)));
        uint32x4_t b1_1 = vaddq_u32(v_bb1, rotl32_neon<22>(vaddq_u32(v_c15_1, m15_1)));
        uint32x4_t b2_1 = vaddq_u32(v_bb2, rotl32_neon<22>(vaddq_u32(v_c15_2, m15_1)));
        uint32x4_t c1_0 = v_bb1, d1_0 = v_bc1, c2_0 = v_bb2, d2_0 = v_bc2;
        uint32x4_t c1_1 = v_bb1, d1_1 = v_bc1, c2_1 = v_bb2, d2_1 = v_bc2;

        // Step 16
        uint32x4_t a1_0 = d1_0, a2_0 = d2_0, a1_1 = d1_1, a2_1 = d2_1;
        {
            uint32x4_t t1_0 = vaddq_u32(b1_0, rotl32_neon<5>(vaddq_u32(v_s16_1, G_neon(b1_0, c1_0, d1_0))));
            uint32x4_t t2_0 = vaddq_u32(b2_0, rotl32_neon<5>(vaddq_u32(v_s16_2, G_neon(b2_0, c2_0, d2_0))));
            uint32x4_t t1_1 = vaddq_u32(b1_1, rotl32_neon<5>(vaddq_u32(v_s16_1, G_neon(b1_1, c1_1, d1_1))));
            uint32x4_t t2_1 = vaddq_u32(b2_1, rotl32_neon<5>(vaddq_u32(v_s16_2, G_neon(b2_1, c2_1, d2_1))));
            d1_0 = c1_0; c1_0 = b1_0; b1_0 = t1_0;
            d2_0 = c2_0; c2_0 = b2_0; b2_0 = t2_0;
            d1_1 = c1_1; c1_1 = b1_1; b1_1 = t1_1;
            d2_1 = c2_1; c2_1 = b2_1; b2_1 = t2_1;
        }

        // Round 2 (steps 17..31)
        RNEON_2C(17,  9); RNEON_2C(18, 14); RNEON_2C(19, 20); RNEON_2C(20,  5);
        RNEON_2C(21,  9); RNEON_2M15(0xd8a1e681u, 14); RNEON_2C(23, 20); RNEON_2C(24,  5);
        RNEON_2C(25,  9); RNEON_2C(26, 14); RNEON_2C(27, 20); RNEON_2C(28,  5);
        RNEON_2C(29,  9); RNEON_2C(30, 14); RNEON_2C(31, 20);

        // Round 3 (steps 32..47)
        RNEON_3C(32,  4); RNEON_3C(33, 11); RNEON_3C(34, 16); RNEON_3C(35, 23);
        RNEON_3C(36,  4); RNEON_3C(37, 11); RNEON_3C(38, 16); RNEON_3C(39, 23);
        RNEON_3C(40,  4); RNEON_3C(41, 11); RNEON_3C(42, 16); RNEON_3C(43, 23);
        RNEON_3C(44,  4); RNEON_3C(45, 11); RNEON_3M15(0x1fa27cf8u, 16); RNEON_3C(47, 23);

        // Round 4 (steps 48..59)
        RNEON_4C(48,  6); RNEON_4C(49, 10); RNEON_4C(50, 15); RNEON_4C(51, 21);
        RNEON_4C(52,  6); RNEON_4C(53, 10); RNEON_4C(54, 15); RNEON_4C(55, 21);
        RNEON_4C(56,  6); RNEON_4M15(0xfe2ce6e0u, 10); RNEON_4C(58, 15); RNEON_4C(59, 21);

        // Step 60 + vectorized min_tz check
        uint32x4_t mk60 = vdupq_n_u32(cc.mk[60]);
        uint32x4_t a_fin1_0 = vaddq_u32(b1_0, rotl32_neon<6>(vaddq_u32(vaddq_u32(a1_0, mk60), I_neon(b1_0, c1_0, d1_0))));
        uint32x4_t a_fin2_0 = vaddq_u32(b2_0, rotl32_neon<6>(vaddq_u32(vaddq_u32(a2_0, mk60), I_neon(b2_0, c2_0, d2_0))));
        uint32x4_t a_fin1_1 = vaddq_u32(b1_1, rotl32_neon<6>(vaddq_u32(vaddq_u32(a1_1, mk60), I_neon(b1_1, c1_1, d1_1))));
        uint32x4_t a_fin2_1 = vaddq_u32(b2_1, rotl32_neon<6>(vaddq_u32(vaddq_u32(a2_1, mk60), I_neon(b2_1, c2_1, d2_1))));

        uint32x4_t want_da0 = vaddq_u32(v_dh0, vsubq_u32(a_fin1_0, a_fin2_0));
        uint32x4_t want_da1 = vaddq_u32(v_dh0, vsubq_u32(a_fin1_1, a_fin2_1));

        uint32x4_t eq0 = vceqq_u32(vandq_u32(want_da0, v_tz_mask), v_zero);
        uint32x4_t eq1 = vceqq_u32(vandq_u32(want_da1, v_tz_mask), v_zero);
        uint64x2_t eq_any = vreinterpretq_u64_u32(vorrq_u32(eq0, eq1));
        if (__builtin_expect((vgetq_lane_u64(eq_any, 0) | vgetq_lane_u64(eq_any, 1)) != 0ULL, 0)) {
            u64 b0 = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(eq0)), 0);
            u32 pm0 = (u32)(((b0 & 0x0001000100010001ULL) * 0x0001000200040008ULL) >> 48);
            if (pm0) {
                process_lanes_neon<FAST_TZ5, BLOOM_BITS>(
                    cc, m15_cur, pm0, want_da0, a_fin1_0, b1_0, c1_0, d1_0, a_fin2_0, b2_0, c2_0, d2_0,
                    tz_shift, g_bloom, a_tbl, a_mask, d_tbl, d_mask, loc_bl, loc_ht, loc_a,
                    hits, n_hits, max_hits, stop_flag);
            }
            u64 b1 = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(eq1)), 0);
            u32 pm1 = (u32)(((b1 & 0x0001000100010001ULL) * 0x0001000200040008ULL) >> 48);
            if (pm1) {
                process_lanes_neon<FAST_TZ5, BLOOM_BITS>(
                    cc, m15_cur + 4u, pm1, want_da1, a_fin1_1, b1_1, c1_1, d1_1, a_fin2_1, b2_1, c2_1, d2_1,
                    tz_shift, g_bloom, a_tbl, a_mask, d_tbl, d_mask, loc_bl, loc_ht, loc_a,
                    hits, n_hits, max_hits, stop_flag);
            }
        }

        m15_0 = vaddq_u32(m15_0, step8);
        m15_1 = vaddq_u32(m15_1, step8);
    }

    st.pairs += (u64)count;
    st.bloom_probes += loc_bl;
    st.ht_probes += loc_ht;
    st.a_hits += loc_a;
}

// ============================================================================
// Backend 3: Portable C++17 Scalar Fallback (W = 1)
// ============================================================================
#else

#define RS_2C(step, S) do { \
    u32 mk_ = cc.mk[step]; \
    u32 nb1_ = b1 + rotl32((a1 + mk_) + G_fn(b1, c1, d1), S); \
    u32 nb2_ = b2 + rotl32((a2 + mk_) + G_fn(b2, c2, d2), S); \
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1_; \
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2_; \
} while (0)
#define RS_2M15(KV, S) do { \
    u32 mk_ = m15 + (KV); \
    u32 nb1_ = b1 + rotl32((a1 + mk_) + G_fn(b1, c1, d1), S); \
    u32 nb2_ = b2 + rotl32((a2 + mk_) + G_fn(b2, c2, d2), S); \
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1_; \
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2_; \
} while (0)
#define RS_3C(step, S) do { \
    u32 mk_ = cc.mk[step]; \
    u32 nb1_ = b1 + rotl32((a1 + mk_) + H_fn(b1, c1, d1), S); \
    u32 nb2_ = b2 + rotl32((a2 + mk_) + H_fn(b2, c2, d2), S); \
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1_; \
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2_; \
} while (0)
#define RS_3M15(KV, S) do { \
    u32 mk_ = m15 + (KV); \
    u32 nb1_ = b1 + rotl32((a1 + mk_) + H_fn(b1, c1, d1), S); \
    u32 nb2_ = b2 + rotl32((a2 + mk_) + H_fn(b2, c2, d2), S); \
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1_; \
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2_; \
} while (0)
#define RS_4C(step, S) do { \
    u32 mk_ = cc.mk[step]; \
    u32 nb1_ = b1 + rotl32((a1 + mk_) + I_fn(b1, c1, d1), S); \
    u32 nb2_ = b2 + rotl32((a2 + mk_) + I_fn(b2, c2, d2), S); \
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1_; \
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2_; \
} while (0)
#define RS_4M15(KV, S) do { \
    u32 mk_ = m15 + (KV); \
    u32 nb1_ = b1 + rotl32((a1 + mk_) + I_fn(b1, c1, d1), S); \
    u32 nb2_ = b2 + rotl32((a2 + mk_) + I_fn(b2, c2, d2), S); \
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1_; \
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2_; \
} while (0)

template <bool FAST_TZ5, int BLOOM_BITS>
static void scan_tile_kernel(
    const ChunkConst &cc, u32 m15_start, u32 count,
    u32 tz_mask, u32 tz_shift,
    const BloomWord * __restrict__ g_bloom,
    const SlotA * __restrict__ a_tbl, u32 a_mask,
    const SlotD * __restrict__ d_tbl, u32 d_mask,
    HitRec *hits, std::atomic<u32> &n_hits, u32 max_hits, std::atomic<bool> &stop_flag,
    WorkerStats &st)
{
    u64 loc_bl = 0, loc_ht = 0, loc_a = 0;
    u32 m15 = m15_start;
    for (u32 i = 0; i < count; i++, m15++) {
        // Step 15
        u32 b1 = cc.bb1 + rotl32(cc.c15_1 + m15, 22);
        u32 b2 = cc.bb2 + rotl32(cc.c15_2 + m15, 22);
        u32 c1 = cc.bb1, d1 = cc.bc1;
        u32 c2 = cc.bb2, d2 = cc.bc2;

        // Step 16
        u32 a1 = d1, a2 = d2;
        {
            u32 t1 = b1 + rotl32(cc.s16_1 + ((d1 & b1) | cc.g16_ndc1), 5);
            u32 t2 = b2 + rotl32(cc.s16_2 + ((d2 & b2) | cc.g16_ndc2), 5);
            d1 = c1; c1 = b1; b1 = t1;
            d2 = c2; c2 = b2; b2 = t2;
        }

        // Round 2 (steps 17..31)
        RS_2C(17,  9); RS_2C(18, 14); RS_2C(19, 20); RS_2C(20,  5);
        RS_2C(21,  9); RS_2M15(0xd8a1e681u, 14); RS_2C(23, 20); RS_2C(24,  5);
        RS_2C(25,  9); RS_2C(26, 14); RS_2C(27, 20); RS_2C(28,  5);
        RS_2C(29,  9); RS_2C(30, 14); RS_2C(31, 20);

        // Round 3 (steps 32..47)
        RS_3C(32,  4); RS_3C(33, 11); RS_3C(34, 16); RS_3C(35, 23);
        RS_3C(36,  4); RS_3C(37, 11); RS_3C(38, 16); RS_3C(39, 23);
        RS_3C(40,  4); RS_3C(41, 11); RS_3C(42, 16); RS_3C(43, 23);
        RS_3C(44,  4); RS_3C(45, 11); RS_3M15(0x1fa27cf8u, 16); RS_3C(47, 23);

        // Round 4 (steps 48..59)
        RS_4C(48,  6); RS_4C(49, 10); RS_4C(50, 15); RS_4C(51, 21);
        RS_4C(52,  6); RS_4C(53, 10); RS_4C(54, 15); RS_4C(55, 21);
        RS_4C(56,  6); RS_4M15(0xfe2ce6e0u, 10); RS_4C(58, 15); RS_4C(59, 21);

        // Step 60 + min_tz early exit
        u32 a_fin1 = b1 + rotl32((a1 + cc.mk[60]) + I_fn(b1, c1, d1), 6);
        u32 a_fin2 = b2 + rotl32((a2 + cc.mk[60]) + I_fn(b2, c2, d2), 6);
        u32 want_da = cc.dh0 + (a_fin1 - a_fin2);
        if constexpr (FAST_TZ5) {
            if ((want_da & 0x1Fu) != 0u) continue;
        } else {
            if ((want_da & tz_mask) != 0u) continue;
        }

        const SlotA *sl = probe_a_hit<FAST_TZ5, BLOOM_BITS>(
            want_da, tz_shift, g_bloom, a_tbl, a_mask, loc_bl, loc_ht);
        if (__builtin_expect(sl != nullptr, 0)) {
            handle_a_hit(cc, m15, a_fin1, b1, c1, d1, a_fin2, b2, c2, d2,
                         *sl, d_tbl, d_mask, loc_a, loc_ht,
                         hits, n_hits, max_hits, stop_flag);
        }
    }

    st.pairs += (u64)count;
    st.bloom_probes += loc_bl;
    st.ht_probes += loc_ht;
    st.a_hits += loc_a;
}

#endif

static void dispatch_tile(
    const Tables &T, const ChunkConst &cc, u32 m15_start, u32 count,
    HitRec *hits, std::atomic<u32> &n_hits, u32 max_hits, std::atomic<bool> &stop_flag,
    WorkerStats &st)
{
    const bool fast5 = (T.min_tz == 5u && T.da_tz_mask == 0x1Fu);
    if (fast5) {
        if (T.bloom_bits == 2) scan_tile_kernel<true, 2>(cc, m15_start, count, 0x1Fu, 5u, T.blk_bloom, T.h_a, T.a_mask, T.h_d, T.d_mask, hits, n_hits, max_hits, stop_flag, st);
        else if (T.bloom_bits == 4) scan_tile_kernel<true, 4>(cc, m15_start, count, 0x1Fu, 5u, T.blk_bloom, T.h_a, T.a_mask, T.h_d, T.d_mask, hits, n_hits, max_hits, stop_flag, st);
        else scan_tile_kernel<true, 6>(cc, m15_start, count, 0x1Fu, 5u, T.blk_bloom, T.h_a, T.a_mask, T.h_d, T.d_mask, hits, n_hits, max_hits, stop_flag, st);
    } else {
        if (T.bloom_bits == 2) scan_tile_kernel<false, 2>(cc, m15_start, count, T.da_tz_mask, T.min_tz, T.blk_bloom, T.h_a, T.a_mask, T.h_d, T.d_mask, hits, n_hits, max_hits, stop_flag, st);
        else if (T.bloom_bits == 4) scan_tile_kernel<false, 4>(cc, m15_start, count, T.da_tz_mask, T.min_tz, T.blk_bloom, T.h_a, T.a_mask, T.h_d, T.d_mask, hits, n_hits, max_hits, stop_flag, st);
        else scan_tile_kernel<false, 6>(cc, m15_start, count, T.da_tz_mask, T.min_tz, T.blk_bloom, T.h_a, T.a_mask, T.h_d, T.d_mask, hits, n_hits, max_hits, stop_flag, st);
    }
}

// ============================================================================
// Persistent Thread Pool with Lock-Free Tile Stealing per Chunk
// ============================================================================
struct ChunkJob {
    const Tables *T = nullptr;
    ChunkConst cc{};
    u64 max_tiles = 0;
    u32 min_hits = 1;
    double t0 = 0.0;
    double min_s = 0.0;
    double max_s = 0.0;
    HitRec *hits = nullptr;
    std::atomic<u32> *n_hits = nullptr;
    std::atomic<bool> *stop_flag = nullptr;
    std::atomic<u64> next_tile{0};
    std::vector<WorkerStats> stats;
};

class ThreadPool {
public:
    explicit ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        workers_.reserve((size_t)(n_threads_ - 1));
        for (int t = 1; t < n_threads_; t++) {
            workers_.emplace_back(&ThreadPool::worker_main, this, t);
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            shutdown_ = true;
            gen_++;
        }
        cv_start_.notify_all();
        for (auto &th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    int num_threads() const { return n_threads_; }

    void run_chunk(ChunkJob &job) {
        job.stats.assign((size_t)n_threads_, WorkerStats{});
        job.next_tile.store(0ULL, std::memory_order_relaxed);
        if (n_threads_ == 1) {
            execute_worker(job, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            cur_job_ = &job;
            done_bg_.store(0, std::memory_order_relaxed);
            gen_++;
        }
        cv_start_.notify_all();
        execute_worker(job, 0);

        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [&]() { return done_bg_.load(std::memory_order_acquire) == n_threads_ - 1; });
        cur_job_ = nullptr;
    }

private:
    static void execute_worker(ChunkJob &job, int tid) {
        WorkerStats st{};
        const Tables &T = *job.T;
        const ChunkConst &cc = job.cc;
        const u64 max_tiles = job.max_tiles;
        auto &stop_flag = *job.stop_flag;
        auto &n_hits = *job.n_hits;

        while (true) {
            if (stop_flag.load(std::memory_order_relaxed)) break;
            u64 tile = job.next_tile.fetch_add(1ULL, std::memory_order_relaxed);
            if (tile >= max_tiles) break;

            u32 m15_start = cc.m15_base + (u32)(tile * (u64)DEFAULT_TILE_PAIRS);
            dispatch_tile(T, cc, m15_start, DEFAULT_TILE_PAIRS, job.hits, n_hits, DEFAULT_MAX_HITS, stop_flag, st);

            u32 nh = n_hits.load(std::memory_order_relaxed);
            if (nh >= DEFAULT_MAX_HITS) {
                stop_flag.store(true, std::memory_order_relaxed);
                break;
            }
            double dt = now_sec() - job.t0;
            if ((nh >= job.min_hits && dt >= job.min_s) ||
                (dt >= job.max_s && nh >= 1u) ||
                (dt >= job.max_s * 2.0)) {
                stop_flag.store(true, std::memory_order_relaxed);
                break;
            }
        }
        job.stats[(size_t)tid] = st;
    }

    void worker_main(int tid) {
        u64 my_gen = 0;
        while (true) {
            ChunkJob *job = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_start_.wait(lk, [&]() { return gen_ != my_gen; });
                my_gen = gen_;
                if (shutdown_) return;
                job = cur_job_;
            }
            if (job) {
                execute_worker(*job, tid);
            }
            int finished = done_bg_.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (finished == n_threads_ - 1) {
                std::lock_guard<std::mutex> lk(mtx_);
                cv_done_.notify_one();
            }
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    u64 gen_ = 0;
    bool shutdown_ = false;
    ChunkJob *cur_job_ = nullptr;
    std::atomic<int> done_bg_{0};
};

static void run_scan(
    const Tables &T, ThreadPool &pool,
    const u32 H1[4], const u32 H2[4],
    u64 seed, u32 min_hits, double min_s, double max_s)
{
    std::vector<HitRec> hits(DEFAULT_MAX_HITS);
    std::atomic<u32> n_hits{0u};
    std::atomic<bool> stop_flag{false};

    double t0 = now_sec();

    u64 pairs_tot = 0ULL;
    u64 a_tot = 0ULL;
    u64 chunk = 0ULL;

    const u64 max_tiles_per_chunk = 0x100000000ULL / (u64)DEFAULT_TILE_PAIRS; // Strictly <= 2^32 unique m15 per chunk

    ChunkJob job;
    job.T = &T;
    job.max_tiles = max_tiles_per_chunk;
    job.min_hits = min_hits;
    job.t0 = t0;
    job.min_s = min_s;
    job.max_s = max_s;
    job.hits = hits.data();
    job.n_hits = &n_hits;
    job.stop_flag = &stop_flag;

    while (true) {
        prepare_chunk_const(H1, H2, seed, chunk, job.cc);
        pool.run_chunk(job);
        chunk++;

        for (const auto &ws : job.stats) {
            pairs_tot += ws.pairs;
            a_tot += ws.a_hits;
        }

        u32 h_nh = n_hits.load(std::memory_order_relaxed);
        double dt_chk = now_sec() - t0;
        if (stop_flag.load(std::memory_order_relaxed)) break;
        if (h_nh >= DEFAULT_MAX_HITS) break;
        if (h_nh >= min_hits && dt_chk >= min_s) break;
        if (dt_chk >= max_s && h_nh >= 1u) break;
        if (dt_chk >= max_s * 2.0) break;
    }

    double dt = now_sec() - t0;
    u32 h_nh = n_hits.load(std::memory_order_relaxed);
    u32 emit = h_nh < DEFAULT_MAX_HITS ? h_nh : DEFAULT_MAX_HITS;

    // Exact full 64-step MD5 host verification before emitting any HIT
    u32 verified = 0u;
    for (u32 i = 0; i < emit; i++) {
        u32 o1[4], o2[4];
        md5_compress_scalar(H1, hits[i].m, o1);
        md5_compress_scalar(H2, hits[i].m, o2);
        u32 want_da = o1[0] - o2[0];
        if ((want_da & T.da_tz_mask) != 0u) { fprintf(stderr, "BAD TZ HIT %u\n", i); continue; }
        u32 ks = want_da >> T.min_tz;
        u32 widx, mlo, mhi, pos;
        if (T.bloom_bits == 2) a_bloom_and_hash<2>(ks, T.a_mask, widx, mlo, mhi, pos);
        else if (T.bloom_bits == 4) a_bloom_and_hash<4>(ks, T.a_mask, widx, mlo, mhi, pos);
        else a_bloom_and_hash<6>(ks, T.a_mask, widx, mlo, mhi, pos);
        bool ok_a = false; u32 dv_d = 0u;
        while (T.h_a[pos].a_idx != EMPTY_SENT) {
            if (T.h_a[pos].key == want_da && T.h_a[pos].a_idx == hits[i].a_idx) {
                ok_a = true; dv_d = T.h_a[pos].dv_d; break;
            }
            pos = (pos + 1u) & T.a_mask;
        }
        if (!ok_a) { fprintf(stderr, "BAD A HIT %u\n", i); continue; }
        u32 want_dd = 0u - ((o2[3] - o1[3]) + dv_d);
        u32 pd = d_ht_hash(want_dd, T.d_mask);
        bool ok_d = false;
        while (T.h_d[pd].d_idx != EMPTY_SENT) {
            if (T.h_d[pd].key == want_dd && T.h_d[pd].d_idx == hits[i].d_idx) {
                ok_d = true; break;
            }
            pd = (pd + 1u) & T.d_mask;
        }
        if (!ok_d) { fprintf(stderr, "BAD D HIT %u\n", i); continue; }
        verified++;
        printf("HIT");
        for (int j = 0; j < 16; j++) printf(" %08x", hits[i].m[j]);
        printf(" %u %u\n", hits[i].a_idx, hits[i].d_idx);
    }

    // Exact accounted MD5 steps:
    //   92 steps/pair (steps 15..60 x 2 streams)
    //   + 30 steps/chunk host precompute (Round-1 steps 0..14 x 2 streams)
    //   + 2 steps per A-hit (step 61 x 2 streams)
    //   + 128 steps per emitted hit (full 64-step verification x 2 streams)
    u64 md5_steps = pairs_tot * 92ULL + chunk * 30ULL + a_tot * 2ULL + (u64)emit * 128ULL;

    printf("SCAN_JSON {\"hits\":%u,\"emitted\":%u,\"verified\":%u,\"pairs\":%llu,\"chunks\":%llu,"
           "\"wall_s\":%.4f,\"pairs_per_s\":%.2f,\"md5_steps\":%llu,\"md5_ce\":%.6f,"
           "\"backend\":\"%s\",\"threads\":%d}\n",
           h_nh, emit, verified,
           (unsigned long long)pairs_tot, (unsigned long long)chunk,
           dt, dt > 0.0 ? (double)pairs_tot / dt : 0.0,
           (unsigned long long)md5_steps, (double)md5_steps / 64.0,
           RERAND_BACKEND_NAME, pool.num_threads());
    fflush(stdout);
}

int main(int argc, char **argv) {
    bool daemon = false;
    const char *a_path = "build/a_table_default.bin";
    const char *d_path = "build/d_table_default.bin";
    int threads = (int)std::thread::hardware_concurrency();
    if (threads <= 0) threads = 32;
    u32 min_hits = 24u;
    double min_s = 0.0, max_s = 2.0;

    for (int i = 1; i < argc; ) {
        if (!strcmp(argv[i], "--daemon")) { daemon = true; i++; }
        else if ((!strcmp(argv[i], "--a5") || !strcmp(argv[i], "--a")) && i + 1 < argc) { a_path = argv[i + 1]; i += 2; }
        else if ((!strcmp(argv[i], "--d10") || !strcmp(argv[i], "--d")) && i + 1 < argc) { d_path = argv[i + 1]; i += 2; }
        else if ((!strcmp(argv[i], "--threads") || !strcmp(argv[i], "-t")) && i + 1 < argc) { threads = atoi(argv[i + 1]); i += 2; }
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 2; }
    }
    if (!daemon) {
        fprintf(stderr, "Usage: %s --daemon [--a5 F] [--d10 F] [--threads N]\n", argv[0]);
        return 2;
    }

    if (threads < 1) threads = 1;

    double t_init = now_sec();
    Tables T;
    if (!load_tables(a_path, d_path, &T)) { T.cleanup(); return 2; }
    ThreadPool pool(threads);
    double init_s = now_sec() - t_init;

    printf("DAEMON_READY a5=%u d10=%u backend=%s threads=%d init_s=%.4f\n",
           T.a_n, T.d_n, RERAND_BACKEND_NAME, pool.num_threads(), init_s);
    fflush(stdout);
    char line[1024];
    u32 H1[4] = {0}, H2[4] = {0};
    while (fgets(line, sizeof(line), stdin)) {
        if (!strncmp(line, "QUIT", 4)) break;
        if (!strncmp(line, "SCAN ", 5)) {
            unsigned long long sd = 0;
            u32 mh = min_hits;
            double ms = min_s, xs = max_s;
            int nf = sscanf(line + 5, "%x %x %x %x %x %x %x %x %llu %u %lf %lf",
                            &H1[0], &H1[1], &H1[2], &H1[3],
                            &H2[0], &H2[1], &H2[2], &H2[3],
                            &sd, &mh, &ms, &xs);
            if (nf >= 8) {
                run_scan(T, pool, H1, H2, (u64)sd, mh, ms, xs);
            } else {
                printf("SCAN_JSON {\"hits\":0,\"verified\":0,\"err\":\"bad_cmd\"}\n");
                fflush(stdout);
            }
        }
    }

    T.cleanup();
    return 0;
}
