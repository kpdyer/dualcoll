// gen_r4_catalog.cpp - Deterministic multi-threaded MD5 Round-4 (Delta-M = 0)
// sparse differential catalog generator for dualcoll.
//
// Starting from the den Boer-Bosselaers all-MSB chaining difference
// (0x80000000, 0x80000000, 0x80000000, 0x80000000) at step t = 48 with zero
// message difference (Delta-M = 0), each split step t_split in [57..60] holds
// all four state words at difference 0x80000000 through step t_split - 1 (paying
// 1 bit per forced MSB-preserving I() step, i.e., t_split - 48 bits total),
// then simulates steps t_split..63 freely over N random states and message words.
//
// Each output difference dv = (dA, dB, dC, dD) observed `count` times yields
// estimated cost (in log2 step-48 equivalents):
//     cost = (t_split - 48) + log2(N / count)
// Entries with count >= min_count and cost <= max_cost are retained, keeping
// the lowest-cost observation per distinct (dA, dB, dC, dD).
//
// Build:
//   g++ -O3 -std=c++17 -march=native -Wall -Wextra -DNDEBUG -pthread gen_r4_catalog.cpp -o gen_r4_catalog
//
// Usage:
//   ./gen_r4_catalog [--out r4_catalog.txt] [--trials 100000000] [--min-count 5]
//                    [--max-cost 32.5] [--threads N] [--seed S]

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "md5_common.h"

#if (defined(__AVX512F__) && defined(__AVX512VL__)) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

using u32 = uint32_t;
using u64 = uint64_t;

static constexpr u32 MSB = 0x80000000u;

static constexpr u32 MD5_S4[16] = {
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21
};

struct Vec4 {
    u32 a, b, c, d;
    bool operator==(const Vec4 &o) const {
        return a == o.a && b == o.b && c == o.c && d == o.d;
    }
};

struct Vec4Hash {
    size_t operator()(const Vec4 &v) const {
        u64 h = ((u64)v.a << 32) | v.b;
        u64 g = ((u64)v.c << 32) | v.d;
        h ^= g * 0x9e3779b97f4a7c15ULL;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        return (size_t)(h ^ (h >> 27));
    }
};

static inline void vec4_cms_hashes(const Vec4 &v, u32 mask, u32 &h1, u32 &h2, u32 &h3) {
    u64 x = ((u64)v.a << 32) | v.b;
    u64 y = ((u64)v.c << 32) | v.d;
    u64 a = (x ^ (y * 0x9e3779b97f4a7c15ULL));
    a ^= a >> 30;
    a *= 0xbf58476d1ce4e5b9ULL;
    a ^= a >> 27;
    u64 b = (y ^ (x * 0x94d049bb133111ebULL)) + 0x517cc1b727220a95ULL;
    b ^= b >> 30;
    b *= 0x94d049bb133111ebULL;
    b ^= b >> 27;
    u64 c = a ^ (b * 0x9e3779b97f4a7c15ULL);
    c ^= c >> 31;
    h1 = (u32)a & mask;
    h2 = (u32)b & mask;
    h3 = (u32)c & mask;
}

template <int T_SPLIT>
static inline Vec4 sim_r4_trial_fixed(u64 &rng) {
    u64 r0 = splitmix64(rng);
    u64 r1 = splitmix64(rng);
    u32 a1 = (u32)r0, b1 = (u32)(r0 >> 32);
    u32 c1 = (u32)r1, d1 = (u32)(r1 >> 32);
    u32 a2 = a1 ^ MSB, b2 = b1 ^ MSB, c2 = c1 ^ MSB, d2 = d1 ^ MSB;
    for (int t = T_SPLIT; t < 64; t++) {
        u32 w = (u32)splitmix64(rng);
        unsigned s = MD5_S4[t - 48];
        u32 nb1 = b1 + rotl32(a1 + I_fn(b1, c1, d1) + w, s);
        u32 nb2 = b2 + rotl32(a2 + I_fn(b2, c2, d2) + w, s);
        a1 = d1; d1 = c1; c1 = b1; b1 = nb1;
        a2 = d2; d2 = c2; c2 = b2; b2 = nb2;
    }
    return Vec4{a2 - a1, b2 - b1, c2 - c1, d2 - d1};
}

static inline Vec4 sim_r4_trial(u64 &rng, int t_split) {
    switch (t_split) {
        case 57: return sim_r4_trial_fixed<57>(rng);
        case 58: return sim_r4_trial_fixed<58>(rng);
        case 59: return sim_r4_trial_fixed<59>(rng);
        case 60: return sim_r4_trial_fixed<60>(rng);
        default: break;
    }
    u64 r0 = splitmix64(rng);
    u64 r1 = splitmix64(rng);
    u32 a1 = (u32)r0, b1 = (u32)(r0 >> 32);
    u32 c1 = (u32)r1, d1 = (u32)(r1 >> 32);
    u32 a2 = a1 ^ MSB, b2 = b1 ^ MSB, c2 = c1 ^ MSB, d2 = d1 ^ MSB;
    for (int t = t_split; t < 64; t++) {
        u32 w = (u32)splitmix64(rng);
        unsigned s = MD5_S4[t - 48];
        u32 nb1 = b1 + rotl32(a1 + I_fn(b1, c1, d1) + w, s);
        u32 nb2 = b2 + rotl32(a2 + I_fn(b2, c2, d2) + w, s);
        a1 = d1; d1 = c1; c1 = b1; b1 = nb1;
        a2 = d2; d2 = c2; c2 = b2; b2 = nb2;
    }
    return Vec4{a2 - a1, b2 - b1, c2 - c1, d2 - d1};
}

/* Portable SIMD Round-4 batch simulator (bit-exact with sim_r4_trial_fixed<T_SPLIT>). */
#if defined(__AVX512F__) && defined(__AVX512VL__)
static constexpr u32 CAT_SIMD_W = 16u;
struct CatVec {
    __m512i v;
    static inline CatVec set1(u32 x)          { return CatVec{ _mm512_set1_epi32((int)x) }; }
    static inline CatVec load(const u32 *p)   { return CatVec{ _mm512_load_si512((const void *)p) }; }
    inline void store(u32 *p) const           { _mm512_store_si512((void *)p, v); }
    inline CatVec operator+(CatVec o) const   { return CatVec{ _mm512_add_epi32(v, o.v) }; }
    inline CatVec operator-(CatVec o) const   { return CatVec{ _mm512_sub_epi32(v, o.v) }; }
    inline CatVec operator^(CatVec o) const   { return CatVec{ _mm512_xor_si512(v, o.v) }; }
};
template <int S> static inline CatVec cat_rotl(CatVec x) { return CatVec{ _mm512_rol_epi32(x.v, S) }; }
static inline CatVec cat_I(CatVec b, CatVec c, CatVec d) {
    __m512i all1 = _mm512_set1_epi32(-1);
    return CatVec{ _mm512_xor_si512(c.v, _mm512_or_si512(b.v, _mm512_andnot_si512(d.v, all1))) };
}
#elif defined(__AVX2__)
static constexpr u32 CAT_SIMD_W = 8u;
struct CatVec {
    __m256i v;
    static inline CatVec set1(u32 x)          { return CatVec{ _mm256_set1_epi32((int)x) }; }
    static inline CatVec load(const u32 *p)   { return CatVec{ _mm256_load_si256((const __m256i *)p) }; }
    inline void store(u32 *p) const           { _mm256_store_si256((__m256i *)p, v); }
    inline CatVec operator+(CatVec o) const   { return CatVec{ _mm256_add_epi32(v, o.v) }; }
    inline CatVec operator-(CatVec o) const   { return CatVec{ _mm256_sub_epi32(v, o.v) }; }
    inline CatVec operator^(CatVec o) const   { return CatVec{ _mm256_xor_si256(v, o.v) }; }
};
template <int S> static inline CatVec cat_rotl(CatVec x) {
    return CatVec{ _mm256_or_si256(_mm256_slli_epi32(x.v, S), _mm256_srli_epi32(x.v, 32 - S)) };
}
static inline CatVec cat_I(CatVec b, CatVec c, CatVec d) {
    __m256i all1 = _mm256_set1_epi32(-1);
    return CatVec{ _mm256_xor_si256(c.v, _mm256_or_si256(b.v, _mm256_andnot_si256(d.v, all1))) };
}
#elif defined(__aarch64__) || defined(_M_ARM64)
static constexpr u32 CAT_SIMD_W = 8u;
struct CatVec {
    uint32x4_t v0, v1;
    static inline CatVec set1(u32 x)          { uint32x4_t t = vdupq_n_u32(x); return CatVec{ t, t }; }
    static inline CatVec load(const u32 *p)   { return CatVec{ vld1q_u32(p), vld1q_u32(p + 4) }; }
    inline void store(u32 *p) const           { vst1q_u32(p, v0); vst1q_u32(p + 4, v1); }
    inline CatVec operator+(CatVec o) const   { return CatVec{ vaddq_u32(v0, o.v0), vaddq_u32(v1, o.v1) }; }
    inline CatVec operator-(CatVec o) const   { return CatVec{ vsubq_u32(v0, o.v0), vsubq_u32(v1, o.v1) }; }
    inline CatVec operator^(CatVec o) const   { return CatVec{ veorq_u32(v0, o.v0), veorq_u32(v1, o.v1) }; }
};
template <int S> static inline CatVec cat_rotl(CatVec x) {
    return CatVec{
        vsliq_n_u32(vshrq_n_u32(x.v0, 32 - S), x.v0, S),
        vsliq_n_u32(vshrq_n_u32(x.v1, 32 - S), x.v1, S)
    };
}
static inline CatVec cat_I(CatVec b, CatVec c, CatVec d) {
    return CatVec{
        veorq_u32(c.v0, vornq_u32(b.v0, d.v0)),
        veorq_u32(c.v1, vornq_u32(b.v1, d.v1))
    };
}
#else
static constexpr u32 CAT_SIMD_W = 1u;
#endif

#if (defined(__AVX512F__) && defined(__AVX512VL__)) || defined(__AVX2__) || defined(__aarch64__) || defined(_M_ARM64)
template <int S>
static inline void cat_step_pair(CatVec &a1, CatVec &b1, CatVec &c1, CatVec &d1,
                                 CatVec &a2, CatVec &b2, CatVec &c2, CatVec &d2, CatVec w) {
    CatVec nb1 = b1 + cat_rotl<S>((a1 + w) + cat_I(b1, c1, d1));
    CatVec nb2 = b2 + cat_rotl<S>((a2 + w) + cat_I(b2, c2, d2));
    a1 = d1; d1 = c1; c1 = b1; b1 = nb1;
    a2 = d2; d2 = c2; c2 = b2; b2 = nb2;
}

template <int T_SPLIT>
static inline void sim_r4_batch_contiguous(u64 base_rng, Vec4 out[CAT_SIMD_W]) {
    static constexpr int N_STEPS = 64 - T_SPLIT;
    static constexpr u64 DRAWS = (u64)(66 - T_SPLIT);
    static constexpr u64 GAMMA_C = 0x9e3779b97f4a7c15ULL;

    alignas(64) u32 sa1[CAT_SIMD_W], sb1[CAT_SIMD_W], sc1[CAT_SIMD_W], sd1[CAT_SIMD_W];
    alignas(64) u32 sw[N_STEPS][CAT_SIMD_W];
    for (u32 ln = 0u; ln < CAT_SIMD_W; ln++) {
        u64 rng = base_rng + (u64)ln * DRAWS * GAMMA_C;
        u64 r0 = splitmix64(rng);
        u64 r1 = splitmix64(rng);
        sa1[ln] = (u32)r0; sb1[ln] = (u32)(r0 >> 32);
        sc1[ln] = (u32)r1; sd1[ln] = (u32)(r1 >> 32);
        for (int st = 0; st < N_STEPS; st++) sw[st][ln] = (u32)splitmix64(rng);
    }

    const CatVec vMSB = CatVec::set1(MSB);
    CatVec a1 = CatVec::load(sa1), b1 = CatVec::load(sb1), c1 = CatVec::load(sc1), d1 = CatVec::load(sd1);
    CatVec a2 = a1 ^ vMSB,         b2 = b1 ^ vMSB,         c2 = c1 ^ vMSB,         d2 = d1 ^ vMSB;

    int st = 0;
    if constexpr (T_SPLIT <= 57) cat_step_pair<10>(a1,b1,c1,d1, a2,b2,c2,d2, CatVec::load(sw[st++]));
    if constexpr (T_SPLIT <= 58) cat_step_pair<15>(a1,b1,c1,d1, a2,b2,c2,d2, CatVec::load(sw[st++]));
    if constexpr (T_SPLIT <= 59) cat_step_pair<21>(a1,b1,c1,d1, a2,b2,c2,d2, CatVec::load(sw[st++]));
    if constexpr (T_SPLIT <= 60) cat_step_pair< 6>(a1,b1,c1,d1, a2,b2,c2,d2, CatVec::load(sw[st++]));
    if constexpr (T_SPLIT <= 61) cat_step_pair<10>(a1,b1,c1,d1, a2,b2,c2,d2, CatVec::load(sw[st++]));
    if constexpr (T_SPLIT <= 62) cat_step_pair<15>(a1,b1,c1,d1, a2,b2,c2,d2, CatVec::load(sw[st++]));
    if constexpr (T_SPLIT <= 63) cat_step_pair<21>(a1,b1,c1,d1, a2,b2,c2,d2, CatVec::load(sw[st++]));

    alignas(64) u32 da[CAT_SIMD_W], db[CAT_SIMD_W], dc[CAT_SIMD_W], dd[CAT_SIMD_W];
    (a2 - a1).store(da);
    (b2 - b1).store(db);
    (c2 - c1).store(dc);
    (d2 - d1).store(dd);
    for (u32 ln = 0u; ln < CAT_SIMD_W; ln++) {
        out[ln] = Vec4{ da[ln], db[ln], dc[ln], dd[ln] };
    }
}
#endif

static constexpr int N_STREAMS = 16;
static constexpr u64 GAMMA = 0x9e3779b97f4a7c15ULL;

template <int T_SPLIT, typename Cur>
static inline void cursor_next_batch_fixed(Cur &cur, Vec4 out[CAT_SIMD_W]) {
#if (defined(__AVX512F__) && defined(__AVX512VL__)) || defined(__AVX2__) || defined(__aarch64__) || defined(_M_ARM64)
    if (__builtin_expect(cur.g + CAT_SIMD_W <= cur.s_end, 1)) {
        sim_r4_batch_contiguous<T_SPLIT>(cur.rng, out);
        cur.rng += (u64)CAT_SIMD_W * (u64)(66 - T_SPLIT) * GAMMA;
        cur.g += CAT_SIMD_W;
        return;
    }
#endif
    for (u32 ln = 0u; ln < CAT_SIMD_W; ln++) {
        if (cur.g == cur.s_end) {
            cur.s++;
            cur.s_end = cur.lo(cur.s + 1);
            cur.rng = cur.stream_seed(cur.s);
        }
        cur.g++;
        out[ln] = sim_r4_trial_fixed<T_SPLIT>(cur.rng);
    }
}

// Lightweight open-addressing counter table per thread to avoid unordered_map overhead.
struct CountMap {
    struct Slot {
        Vec4 key;
        u32 cnt; // 0 = empty
    };
    std::vector<Slot> slots;
    size_t mask = 0;
    size_t used = 0;

    explicit CountMap(size_t cap_pow2 = (1u << 17)) : slots(cap_pow2), mask(cap_pow2 - 1) {}

    void grow() {
        std::vector<Slot> old = std::move(slots);
        slots.assign(old.size() * 2, Slot{{0, 0, 0, 0}, 0});
        mask = slots.size() - 1;
        for (const auto &s : old) {
            if (s.cnt) {
                size_t i = Vec4Hash{}(s.key) & mask;
                while (slots[i].cnt) i = (i + 1) & mask;
                slots[i] = s;
            }
        }
    }

    inline void add(const Vec4 &k, u32 delta = 1u) {
        if ((used + 1) * 10 >= slots.size() * 7) grow();
        size_t i = Vec4Hash{}(k) & mask;
        while (slots[i].cnt) {
            if (slots[i].key == k) {
                slots[i].cnt += delta;
                return;
            }
            i = (i + 1) & mask;
        }
        slots[i].key = k;
        slots[i].cnt = delta;
        used++;
    }
};

struct Row {
    double cost;
    u64 count;
    int t_split;
    Vec4 v;
};

int main(int argc, char **argv) {
    std::string out_path = "r4_catalog.txt";
    u64 trials = 100000000ULL;
    u64 min_count = 5ULL;
    double max_cost = 32.5;
    int threads = (int)std::max(1u, std::thread::hardware_concurrency());
    u64 seed = 20261220ULL;
    int t_min = 57;
    int t_max = 60;

    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!std::strcmp(argv[i], "--trials") && i + 1 < argc) trials = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--min-count") && i + 1 < argc) min_count = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--max-cost") && i + 1 < argc) max_cost = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--t-min") && i + 1 < argc) t_min = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--t-max") && i + 1 < argc) t_max = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "Usage: %s [--out F] [--trials N] [--min-count M] [--max-cost C] [--threads T] [--seed S] [--t-min A] [--t-max B]\n", argv[0]);
            return 1;
        }
    }
    if (trials == 0 || min_count == 0 || t_min < 48 || t_max > 63 || t_min > t_max) {
        std::fprintf(stderr, "Invalid parameters: require trials > 0, min_count > 0, and 48 <= t_min <= t_max <= 63\n");
        return 1;
    }

    double t0 = now_sec();
    // Generate Round-4 state differences for each split point and keep the
    // lowest-cost occurrence of every vector. Since G(t) = (7*t) & 15 is a
    // permutation for t=48..63, each step uses a distinct message word. In
    // the random model, M[G(t)] + K[t] is therefore an independent 32-bit value.
    //
    // Each sample starts with an all-MSB state difference and applies the
    // shared random Round-4 words from t_split through step 63. The stored
    // vector is the E-output modular difference (excluding feed-forward);
    // Davies-Meyer feed-forward adds this difference directly to Delta-H.

    std::unordered_map<Vec4, Row, Vec4Hash> best;
    u64 total_rows_emitted = 0;

    // Reuse a fixed 3 x 32 MiB Count-Min Sketch across t_split values to reject
    // low-frequency singletons in Pass 1 before exact per-thread counting in Pass 2.
    static constexpr u32 CMS_SIZE = 1u << 25;
    static constexpr u32 CMS_MASK = CMS_SIZE - 1u;
    static constexpr u64 PF_AHEAD = 32;    /* pass 2: trials simulated ahead of their sketch probe (power of 2) */
    static constexpr u64 BATCH = 1u << 17;  /* pass 1: trials per thread between exchanges */
    auto alloc_cms = []() -> uint8_t * {
        void *p = nullptr;
        if (posix_memalign(&p, 1u << 21, CMS_SIZE) != 0 && posix_memalign(&p, 64, CMS_SIZE) != 0) {
            std::fprintf(stderr, "OOM allocating Count-Min Sketch\n");
            std::exit(2);
        }
#ifdef MADV_HUGEPAGE
        madvise(p, CMS_SIZE, MADV_HUGEPAGE);
#endif
        return static_cast<uint8_t *>(p);
    };
    struct FreeDeleter { void operator()(uint8_t *p) const { std::free(p); } };
    std::unique_ptr<uint8_t[], FreeDeleter> cms1(alloc_cms());
    std::unique_ptr<uint8_t[], FreeDeleter> cms2(alloc_cms());
    std::unique_ptr<uint8_t[], FreeDeleter> cms3(alloc_cms());
    uint8_t *const cms[3] = {cms1.get(), cms2.get(), cms3.get()};

    // Pass 1 partitions each sketch table by index range, one range per thread. Threads simulate
    // a batch of trials, sort the sketch indices into per-owner bins, meet at a barrier, and each
    // thread applies the increments of its own ranges with plain saturating adds. Saturating
    // counts are order-independent, so the final sketch equals the one a single thread would
    // build; only the locked read-modify-writes on the shared sketch are gone.
    struct Barrier {
        std::mutex m;
        std::condition_variable cv;
        const int n;
        int count = 0;
        u64 gen = 0;
        explicit Barrier(int n_) : n(n_) {}
        void wait() {
            std::unique_lock<std::mutex> lk(m);
            const u64 g = gen;
            if (++count == n) {
                count = 0;
                gen++;
                cv.notify_all();
            } else {
                cv.wait(lk, [&] { return gen != g; });
            }
        }
    };
    auto owner_of = [threads](u32 h) -> int { return (int)(((u64)h * (u64)threads) >> 25); };
    std::vector<std::vector<u32>> bins((size_t)threads * (size_t)threads * 3u);
    auto bin_at = [threads, &bins](int src, int dst, int k) -> std::vector<u32> & {
        return bins[((size_t)src * (size_t)threads + (size_t)dst) * 3u + (size_t)k];
    };

    // The trial set is defined by N_STREAMS fixed random streams (one per historical worker
    // thread), so it does not depend on the thread count. splitmix64 advances its state by a
    // constant per draw and every trial of a split uses the same number of draws, so any thread
    // can position itself at any trial of any stream in O(1) and the work is divided evenly
    // among however many threads there are.
    struct Cursor {
        u64 g, s_end, rng;
        int s;
        int t_split;
        u64 seed;
        u64 trials;
        u64 draws;
        u64 stream_seed(int st) const {
            return seed ^ ((u64)t_split * GAMMA) ^ ((u64)(st + 1) * 0xbf58476d1ce4e5b9ULL);
        }
        u64 lo(int st) const { return (trials * (u64)st) / (u64)N_STREAMS; }
        void seek(u64 g0) {
            g = g0;
            s = (int)std::min<u64>((u64)(N_STREAMS - 1), (g0 * (u64)N_STREAMS) / trials);
            while (s > 0 && g0 < lo(s)) s--;
            while (s + 1 < N_STREAMS && g0 >= lo(s + 1)) s++;
            s_end = lo(s + 1);
            rng = stream_seed(s) + (g0 - lo(s)) * draws * GAMMA;
        }
        Vec4 next() {
            if (g == s_end) {
                s++;
                s_end = lo(s + 1);
                rng = stream_seed(s);
            }
            g++;
            return sim_r4_trial(rng, t_split);
        }
    };
    auto make_cursor = [&](int t_split, u64 g0) {
        Cursor c;
        c.t_split = t_split;
        c.seed = seed;
        c.trials = trials;
        c.draws = (u64)(66 - t_split);   /* 2 state draws + one message word per step */
        c.seek(g0);
        return c;
    };

    for (int t_split = t_min; t_split <= t_max; t_split++) {
        double ts0 = now_sec();
        const double max_local_cost = max_cost - (double)(t_split - 48);
        if (max_local_cost < 0.0) continue;

        // Minimum possible count to meet max_cost at this t_split:
        const double req_cnt = (double)trials * std::pow(2.0, -max_local_cost);
        const u64 eff_min_cnt = std::max(min_count, (u64)std::ceil(req_cnt));
        if (eff_min_cnt > trials) continue;

        const uint8_t cms_cap = (uint8_t)std::min<u64>(eff_min_cnt, 250ULL);
        const bool use_cms = (cms_cap >= 2u);

        if (use_cms) {
            std::vector<std::thread> clr_pool;
            clr_pool.reserve((size_t)threads);
            for (int tid = 0; tid < threads; tid++) {
                clr_pool.emplace_back([&, tid]() {
                    size_t s = ((size_t)CMS_SIZE * (size_t)tid) / (size_t)threads;
                    size_t e = ((size_t)CMS_SIZE * (size_t)(tid + 1)) / (size_t)threads;
                    std::memset(cms1.get() + s, 0, e - s);
                    std::memset(cms2.get() + s, 0, e - s);
                    std::memset(cms3.get() + s, 0, e - s);
                });
            }
            for (auto &th : clr_pool) th.join();

            // Pass 1: build upper-bound frequency sketch (zero false negatives). Each thread
            // walks its share of the trial streams in order; the increments are exchanged in
            // batches as described above.
            const u64 n_max = (trials + (u64)threads - 1u) / (u64)threads;
            const u64 n_batches = (n_max + BATCH - 1u) / BATCH;
            Barrier barrier(threads);
            std::vector<std::thread> pass1;
            pass1.reserve((size_t)threads);
            for (int tid = 0; tid < threads; tid++) {
                pass1.emplace_back([&, tid]() {
                    const u64 start = (trials * (u64)tid) / (u64)threads;
                    const u64 end   = (trials * (u64)(tid + 1)) / (u64)threads;
                    Cursor cur = make_cursor(t_split, start);
                    const u64 n = end - start;
                    auto sim_range = [&](auto tag, u64 b0, u64 b1) {
                        constexpr int TS = decltype(tag)::value;
                        Vec4 batch_dv[CAT_SIMD_W];
                        u64 it = b0;
                        if constexpr (TS >= 57 && TS <= 63 && CAT_SIMD_W > 1u) {
                            for (; it + CAT_SIMD_W <= b1; it += CAT_SIMD_W) {
                                cursor_next_batch_fixed<TS>(cur, batch_dv);
                                for (u32 ln = 0u; ln < CAT_SIMD_W; ln++) {
                                    u32 h[3];
                                    vec4_cms_hashes(batch_dv[ln], CMS_MASK, h[0], h[1], h[2]);
                                    for (int k = 0; k < 3; k++) bin_at(tid, owner_of(h[k]), k).push_back(h[k]);
                                }
                            }
                        }
                        for (; it < b1; it++) {
                            Vec4 dv = cur.next();
                            u32 h[3];
                            vec4_cms_hashes(dv, CMS_MASK, h[0], h[1], h[2]);
                            for (int k = 0; k < 3; k++) bin_at(tid, owner_of(h[k]), k).push_back(h[k]);
                        }
                    };
                    for (u64 b = 0; b < n_batches; b++) {
                        const u64 b0 = std::min(n, b * BATCH), b1 = std::min(n, b0 + BATCH);
                        switch (t_split) {
                            case 57: sim_range(std::integral_constant<int, 57>{}, b0, b1); break;
                            case 58: sim_range(std::integral_constant<int, 58>{}, b0, b1); break;
                            case 59: sim_range(std::integral_constant<int, 59>{}, b0, b1); break;
                            case 60: sim_range(std::integral_constant<int, 60>{}, b0, b1); break;
                            default: sim_range(std::integral_constant<int,  0>{}, b0, b1); break;
                        }
                        barrier.wait();
                        for (int src = 0; src < threads; src++) {
                            for (int k = 0; k < 3; k++) {
                                const std::vector<u32> &bin = bin_at(src, tid, k);
                                uint8_t *const tbl = cms[k];
                                const u32 *hp = bin.data();
                                const size_t m = bin.size();
                                for (size_t i = 0; i < m; i++) {
                                    if (i + 16 < m) __builtin_prefetch(tbl + hp[i + 16], 1, 0);
                                    uint8_t &c = tbl[hp[i]];
                                    if (c < cms_cap) c++;
                                }
                            }
                        }
                        barrier.wait();
                        for (int dst = 0; dst < threads; dst++)
                            for (int k = 0; k < 3; k++) bin_at(tid, dst, k).clear();
                    }
                });
            }
            for (auto &th : pass1) th.join();
        }

        // Pass 2: replay the deterministic streams and count only sketch survivors exactly.
        std::vector<CountMap> tmaps((size_t)threads);
        std::vector<std::thread> pool;
        pool.reserve((size_t)threads);
        for (int tid = 0; tid < threads; tid++) {
            pool.emplace_back([&, tid]() {
                const u64 start = (trials * (u64)tid) / (u64)threads;
                const u64 end   = (trials * (u64)(tid + 1)) / (u64)threads;
                Cursor cur = make_cursor(t_split, start);
                CountMap &cm = tmaps[(size_t)tid];
                const u64 n = end - start;
                if (!use_cms) {
                    for (u64 it = 0; it < n; it++) cm.add(cur.next(), 1u);
                    return;
                }
                struct Pre { Vec4 dv; u32 h1, h2, h3; };
                auto run_pass2 = [&](auto tag) {
                    constexpr int TS = decltype(tag)::value;
                    Pre ring[PF_AHEAD];
                    Vec4 batch_dv[CAT_SIMD_W];
                    u32 batch_pos = CAT_SIMD_W;
                    auto draw_one = [&]() -> Vec4 {
                        if constexpr (TS >= 57 && TS <= 63 && CAT_SIMD_W > 1u) {
                            if (batch_pos >= CAT_SIMD_W) {
                                if (cur.g + CAT_SIMD_W <= end) {
                                    cursor_next_batch_fixed<TS>(cur, batch_dv);
                                    batch_pos = 0u;
                                    return batch_dv[batch_pos++];
                                }
                            } else {
                                return batch_dv[batch_pos++];
                            }
                        }
                        return cur.next();
                    };
                    auto gen = [&](u64 slot) {
                        Pre &pr = ring[slot & (PF_AHEAD - 1u)];
                        pr.dv = draw_one();
                        vec4_cms_hashes(pr.dv, CMS_MASK, pr.h1, pr.h2, pr.h3);
                        __builtin_prefetch(&cms1[pr.h1], 0, 0);
                        __builtin_prefetch(&cms2[pr.h2], 0, 0);
                        __builtin_prefetch(&cms3[pr.h3], 0, 0);
                    };
                    const u64 lead = std::min<u64>(n, PF_AHEAD);
                    for (u64 it = 0; it < lead; it++) gen(it);
                    for (u64 it = 0; it < n; it++) {
                        const Pre pr = ring[it & (PF_AHEAD - 1u)];
                        if (it + PF_AHEAD < n) gen(it + PF_AHEAD);
                        if (cms1[pr.h1] < cms_cap || cms2[pr.h2] < cms_cap || cms3[pr.h3] < cms_cap) continue;
                        cm.add(pr.dv, 1u);
                    }
                };
                switch (t_split) {
                    case 57: run_pass2(std::integral_constant<int, 57>{}); break;
                    case 58: run_pass2(std::integral_constant<int, 58>{}); break;
                    case 59: run_pass2(std::integral_constant<int, 59>{}); break;
                    case 60: run_pass2(std::integral_constant<int, 60>{}); break;
                    default: run_pass2(std::integral_constant<int,  0>{}); break;
                }
            });
        }
        for (auto &th : pool) th.join();

        CountMap merged(1u << 19);
        for (int tid = 0; tid < threads; tid++) {
            for (const auto &s : tmaps[(size_t)tid].slots) {
                if (s.cnt) merged.add(s.key, s.cnt);
            }
            tmaps[(size_t)tid].slots.clear();
            tmaps[(size_t)tid].slots.shrink_to_fit();
        }

        size_t kept_t = 0;
        for (const auto &s : merged.slots) {
            if (s.cnt < eff_min_cnt) continue;
            double cost = (double)(t_split - 48) + std::log2((double)trials / (double)s.cnt);
            if (cost > max_cost) continue;
            kept_t++;
            auto it = best.find(s.key);
            if (it == best.end() || cost < it->second.cost) {
                best[s.key] = Row{cost, (u64)s.cnt, t_split, s.key};
            }
        }
        std::fprintf(stderr, "[t_split=%d] trials=%llu exact_keys=%zu kept=%zu best_total=%zu (%.2fs)\n",
                     t_split, (unsigned long long)trials, merged.used,
                     kept_t, best.size(), now_sec() - ts0);
        total_rows_emitted += kept_t;
    }

    std::vector<Row> rows;
    rows.reserve(best.size());
    for (const auto &kv : best) rows.push_back(kv.second);
    // Canonical order (cost, split, vector): the file is the same for any thread count.
    std::sort(rows.begin(), rows.end(), [](const Row &x, const Row &y) {
        if (x.cost != y.cost) return x.cost < y.cost;
        if (x.t_split != y.t_split) return x.t_split < y.t_split;
        if (x.v.a != y.v.a) return x.v.a < y.v.a;
        if (x.v.b != y.v.b) return x.v.b < y.v.b;
        if (x.v.c != y.v.c) return x.v.c < y.v.c;
        return x.v.d < y.v.d;
    });

    FILE *fp = std::fopen(out_path.c_str(), "w");
    if (!fp) {
        std::perror(out_path.c_str());
        return 1;
    }
    for (const auto &r : rows) {
        std::fprintf(fp, "%.4f %llu %d %08x %08x %08x %08x\n",
                     r.cost, (unsigned long long)r.count, r.t_split,
                     r.v.a, r.v.b, r.v.c, r.v.d);
    }
    std::fclose(fp);
    std::fprintf(stderr, "[done] wrote %zu unique vectors (total kept=%llu) to %s in %.2fs\n",
                 rows.size(), (unsigned long long)total_rows_emitted, out_path.c_str(), now_sec() - t0);
    return 0;
}
