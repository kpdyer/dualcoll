/*
 * eval_cleanup.cpp - Rank and refine multi-block MD5 difference decompositions.
 *
 * Scores candidate rerandomization blocks R using the precomputed A -> D -> C -> B
 * Dijkstra tables and refines the winning target multiset W = (v_1, ..., v_m) by
 * greedily splitting high-cost outlier vectors v_i into pairs of lower-cost
 * catalog vectors u + w = v_i (mod 2^32) whenever total expected step-48 work
 * plus one extra Round-1 SAT connection decreases.
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <functional>
#include <map>
#include <mutex>
#include <queue>
#include <random>
#include <signal.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "md5_common.h"

struct VecRec { uint32_t v[4]; double c, wk; };
struct DiffRec { uint32_t dw, op_off, op_len; double wk, max_c; };

struct U32HashMap {
    std::vector<uint32_t> keys;
    std::vector<int32_t> vals;
    uint32_t mask = 0;

    static inline uint32_t mix(uint32_t k) { return (k ^ (k >> 16)) * 0x7FEB352Du; }
    void init(size_t n) {
        size_t cap = 16;
        while (cap < n * 2 + 16) cap <<= 1;
        keys.assign(cap, 0u);
        vals.assign(cap, -1);
        mask = (uint32_t)(cap - 1);
    }
    void insert(uint32_t k, int32_t v) {
        uint32_t pos = mix(k) & mask;
        while (vals[pos] != -1) {
            if (keys[pos] == k) { vals[pos] = v; return; }
            pos = (pos + 1u) & mask;
        }
        keys[pos] = k; vals[pos] = v;
    }
    inline int32_t get(uint32_t k) const {
        uint32_t pos = mix(k) & mask;
        while (vals[pos] != -1) {
            if (keys[pos] == k) return vals[pos];
            pos = (pos + 1u) & mask;
        }
        return -1;
    }
};

struct Bloom2M {
    static constexpr uint32_t NBITS = 1u << 21; // 2,097,152 bits = 256 KiB (L2-resident)
    static constexpr uint32_t MASK  = NBITS - 1u;
    std::vector<uint64_t> bits;
    void clear() { bits.assign(NBITS >> 6, 0ULL); }
    static inline uint32_t h1(uint32_t k) {
        uint32_t x = (k ^ (k >> 16)) * 0x7FEB352Du;
        return (x ^ (x >> 15)) & MASK;
    }
    static inline uint32_t h2(uint32_t k) {
        uint32_t x = ((k ^ 0x9E3779B9u) ^ (k >> 13)) * 0x846CA68Bu;
        return (x ^ (x >> 16)) & MASK;
    }
    inline void add(uint32_t k) {
        uint32_t a = h1(k), b = h2(k);
        bits[a >> 6] |= (1ULL << (a & 63u));
        bits[b >> 6] |= (1ULL << (b & 63u));
    }
    inline bool test(uint32_t k) const {
        uint32_t a = h1(k);
        if (!((bits[a >> 6] >> (a & 63u)) & 1ULL)) return false;
        uint32_t b = h2(k);
        return ((bits[b >> 6] >> (b & 63u)) & 1ULL) != 0ULL;
    }
};

struct C4Rec {
    uint32_t dw;
    uint32_t idx1, idx2;
    uint32_t op_len;
    double wk, max_c;
};

template <typename Val>
struct U64FlatMap {
    struct Slot { uint64_t key; uint8_t used; Val val; };
    std::vector<Slot> tab;
    size_t mask = 0;
    void init(size_t expected) {
        size_t cap = 64;
        while (cap < expected * 2 + 16) cap <<= 1;
        tab.assign(cap, Slot{0ULL, 0, Val{}});
        mask = cap - 1;
    }
    inline const Val *find(uint64_t k) const {
        if (tab.empty()) return nullptr;
        size_t i = (size_t)mix64(k) & mask;
        while (tab[i].used) {
            if (tab[i].key == k) return &tab[i].val;
            i = (i + 1) & mask;
        }
        return nullptr;
    }
    inline Val *find_mut(uint64_t k) {
        if (tab.empty()) return nullptr;
        size_t i = (size_t)mix64(k) & mask;
        while (tab[i].used) {
            if (tab[i].key == k) return &tab[i].val;
            i = (i + 1) & mask;
        }
        return nullptr;
    }
    inline void insert_or_assign(uint64_t k, const Val &v) {
        size_t i = (size_t)mix64(k) & mask;
        while (tab[i].used) {
            if (tab[i].key == k) { tab[i].val = v; return; }
            i = (i + 1) & mask;
        }
        tab[i].key = k;
        tab[i].used = 1;
        tab[i].val = v;
    }
};

struct U32KeyHash {
    size_t operator()(uint32_t k) const noexcept {
        k = (k ^ (k >> 16)) * 0x7FEB352Du;
        k = (k ^ (k >> 15)) * 0x846CA68Bu;
        return (size_t)(k ^ (k >> 16));
    }
};
struct U64KeyHash { size_t operator()(uint64_t k) const noexcept { return (size_t)mix64(k); } };

struct AdcKey {
    uint32_t v0, v3, v2;
    bool operator==(const AdcKey &o) const { return v0 == o.v0 && v3 == o.v3 && v2 == o.v2; }
};
struct AdcKeyHash {
    size_t operator()(const AdcKey &k) const noexcept {
        uint64_t h = ((uint64_t)k.v0 << 32) ^ (uint64_t)k.v3;
        h ^= ((uint64_t)k.v2 * 0x9e3779b97f4a7c15ULL);
        return (size_t)mix64(h);
    }
};

struct SignedVecRec {
    uint32_t w[4];
    uint32_t vid;
    int32_t sgn;
    double c;
    double wk;
};

struct Vec4Map {
    struct Slot { uint32_t w[4]; int32_t idx; };
    std::vector<Slot> slots;
    std::vector<SignedVecRec> entries;
    uint32_t mask = 0;

    static inline uint32_t hash4(const uint32_t w[4]) {
        uint64_t h1 = ((uint64_t)w[0] << 32) | (uint64_t)w[1];
        uint64_t h2 = ((uint64_t)w[2] << 32) | (uint64_t)w[3];
        return (uint32_t)mix64(h1 ^ mix64(h2 + 0x9e3779b97f4a7c15ULL));
    }

    void build(const std::vector<VecRec> &vecs) {
        size_t cap = 16;
        while (cap < vecs.size() * 4 + 32) cap <<= 1;
        slots.assign(cap, Slot{{0, 0, 0, 0}, -1});
        mask = (uint32_t)(cap - 1);
        entries.clear();
        entries.reserve(vecs.size() * 2);

        auto add_one = [&](const uint32_t w[4], uint32_t vid, int32_t sgn, double c, double wk) {
            uint32_t pos = hash4(w) & mask;
            while (slots[pos].idx != -1) {
                const auto &sw = slots[pos].w;
                if (sw[0] == w[0] && sw[1] == w[1] && sw[2] == w[2] && sw[3] == w[3]) {
                    SignedVecRec &cur = entries[slots[pos].idx];
                    if (c < cur.c) { cur.vid = vid; cur.sgn = sgn; cur.c = c; cur.wk = wk; }
                    return;
                }
                pos = (pos + 1u) & mask;
            }
            int32_t idx = (int32_t)entries.size();
            entries.push_back({{w[0], w[1], w[2], w[3]}, vid, sgn, c, wk});
            slots[pos] = {{w[0], w[1], w[2], w[3]}, idx};
        };

        for (uint32_t vid = 0; vid < vecs.size(); vid++) {
            const VecRec &vr = vecs[vid];
            add_one(vr.v, vid, 1, vr.c, vr.wk);
            uint32_t nv[4] = {0u - vr.v[0], 0u - vr.v[1], 0u - vr.v[2], 0u - vr.v[3]};
            add_one(nv, vid, -1, vr.c, vr.wk);
        }
    }

    inline int32_t find(const uint32_t w[4]) const {
        uint32_t pos = hash4(w) & mask;
        while (slots[pos].idx != -1) {
            const auto &sw = slots[pos].w;
            if (sw[0] == w[0] && sw[1] == w[1] && sw[2] == w[2] && sw[3] == w[3]) return slots[pos].idx;
            pos = (pos + 1u) & mask;
        }
        return -1;
    }
};

template <typename Val>
struct FastU32Map {
    struct Slot { uint32_t key; uint32_t gen; Val val; };
    std::vector<Slot> tab;
    uint32_t mask = 0;
    uint32_t cur_gen = 1;

    void init(size_t cap_pow2) {
        tab.assign(cap_pow2, Slot{0u, 0u, Val{}});
        mask = (uint32_t)(cap_pow2 - 1);
        cur_gen = 1;
    }
    void clear_fast() {
        cur_gen++;
        if (cur_gen == 0u) {
            for (auto &s : tab) s.gen = 0u;
            cur_gen = 1;
        }
    }
    void ensure_capacity(size_t need) {
        if (tab.size() >= need * 2 + 16) return;
        size_t cap = tab.empty() ? 256 : tab.size();
        while (cap < need * 2 + 16) cap <<= 1;
        init(cap);
    }
    inline Val *find(uint32_t k) {
        uint32_t pos = ((k ^ (k >> 16)) * 0x7FEB352Du) & mask;
        while (tab[pos].gen == cur_gen) {
            if (tab[pos].key == k) return &tab[pos].val;
            pos = (pos + 1u) & mask;
        }
        return nullptr;
    }
    inline Val &insert_or_get(uint32_t k, bool &inserted) {
        uint32_t pos = ((k ^ (k >> 16)) * 0x7FEB352Du) & mask;
        while (tab[pos].gen == cur_gen) {
            if (tab[pos].key == k) { inserted = false; return tab[pos].val; }
            pos = (pos + 1u) & mask;
        }
        tab[pos].key = k;
        tab[pos].gen = cur_gen;
        inserted = true;
        return tab[pos].val;
    }
};

struct WnafFast {
    std::vector<std::pair<int, uint32_t>> masks;
    std::vector<std::pair<uint32_t, double>> pen_bits;
    void build(const int32_t tz_blks[32], const DiskSlice tz_lists[32],
               const std::vector<DiffRec> &tz_entries, double max_c_soft, double md5_rate) {
        std::map<int, uint32_t> extra;
        for (int b = 0; b < 32; b++) {
            int d = tz_blks[b] - 2;
            if (d != 0) extra[d] |= (1u << b);
        }
        masks.clear();
        for (auto &kv : extra) masks.push_back(kv);
        pen_bits.clear();
        for (int b = 0; b < 32; b++) {
            DiskSlice sl = tz_lists[b];
            if (sl.len == 0) continue;
            double mc = 1e9;
            for (uint32_t j = 0; j < sl.len; j++) {
                double ec = tz_entries[sl.off + j].max_c;
                if (ec < mc) mc = ec;
            }
            if (mc > max_c_soft) {
                double pen = 0.6 * std::exp2(mc) / md5_rate + 0.8 * (mc - max_c_soft);
                pen_bits.push_back({1u << b, pen});
            }
        }
    }
    inline int eval(uint32_t x) const {
        uint32_t m = (x + (x >> 1)) ^ (x >> 1);
        int est = __builtin_popcount(m) * 2;
        for (auto &dm : masks) est += __builtin_popcount(m & dm.second) * dm.first;
        return est;
    }
    inline double eval_pen(uint32_t x) const {
        uint32_t m = (x + (x >> 1)) ^ (x >> 1);
        double pen = 0.0;
        for (const auto &bp : pen_bits) {
            if (m & bp.first) pen += bp.second;
        }
        return pen;
    }
};

class ThreadPool {
public:
    explicit ThreadPool(int n_threads) {
        if (n_threads < 1) n_threads = 1;
        n_workers_ = n_threads;
        if (n_threads <= 1) return;
        workers_.reserve((size_t)n_threads);
        for (int i = 0; i < n_threads; i++) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }
    ~ThreadPool() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto &t : workers_) t.join();
    }
    int size() const { return n_workers_; }

    void parallel_for(size_t count, const std::function<void(size_t)> &fn) {
        if (count == 0) return;
        if (workers_.empty() || count == 1) {
            for (size_t i = 0; i < count; i++) fn(i);
            return;
        }
        std::atomic<size_t> next_idx{0};
        size_t done_workers = 0;
        std::mutex done_mu;
        std::condition_variable done_cv;
        size_t launch = std::min<size_t>((size_t)n_workers_, count);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t w = 0; w < launch; w++) {
                tasks_.push([&]() {
                    while (true) {
                        size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= count) break;
                        fn(i);
                    }
                    std::lock_guard<std::mutex> dlk(done_mu);
                    if (++done_workers == launch) done_cv.notify_one();
                });
            }
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> dlk(done_mu);
        done_cv.wait(dlk, [&]() { return done_workers == launch; });
    }

private:
    void worker_loop() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || !tasks_.empty(); });
                if (stop_ && tasks_.empty()) return;
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            task();
        }
    }

    int n_workers_ = 1;
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
};

struct RawHit {
    uint32_t m[16];
    int32_t ai, di;
};

struct EvalTables {
    double load_s = 0.0;
    double pen_w = 0.0;
    mutable std::atomic<uint64_t> md5_compress_calls{0};

    static inline double cc_md5_est(double swk, double max_c, double gr) {
        double mwk = (max_c > 0.0) ? std::exp2(max_c) : 0.0;
        double rem = (swk > mwk) ? (swk - mwk) : 0.0;
        return (1.025 * mwk + 0.325 * rem) / gr;
    }

    std::vector<VecRec> vecs;
    std::vector<DiskOp> ops_pool;
    std::vector<DiskOp> a_base_ops;
    std::vector<DiskNode> a_nodes;
    std::vector<DiskSlice> d_base_pairs;
    std::vector<DiffRec> c_diffs, c_tz_entries, b_diffs, b_tz_entries;
    DiskSlice c_tz_lists[32], b_tz_lists[32];
    int32_t c_tz_min[32], b_tz_min[32];
    WnafFast wnaf_c, wnaf_b;
    U32HashMap c_map, b_map;
    std::vector<C4Rec> c4_diffs;
    U32HashMap c4_map;
    Bloom2M c1_bloom, c4_bloom, b1_bloom;

    std::unordered_map<uint64_t, DiskSlice, U64KeyHash> by_ad;
    std::vector<uint32_t> by_ad_items;
    std::unordered_map<AdcKey, DiskSlice, AdcKeyHash> by_adc;
    std::vector<uint32_t> by_adc_items;
    std::unordered_map<uint32_t, DiskSlice, U32KeyHash> d2_by_d;
    std::vector<DiffRec> d2_items;

    // mmap-backed d_nodes_default.bin
    void *d_mmap = nullptr;
    size_t d_nodes_bytes = 0;
    const int32_t *d_arr = nullptr;
    int32_t n_d_nodes = 0;

    Vec4Map v4map;
    struct AdBucket {
        uint32_t v0, v3;
        std::vector<int32_t> entry_ids;
    };
    std::vector<AdBucket> ad_buckets;
    std::unordered_map<uint64_t, std::vector<uint32_t>, U64KeyHash> ad_sum_pairs;

    // Fast (A, D)-space exact compression tables (built from vecs at load time in ~2 ms)
    struct Ad1Rec { DiskOp op; double c, wk; };
    struct Ad2Rec { DiskOp o1, o2; double max_c, wk; };
    U64FlatMap<Ad1Rec> ad1_map;
    U64FlatMap<Ad2Rec> ad2_map;
    // Fast (A, D, C)-space compression map for Stage C -> Stage B boundary
    std::unordered_map<AdcKey, Ad1Rec, AdcKeyHash> adc1_map;
    struct D2Split { uint32_t dd_a, dd_b; double max_c, wk; };
    std::unordered_map<uint32_t, D2Split, U32KeyHash> d2_split_map;

    ~EvalTables() {
        if (d_mmap && d_mmap != MAP_FAILED) {
            munmap(d_mmap, d_nodes_bytes);
            d_mmap = nullptr;
        }
    }

    static void must_read(FILE *f, void *buf, size_t nbytes, const char *what) {
        if (nbytes == 0) return;
        if (fread(buf, 1, nbytes, f) != nbytes) {
            fprintf(stderr, "FATAL: short read for %s (%zu B)\n", what, nbytes);
            exit(2);
        }
    }

    bool load(const char *tab_path, const char *dnodes_path, double max_c_soft,
              double bridge_s, double md5_rate) {
        double t0 = now_sec();
        FILE *f = fopen(tab_path, "rb");
        if (!f) { perror(tab_path); return false; }
        uint32_t hdr[17];
        must_read(f, hdr, sizeof(hdr), "hdr");
        if (hdr[0] != MAGIC_ELV6 || hdr[1] != 1u) {
            fprintf(stderr, "FATAL: bad magic/version %08x/%u\n", hdr[0], hdr[1]);
            fclose(f);
            return false;
        }
        uint32_t n_vecs = hdr[2], n_ops = hdr[3], n_abase = hdr[4], n_anodes = hdr[5],
                 n_dpairs = hdr[6], n_cdiffs = hdr[7], n_ctz = hdr[8], n_bdiffs = hdr[9],
                 n_btz = hdr[10], n_adk = hdr[11], n_adi = hdr[12], n_adck = hdr[13],
                 n_adci = hdr[14], n_d2k = hdr[15], n_d2i = hdr[16];

        must_read(f, c_tz_min, sizeof(c_tz_min), "c_tz_min");
        must_read(f, b_tz_min, sizeof(b_tz_min), "b_tz_min");
        must_read(f, c_tz_lists, sizeof(c_tz_lists), "c_tz_lists");
        must_read(f, b_tz_lists, sizeof(b_tz_lists), "b_tz_lists");

        std::vector<DiskVec> dvecs(n_vecs);
        must_read(f, dvecs.data(), n_vecs * sizeof(DiskVec), "vecs");
        vecs.resize(n_vecs);
        for (uint32_t i = 0; i < n_vecs; i++) {
            for (int p = 0; p < 4; p++) vecs[i].v[p] = dvecs[i].v[p];
            vecs[i].c = dvecs[i].c;
            vecs[i].wk = std::exp2(dvecs[i].c);
        }

        ops_pool.resize(n_ops);
        must_read(f, ops_pool.data(), n_ops * sizeof(DiskOp), "ops_pool");
        a_base_ops.resize(n_abase);
        must_read(f, a_base_ops.data(), n_abase * sizeof(DiskOp), "a_base_ops");
        a_nodes.resize(n_anodes);
        must_read(f, a_nodes.data(), n_anodes * sizeof(DiskNode), "a_nodes");
        d_base_pairs.resize(n_dpairs);
        must_read(f, d_base_pairs.data(), n_dpairs * sizeof(DiskSlice), "d_base_pairs");

        auto read_diffs = [&](uint32_t n, std::vector<DiffRec> &dst, const char *tag) {
            std::vector<DiskDiff> tmp(n);
            must_read(f, tmp.data(), n * sizeof(DiskDiff), tag);
            dst.resize(n);
            for (uint32_t i = 0; i < n; i++) {
                dst[i].dw = tmp[i].dw;
                dst[i].wk = tmp[i].wk;
                dst[i].op_off = tmp[i].op_off;
                dst[i].op_len = tmp[i].op_len;
                double mc = 0.0;
                for (uint32_t q = 0; q < tmp[i].op_len; q++) {
                    double vc = vecs[ops_pool[tmp[i].op_off + q].vid].c;
                    if (vc > mc) mc = vc;
                }
                dst[i].max_c = mc;
            }
        };
        read_diffs(n_cdiffs, c_diffs, "c_diffs");
        read_diffs(n_ctz, c_tz_entries, "c_tz");
        read_diffs(n_bdiffs, b_diffs, "b_diffs");
        read_diffs(n_btz, b_tz_entries, "b_tz");

        std::vector<DiskAdKey> adk(n_adk);
        must_read(f, adk.data(), n_adk * sizeof(DiskAdKey), "adk");
        by_ad_items.resize(n_adi);
        must_read(f, by_ad_items.data(), n_adi * sizeof(uint32_t), "adi");

        std::vector<DiskAdcKey> adck(n_adck);
        must_read(f, adck.data(), n_adck * sizeof(DiskAdcKey), "adck");
        by_adc_items.resize(n_adci);
        must_read(f, by_adc_items.data(), n_adci * sizeof(uint32_t), "adci");

        std::vector<DiskD2Key> d2k(n_d2k);
        must_read(f, d2k.data(), n_d2k * sizeof(DiskD2Key), "d2k");
        read_diffs(n_d2i, d2_items, "d2i");
        fclose(f);

        c_map.init(n_cdiffs);
        for (uint32_t i = 0; i < n_cdiffs; i++) c_map.insert(c_diffs[i].dw, (int32_t)i);
        b_map.init(n_bdiffs);
        for (uint32_t i = 0; i < n_bdiffs; i++) b_map.insert(b_diffs[i].dw, (int32_t)i);

        by_ad.reserve(n_adk * 2 + 16);
        for (auto &k : adk) by_ad[((uint64_t)k.v0 << 32) | (uint64_t)k.v3] = {k.off, k.len};
        by_adc.reserve(n_adck * 2 + 16);
        for (auto &k : adck) by_adc[AdcKey{k.v0, k.v3, k.v2}] = {k.off, k.len};
        d2_by_d.reserve(n_d2k * 2 + 16);
        for (auto &k : d2k) d2_by_d[k.dd] = {k.off, k.len};

        wnaf_c.build(c_tz_min, c_tz_lists, c_tz_entries, max_c_soft, md5_rate);
        wnaf_b.build(b_tz_min, b_tz_lists, b_tz_entries, max_c_soft, md5_rate);

        v4map.build(vecs);
        std::unordered_map<uint64_t, uint32_t, U64KeyHash> b_idx_map;
        b_idx_map.reserve(512);
        ad_buckets.clear();
        for (int32_t ei = 0; ei < (int32_t)v4map.entries.size(); ei++) {
            const auto &e = v4map.entries[ei];
            uint64_t adk64 = ((uint64_t)e.w[0] << 32) | (uint64_t)e.w[3];
            auto it = b_idx_map.find(adk64);
            uint32_t bi;
            if (it == b_idx_map.end()) {
                bi = (uint32_t)ad_buckets.size();
                b_idx_map.emplace(adk64, bi);
                ad_buckets.push_back({e.w[0], e.w[3], {}});
            } else {
                bi = it->second;
            }
            ad_buckets[bi].entry_ids.push_back(ei);
        }
        for (auto &b : ad_buckets) {
            std::sort(b.entry_ids.begin(), b.entry_ids.end(), [&](int32_t a, int32_t c) {
                return v4map.entries[a].c < v4map.entries[c].c;
            });
        }
        ad_sum_pairs.reserve(16384);
        const size_t nb = ad_buckets.size();
        for (size_t i = 0; i < nb; i++) {
            for (size_t j = i; j < nb; j++) {
                uint32_t s0 = ad_buckets[i].v0 + ad_buckets[j].v0;
                uint32_t s3 = ad_buckets[i].v3 + ad_buckets[j].v3;
                uint64_t sk = ((uint64_t)s0 << 32) | (uint64_t)s3;
                uint32_t sb = (ad_buckets[i].entry_ids.size() <= ad_buckets[j].entry_ids.size()) ? (uint32_t)i : (uint32_t)j;
                ad_sum_pairs[sk].push_back(sb);
            }
        }
        for (auto &kv : ad_sum_pairs) {
            std::sort(kv.second.begin(), kv.second.end(), [&](uint32_t a, uint32_t b) {
                return ad_buckets[a].entry_ids.size() < ad_buckets[b].entry_ids.size();
            });
        }

        // Build L2-resident Bloom filters for c_map and b_map + 4-block Stage-C lookup table c4_map!
        c1_bloom.clear();
        for (const auto &d : c_diffs) c1_bloom.add(d.dw);
        b1_bloom.clear();
        for (const auto &d : b_diffs) b1_bloom.add(d.dw);
        {
            std::vector<uint32_t> c_sel;
            c_sel.reserve(1024);
            for (uint32_t i = 0; i < (uint32_t)c_diffs.size(); i++) {
                if (c_diffs[i].op_len <= 2u && c_diffs[i].max_c <= 30.55) c_sel.push_back(i);
            }
            std::sort(c_sel.begin(), c_sel.end(), [&](uint32_t a, uint32_t b) {
                if (std::abs(c_diffs[a].max_c - c_diffs[b].max_c) > 1e-6) return c_diffs[a].max_c < c_diffs[b].max_c;
                return c_diffs[a].wk < c_diffs[b].wk;
            });
            if (c_sel.size() > 900) c_sel.resize(900);
            struct C4Tmp { uint32_t dw, i1, i2, len; double wk, mc, key; };
            std::vector<C4Tmp> raw4;
            raw4.reserve(c_sel.size() * (c_sel.size() + 1) / 2);
            for (size_t a = 0; a < c_sel.size(); a++) {
                const DiffRec &da = c_diffs[c_sel[a]];
                for (size_t b = a; b < c_sel.size(); b++) {
                    const DiffRec &db = c_diffs[c_sel[b]];
                    uint32_t dw = da.dw + db.dw;
                    if (dw == 0u) continue;
                    double mc = (da.max_c > db.max_c) ? da.max_c : db.max_c;
                    double wk = da.wk + db.wk;
                    uint32_t len = da.op_len + db.op_len;
                    double pen4 = (mc > 29.35) ? 0.65 * (mc - 29.35) : 0.0;
                    double key = bridge_s * (double)len + wk / md5_rate + pen4;
                    raw4.push_back({dw, c_sel[a], c_sel[b], len, wk, mc, key});
                }
            }
            std::sort(raw4.begin(), raw4.end(), [](const C4Tmp &x, const C4Tmp &y) {
                if (x.dw != y.dw) return x.dw < y.dw;
                return x.key < y.key;
            });
            c4_diffs.clear();
            c4_diffs.reserve(raw4.size() / 2 + 64);
            c4_bloom.clear();
            for (size_t i = 0; i < raw4.size(); i++) {
                if (i > 0 && raw4[i].dw == raw4[i - 1].dw) continue;
                c4_diffs.push_back({raw4[i].dw, raw4[i].i1, raw4[i].i2, raw4[i].len, raw4[i].wk, raw4[i].mc});
                c4_bloom.add(raw4[i].dw);
            }
            c4_map.init(c4_diffs.size());
            for (uint32_t i = 0; i < (uint32_t)c4_diffs.size(); i++) {
                c4_map.insert(c4_diffs[i].dw, (int32_t)i);
            }
        }

        // Build exact (A, D) 1-block and 2-block flat compression tables + (A, D, C) 1-block map
        ad1_map.init(1024);
        adc1_map.reserve(4096);
        for (uint32_t vid = 0; vid < vecs.size(); vid++) {
            const VecRec &vr = vecs[vid];
            for (int32_t sgn : {1, -1}) {
                uint32_t a = (sgn > 0) ? vr.v[0] : (0u - vr.v[0]);
                uint32_t d = (sgn > 0) ? vr.v[3] : (0u - vr.v[3]);
                uint32_t c = (sgn > 0) ? vr.v[2] : (0u - vr.v[2]);
                uint64_t ak = ((uint64_t)a << 32) | d;
                Ad1Rec *p1 = ad1_map.find_mut(ak);
                if (!p1) {
                    ad1_map.insert_or_assign(ak, Ad1Rec{{sgn, vid}, vr.c, vr.wk});
                } else if (vr.c < p1->c) {
                    *p1 = Ad1Rec{{sgn, vid}, vr.c, vr.wk};
                }
                AdcKey ck{a, d, c};
                auto itc = adc1_map.find(ck);
                if (itc == adc1_map.end() || vr.c < itc->second.c) {
                    adc1_map[ck] = {{sgn, vid}, vr.c, vr.wk};
                }
            }
        }
        // Build ad2_map from low-cost ad1 entries (<= max(max_c_soft + 0.7, 30.2))
        double ad2_cap = std::max(max_c_soft + 0.7, 30.2);
        std::vector<std::pair<uint64_t, Ad1Rec>> ad1_low;
        for (const auto &sl : ad1_map.tab) {
            if (sl.used && sl.val.c <= ad2_cap) ad1_low.push_back({sl.key, sl.val});
        }
        ad2_map.init(ad1_low.size() * ad1_low.size() / 2 + 64);
        for (size_t i = 0; i < ad1_low.size(); i++) {
            uint32_t a1 = (uint32_t)(ad1_low[i].first >> 32);
            uint32_t d1 = (uint32_t)(ad1_low[i].first & 0xFFFFFFFFu);
            for (size_t j = i; j < ad1_low.size(); j++) {
                uint32_t a2 = (uint32_t)(ad1_low[j].first >> 32);
                uint32_t d2 = (uint32_t)(ad1_low[j].first & 0xFFFFFFFFu);
                uint64_t sk = ((uint64_t)(a1 + a2) << 32) | (uint32_t)(d1 + d2);
                double mc = std::max(ad1_low[i].second.c, ad1_low[j].second.c);
                double wk = ad1_low[i].second.wk + ad1_low[j].second.wk;
                Ad2Rec *p2 = ad2_map.find_mut(sk);
                if (!p2) {
                    ad2_map.insert_or_assign(sk, Ad2Rec{ad1_low[i].second.op, ad1_low[j].second.op, mc, wk});
                } else if (mc < p2->max_c - 1e-6 || (std::abs(mc - p2->max_c) <= 1e-6 && wk < p2->wk)) {
                    *p2 = Ad2Rec{ad1_low[i].second.op, ad1_low[j].second.op, mc, wk};
                }
            }
        }

        // Build d2_split_map: sums of 2 cheap D2 pairs (c <= max(max_c_soft, 29.5)) to split expensive D2 pairs!
        {
            struct CheapD2 { uint32_t dd; double mc, wk; };
            std::vector<CheapD2> cd2;
            double split_cap = std::max(max_c_soft + 0.1, 29.6);
            for (const auto &kv : d2_by_d) {
                double best_mc = 1e9, best_wk = 1e300;
                for (uint32_t q = 0; q < kv.second.len; q++) {
                    const DiffRec &dr = d2_items[kv.second.off + q];
                    if (dr.max_c < best_mc - 1e-6 || (std::abs(dr.max_c - best_mc) <= 1e-6 && dr.wk < best_wk)) {
                        best_mc = dr.max_c; best_wk = dr.wk;
                    }
                }
                if (best_mc <= split_cap) cd2.push_back({kv.first, best_mc, best_wk});
            }
            d2_split_map.reserve(cd2.size() * cd2.size() / 2 + 64);
            for (size_t i = 0; i < cd2.size(); i++) {
                for (size_t j = i; j < cd2.size(); j++) {
                    uint32_t sdd = cd2[i].dd + cd2[j].dd;
                    if (sdd == 0u) continue;
                    double mc = std::max(cd2[i].mc, cd2[j].mc);
                    double wk = cd2[i].wk + cd2[j].wk;
                    auto it = d2_split_map.find(sdd);
                    if (it == d2_split_map.end() || mc < it->second.max_c - 1e-6 ||
                        (std::abs(mc - it->second.max_c) <= 1e-6 && wk < it->second.wk)) {
                        d2_split_map[sdd] = {cd2[i].dd, cd2[j].dd, mc, wk};
                    }
                }
            }
        }

        // mmap d_nodes_default.bin with MAP_PRIVATE + MADV_WILLNEED for sub-0.1s startup
        int dfd = open(dnodes_path, O_RDONLY);
        if (dfd < 0) { perror(dnodes_path); return false; }
        struct stat st{};
        if (fstat(dfd, &st) != 0 || st.st_size < 16 || (st.st_size % 16) != 0) {
            fprintf(stderr, "FATAL: bad d_nodes file size %lld\n", (long long)st.st_size);
            close(dfd);
            return false;
        }
        d_nodes_bytes = (size_t)st.st_size;
        d_mmap = mmap(nullptr, d_nodes_bytes, PROT_READ, MAP_PRIVATE, dfd, 0);
        close(dfd);
        if (d_mmap == MAP_FAILED) { perror("mmap d_nodes"); d_mmap = nullptr; return false; }
        madvise(d_mmap, d_nodes_bytes, MADV_WILLNEED);
#ifdef MADV_HUGEPAGE
        madvise(d_mmap, d_nodes_bytes, MADV_HUGEPAGE);
#endif
        d_arr = static_cast<const int32_t *>(d_mmap);
        n_d_nodes = (int32_t)(d_nodes_bytes / 16);

        load_s = now_sec() - t0;
        return true;
    }

    inline void reconstruct_a(int32_t a_idx, std::vector<DiskOp> &out) const {
        out.clear();
        int32_t cur = a_idx;
        while (cur >= 0) {
            const DiskNode &nd = a_nodes[cur];
            if (nd.bidx >= 0) out.push_back(a_base_ops[nd.bidx]);
            cur = nd.pidx;
        }
        std::reverse(out.begin(), out.end());
    }

    inline void reconstruct_d(int32_t d_idx, std::vector<DiskOp> &out) const {
        out.clear();
        int32_t cur = d_idx;
        while (cur >= 0) {
            int64_t base = (int64_t)cur * 4;
            int32_t pidx = d_arr[base + 3];
            if (pidx >= 0) {
                DiskSlice sl = d_base_pairs[pidx];
                for (uint32_t i = 0; i < sl.len; i++) out.push_back(ops_pool[sl.off + i]);
            }
            cur = d_arr[base + 2];
        }
    }

    // Cancel exact opposite (A, D) pairs and upgrade every remaining op to cheapest vector with same (A, D)
    std::vector<DiskOp> cancel_ad(const std::vector<DiskOp> &ops) const {
        struct Ent { uint32_t a, d; int cnt; DiskOp rep; };
        std::vector<Ent> list;
        list.reserve(ops.size());
        for (const auto &op : ops) {
            const VecRec &vr = vecs[op.vid];
            uint32_t a = (op.sgn > 0) ? vr.v[0] : (0u - vr.v[0]);
            uint32_t d = (op.sgn > 0) ? vr.v[3] : (0u - vr.v[3]);
            uint32_t na = 0u - a, nd = 0u - d;
            bool flip = (na < a) || (na == a && nd < d);
            uint32_t ca = flip ? na : a, cd = flip ? nd : d;
            int delta = flip ? -1 : 1;
            bool found = false;
            for (auto &e : list) {
                if (e.a == ca && e.d == cd) { e.cnt += delta; found = true; break; }
            }
            if (!found) list.push_back({ca, cd, delta, flip ? DiskOp{-op.sgn, op.vid} : op});
        }
        std::vector<DiskOp> out;
        out.reserve(ops.size());
        for (const auto &e : list) {
            if (e.cnt == 0) continue;
            uint32_t a = (e.cnt > 0) ? e.a : (0u - e.a);
            uint32_t d = (e.cnt > 0) ? e.d : (0u - e.d);
            int reps = (e.cnt > 0) ? e.cnt : -e.cnt;
            uint64_t ak = ((uint64_t)a << 32) | d;
            const Ad1Rec *p1 = ad1_map.find(ak);
            DiskOp chosen = p1 ? p1->op
                          : ((e.cnt > 0) ? e.rep : DiskOp{-e.rep.sgn, e.rep.vid});
            for (int r = 0; r < reps; r++) out.push_back(chosen);
        }
        return out;
    }

    // Exact (A, D)-space compressor: 2->0, 3->0, 4->0, 2->1, 3->1, 4->1, 3->2, 4->2, and 2->2 / 1->2 tail drop
    std::vector<DiskOp> compress_ad(const std::vector<DiskOp> &ops_in, double bridge_s,
                                    double md5_rate, double max_c_soft,
                                    bool do_quads = true) const {
        auto ops = cancel_ad(ops_in);
        auto score_ad_list = [&](const std::vector<DiskOp> &v) -> double {
            double swk = 0.0, mc = 0.0;
            for (const auto &o : v) {
                const VecRec &vr = vecs[o.vid];
                swk += vr.wk;
                if (vr.c > mc) mc = vr.c;
            }
            double pen = (mc > max_c_soft) ? pen_w * (mc - max_c_soft) : 0.0;
            return bridge_s * (double)v.size() + cc_md5_est(swk, mc, md5_rate) + pen;
        };

        for (int pass = 0; pass < 10; pass++) {
            size_t n = ops.size();
            if (n == 0) break;
            double cur_sc = score_ad_list(ops);
            std::vector<uint32_t> A(n), D(n);
            std::vector<double> C(n);
            for (size_t i = 0; i < n; i++) {
                const VecRec &vr = vecs[ops[i].vid];
                A[i] = (ops[i].sgn > 0) ? vr.v[0] : (0u - vr.v[0]);
                D[i] = (ops[i].sgn > 0) ? vr.v[3] : (0u - vr.v[3]);
                C[i] = vr.c;
            }
            double best_sc = cur_sc - 1e-6;
            std::vector<DiskOp> best_ops;

            auto try_move = [&](const int *rm, int nrm, const DiskOp *add, int nadd) {
                std::vector<DiskOp> cand;
                cand.reserve(n - nrm + nadd);
                for (size_t x = 0; x < n; x++) {
                    bool skip = false;
                    for (int r = 0; r < nrm; r++) if ((int)x == rm[r]) { skip = true; break; }
                    if (!skip) cand.push_back(ops[x]);
                }
                for (int a = 0; a < nadd; a++) cand.push_back(add[a]);
                double sc = score_ad_list(cand);
                if (sc < best_sc) { best_sc = sc; best_ops.swap(cand); }
            };

            // 1->2 tail drop if an element exceeds max_c_soft
            for (size_t i = 0; i < n; i++) {
                if (C[i] <= max_c_soft) continue;
                uint64_t k = ((uint64_t)A[i] << 32) | D[i];
                const Ad2Rec *p2 = ad2_map.find(k);
                if (p2 && p2->max_c < C[i] - 0.1) {
                    int rm[1] = {(int)i};
                    DiskOp add[2] = {p2->o1, p2->o2};
                    try_move(rm, 1, add, 2);
                }
            }
            // 2->0, 2->1, 2->2, 3->0, 3->1, 3->2, and 4->0/1/2 (for n <= 22)
            for (size_t i = 0; i < n; i++) {
                for (size_t j = i + 1; j < n; j++) {
                    uint32_t s2a = A[i] + A[j], s2d = D[i] + D[j];
                    uint64_t k2 = ((uint64_t)s2a << 32) | s2d;
                    if (k2 == 0ULL) {
                        int rm[2] = {(int)i, (int)j};
                        try_move(rm, 2, nullptr, 0);
                    } else {
                        const Ad1Rec *p1 = ad1_map.find(k2);
                        if (p1) {
                            int rm[2] = {(int)i, (int)j};
                            try_move(rm, 2, &p1->op, 1);
                        }
                        if (std::max(C[i], C[j]) > max_c_soft) {
                            const Ad2Rec *p2 = ad2_map.find(k2);
                            if (p2 && p2->max_c < std::max(C[i], C[j]) - 0.05) {
                                int rm[2] = {(int)i, (int)j};
                                DiskOp add[2] = {p2->o1, p2->o2};
                                try_move(rm, 2, add, 2);
                            }
                        }
                    }
                    for (size_t k = j + 1; k < n; k++) {
                        uint32_t s3a = s2a + A[k], s3d = s2d + D[k];
                        uint64_t k3 = ((uint64_t)s3a << 32) | s3d;
                        if (k3 == 0ULL) {
                            int rm[3] = {(int)i, (int)j, (int)k};
                            try_move(rm, 3, nullptr, 0);
                        } else {
                            const Ad1Rec *p1 = ad1_map.find(k3);
                            if (p1) {
                                int rm[3] = {(int)i, (int)j, (int)k};
                                try_move(rm, 3, &p1->op, 1);
                            }
                            const Ad2Rec *p2 = ad2_map.find(k3);
                            if (p2) {
                                int rm[3] = {(int)i, (int)j, (int)k};
                                DiskOp add[2] = {p2->o1, p2->o2};
                                try_move(rm, 3, add, 2);
                            }
                        }
                        if (do_quads && pass < 2 && n <= 22) {
                            for (size_t l = k + 1; l < n; l++) {
                                uint32_t s4a = s3a + A[l], s4d = s3d + D[l];
                                uint64_t k4 = ((uint64_t)s4a << 32) | s4d;
                                if (k4 == 0ULL) {
                                    int rm[4] = {(int)i, (int)j, (int)k, (int)l};
                                    try_move(rm, 4, nullptr, 0);
                                } else {
                                    const Ad1Rec *p1 = ad1_map.find(k4);
                                    if (p1) {
                                        int rm[4] = {(int)i, (int)j, (int)k, (int)l};
                                        try_move(rm, 4, &p1->op, 1);
                                    }
                                    const Ad2Rec *p2 = ad2_map.find(k4);
                                    if (p2) {
                                        int rm[4] = {(int)i, (int)j, (int)k, (int)l};
                                        DiskOp add[2] = {p2->o1, p2->o2};
                                        try_move(rm, 4, add, 2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (best_ops.empty()) break;
            ops = cancel_ad(best_ops);
        }
        return ops;
    }

    // Cancel exact opposite (A, D, C) pairs & 2->1 in (A, D, C) before Stage B
    std::vector<DiskOp> compress_adc(const std::vector<DiskOp> &ops_in, double max_c_soft) const {
        struct Ent { uint32_t a, d, c; int cnt; DiskOp rep; };
        std::vector<Ent> list;
        list.reserve(ops_in.size());
        for (const auto &op : ops_in) {
            const VecRec &vr = vecs[op.vid];
            uint32_t a = (op.sgn > 0) ? vr.v[0] : (0u - vr.v[0]);
            uint32_t d = (op.sgn > 0) ? vr.v[3] : (0u - vr.v[3]);
            uint32_t c = (op.sgn > 0) ? vr.v[2] : (0u - vr.v[2]);
            uint32_t na = 0u - a, nd = 0u - d, nc = 0u - c;
            bool flip = (na < a) || (na == a && (nd < d || (nd == d && nc < c)));
            uint32_t ca = flip ? na : a, cd = flip ? nd : d, cc = flip ? nc : c;
            int delta = flip ? -1 : 1;
            bool found = false;
            for (auto &e : list) {
                if (e.a == ca && e.d == cd && e.c == cc) { e.cnt += delta; found = true; break; }
            }
            if (!found) list.push_back({ca, cd, cc, delta, flip ? DiskOp{-op.sgn, op.vid} : op});
        }
        std::vector<DiskOp> ops;
        ops.reserve(ops_in.size());
        for (const auto &e : list) {
            if (e.cnt == 0) continue;
            uint32_t a = (e.cnt > 0) ? e.a : (0u - e.a);
            uint32_t d = (e.cnt > 0) ? e.d : (0u - e.d);
            uint32_t c = (e.cnt > 0) ? e.c : (0u - e.c);
            int reps = (e.cnt > 0) ? e.cnt : -e.cnt;
            auto it = adc1_map.find(AdcKey{a, d, c});
            DiskOp chosen = (it != adc1_map.end()) ? it->second.op
                          : ((e.cnt > 0) ? e.rep : DiskOp{-e.rep.sgn, e.rep.vid});
            for (int r = 0; r < reps; r++) ops.push_back(chosen);
        }
        // Fast 2->1 pass in (A, D, C) if replacement stays <= max(max_c_soft, max(c_i, c_j))
        for (int pass = 0; pass < 4; pass++) {
            size_t n = ops.size();
            bool improved = false;
            for (size_t i = 0; i < n && !improved; i++) {
                const VecRec &vi = vecs[ops[i].vid];
                uint32_t ai = (ops[i].sgn > 0) ? vi.v[0] : (0u - vi.v[0]);
                uint32_t di = (ops[i].sgn > 0) ? vi.v[3] : (0u - vi.v[3]);
                uint32_t ci = (ops[i].sgn > 0) ? vi.v[2] : (0u - vi.v[2]);
                for (size_t j = i + 1; j < n; j++) {
                    const VecRec &vj = vecs[ops[j].vid];
                    uint32_t aj = (ops[j].sgn > 0) ? vj.v[0] : (0u - vj.v[0]);
                    uint32_t dj = (ops[j].sgn > 0) ? vj.v[3] : (0u - vj.v[3]);
                    uint32_t cj = (ops[j].sgn > 0) ? vj.v[2] : (0u - vj.v[2]);
                    AdcKey k{ai + aj, di + dj, ci + cj};
                    auto it = adc1_map.find(k);
                    if (it != adc1_map.end() && it->second.c <= std::max(max_c_soft, std::max(vi.c, vj.c))) {
                        ops[i] = it->second.op;
                        ops.erase(ops.begin() + j);
                        improved = true;
                        break;
                    }
                }
            }
            if (!improved) break;
        }
        return ops;
    }

    struct VarOpt {
        uint32_t dv;
        double wk;
        double max_c;
        std::vector<DiskOp> ops;
    };

    struct BeamState {
        double sc;
        double wk;
        double max_c;
        uint32_t rem;
        std::vector<uint16_t> path;
    };

    struct VarCand {
        uint32_t rem;
        double wk;
        double max_c;
        std::vector<DiskOp> chosen_ops;
    };

    static std::vector<VarCand> variant_beam_wc(
        uint32_t start_val,
        const std::vector<std::vector<VarOpt>> &units,
        const U32HashMap &dmap,
        const std::vector<DiffRec> &diffs,
        const WnafFast &wnaf,
        double bs, double gr, double max_c_soft, double pen_w, int beam_w, size_t max_nout,
        const Bloom2M *bloom1 = nullptr,
        const U32HashMap *dmap2 = nullptr,
        const std::vector<C4Rec> *diffs2 = nullptr,
        const Bloom2M *bloom2 = nullptr,
        int probe_budget = 0) {
        int nu = (int)units.size();
        if (nu == 0) return {{start_val, 0.0, 0.0, {}}};
        std::vector<int> order(nu);
        for (int i = 0; i < nu; i++) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return units[a].size() < units[b].size();
        });
        std::vector<BeamState> beam;
        beam.reserve((size_t)beam_w);
        beam.push_back({wnaf.eval(start_val) * bs + wnaf.eval_pen(start_val), 0.0, 0.0, start_val, {}});

        struct NxtVal { double sc, wk, max_c; uint32_t pr_idx; };
        struct ParentRef { uint32_t bi; uint16_t oi; };
        FastU32Map<NxtVal> nxt;
        nxt.init(4096);
        std::vector<uint32_t> active_keys;
        std::vector<ParentRef> prefs;
        std::vector<BeamState> next_beam;
        std::vector<std::pair<double, uint32_t>> ranked;

        // Wide last-1-unit exact probe over LOW-NAF states (concentrated in the NAF<=6 ball where c4_map/b_map live!)
        bool do_wide_1 = (nu >= 2 && probe_budget > 0 && bloom1 != nullptr);
        int last_sz = do_wide_1 ? std::max<int>(1, (int)units[order[nu - 1]].size()) : 1;
        int beam_pre = do_wide_1 ? std::max(beam_w, std::min(1024, (probe_budget + last_sz - 1) / last_sz)) : beam_w;
        int beam_pre2 = (do_wide_1 && nu >= 3)
                      ? std::max(beam_w, std::min(192, (beam_pre + std::max<int>(1, (int)units[order[nu - 2]].size()) - 1) / std::max<int>(1, (int)units[order[nu - 2]].size())))
                      : beam_w;
        int end_steps = do_wide_1 ? (nu - 1) : nu;

        auto run_beam_step = [&](int step, int keep_w) {
            const auto &opts = units[order[step]];
            size_t est_sz = beam.size() * std::min<size_t>(opts.size(), 16) + 32;
            nxt.ensure_capacity(est_sz);
            nxt.clear_fast();
            active_keys.clear();
            prefs.clear();
            for (size_t bi = 0; bi < beam.size(); bi++) {
                double wk = beam[bi].wk;
                double pmc = beam[bi].max_c;
                uint32_t rem = beam[bi].rem;
                for (uint16_t oi = 0; oi < (uint16_t)opts.size(); oi++) {
                    uint32_t nrem = rem + opts[oi].dv;
                    double nwk = wk + opts[oi].wk;
                    double nmc = (opts[oi].max_c > pmc) ? opts[oi].max_c : pmc;
                    double est_rem_s;
                    double tot_mc = nmc;
                    double tot_wk = nwk;
                    if (nrem == 0u) {
                        est_rem_s = 0.0;
                    } else {
                        uint32_t neg = 0u - nrem;
                        int32_t hit = (!bloom1 || bloom1->test(neg)) ? dmap.get(neg) : -1;
                        if (hit >= 0) {
                            const DiffRec &dr = diffs[hit];
                            if (dr.max_c > tot_mc) tot_mc = dr.max_c;
                            tot_wk += dr.wk;
                            est_rem_s = (double)dr.op_len * bs;
                        } else if (dmap2 && bloom2 && bloom2->test(neg)) {
                            int32_t h2 = dmap2->get(neg);
                            if (h2 >= 0) {
                                const C4Rec &c4 = (*diffs2)[h2];
                                if (c4.max_c > tot_mc) tot_mc = c4.max_c;
                                tot_wk += c4.wk;
                                est_rem_s = (double)c4.op_len * bs;
                            } else {
                                est_rem_s = (double)wnaf.eval(nrem) * bs + 0.35 + wnaf.eval_pen(nrem);
                            }
                        } else {
                            est_rem_s = (double)wnaf.eval(nrem) * bs + 0.35 + wnaf.eval_pen(nrem);
                        }
                    }
                    double tail_pen = (tot_mc > max_c_soft) ? pen_w * (tot_mc - max_c_soft) : 0.0;
                    double sc = est_rem_s + cc_md5_est(tot_wk, tot_mc, gr) + tail_pen;
                    bool ins = false;
                    NxtVal &nv = nxt.insert_or_get(nrem, ins);
                    if (ins || sc < nv.sc) {
                        uint32_t pr_idx = (uint32_t)prefs.size();
                        prefs.push_back({(uint32_t)bi, oi});
                        if (ins) active_keys.push_back(nrem);
                        nv = {sc, nwk, nmc, pr_idx};
                    }
                }
            }
            ranked.clear();
            ranked.reserve(active_keys.size());
            for (uint32_t k : active_keys) {
                if (const NxtVal *v = nxt.find(k)) ranked.push_back({v->sc, k});
            }
            size_t keep = std::min((size_t)keep_w, ranked.size());
            std::partial_sort(ranked.begin(), ranked.begin() + keep, ranked.end(),
                              [](const auto &a, const auto &b) { return a.first < b.first; });
            next_beam.clear();
            next_beam.reserve(keep);
            for (size_t i = 0; i < keep; i++) {
                uint32_t nrem = ranked[i].second;
                const NxtVal *val = nxt.find(nrem);
                if (!val) continue;
                const ParentRef &pr = prefs[val->pr_idx];
                BeamState ns;
                ns.sc = val->sc;
                ns.wk = val->wk;
                ns.max_c = val->max_c;
                ns.rem = nrem;
                ns.path = beam[pr.bi].path;
                ns.path.push_back(pr.oi);
                next_beam.push_back(std::move(ns));
            }
            beam.swap(next_beam);
        };

        for (int step = 0; step < end_steps; step++) {
            int kw = beam_w;
            if (do_wide_1) {
                if (step == nu - 2) kw = beam_pre;
                else if (step == nu - 3) kw = beam_pre2;
            }
            run_beam_step(step, kw);
        }

        std::vector<VarCand> out;
        out.reserve(max_nout + 2);

        if (do_wide_1) {
            const auto &Ulast = units[order[nu - 1]];
            const size_t nlast = Ulast.size();
            struct ExactHit {
                double sc, tot_mc, wk;
                uint32_t rem, bi;
                uint16_t olast;
            };
            std::vector<ExactHit> ex;
            ex.reserve(32);
            int probes = 0;
            for (size_t bi = 0; bi < beam.size() && probes < probe_budget; bi++) {
                const uint32_t rem0 = beam[bi].rem;
                const double wk0 = beam[bi].wk;
                const double mc0 = beam[bi].max_c;
                for (size_t il = 0; il < nlast; il++) {
                    probes++;
                    const uint32_t rem1 = rem0 + Ulast[il].dv;
                    if (rem1 == 0u) {
                        double wk1 = wk0 + Ulast[il].wk;
                        double mc1 = (Ulast[il].max_c > mc0) ? Ulast[il].max_c : mc0;
                        double sc = cc_md5_est(wk1, mc1, gr) + ((mc1 > max_c_soft) ? pen_w * (mc1 - max_c_soft) : 0.0);
                        ex.push_back({sc, mc1, wk1, 0u, (uint32_t)bi, (uint16_t)il});
                        continue;
                    }
                    const uint32_t neg = 0u - rem1;
                    if (bloom1->test(neg)) {
                        int32_t h1 = dmap.get(neg);
                        if (h1 >= 0) {
                            const DiffRec &dr = diffs[h1];
                            double wk1 = wk0 + Ulast[il].wk;
                            double mc1 = (Ulast[il].max_c > mc0) ? Ulast[il].max_c : mc0;
                            double tmc = (dr.max_c > mc1) ? dr.max_c : mc1;
                            double sc = (double)dr.op_len * bs + cc_md5_est(wk1 + dr.wk, tmc, gr)
                                      + ((tmc > max_c_soft) ? pen_w * (tmc - max_c_soft) : 0.0);
                            ex.push_back({sc, tmc, wk1, rem1, (uint32_t)bi, (uint16_t)il});
                            continue;
                        }
                    }
                    if (bloom2 && bloom2->test(neg)) {
                        int32_t h2 = dmap2->get(neg);
                        if (h2 >= 0) {
                            const C4Rec &c4 = (*diffs2)[h2];
                            double wk1 = wk0 + Ulast[il].wk;
                            double mc1 = (Ulast[il].max_c > mc0) ? Ulast[il].max_c : mc0;
                            double tmc = (c4.max_c > mc1) ? c4.max_c : mc1;
                            double sc = (double)c4.op_len * bs + cc_md5_est(wk1 + c4.wk, tmc, gr)
                                      + ((tmc > max_c_soft) ? pen_w * (tmc - max_c_soft) : 0.0);
                            ex.push_back({sc, tmc, wk1, rem1, (uint32_t)bi, (uint16_t)il});
                        }
                    }
                }
            }
            if (!ex.empty()) {
                std::sort(ex.begin(), ex.end(), [](const ExactHit &a, const ExactHit &b) {
                    return a.sc < b.sc;
                });
                std::vector<size_t> epicks;
                std::vector<uint32_t> seen_rem;
                for (size_t i = 0; i < ex.size() && epicks.size() < max_nout; i++) {
                    bool dup = false;
                    for (uint32_t sr : seen_rem) if (sr == ex[i].rem) { dup = true; break; }
                    if (!dup || epicks.size() < 2) {
                        seen_rem.push_back(ex[i].rem);
                        epicks.push_back(i);
                    }
                }

                for (size_t pi : epicks) {
                    const auto &h = ex[pi];
                    VarCand vc;
                    vc.rem = h.rem;
                    vc.wk = h.wk;
                    vc.max_c = h.tot_mc;
                    for (int pos = 0; pos < nu - 1; pos++) {
                        const auto &ops = units[order[pos]][beam[h.bi].path[pos]].ops;
                        vc.chosen_ops.insert(vc.chosen_ops.end(), ops.begin(), ops.end());
                    }
                    const auto &oplast = Ulast[h.olast].ops;
                    vc.chosen_ops.insert(vc.chosen_ops.end(), oplast.begin(), oplast.end());
                    out.push_back(std::move(vc));
                }
            }

            if (out.size() < max_nout) {
                if (beam.size() > (size_t)beam_w) beam.resize((size_t)beam_w);
                run_beam_step(nu - 1, beam_w);
                size_t need = max_nout - out.size();
                size_t take = std::min<size_t>(need, beam.size());
                for (size_t i = 0; i < take; i++) {
                    VarCand vc;
                    vc.rem = beam[i].rem;
                    vc.wk = beam[i].wk;
                    vc.max_c = beam[i].max_c;
                    for (int pos = 0; pos < nu; pos++) {
                        const auto &ops = units[order[pos]][beam[i].path[pos]].ops;
                        vc.chosen_ops.insert(vc.chosen_ops.end(), ops.begin(), ops.end());
                    }
                    out.push_back(std::move(vc));
                }
            }
            return out;
        }

        size_t nout = std::min<size_t>(max_nout, beam.size());
        for (size_t i = 0; i < nout; i++) {
            VarCand vc;
            vc.rem = beam[i].rem;
            vc.wk = beam[i].wk;
            vc.max_c = beam[i].max_c;
            for (int pos = 0; pos < nu; pos++) {
                const auto &ops = units[order[pos]][beam[i].path[pos]].ops;
                vc.chosen_ops.insert(vc.chosen_ops.end(), ops.begin(), ops.end());
            }
            out.push_back(std::move(vc));
        }
        return out;
    }

    bool solve_word_wc(uint32_t tgt,
                       const U32HashMap &dmap,
                       const std::vector<DiffRec> &diffs,
                       const std::vector<DiffRec> &tz_entries,
                       const DiskSlice tz_lists[32],
                       const WnafFast &wnaf,
                       double bs, double gr, double max_c_soft, int max_blocks, int beam_w,
                       std::vector<DiskOp> &out,
                       const U32HashMap *dmap4 = nullptr,
                       const std::vector<C4Rec> *diffs4 = nullptr,
                       const Bloom2M *bloom4 = nullptr,
                       double base_wk = 0.0, double base_mc = 0.0) const {
        out.clear();
        if (tgt == 0u) return true;

        double best_wc = 1e18;
        bool has_best = false;
        int32_t best_tz[16];
        int best_depth = 0;
        int32_t best_tail = -1;
        int32_t best_tail4 = -1;

        uint32_t neg_tgt = 0u - tgt;
        int32_t neg_hit = dmap.get(neg_tgt);
        if (neg_hit >= 0) {
            const DiffRec &dr = diffs[neg_hit];
            if ((int)dr.op_len <= max_blocks) {
                double mc0 = (dr.max_c > base_mc) ? dr.max_c : base_mc;
                double pen = (mc0 > max_c_soft) ? pen_w * (mc0 - max_c_soft) : 0.0;
                best_wc = bs * (double)dr.op_len + cc_md5_est(base_wk + dr.wk, mc0, gr) + pen;
                has_best = true;
                best_depth = 0;
                best_tail = neg_hit;
                if (dr.op_len <= 2u && dr.max_c <= std::max(base_mc, max_c_soft)) {
                    for (uint32_t i = 0; i < dr.op_len; i++) out.push_back(ops_pool[dr.op_off + i]);
                    return true;
                }
            }
        }
        if (dmap4 && bloom4 && bloom4->test(neg_tgt)) {
            int32_t h4 = dmap4->get(neg_tgt);
            if (h4 >= 0) {
                const C4Rec &c4 = (*diffs4)[h4];
                if ((int)c4.op_len <= max_blocks) {
                    double mc4 = (c4.max_c > base_mc) ? c4.max_c : base_mc;
                    double pen = (mc4 > max_c_soft) ? pen_w * (mc4 - max_c_soft) : 0.0;
                    double wc4 = bs * (double)c4.op_len + cc_md5_est(base_wk + c4.wk, mc4, gr) + pen;
                    if (wc4 < best_wc) {
                        best_wc = wc4; has_best = true; best_depth = 0; best_tail = -1; best_tail4 = h4;
                    }
                    if (c4.op_len <= 4u && c4.max_c <= std::max(base_mc, max_c_soft) && best_tail < 0) {
                        const DiffRec &d1 = diffs[c4.idx1], &d2 = diffs[c4.idx2];
                        for (uint32_t i = 0; i < d1.op_len; i++) out.push_back(ops_pool[d1.op_off + i]);
                        for (uint32_t i = 0; i < d2.op_len; i++) out.push_back(ops_pool[d2.op_off + i]);
                        return true;
                    }
                }
            }
        }

        struct Node {
            double key, wk, max_c;
            int nops;
            uint32_t st;
            int depth;
            int32_t tz_idx[16];
        };
        std::vector<Node> beam;
        beam.reserve((size_t)beam_w);
        Node root{};
        root.key = (double)naf32(tgt) * 8.0 + (double)wnaf.eval(tgt) * 1.0;
        root.wk = base_wk; root.max_c = base_mc; root.nops = 0; root.st = tgt; root.depth = 0;
        beam.push_back(root);

        FastU32Map<double> seen;
        seen.init(4096);
        bool ins0 = false;
        seen.insert_or_get(tgt, ins0) = 1e18;

        std::vector<Node> nxt;
        nxt.reserve((size_t)beam_w * 24);
        for (int depth = 0; depth < 16; depth++) {
            nxt.clear();
            for (const auto &bn : beam) {
                double bpen = (bn.max_c > max_c_soft) ? pen_w * (bn.max_c - max_c_soft) : 0.0;
                if (bs * bn.nops + cc_md5_est(bn.wk, bn.max_c, gr) + bpen >= best_wc) continue;
                int tz = __builtin_ctz(bn.st);
                DiskSlice sl = tz_lists[tz];
                for (uint32_t j = 0; j < sl.len; j++) {
                    int32_t tidx = (int32_t)(sl.off + j);
                    const DiffRec &dr = tz_entries[tidx];
                    int nn = bn.nops + (int)dr.op_len;
                    if (nn > max_blocks) continue;
                    double nwk = bn.wk + dr.wk;
                    double nmc = (dr.max_c > bn.max_c) ? dr.max_c : bn.max_c;
                    double npen = (nmc > max_c_soft) ? pen_w * (nmc - max_c_soft) : 0.0;
                    double nwc = bs * nn + cc_md5_est(nwk, nmc, gr) + npen;
                    if (nwc >= best_wc) continue;
                    uint32_t nst = bn.st + dr.dw;
                    if (nst == 0u) {
                        best_wc = nwc; has_best = true;
                        best_depth = bn.depth + 1;
                        memcpy(best_tz, bn.tz_idx, (size_t)bn.depth * sizeof(int32_t));
                        best_tz[bn.depth] = tidx;
                        best_tail = -1; best_tail4 = -1;
                        continue;
                    }
                    uint32_t neg_nst = 0u - nst;
                    int32_t nh = dmap.get(neg_nst);
                    if (nh >= 0) {
                        const DiffRec &d2 = diffs[nh];
                        if (nn + (int)d2.op_len <= max_blocks) {
                            double mc2 = (d2.max_c > nmc) ? d2.max_c : nmc;
                            double p2 = (mc2 > max_c_soft) ? pen_w * (mc2 - max_c_soft) : 0.0;
                            double wc2 = bs * (nn + (int)d2.op_len) + cc_md5_est(nwk + d2.wk, mc2, gr) + p2;
                            if (wc2 < best_wc) {
                                best_wc = wc2; has_best = true;
                                best_depth = bn.depth + 1;
                                memcpy(best_tz, bn.tz_idx, (size_t)bn.depth * sizeof(int32_t));
                                best_tz[bn.depth] = tidx;
                                best_tail = nh; best_tail4 = -1;
                            }
                        }
                    }
                    if (dmap4 && bloom4 && nn + 4 <= max_blocks && bloom4->test(neg_nst)) {
                        int32_t nh4 = dmap4->get(neg_nst);
                        if (nh4 >= 0) {
                            const C4Rec &c4 = (*diffs4)[nh4];
                            if (nn + (int)c4.op_len <= max_blocks) {
                                double mc4 = (c4.max_c > nmc) ? c4.max_c : nmc;
                                double p4 = (mc4 > max_c_soft) ? pen_w * (mc4 - max_c_soft) : 0.0;
                                double wc4 = bs * (nn + (int)c4.op_len) + cc_md5_est(nwk + c4.wk, mc4, gr) + p4;
                                if (wc4 < best_wc) {
                                    best_wc = wc4; has_best = true;
                                    best_depth = bn.depth + 1;
                                    memcpy(best_tz, bn.tz_idx, (size_t)bn.depth * sizeof(int32_t));
                                    best_tz[bn.depth] = tidx;
                                    best_tail = -1; best_tail4 = nh4;
                                }
                            }
                        }
                    }
                    if (bn.depth + 1 >= 16) continue;
                    Node nn_node;
                    nn_node.key = (double)naf32(nst) * 5.0 + (double)wnaf.eval(nst) * 0.90
                                + wnaf.eval_pen(nst) * 0.5 + nwc * 0.90;
                    nn_node.wk = nwk; nn_node.max_c = nmc; nn_node.nops = nn;
                    nn_node.st = nst; nn_node.depth = bn.depth + 1;
                    memcpy(nn_node.tz_idx, bn.tz_idx, (size_t)bn.depth * sizeof(int32_t));
                    nn_node.tz_idx[bn.depth] = tidx;
                    nxt.push_back(nn_node);
                }
            }
            if (nxt.empty()) break;
            std::sort(nxt.begin(), nxt.end(), [](const Node &a, const Node &b) { return a.key < b.key; });
            beam.clear();
            for (const auto &it : nxt) {
                double pen = (it.max_c > max_c_soft) ? pen_w * (it.max_c - max_c_soft) : 0.0;
                double wc = bs * it.nops + cc_md5_est(it.wk, it.max_c, gr) + pen;
                if (wc >= best_wc) continue;
                bool ins = false;
                double &sv = seen.insert_or_get(it.st, ins);
                if (ins || wc < sv) {
                    sv = wc;
                    beam.push_back(it);
                    if ((int)beam.size() >= beam_w) break;
                }
            }
            if (beam.empty()) break;
        }
        if (!has_best) return false;
        for (int i = 0; i < best_depth; i++) {
            const DiffRec &dr = tz_entries[best_tz[i]];
            for (uint32_t q = 0; q < dr.op_len; q++) out.push_back(ops_pool[dr.op_off + q]);
        }
        if (best_tail >= 0) {
            const DiffRec &dr = diffs[best_tail];
            for (uint32_t q = 0; q < dr.op_len; q++) out.push_back(ops_pool[dr.op_off + q]);
        } else if (best_tail4 >= 0 && diffs4) {
            const C4Rec &c4 = (*diffs4)[best_tail4];
            const DiffRec &d1 = diffs[c4.idx1], &d2 = diffs[c4.idx2];
            for (uint32_t q = 0; q < d1.op_len; q++) out.push_back(ops_pool[d1.op_off + q]);
            for (uint32_t q = 0; q < d2.op_len; q++) out.push_back(ops_pool[d2.op_off + q]);
        }
        return true;
    }

    std::vector<DiskOp> cancel_pairs(const std::vector<DiskOp> &ops) const {
        struct Entry { uint32_t v[4]; int count; double c; uint32_t vid; };
        std::vector<Entry> list;
        list.reserve(ops.size());
        for (const auto &op : ops) {
            const VecRec &vr = vecs[op.vid];
            bool found = false;
            for (auto &e : list) {
                if (e.v[0] == vr.v[0] && e.v[1] == vr.v[1] && e.v[2] == vr.v[2] && e.v[3] == vr.v[3]) {
                    e.count += op.sgn;
                    if (vr.c < e.c) { e.c = vr.c; e.vid = op.vid; }
                    found = true;
                    break;
                }
            }
            if (!found) {
                Entry e;
                for (int p = 0; p < 4; p++) e.v[p] = vr.v[p];
                e.count = op.sgn; e.c = vr.c; e.vid = op.vid;
                list.push_back(e);
            }
        }
        std::vector<DiskOp> out;
        out.reserve(ops.size());
        for (const auto &e : list) {
            if (e.count == 0) continue;
            int32_t sgn = (e.count > 0) ? 1 : -1;
            int reps = (e.count > 0) ? e.count : -e.count;
            uint32_t w[4];
            for (int p = 0; p < 4; p++) w[p] = (sgn > 0) ? e.v[p] : (0u - e.v[p]);
            int32_t mi = v4map.find(w);
            DiskOp chosen = {sgn, e.vid};
            if (mi >= 0 && v4map.entries[mi].c < e.c) {
                chosen = {v4map.entries[mi].sgn, v4map.entries[mi].vid};
            }
            for (int r = 0; r < reps; r++) out.push_back(chosen);
        }
        return out;
    }

    std::pair<double, double> expected_step48_cc(const std::vector<DiskOp> &ops, int trials) const {
        if (ops.empty() || trials <= 0) return {0.0, 0.0};
        struct Grp { uint32_t w[4]; int cnt; double p; };
        std::vector<Grp> grps;
        grps.reserve(ops.size());
        for (const auto &op : ops) {
            const VecRec &vr = vecs[op.vid];
            uint32_t w[4];
            for (int p = 0; p < 4; p++) w[p] = (op.sgn > 0) ? vr.v[p] : (0u - vr.v[p]);
            double p_w = std::exp2(-vr.c);
            bool found = false;
            for (auto &g : grps) {
                if (g.w[0] == w[0] && g.w[1] == w[1] && g.w[2] == w[2] && g.w[3] == w[3]) {
                    g.cnt++; found = true; break;
                }
            }
            if (!found) grps.push_back({{w[0], w[1], w[2], w[3]}, 1, p_w});
        }
        int ng = (int)grps.size();
        int rem[64];
        std::vector<int> rem_dyn;
        int *rem_p = (ng <= 64) ? rem : (rem_dyn.resize((size_t)ng), rem_dyn.data());
        double vals_stk[128];
        std::vector<double> vals_dyn;
        double *vals_p = (trials <= 128) ? vals_stk : (vals_dyn.resize((size_t)trials), vals_dyn.data());

        std::mt19937_64 rng(0);
        static constexpr double INV_2P53 = 1.0 / 9007199254740992.0;

        for (int t = 0; t < trials; t++) {
            double tot_p = 0.0;
            int alive = 0;
            for (int i = 0; i < ng; i++) { rem_p[i] = grps[i].cnt; tot_p += grps[i].p; alive++; }
            double s_val = 0.0;
            while (alive > 0) {
                s_val += 1.0 / tot_p;
                double u = (double)(rng() >> 11) * INV_2P53 * tot_p;
                double acc = 0.0;
                int picked = -1;
                for (int i = 0; i < ng; i++) {
                    if (rem_p[i] == 0) continue;
                    picked = i;
                    acc += grps[i].p;
                    if (u <= acc) break;
                }
                rem_p[picked]--;
                if (rem_p[picked] == 0) { tot_p -= grps[picked].p; alive--; }
            }
            vals_p[t] = s_val;
        }
        double mean_v = 0.0;
        for (int t = 0; t < trials; t++) mean_v += vals_p[t];
        mean_v /= (double)trials;
        double var_v = 0.0;
        for (int t = 0; t < trials; t++) { double d = vals_p[t] - mean_v; var_v += d * d; }
        var_v /= (double)trials;
        return {mean_v, std::sqrt(var_v)};
    }

    struct PreHit {
        RawHit raw;
        uint32_t H1p[4], H2p[4], delta[4];
        std::vector<DiskOp> ops_ad_cmp;
        int nA_raw = 0, nD_raw = 0, nAD_cmp = 0;
        double max_c_ad = 0.0;
        double rank_sc = 1e18;
    };

    PreHit prerank_one(const uint32_t H1_0[4], const uint32_t H2_0[4], const RawHit &rh,
                       double bridge_s, double md5_rate, double max_c_soft) const {
        PreHit ph;
        ph.raw = rh;
        md5_compress_scalar(H1_0, rh.m, ph.H1p);
        md5_compress_scalar(H2_0, rh.m, ph.H2p);
        md5_compress_calls.fetch_add(2, std::memory_order_relaxed);
        for (int p = 0; p < 4; p++) ph.delta[p] = ph.H2p[p] - ph.H1p[p];

        std::vector<DiskOp> ops_A, ops_D;
        reconstruct_a(rh.ai, ops_A);
        reconstruct_d(rh.di, ops_D);
        ph.nA_raw = (int)ops_A.size();
        ph.nD_raw = (int)ops_D.size();

        uint32_t chk_a = ph.delta[0], chk_d = ph.delta[3];
        for (const auto &op : ops_A) {
            chk_a += (uint32_t)(op.sgn * (int64_t)vecs[op.vid].v[0]);
            chk_d += (uint32_t)(op.sgn * (int64_t)vecs[op.vid].v[3]);
        }
        for (const auto &op : ops_D) chk_d += (uint32_t)(op.sgn * (int64_t)vecs[op.vid].v[3]);
        if (chk_a != 0u || chk_d != 0u) {
            fprintf(stderr, "FATAL: prerank bad A/D match chk_a=%08x chk_d=%08x\n", chk_a, chk_d);
            exit(3);
        }

        std::vector<DiskOp> combined;
        combined.reserve(ops_A.size() + ops_D.size());
        combined.insert(combined.end(), ops_A.begin(), ops_A.end());
        combined.insert(combined.end(), ops_D.begin(), ops_D.end());
        ph.ops_ad_cmp = compress_ad(combined, bridge_s, md5_rate, max_c_soft, false);
        ph.nAD_cmp = (int)ph.ops_ad_cmp.size();

        uint32_t remC = ph.delta[2], remB = ph.delta[1];
        double swk = 0.0, mc = 0.0, max_rep_wk = 0.0;
        for (size_t i = 0; i < ph.ops_ad_cmp.size(); i++) {
            const auto &op = ph.ops_ad_cmp[i];
            const VecRec &vr = vecs[op.vid];
            remC += (uint32_t)(op.sgn * (int64_t)vr.v[2]);
            remB += (uint32_t)(op.sgn * (int64_t)vr.v[1]);
            swk += vr.wk;
            if (vr.c > mc) mc = vr.c;
            int mult = 1;
            for (size_t j = 0; j < i; j++) {
                if (ph.ops_ad_cmp[j].sgn == op.sgn && ph.ops_ad_cmp[j].vid == op.vid) mult++;
            }
            double rwk = (double)mult * 2.0 * vr.wk;
            if (rwk > max_rep_wk) max_rep_wk = rwk;
        }
        ph.max_c_ad = mc;
        double pen = (mc > max_c_soft) ? pen_w * (mc - max_c_soft) : 0.0;
        double est_cb = 0.50 * (double)wnaf_c.eval(remC) + 0.20 * (double)wnaf_b.eval(remB);
        double md5_est = std::max(cc_md5_est(swk, mc, md5_rate), (max_rep_wk + 0.5 * swk) / md5_rate);
        ph.rank_sc = bridge_s * ((double)ph.nAD_cmp + est_cb)
                   + md5_est + pen + 0.25 * wnaf_c.eval_pen(remC) + 0.10 * wnaf_b.eval_pen(remB);
        return ph;
    }

    struct EvalResult {
        bool ok = false;
        double score_s = 1e18, pred_s = 1e18;
        int n_blocks = 0, nA = 0, nD = 0, nC = 0, nB = 0, nAD_cmp = 0;
        double log2_sum = 0.0, max_c = 0.0, mean_s48 = 0.0, std_s48 = 0.0;
        uint32_t m_words[16] = {};
        uint32_t H1p[4] = {}, H2p[4] = {}, delta[4] = {};
        std::vector<DiskOp> ops;
        int32_t a_idx = -1, d_idx = -1;
    };

    struct EvalConfig {
        int max_cb_blocks = 36;
        int beam_w = 32;
        int var_bw = 24;
        int cc_trials = 12;
        int top_c = 6;
        int keep_adc = 3;
        int top_b = 6;
        int probe_budget = 120000;
        bool fast_compress = true;
        bool use_ad_compress = true;
    };

    inline double proxy_score_ops(const std::vector<DiskOp> &ops, double bs, double gr, double max_c_soft) const {
        double swk = 0.0, mc = 0.0;
        uint32_t hi_vid[96];
        int32_t  hi_sgn[96];
        int      hi_cnt[96];
        int nh = 0;
        for (const auto &op : ops) {
            const VecRec &v = vecs[op.vid];
            swk += v.wk;
            if (v.c > mc) mc = v.c;
            if (v.c >= 26.5) {
                int found = -1;
                for (int h = 0; h < nh; h++) {
                    if (hi_vid[h] == op.vid && hi_sgn[h] == op.sgn) { found = h; break; }
                }
                if (found >= 0) hi_cnt[found]++;
                else if (nh < 96) { hi_vid[nh] = op.vid; hi_sgn[nh] = op.sgn; hi_cnt[nh] = 1; nh++; }
            }
        }
        double dup_extra = 0.0, max_rep_wk = 0.0;
        for (int h = 0; h < nh; h++) {
            double wk = vecs[hi_vid[h]].wk;
            int m = hi_cnt[h];
            double rwk = (double)m * 1.90 * wk;
            if (rwk > max_rep_wk) max_rep_wk = rwk;
            if (m > 1) dup_extra += (double)(m - 1) * 1.15 * wk;
        }
        double cc_s = std::max(cc_md5_est(swk, mc, gr),
                               std::max(max_rep_wk + 0.55 * swk, swk + dup_extra) / gr);
        double pen = (mc > max_c_soft) ? pen_w * (mc - max_c_soft) : 0.0;
        return bs * (double)ops.size() + cc_s + pen;
    }

    void quick_compress_2_3_to_1(EvalResult &r, double bridge_s, double md5_rate,
                                 double max_c_soft, int trials) const {
        if (!r.ok) return;
        for (int pass = 0; pass < 4; pass++) {
            size_t n = r.ops.size();
            std::vector<std::array<uint32_t, 4>> W(n);
            for (size_t i = 0; i < n; i++) {
                const VecRec &v = vecs[r.ops[i].vid];
                for (int p = 0; p < 4; p++) W[i][p] = (r.ops[i].sgn > 0) ? v.v[p] : (0u - v.v[p]);
            }
            struct Move { double proxy; int kind; std::vector<DiskOp> ops; };
            std::vector<Move> moves;
            double c_cap = std::max(max_c_soft + 0.2, r.max_c);
            for (size_t i = 0; i < n; i++) {
                for (size_t j = i + 1; j < n; j++) {
                    uint32_t s2[4] = {W[i][0] + W[j][0], W[i][1] + W[j][1], W[i][2] + W[j][2], W[i][3] + W[j][3]};
                    int32_t hi = v4map.find(s2);
                    if (hi >= 0 && v4map.entries[hi].c <= c_cap) {
                        std::vector<DiskOp> cand;
                        cand.reserve(n - 1);
                        for (size_t x = 0; x < n; x++) if (x != i && x != j) cand.push_back(r.ops[x]);
                        cand.push_back({v4map.entries[hi].sgn, v4map.entries[hi].vid});
                        moves.push_back({proxy_score_ops(cand, bridge_s, md5_rate, max_c_soft), 21, std::move(cand)});
                    }
                    for (size_t k = j + 1; k < n; k++) {
                        uint32_t s3[4] = {s2[0] + W[k][0], s2[1] + W[k][1], s2[2] + W[k][2], s2[3] + W[k][3]};
                        int32_t h3 = v4map.find(s3);
                        if (h3 >= 0 && v4map.entries[h3].c <= c_cap) {
                            std::vector<DiskOp> cand;
                            cand.reserve(n - 2);
                            for (size_t x = 0; x < n; x++) if (x != i && x != j && x != k) cand.push_back(r.ops[x]);
                            cand.push_back({v4map.entries[h3].sgn, v4map.entries[h3].vid});
                            moves.push_back({proxy_score_ops(cand, bridge_s, md5_rate, max_c_soft), 31, std::move(cand)});
                        }
                    }
                }
            }
            if (moves.empty()) break;
            std::sort(moves.begin(), moves.end(), [](const Move &a, const Move &b) { return a.proxy < b.proxy; });
            size_t top_m = std::min<size_t>(4, moves.size());
            double best_sc = r.score_s;
            std::vector<DiskOp> best_cand;
            double best_mc = r.max_c, best_tw = 0.0;
            std::pair<double, double> best_ms = {r.mean_s48, r.std_s48};
            int best_kind = 0;
            for (size_t mi = 0; mi < top_m; mi++) {
                auto cand = cancel_pairs(moves[mi].ops);
                double maxc = 0.0, tw = 0.0;
                for (const auto &op : cand) {
                    const VecRec &v = vecs[op.vid];
                    if (v.c > maxc) maxc = v.c;
                    tw += v.wk;
                }
                double pen = (maxc > max_c_soft) ? pen_w * (maxc - max_c_soft) : 0.0;
                if (bridge_s * (double)cand.size() + pen >= best_sc) continue;
                auto ms = expected_step48_cc(cand, trials);
                double sc = bridge_s * (double)cand.size() + (ms.first + 0.25 * ms.second) / md5_rate + pen;
                if (sc < best_sc - 1e-6) {
                    best_sc = sc; best_cand.swap(cand); best_mc = maxc; best_tw = tw; best_ms = ms; best_kind = moves[mi].kind;
                }
            }
            if (best_kind != 0) {
                r.ops.swap(best_cand);
                r.n_blocks = (int)r.ops.size();
                r.max_c = best_mc;
                r.log2_sum = (best_tw > 0.0) ? std::log2(best_tw) : 0.0;
                r.mean_s48 = best_ms.first;
                r.std_s48 = best_ms.second;
                r.pred_s = bridge_s * (double)r.n_blocks + best_ms.first / md5_rate;
                r.score_s = best_sc;
            } else {
                break;
            }
        }
    }

    // Helper: build Stage-C variant units from either compressed ops_AD (re-pairing A-cancelling pairs into d2_by_d!)
    // or raw (ops_A, ops_D).
    void build_stage_c_units_from_ops(const std::vector<DiskOp> &ops_ad,
                                      std::vector<std::vector<VarOpt>> &units_c) const {
        size_t n = ops_ad.size();
        std::vector<uint8_t> used(n, 0);
        units_c.clear();
        units_c.reserve(n);

        // First greedily pair any (i, j) whose signed A sums to 0 and whose dd has a rich d2_by_d entry!
        for (size_t i = 0; i < n; i++) {
            if (used[i]) continue;
            const VecRec &v1 = vecs[ops_ad[i].vid];
            uint32_t a1 = (ops_ad[i].sgn > 0) ? v1.v[0] : (0u - v1.v[0]);
            uint32_t d1 = (ops_ad[i].sgn > 0) ? v1.v[3] : (0u - v1.v[3]);
            int best_j = -1;
            size_t best_opts = 0;
            uint32_t best_dd = 0u;
            for (size_t j = i + 1; j < n; j++) {
                if (used[j]) continue;
                const VecRec &v2 = vecs[ops_ad[j].vid];
                uint32_t a2 = (ops_ad[j].sgn > 0) ? v2.v[0] : (0u - v2.v[0]);
                if (a1 + a2 != 0u) continue;
                uint32_t d2 = (ops_ad[j].sgn > 0) ? v2.v[3] : (0u - v2.v[3]);
                uint32_t dd = d1 + d2;
                if (dd == 0u) continue;
                auto it = d2_by_d.find(dd);
                if (it != d2_by_d.end() && it->second.len > best_opts) {
                    best_opts = it->second.len;
                    best_j = (int)j;
                    best_dd = dd;
                }
            }
            if (best_j >= 0) {
                used[i] = 1;
                used[best_j] = 1;
                const DiskOp &o1 = ops_ad[i], &o2 = ops_ad[best_j];
                const VecRec &v2 = vecs[o2.vid];
                uint32_t dc0 = (uint32_t)(o1.sgn * (int64_t)v1.v[2] + o2.sgn * (int64_t)v2.v[2]);
                double wk0 = v1.wk + v2.wk;
                double mc0 = std::max(v1.c, v2.c);
                auto push_dd_unit = [&](uint32_t dd_u, bool add_orig, uint32_t orig_dc, double orig_wk, double orig_mc, DiskOp op1, DiskOp op2) {
                    auto it = d2_by_d.find(dd_u);
                    std::vector<VarOpt> u;
                    if (it != d2_by_d.end()) {
                        bool has_dc0 = false;
                        for (uint32_t q = 0; q < it->second.len; q++) {
                            const DiffRec &dr = d2_items[it->second.off + q];
                            if (add_orig && dr.dw == orig_dc) has_dc0 = true;
                            std::vector<DiskOp> gops;
                            gops.reserve(dr.op_len);
                            for (uint32_t r = 0; r < dr.op_len; r++) gops.push_back(ops_pool[dr.op_off + r]);
                            u.push_back({dr.dw, dr.wk, dr.max_c, std::move(gops)});
                        }
                        if (add_orig && !has_dc0) u.push_back({orig_dc, orig_wk, orig_mc, {op1, op2}});
                    } else if (add_orig) {
                        u.push_back({orig_dc, orig_wk, orig_mc, {op1, op2}});
                    }
                    units_c.push_back(std::move(u));
                };
                // Check if cheapest option for best_dd exceeds 29.8 and can be split into 2 cheap D2 pairs!
                auto it0 = d2_by_d.find(best_dd);
                double best_dd_mc = mc0;
                if (it0 != d2_by_d.end()) {
                    for (uint32_t q = 0; q < it0->second.len; q++)
                        best_dd_mc = std::min(best_dd_mc, d2_items[it0->second.off + q].max_c);
                }
                auto sit = (best_dd_mc > 29.65) ? d2_split_map.find(best_dd) : d2_split_map.end();
                if (sit != d2_split_map.end() && sit->second.max_c < best_dd_mc - 0.65) {
                    push_dd_unit(sit->second.dd_a, false, 0, 0, 0, o1, o2);
                    push_dd_unit(sit->second.dd_b, false, 0, 0, 0, o1, o2);
                } else {
                    push_dd_unit(best_dd, true, dc0, wk0, mc0, o1, o2);
                }
            }
        }
        // Remaining singletons use by_ad[(v0, v3)] free variants
        for (size_t i = 0; i < n; i++) {
            if (used[i]) continue;
            const DiskOp &op = ops_ad[i];
            const VecRec &vr = vecs[op.vid];
            uint64_t key = ((uint64_t)vr.v[0] << 32) | (uint64_t)vr.v[3];
            std::vector<VarOpt> u;
            auto it = by_ad.find(key);
            if (it != by_ad.end()) {
                bool has_orig = false;
                for (uint32_t q = 0; q < it->second.len; q++) {
                    uint32_t vid = by_ad_items[it->second.off + q];
                    if (vecs[vid].v[2] == vr.v[2]) has_orig = true;
                }
                if (!has_orig) u.push_back({(uint32_t)(op.sgn * (int64_t)vr.v[2]), vr.wk, vr.c, {op}});
                for (uint32_t q = 0; q < it->second.len; q++) {
                    uint32_t vid = by_ad_items[it->second.off + q];
                    u.push_back({(uint32_t)(op.sgn * (int64_t)vecs[vid].v[2]), vecs[vid].wk, vecs[vid].c, {{op.sgn, vid}}});
                }
            } else {
                u.push_back({(uint32_t)(op.sgn * (int64_t)vr.v[2]), vr.wk, vr.c, {op}});
            }
            units_c.push_back(std::move(u));
        }
    }

    EvalResult eval_one_hit(const uint32_t H1_0[4], const uint32_t H2_0[4],
                            const uint32_t m_words[16], int32_t a_idx, int32_t d_idx,
                            double bridge_s, double md5_rate, double max_c_soft,
                            const EvalConfig &cfg,
                            const uint32_t *cached_H1p = nullptr,
                            const uint32_t *cached_H2p = nullptr,
                            const std::vector<DiskOp> *cached_ad_cmp = nullptr) const {
        EvalResult res;
        memcpy(res.m_words, m_words, sizeof(res.m_words));
        res.a_idx = a_idx;
        res.d_idx = d_idx;
        if (cached_H1p && cached_H2p) {
            memcpy(res.H1p, cached_H1p, sizeof(res.H1p));
            memcpy(res.H2p, cached_H2p, sizeof(res.H2p));
        } else {
            md5_compress_scalar(H1_0, m_words, res.H1p);
            md5_compress_scalar(H2_0, m_words, res.H2p);
            md5_compress_calls.fetch_add(2, std::memory_order_relaxed);
        }
        for (int p = 0; p < 4; p++) res.delta[p] = res.H2p[p] - res.H1p[p];

        std::vector<DiskOp> ops_A, ops_D;
        reconstruct_a(a_idx, ops_A);
        reconstruct_d(d_idx, ops_D);
        uint32_t chk_a = res.delta[0], chk_d = res.delta[3];
        for (const auto &op : ops_A) {
            chk_a += (uint32_t)(op.sgn * (int64_t)vecs[op.vid].v[0]);
            chk_d += (uint32_t)(op.sgn * (int64_t)vecs[op.vid].v[3]);
        }
        for (const auto &op : ops_D) chk_d += (uint32_t)(op.sgn * (int64_t)vecs[op.vid].v[3]);
        if (chk_a != 0u || chk_d != 0u) {
            fprintf(stderr, "FATAL: bad A/D match chk_a=%08x chk_d=%08x\n", chk_a, chk_d);
            exit(3);
        }

        double gr_cc = md5_rate * 0.9;
        std::vector<std::vector<VarOpt>> units_c;
        int nAD_used = (int)(ops_A.size() + ops_D.size());

        if (cfg.use_ad_compress) {
            std::vector<DiskOp> ad_cmp;
            if (cached_ad_cmp) {
                ad_cmp = compress_ad(*cached_ad_cmp, bridge_s, md5_rate, max_c_soft, true);
            } else {
                std::vector<DiskOp> comb;
                comb.reserve(ops_A.size() + ops_D.size());
                comb.insert(comb.end(), ops_A.begin(), ops_A.end());
                comb.insert(comb.end(), ops_D.begin(), ops_D.end());
                ad_cmp = compress_ad(comb, bridge_s, md5_rate, max_c_soft);
            }
            nAD_used = (int)ad_cmp.size();
            build_stage_c_units_from_ops(ad_cmp, units_c);
        } else {
            units_c.reserve(ops_A.size() + ops_D.size() / 2);
            for (const auto &op : ops_A) {
                const VecRec &vr = vecs[op.vid];
                uint64_t key = ((uint64_t)vr.v[0] << 32) | (uint64_t)vr.v[3];
                std::vector<VarOpt> u;
                auto it = by_ad.find(key);
                if (it != by_ad.end()) {
                    bool has_orig = false;
                    for (uint32_t i = 0; i < it->second.len; i++) {
                        uint32_t vid = by_ad_items[it->second.off + i];
                        if (vecs[vid].v[2] == vr.v[2]) has_orig = true;
                    }
                    if (!has_orig) u.push_back({(uint32_t)(op.sgn * (int64_t)vr.v[2]), vr.wk, vr.c, {op}});
                    for (uint32_t i = 0; i < it->second.len; i++) {
                        uint32_t vid = by_ad_items[it->second.off + i];
                        u.push_back({(uint32_t)(op.sgn * (int64_t)vecs[vid].v[2]), vecs[vid].wk, vecs[vid].c, {{op.sgn, vid}}});
                    }
                } else {
                    u.push_back({(uint32_t)(op.sgn * (int64_t)vr.v[2]), vr.wk, vr.c, {op}});
                }
                units_c.push_back(std::move(u));
            }
            for (size_t j = 0; j + 1 < ops_D.size(); j += 2) {
                const DiskOp &o1 = ops_D[j], &o2 = ops_D[j + 1];
                const VecRec &v1 = vecs[o1.vid], &v2 = vecs[o2.vid];
                uint32_t dd = (uint32_t)(o1.sgn * (int64_t)v1.v[3] + o2.sgn * (int64_t)v2.v[3]);
                uint32_t dc0 = (uint32_t)(o1.sgn * (int64_t)v1.v[2] + o2.sgn * (int64_t)v2.v[2]);
                double wk0 = v1.wk + v2.wk;
                double mc0 = std::max(v1.c, v2.c);
                std::vector<VarOpt> u;
                auto it = d2_by_d.find(dd);
                double min_mc_dd = mc0;
                if (it != d2_by_d.end()) {
                    for (uint32_t i = 0; i < it->second.len; i++)
                        min_mc_dd = std::min(min_mc_dd, d2_items[it->second.off + i].max_c);
                }
                auto sit = (min_mc_dd > 29.65) ? d2_split_map.find(dd) : d2_split_map.end();
                if (sit != d2_split_map.end() && sit->second.max_c < min_mc_dd - 0.65) {
                    for (uint32_t sdd : {sit->second.dd_a, sit->second.dd_b}) {
                        auto it2 = d2_by_d.find(sdd);
                        std::vector<VarOpt> u2;
                        if (it2 != d2_by_d.end()) {
                            for (uint32_t i = 0; i < it2->second.len; i++) {
                                const DiffRec &dr = d2_items[it2->second.off + i];
                                std::vector<DiskOp> gops;
                                for (uint32_t q = 0; q < dr.op_len; q++) gops.push_back(ops_pool[dr.op_off + q]);
                                u2.push_back({dr.dw, dr.wk, dr.max_c, std::move(gops)});
                            }
                        }
                        units_c.push_back(std::move(u2));
                    }
                } else {
                    if (it != d2_by_d.end()) {
                        bool has_dc0 = false;
                        for (uint32_t i = 0; i < it->second.len; i++) {
                            const DiffRec &dr = d2_items[it->second.off + i];
                            if (dr.dw == dc0) has_dc0 = true;
                            std::vector<DiskOp> gops;
                            for (uint32_t q = 0; q < dr.op_len; q++) gops.push_back(ops_pool[dr.op_off + q]);
                            u.push_back({dr.dw, dr.wk, dr.max_c, std::move(gops)});
                        }
                        if (!has_dc0) u.push_back({dc0, wk0, mc0, {o1, o2}});
                    } else {
                        u.push_back({dc0, wk0, mc0, {o1, o2}});
                    }
                    units_c.push_back(std::move(u));
                }
            }
        }

        auto c_cands = variant_beam_wc(res.delta[2], units_c, c_map, c_diffs, wnaf_c,
                                       bridge_s, md5_rate, max_c_soft, pen_w, cfg.var_bw, (size_t)cfg.top_c,
                                       &c1_bloom, &c4_map, &c4_diffs, &c4_bloom, cfg.probe_budget);

        struct AdcPlan {
            double wc_c;
            int nC;
            std::vector<DiskOp> ops_adc;
        };
        std::vector<AdcPlan> adc_plans;
        std::vector<DiskOp> oc_tmp;
        int max_c_blks = std::min(22, cfg.max_cb_blocks);
        for (size_t i = 0; i < std::min<size_t>((size_t)cfg.top_c, c_cands.size()); i++) {
            double bw_c = 0.0, bm_c = 0.0;
            for (const auto &op : c_cands[i].chosen_ops) {
                bw_c += vecs[op.vid].wk;
                if (vecs[op.vid].c > bm_c) bm_c = vecs[op.vid].c;
            }
            if (!solve_word_wc(c_cands[i].rem, c_map, c_diffs, c_tz_entries, c_tz_lists, wnaf_c,
                               bridge_s, gr_cc, max_c_soft, max_c_blks, cfg.beam_w, oc_tmp,
                               &c4_map, &c4_diffs, &c4_bloom, bw_c, bm_c)) continue;
            std::vector<DiskOp> raw_adc = c_cands[i].chosen_ops;
            raw_adc.insert(raw_adc.end(), oc_tmp.begin(), oc_tmp.end());
            auto cand = compress_adc(raw_adc, max_c_soft);
            double s_adc = 0.0, mc_adc = 0.0;
            for (const auto &op : cand) {
                const VecRec &vr = vecs[op.vid];
                s_adc += vr.wk; if (vr.c > mc_adc) mc_adc = vr.c;
            }
            double tpen = (mc_adc > max_c_soft) ? pen_w * (mc_adc - max_c_soft) : 0.0;
            double wc_c = bridge_s * (double)cand.size() + cc_md5_est(s_adc, mc_adc, md5_rate) + tpen;
            adc_plans.push_back({wc_c, (int)oc_tmp.size(), std::move(cand)});
        }
        if (adc_plans.empty()) {
            return res;
        }
        std::sort(adc_plans.begin(), adc_plans.end(), [](const AdcPlan &a, const AdcPlan &b) {
            return a.wc_c < b.wc_c;
        });

        bool has_best_fin = false;
        double best_fin_score = 1e18;
        std::vector<DiskOp> best_ops_fin;
        int best_nC = 0, best_nB = 0;
        double best_tot_w = 0.0, best_max_c = 0.0;
        std::pair<double, double> best_ms = {0.0, 0.0};

        size_t n_try_adc = std::min<size_t>((size_t)cfg.keep_adc, adc_plans.size());
        int max_b_blks = std::min(16, cfg.max_cb_blocks);
        std::vector<DiskOp> ob_tmp;

        for (size_t pi = 0; pi < n_try_adc; pi++) {
            const auto &ops_adc = adc_plans[pi].ops_adc;
            uint32_t ca = res.delta[0], cd = res.delta[3], cc = res.delta[2];
            for (const auto &op : ops_adc) {
                const VecRec &vr = vecs[op.vid];
                ca += (uint32_t)(op.sgn * (int64_t)vr.v[0]);
                cd += (uint32_t)(op.sgn * (int64_t)vr.v[3]);
                cc += (uint32_t)(op.sgn * (int64_t)vr.v[2]);
            }
            if (ca != 0u || cd != 0u || cc != 0u) {
                fprintf(stderr, "FATAL: bad A/D/C invariant %08x %08x %08x\n", ca, cd, cc);
                exit(3);
            }

            std::vector<std::vector<VarOpt>> units_b;
            units_b.reserve(ops_adc.size());
            for (const auto &op : ops_adc) {
                const VecRec &vr = vecs[op.vid];
                auto it = by_adc.find(AdcKey{vr.v[0], vr.v[3], vr.v[2]});
                std::vector<VarOpt> u;
                if (it != by_adc.end()) {
                    bool has_orig = false;
                    for (uint32_t i = 0; i < it->second.len; i++) {
                        uint32_t vid = by_adc_items[it->second.off + i];
                        if (vecs[vid].v[1] == vr.v[1]) has_orig = true;
                    }
                    if (!has_orig) u.push_back({(uint32_t)(op.sgn * (int64_t)vr.v[1]), vr.wk, vr.c, {op}});
                    for (uint32_t i = 0; i < it->second.len; i++) {
                        uint32_t vid = by_adc_items[it->second.off + i];
                        u.push_back({(uint32_t)(op.sgn * (int64_t)vecs[vid].v[1]), vecs[vid].wk, vecs[vid].c, {{op.sgn, vid}}});
                    }
                } else {
                    u.push_back({(uint32_t)(op.sgn * (int64_t)vr.v[1]), vr.wk, vr.c, {op}});
                }
                units_b.push_back(std::move(u));
            }

            auto b_cands = variant_beam_wc(res.delta[1], units_b, b_map, b_diffs, wnaf_b,
                                           bridge_s, md5_rate, max_c_soft, pen_w, cfg.var_bw, (size_t)cfg.top_b,
                                           &b1_bloom, nullptr, nullptr, nullptr, cfg.probe_budget);

            for (size_t i = 0; i < std::min<size_t>((size_t)cfg.top_b, b_cands.size()); i++) {
                double bw_b = 0.0, bm_b = 0.0;
                for (const auto &op : b_cands[i].chosen_ops) {
                    bw_b += vecs[op.vid].wk;
                    if (vecs[op.vid].c > bm_b) bm_b = vecs[op.vid].c;
                }
                if (!solve_word_wc(b_cands[i].rem, b_map, b_diffs, b_tz_entries, b_tz_lists, wnaf_b,
                                   bridge_s, gr_cc, max_c_soft, max_b_blks, cfg.beam_w, ob_tmp,
                                   nullptr, nullptr, nullptr, bw_b, bm_b)) continue;
                std::vector<DiskOp> combined = b_cands[i].chosen_ops;
                combined.insert(combined.end(), ob_tmp.begin(), ob_tmp.end());
                auto cand = cancel_pairs(combined);
                double s_fin = 0.0, mc_fin = 0.0;
                for (const auto &op : cand) {
                    const VecRec &vr = vecs[op.vid];
                    s_fin += vr.wk; if (vr.c > mc_fin) mc_fin = vr.c;
                }
                double tpen = (mc_fin > max_c_soft) ? pen_w * (mc_fin - max_c_soft) : 0.0;
                if (has_best_fin && bridge_s * (double)cand.size() + tpen >= best_fin_score) continue;
                auto ms = expected_step48_cc(cand, cfg.cc_trials);
                double sc = bridge_s * (double)cand.size() + (ms.first + 0.25 * ms.second) / md5_rate + tpen;
                if (!has_best_fin || sc < best_fin_score) {
                    has_best_fin = true;
                    best_fin_score = sc;
                    best_ops_fin.swap(cand);
                    best_nC = adc_plans[pi].nC;
                    best_nB = (int)ob_tmp.size();
                    best_tot_w = s_fin;
                    best_max_c = mc_fin;
                    best_ms = ms;
                }
            }
        }
        if (!has_best_fin) {
            return res;
        }

        uint32_t inv[4] = {res.delta[0], res.delta[1], res.delta[2], res.delta[3]};
        for (const auto &op : best_ops_fin) {
            const VecRec &vr = vecs[op.vid];
            for (int p = 0; p < 4; p++) inv[p] += (uint32_t)(op.sgn * (int64_t)vr.v[p]);
        }
        if (inv[0] != 0u || inv[1] != 0u || inv[2] != 0u || inv[3] != 0u) {
            fprintf(stderr, "FATAL: 4-word invariant failed %08x %08x %08x %08x\n", inv[0], inv[1], inv[2], inv[3]);
            exit(3);
        }

        res.ok = true;
        res.ops.swap(best_ops_fin);
        res.n_blocks = (int)res.ops.size();
        res.nA = (int)ops_A.size();
        res.nD = (int)ops_D.size();
        res.nC = best_nC;
        res.nB = best_nB;
        res.nAD_cmp = nAD_used;
        res.log2_sum = (best_tot_w > 0.0) ? std::log2(best_tot_w) : 0.0;
        res.max_c = best_max_c;
        res.mean_s48 = best_ms.first;
        res.std_s48 = best_ms.second;
        res.pred_s = bridge_s * (double)res.n_blocks + best_ms.first / md5_rate;
        res.score_s = best_fin_score;

        if (cfg.fast_compress) {
            quick_compress_2_3_to_1(res, bridge_s, md5_rate, max_c_soft, cfg.cc_trials);
        }
        return res;
    }

    bool find_best_pair_sum(const uint32_t tgt[4], double c_lim, int32_t &out_a, int32_t &out_b,
                            size_t max_scan_per_bucket, size_t max_bucket_pairs = 64,
                            const uint32_t *forbid_w = nullptr,
                            const std::vector<std::array<uint32_t, 4>> *forbid_list = nullptr) const {
        uint64_t sk = ((uint64_t)tgt[0] << 32) | (uint64_t)tgt[3];
        auto it = ad_sum_pairs.find(sk);
        if (it == ad_sum_pairs.end()) return false;
        auto is_forbidden = [&](const uint32_t w[4]) -> bool {
            if (forbid_w && w[0] == forbid_w[0] && w[1] == forbid_w[1] && w[2] == forbid_w[2] && w[3] == forbid_w[3])
                return true;
            if (forbid_list) {
                for (const auto &fw : *forbid_list) {
                    if (w[0] == fw[0] && w[1] == fw[1] && w[2] == fw[2] && w[3] == fw[3]) return true;
                }
            }
            return false;
        };
        bool found = false;
        double best_mc = 1e9, best_swk = 1e300;
        size_t n_bp = std::min(it->second.size(), max_bucket_pairs);
        for (size_t bpi = 0; bpi < n_bp; bpi++) {
            const auto &eids = ad_buckets[it->second[bpi]].entry_ids;
            size_t lim_n = std::min(eids.size(), max_scan_per_bucket);
            for (size_t idx = 0; idx < lim_n; idx++) {
                int32_t ei = eids[idx];
                const SignedVecRec &ea = v4map.entries[ei];
                if (ea.c > c_lim) break;
                if ((forbid_w || forbid_list) && is_forbidden(ea.w)) continue;
                uint32_t want[4] = {tgt[0] - ea.w[0], tgt[1] - ea.w[1], tgt[2] - ea.w[2], tgt[3] - ea.w[3]};
                int32_t bi = v4map.find(want);
                if (bi >= 0) {
                    const SignedVecRec &eb = v4map.entries[bi];
                    if (eb.c <= c_lim) {
                        if ((forbid_w || forbid_list) && (ei == bi || is_forbidden(eb.w))) continue;
                        double mc = (ea.c > eb.c) ? ea.c : eb.c;
                        double swk = ea.wk + eb.wk;
                        if (!found || mc < best_mc - 1e-6 || (std::abs(mc - best_mc) <= 1e-6 && swk < best_swk)) {
                            found = true; best_mc = mc; best_swk = swk; out_a = ei; out_b = bi;
                        }
                    }
                }
            }
        }
        return found;
    }

    // Exact 4-word local search: 2->1, 3->1, 4->1, 3->2, 2->2, and 1->2 tail splits
    void try_tail_splits(EvalResult &r, double bridge_s, double md5_rate, double max_c_soft,
                         int trials) const {
        if (!r.ok) return;

        struct CandMove { double proxy; int kind; std::vector<DiskOp> ops; };

        for (int iter = 0; iter < 28; iter++) {
            size_t n = r.ops.size();
            std::vector<std::array<uint32_t, 4>> W(n);
            std::vector<double> Wc(n);
            std::vector<int> mult(n, 0);
            std::vector<double> eff_c(n, 0.0);
            for (size_t i = 0; i < n; i++) {
                const VecRec &v = vecs[r.ops[i].vid];
                Wc[i] = v.c;
                for (int p = 0; p < 4; p++) W[i][p] = (r.ops[i].sgn > 0) ? v.v[p] : (0u - v.v[p]);
            }
            std::vector<std::array<uint32_t, 4>> dup_forbid;
            for (size_t i = 0; i < n; i++) {
                int m = 0;
                for (size_t j = 0; j < n; j++) if (W[i] == W[j]) m++;
                mult[i] = m;
                eff_c[i] = Wc[i] + ((m > 1) ? std::log2((double)m) : 0.0);
                if (m >= 2 && Wc[i] >= 26.8) {
                    bool seen = false;
                    for (const auto &fw : dup_forbid) if (fw == W[i]) { seen = true; break; }
                    if (!seen) dup_forbid.push_back(W[i]);
                }
            }

            std::vector<CandMove> moves;
            moves.reserve(128);
            double c_cap = std::max(max_c_soft, r.max_c);
            double dedup_c_ceil = std::max(max_c_soft + 0.55, r.max_c + 0.25);

            // 1) 2-for-1, 3-for-1, and 4-for-1
            for (size_t i = 0; i < n; i++) {
                for (size_t j = i + 1; j < n; j++) {
                    uint32_t s2[4] = {W[i][0] + W[j][0], W[i][1] + W[j][1], W[i][2] + W[j][2], W[i][3] + W[j][3]};
                    int32_t h2 = v4map.find(s2);
                    if (h2 >= 0 && v4map.entries[h2].c <= c_cap + 0.25) {
                        std::vector<DiskOp> cand;
                        cand.reserve(n - 1);
                        for (size_t x = 0; x < n; x++) if (x != i && x != j) cand.push_back(r.ops[x]);
                        cand.push_back({v4map.entries[h2].sgn, v4map.entries[h2].vid});
                        moves.push_back({proxy_score_ops(cand, bridge_s, md5_rate, max_c_soft), 21, std::move(cand)});
                    }
                    for (size_t k = j + 1; k < n; k++) {
                        uint32_t s3[4] = {s2[0] + W[k][0], s2[1] + W[k][1], s2[2] + W[k][2], s2[3] + W[k][3]};
                        int32_t h3 = v4map.find(s3);
                        if (h3 >= 0 && v4map.entries[h3].c <= c_cap + 0.3) {
                            std::vector<DiskOp> cand;
                            cand.reserve(n - 2);
                            for (size_t x = 0; x < n; x++) if (x != i && x != j && x != k) cand.push_back(r.ops[x]);
                            cand.push_back({v4map.entries[h3].sgn, v4map.entries[h3].vid});
                            moves.push_back({proxy_score_ops(cand, bridge_s, md5_rate, max_c_soft), 31, std::move(cand)});
                        }
                        if (iter < 2 && n <= 36) {
                            for (size_t l = k + 1; l < n; l++) {
                                uint32_t s4[4] = {s3[0] + W[l][0], s3[1] + W[l][1], s3[2] + W[l][2], s3[3] + W[l][3]};
                                int32_t h4 = v4map.find(s4);
                                if (h4 >= 0 && v4map.entries[h4].c <= c_cap + 0.4) {
                                    std::vector<DiskOp> cand;
                                    cand.reserve(n - 3);
                                    for (size_t x = 0; x < n; x++) if (x != i && x != j && x != k && x != l) cand.push_back(r.ops[x]);
                                    cand.push_back({v4map.entries[h4].sgn, v4map.entries[h4].vid});
                                    moves.push_back({proxy_score_ops(cand, bridge_s, md5_rate, max_c_soft), 41, std::move(cand)});
                                }
                            }
                        }
                    }
                }
            }

            // 2) 1-for-2 tail splits (including duplicate-breaking splits using eff_c = Wc + log2(mult)!)
            for (size_t wi = 0; wi < n; wi++) {
                bool dup_hi = (mult[wi] >= 2 && eff_c[wi] >= 28.2);
                if (Wc[wi] <= 28.0 && !dup_hi) continue;
                double c_lim = dup_hi ? std::min(eff_c[wi] - 0.15, dedup_c_ceil)
                                      : ((Wc[wi] > max_c_soft) ? std::min(Wc[wi] - 0.08, max_c_soft + 0.1) : (Wc[wi] - 0.15));
                int32_t ea = -1, eb = -1;
                if (find_best_pair_sum(W[wi].data(), c_lim, ea, eb, 4096, 128,
                                       dup_hi ? W[wi].data() : nullptr,
                                       dup_hi ? &dup_forbid : nullptr)) {
                    std::vector<DiskOp> cand;
                    cand.reserve(n + 1);
                    for (size_t x = 0; x < n; x++) if (x != wi) cand.push_back(r.ops[x]);
                    cand.push_back({v4map.entries[ea].sgn, v4map.entries[ea].vid});
                    cand.push_back({v4map.entries[eb].sgn, v4map.entries[eb].vid});
                    moves.push_back({proxy_score_ops(cand, bridge_s, md5_rate, max_c_soft), 12, std::move(cand)});
                }
            }

            // 3) 2-for-2 replacements (0 extra blocks: lowers max_c, exp_step48, AND shatters mult>=2 stacks!)
            for (size_t i = 0; i < n; i++) {
                for (size_t j = i + 1; j < n; j++) {
                    bool is_same_dup = (W[i] == W[j]);
                    bool breaks_dup = is_same_dup
                                   || (mult[i] >= 2 && eff_c[i] >= 28.2)
                                   || (mult[j] >= 2 && eff_c[j] >= 28.2);
                    double pij_max = std::max(Wc[i], Wc[j]);
                    double eff_max = std::max(eff_c[i], eff_c[j]);
                    if (pij_max <= 26.5 && !breaks_dup) continue;
                    uint32_t s2[4] = {W[i][0] + W[j][0], W[i][1] + W[j][1], W[i][2] + W[j][2], W[i][3] + W[j][3]};
                    int32_t ea = -1, eb = -1;
                    double c_lim = breaks_dup ? std::min(eff_max - 0.10, dedup_c_ceil) : (pij_max - 0.03);
                    size_t scan_lim = (pij_max > max_c_soft || breaks_dup) ? 2500 : 400;
                    size_t bp_lim   = (pij_max > max_c_soft || breaks_dup) ? 96   : 14;
                    const uint32_t *forbid = nullptr;
                    if (is_same_dup || (mult[i] >= 2 && eff_c[i] >= eff_c[j])) forbid = W[i].data();
                    else if (mult[j] >= 2 && eff_c[j] >= 28.2) forbid = W[j].data();
                    if (find_best_pair_sum(s2, c_lim, ea, eb, scan_lim, bp_lim, forbid,
                                           breaks_dup ? &dup_forbid : nullptr)) {
                        double new_wk = v4map.entries[ea].wk + v4map.entries[eb].wk;
                        double old_wk = vecs[r.ops[i].vid].wk + vecs[r.ops[j].vid].wk;
                        double new_mc = std::max(v4map.entries[ea].c, v4map.entries[eb].c);
                        if (breaks_dup || new_wk < old_wk * 0.98 || new_mc < pij_max - 0.05) {
                            std::vector<DiskOp> cand;
                            cand.reserve(n);
                            for (size_t x = 0; x < n; x++) if (x != i && x != j) cand.push_back(r.ops[x]);
                            cand.push_back({v4map.entries[ea].sgn, v4map.entries[ea].vid});
                            cand.push_back({v4map.entries[eb].sgn, v4map.entries[eb].vid});
                            moves.push_back({proxy_score_ops(cand, bridge_s, md5_rate, max_c_soft), 22, std::move(cand)});
                        }
                    }
                }
            }

            // 3b) by_adc duplicate-breaking variant swaps (0-block symmetric pair swap, cross-op swap, and 1-op + b_map!)
            {
                std::vector<uint8_t> done_dup_key(n, 0);
                for (size_t i = 0; i < n; i++) {
                    if (mult[i] < 2 || eff_c[i] < 28.2 || done_dup_key[i]) continue;
                    // Mark identical ops so we only generate swaps once per duplicate group
                    size_t second_i = n;
                    for (size_t j = i + 1; j < n; j++) {
                        if (W[j] == W[i]) {
                            done_dup_key[j] = 1;
                            if (second_i == n) second_i = j;
                        }
                    }
                    const DiskOp &opi = r.ops[i];
                    const VecRec &vi = vecs[opi.vid];
                    auto it = by_adc.find(AdcKey{vi.v[0], vi.v[3], vi.v[2]});
                    if (it == by_adc.end() || it->second.len <= 1u) continue;

                    double var_c_lim = std::min(eff_c[i] - 0.05, dedup_c_ceil);
                    struct VarDelta { uint32_t vid; uint32_t db; double c; };
                    std::vector<VarDelta> vars;
                    vars.reserve(it->second.len);
                    for (uint32_t q = 0; q < it->second.len; q++) {
                        uint32_t vid2 = by_adc_items[it->second.off + q];
                        if (vid2 == opi.vid) continue;
                        if (vecs[vid2].c > var_c_lim) continue;
                        uint32_t w1_new = (opi.sgn > 0) ? vecs[vid2].v[1] : (0u - vecs[vid2].v[1]);
                        uint32_t db = w1_new - W[i][1];
                        if (db != 0u) vars.push_back({vid2, db, vecs[vid2].c});
                    }
                    if (vars.empty()) continue;

                    // 5a) 0-extra-block symmetric pair swap: replace two copies of W[i] with (va, vb) where db_a + db_b == 0
                    if (second_i < n) {
                        for (size_t a = 0; a < vars.size(); a++) {
                            for (size_t b = a; b < vars.size(); b++) {
                                if (vars[a].db + vars[b].db != 0u) continue;
                                std::vector<DiskOp> cand = r.ops;
                                cand[i] = {opi.sgn, vars[a].vid};
                                cand[second_i] = {opi.sgn, vars[b].vid};
                                moves.push_back({proxy_score_ops(cand, bridge_s, md5_rate, max_c_soft), 22, std::move(cand)});
                            }
                        }
                    }

                    // 5b) 1-copy by_adc variant swap + cheap b_map[-db] compensator
                    for (const auto &vd : vars) {
                        uint32_t need_b = 0u - vd.db;
                        int32_t bi = b_map.get(need_b);
                        if (bi >= 0) {
                            const DiffRec &dr = b_diffs[bi];
                            if (dr.op_len <= 4u && dr.max_c <= eff_c[i] - 0.5) {
                                std::vector<DiskOp> cand = r.ops;
                                cand[i] = {opi.sgn, vd.vid};
                                for (uint32_t q = 0; q < dr.op_len; q++) cand.push_back(ops_pool[dr.op_off + q]);
                                moves.push_back({proxy_score_ops(cand, bridge_s, md5_rate, max_c_soft), 12, std::move(cand)});
                            }
                        }
                    }

                    // 5c) Cross-op 0-extra-block by_adc swap: swap op[i] -> va and another op[j] -> vb where db_i + db_j == 0
                    for (size_t j = 0; j < n; j++) {
                        if (j == i || W[j] == W[i]) continue;
                        const DiskOp &opj = r.ops[j];
                        const VecRec &vj = vecs[opj.vid];
                        auto itj = by_adc.find(AdcKey{vj.v[0], vj.v[3], vj.v[2]});
                        if (itj == by_adc.end() || itj->second.len <= 1u) continue;
                        double var_cj_lim = std::min(std::max(eff_c[i], eff_c[j]) - 0.05, dedup_c_ceil);
                        for (uint32_t q = 0; q < itj->second.len; q++) {
                            uint32_t vidj = by_adc_items[itj->second.off + q];
                            if (vidj == opj.vid || vecs[vidj].c > var_cj_lim) continue;
                            uint32_t w1j_new = (opj.sgn > 0) ? vecs[vidj].v[1] : (0u - vecs[vidj].v[1]);
                            uint32_t dbj = w1j_new - W[j][1];
                            if (dbj == 0u) continue;
                            for (const auto &vd : vars) {
                                if (vd.db + dbj == 0u) {
                                    std::vector<DiskOp> cand = r.ops;
                                    cand[i] = {opi.sgn, vd.vid};
                                    cand[j] = {opj.sgn, vidj};
                                    moves.push_back({proxy_score_ops(cand, bridge_s, md5_rate, max_c_soft), 22, std::move(cand)});
                                }
                            }
                        }
                    }
                }
            }

            // 4) 3-for-2 replacements (-1 block)
            if (iter < 18) {
                double lim32 = c_cap + 0.05;
                for (size_t i = 0; i < n; i++) {
                    for (size_t j = i + 1; j < n; j++) {
                        uint32_t s2[4] = {W[i][0] + W[j][0], W[i][1] + W[j][1], W[i][2] + W[j][2], W[i][3] + W[j][3]};
                        for (size_t k = j + 1; k < n; k++) {
                            uint32_t s3[4] = {s2[0] + W[k][0], s2[1] + W[k][1], s2[2] + W[k][2], s2[3] + W[k][3]};
                            int32_t ea = -1, eb = -1;
                            if (find_best_pair_sum(s3, lim32, ea, eb, 220, 6)) {
                                std::vector<DiskOp> cand;
                                cand.reserve(n - 1);
                                for (size_t x = 0; x < n; x++) if (x != i && x != j && x != k) cand.push_back(r.ops[x]);
                                cand.push_back({v4map.entries[ea].sgn, v4map.entries[ea].vid});
                                cand.push_back({v4map.entries[eb].sgn, v4map.entries[eb].vid});
                                moves.push_back({proxy_score_ops(cand, bridge_s, md5_rate, max_c_soft), 32, std::move(cand)});
                            }
                        }
                    }
                }
            }

            if (moves.empty()) break;
            std::sort(moves.begin(), moves.end(), [](const CandMove &a, const CandMove &b) { return a.proxy < b.proxy; });

            double best_sc = r.score_s;
            std::vector<DiskOp> best_cand;
            double best_mc = r.max_c, best_tw = 0.0;
            std::pair<double, double> best_ms = {r.mean_s48, r.std_s48};
            int best_kind = 0;

            size_t eval_limit = std::min<size_t>(18, moves.size());
            for (size_t mi = 0; mi < moves.size(); mi++) {
                if (mi >= eval_limit && moves[mi].kind != 12) continue;
                auto cand = cancel_pairs(moves[mi].ops);
                uint32_t inv[4] = {r.delta[0], r.delta[1], r.delta[2], r.delta[3]};
                double maxc = 0.0, tw = 0.0;
                for (const auto &op : cand) {
                    const VecRec &v = vecs[op.vid];
                    for (int p = 0; p < 4; p++) inv[p] += (uint32_t)(op.sgn * (int64_t)v.v[p]);
                    if (v.c > maxc) maxc = v.c;
                    tw += v.wk;
                }
                if (inv[0] || inv[1] || inv[2] || inv[3]) continue;
                auto ms = expected_step48_cc(cand, trials);
                double pen = (maxc > max_c_soft) ? pen_w * (maxc - max_c_soft) : 0.0;
                double sc = bridge_s * (double)cand.size() + (ms.first + 0.25 * ms.second) / md5_rate + pen;
                if (sc < best_sc - 1e-6) {
                    best_sc = sc; best_cand.swap(cand); best_mc = maxc; best_tw = tw; best_ms = ms; best_kind = moves[mi].kind;
                }
            }

            if (best_kind != 0) {
                r.ops.swap(best_cand);
                r.n_blocks = (int)r.ops.size();
                r.max_c = best_mc;
                r.log2_sum = (best_tw > 0.0) ? std::log2(best_tw) : 0.0;
                r.mean_s48 = best_ms.first;
                r.std_s48 = best_ms.second;
                r.pred_s = bridge_s * (double)r.n_blocks + best_ms.first / md5_rate;
                r.score_s = best_sc;
            } else {
                break;
            }
        }

        uint32_t inv[4] = {r.delta[0], r.delta[1], r.delta[2], r.delta[3]};
        for (const auto &op : r.ops) {
            for (int p = 0; p < 4; p++) inv[p] += (uint32_t)(op.sgn * (int64_t)vecs[op.vid].v[p]);
        }
        if (inv[0] || inv[1] || inv[2] || inv[3]) {
            fprintf(stderr, "FATAL: tail split invariant failed\n");
            exit(3);
        }
    }

    void print_best_json(const EvalResult &r, int n_hits, int n_evaluated, int n_feasible, double eval_s) const {
        if (!r.ok) {
            printf("BEST_JSON {\"ok\":false,\"n_hits\":%d,\"n_evaluated\":%d,\"n_feasible\":%d,\"eval_s\":%.4f}\n",
                   n_hits, n_evaluated, n_feasible, eval_s);
            fflush(stdout);
            return;
        }
        // Final strict 4-word mod 2^32 invariant check before emission
        uint32_t inv[4] = {r.delta[0], r.delta[1], r.delta[2], r.delta[3]};
        for (const auto &op : r.ops) {
            const VecRec &vr = vecs[op.vid];
            for (int p = 0; p < 4; p++) inv[p] += (uint32_t)(op.sgn * (int64_t)vr.v[p]);
        }
        if (inv[0] || inv[1] || inv[2] || inv[3]) {
            fprintf(stderr, "FATAL: final emit 4-word invariant failed %08x %08x %08x %08x\n",
                    inv[0], inv[1], inv[2], inv[3]);
            exit(3);
        }

        char m_hex[129];
        for (int i = 0; i < 16; i++) {
            uint32_t w = r.m_words[i];
            snprintf(m_hex + i * 8, 9, "%02x%02x%02x%02x",
                     w & 0xffu, (w >> 8) & 0xffu, (w >> 16) & 0xffu, (w >> 24) & 0xffu);
        }
        m_hex[128] = '\0';

        printf("BEST_JSON {\"ok\":true,\"rec\":{\"ok\":true,\"n_hits_in\":%d,\"n_evaluated\":%d,\"n_feasible\":%d,"
               "\"n_blocks\":%d,\"nA\":%d,\"nD\":%d,\"nAD_cmp\":%d,\"nC\":%d,\"nB\":%d,"
               "\"log2_sum\":%.3f,\"exp_step48\":%lld,\"std_step48\":%lld,\"max_cost\":%.3f,"
               "\"pred_s\":%.2f,\"score_s\":%.2f,\"eval_s\":%.4f,\"md5_compress_calls\":%llu},"
               "\"elim\":{\"H1\":[\"%08x\",\"%08x\",\"%08x\",\"%08x\"],"
               "\"H2\":[\"%08x\",\"%08x\",\"%08x\",\"%08x\"],"
               "\"m_rerand_hex\":\"%s\",\"W\":[",
               n_hits, n_evaluated, n_feasible, r.n_blocks, r.nA, r.nD, r.nAD_cmp, r.nC, r.nB,
               r.log2_sum, (long long)llround(r.mean_s48), (long long)llround(r.std_s48), r.max_c,
               r.pred_s, r.score_s, eval_s,
               (unsigned long long)md5_compress_calls.load(std::memory_order_relaxed),
               r.H1p[0], r.H1p[1], r.H1p[2], r.H1p[3],
               r.H2p[0], r.H2p[1], r.H2p[2], r.H2p[3],
               m_hex);
        for (size_t i = 0; i < r.ops.size(); i++) {
            const DiskOp &op = r.ops[i];
            const VecRec &vr = vecs[op.vid];
            uint32_t w[4];
            for (int p = 0; p < 4; p++) w[p] = (op.sgn > 0) ? vr.v[p] : (0u - vr.v[p]);
            printf("%s[\"%08x\",\"%08x\",\"%08x\",\"%08x\"]", i ? "," : "", w[0], w[1], w[2], w[3]);
        }
        printf("],\"W_costs\":[");
        for (size_t i = 0; i < r.ops.size(); i++) {
            printf("%s%.4f", i ? "," : "", vecs[r.ops[i].vid].c);
        }
        printf("],\"dA\":\"%08x\",\"dB\":\"%08x\",\"dC\":\"%08x\",\"dD\":\"%08x\"}}\n",
               r.delta[0], r.delta[1], r.delta[2], r.delta[3]);
        fflush(stdout);
    }
};

static bool parse_hit_line(const char *line, RawHit &h) {
    const char *p = line;
    if (!strncmp(p, "HIT ", 4)) p += 4;
    int nf = sscanf(p, "%x %x %x %x %x %x %x %x %x %x %x %x %x %x %x %x %d %d",
                    &h.m[0], &h.m[1], &h.m[2], &h.m[3], &h.m[4], &h.m[5], &h.m[6], &h.m[7],
                    &h.m[8], &h.m[9], &h.m[10], &h.m[11], &h.m[12], &h.m[13], &h.m[14], &h.m[15],
                    &h.ai, &h.di);
    return nf == 18;
}

// Parallel Stage-0 pre-rank + top-K diverse selection + Stage-1 fast beam evaluation
static void eval_batch_preranked(
    EvalTables &T, ThreadPool &pool,
    const uint32_t H1[4], const uint32_t H2[4],
    const std::vector<RawHit> &batch,
    double bridge_s, double md5_rate, double max_c_soft,
    const EvalTables::EvalConfig &fast_cfg, int preselect_k,
    std::vector<EvalTables::EvalResult> &feasible,
    int &n_evaluated_acc, int &batch_ok_out, std::vector<size_t> &new_idxs_out)
{
    batch_ok_out = 0;
    new_idxs_out.clear();
    if (batch.empty()) return;

    std::vector<EvalTables::PreHit> pre(batch.size());
    pool.parallel_for(batch.size(), [&](size_t idx) {
        pre[idx] = T.prerank_one(H1, H2, batch[idx], bridge_s, md5_rate, max_c_soft);
    });

    std::vector<size_t> picks;
    if (preselect_k <= 0 || (int)batch.size() <= preselect_k) {
        picks.resize(batch.size());
        for (size_t i = 0; i < batch.size(); i++) picks[i] = i;
    } else {
        std::vector<size_t> order(batch.size());
        for (size_t i = 0; i < batch.size(); i++) order[i] = i;
        std::vector<uint8_t> chosen(batch.size(), 0);
        auto add_top = [&](auto cmp, size_t take) {
            size_t k = std::min(take, order.size());
            std::partial_sort(order.begin(), order.begin() + k, order.end(), cmp);
            for (size_t i = 0; i < k; i++) {
                if (!chosen[order[i]]) { chosen[order[i]] = 1; picks.push_back(order[i]); }
            }
        };
        size_t main_k = (size_t)std::max(8, preselect_k * 3 / 4);
        size_t aux_k  = (size_t)std::max(4, (preselect_k - (int)main_k) / 2);
        // 1) Top by combined rank_sc
        add_top([&](size_t a, size_t b) { return pre[a].rank_sc < pre[b].rank_sc; }, main_k);
        // 2) Top by lowest max_c_ad (tie-break by nAD_cmp, rank_sc)
        add_top([&](size_t a, size_t b) {
            if (std::abs(pre[a].max_c_ad - pre[b].max_c_ad) > 1e-4) return pre[a].max_c_ad < pre[b].max_c_ad;
            if (pre[a].nAD_cmp != pre[b].nAD_cmp) return pre[a].nAD_cmp < pre[b].nAD_cmp;
            return pre[a].rank_sc < pre[b].rank_sc;
        }, aux_k);
        // 3) Top by lowest compressed nAD_cmp (tie-break by rank_sc)
        add_top([&](size_t a, size_t b) {
            if (pre[a].nAD_cmp != pre[b].nAD_cmp) return pre[a].nAD_cmp < pre[b].nAD_cmp;
            return pre[a].rank_sc < pre[b].rank_sc;
        }, aux_k);
        if ((int)picks.size() < preselect_k) {
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pre[a].rank_sc < pre[b].rank_sc; });
            for (size_t i = 0; i < order.size() && (int)picks.size() < preselect_k; i++) {
                if (!chosen[order[i]]) { chosen[order[i]] = 1; picks.push_back(order[i]); }
            }
        }
    }

    n_evaluated_acc += (int)picks.size();
    std::vector<EvalTables::EvalResult> res(picks.size());
    pool.parallel_for(picks.size(), [&](size_t qi) {
        const auto &ph = pre[picks[qi]];
        res[qi] = T.eval_one_hit(H1, H2, ph.raw.m, ph.raw.ai, ph.raw.di,
                                 bridge_s, md5_rate, max_c_soft, fast_cfg,
                                 ph.H1p, ph.H2p, fast_cfg.use_ad_compress ? &ph.ops_ad_cmp : nullptr);
    });

    for (auto &r : res) {
        if (r.ok) {
            batch_ok_out++;
            new_idxs_out.push_back(feasible.size());
            feasible.push_back(std::move(r));
        }
    }
}

static EvalTables::EvalResult refine_top_k(
    const EvalTables &T, ThreadPool &pool,
    const uint32_t H1[4], const uint32_t H2[4],
    std::vector<EvalTables::EvalResult> &feasible,
    double bridge_s, double md5_rate, double max_c_soft, int refine_k)
{
    if (feasible.empty()) return {};
    std::sort(feasible.begin(), feasible.end(), [](const auto &a, const auto &b) {
        return a.score_s < b.score_s;
    });

    std::vector<size_t> picks;
    std::vector<uint8_t> chosen(feasible.size(), 0);
    size_t k_main = std::min<size_t>((size_t)refine_k, feasible.size());
    for (size_t i = 0; i < k_main; i++) { picks.push_back(i); chosen[i] = 1; }

    if (feasible.size() > k_main) {
        size_t best_mc_i = 0, best_nb_i = 0, best_pred_i = 0;
        for (size_t i = 1; i < feasible.size(); i++) {
            if (feasible[i].max_c < feasible[best_mc_i].max_c) best_mc_i = i;
            if (feasible[i].n_blocks < feasible[best_nb_i].n_blocks) best_nb_i = i;
            if (feasible[i].pred_s < feasible[best_pred_i].pred_s) best_pred_i = i;
        }
        for (size_t bi : {best_mc_i, best_nb_i, best_pred_i}) {
            if (!chosen[bi]) { picks.push_back(bi); chosen[bi] = 1; }
        }
    }

    EvalTables::EvalConfig ref_cmp;
    ref_cmp.beam_w = 48;
    ref_cmp.var_bw = 36;
    ref_cmp.cc_trials = 48;
    ref_cmp.top_c = 8;
    ref_cmp.keep_adc = 3;
    ref_cmp.top_b = 6;
    ref_cmp.probe_budget = 131072;
    ref_cmp.fast_compress = false;
    ref_cmp.use_ad_compress = true;

    EvalTables::EvalConfig ref_raw = ref_cmp;
    ref_raw.use_ad_compress = false;
    ref_raw.beam_w = 36;
    ref_raw.var_bw = 28;
    ref_raw.probe_budget = 65536;

    std::vector<EvalTables::EvalResult> refined(picks.size());
    pool.parallel_for(picks.size(), [&](size_t idx) {
        const auto &src = feasible[picks[idx]];
        auto ref1 = T.eval_one_hit(H1, H2, src.m_words, src.a_idx, src.d_idx,
                                   bridge_s, md5_rate, max_c_soft, ref_cmp, src.H1p, src.H2p);
        EvalTables::EvalResult cand = (ref1.ok && ref1.score_s < src.score_s) ? std::move(ref1) : src;
        if (idx < 2) {
            auto ref2 = T.eval_one_hit(H1, H2, src.m_words, src.a_idx, src.d_idx,
                                       bridge_s, md5_rate, max_c_soft, ref_raw, src.H1p, src.H2p);
            if (ref2.ok && ref2.score_s < cand.score_s) cand = std::move(ref2);
        }
        T.try_tail_splits(cand, bridge_s, md5_rate, max_c_soft, 64);
        refined[idx] = std::move(cand);
    });

    EvalTables::EvalResult best = feasible[0];
    for (auto &c : refined) {
        if (c.ok && c.score_s < best.score_s) best = std::move(c);
    }
    return best;
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    const char *tab_path = "build/eval_tables_default.bin";
    const char *dnodes_path = "build/d_nodes_default.bin";
    int daemon = 0;
    double max_c_soft = 29.5;
    double pen_w = 0.0;
    int n_threads = 8;
    int refine_k = 32;
    int preselect_k = 128;
    double def_bridge_s = 0.09;
    double def_md5_rate = 4.50e8;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--daemon")) daemon = 1;
        else if (!strcmp(argv[i], "--tables") && i + 1 < argc) tab_path = argv[++i];
        else if (!strcmp(argv[i], "--dnodes") && i + 1 < argc) dnodes_path = argv[++i];
        else if (!strcmp(argv[i], "--max-c-soft") && i + 1 < argc) max_c_soft = atof(argv[++i]);
        else if (!strcmp(argv[i], "--pen-w") && i + 1 < argc) pen_w = atof(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--refine-k") && i + 1 < argc) refine_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--preselect-k") && i + 1 < argc) preselect_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bridge-s") && i + 1 < argc) def_bridge_s = atof(argv[++i]);
        else if (!strcmp(argv[i], "--md5-rate") && i + 1 < argc) def_md5_rate = atof(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 2; }
    }
    if (!daemon) {
        fprintf(stderr, "Usage: %s --daemon [--tables T] [--dnodes D] [--threads N]\n", argv[0]);
        return 2;
    }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 16) n_threads = 16;
    if (refine_k < 2) refine_k = 2;

    EvalTables T;
    T.pen_w = pen_w;
    if (!T.load(tab_path, dnodes_path, max_c_soft, def_bridge_s, def_md5_rate)) return 2;
    ThreadPool pool(n_threads);

    EvalTables::EvalConfig fast_cfg;
    fast_cfg.beam_w = 24;
    fast_cfg.var_bw = 20;
    fast_cfg.cc_trials = 12;
    fast_cfg.top_c = 4;
    fast_cfg.keep_adc = 2;
    fast_cfg.top_b = 4;
    fast_cfg.probe_budget = 65536;
    fast_cfg.fast_compress = true;
    fast_cfg.use_ad_compress = true;

    printf("DAEMON_READY load_s=%.4f vecs=%zu A=%zu D=%d d_bytes=%zu C=%zu C4=%zu B=%zu max_c_soft=%.2f pen_w=%.2f threads=%d refine_k=%d preselect_k=%d\n",
           T.load_s, T.vecs.size(), T.a_nodes.size(), T.n_d_nodes, T.d_nodes_bytes,
           T.c_diffs.size(), T.c4_diffs.size(), T.b_diffs.size(), max_c_soft, pen_w, n_threads, refine_k, preselect_k);
    fflush(stdout);

    uint32_t H1[4] = {}, H2[4] = {};
    double bridge_s = def_bridge_s, md5_rate = def_md5_rate;
    std::vector<EvalTables::EvalResult> feasible;
    int n_hits = 0, n_evaluated = 0;
    double eval_acc = 0.0;

    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        if (!strncmp(line, "QUIT", 4)) break;
        if (!strncmp(line, "START ", 6)) {
            bridge_s = def_bridge_s; md5_rate = def_md5_rate;
            int nf = sscanf(line + 6, "%x %x %x %x %x %x %x %x %lf %lf",
                            &H1[0], &H1[1], &H1[2], &H1[3], &H2[0], &H2[1], &H2[2], &H2[3],
                            &bridge_s, &md5_rate);
            if (nf < 8) { printf("ERR bad_start\n"); fflush(stdout); continue; }
            feasible.clear();
            T.md5_compress_calls.store(0, std::memory_order_relaxed);
            n_hits = 0; n_evaluated = 0;
            eval_acc = 0.0;
            printf("OK\n");
            fflush(stdout);
        } else if (!strncmp(line, "HIT_BATCH ", 10)) {
            int nb = atoi(line + 10);
            if (nb < 0) nb = 0;
            std::vector<RawHit> batch;
            batch.reserve((size_t)nb);
            for (int bi = 0; bi < nb; bi++) {
                if (!fgets(line, sizeof(line), stdin)) break;
                RawHit rh;
                if (parse_hit_line(line, rh)) batch.push_back(rh);
            }
            double te0 = now_sec();
            n_hits += (int)batch.size();
            int batch_ok = 0;
            std::vector<size_t> new_idxs;
            eval_batch_preranked(T, pool, H1, H2, batch, bridge_s, md5_rate, max_c_soft,
                                 fast_cfg, preselect_k, feasible, n_evaluated, batch_ok, new_idxs);
            if (!new_idxs.empty()) {
                std::sort(new_idxs.begin(), new_idxs.end(), [&](size_t a, size_t b) {
                    return feasible[a].score_s < feasible[b].score_s;
                });
                size_t k_opt = std::min<size_t>(2, new_idxs.size());
                pool.parallel_for(k_opt, [&](size_t qi) {
                    T.try_tail_splits(feasible[new_idxs[qi]], bridge_s, md5_rate, max_c_soft, 32);
                });
            }
            double best_sc = 1e18, best_mc = 1e9, best_exp = 0.0, best_pred = 1e18;
            int best_blks = 999;
            for (const auto &f : feasible) {
                if (f.score_s < best_sc) {
                    best_sc = f.score_s; best_mc = f.max_c; best_blks = f.n_blocks;
                    best_exp = f.mean_s48; best_pred = f.pred_s;
                }
            }
            eval_acc += now_sec() - te0;
            printf("BATCH_JSON {\"ok\":%s,\"n_batch\":%zu,\"n_batch_feasible\":%d,\"n_hits\":%d,\"n_evaluated\":%d,\"n_feasible\":%zu,"
                   "\"best_score_s\":%.3f,\"best_pred_s\":%.3f,\"best_n_blocks\":%d,\"best_max_c\":%.3f,\"best_exp_step48\":%lld}\n",
                   feasible.empty() ? "false" : "true", batch.size(), batch_ok, n_hits, n_evaluated, feasible.size(),
                   feasible.empty() ? 0.0 : best_sc, feasible.empty() ? 0.0 : best_pred,
                   feasible.empty() ? 0 : best_blks, feasible.empty() ? 0.0 : best_mc,
                   feasible.empty() ? 0LL : (long long)llround(best_exp));
            fflush(stdout);
        } else if (!strncmp(line, "FINISH", 6)) {
            double tr0 = now_sec();
            int n_feas = (int)feasible.size();
            auto best = refine_top_k(T, pool, H1, H2, feasible, bridge_s, md5_rate, max_c_soft, refine_k);
            eval_acc += now_sec() - tr0;
            T.print_best_json(best, n_hits, n_evaluated, n_feas, eval_acc);
        } else {
            printf("ERR unknown_cmd\n");
            fflush(stdout);
        }
    }
    return 0;
}
