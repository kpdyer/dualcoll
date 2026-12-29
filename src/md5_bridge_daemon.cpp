/*
 * md5_bridge_daemon.cpp - Round-1 SAT path connection for shared MD5 blocks.
 *
 * Given chaining states (H_A, H_B), finds shared words M_0..M_10 yielding
 * Q'_8 = Q_8, Q'_9 = Q_9, Q'_{10} = Q_{10}, dQ_7 = +/-2^9, and Q_{9,31} = Q_{10,31} = 0
 * while ensuring active dual-branch Q_8 tunnel bits (Q_{9,j} = 0, Q_{10,j} = 1,
 * and Q_{7,j} - Q_{6,j} = Q'_{7,j} - Q'_{6,j}). Uses a 2-carry dQ_3 precheck and
 * a 56-state bit-serial carry dynamic program over steps 4..5 to prune infeasible
 * (M_0..M_3) prefixes before racing portfolio Kissat threads on a compact
 * differential CNF encoding of steps 5..10.
 */
#include <atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <signal.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include <cstddef>
extern "C" {
#include "kissat.h"
}

#include "md5_common.h"

typedef uint32_t u32;
typedef uint64_t u64;

static inline int bit32(u32 x, int b) { return (int)((x >> b) & 1u); }

static inline void step_r1(u32 *a, u32 *b, u32 *c, u32 *d, u32 mt, int t, u32 *q_out) {
    u32 nb = *b + rotl32(*a + F_fn(*b, *c, *d) + mt + H_MD5_K[t], H_MD5_S[t]);
    *a = *d; *d = *c; *c = *b; *b = nb;
    *q_out = nb;
}

/* One t45 DP transition (mirrors t45_coupled_count). Returns next idx or -1. */
static inline int t45_trans(int idx, int q4b, int b,
                            int q1b, int q1pb, int q2b, int q2pb, int q3b, int q3pb,
                            int dq4b, int nq3b, int bbnd, int tb) {
    int leq = idx & 1;
    int cb0 = (idx >> 1) & 1;
    int t = idx >> 2;
    int cq4 = t / 7;
    int cu5 = (t % 7) - 3;
    if (b == 7 && !leq) return -1; /* low-7 field boundary filter */
    int sq4 = q4b + dq4b + cq4;
    int q4pb = sq4 & 1;
    int ncq4 = sq4 >> 1;
    int sb0 = q4b + nq3b + cb0;
    int b0b = sb0 & 1;
    int ncb0 = sb0 >> 1;
    int nleq = (b0b < bbnd || (b0b == bbnd && leq)) ? 1 : 0;
    int fb = q4b ? q3b : q2b;
    int fpb = q4pb ? q3pb : q2pb;
    int su5 = (q1pb - q1b) + (fpb - fb) + cu5;
    int xb = su5 & 1;
    if (tb >= 0 && xb != tb) return -1;
    int ncu5 = (su5 - xb) / 2;
    if (ncq4 > 1 || ncu5 < -3 || ncu5 > 3) return -1;
    return ((ncq4 * 7 + (ncu5 + 3)) * 2 + ncb0) * 2 + nleq;
}

static const uint8_t T45_CQ4[56] = {
    0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,
    1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1
};
static const int8_t T45_CU5[56] = {
    -3,-3,-3,-3, -2,-2,-2,-2, -1,-1,-1,-1, 0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
    -3,-3,-3,-3, -2,-2,-2,-2, -1,-1,-1,-1, 0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3
};

static u64 t45_coupled_count(const u32 S1[4], const u32 S2[4], int sign, u32 dQ4, u32 D) {
    u32 q1 = S1[3], q2 = S1[2], q3 = S1[1];
    u32 q1p = S2[3], q2p = S2[2], q3p = S2[1];
    u32 neg_q3 = 0u - q3;
    u32 bnd_lo = 127u - (D & 0x7Fu);
    u32 bnd_hi = 0x1FFFFFFu - (D >> 7);
    u32 tgt = (sign > 0) ? 4u : 0x1FCu;

    /* Shared prefix b = 0..19 (independent of borrow). */
    u64 dp20[56], ndp[56];
    memset(dp20, 0, sizeof(dp20));
    dp20[((0 * 7 + 3) * 2 + 0) * 2 + 1] = 1ULL;
    int alive = 1;

    for (int b = 0; b < 20; b++) {
        if (b == 7) {
            alive = 0;
            for (int idx = 0; idx < 56; idx += 2) dp20[idx] = 0ULL;
            for (int idx = 1; idx < 56; idx += 2) if (dp20[idx]) { alive = 1; break; }
            if (!alive) return 0ULL;
        }
        int dq1b = (int)((q1p >> b) & 1u) - (int)((q1 >> b) & 1u);
        int q2b = (int)((q2 >> b) & 1u), q2pb = (int)((q2p >> b) & 1u);
        int q3b = (int)((q3 >> b) & 1u), q3pb = (int)((q3p >> b) & 1u);
        int dq4b = (int)((dQ4 >> b) & 1u), nq3b = (int)((neg_q3 >> b) & 1u);
        int bb = (b < 7) ? (int)((bnd_lo >> b) & 1u) : (int)((bnd_hi >> (b - 7)) & 1u);

        memset(ndp, 0, sizeof(ndp));
        alive = 0;
        for (int idx = 0; idx < 56; idx++) {
            u64 cnt = dp20[idx];
            if (!cnt) continue;
            int leq = idx & 1;
            int cb0 = (idx >> 1) & 1;
            int cq4 = (int)T45_CQ4[idx];
            int cu5 = (int)T45_CU5[idx];
            for (int q4b = 0; q4b < 2; q4b++) {
                int sq4 = q4b + dq4b + cq4;
                int q4pb = sq4 & 1;
                int ncq4 = sq4 >> 1;
                int sb0 = q4b + nq3b + cb0;
                int b0b = sb0 & 1;
                int ncb0 = sb0 >> 1;
                int nleq = (b0b < bb || (b0b == bb && leq)) ? 1 : 0;
                int fb = q4b ? q3b : q2b;
                int fpb = q4pb ? q3pb : q2pb;
                int su5 = dq1b + (fpb - fb) + cu5;
                int ncu5 = (su5 - (su5 & 1)) >> 1;
                if (ncq4 <= 1 && ncu5 >= -3 && ncu5 <= 3) {
                    ndp[((ncq4 * 7 + (ncu5 + 3)) * 2 + ncb0) * 2 + nleq] += cnt;
                    alive = 1;
                }
            }
        }
        if (!alive) return 0ULL;
        memcpy(dp20, ndp, sizeof(dp20));
    }

    /* Precompute suffix b = 29..31 validity once for all 4 (cb0, leq) states. */
    uint8_t term_ok[4] = {0, 0, 0, 0};
    for (int s0 = 0; s0 < 4; s0++) {
        u32 rem = 1u << s0;
        for (int b = 29; b < 32; b++) {
            int nq3b = (int)((neg_q3 >> b) & 1u);
            int bb = (int)((bnd_hi >> (b - 7)) & 1u);
            u32 nrem = 0u;
            for (int s = 0; s < 4; s++) {
                if (!((rem >> s) & 1u)) continue;
                int leq = s & 1, cb0 = (s >> 1) & 1;
                for (int q4b = 0; q4b < 2; q4b++) {
                    int sb0 = q4b + nq3b + cb0;
                    int b0b = sb0 & 1, ncb0 = sb0 >> 1;
                    int nleq = (b0b < bb || (b0b == bb && leq)) ? 1 : 0;
                    nrem |= 1u << (ncb0 * 2 + nleq);
                }
            }
            rem = nrem;
            if (!rem) break;
        }
        if ((rem & 0xAu) != 0u) term_ok[s0] = 1;
    }

    u64 total_cnt = 0ULL;
    for (int borrow = 0; borrow < 2; borrow++) {
        u32 t_val = (tgt - (u32)borrow) & 0x1FFu;
        u64 dp[56];
        memcpy(dp, dp20, sizeof(dp));
        int balive = 1;
        for (int b = 20; b < 29; b++) {
            int dq1b = (int)((q1p >> b) & 1u) - (int)((q1 >> b) & 1u);
            int q2b = (int)((q2 >> b) & 1u), q2pb = (int)((q2p >> b) & 1u);
            int q3b = (int)((q3 >> b) & 1u), q3pb = (int)((q3p >> b) & 1u);
            int dq4b = (int)((dQ4 >> b) & 1u), nq3b = (int)((neg_q3 >> b) & 1u);
            int bb = (int)((bnd_hi >> (b - 7)) & 1u);
            int tb = (int)((t_val >> (b - 20)) & 1u);
            memset(ndp, 0, sizeof(ndp));
            balive = 0;
            for (int idx = 0; idx < 56; idx++) {
                u64 cnt = dp[idx];
                if (!cnt) continue;
                int leq = idx & 1;
                int cb0 = (idx >> 1) & 1;
                int cq4 = (int)T45_CQ4[idx];
                int cu5 = (int)T45_CU5[idx];
                for (int q4b = 0; q4b < 2; q4b++) {
                    int sq4 = q4b + dq4b + cq4;
                    int q4pb = sq4 & 1;
                    int ncq4 = sq4 >> 1;
                    int sb0 = q4b + nq3b + cb0;
                    int b0b = sb0 & 1;
                    int ncb0 = sb0 >> 1;
                    int nleq = (b0b < bb || (b0b == bb && leq)) ? 1 : 0;
                    int fb = q4b ? q3b : q2b;
                    int fpb = q4pb ? q3pb : q2pb;
                    int su5 = dq1b + (fpb - fb) + cu5;
                    int xb = su5 & 1;
                    if (xb != tb) continue;
                    int ncu5 = (su5 - xb) >> 1;
                    if (ncq4 <= 1 && ncu5 >= -3 && ncu5 <= 3) {
                        ndp[((ncq4 * 7 + (ncu5 + 3)) * 2 + ncb0) * 2 + nleq] += cnt;
                        balive = 1;
                    }
                }
            }
            if (!balive) break;
            memcpy(dp, ndp, sizeof(dp));
        }
        if (!balive) continue;
        int any_ok = 0;
        u64 cnt_b = 0ULL;
        for (int idx = 0; idx < 56; idx++) {
            if (dp[idx]) {
                cnt_b += dp[idx];
                if (term_ok[idx & 3]) any_ok = 1;
            }
        }
        if (any_ok) total_cnt += cnt_b;
    }
    return total_cnt;
}

/* Fast dQ3-prefiltered (Q0..Q3) generator.
 * Exact 2-carry dQ3 pre-check on bits 0..6 skips ~92% of dead (m0,m1,m2)
 * triples before entering the m3 loop. When sign_only == 0, checks both
 * sign = +1 and sign = -1 on each (m0,m1,m2) triple. */

/* Fast exact 3-state bit-serial estimate of P(dU6[15..23] in {0, 0x1FF}) in t=2
 * using known Q2, Q2', Q3, Q3' (where P(F(q5,q4,q3)=1) = 3/4 if q3=1 else 1/4). */
static double t2_survival_prob(u32 q2, u32 q2p, u32 q3, u32 q3p) {
    double dp[3] = {0.0, 1.0, 0.0}; /* carry in {-1, 0, +1} */
    for (int b = 0; b < 15; b++) {
        int da = (int)((q2p >> b) & 1u) - (int)((q2 >> b) & 1u);
        int p0 = ((q3  >> b) & 1u) ? 3 : 1;
        int p1 = ((q3p >> b) & 1u) ? 3 : 1;
        double w[3] = {
            (double)((4 - p1) * p0) * 0.0625,
            (double)(p1 * p0 + (4 - p1) * (4 - p0)) * 0.0625,
            (double)(p1 * (4 - p0)) * 0.0625
        };
        double ndp[3] = {0.0, 0.0, 0.0};
        for (int ci = 0; ci < 3; ci++) {
            double cprob = dp[ci];
            if (cprob == 0.0) continue;
            int cv = ci - 1;
            for (int di = 0; di < 3; di++) {
                int sm = cv + da + (di - 1);
                int nc = (sm - (sm & 1)) >> 1;
                if (nc >= -1 && nc <= 1) ndp[nc + 1] += cprob * w[di];
            }
        }
        dp[0] = ndp[0]; dp[1] = ndp[1]; dp[2] = ndp[2];
    }
    double dp0[3] = {dp[0], dp[1], dp[2]};
    double dp1[3] = {dp[0], dp[1], dp[2]};
    for (int b = 15; b < 24; b++) {
        int da = (int)((q2p >> b) & 1u) - (int)((q2 >> b) & 1u);
        int p0 = ((q3  >> b) & 1u) ? 3 : 1;
        int p1 = ((q3p >> b) & 1u) ? 3 : 1;
        double w[3] = {
            (double)((4 - p1) * p0) * 0.0625,
            (double)(p1 * p0 + (4 - p1) * (4 - p0)) * 0.0625,
            (double)(p1 * (4 - p0)) * 0.0625
        };
        double n0[3] = {0.0, 0.0, 0.0}, n1[3] = {0.0, 0.0, 0.0};
        for (int ci = 0; ci < 3; ci++) {
            int cv = ci - 1;
            double c0 = dp0[ci], c1 = dp1[ci];
            for (int di = 0; di < 3; di++) {
                int sm = cv + da + (di - 1);
                int bit = sm & 1;
                int nc = (sm - bit) >> 1;
                if (nc < -1 || nc > 1) continue;
                if (bit == 0 && c0 > 0.0) n0[nc + 1] += c0 * w[di];
                if (bit == 1 && c1 > 0.0) n1[nc + 1] += c1 * w[di];
            }
        }
        for (int i = 0; i < 3; i++) { dp0[i] = n0[i]; dp1[i] = n1[i]; }
    }
    return (dp0[0] + dp0[1] + dp0[2]) + (dp1[0] + dp1[1] + dp1[2]);
}

static int make_q0_q3_filtered_fast(const u32 H1[4], const u32 H2[4], u64 seed,
                                    int sign_only, int pref_sign,
                                    u32 d_lo_max, u32 d_hi_max, u64 min_t45_cnt, double min_t2_prob,
                                    u32 M_pre[4], u32 S1[4], u32 S2[4],
                                    int *sign_out, u32 *dQ4_out, u32 *D_out, u64 *cnt_out,
                                    int max_outer,
                                    const std::atomic<u64> *done_gen, u64 my_gen) {
    u64 rng = seed ^ 0x9e3779b97f4a7c15ULL;
    u64 tr = 0ULL;
    int s_order[2] = { pref_sign, -pref_sign };
    int n_signs = sign_only ? 1 : 2;
    if (sign_only) s_order[0] = sign_only;

    for (int outer = 0; outer < max_outer; outer++) {
        if ((outer & 63) == 0 && done_gen && done_gen->load(std::memory_order_relaxed) >= my_gen) {
            return 0;
        }
        u32 ba1 = H1[0], bb1 = H1[1], bc1 = H1[2], bd1 = H1[3];
        u32 ba2 = H2[0], bb2 = H2[1], bc2 = H2[2], bd2 = H2[3];
        u64 r0 = splitmix64(rng);
        u64 r1 = splitmix64(rng);
        u32 m0 = (u32)r0, m1 = (u32)(r0 >> 32), m2 = (u32)r1, m3_init = (u32)(r1 >> 32);
        u32 q1_0 = 0, q1_1 = 0, q1_2 = 0, q2_0 = 0, q2_1 = 0, q2_2 = 0;
        step_r1(&ba1, &bb1, &bc1, &bd1, m0, 0, &q1_0);
        step_r1(&ba2, &bb2, &bc2, &bd2, m0, 0, &q2_0);
        step_r1(&ba1, &bb1, &bc1, &bd1, m1, 1, &q1_1);
        step_r1(&ba2, &bb2, &bc2, &bd2, m1, 1, &q2_1);
        step_r1(&ba1, &bb1, &bc1, &bd1, m2, 2, &q1_2);
        step_r1(&ba2, &bb2, &bc2, &bd2, m2, 2, &q2_2);

        u32 c3_1 = ba1 + F_fn(bb1, bc1, bd1) + H_MD5_K[3];
        u32 c3_2 = ba2 + F_fn(bb2, bc2, bd2) + H_MD5_K[3];
        u32 b_dq3 = (bb2 - bb1) + rotl32(c3_2 - c3_1, 22u);
        tr++;

        int pass_mask = 0;
        for (int si = 0; si < n_signs; si++) {
            u32 target_lo9 = (s_order[si] > 0) ? 0x1FCu : 0x004u;
            u32 d0 = (target_lo9 - b_dq3) & 0x7Fu;
            u32 d1 = (target_lo9 - (b_dq3 + 1u)) & 0x7Fu;
            if (d0 <= d_lo_max || d1 <= d_lo_max) pass_mask |= (1 << si);
        }
        if (!pass_mask) continue;

        u32 dq0 = q2_0 - q1_0;
        /* Exact dU4 interval pre-check: f(q3,q2,q1) lies in [q2&q1, q2|q1] for all m3. */
        {
            const int64_t W = ((int64_t)d_lo_max << 25) + (int64_t)d_hi_max;
            const int64_t M32_64 = (1LL << 32);
            int64_t lo = (int64_t)dq0 + (int64_t)(q2_2 & q2_1) - (int64_t)(q1_2 | q1_1);
            int64_t hi = (int64_t)dq0 + (int64_t)(q2_2 | q2_1) - (int64_t)(q1_2 & q1_1);
            int64_t span = hi - lo;
            if (span < M32_64 - W) {
                int64_t lm = lo & (M32_64 - 1);
                if (lm > W && lm + span < M32_64) continue;
            }
        }

        u32 m3 = m3_init;
        u64 req = min_t45_cnt;
        if (req > 0ULL && tr > 4000000ULL) req = min_t45_cnt / 4ULL;
        if (req > 0ULL && tr > 8000000ULL) req = 1ULL;

        for (int j = 0; j < 512; j++) {
            tr++;
            m3 += 0x9e3779b9u;
            u32 q1_3 = bb1 + rotl32(c3_1 + m3, 22u);
            u32 q2_3 = bb2 + rotl32(c3_2 + m3, 22u);
            u32 dU4 = dq0 + (F_fn(q2_3, q2_2, q2_1) - F_fn(q1_3, q1_2, q1_1));
            u32 D = rotl32(dU4, 7u);
            if ((D & 0x7Fu) > d_lo_max || (D >> 7) > d_hi_max) continue;
            u32 dQ4 = (q2_3 - q1_3) + D;
            u32 lo9 = dQ4 & 0x1FFu;
            for (int si = 0; si < n_signs; si++) {
                if (!((pass_mask >> si) & 1)) continue;
                int sg = s_order[si];
                u32 target_lo9 = (sg > 0) ? 0x1FCu : 0x004u;
                if (lo9 != target_lo9) continue;
                u32 s1[4] = {q1_0, q1_3, q1_2, q1_1};
                u32 s2[4] = {q2_0, q2_3, q2_2, q2_1};
                u64 cnt = t45_coupled_count(s1, s2, sg, dQ4, D);
                if (cnt > 0ULL && cnt >= req) {
                    double t2p = t2_survival_prob(q1_2, q2_2, q1_3, q2_3);
                    if (min_t2_prob > 0.0 && tr <= 4000000ULL && t2p < min_t2_prob) continue;
                    M_pre[0] = m0; M_pre[1] = m1; M_pre[2] = m2; M_pre[3] = m3;
                    memcpy(S1, s1, 16);
                    memcpy(S2, s2, 16);
                    *sign_out = sg;
                    *dQ4_out = dQ4;
                    *D_out = D;
                    *cnt_out = cnt;
                    return 1;
                }
            }
        }
    }
    return 0;
}

/* ---- Direct vector-backed constant-aware CNF builder with O(1) Gate CSE ---- */
struct GateEntry {
    u64 key;
    u32 gen;
    int r0, r1, r2;
};

struct CNFVec {
    int nv, ncl, v_zero, v_one;
    std::vector<int> lits;
    u32 cse_gen = 1;
    static constexpr size_t CSE_SZ = 8192;
    static constexpr size_t CSE_MASK = CSE_SZ - 1;
    std::vector<GateEntry> cse;
};

static inline u64 cse_hash(u64 k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    return k ^ (k >> 33);
}

static inline GateEntry *cse_find(CNFVec *c, u64 key, bool *hit) {
    if (c->cse.size() != CNFVec::CSE_SZ) c->cse.assign(CNFVec::CSE_SZ, GateEntry{0, 0, 0, 0, 0});
    size_t idx = (size_t)cse_hash(key) & CNFVec::CSE_MASK;
    for (int p = 0; p < 16; p++) {
        GateEntry *e = &c->cse[(idx + (size_t)p) & CNFVec::CSE_MASK];
        if (e->gen != c->cse_gen) { *hit = false; return e; }
        if (e->key == key) { *hit = true; return e; }
    }
    *hit = false;
    return nullptr;
}

static inline int lit_is_zero(const CNFVec *c, int x) { return x == c->v_zero || x == -c->v_one; }
static inline int lit_is_one(const CNFVec *c, int x)  { return x == c->v_one  || x == -c->v_zero; }

static inline void cnf_cl_raw(CNFVec *c, int k, const int *arr) {
    for (int i = 0; i < k; i++) c->lits.push_back(arr[i]);
    c->lits.push_back(0);
    c->ncl++;
}

static inline void cnf_cl(CNFVec *c, int k, const int *arr) {
    int buf[8], m = 0;
    for (int i = 0; i < k; i++) {
        int x = arr[i];
        if (lit_is_one(c, x)) return; /* tautology */
        if (lit_is_zero(c, x)) continue;
        bool dup = false;
        for (int j = 0; j < m; j++) {
            if (buf[j] == x) { dup = true; break; }
            if (buf[j] == -x) return; /* tautology */
        }
        if (!dup) buf[m++] = x;
    }
    if (m == 0) {
        c->lits.push_back(-c->v_one);
        c->lits.push_back(0);
        c->ncl++;
        return;
    }
    cnf_cl_raw(c, m, buf);
}

static inline void cl1(CNFVec *c, int a) { int l[1] = {a}; cnf_cl(c, 1, l); }
static inline void cl2(CNFVec *c, int a, int b) { int l[2] = {a, b}; cnf_cl(c, 2, l); }
static inline void cl3(CNFVec *c, int a, int b, int d) { int l[3] = {a, b, d}; cnf_cl(c, 3, l); }
static inline void cl4(CNFVec *c, int a, int b, int d, int e) { int l[4] = {a, b, d, e}; cnf_cl(c, 4, l); }
static inline int cnf_v(CNFVec *c) { return ++c->nv; }

static void cnf_init(CNFVec *c) {
    c->nv = 0;
    c->ncl = 0;
    c->lits.clear();
    if (c->lits.capacity() < 65536) c->lits.reserve(65536);
    c->cse_gen++;
    if (c->cse_gen == 0) {
        c->cse_gen = 1;
        c->cse.assign(CNFVec::CSE_SZ, GateEntry{0, 0, 0, 0, 0});
    }
    c->v_zero = cnf_v(c); { int l[1] = {-c->v_zero}; cnf_cl_raw(c, 1, l); }
    c->v_one  = cnf_v(c); { int l[1] = { c->v_one};  cnf_cl_raw(c, 1, l); }
}
static void cnf_word(CNFVec *c, int w[32]) { for (int i = 0; i < 32; i++) w[i] = cnf_v(c); }
static void cnf_const_word(CNFVec *c, u32 val, int w[32]) {
    for (int i = 0; i < 32; i++) w[i] = ((val >> i) & 1u) ? c->v_one : c->v_zero;
}
static inline void cnf_eq(CNFVec *c, int a, int b) {
    if (a == b) return;
    if (lit_is_zero(c, a)) { cl1(c, -b); return; }
    if (lit_is_one(c, a))  { cl1(c, b);  return; }
    if (lit_is_zero(c, b)) { cl1(c, -a); return; }
    if (lit_is_one(c, b))  { cl1(c, a);  return; }
    cl2(c, -a, b); cl2(c, a, -b);
}
static inline void cnf_xor2_eq(CNFVec *c, int a, int b, int z) {
    if (lit_is_zero(c, a)) { cnf_eq(c, b, z); return; }
    if (lit_is_one(c, a))  { cnf_eq(c, -b, z); return; }
    if (lit_is_zero(c, b)) { cnf_eq(c, a, z); return; }
    if (lit_is_one(c, b))  { cnf_eq(c, -a, z); return; }
    if (lit_is_zero(c, z)) { cnf_eq(c, a, b); return; }
    if (lit_is_one(c, z))  { cnf_eq(c, a, -b); return; }
    if (a == b)  { cl1(c, -z); return; }
    if (a == -b) { cl1(c, z);  return; }
    if (a == z)  { cl1(c, -b); return; }
    if (a == -z) { cl1(c, b);  return; }
    if (b == z)  { cl1(c, -a); return; }
    if (b == -z) { cl1(c, a);  return; }
    cl3(c, -a, -b, -z); cl3(c, a, b, -z); cl3(c, a, -b, z); cl3(c, -a, b, z);
}
static inline u32 enc_lit(int x) { return (x > 0) ? ((u32)x << 1) : (((u32)(-(int64_t)x) << 1) | 1u); }

static int cnf_xor2(CNFVec *c, int a, int b) {
    if (lit_is_zero(c, a)) return b;
    if (lit_is_zero(c, b)) return a;
    if (lit_is_one(c, a))  return -b;
    if (lit_is_one(c, b))  return -a;
    if (a == b)  return c->v_zero;
    if (a == -b) return c->v_one;
    int flip = 0;
    if (a < 0) { a = -a; flip ^= 1; }
    if (b < 0) { b = -b; flip ^= 1; }
    if (a > b) { int t = a; a = b; b = t; }
    u64 key = (1ULL << 60) | ((u64)(u32)a << 20) | (u64)(u32)b;
    bool hit = false;
    GateEntry *e = cse_find(c, key, &hit);
    if (hit) return flip ? -e->r0 : e->r0;
    int z = cnf_v(c);
    cl3(c, -a, -b, -z); cl3(c, a, b, -z); cl3(c, a, -b, z); cl3(c, -a, b, z);
    if (e) { e->key = key; e->gen = c->cse_gen; e->r0 = z; }
    return flip ? -z : z;
}
static int cnf_and2(CNFVec *c, int a, int b) {
    if (lit_is_zero(c, a) || lit_is_zero(c, b)) return c->v_zero;
    if (lit_is_one(c, a)) return b;
    if (lit_is_one(c, b)) return a;
    if (a == b)  return a;
    if (a == -b) return c->v_zero;
    u32 ea = enc_lit(a), eb = enc_lit(b);
    if (ea > eb) { u32 t = ea; ea = eb; eb = t; }
    u64 key = (2ULL << 60) | ((u64)ea << 20) | (u64)eb;
    bool hit = false;
    GateEntry *e = cse_find(c, key, &hit);
    if (hit) return e->r0;
    int z = cnf_v(c);
    cl3(c, -a, -b, z); cl2(c, a, -z); cl2(c, b, -z);
    if (e) { e->key = key; e->gen = c->cse_gen; e->r0 = z; }
    return z;
}
static inline int cnf_or2(CNFVec *c, int a, int b) { return -cnf_and2(c, -a, -b); }

static int cnf_carry3(CNFVec *c, int a, int b, int ci) {
    if (lit_is_zero(c, ci)) return cnf_and2(c, a, b);
    if (lit_is_one(c, ci))  return cnf_or2(c, a, b);
    if (lit_is_zero(c, a))  return cnf_and2(c, b, ci);
    if (lit_is_one(c, a))   return cnf_or2(c, b, ci);
    if (lit_is_zero(c, b))  return cnf_and2(c, a, ci);
    if (lit_is_one(c, b))   return cnf_or2(c, a, ci);
    if (a == b)  return a;
    if (a == -b) return ci;
    if (a == ci) return a;
    if (a == -ci) return b;
    if (b == ci) return b;
    if (b == -ci) return a;
    u32 e0 = enc_lit(a), e1 = enc_lit(b), e2 = enc_lit(ci);
    if (e0 > e1) { u32 t = e0; e0 = e1; e1 = t; }
    if (e1 > e2) { u32 t = e1; e1 = e2; e2 = t; }
    if (e0 > e1) { u32 t = e0; e0 = e1; e1 = t; }
    u64 key = (3ULL << 60) | ((u64)e0 << 40) | ((u64)e1 << 20) | (u64)e2;
    bool hit = false;
    GateEntry *e = cse_find(c, key, &hit);
    if (hit) return e->r0;
    int co = cnf_v(c);
    cl3(c, -a, -b, co); cl3(c, -a, -ci, co); cl3(c, -b, -ci, co);
    cl3(c, a, b, -co);  cl3(c, a, ci, -co);  cl3(c, b, ci, -co);
    if (e) { e->key = key; e->gen = c->cse_gen; e->r0 = co; }
    return co;
}

static void cnf_fa(CNFVec *c, int a, int b, int ci, int *s_out, int *co_out) {
    if (lit_is_zero(c, ci)) { *s_out = cnf_xor2(c, a, b);  *co_out = cnf_and2(c, a, b);  return; }
    if (lit_is_zero(c, a))  { *s_out = cnf_xor2(c, b, ci); *co_out = cnf_and2(c, b, ci); return; }
    if (lit_is_zero(c, b))  { *s_out = cnf_xor2(c, a, ci); *co_out = cnf_and2(c, a, ci); return; }
    if (lit_is_one(c, ci))  { *s_out = -cnf_xor2(c, a, b);  *co_out = cnf_or2(c, a, b);  return; }
    if (lit_is_one(c, a))   { *s_out = -cnf_xor2(c, b, ci); *co_out = cnf_or2(c, b, ci); return; }
    if (lit_is_one(c, b))   { *s_out = -cnf_xor2(c, a, ci); *co_out = cnf_or2(c, a, ci); return; }
    int s = cnf_v(c);
    cl4(c, -a, -b, -ci, s); cl4(c, -a, b, ci, s); cl4(c, a, -b, ci, s); cl4(c, a, b, -ci, s);
    cl4(c, a, b, ci, -s);   cl4(c, a, -b, -ci, -s); cl4(c, -a, b, -ci, -s); cl4(c, -a, -b, ci, -s);
    *s_out = s;
    *co_out = cnf_carry3(c, a, b, ci);
}

static void cnf_fa_sum_eq(CNFVec *c, int a, int b, int ci, int s_tgt, int *co_out) {
    if (lit_is_zero(c, ci)) { cnf_xor2_eq(c, a, b, s_tgt);  *co_out = cnf_and2(c, a, b);  return; }
    if (lit_is_zero(c, a))  { cnf_xor2_eq(c, b, ci, s_tgt); *co_out = cnf_and2(c, b, ci); return; }
    if (lit_is_zero(c, b))  { cnf_xor2_eq(c, a, ci, s_tgt); *co_out = cnf_and2(c, a, ci); return; }
    if (lit_is_one(c, ci))  { cnf_xor2_eq(c, a, b, -s_tgt); *co_out = cnf_or2(c, a, b);   return; }
    if (lit_is_one(c, a))   { cnf_xor2_eq(c, b, ci, -s_tgt); *co_out = cnf_or2(c, b, ci); return; }
    if (lit_is_one(c, b))   { cnf_xor2_eq(c, a, ci, -s_tgt); *co_out = cnf_or2(c, a, ci); return; }
    cl4(c, -a, -b, -ci, s_tgt); cl4(c, -a, b, ci, s_tgt); cl4(c, a, -b, ci, s_tgt); cl4(c, a, b, -ci, s_tgt);
    cl4(c, a, b, ci, -s_tgt);   cl4(c, a, -b, -ci, -s_tgt); cl4(c, -a, b, -ci, -s_tgt); cl4(c, -a, -b, ci, -s_tgt);
    *co_out = cnf_carry3(c, a, b, ci);
}

static void cnf_add32(CNFVec *c, const int X[32], const int Y[32], int Z[32], int *carry9_out = nullptr) {
    int carry = c->v_zero;
    for (int i = 0; i < 32; i++) {
        if (i == 9 && carry9_out) *carry9_out = carry;
        if (i == 31) Z[i] = cnf_xor2(c, cnf_xor2(c, X[i], Y[i]), carry);
        else { int nc; cnf_fa(c, X[i], Y[i], carry, &Z[i], &nc); carry = nc; }
    }
}
static void cnf_add32_const(CNFVec *c, const int X[32], u32 val, int Z[32], int *carry9_out = nullptr) {
    int Y[32]; cnf_const_word(c, val, Y); cnf_add32(c, X, Y, Z, carry9_out);
}
static void cnf_leq_const(CNFVec *c, const int *bits, int nbits, u32 bound) {
    u32 full = (nbits >= 32) ? 0xFFFFFFFFu : ((1u << nbits) - 1u);
    if ((bound & full) == full) return;
    int low0 = __builtin_ctz((~bound) & full);
    int eq = c->v_one;
    for (int i = nbits - 1; i >= low0; i--) {
        int bb = (int)((bound >> i) & 1u);
        int x = bits[i];
        if (bb == 0) {
            if (lit_is_one(c, eq)) cl1(c, -x);
            else if (!lit_is_zero(c, eq)) cl2(c, -eq, -x);
        } else if (i > low0) {
            eq = cnf_and2(c, eq, x);
        }
    }
}
static int cnf_f_bit(CNFVec *c, int b, int cv, int d) {
    if (cv == d) return cv;
    if (lit_is_one(c, b)) return cv;
    if (lit_is_zero(c, b)) return d;
    if (lit_is_one(c, cv) && lit_is_zero(c, d)) return b;
    if (lit_is_zero(c, cv) && lit_is_one(c, d)) return -b;
    if (lit_is_one(c, cv)) return cnf_or2(c, b, d);
    if (lit_is_zero(c, cv)) return cnf_and2(c, -b, d);
    if (lit_is_one(c, d)) return cnf_or2(c, -b, cv);
    if (lit_is_zero(c, d)) return cnf_and2(c, b, cv);
    if (b < 0) { b = -b; int t = cv; cv = d; d = t; }
    int flip = 0;
    if (cv < 0) { cv = -cv; d = -d; flip = 1; }
    u64 key = (4ULL << 60) | ((u64)(u32)b << 40) | ((u64)enc_lit(cv) << 20) | (u64)enc_lit(d);
    bool hit = false;
    GateEntry *e = cse_find(c, key, &hit);
    if (hit) return flip ? -e->r0 : e->r0;
    int f = cnf_v(c);
    cl3(c, -b, -cv, f); cl3(c, -b, cv, -f);
    cl3(c, b, -d, f);   cl3(c, b, d, -f);
    cl3(c, -cv, -d, f); cl3(c, cv, d, -f);
    if (e) { e->key = key; e->gen = c->cse_gen; e->r0 = f; }
    return flip ? -f : f;
}
static void cnf_f_word(CNFVec *c, const int B[32], const int C[32], const int D[32], int out[32]) {
    for (int i = 0; i < 32; i++) out[i] = cnf_f_bit(c, B[i], C[i], D[i]);
}

typedef struct { int n, val[3], lit[3]; } Trit;

/* Prime-implicant difference trit encoder with O(1) CSE deduplication. */
static void cnf_diff_trit_pi(CNFVec *c, int x0, int x1, Trit *t, int *odd_lit_out) {
    int z0 = lit_is_zero(c, x0), o0 = lit_is_one(c, x0);
    int z1 = lit_is_zero(c, x1), o1 = lit_is_one(c, x1);
    if (x0 == x1 || (z0 && z1) || (o0 && o1)) {
        t->n = 1; t->val[0] = 0; t->lit[0] = 0;
        *odd_lit_out = c->v_zero; return;
    }
    if (x0 == -x1) {
        t->n = 2; t->val[0] = -1; t->lit[0] = x0; t->val[1] = 1; t->lit[1] = -x0;
        *odd_lit_out = c->v_one; return;
    }
    if (z0 && o1) { t->n = 1; t->val[0] = 1;  t->lit[0] = 0; *odd_lit_out = c->v_one; return; }
    if (o0 && z1) { t->n = 1; t->val[0] = -1; t->lit[0] = 0; *odd_lit_out = c->v_one; return; }
    if (z0) { t->n = 2; t->val[0] = 0;  t->lit[0] = -x1; t->val[1] = 1;  t->lit[1] = x1; *odd_lit_out = x1; return; }
    if (o0) { t->n = 2; t->val[0] = -1; t->lit[0] = -x1; t->val[1] = 0;  t->lit[1] = x1; *odd_lit_out = -x1; return; }
    if (z1) { t->n = 2; t->val[0] = 0;  t->lit[0] = -x0; t->val[1] = -1; t->lit[1] = x0; *odd_lit_out = x0; return; }
    if (o1) { t->n = 2; t->val[0] = 1;  t->lit[0] = -x0; t->val[1] = 0;  t->lit[1] = x0; *odd_lit_out = -x0; return; }
    u32 e0 = enc_lit(x0), e1 = enc_lit(x1);
    bool swap = (e0 > e1);
    if (swap) { u32 tmp = e0; e0 = e1; e1 = tmp; }
    u64 key = (5ULL << 60) | ((u64)e0 << 20) | (u64)e1;
    bool hit = false;
    GateEntry *e = cse_find(c, key, &hit);
    int dm, dz, dp;
    if (hit) {
        dm = swap ? e->r2 : e->r0;
        dz = e->r1;
        dp = swap ? e->r0 : e->r2;
    } else {
        dm = cnf_and2(c, x0, -x1);
        dp = cnf_and2(c, -x0, x1);
        dz = -cnf_xor2(c, x0, x1);
        cl3(c, dm, dz, dp);
        cl2(c, -dm, -dz); cl2(c, -dp, -dz); cl2(c, -dm, -dp);
        if (e) {
            e->key = key; e->gen = c->cse_gen;
            e->r0 = swap ? dp : dm;
            e->r1 = dz;
            e->r2 = swap ? dm : dp;
        }
    }
    t->n = 3;
    t->val[0] = -1; t->lit[0] = dm;
    t->val[1] = 0;  t->lit[1] = dz;
    t->val[2] = 1;  t->lit[2] = dp;
    *odd_lit_out = -dz;
}

static void cnf_add_s_diff_eq_pi(CNFVec *c, const int A0[32], const int A1[32],
                                 const int F0[32], const int F1[32],
                                 const int R0[32], const int R1[32],
                                 int ds_is_zero, int start_bit, int add_parity, int skip_odd_forbid, int add_bwd_bin) {
    int cv_pres[5] = {0, 0, 1, 0, 0};
    int cv_lit[5]  = {0, 0, 0, 0, 0};
    int cv_odd_lit = c->v_zero;
    for (int b = start_bit; b < 32; b++) {
        Trit da, df, ds;
        int oa, of, os;
        cnf_diff_trit_pi(c, A0[b], A1[b], &da, &oa);
        cnf_diff_trit_pi(c, F0[b], F1[b], &df, &of);
        if (ds_is_zero) { ds.n = 1; ds.val[0] = 0; ds.lit[0] = 0; os = c->v_zero; }
        else cnf_diff_trit_pi(c, R0[b], R1[b], &ds, &os);

        if (add_parity) {
            int x1 = cnf_xor2(c, cv_odd_lit, oa);
            cnf_xor2_eq(c, of, os, x1);
        }

        int reach[5] = {0, 0, 0, 0, 0}, n_reach = 0;
        for (int ci = 0; ci < 5; ci++) {
            if (!cv_pres[ci]) continue;
            int cv = ci - 2;
            for (int ia = 0; ia < da.n; ia++)
                for (int i_f = 0; i_f < df.n; i_f++)
                    for (int is = 0; is < ds.n; is++) {
                        int sm = cv + da.val[ia] + df.val[i_f] - ds.val[is];
                        if ((sm & 1) == 0) {
                            int nc = sm >> 1;
                            if (nc >= -2 && nc <= 2 && !reach[nc + 2]) { reach[nc + 2] = 1; n_reach++; }
                        }
                    }
        }
        int ncv_pres[5] = {0, 0, 0, 0, 0}, ncv_lit[5] = {0, 0, 0, 0, 0};
        int ncv_odd = c->v_zero;
        if (b < 31) {
            if (n_reach == 1) {
                for (int i = 0; i < 5; i++) if (reach[i]) {
                    ncv_pres[i] = 1; ncv_lit[i] = 0;
                    ncv_odd = (((i - 2) & 1) != 0) ? c->v_one : c->v_zero;
                }
            } else if (n_reach == 2) {
                int idxs[2], k = 0;
                for (int i = 0; i < 5; i++) if (reach[i]) idxs[k++] = i;
                int v = cnf_v(c);
                ncv_pres[idxs[0]] = 1; ncv_lit[idxs[0]] = v;
                ncv_pres[idxs[1]] = 1; ncv_lit[idxs[1]] = -v;
                if (add_parity) {
                    int o0 = ((idxs[0] - 2) & 1) != 0;
                    int o1 = ((idxs[1] - 2) & 1) != 0;
                    if (!o0 && !o1) ncv_odd = c->v_zero;
                    else if (o0 && o1) ncv_odd = c->v_one;
                    else ncv_odd = o0 ? v : -v;
                }
            } else if (n_reach > 2) {
                int al_lits[5], al_n = 0;
                int n_odd = 0, n_even = 0, last_odd = -1, last_even = -1;
                for (int i = 0; i < 5; i++) if (reach[i]) {
                    int v = cnf_v(c); ncv_pres[i] = 1; ncv_lit[i] = v; al_lits[al_n++] = v;
                    if (((i - 2) & 1) != 0) { n_odd++; last_odd = i; } else { n_even++; last_even = i; }
                }
                cnf_cl(c, al_n, al_lits);
                for (int i = 0; i < al_n; i++)
                    for (int j = i + 1; j < al_n; j++) cl2(c, -al_lits[i], -al_lits[j]);
                if (add_parity) {
                    if (n_odd == 0) ncv_odd = c->v_zero;
                    else if (n_even == 0) ncv_odd = c->v_one;
                    else if (n_odd == 1) ncv_odd = ncv_lit[last_odd];
                    else if (n_even == 1) ncv_odd = -ncv_lit[last_even];
                    else {
                        ncv_odd = cnf_v(c);
                        for (int i = 0; i < 5; i++) if (ncv_pres[i])
                            cl2(c, -ncv_lit[i], (((i - 2) & 1) != 0) ? ncv_odd : -ncv_odd);
                    }
                }
            }
        }
        for (int ci = 0; ci < 5; ci++) {
            if (!cv_pres[ci]) continue;
            int cv = ci - 2;
            for (int ia = 0; ia < da.n; ia++)
                for (int i_f = 0; i_f < df.n; i_f++)
                    for (int is = 0; is < ds.n; is++) {
                        int sm = cv + da.val[ia] + df.val[i_f] - ds.val[is];
                        int nc = sm >> 1;
                        int lits[5], k = 0;
                        if (cv_lit[ci])  lits[k++] = -cv_lit[ci];
                        if (da.lit[ia])  lits[k++] = -da.lit[ia];
                        if (df.lit[i_f]) lits[k++] = -df.lit[i_f];
                        if (ds.lit[is])  lits[k++] = -ds.lit[is];
                        if ((sm & 1) != 0 && skip_odd_forbid && add_parity && k >= 3) continue;
                        if ((sm & 1) != 0 || nc < -2 || nc > 2) cnf_cl(c, k, lits);
                        else if (b < 31) {
                            int nl = ncv_lit[nc + 2];
                            if (nl) { lits[k++] = nl; cnf_cl(c, k, lits); }
                        }
                    }
        }
        if (b < 31 && add_bwd_bin) {
            for (int nci = 0; nci < 5; nci++) {
                int nl = ncv_lit[nci];
                if (!nl) continue;
                int cv_m = 0, df_m = 0, ds_m = 0;
                for (int ci = 0; ci < 5; ci++) if (cv_pres[ci]) {
                    int cv = ci - 2;
                    for (int ia = 0; ia < da.n; ia++)
                        for (int i_f = 0; i_f < df.n; i_f++)
                            for (int is = 0; is < ds.n; is++) {
                                int sm = cv + da.val[ia] + df.val[i_f] - ds.val[is];
                                if ((sm & 1) == 0 && (sm >> 1) == nci - 2) {
                                    cv_m |= (1 << ci); df_m |= (1 << i_f); ds_m |= (1 << is);
                                }
                            }
                }
                for (int ci = 0; ci < 5; ci++) if (cv_pres[ci] && cv_lit[ci] && !((cv_m >> ci) & 1)) cl2(c, -nl, -cv_lit[ci]);
                if (df.n > 1) {
                    if (__builtin_popcount(df_m) == 1) { int o = __builtin_ctz(df_m); if (df.lit[o]) cl2(c, -nl, df.lit[o]); }
                    else for (int i_f = 0; i_f < df.n; i_f++) if (df.lit[i_f] && !((df_m >> i_f) & 1)) cl2(c, -nl, -df.lit[i_f]);
                }
                if (ds.n > 1) {
                    if (__builtin_popcount(ds_m) == 1) { int o = __builtin_ctz(ds_m); if (ds.lit[o]) cl2(c, -nl, ds.lit[o]); }
                    else for (int is = 0; is < ds.n; is++) if (ds.lit[is] && !((ds_m >> is) & 1)) cl2(c, -nl, -ds.lit[is]);
                }
            }
        }
        if (b < 31) {
            memcpy(cv_pres, ncv_pres, sizeof(cv_pres));
            memcpy(cv_lit, ncv_lit, sizeof(cv_lit));
            cv_odd_lit = ncv_odd;
        }
    }
}

/* Native forward-backward t45 DP domain tightening: computes forced Q4[0..28] bit masks,
 * feasible borrow mask, and adjacent Q4[b],Q4[b+1] feasible pair masks. */
static void compute_q4_forced_masks_ex(const u32 S1[4], const u32 S2[4], int sign,
                                       u32 dQ4, u32 D, u32 *can0_out, u32 *can1_out,
                                       int *bor_mask_out, uint8_t pair_ok[28]) {
    u32 q1 = S1[3], q2 = S1[2], q3 = S1[1];
    u32 q1p = S2[3], q2p = S2[2], q3p = S2[1];
    u32 neg_q3 = 0u - q3;
    u32 bnd_lo = 127u - (D & 0x7Fu);
    u32 bnd_hi = 0x1FFFFFFu - (D >> 7);
    u32 tgt = (sign > 0) ? 4u : 0x1FCu;

    uint8_t term_ok[4] = {0, 0, 0, 0};
    for (int s0 = 0; s0 < 4; s0++) {
        u32 rem = 1u << s0;
        for (int b = 29; b < 32; b++) {
            int nq3b = bit32(neg_q3, b), bb = bit32(bnd_hi, b - 7);
            u32 nr = 0u;
            for (int s = 0; s < 4; s++) if ((rem >> s) & 1u) {
                int leq = s & 1, cb0 = (s >> 1) & 1;
                for (int q4b = 0; q4b < 2; q4b++) {
                    int sb0 = q4b + nq3b + cb0, b0b = sb0 & 1, ncb0 = sb0 >> 1;
                    nr |= 1u << (ncb0 * 2 + ((b0b < bb || (b0b == bb && leq)) ? 1 : 0));
                }
            }
            rem = nr;
        }
        if (rem & 0xAu) term_ok[s0] = 1;
    }

    u32 can0 = 0u, can1 = 0u;
    int bor_mask = 0;
    if (pair_ok) memset(pair_ok, 0, 28);
    for (int borrow = 0; borrow < 2; borrow++) {
        u32 t_val = (tgt - (u32)borrow) & 0x1FFu;
        uint8_t fwd[30][56];
        memset(fwd, 0, sizeof(fwd));
        fwd[0][((0 * 7 + 3) * 2 + 0) * 2 + 1] = 1;
        for (int b = 0; b < 29; b++) {
            int q1b = bit32(q1, b), q1pb = bit32(q1p, b);
            int q2b = bit32(q2, b), q2pb = bit32(q2p, b);
            int q3b = bit32(q3, b), q3pb = bit32(q3p, b);
            int dq4b = bit32(dQ4, b), nq3b = bit32(neg_q3, b);
            int bb = (b < 7) ? bit32(bnd_lo, b) : bit32(bnd_hi, b - 7);
            int tb = (b >= 20) ? bit32(t_val, b - 20) : -1;
            for (int idx = 0; idx < 56; idx++) if (fwd[b][idx]) {
                for (int q4b = 0; q4b < 2; q4b++) {
                    int nidx = t45_trans(idx, q4b, b, q1b, q1pb, q2b, q2pb, q3b, q3pb, dq4b, nq3b, bb, tb);
                    if (nidx >= 0) fwd[b + 1][nidx] = 1;
                }
            }
        }
        uint8_t bwd[30][56];
        memset(bwd, 0, sizeof(bwd));
        bool any_term = false;
        for (int idx = 0; idx < 56; idx++) if (fwd[29][idx] && term_ok[idx & 3]) { bwd[29][idx] = 1; any_term = true; }
        if (!any_term) continue;
        bor_mask |= (1 << borrow);
        // Track which q4b values at b+1 are valid from each alive state at b+1
        uint8_t next_q4_mask[56];
        memset(next_q4_mask, 0, sizeof(next_q4_mask));
        for (int b = 28; b >= 0; b--) {
            int q1b = bit32(q1, b), q1pb = bit32(q1p, b);
            int q2b = bit32(q2, b), q2pb = bit32(q2p, b);
            int q3b = bit32(q3, b), q3pb = bit32(q3p, b);
            int dq4b = bit32(dQ4, b), nq3b = bit32(neg_q3, b);
            int bb = (b < 7) ? bit32(bnd_lo, b) : bit32(bnd_hi, b - 7);
            int tb = (b >= 20) ? bit32(t_val, b - 20) : -1;
            uint8_t cur_q4_mask[56];
            memset(cur_q4_mask, 0, sizeof(cur_q4_mask));
            for (int idx = 0; idx < 56; idx++) if (fwd[b][idx]) {
                for (int q4b = 0; q4b < 2; q4b++) {
                    int nidx = t45_trans(idx, q4b, b, q1b, q1pb, q2b, q2pb, q3b, q3pb, dq4b, nq3b, bb, tb);
                    if (nidx >= 0 && bwd[b + 1][nidx]) {
                        bwd[b][idx] = 1;
                        cur_q4_mask[idx] |= (uint8_t)(1u << q4b);
                        if (q4b == 0) can0 |= 1u << b; else can1 |= 1u << b;
                        if (pair_ok && b < 28) {
                            uint8_t nm = next_q4_mask[nidx];
                            if (nm & 1u) pair_ok[b] |= (uint8_t)(1u << (q4b * 2 + 0));
                            if (nm & 2u) pair_ok[b] |= (uint8_t)(1u << (q4b * 2 + 1));
                        }
                    }
                }
            }
            memcpy(next_q4_mask, cur_q4_mask, sizeof(next_q4_mask));
        }
    }
    *can0_out = can0;
    *can1_out = can1;
    if (bor_mask_out) *bor_mask_out = bor_mask;
}

static void add_red_dU5(CNFVec *c, u32 dQ1, const int F0[32], const int F1[32], int sign, int bor_mask, int add_bwd_bin) {
    int bor;
    if (bor_mask == 1) bor = c->v_zero;
    else if (bor_mask == 2) bor = c->v_one;
    else bor = cnf_v(c);
    int tgt_lit[9];
    tgt_lit[0] = bor; tgt_lit[1] = bor; tgt_lit[2] = -bor;
    for (int i = 3; i < 9; i++) tgt_lit[i] = (sign > 0) ? c->v_zero : c->v_one;

    int cv_pres[3] = {0, 1, 0}, cv_lit[3] = {0, 0, 0};
    for (int b = 0; b < 29; b++) {
        int dab = bit32(dQ1, b);
        Trit df; int of;
        cnf_diff_trit_pi(c, F0[b], F1[b], &df, &of);
        if (b >= 20) {
            int cv_odd = c->v_zero;
            if (!cv_pres[1]) cv_odd = c->v_one;
            else if (cv_pres[0] || cv_pres[2]) cv_odd = -cv_lit[1];
            int xo = dab ? -of : of;
            cnf_xor2_eq(c, cv_odd, xo, tgt_lit[b - 20]);
        }
        if (b == 28) break;
        int reach[3] = {0, 0, 0}, n_reach = 0;
        for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
            int cv = ci - 1;
            for (int i_f = 0; i_f < df.n; i_f++) {
                int sm = cv + dab + df.val[i_f];
                int nc = (sm - (sm & 1)) >> 1;
                if (nc >= -1 && nc <= 1 && !reach[nc + 1]) { reach[nc + 1] = 1; n_reach++; }
            }
        }
        int ncv_pres[3] = {0, 0, 0}, ncv_lit[3] = {0, 0, 0};
        if (n_reach == 1) {
            for (int i = 0; i < 3; i++) if (reach[i]) { ncv_pres[i] = 1; ncv_lit[i] = 0; }
        } else if (n_reach == 2) {
            int idxs[2], k = 0;
            for (int i = 0; i < 3; i++) if (reach[i]) idxs[k++] = i;
            int v = cnf_v(c);
            ncv_pres[idxs[0]] = 1; ncv_lit[idxs[0]] = v;
            ncv_pres[idxs[1]] = 1; ncv_lit[idxs[1]] = -v;
        } else {
            int al[3], an = 0;
            for (int i = 0; i < 3; i++) if (reach[i]) { int v = cnf_v(c); ncv_pres[i] = 1; ncv_lit[i] = v; al[an++] = v; }
            cnf_cl(c, an, al);
            for (int i = 0; i < an; i++) for (int j = i + 1; j < an; j++) cl2(c, -al[i], -al[j]);
        }
        for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
            int cv = ci - 1;
            for (int i_f = 0; i_f < df.n; i_f++) {
                int sm = cv + dab + df.val[i_f];
                int bit = sm & 1;
                int nc = (sm - bit) >> 1;
                int lits[4], k = 0;
                if (cv_lit[ci]) lits[k++] = -cv_lit[ci];
                if (df.lit[i_f]) lits[k++] = -df.lit[i_f];
                if (b >= 20) {
                    int tl = tgt_lit[b - 20];
                    if (bit == 0 && lit_is_one(c, tl)) { cnf_cl(c, k, lits); continue; }
                    if (bit == 1 && lit_is_zero(c, tl)) { cnf_cl(c, k, lits); continue; }
                }
                int nl = ncv_lit[nc + 1];
                if (nl) { lits[k++] = nl; cnf_cl(c, k, lits); }
            }
        }
        if (add_bwd_bin) {
            for (int nci = 0; nci < 3; nci++) {
                int nl = ncv_lit[nci];
                if (!nl) continue;
                int cv_m = 0, df_m = 0;
                for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
                    int cv = ci - 1;
                    for (int i_f = 0; i_f < df.n; i_f++) {
                        int sm = cv + dab + df.val[i_f];
                        int bit = sm & 1;
                        if (b >= 20) {
                            int tl = tgt_lit[b - 20];
                            if (bit == 0 && lit_is_one(c, tl)) continue;
                            if (bit == 1 && lit_is_zero(c, tl)) continue;
                        }
                        int nc = (sm - bit) >> 1;
                        if (nc == nci - 1) { cv_m |= (1 << ci); df_m |= (1 << i_f); }
                    }
                }
                for (int ci = 0; ci < 3; ci++) if (cv_pres[ci] && cv_lit[ci] && !((cv_m >> ci) & 1)) cl2(c, -nl, -cv_lit[ci]);
                if (df.n > 1) {
                    if (__builtin_popcount(df_m) == 1) { int o = __builtin_ctz(df_m); if (df.lit[o]) cl2(c, -nl, df.lit[o]); }
                    else for (int i_f = 0; i_f < df.n; i_f++) if (df.lit[i_f] && !((df_m >> i_f) & 1)) cl2(c, -nl, -df.lit[i_f]);
                }
            }
        }
        memcpy(cv_pres, ncv_pres, sizeof(cv_pres));
        memcpy(cv_lit, ncv_lit, sizeof(cv_lit));
    }
}


struct RedDU5State {
    int bor;
    int cv20_pres[3], cv20_lit[3];
    int cv29_pres[3], cv29_lit[3];
};

static void add_red_dU5_ex(CNFVec *c, u32 dQ1, const int F0[32], const int F1[32], int sign,
                           int bor_mask, int add_bwd_bin, bool need_cv29, RedDU5State *out) {
    int bor;
    if (bor_mask == 1) bor = c->v_zero;
    else if (bor_mask == 2) bor = c->v_one;
    else bor = cnf_v(c);
    if (out) out->bor = bor;
    int tgt_lit[9];
    tgt_lit[0] = bor; tgt_lit[1] = bor; tgt_lit[2] = -bor;
    for (int i = 3; i < 9; i++) tgt_lit[i] = (sign > 0) ? c->v_zero : c->v_one;

    int cv_pres[3] = {0, 1, 0}, cv_lit[3] = {0, 0, 0};
    for (int b = 0; b < 29; b++) {
        if (b == 20 && out) {
            memcpy(out->cv20_pres, cv_pres, sizeof(cv_pres));
            memcpy(out->cv20_lit, cv_lit, sizeof(cv_lit));
        }
        int dab = bit32(dQ1, b);
        Trit df; int of;
        cnf_diff_trit_pi(c, F0[b], F1[b], &df, &of);
        if (b >= 20) {
            int cv_odd = c->v_zero;
            if (!cv_pres[1]) cv_odd = c->v_one;
            else if (cv_pres[0] || cv_pres[2]) cv_odd = -cv_lit[1];
            int xo = dab ? -of : of;
            cnf_xor2_eq(c, cv_odd, xo, tgt_lit[b - 20]);
        }
        if (b == 28 && !need_cv29) break;
        int reach[3] = {0, 0, 0}, n_reach = 0;
        for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
            int cv = ci - 1;
            for (int i_f = 0; i_f < df.n; i_f++) {
                int sm = cv + dab + df.val[i_f];
                int bit = sm & 1;
                if (b >= 20) {
                    int tl = tgt_lit[b - 20];
                    if (bit == 0 && lit_is_one(c, tl)) continue;
                    if (bit == 1 && lit_is_zero(c, tl)) continue;
                }
                int nc = (sm - bit) >> 1;
                if (nc >= -1 && nc <= 1 && !reach[nc + 1]) { reach[nc + 1] = 1; n_reach++; }
            }
        }
        int ncv_pres[3] = {0, 0, 0}, ncv_lit[3] = {0, 0, 0};
        if (n_reach == 1) {
            for (int i = 0; i < 3; i++) if (reach[i]) { ncv_pres[i] = 1; ncv_lit[i] = 0; }
        } else if (n_reach == 2) {
            int idxs[2], k = 0;
            for (int i = 0; i < 3; i++) if (reach[i]) idxs[k++] = i;
            int v = cnf_v(c);
            ncv_pres[idxs[0]] = 1; ncv_lit[idxs[0]] = v;
            ncv_pres[idxs[1]] = 1; ncv_lit[idxs[1]] = -v;
        } else if (n_reach > 2) {
            int al[3], an = 0;
            for (int i = 0; i < 3; i++) if (reach[i]) { int v = cnf_v(c); ncv_pres[i] = 1; ncv_lit[i] = v; al[an++] = v; }
            cnf_cl(c, an, al);
            for (int i = 0; i < an; i++) for (int j = i + 1; j < an; j++) cl2(c, -al[i], -al[j]);
        }
        for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
            int cv = ci - 1;
            for (int i_f = 0; i_f < df.n; i_f++) {
                int sm = cv + dab + df.val[i_f];
                int bit = sm & 1;
                int nc = (sm - bit) >> 1;
                int lits[4], k = 0;
                if (cv_lit[ci]) lits[k++] = -cv_lit[ci];
                if (df.lit[i_f]) lits[k++] = -df.lit[i_f];
                if (b >= 20) {
                    int tl = tgt_lit[b - 20];
                    if (bit == 0 && lit_is_one(c, tl)) { cnf_cl(c, k, lits); continue; }
                    if (bit == 1 && lit_is_zero(c, tl)) { cnf_cl(c, k, lits); continue; }
                }
                int nl = ncv_lit[nc + 1];
                if (nl) { lits[k++] = nl; cnf_cl(c, k, lits); }
            }
        }
        if (add_bwd_bin) {
            for (int nci = 0; nci < 3; nci++) {
                int nl = ncv_lit[nci];
                if (!nl) continue;
                int cv_m = 0, df_m = 0;
                for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
                    int cv = ci - 1;
                    for (int i_f = 0; i_f < df.n; i_f++) {
                        int sm = cv + dab + df.val[i_f];
                        int bit = sm & 1;
                        if (b >= 20) {
                            int tl = tgt_lit[b - 20];
                            if (bit == 0 && lit_is_one(c, tl)) continue;
                            if (bit == 1 && lit_is_zero(c, tl)) continue;
                        }
                        int nc = (sm - bit) >> 1;
                        if (nc == nci - 1) { cv_m |= (1 << ci); df_m |= (1 << i_f); }
                    }
                }
                for (int ci = 0; ci < 3; ci++) if (cv_pres[ci] && cv_lit[ci] && !((cv_m >> ci) & 1)) cl2(c, -nl, -cv_lit[ci]);
                if (df.n > 1) {
                    if (__builtin_popcount(df_m) == 1) { int o = __builtin_ctz(df_m); if (df.lit[o]) cl2(c, -nl, df.lit[o]); }
                    else for (int i_f = 0; i_f < df.n; i_f++) if (df.lit[i_f] && !((df_m >> i_f) & 1)) cl2(c, -nl, -df.lit[i_f]);
                }
            }
        }
        memcpy(cv_pres, ncv_pres, sizeof(cv_pres));
        memcpy(cv_lit, ncv_lit, sizeof(cv_lit));
    }
    if (need_cv29 && out) {
        memcpy(out->cv29_pres, cv_pres, sizeof(cv_pres));
        memcpy(out->cv29_lit, cv_lit, sizeof(cv_lit));
    }
}



/* 3-state redundant adder for t=2 (lo=15, hi=24) or t=3 (lo=10, hi=19) where
 * r1[lo..hi-1] == r0[lo..hi-1] forces dU[lo..hi-1] to be all-bor (0x000 or 0x1FF),
 * completely independent of B0/B1! */
static void add_red_dU_zero_ex(CNFVec *c, u32 dA, const int F0[32], const int F1[32],
                               int lo, int hi, int add_bwd_bin, RedDU5State *out) {
    int bor = cnf_v(c);
    out->bor = bor;
    int cv_pres[3] = {0, 1, 0}, cv_lit[3] = {0, 0, 0};
    for (int b = 0; b < hi; b++) {
        if (b == lo) {
            memcpy(out->cv20_pres, cv_pres, sizeof(cv_pres));
            memcpy(out->cv20_lit, cv_lit, sizeof(cv_lit));
        }
        int dab = bit32(dA, b);
        Trit df; int of;
        cnf_diff_trit_pi(c, F0[b], F1[b], &df, &of);
        if (b >= lo) {
            int cv_odd = c->v_zero;
            if (!cv_pres[1]) cv_odd = c->v_one;
            else if (cv_pres[0] || cv_pres[2]) cv_odd = -cv_lit[1];
            int xo = dab ? -of : of;
            cnf_xor2_eq(c, cv_odd, xo, bor);
        }
        int reach[3] = {0, 0, 0}, n_reach = 0;
        for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
            int cv = ci - 1;
            for (int i_f = 0; i_f < df.n; i_f++) {
                int sm = cv + dab + df.val[i_f];
                int nc = (sm - (sm & 1)) >> 1;
                if (nc >= -1 && nc <= 1 && !reach[nc + 1]) { reach[nc + 1] = 1; n_reach++; }
            }
        }
        int ncv_pres[3] = {0, 0, 0}, ncv_lit[3] = {0, 0, 0};
        if (n_reach == 1) {
            for (int i = 0; i < 3; i++) if (reach[i]) { ncv_pres[i] = 1; ncv_lit[i] = 0; }
        } else if (n_reach == 2) {
            int idxs[2], k = 0;
            for (int i = 0; i < 3; i++) if (reach[i]) idxs[k++] = i;
            int v = cnf_v(c);
            ncv_pres[idxs[0]] = 1; ncv_lit[idxs[0]] = v;
            ncv_pres[idxs[1]] = 1; ncv_lit[idxs[1]] = -v;
        } else if (n_reach > 2) {
            int al[3], an = 0;
            for (int i = 0; i < 3; i++) if (reach[i]) { int v = cnf_v(c); ncv_pres[i] = 1; ncv_lit[i] = v; al[an++] = v; }
            cnf_cl(c, an, al);
            for (int i = 0; i < an; i++) for (int j = i + 1; j < an; j++) cl2(c, -al[i], -al[j]);
        }
        for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
            int cv = ci - 1;
            for (int i_f = 0; i_f < df.n; i_f++) {
                int sm = cv + dab + df.val[i_f];
                int nc = (sm - (sm & 1)) >> 1;
                int nl = ncv_lit[nc + 1];
                if (nl) {
                    int lits[4], k = 0;
                    if (cv_lit[ci]) lits[k++] = -cv_lit[ci];
                    if (df.lit[i_f]) lits[k++] = -df.lit[i_f];
                    lits[k++] = nl;
                    cnf_cl(c, k, lits);
                }
            }
        }
        if (add_bwd_bin) {
            for (int nci = 0; nci < 3; nci++) {
                int nl = ncv_lit[nci];
                if (!nl) continue;
                int cv_m = 0, df_m = 0, bor_m = 0;
                for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
                    int cv = ci - 1;
                    for (int i_f = 0; i_f < df.n; i_f++) {
                        int sm = cv + dab + df.val[i_f];
                        int bit = sm & 1;
                        int nc = (sm - bit) >> 1;
                        if (nc == nci - 1) {
                            cv_m |= (1 << ci); df_m |= (1 << i_f);
                            if (b >= lo) bor_m |= (1 << bit);
                        }
                    }
                }
                for (int ci = 0; ci < 3; ci++) if (cv_pres[ci] && cv_lit[ci] && !((cv_m >> ci) & 1)) cl2(c, -nl, -cv_lit[ci]);
                if (df.n > 1) {
                    if (__builtin_popcount(df_m) == 1) { int o = __builtin_ctz(df_m); if (df.lit[o]) cl2(c, -nl, df.lit[o]); }
                    else for (int i_f = 0; i_f < df.n; i_f++) if (df.lit[i_f] && !((df_m >> i_f) & 1)) cl2(c, -nl, -df.lit[i_f]);
                }
                if (b >= lo) {
                    if (bor_m == 1) cl2(c, -nl, -bor);
                    else if (bor_m == 2) cl2(c, -nl, bor);
                }
            }
        }
        memcpy(cv_pres, ncv_pres, sizeof(cv_pres));
        memcpy(cv_lit, ncv_lit, sizeof(cv_lit));
    }
    memcpy(out->cv29_pres, cv_pres, sizeof(cv_pres));
    memcpy(out->cv29_lit, cv_lit, sizeof(cv_lit));
}

/* Generalized slice-linked adder skipping [lo..hi-1] via exact algebraic links:
 *   cv_t[lo] == cv_red[lo] - q_bor_lo + red.bor
 *   cv_t[hi] == cv_red[hi] - q_bor_hi + hi_add_lit  (c_y9 for t=1, red.bor for t=2,3) */
static void cnf_add_s_diff_eq_pi_linked(CNFVec *c, const int A0[32], const int A1[32],
                                        const int F0[32], const int F1[32],
                                        const int R0[32], const int R1[32],
                                        int lo, int hi, int q_bor_lo, int q_bor_hi,
                                        int hi_add_lit, const RedDU5State &red,
                                        int add_parity, int skip_odd_forbid, int add_bwd_bin) {
    int cv_pres[5] = {0, 0, 1, 0, 0};
    int cv_lit[5]  = {0, 0, 0, 0, 0};
    int cv_odd_lit = c->v_zero;

    auto step_bit = [&](int b) {
        Trit da, df, ds;
        int oa, of, os;
        cnf_diff_trit_pi(c, A0[b], A1[b], &da, &oa);
        cnf_diff_trit_pi(c, F0[b], F1[b], &df, &of);
        cnf_diff_trit_pi(c, R0[b], R1[b], &ds, &os);

        if (add_parity) {
            int x1 = cnf_xor2(c, cv_odd_lit, oa);
            cnf_xor2_eq(c, of, os, x1);
        }

        int reach[5] = {0, 0, 0, 0, 0}, n_reach = 0;
        for (int ci = 0; ci < 5; ci++) {
            if (!cv_pres[ci]) continue;
            int cv = ci - 2;
            for (int ia = 0; ia < da.n; ia++)
                for (int i_f = 0; i_f < df.n; i_f++)
                    for (int is = 0; is < ds.n; is++) {
                        int sm = cv + da.val[ia] + df.val[i_f] - ds.val[is];
                        if ((sm & 1) == 0) {
                            int nc = sm >> 1;
                            if (nc >= -2 && nc <= 2 && !reach[nc + 2]) { reach[nc + 2] = 1; n_reach++; }
                        }
                    }
        }
        int ncv_pres[5] = {0, 0, 0, 0, 0}, ncv_lit[5] = {0, 0, 0, 0, 0};
        int ncv_odd = c->v_zero;
        if (b < 31) {
            if (n_reach == 1) {
                for (int i = 0; i < 5; i++) if (reach[i]) {
                    ncv_pres[i] = 1; ncv_lit[i] = 0;
                    ncv_odd = (((i - 2) & 1) != 0) ? c->v_one : c->v_zero;
                }
            } else if (n_reach == 2) {
                int idxs[2], k = 0;
                for (int i = 0; i < 5; i++) if (reach[i]) idxs[k++] = i;
                int v = cnf_v(c);
                ncv_pres[idxs[0]] = 1; ncv_lit[idxs[0]] = v;
                ncv_pres[idxs[1]] = 1; ncv_lit[idxs[1]] = -v;
                if (add_parity) {
                    int o0 = ((idxs[0] - 2) & 1) != 0;
                    int o1 = ((idxs[1] - 2) & 1) != 0;
                    if (!o0 && !o1) ncv_odd = c->v_zero;
                    else if (o0 && o1) ncv_odd = c->v_one;
                    else ncv_odd = o0 ? v : -v;
                }
            } else if (n_reach > 2) {
                int al_lits[5], al_n = 0;
                int n_odd = 0, n_even = 0, last_odd = -1, last_even = -1;
                for (int i = 0; i < 5; i++) if (reach[i]) {
                    int v = cnf_v(c); ncv_pres[i] = 1; ncv_lit[i] = v; al_lits[al_n++] = v;
                    if (((i - 2) & 1) != 0) { n_odd++; last_odd = i; } else { n_even++; last_even = i; }
                }
                cnf_cl(c, al_n, al_lits);
                for (int i = 0; i < al_n; i++)
                    for (int j = i + 1; j < al_n; j++) cl2(c, -al_lits[i], -al_lits[j]);
                if (add_parity) {
                    if (n_odd == 0) ncv_odd = c->v_zero;
                    else if (n_even == 0) ncv_odd = c->v_one;
                    else if (n_odd == 1) ncv_odd = ncv_lit[last_odd];
                    else if (n_even == 1) ncv_odd = -ncv_lit[last_even];
                    else {
                        ncv_odd = cnf_v(c);
                        int ol[5], on = 0, el[5], en = 0;
                        ol[on++] = -ncv_odd; el[en++] = ncv_odd;
                        for (int i = 0; i < 5; i++) if (ncv_pres[i]) {
                            if (((i - 2) & 1) != 0) { cl2(c, -ncv_lit[i], ncv_odd); ol[on++] = ncv_lit[i]; }
                            else { cl2(c, -ncv_lit[i], -ncv_odd); el[en++] = ncv_lit[i]; }
                        }
                        cnf_cl(c, on, ol); cnf_cl(c, en, el);
                    }
                }
            }
        }
        for (int ci = 0; ci < 5; ci++) {
            if (!cv_pres[ci]) continue;
            int cv = ci - 2;
            for (int ia = 0; ia < da.n; ia++)
                for (int i_f = 0; i_f < df.n; i_f++)
                    for (int is = 0; is < ds.n; is++) {
                        int sm = cv + da.val[ia] + df.val[i_f] - ds.val[is];
                        int lits[5], k = 0;
                        if (cv_lit[ci]) lits[k++] = -cv_lit[ci];
                        if (da.lit[ia]) lits[k++] = -da.lit[ia];
                        if (df.lit[i_f]) lits[k++] = -df.lit[i_f];
                        if (ds.lit[is]) lits[k++] = -ds.lit[is];
                        if ((sm & 1) != 0) {
                            if (skip_odd_forbid && add_parity && k >= 3) continue;
                            cnf_cl(c, k, lits);
                        } else if (b < 31) {
                            int nc = sm >> 1;
                            if (nc < -2 || nc > 2 || !ncv_pres[nc + 2]) cnf_cl(c, k, lits);
                            else if (ncv_lit[nc + 2]) { lits[k++] = ncv_lit[nc + 2]; cnf_cl(c, k, lits); }
                        }
                    }
        }
        if (add_bwd_bin && b < 31) {
            for (int nci = 0; nci < 5; nci++) {
                int nl = ncv_lit[nci];
                if (!nl) continue;
                int cv_m = 0, da_m = 0, df_m = 0, ds_m = 0;
                for (int ci = 0; ci < 5; ci++) if (cv_pres[ci]) {
                    int cv = ci - 2;
                    for (int ia = 0; ia < da.n; ia++)
                        for (int i_f = 0; i_f < df.n; i_f++)
                            for (int is = 0; is < ds.n; is++) {
                                int sm = cv + da.val[ia] + df.val[i_f] - ds.val[is];
                                if ((sm & 1) == 0 && (sm >> 1) == nci - 2) {
                                    cv_m |= (1 << ci); da_m |= (1 << ia); df_m |= (1 << i_f); ds_m |= (1 << is);
                                }
                            }
                }
                for (int ci = 0; ci < 5; ci++) if (cv_pres[ci] && cv_lit[ci] && !((cv_m >> ci) & 1)) cl2(c, -nl, -cv_lit[ci]);
                if (da.n > 1) {
                    if (__builtin_popcount(da_m) == 1) { int o = __builtin_ctz(da_m); if (da.lit[o]) cl2(c, -nl, da.lit[o]); }
                    else for (int ia = 0; ia < da.n; ia++) if (da.lit[ia] && !((da_m >> ia) & 1)) cl2(c, -nl, -da.lit[ia]);
                }
                if (df.n > 1) {
                    if (__builtin_popcount(df_m) == 1) { int o = __builtin_ctz(df_m); if (df.lit[o]) cl2(c, -nl, df.lit[o]); }
                    else for (int i_f = 0; i_f < df.n; i_f++) if (df.lit[i_f] && !((df_m >> i_f) & 1)) cl2(c, -nl, -df.lit[i_f]);
                }
                if (ds.n > 1) {
                    if (__builtin_popcount(ds_m) == 1) { int o = __builtin_ctz(ds_m); if (ds.lit[o]) cl2(c, -nl, ds.lit[o]); }
                    else for (int is = 0; is < ds.n; is++) if (ds.lit[is] && !((ds_m >> is) & 1)) cl2(c, -nl, -ds.lit[is]);
                }
            }
        }
        if (b < 31) {
            memcpy(cv_pres, ncv_pres, sizeof(cv_pres));
            memcpy(cv_lit, ncv_lit, sizeof(cv_lit));
            cv_odd_lit = ncv_odd;
        }
    };

    for (int b = 0; b < lo; b++) step_bit(b);

    {
        int bvals[2], blits[2], nb = 0;
        if (lit_is_zero(c, red.bor)) { bvals[0] = 0; blits[0] = 0; nb = 1; }
        else if (lit_is_one(c, red.bor)) { bvals[0] = 1; blits[0] = 0; nb = 1; }
        else { bvals[0] = 0; blits[0] = -red.bor; bvals[1] = 1; blits[1] = red.bor; nb = 2; }
        /* Exact unary + binary projections for cv_t[lo] == cv_red[lo] - q_bor_lo + bor */
        for (int ci = 0; ci < 5; ci++) if (cv_pres[ci]) {
            int t_v = ci - 2;
            int r_m = 0, b_m = 0;
            for (int ri = 0; ri < 3; ri++) if (red.cv20_pres[ri]) {
                int rv = ri - 1;
                for (int bi = 0; bi < nb; bi++) {
                    if (t_v == rv - q_bor_lo + bvals[bi]) { r_m |= (1 << ri); b_m |= (1 << bi); }
                }
            }
            if (r_m == 0) {
                if (cv_lit[ci]) cl1(c, -cv_lit[ci]);
                continue;
            }
            if (cv_lit[ci]) {
                if (__builtin_popcount(r_m) == 1) {
                    int o = __builtin_ctz(r_m);
                    if (red.cv20_lit[o]) cl2(c, -cv_lit[ci], red.cv20_lit[o]);
                } else {
                    for (int ri = 0; ri < 3; ri++) if (red.cv20_pres[ri] && red.cv20_lit[ri] && !((r_m >> ri) & 1))
                        cl2(c, -cv_lit[ci], -red.cv20_lit[ri]);
                }
                if (nb == 2) {
                    if (b_m == 1) cl2(c, -cv_lit[ci], blits[0]);
                    else if (b_m == 2) cl2(c, -cv_lit[ci], blits[1]);
                }
            }
            for (int ri = 0; ri < 3; ri++) if (red.cv20_pres[ri] && ((r_m >> ri) & 1)) {
                int rv = ri - 1;
                for (int bi = 0; bi < nb; bi++) if ((b_m >> bi) & 1) {
                    if (t_v == rv - q_bor_lo + bvals[bi]) continue;
                    int lits[3], k = 0;
                    if (cv_lit[ci]) lits[k++] = -cv_lit[ci];
                    if (red.cv20_lit[ri]) lits[k++] = -red.cv20_lit[ri];
                    if (blits[bi]) lits[k++] = -blits[bi];
                    cnf_cl(c, k, lits);
                }
            }
        }
        /* Reverse binary projections from (cv_red[lo], bor) -> cv_t[lo] */
        for (int ri = 0; ri < 3; ri++) if (red.cv20_pres[ri]) {
            int rv = ri - 1;
            for (int bi = 0; bi < nb; bi++) {
                int tv = rv - q_bor_lo + bvals[bi];
                int lits[3], k = 0;
                if (red.cv20_lit[ri]) lits[k++] = -red.cv20_lit[ri];
                if (blits[bi]) lits[k++] = -blits[bi];
                if (tv < -2 || tv > 2 || !cv_pres[tv + 2]) cnf_cl(c, k, lits);
                else if (cv_lit[tv + 2]) { lits[k++] = cv_lit[tv + 2]; cnf_cl(c, k, lits); }
            }
        }
    }

    {
        int yvals[2], ylits[2], ny = 0;
        if (lit_is_zero(c, hi_add_lit)) { yvals[0] = 0; ylits[0] = 0; ny = 1; }
        else if (lit_is_one(c, hi_add_lit)) { yvals[0] = 1; ylits[0] = 0; ny = 1; }
        else { yvals[0] = 0; ylits[0] = -hi_add_lit; yvals[1] = 1; ylits[1] = hi_add_lit; ny = 2; }
        int reach[5] = {0, 0, 0, 0, 0}, n_reach = 0;
        for (int ri = 0; ri < 3; ri++) if (red.cv29_pres[ri]) {
            int rv = ri - 1;
            for (int yi = 0; yi < ny; yi++) {
                int vhi = rv - q_bor_hi + yvals[yi];
                if (vhi >= -2 && vhi <= 2 && !reach[vhi + 2]) { reach[vhi + 2] = 1; n_reach++; }
            }
        }
        int ncv_pres[5] = {0, 0, 0, 0, 0}, ncv_lit[5] = {0, 0, 0, 0, 0};
        int ncv_odd = c->v_zero;
        if (n_reach == 1) {
            for (int i = 0; i < 5; i++) if (reach[i]) {
                ncv_pres[i] = 1; ncv_lit[i] = 0;
                ncv_odd = (((i - 2) & 1) != 0) ? c->v_one : c->v_zero;
            }
        } else if (n_reach == 2) {
            int idxs[2], k = 0;
            for (int i = 0; i < 5; i++) if (reach[i]) idxs[k++] = i;
            int v = cnf_v(c);
            ncv_pres[idxs[0]] = 1; ncv_lit[idxs[0]] = v;
            ncv_pres[idxs[1]] = 1; ncv_lit[idxs[1]] = -v;
            if (add_parity) {
                int o0 = ((idxs[0] - 2) & 1) != 0;
                int o1 = ((idxs[1] - 2) & 1) != 0;
                if (!o0 && !o1) ncv_odd = c->v_zero;
                else if (o0 && o1) ncv_odd = c->v_one;
                else ncv_odd = o0 ? v : -v;
            }
        } else if (n_reach > 2) {
            int al_lits[5], al_n = 0;
            int n_odd = 0, n_even = 0, last_odd = -1, last_even = -1;
            for (int i = 0; i < 5; i++) if (reach[i]) {
                int v = cnf_v(c); ncv_pres[i] = 1; ncv_lit[i] = v; al_lits[al_n++] = v;
                if (((i - 2) & 1) != 0) { n_odd++; last_odd = i; } else { n_even++; last_even = i; }
            }
            cnf_cl(c, al_n, al_lits);
            for (int i = 0; i < al_n; i++)
                for (int j = i + 1; j < al_n; j++) cl2(c, -al_lits[i], -al_lits[j]);
            if (add_parity) {
                if (n_odd == 0) ncv_odd = c->v_zero;
                else if (n_even == 0) ncv_odd = c->v_one;
                else if (n_odd == 1) ncv_odd = ncv_lit[last_odd];
                else if (n_even == 1) ncv_odd = -ncv_lit[last_even];
                else {
                    ncv_odd = cnf_v(c);
                    int ol[5], on = 0, el[5], en = 0;
                    ol[on++] = -ncv_odd; el[en++] = ncv_odd;
                    for (int i = 0; i < 5; i++) if (ncv_pres[i]) {
                        if (((i - 2) & 1) != 0) { cl2(c, -ncv_lit[i], ncv_odd); ol[on++] = ncv_lit[i]; }
                        else { cl2(c, -ncv_lit[i], -ncv_odd); el[en++] = ncv_lit[i]; }
                    }
                    cnf_cl(c, on, ol); cnf_cl(c, en, el);
                }
            }
        }
        for (int ri = 0; ri < 3; ri++) if (red.cv29_pres[ri]) {
            int rv = ri - 1;
            for (int yi = 0; yi < ny; yi++) {
                int vhi = rv - q_bor_hi + yvals[yi];
                int lits[3], k = 0;
                if (red.cv29_lit[ri]) lits[k++] = -red.cv29_lit[ri];
                if (ylits[yi]) lits[k++] = -ylits[yi];
                if (vhi < -2 || vhi > 2 || !ncv_pres[vhi + 2]) cnf_cl(c, k, lits);
                else if (ncv_lit[vhi + 2]) { lits[k++] = ncv_lit[vhi + 2]; cnf_cl(c, k, lits); }
            }
        }
        if (add_bwd_bin) {
            for (int nci = 0; nci < 5; nci++) {
                int nl = ncv_lit[nci];
                if (!nl) continue;
                int r_m = 0, y_m = 0;
                for (int ri = 0; ri < 3; ri++) if (red.cv29_pres[ri]) {
                    int rv = ri - 1;
                    for (int yi = 0; yi < ny; yi++) {
                        if (rv - q_bor_hi + yvals[yi] == nci - 2) { r_m |= (1 << ri); y_m |= (1 << yi); }
                    }
                }
                for (int ri = 0; ri < 3; ri++) if (red.cv29_pres[ri] && red.cv29_lit[ri] && !((r_m >> ri) & 1)) cl2(c, -nl, -red.cv29_lit[ri]);
                if (ny == 2) {
                    if (y_m == 1) cl2(c, -nl, ylits[0]);
                    else if (y_m == 2) cl2(c, -nl, ylits[1]);
                }
            }
        }
        memcpy(cv_pres, ncv_pres, sizeof(cv_pres));
        memcpy(cv_lit, ncv_lit, sizeof(cv_lit));
        cv_odd_lit = ncv_odd;
    }

    for (int b = hi; b < 32; b++) step_bit(b);
}

static void cnf_t9_projected_pi(CNFVec *c, const int Q5[32], const int Q5p[32],
                                const int Q6[32], const int Q6p[32], int sign, int add_t9_par, int add_bwd_bin) {
    int cv_pres[3] = {0, 1, 0}, cv_lit[3] = {0, 0, 0};
    for (int b = 9; b < 32; b++) {
        Trit da, dq6; int oa, oq6;
        cnf_diff_trit_pi(c, Q5[b], Q5p[b], &da, &oa);
        cnf_diff_trit_pi(c, Q6[b], Q6p[b], &dq6, &oq6);
        if (add_t9_par && !lit_is_zero(c, oq6)) {
            /* If (cv + da) is even, then dq6 must be 0 (oq6 = 0). */
            int cv_odd = c->v_zero;
            if (!cv_pres[1]) cv_odd = c->v_one;
            else if (cv_pres[0] || cv_pres[2]) cv_odd = -cv_lit[1];
            /* oq6 => (cv_odd ^ oa) */
            if (lit_is_zero(c, cv_odd)) cl2(c, -oq6, oa);
            else if (lit_is_one(c, cv_odd)) cl2(c, -oq6, -oa);
            else {
                cl3(c, -oq6, cv_odd, oa);
                cl3(c, -oq6, -cv_odd, -oa);
            }
        }
        if (b == 31) {
            for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
                int cv = ci - 1;
                for (int ia = 0; ia < da.n; ia++) {
                    if (((cv + da.val[ia]) & 1) != 0) continue;
                    for (int iq = 0; iq < dq6.n; iq++) {
                        if (dq6.val[iq] == 0) continue;
                        int lits[3], k = 0;
                        if (cv_lit[ci]) lits[k++] = -cv_lit[ci];
                        if (da.lit[ia]) lits[k++] = -da.lit[ia];
                        if (dq6.lit[iq]) lits[k++] = -dq6.lit[iq];
                        cnf_cl(c, k, lits);
                    }
                }
            }
            break;
        }
        auto df_set = [&](int qd, int out[2]) -> int {
            if (sign > 0) {
                if (qd == 0)  { out[0] = -1; out[1] = 0; return 2; }
                if (qd == -1) { out[0] = -1; return 1; }
                out[0] = -1; out[1] = 1; return 2;
            } else {
                if (qd == 0) { out[0] = 0; out[1] = 1; return 2; }
                if (qd == 1) { out[0] = 1; return 1; }
                out[0] = -1; out[1] = 1; return 2;
            }
        };
        int reach[3] = {0, 0, 0}, n_reach = 0;
        for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
            int cv = ci - 1;
            for (int ia = 0; ia < da.n; ia++) for (int iq = 0; iq < dq6.n; iq++) {
                int dfs[2], nd = df_set(dq6.val[iq], dfs);
                for (int id = 0; id < nd; id++) {
                    int sm = cv + da.val[ia] + dfs[id];
                    if ((sm & 1) == 0) {
                        int nc = sm >> 1;
                        if (nc >= -1 && nc <= 1 && !reach[nc + 1]) { reach[nc + 1] = 1; n_reach++; }
                    }
                }
            }
        }
        int ncv_pres[3] = {0, 0, 0}, ncv_lit[3] = {0, 0, 0};
        if (n_reach == 1) {
            for (int i = 0; i < 3; i++) if (reach[i]) { ncv_pres[i] = 1; ncv_lit[i] = 0; }
        } else if (n_reach == 2) {
            int idxs[2], k = 0;
            for (int i = 0; i < 3; i++) if (reach[i]) idxs[k++] = i;
            int v = cnf_v(c);
            ncv_pres[idxs[0]] = 1; ncv_lit[idxs[0]] = v;
            ncv_pres[idxs[1]] = 1; ncv_lit[idxs[1]] = -v;
        } else if (n_reach > 2) {
            int al[3], an = 0;
            for (int i = 0; i < 3; i++) if (reach[i]) { int v = cnf_v(c); ncv_pres[i] = 1; ncv_lit[i] = v; al[an++] = v; }
            cnf_cl(c, an, al);
            for (int i = 0; i < an; i++) for (int j = i + 1; j < an; j++) cl2(c, -al[i], -al[j]);
        }
        for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
            int cv = ci - 1;
            for (int ia = 0; ia < da.n; ia++) for (int iq = 0; iq < dq6.n; iq++) {
                int dfs[2], nd = df_set(dq6.val[iq], dfs);
                int ncs[3], n_nc = 0;
                for (int id = 0; id < nd; id++) {
                    int sm = cv + da.val[ia] + dfs[id];
                    if ((sm & 1) == 0) {
                        int nc = sm >> 1;
                        if (nc >= -1 && nc <= 1) ncs[n_nc++] = nc + 1;
                    }
                }
                int lits[6], k = 0;
                if (cv_lit[ci]) lits[k++] = -cv_lit[ci];
                if (da.lit[ia]) lits[k++] = -da.lit[ia];
                if (dq6.lit[iq]) lits[k++] = -dq6.lit[iq];
                if (n_nc == 0) {
                    cnf_cl(c, k, lits);
                } else {
                    bool taut = false;
                    for (int m = 0; m < n_nc; m++) {
                        if (ncv_lit[ncs[m]] == 0) { taut = true; break; }
                        lits[k++] = ncv_lit[ncs[m]];
                    }
                    if (!taut) cnf_cl(c, k, lits);
                }
            }
        }
        if (add_bwd_bin) {
            for (int nci = 0; nci < 3; nci++) {
                int nl = ncv_lit[nci];
                if (!nl) continue;
                int cv_m = 0, da_m = 0, dq_m = 0;
                for (int ci = 0; ci < 3; ci++) if (cv_pres[ci]) {
                    int cv = ci - 1;
                    for (int ia = 0; ia < da.n; ia++) for (int iq = 0; iq < dq6.n; iq++) {
                        int dfs[2], nd = df_set(dq6.val[iq], dfs);
                        for (int id = 0; id < nd; id++) {
                            int sm = cv + da.val[ia] + dfs[id];
                            if ((sm & 1) == 0 && (sm >> 1) == nci - 1) {
                                cv_m |= (1 << ci); da_m |= (1 << ia); dq_m |= (1 << iq);
                            }
                        }
                    }
                }
                for (int ci = 0; ci < 3; ci++) if (cv_pres[ci] && cv_lit[ci] && !((cv_m >> ci) & 1)) cl2(c, -nl, -cv_lit[ci]);
                if (da.n > 1) {
                    if (__builtin_popcount(da_m) == 1) { int o = __builtin_ctz(da_m); if (da.lit[o]) cl2(c, -nl, da.lit[o]); }
                    else for (int ia = 0; ia < da.n; ia++) if (da.lit[ia] && !((da_m >> ia) & 1)) cl2(c, -nl, -da.lit[ia]);
                }
                if (dq6.n > 1) {
                    if (__builtin_popcount(dq_m) == 1) { int o = __builtin_ctz(dq_m); if (dq6.lit[o]) cl2(c, -nl, dq6.lit[o]); }
                    else for (int iq = 0; iq < dq6.n; iq++) if (dq6.lit[iq] && !((dq_m >> iq) & 1)) cl2(c, -nl, -dq6.lit[iq]);
                }
            }
        }
        memcpy(cv_pres, ncv_pres, sizeof(cv_pres));
        memcpy(cv_lit, ncv_lit, sizeof(cv_lit));
    }
}

/* Extended CNF flags:
 * bit0=add_red_dU5, bit1=add_parity, bit2=proj_t9, bit3=late_q4u, bit4=early_q4u,
 * bit5=t9_parity, bit6=q4_pairs, bit7=skip_odd_forbid */
static void build_bridge_cnf_vec(CNFVec &c, const u32 S1[4], const u32 S2[4], int sign,
                                 u32 dQ4, u32 D, int fix_q7lo, int cnf_flags, u32 force_ex_mask,
                                 int Q_out[8][32], int Q5p_out[32], int Q6p_out[32], int Q8hi_out[23]) {
    int use_r5    = (cnf_flags >> 0) & 1;
    int use_par   = (cnf_flags >> 1) & 1;
    int proj9     = (cnf_flags >> 2) & 1;
    int late_q4u  = (cnf_flags >> 3) & 1;
    int early_u   = (cnf_flags >> 4) & 1;
    int t9_par    = (cnf_flags >> 5) & 1;
    int q4_pairs  = (cnf_flags >> 6) & 1;
    int skip_odd  = (cnf_flags >> 7) & 1;
    int bwd_bin   = (cnf_flags >> 8) & 1;
    int link_t1   = (cnf_flags >> 10) & 1;
    int link_t2   = (cnf_flags >> 11) & 1;
    int link_t3   = (cnf_flags >> 12) & 1;

    cnf_init(&c);

    int A0[8][32], A1[8][32];
    cnf_const_word(&c, S1[0], A0[0]); cnf_const_word(&c, S1[3], A0[1]);
    cnf_const_word(&c, S1[2], A0[2]); cnf_const_word(&c, S1[1], A0[3]);
    cnf_const_word(&c, S2[0], A1[0]); cnf_const_word(&c, S2[3], A1[1]);
    cnf_const_word(&c, S2[2], A1[2]); cnf_const_word(&c, S2[1], A1[3]);

    u32 q4_can0 = 0u, q4_can1 = 0u;
    int bor_mask = 3;
    uint8_t pair_ok[28];
    if (early_u || late_q4u || q4_pairs)
        compute_q4_forced_masks_ex(S1, S2, sign, dQ4, D, &q4_can0, &q4_can1, &bor_mask, q4_pairs ? pair_ok : nullptr);

    if (early_u) {
        for (int b = 0; b < 32; b++) {
            if (b < 29 && ((q4_can0 >> b) & 1u) && !((q4_can1 >> b) & 1u)) A0[4][b] = c.v_zero;
            else if (b < 29 && !((q4_can0 >> b) & 1u) && ((q4_can1 >> b) & 1u)) A0[4][b] = c.v_one;
            else if (q4_pairs && b > 0 && b < 29 && pair_ok[b - 1] == 0x9u) A0[4][b] = A0[4][b - 1];
            else if (q4_pairs && b > 0 && b < 29 && pair_ok[b - 1] == 0x6u) A0[4][b] = -A0[4][b - 1];
            else A0[4][b] = cnf_v(&c);
        }
    } else {
        cnf_word(&c, A0[4]);
    }
    if (q4_pairs) {
        for (int b = 0; b < 28; b++) {
            uint8_t m = pair_ok[b];
            if (!m || m == 0xFu) continue;
            if (!(m & 1u)) cl2(&c,  A0[4][b],  A0[4][b + 1]);
            if (!(m & 2u)) cl2(&c,  A0[4][b], -A0[4][b + 1]);
            if (!(m & 4u)) cl2(&c, -A0[4][b],  A0[4][b + 1]);
            if (!(m & 8u)) cl2(&c, -A0[4][b], -A0[4][b + 1]);
        }
    }
    int c_x9 = c.v_zero;
    cnf_add32_const(&c, A0[4], dQ4, A1[4], &c_x9);
    if (late_q4u && !early_u) {
        for (int b = 0; b < 29; b++) {
            if (((q4_can0 >> b) & 1u) && !((q4_can1 >> b) & 1u)) cl1(&c, -A0[4][b]);
            else if (!((q4_can0 >> b) & 1u) && ((q4_can1 >> b) & 1u)) cl1(&c, A0[4][b]);
        }
    }

    if (D != 0u) {
        int B0_0[32];
        cnf_add32_const(&c, A0[4], 0u - S1[1], B0_0);
        if (D & 0x7Fu) cnf_leq_const(&c, B0_0, 7, 127u - (D & 0x7Fu));
        if (D >> 7)    cnf_leq_const(&c, B0_0 + 7, 25, 0x1FFFFFFu - (D >> 7));
    }

    int B0_1[32], B1_1[32];
    cnf_word(&c, B0_1);
    B1_1[0] = B0_1[0]; B1_1[1] = B0_1[1];
    int c_y9 = c.v_zero;
    {
        u32 delta_b = (sign > 0) ? 4u : (512u - 4u);
        int cy = c.v_zero;
        for (int b = 2; b < 9; b++) {
            int kb = ((delta_b >> b) & 1u) ? c.v_one : c.v_zero;
            int nc; cnf_fa(&c, B0_1[b], kb, cy, &B1_1[b], &nc); cy = nc;
        }
        c_y9 = cy;
    }
    for (int b = 9; b < 32; b++) B1_1[b] = cnf_v(&c);
    int cy0_9 = c.v_zero;
    cnf_add32(&c, A0[4], B0_1, A0[5], &cy0_9);
    for (int b = 0; b < 9; b++) A1[5][b] = A0[5][b];
    {
        /* Exact algebraic identity for low-9 carry-out: cy1 = -(cy0_9 ^ c_x9 ^ c_y9). */
        int cy1 = -cnf_xor2(&c, cy0_9, cnf_xor2(&c, c_x9, c_y9));
        for (int b = 9; b < 32; b++) {
            if (b == 31) {
                A1[5][b] = cnf_xor2(&c, cnf_xor2(&c, A1[4][b], B1_1[b]), cy1);
            } else {
                int nc1;
                cnf_fa(&c, A1[4][b], B1_1[b], cy1, &A1[5][b], &nc1);
                cy1 = nc1;
            }
        }
    }

    int Q6_lo[9], Q6_31 = cnf_v(&c), Q6p_31 = cnf_v(&c);
    for (int b = 0; b < 9; b++) Q6_lo[b] = cnf_v(&c);
    int Q7_lo[9], Q7_31 = cnf_v(&c);
    for (int b = 0; b < 9; b++) Q7_lo[b] = fix_q7lo ? c.v_one : cnf_v(&c);

    for (int b = 0; b < 9; b++) { A0[6][b] = Q6_lo[b]; A1[6][b] = Q6_lo[b]; }
    A0[6][31] = Q6_31; A1[6][31] = Q6p_31;

    int s31;
    if (sign > 0) {
        u32 K8 = dQ4 + 4u;
        int carry = c.v_zero;
        for (int b = 9; b < 31; b++) {
            int kb = ((K8 >> b) & 1u) ? c.v_one : c.v_zero;
            if ((force_ex_mask >> b) & 1u) {
                /* Force f_neut[b]==1: Q6[b]=1, Q6'[b]=0; exact carry propagation. */
                A0[6][b] = c.v_one;
                if (kb == c.v_zero) { cnf_eq(&c, A1[5][b], -carry); carry = c.v_zero; }
                else                { cnf_eq(&c, A1[5][b],  carry); }
                A1[6][b] = c.v_zero;
            } else {
                int nc;
                cnf_fa(&c, A1[5][b], kb, carry, &A0[6][b], &nc);
                carry = nc;
                A1[6][b] = cnf_v(&c);
            }
        }
        s31 = cnf_xor2(&c, carry, ((K8 >> 31) & 1u) ? c.v_one : c.v_zero);
    } else {
        u32 K8 = dQ4 - 4u;
        u32 neg_K8 = 0u - K8;
        int carry = c.v_zero;
        for (int b = 9; b < 31; b++) {
            int kb = ((neg_K8 >> b) & 1u) ? c.v_one : c.v_zero;
            if ((force_ex_mask >> b) & 1u) {
                /* Force f_neut[b]==1: Q6[b]=0, Q6'[b]=1; exact carry propagation. */
                A1[6][b] = c.v_one;
                if (kb == c.v_zero) { cnf_eq(&c, A0[5][b], -carry); carry = c.v_zero; }
                else                { cnf_eq(&c, A0[5][b],  carry); }
                A0[6][b] = c.v_zero;
            } else {
                int nc;
                cnf_fa(&c, A0[5][b], kb, carry, &A1[6][b], &nc);
                carry = nc;
                A0[6][b] = cnf_v(&c);
            }
        }
        s31 = cnf_xor2(&c, carry, ((neg_K8 >> 31) & 1u) ? c.v_one : c.v_zero);
    }
    int lhs0 = cnf_xor2(&c, A0[5][31], Q6p_31);
    int lhs1 = cnf_xor2(&c, Q6_31, A1[5][31]);
    cl3(&c,  Q7_31, -lhs0,  s31); cl3(&c,  Q7_31,  lhs0, -s31);
    cl3(&c, -Q7_31, -lhs1,  s31); cl3(&c, -Q7_31,  lhs1, -s31);

    if (sign > 0) {
        int carry = c.v_one;
        for (int b = 9; b < 31; b++) {
            if ((force_ex_mask >> b) & 1u) {
                /* Force Q9[b] = (~dQ6)[b] == 0 <=> carry_b == 1 (since Q6[b]=1, Q6'[b]=0).
                 * Then carry_{b+1} = carry3(0, 0, 1) = 0. */
                cl1(&c, carry);
                carry = c.v_zero;
            } else {
                carry = cnf_carry3(&c, A1[6][b], -A0[6][b], carry);
            }
        }
        cnf_xor2_eq(&c, A1[6][31], -A0[6][31], -carry);
    } else {
        int carry = c.v_zero;
        for (int b = 9; b < 31; b++) {
            if ((force_ex_mask >> b) & 1u) {
                /* Force Q9[b] = (dQ6 - 0x200)[b] == 0 <=> carry_b == 0 (since Q6[b]=0, Q6'[b]=1).
                 * Then carry_{b+1} = carry3(1, 1, 0) = 1. */
                cl1(&c, -carry);
                carry = c.v_one;
            } else {
                carry = cnf_carry3(&c, A1[6][b], -A0[6][b], carry);
            }
        }
        cnf_xor2_eq(&c, A1[6][31], -A0[6][31], carry);
    }

    for (int b = 0; b < 9; b++) { A0[7][b] = Q7_lo[b]; A1[7][b] = Q7_lo[b]; }
    int mid0 = (sign > 0) ? c.v_one : c.v_zero;
    int mid1 = (sign > 0) ? c.v_zero : c.v_one;
    for (int b = 9; b < 31; b++) { A0[7][b] = mid0; A1[7][b] = mid1; }
    A0[7][31] = Q7_31; A1[7][31] = -Q7_31;

    for (int t = 1; t <= 3; t++) {
        int B0[32], B1[32];
        if (t == 1) {
            memcpy(B0, B0_1, sizeof(B0));
            memcpy(B1, B1_1, sizeof(B1));
        } else if (t == 3 && fix_q7lo) {
            if (sign > 0) {
                for (int b = 0; b < 31; b++) B0[b] = -A0[6][b];
                B0[31] = cnf_xor2(&c, Q7_31, Q6_31);
                for (int b = 0; b < 9; b++) B1[b] = B0[b];
                int z = c.v_zero;
                for (int b = 9; b < 31; b++) {
                    B1[b] = cnf_xor2(&c, A1[6][b], z);
                    z = cnf_or2(&c, z, A1[6][b]);
                }
                B1[31] = cnf_xor2(&c, cnf_xor2(&c, A1[6][31], z), A1[7][31]);
            } else {
                for (int b = 0; b < 31; b++) B1[b] = -A1[6][b];
                B1[31] = cnf_xor2(&c, -Q7_31, Q6p_31);
                for (int b = 0; b < 9; b++) B0[b] = B1[b];
                int z = c.v_zero;
                for (int b = 9; b < 31; b++) {
                    B0[b] = cnf_xor2(&c, A0[6][b], z);
                    z = cnf_or2(&c, z, A0[6][b]);
                }
                B0[31] = cnf_xor2(&c, cnf_xor2(&c, A0[6][31], z), A0[7][31]);
            }
        } else {
            cnf_word(&c, B0);
            for (int b = 0; b < 9; b++) B1[b] = B0[b];
            for (int b = 9; b < 32; b++) B1[b] = cnf_v(&c);
            int carry = c.v_zero;
            for (int b = 0; b < 9; b++) {
                int nc; cnf_fa_sum_eq(&c, A0[t + 3][b], B0[b], carry, A0[t + 4][b], &nc); carry = nc;
            }
            int c0 = carry, c1 = carry;
            for (int b = 9; b < 32; b++) {
                if (b == 31) {
                    cnf_xor2_eq(&c, cnf_xor2(&c, A0[t + 3][b], B0[b]), c0, A0[t + 4][b]);
                    cnf_xor2_eq(&c, cnf_xor2(&c, A1[t + 3][b], B1[b]), c1, A1[t + 4][b]);
                } else {
                    int nc0, nc1;
                    cnf_fa_sum_eq(&c, A0[t + 3][b], B0[b], c0, A0[t + 4][b], &nc0); c0 = nc0;
                    cnf_fa_sum_eq(&c, A1[t + 3][b], B1[b], c1, A1[t + 4][b], &nc1); c1 = nc1;
                }
            }
        }
        unsigned s = H_MD5_S[t];
        int r0[32], r1[32], f0[32], f1[32];
        for (int i = 0; i < 32; i++) {
            r0[i] = B0[(i + s) & 31u];
            r1[i] = B1[(i + s) & 31u];
        }
        if ((cnf_flags >> 9) & 1) {
            for (int b = 0; b < 32; b++) {
                if (t == 3 && b < 9) {
                    /* Q6[0..8]==Q6p[0..8] and Q5[0..8]==Q5p[0..8]: Q5 cancels identically in F1-F0. */
                    f0[b] = cnf_and2(&c, -A0[6][b], A0[4][b]);
                    f1[b] = cnf_and2(&c, -A0[6][b], A1[4][b]);
                } else if (t == 2 && b < 9 && A0[3][b] == A1[3][b]) {
                    /* Q5[0..8]==Q5p[0..8] and Q3[b]==Q3p[b]: Q3 cancels identically in F1-F0. */
                    f0[b] = cnf_and2(&c, A0[5][b], A0[4][b]);
                    f1[b] = cnf_and2(&c, A0[5][b], A1[4][b]);
                } else if (t == 2 && b < 2 && A0[4][b] == A1[4][b]) {
                    /* Q4[0..1]==Q4p[0..1] and Q3[b]!=Q3p[b]: Q4 cancels identically in F1-F0. */
                    if (lit_is_zero(&c, A0[3][b]) && lit_is_one(&c, A1[3][b])) {
                        f0[b] = c.v_zero; f1[b] = -A0[5][b];
                    } else {
                        f0[b] = -A0[5][b]; f1[b] = c.v_zero;
                    }
                } else {
                    f0[b] = cnf_f_bit(&c, A0[t + 3][b], A0[t + 2][b], A0[t + 1][b]);
                    f1[b] = cnf_f_bit(&c, A1[t + 3][b], A1[t + 2][b], A1[t + 1][b]);
                }
            }
        } else {
            cnf_f_word(&c, A0[t + 3], A0[t + 2], A0[t + 1], f0);
            cnf_f_word(&c, A1[t + 3], A1[t + 2], A1[t + 1], f1);
        }
        RedDU5State red_st{};
        int link_lo = 0, link_hi = 0, link_qblo = 0, link_qbhi = 0, link_hiadd = 0;
        bool did_red_link = false;
        if (t == 1 && use_r5) {
            if (link_t1) {
                add_red_dU5_ex(&c, S2[3] - S1[3], f0, f1, sign, bor_mask, bwd_bin, true, &red_st);
                link_lo = 20; link_hi = 29;
                link_qblo = ((S2[3] & 0xFFFFFu) < (S1[3] & 0xFFFFFu)) ? 1 : 0;
                link_qbhi = ((S2[3] & 0x1FFFFFFFu) < (S1[3] & 0x1FFFFFFFu)) ? 1 : 0;
                link_hiadd = c_y9;
                did_red_link = true;
            } else {
                add_red_dU5(&c, S2[3] - S1[3], f0, f1, sign, bor_mask, bwd_bin);
            }
        } else if (t == 2 && link_t2) {
            add_red_dU_zero_ex(&c, S2[2] - S1[2], f0, f1, 15, 24, bwd_bin, &red_st);
            link_lo = 15; link_hi = 24;
            link_qblo = ((S2[2] & 0x7FFFu) < (S1[2] & 0x7FFFu)) ? 1 : 0;
            link_qbhi = ((S2[2] & 0xFFFFFFu) < (S1[2] & 0xFFFFFFu)) ? 1 : 0;
            link_hiadd = red_st.bor;
            did_red_link = true;
        } else if (t == 3 && link_t3) {
            add_red_dU_zero_ex(&c, S2[1] - S1[1], f0, f1, 10, 19, bwd_bin, &red_st);
            link_lo = 10; link_hi = 19;
            link_qblo = ((S2[1] & 0x3FFu) < (S1[1] & 0x3FFu)) ? 1 : 0;
            link_qbhi = ((S2[1] & 0x7FFFFu) < (S1[1] & 0x7FFFFu)) ? 1 : 0;
            link_hiadd = red_st.bor;
            did_red_link = true;
        }
        if ((cnf_flags >> 9) & 1) {
            if (t == 3) {
                for (int b = 0; b < 9; b++) if (f0[b] != f1[b]) {
                    int dz = -cnf_xor2(&c, f0[b], f1[b]);
                    cl2(&c, -A0[6][b], dz);
                }
            } else if (t == 2) {
                for (int b = 0; b < 9; b++) {
                    if (A0[3][b] == A1[3][b]) {
                        if (f0[b] != f1[b]) {
                            int dz = -cnf_xor2(&c, f0[b], f1[b]);
                            cl2(&c, A0[5][b], dz);
                        }
                    } else if (b >= 2 && f0[b] != f1[b] && f0[b] != -f1[b]) {
                        int dz = -cnf_xor2(&c, f0[b], f1[b]);
                        cl2(&c, -dz, A0[5][b]);
                    }
                }
            }
        }
        if (did_red_link) {
            cnf_add_s_diff_eq_pi_linked(&c, A0[t], A1[t], f0, f1, r0, r1,
                                        link_lo, link_hi, link_qblo, link_qbhi,
                                        link_hiadd, red_st,
                                        use_par, skip_odd, bwd_bin);
        } else {
            cnf_add_s_diff_eq_pi(&c, A0[t], A1[t], f0, f1, r0, r1, 0, 0, use_par, skip_odd, bwd_bin);
        }
    }

    int Q8_hi[23];
    if (proj9) {
        for (int i = 0; i < 23; i++) Q8_hi[i] = c.v_zero;
        cnf_t9_projected_pi(&c, A0[5], A1[5], A0[6], A1[6], sign, t9_par, bwd_bin);
    } else {
        int F0_9[32], F1_9[32];
        for (int i = 0; i < 23; i++) Q8_hi[i] = cnf_v(&c);
        for (int b = 0; b < 9; b++) { F0_9[b] = c.v_zero; F1_9[b] = c.v_zero; }
        if (sign > 0) {
            for (int b = 9; b < 31; b++) {
                F0_9[b] = cnf_or2(&c, Q8_hi[b - 9], A0[6][b]);
                F1_9[b] = cnf_and2(&c, -Q8_hi[b - 9], A1[6][b]);
            }
        } else {
            for (int b = 9; b < 31; b++) {
                F0_9[b] = cnf_and2(&c, -Q8_hi[b - 9], A0[6][b]);
                F1_9[b] = cnf_or2(&c, Q8_hi[b - 9], A1[6][b]);
            }
        }
        F0_9[31] = cnf_f_bit(&c, Q8_hi[22],  Q7_31, A0[6][31]);
        F1_9[31] = cnf_f_bit(&c, Q8_hi[22], -Q7_31, A1[6][31]);
        cnf_add_s_diff_eq_pi(&c, A0[5], A1[5], F0_9, F1_9, NULL, NULL, 1, 9, use_par, skip_odd, bwd_bin);
    }

    memcpy(Q_out, A0, sizeof(A0));
    memcpy(Q5p_out, A1[5], sizeof(A1[5]));
    memcpy(Q6p_out, A1[6], sizeof(A1[6]));
    memcpy(Q8hi_out, Q8_hi, sizeof(Q8_hi));
}
static inline int lit_val(const int8_t *assign, int lit) {
    int av = lit > 0 ? lit : -lit;
    int val = assign[av] ? 1 : 0;
    return lit > 0 ? val : (val ^ 1);
}

/* K=11 check for a valid q8 mask.
 * q1/q2 hold Q_0..Q_10 of both paths for candidate M[0..10]. */
static int check_q8_mask_valid11(const u32 q1[11], const u32 q2[11], const u32 M_pre[11],
                                 u32 C8, u32 C9, u32 delta_mask) {
    u32 tq8 = q1[8] ^ delta_mask;
    u32 tm8 = rotr32(tq8 - q1[7], 7) - C8;
    u32 tm9 = rotr32(q1[9] - tq8, 12) - C9 - F_fn(tq8, q1[7], q1[6]);
    u32 a1 = q1[4], b1 = q1[7], c1 = q1[6], d1 = q1[5];
    u32 a2 = q2[4], b2 = q2[7], c2 = q2[6], d2 = q2[5];
    for (int t = 8; t < 11; t++) {
        u32 mt = (t == 8) ? tm8 : (t == 9) ? tm9 : M_pre[t];
        u32 nb1 = b1 + rotl32(a1 + F_fn(b1, c1, d1) + mt + H_MD5_K[t], H_MD5_S[t]);
        u32 nb2 = b2 + rotl32(a2 + F_fn(b2, c2, d2) + mt + H_MD5_K[t], H_MD5_S[t]);
        a1 = d1; d1 = c1; c1 = b1; b1 = nb1;
        a2 = d2; d2 = c2; c2 = b2; b2 = nb2;
        if (t == 8) { if (nb1 != tq8 || nb2 != tq8) return 0; }
        else { if (nb1 != q1[t] || nb2 != q2[t]) return 0; }
    }
    return 1;
}

/* Full 11-step double-path gate with q8 tunnel precheck:
 * count single-bit Q8 flips (among t8_mask bits) that keep Q8/Q9/Q10 merged;
 * require n_valid_q8 >= 1 so the block solver never sees n_tbits == 0. */

/* Exact fix27(18) eligibility check:
 * returns 1 iff P.fast_r1 == 1, lo9_ok == 1, and bit 18 passes pre_cond + check_q8_mask_valid
 * (guaranteeing P.fix27_mask == (1u << 18) and k_solve_block_fast<1> dispatch). */
static int check_fix27_18_exact(const u32 q1[11], const u32 q2[11], const u32 M_pre[11],
                                u32 C8, u32 C9) {
    u32 dQ7 = q2[7] - q1[7];
    if (q2[8] != q1[8] || q2[9] != q1[9] || q2[10] != q1[10]) return 0;
    if ((q1[9] & 0x80000000u) != 0u || (q1[10] & 0x80000000u) != 0u) return 0;
    if (dQ7 != 0x00000200u && dQ7 != 0xFFFFFE00u) return 0;
    u32 f_neut = ((~(q1[6] ^ q2[6])) & (~(q1[7] ^ q2[7])))
               | ((~(q1[6] ^ q1[7])) & (~(q2[6] ^ q2[7])));
    u32 pre_cond = (~q1[9]) & q1[10] & f_neut & (~(q1[8] ^ q2[8])) & 0x7FFFFFFFu;
    if ((pre_cond & 0x1FFu) != 0x1FFu || (q1[9] & 0x1FFu) != 0u) return 0;
    if (((pre_cond >> 18) & 1u) == 0u) return 0;
    const u32 eps[3] = { 0u, 1u, 0x1FFu };
    const u32 q8_lo9 = q1[8] & 0x1FFu;
    for (int e = 0; e < 3; e++) {
        if (!check_q8_mask_valid11(q1, q2, M_pre, C8, C9, eps[e])) return 0;
        if (!check_q8_mask_valid11(q1, q2, M_pre, C8, C9, q8_lo9 ^ eps[e])) return 0;
    }
    for (int b = 0; b < 9; b++) {
        if (!check_q8_mask_valid11(q1, q2, M_pre, C8, C9, 1u << b)) return 0;
    }
    const u32 m18 = 1u << 18;
    for (int e = 0; e < 3; e++) {
        if (!check_q8_mask_valid11(q1, q2, M_pre, C8, C9, m18 ^ eps[e])) return 0;
        if (!check_q8_mask_valid11(q1, q2, M_pre, C8, C9, m18 ^ q8_lo9 ^ eps[e])) return 0;
    }
    return 1;
}

static int check_full11_and_q8(const u32 H1[4], const u32 H2[4], const u32 M_out[11],
                               int min_t8, bool require_fix27, u32 *dq7_out, int *t8_out, int *q8valid_out) {
    u32 a1 = H1[0], b1 = H1[1], c1 = H1[2], d1 = H1[3];
    u32 a2 = H2[0], b2 = H2[1], c2 = H2[2], d2 = H2[3];
    u32 q1[11], q2[11];
    for (int t = 0; t < 11; t++) {
        step_r1(&a1, &b1, &c1, &d1, M_out[t], t, &q1[t]);
        step_r1(&a2, &b2, &c2, &d2, M_out[t], t, &q2[t]);
    }
    u32 dq7 = q2[7] - q1[7];
    u32 t8_mask = (~q1[9]) & q1[10] & (~(q1[6] ^ q2[6])) & (~(q1[7] ^ q2[7])) & (~(q1[8] ^ q2[8])) & 0x7FFFFFFFu;
    int t8_est = __builtin_popcount(t8_mask);
    *dq7_out = dq7;
    *t8_out = t8_est;
    int basic = (q1[8] == q2[8]) && (q1[9] == q2[9]) && (q1[10] == q2[10])
        && (dq7 == 0x00000200u || dq7 == 0xFFFFFE00u)
        && ((q1[9] >> 31) == 0u) && ((q1[10] >> 31) == 0u)
        && (t8_est >= min_t8);
    int n_valid = 0;
    if (basic) {
        u32 C8 = q1[4] + F_fn(q1[7], q1[6], q1[5]) + H_MD5_K[8];
        u32 C9 = q1[5] + H_MD5_K[9];
        for (int j = 0; j < 31; j++) {
            if (!((t8_mask >> j) & 1u)) continue;
            if (check_q8_mask_valid11(q1, q2, M_out, C8, C9, 1u << j)) n_valid++;
        }
    }
    *q8valid_out = n_valid;
    if (!(basic && (n_valid >= 1))) return 0;
    if (require_fix27) {
        u32 C8 = q1[4] + F_fn(q1[7], q1[6], q1[5]) + H_MD5_K[8];
        u32 C9 = q1[5] + H_MD5_K[9];
        if (!check_fix27_18_exact(q1, q2, M_out, C8, C9)) return 0;
    }
    return 1;
}

/* ---- Native t=9 slice DP Q8 reconstruction ---- */
static int pick_weighted_ld(const long double *w, int n, u64 &rng) {
    long double tot = 0.0L;
    for (int i = 0; i < n; i++) tot += w[i];
    if (!(tot > 0.0L)) return -1;
    long double r = (long double)(splitmix64(rng) >> 11) * (1.0L / 9007199254740992.0L) * tot;
    for (int i = 0; i < n; i++) { r -= w[i]; if (r < 0.0L) return i; }
    return n - 1;
}

static u64 t9_slice_dp(u32 Q5, u32 Q5p, u32 Q6, u32 Q6p, u32 Q7, u32 Q7p,
                       u64 bk[33][5]) {
    for (int s = 0; s < 5; s++) bk[32][s] = 1ULL;
    for (int j = 31; j >= 9; j--) {
        int da = bit32(Q5p, j) - bit32(Q5, j);
        for (int s = 0; s < 5; s++) {
            int cv = s - 2;
            __uint128_t acc = 0;
            for (int q8b = 0; q8b < 2; q8b++) {
                int f = q8b ? bit32(Q7, j) : bit32(Q6, j);
                int fp = q8b ? bit32(Q7p, j) : bit32(Q6p, j);
                int sm = cv + da + (fp - f);
                if ((sm % 2) != 0) continue;
                int cv2 = sm / 2;
                if (cv2 < -2 || cv2 > 2) continue;
                acc += bk[j + 1][cv2 + 2];
            }
            bk[j][s] = acc > 4000000000000000000ULL ? 4000000000000000000ULL : (u64)acc;
        }
    }
    return bk[9][2];
}

static u32 t9_slice_sample(u32 Q5, u32 Q5p, u32 Q6, u32 Q6p, u32 Q7, u32 Q7p,
                           const u64 bk[33][5], u64 &rng) {
    int cv = 0;
    u32 Q8 = 0u;
    for (int j = 9; j < 32; j++) {
        int da = bit32(Q5p, j) - bit32(Q5, j);
        long double cw[2] = {0.0L, 0.0L};
        int cv2_of[2] = {0, 0};
        for (int q8b = 0; q8b < 2; q8b++) {
            int f = q8b ? bit32(Q7, j) : bit32(Q6, j);
            int fp = q8b ? bit32(Q7p, j) : bit32(Q6p, j);
            int sm = cv + da + (fp - f);
            if ((sm % 2) != 0) continue;
            int cv2 = sm / 2;
            if (cv2 < -2 || cv2 > 2) continue;
            cv2_of[q8b] = cv2;
            cw[q8b] = (long double)bk[j + 1][cv2 + 2];
        }
        int pick = pick_weighted_ld(cw, 2, rng);
        if (pick < 0) return 0u;
        Q8 |= (u32)pick << j;
        cv = cv2_of[pick];
    }
    return Q8;
}

static int extract_with_q8(const u32 H1[4], const u32 H2[4], const u32 M_pre[4], int sign,
                           const u32 Qv[8], u32 Q6p_v, u32 Q8_v, int min_t8, bool require_fix27,
                           u32 M_out[11], u32 *dq7_out, int *t8_out, int *q8valid_out) {
    if (sign > 0 && ((Q8_v - Qv[7]) & 0xFFFFFE00u) == 0u) return 0;
    if (sign < 0 && ((Q8_v - Qv[7]) & 0xFFFFFE00u) == 0xFFFFFE00u) return 0;

    u32 dQ6 = Q6p_v - Qv[6];
    u32 Q9_v = (sign > 0) ? ((~dQ6) & 0x7FFFFE00u) : ((dQ6 - 0x200u) & 0x7FFFFE00u);
    u32 Q10_v = 0x7FFFFFFFu;

    for (int i = 0; i < 4; i++) M_out[i] = M_pre[i];
    for (int t = 4; t < 8; t++) {
        M_out[t] = rotr32(Qv[t] - Qv[t - 1], H_MD5_S[t]) - Qv[t - 4]
                 - F_fn(Qv[t - 1], Qv[t - 2], Qv[t - 3]) - H_MD5_K[t];
    }
    M_out[8]  = rotr32(Q8_v  - Qv[7], H_MD5_S[8])  - Qv[4] - F_fn(Qv[7], Qv[6], Qv[5]) - H_MD5_K[8];
    M_out[9]  = rotr32(Q9_v  - Q8_v,  H_MD5_S[9])  - Qv[5] - F_fn(Q8_v,  Qv[7], Qv[6]) - H_MD5_K[9];
    M_out[10] = rotr32(Q10_v - Q9_v, H_MD5_S[10]) - Qv[6] - F_fn(Q9_v,  Q8_v,  Qv[7]) - H_MD5_K[10];

    return check_full11_and_q8(H1, H2, M_out, min_t8, require_fix27, dq7_out, t8_out, q8valid_out);
}

static int verify_and_extract(const u32 H1[4], const u32 H2[4], const u32 M_pre[4], int sign,
                              int proj9, const int Q_cnf[8][32], const int Q5p_cnf[32],
                              const int Q6p_cnf[32], const int Q8hi_cnf[23],
                              const int8_t *assign, u64 seed,
                              u32 M_out[11], u32 *dq7_out, int *t8_out, int min_t8, bool require_fix27,
                              int *q8valid_out) {
    u32 Qv[8];
    for (int i = 0; i < 8; i++) {
        u32 x = 0u;
        for (int b = 0; b < 32; b++) x |= (u32)lit_val(assign, Q_cnf[i][b]) << b;
        Qv[i] = x;
    }
    u32 Q5p_v = 0u, Q6p_v = 0u;
    for (int b = 0; b < 32; b++) Q5p_v |= (u32)lit_val(assign, Q5p_cnf[b]) << b;
    for (int b = 0; b < 32; b++) Q6p_v |= (u32)lit_val(assign, Q6p_cnf[b]) << b;

    if (!proj9) {
        u32 Q8_v = 0u;
        for (int i = 0; i < 23; i++) Q8_v |= (u32)lit_val(assign, Q8hi_cnf[i]) << (9 + i);
        if (extract_with_q8(H1, H2, M_pre, sign, Qv, Q6p_v, Q8_v, min_t8, require_fix27, M_out, dq7_out, t8_out, q8valid_out))
            return 1;
    }
    /* Native t=9 slice DP Q8 reconstruction (primary when proj9=1, rescue otherwise). */
    u32 Q7p_v = Qv[7] + ((sign > 0) ? 0x00000200u : 0xFFFFFE00u);
    u64 bk[33][5];
    if (t9_slice_dp(Qv[5], Q5p_v, Qv[6], Q6p_v, Qv[7], Q7p_v, bk) == 0ULL) return 0;
    u64 rng = seed ^ 0x517cc1b727220a95ULL;
    if (!rng) rng = 0x9e3779b97f4a7c15ULL;
    for (int s = 0; s < 64; s++) {
        u32 Q8_v = t9_slice_sample(Qv[5], Q5p_v, Qv[6], Q6p_v, Qv[7], Q7p_v, bk, rng);
        if (extract_with_q8(H1, H2, M_pre, sign, Qv, Q6p_v, Q8_v, min_t8, require_fix27, M_out, dq7_out, t8_out, q8valid_out))
            return 1;
    }
    return 0;
}

struct BridgeTermCtx {
    std::atomic<u64> *done_gen;
    u64 my_gen;
    double seed_deadline;
    u64 ticks;
    bool should_stop() {
        if (done_gen->load(std::memory_order_relaxed) >= my_gen) return true;
        if ((++ticks & 511ULL) == 0ULL && now_sec() >= seed_deadline) return true;
        return false;
    }
};

struct alignas(64) ActiveKissat {
    std::mutex mu;
    kissat *solver = nullptr;
    double seed_deadline = 0.0;
    u64 gen = 0;
};

struct DaemonState {
    int workers = 60;
    int kis_cnf_flags = 2039;
    int min_t8 = 9;
    int sign_only = 0;
    u32 d_lo_max = 8u;
    u32 d_hi_max = 0x400000u;
    u64 min_t45_cnt = 20000000ULL;
    double min_t2_prob = 0.0;
    u32 tail_extra_mask = 0u;
    int fix_q7lo = 1;
    int per_seed_ms = 600;
    int max_conflicts = 0;
    double default_timeout_s = 30.0;

    std::mutex mu;
    ActiveKissat active_kissat[64];
    std::condition_variable job_cv;
    std::condition_variable done_cv;
    bool quit = false;
    u64 job_gen = 0;
    std::atomic<u64> done_gen{0};
    int active_workers = 0;

    u32 cur_H1[4] = {}, cur_H2[4] = {};
    u64 cur_seed_base = 0;
    double cur_deadline = 0.0;
    u64 cur_min_t45 = 0;
    int cur_fix_q7lo = 1;
    int cur_per_seed_ms = 600;
    int cur_max_conflicts = 0;
    bool cur_tail_forced = false;
    u32 cur_force_ex_mask = 0u;

    bool got_win = false;
    u32 win_M[11] = {};
    u64 win_seed = 0;
    int win_sign = 1;
    int win_q8valid = 0;
    u64 win_t45 = 0;
    u32 win_dq7 = 0;
    int win_t8 = 0;
    double win_prep_ms = 0.0;
    std::atomic<int> unsats{0};
    std::atomic<int> restarts{0};
    std::atomic<u64> job_attempts{0};
};

static double kill_active_kissat(DaemonState *st, u64 gen_filter, bool check_deadline) {
    double tn = check_deadline ? now_sec() : 0.0;
    double earliest = 0.0;
    u64 dgen = st->done_gen.load(std::memory_order_acquire);
    int nw = st->workers;
    for (int i = 0; i < nw; i++) {
        std::lock_guard<std::mutex> slk(st->active_kissat[i].mu);
        kissat *s = st->active_kissat[i].solver;
        if (!s) continue;
        if (gen_filter != 0) {
            if (st->active_kissat[i].gen == gen_filter) kissat_terminate(s);
        } else if (dgen >= st->active_kissat[i].gen || (check_deadline && tn >= st->active_kissat[i].seed_deadline)) {
            kissat_terminate(s);
        } else if (check_deadline) {
            double dl = st->active_kissat[i].seed_deadline;
            if (earliest == 0.0 || dl < earliest) earliest = dl;
        }
    }
    return earliest;
}

static int solve_one_cnf_inproc(DaemonState *st, int wid, const CNFVec &cnf, int cfg,
                                u64 kseed, int max_conflicts, BridgeTermCtx &tctx,
                                std::vector<int8_t> &assign, kissat **defer_release_out) {
    if (now_sec() >= tctx.seed_deadline || tctx.done_gen->load(std::memory_order_relaxed) >= tctx.my_gen) {
        return 0;
    }
    int nv = cnf.nv;
    const std::vector<int> &L = cnf.lits;
    kissat *s = kissat_init();
    if (!s) return -1;
    kissat_set_option(s, "quiet", 1);
    kissat_set_configuration(s, "plain");
    kissat_set_option(s, "target", 2);

    /* 16-way reversed-variable Kissat sprint portfolio */
    static const int decs16[16] = {150,150,100,100, 100,100,150,150, 100,100,150,150, 100,100,100,100};
    static const int rint16[16] = { 64, 64,128,128,  64, 64, 64, 64, 128,128, 64, 64, 128,128, 64, 64};
    static const int redi16[16] = {200,200,250,250, 200,200,200,200, 250,250,200,200, 250,250,200,200};
    static const int shrk16[16] = {  0,  0,  0,  1,   0,  0,  0,  1,   0,  1,  0,  0,   0,  1,  0,  0};
    static const int phas16[16] = {  0,  1,  0,  1,   0,  1,  0,  1,   0,  1,  0,  1,   0,  1,  0,  1};
    static const int bump16[16] = {  1,  1,  1,  1,   1,  1,  1,  1,   1,  1,  1,  1,   1,  1,  0,  0};
    static const int t1_16[16]  = {  2,  2,  2,  2,   2,  2,  3,  3,   3,  3,  2,  2,   2,  2,  2,  2};
    static const int t2_16[16]  = {  6,  6,  6,  6,   6,  6,  8,  8,   8,  8,  6,  6,   6,  6,  6,  6};
    static const int rlo16[16]  = {500,500,500,500, 500,500,500,500, 500,500,700,700, 700,700,500,500};
    static const int rhi16[16]  = {900,900,900,900, 900,900,900,900, 900,900,950,950, 950,950,900,900};
    int c16 = cfg & 15;
    kissat_set_option(s, "warmup", 0);
    kissat_set_option(s, "lucky", 0);
    kissat_set_option(s, "bumpreasons", bump16[c16]);
    kissat_set_option(s, "jumpreasons", 1);
    kissat_set_option(s, "restartreusetrail", 1);
    kissat_set_option(s, "phase", phas16[c16]);
    kissat_set_option(s, "shrink", shrk16[c16]);
    kissat_set_option(s, "decay", decs16[c16]);
    kissat_set_option(s, "reluctantint", rint16[c16]);
    kissat_set_option(s, "reduceinit", redi16[c16]);
    kissat_set_option(s, "reduceint", redi16[c16]);
    kissat_set_option(s, "tier1", t1_16[c16]);
    kissat_set_option(s, "tier2", t2_16[c16]);
    kissat_set_option(s, "reducelow", rlo16[c16]);
    kissat_set_option(s, "reducehigh", rhi16[c16]);
    kissat_set_option(s, "seed", (int)((kseed % 2147483646ULL) + 1ULL));
    if (max_conflicts > 0) kissat_set_conflict_limit(s, (unsigned)max_conflicts);
    kissat_reserve(s, nv);

    for (size_t i = 0; i < L.size(); i++) {
        if ((i & 511ULL) == 0ULL && tctx.should_stop()) {
            kissat_release(s);
            return 0;
        }
        int lit = L[i];
        if (lit == 0) kissat_add(s, 0);
        else {
            int v = lit > 0 ? lit : -lit;
            int rv = nv + 1 - v;
            kissat_add(s, lit > 0 ? rv : -rv);
        }
    }

    int rc = 0;
    bool registered = false;
    {
        std::lock_guard<std::mutex> slk(st->active_kissat[wid].mu);
        if (tctx.done_gen->load(std::memory_order_acquire) < tctx.my_gen && now_sec() < tctx.seed_deadline) {
            st->active_kissat[wid].solver = s;
            st->active_kissat[wid].seed_deadline = tctx.seed_deadline;
            st->active_kissat[wid].gen = tctx.my_gen;
            registered = true;
        }
    }
    if (registered) {
        rc = kissat_solve(s);
        if (rc == 10 && tctx.done_gen->load(std::memory_order_relaxed) < tctx.my_gen) {
            assign.assign((size_t)(nv + 1), 0);
            for (int v = 1; v <= nv; v++) assign[v] = (kissat_value(s, nv + 1 - v) > 0) ? 1 : 0;
        }
        std::lock_guard<std::mutex> slk(st->active_kissat[wid].mu);
        st->active_kissat[wid].solver = nullptr;
    }
    if (defer_release_out && tctx.done_gen->load(std::memory_order_relaxed) >= tctx.my_gen) {
        *defer_release_out = s;
    } else {
        kissat_release(s);
    }
    return rc;
}

static void worker_thread_fn(DaemonState *st, int wid) {
    CNFVec cnf;
    cnf.lits.reserve(65536);
    std::vector<int8_t> assign;
    assign.reserve(4096);
    kissat *pending_release = nullptr;
    u64 seen_gen = 0;

    for (;;) {
        if (pending_release) { kissat_release(pending_release); pending_release = nullptr; }
        u64 my_gen;
        u32 H1[4], H2[4];
        u64 seed_base, min_t45;
        double deadline;
        int fix_q7lo, per_seed_ms, max_conflicts;
        bool tail_forced;
        u32 force_ex_mask;
        {
            std::unique_lock<std::mutex> lk(st->mu);
            st->job_cv.wait(lk, [&] { return st->quit || st->job_gen > seen_gen; });
            if (st->quit && st->job_gen <= seen_gen) {
                if (pending_release) { kissat_release(pending_release); pending_release = nullptr; }
                return;
            }
            my_gen = st->job_gen;
            seen_gen = my_gen;
            memcpy(H1, st->cur_H1, sizeof(H1));
            memcpy(H2, st->cur_H2, sizeof(H2));
            seed_base = st->cur_seed_base;
            deadline = st->cur_deadline;
            min_t45 = st->cur_min_t45;
            fix_q7lo = st->cur_fix_q7lo;
            per_seed_ms = st->cur_per_seed_ms;
            max_conflicts = st->cur_max_conflicts;
            tail_forced = st->cur_tail_forced;
            force_ex_mask = st->cur_force_ex_mask;
        }

        int cfg = wid & 15;
        int cnf_flags = st->kis_cnf_flags;
        int proj9 = (cnf_flags >> 2) & 1;

        u64 k = 0;
        while (st->done_gen.load(std::memory_order_relaxed) < my_gen) {
            if (now_sec() >= deadline) break;
            u64 idx = (u64)wid + k * (u64)st->workers;
            k++;
            int pref_sign = ((idx & 1ULL) == 0ULL) ? +1 : -1;

            double tp0 = now_sec();
            u32 M_pre[4], S1[4], S2[4], dQ4 = 0u, D = 0u;
            int sign = pref_sign;
            u64 t45_cnt = 0ULL;
            int prep_ok = make_q0_q3_filtered_fast(H1, H2, seed_base + idx,
                                                   st->sign_only, pref_sign,
                                                   st->d_lo_max, st->d_hi_max, min_t45, st->min_t2_prob,
                                                   M_pre, S1, S2, &sign, &dQ4, &D, &t45_cnt,
                                                   400000, &st->done_gen, my_gen);
            if (!prep_ok || st->done_gen.load(std::memory_order_relaxed) >= my_gen) continue;

            int Q_cnf[8][32], Q5p_cnf[32], Q6p_cnf[32], Q8hi_cnf[23];
            build_bridge_cnf_vec(cnf, S1, S2, sign, dQ4, D, fix_q7lo, cnf_flags, force_ex_mask,
                                 Q_cnf, Q5p_cnf, Q6p_cnf, Q8hi_cnf);
            double prep_ms = (now_sec() - tp0) * 1e3;
            if (st->done_gen.load(std::memory_order_relaxed) >= my_gen) break;

            BridgeTermCtx tctx{&st->done_gen, my_gen, std::min(deadline, now_sec() + (double)per_seed_ms * 1e-3), 0};
            st->job_attempts.fetch_add(1ULL, std::memory_order_relaxed);
            if (pending_release) { kissat_release(pending_release); pending_release = nullptr; }
            int rc = solve_one_cnf_inproc(st, wid, cnf, cfg, seed_base + idx + 1ULL, max_conflicts, tctx, assign, &pending_release);
            if (st->done_gen.load(std::memory_order_relaxed) >= my_gen) break;

            if (rc == 10) {
                u32 M_out[11], dq7 = 0u;
                int t8 = 0, q8v = 0;
                if (verify_and_extract(H1, H2, M_pre, sign, proj9, Q_cnf, Q5p_cnf, Q6p_cnf, Q8hi_cnf,
                                       assign.data(), seed_base + idx, M_out, &dq7, &t8, st->min_t8, tail_forced,
                                       &q8v)) {
                    bool won = false;
                    {
                        std::lock_guard<std::mutex> lk(st->mu);
                        if (!st->got_win) {
                            st->got_win = true; won = true;
                            memcpy(st->win_M, M_out, sizeof(M_out));
                            st->win_seed = seed_base + idx;
                            st->win_sign = sign;
                            st->win_q8valid = q8v;
                            st->win_t45 = t45_cnt;
                            st->win_dq7 = dq7;
                            st->win_t8 = t8;
                            st->win_prep_ms = prep_ms;
                            st->done_gen.store(my_gen, std::memory_order_release);
                        }
                    }
                    if (won) kill_active_kissat(st, my_gen, false);
                    break;
                }
                st->unsats.fetch_add(1, std::memory_order_relaxed);
            } else if (rc == 20) {
                st->unsats.fetch_add(1, std::memory_order_relaxed);
            } else {
                st->restarts.fetch_add(1, std::memory_order_relaxed);
            }
        }

        {
            std::lock_guard<std::mutex> lk(st->mu);
            st->active_workers--;
            if (st->active_workers == 0) st->done_cv.notify_one();
        }
    }
}

static void run_job(DaemonState &st, const u32 H1[4], const u32 H2[4], u64 seed_base,
                    double timeout_s, bool is_fallback, bool tail_forced) {
    double t0 = now_sec();
    {
        std::lock_guard<std::mutex> lk(st.mu);
        memcpy(st.cur_H1, H1, sizeof(st.cur_H1));
        memcpy(st.cur_H2, H2, sizeof(st.cur_H2));
        st.cur_seed_base = seed_base;
        st.cur_deadline = t0 + timeout_s;
        st.cur_tail_forced = tail_forced;
        st.cur_force_ex_mask = tail_forced ? ((1u << 18) | st.tail_extra_mask) : 0u;
        st.cur_min_t45 = is_fallback ? 0ULL : st.min_t45_cnt;
        st.cur_fix_q7lo = is_fallback ? 0 : st.fix_q7lo;
        st.cur_per_seed_ms = is_fallback ? 2000 : ((tail_forced && st.per_seed_ms < 800) ? 800 : st.per_seed_ms);
        st.cur_max_conflicts = is_fallback ? 0 : st.max_conflicts;
        st.got_win = false;
        st.win_q8valid = 0;
        st.unsats.store(0, std::memory_order_relaxed);
        st.restarts.store(0, std::memory_order_relaxed);
        st.job_attempts.store(0, std::memory_order_relaxed);
        st.active_workers = st.workers;
        st.job_gen++;
    }
    st.job_cv.notify_all();
    for (;;) {
        double earliest = kill_active_kissat(&st, 0, true);
        double tn = now_sec();
        double wait_s = (earliest > 0.0)
            ? std::max(0.001, earliest - tn)
            : std::min(0.050, std::max(0.002, std::min((double)st.cur_per_seed_ms * 0.0005, st.cur_deadline - tn)));
        bool still_active = false;
        {
            std::unique_lock<std::mutex> lk(st.mu);
            auto wait_us = std::chrono::microseconds((long long)(wait_s * 1e6));
            st.done_cv.wait_for(lk, wait_us, [&] { return st.active_workers == 0; });
            still_active = (st.active_workers > 0);
        }
        if (!still_active) break;
    }
    double total_dt = now_sec() - t0;
    unsigned long long att = (unsigned long long)st.job_attempts.load();
    if (!st.got_win) {
        printf("BRIDGE_JSON {\"ok\":false,\"tail_forced\":%s,\"dt_s\":%.4f,\"attempts\":%llu,\"unsats\":%d,\"restarts\":%d}\n",
               tail_forced ? "true" : "false", total_dt, att, st.unsats.load(), st.restarts.load());
        fflush(stdout);
        return;
    }
    printf("BRIDGE_JSON {\"ok\":true,\"tail_forced\":%s,\"M\":[", tail_forced ? "true" : "false");
    for (int i = 0; i < 11; i++) printf("%s\"%08x\"", i ? "," : "", st.win_M[i]);
    printf("],\"dt_s\":%.4f,\"unsats\":%d,\"restarts\":%d,\"solver\":\"kissat\",\"seed\":%llu,\"sign\":%d,\"t45\":%llu,\"t8\":%d,\"dq7\":\"%08x\",\"prep_ms\":%.3f,\"attempts\":%llu,\"q8_valid_bits\":%d}\n",
           total_dt, st.unsats.load(), st.restarts.load(),
           (unsigned long long)st.win_seed, st.win_sign,
           (unsigned long long)st.win_t45, st.win_t8, st.win_dq7, st.win_prep_ms,
           att, st.win_q8valid);
    fflush(stdout);
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    DaemonState st;
    int daemon = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--daemon")) daemon = 1;
        else if ((!strcmp(argv[i], "--workers") || !strcmp(argv[i], "--threads")) && i + 1 < argc) st.workers = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 2; }
    }
    if (!daemon) {
        fprintf(stderr, "Usage: %s --daemon [--workers N]\n", argv[0]);
        return 2;
    }
    if (st.workers < 1) st.workers = 1;
    if (st.workers > 64) st.workers = 64;

    std::vector<std::thread> pool;
    pool.reserve((size_t)st.workers);
    for (int w = 0; w < st.workers; w++) pool.emplace_back(worker_thread_fn, &st, w);

    printf("DAEMON_READY workers=%d solver=kissat\n", st.workers);
    fflush(stdout);
    char line[1024];
    while (fgets(line, sizeof(line), stdin)) {
        char cmd[32];
        u32 h1[4], h2[4];
        unsigned long long sb = 0;
        double tout = st.default_timeout_s;
        int nf = sscanf(line, "%31s %x %x %x %x %x %x %x %x %llu %lf",
                        cmd, &h1[0], &h1[1], &h1[2], &h1[3],
                        &h2[0], &h2[1], &h2[2], &h2[3], &sb, &tout);
        if (nf < 1) continue;
        if (!strcmp(cmd, "QUIT")) break;
        if ((!strcmp(cmd, "SOLVE") || !strcmp(cmd, "SOLVE_TAIL") || !strcmp(cmd, "FALLBACK")) && nf >= 10) {
            run_job(st, h1, h2, (u64)sb, tout > 0.0 ? tout : st.default_timeout_s,
                    !strcmp(cmd, "FALLBACK"), !strcmp(cmd, "SOLVE_TAIL"));
        } else {
            printf("BRIDGE_JSON {\"ok\":false,\"err\":\"bad_cmd\"}\n");
            fflush(stdout);
        }
    }

    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.quit = true;
    }
    st.job_cv.notify_all();
    for (auto &t : pool) t.join();
    return 0;
}
