/* SHA-0 Round-1 path solver (CNF simplifier + Kissat wrapper). */
#ifndef SHA0_DVSTAR_R1_SAT_H
#define SHA0_DVSTAR_R1_SAT_H

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <unistd.h>
#include <vector>

extern "C" {
#include "kissat.h"
}

#include "ref_paths.h"

#define SHA0_MAX_T1 3
#define SHA0_MAX_KISSAT_REG 128

#define SHA0_DW80 DVSTAR_DW80_HOST

/* Carry-chain-free safe bit positions for AP1 (avoids bits {1,6,31} in {j,jp5,jm2}
 * and avoids the t=1..11 carry chain in A[5]/A[6] bits 15..24). */
static const int SHA0_SAFE_AP1_JS[5] = { 0, 27, 30, 29, 2 };

typedef struct {
    int ref_idx;
    int t0;
    int n_t1;
    int t1_resume;
    int ap1_j[SHA0_MAX_T1];
    uint32_t t1_dm80[SHA0_MAX_T1][80];
    uint32_t t1_sub_T[80][1 << SHA0_MAX_T1];
} sha0_r1_stats_t;

static inline double sha0_dvstar_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint32_t scnf_rol32(uint32_t x, int s) {
    return (x << s) | (x >> (32 - s));
}

static inline void sha0_dvstar_expand_u32(const uint32_t m16[16], uint32_t w[80]) {
    for (int i = 0; i < 16; i++) w[i] = m16[i];
    for (int i = 16; i < 80; i++) w[i] = w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16];
}

static inline void sha0_dvstar_ap1_dm80(int j, uint32_t out[80]) {
    uint8_t s0[80] = {0}, s1[80] = {0}, s2[80] = {0};
    s0[6] = 1;
    s1[7] = 1;
    s2[11] = 1;
    for (int t = 16; t < 80; t++) {
        s0[t] = s0[t - 3] ^ s0[t - 8] ^ s0[t - 14] ^ s0[t - 16];
        s1[t] = s1[t - 3] ^ s1[t - 8] ^ s1[t - 14] ^ s1[t - 16];
        s2[t] = s2[t - 3] ^ s2[t - 8] ^ s2[t - 14] ^ s2[t - 16];
    }
    int jj = j & 31, jp5 = (j + 5) & 31, jm2 = (j - 2) & 31;
    for (int t = 0; t < 80; t++) {
        out[t] = ((uint32_t)s0[t] << jj)
               | ((uint32_t)s1[t] << jp5)
               | ((uint32_t)s2[t] << jm2);
    }
}

static inline void sha0_dvstar_fill_sub_tables(sha0_r1_stats_t *st) {
    memset(st->t1_sub_T, 0, sizeof(st->t1_sub_T));
    int nt1 = (st->n_t1 > SHA0_MAX_T1) ? SHA0_MAX_T1 : st->n_t1;
    int nsub1 = 1 << (nt1 > 0 ? nt1 : 0);
    for (int m = 0; m < nsub1; m++) {
        for (int t = 0; t < 80; t++) {
            uint32_t acc = 0;
            for (int b = 0; b < nt1; b++) if ((m >> b) & 1) acc ^= st->t1_dm80[b][t];
            st->t1_sub_T[t][m] = acc;
        }
    }
}

static int sha0_dvstar_check_cj_maj(const uint32_t m16[16]) {
    static const uint8_t X_ST[80] = {
        1,1,1,1,1, 0,1,0,1,1, 0,1,1,1,0, 0,0,1,0,0,
        0,1,0,1,0, 1,0,0,0,0, 0,0,0,0,0, 1,0,0,1,0,
        0,0,0,1,0, 0,0,0,0,1, 0,0,0,0,1, 0,0,1,0,1,
        1,0,0,0,0, 0,0,1,0,0, 0,1,0,0,0, 0,1,0,0,0
    };
    uint32_t w[80];
    sha0_dvstar_expand_u32(m16, w);
    for (int t = 17; t < 79; t++) {
        int xm2 = (t >= 2) ? X_ST[t - 2] : 0;
        if (X_ST[t] == 1 && xm2 == 0) {
            if ((((w[t] >> 1) ^ (w[t + 1] >> 6)) & 1u) != 1u) return 0;
        }
        if (X_ST[t] == 1 && t + 2 >= 40 && t + 2 <= 59 && X_ST[t + 2] == 0 && xm2 == 0) {
            if ((((w[t] >> 1) ^ (w[t + 2] >> 1)) & 1u) != 1u) return 0;
        }
    }
    if ((((w[57] >> 1) ^ (w[60] >> 6)) & 1u) != 1u) return 0;
    if ((((w[12] >> 1) ^ (w[13] >> 6)) & 1u) != 1u) return 0;
    return 1;
}

/* Independent full dual SHA-0 Round-1 trace verification (steps 0..16 -> A[1..17]). */
static int sha0_dvstar_verify_r1_trace(const uint32_t cv[5], const uint32_t cvp[5],
                                       const uint32_t words[16], const dvstar_ref_t *ref,
                                       int t0, int w9_marker, int check_exact_ref_pm) {
    if (w9_marker && (words[9] & 0x00ffff80u) != 0x00fffe80u) return 0;
    if (!sha0_dvstar_check_cj_maj(words)) return 0;

    uint32_t mp[16], w0[80], w1[80];
    for (int i = 0; i < 16; i++) mp[i] = words[i] ^ SHA0_DW80[i];
    sha0_dvstar_expand_u32(words, w0);
    sha0_dvstar_expand_u32(mp, w1);

    uint32_t a[24], ap[24];
    const int OFF = 4;
    a[4] = cv[0];  a[3] = cv[1];  a[2] = scnf_rol32(cv[2], 2);  a[1] = scnf_rol32(cv[3], 2);  a[0] = scnf_rol32(cv[4], 2);
    ap[4] = cvp[0]; ap[3] = cvp[1]; ap[2] = scnf_rol32(cvp[2], 2); ap[1] = scnf_rol32(cvp[3], 2); ap[0] = scnf_rol32(cvp[4], 2);
    for (int t = 1; t <= 17; t++) {
        uint32_t b = a[t - 2 + OFF], c = scnf_rol32(a[t - 3 + OFF], 30), d = scnf_rol32(a[t - 4 + OFF], 30);
        uint32_t bp = ap[t - 2 + OFF], cp = scnf_rol32(ap[t - 3 + OFF], 30), dp = scnf_rol32(ap[t - 4 + OFF], 30);
        uint32_t f0 = (b & c) | (~b & d);
        uint32_t f1 = (bp & cp) | (~bp & dp);
        a[t + OFF] = scnf_rol32(a[t - 1 + OFF], 5) + f0 + scnf_rol32(a[t - 5 + OFF], 30) + w0[t - 1] + 0x5a827999u;
        ap[t + OFF] = scnf_rol32(ap[t - 1 + OFF], 5) + f1 + scnf_rol32(ap[t - 5 + OFF], 30) + w1[t - 1] + 0x5a827999u;
    }
    if ((a[16 + OFF] >> 31) != 0u) return 0;
    static const uint32_t WANT_DA_12_17[6] = { 0u, 2u, 2u, 0u, 0u, 0u };
    for (int t = 12; t <= 17; t++) {
        if ((a[t + OFF] ^ ap[t + OFF]) != WANT_DA_12_17[t - 12]) return 0;
    }
    if (check_exact_ref_pm && ref) {
        for (int t = t0; t <= 16; t++) {
            uint32_t pv = ref->ref_ap[t] & ~ref->ref_a[t];
            uint32_t mv = ref->ref_a[t] & ~ref->ref_ap[t];
            uint32_t got_p = ap[t + OFF] & ~a[t + OFF];
            uint32_t got_m = a[t + OFF] & ~ap[t + OFF];
            if (got_p != pv || got_m != mv) return 0;
        }
    }
    return 1;
}


/* ---- Compact dynamic CNF builder (+v / -v signed 1-based literals, T = 1) ---- */
typedef struct {
    int32_t nv;
    int32_t *lits;
    int32_t lits_n, lits_cap;
    int32_t *offs;
    uint16_t *lens;
    int32_t ncls, cls_cap;
} sha0_cnf_t;

static inline void scnf_init(sha0_cnf_t *C) {
    memset(C, 0, sizeof(*C));
    C->nv = 1; /* var 1 is constant TRUE (+1) */
}

static inline void scnf_free(sha0_cnf_t *C) {
    free(C->lits); free(C->offs); free(C->lens);
}

static inline int32_t scnf_new(sha0_cnf_t *C) { return ++C->nv; }

static inline void scnf_add(sha0_cnf_t *C, const int32_t *cl, int len) {
    if (C->lits_n + len > C->lits_cap) {
        C->lits_cap = C->lits_cap ? C->lits_cap * 2 : (1 << 18);
        while (C->lits_cap < C->lits_n + len) C->lits_cap *= 2;
        C->lits = (int32_t *)realloc(C->lits, (size_t)C->lits_cap * sizeof(int32_t));
    }
    if (C->ncls == C->cls_cap) {
        C->cls_cap = C->cls_cap ? C->cls_cap * 2 : 65536;
        C->offs = (int32_t *)realloc(C->offs, (size_t)C->cls_cap * sizeof(int32_t));
        C->lens = (uint16_t *)realloc(C->lens, (size_t)C->cls_cap * sizeof(uint16_t));
    }
    C->offs[C->ncls] = C->lits_n;
    C->lens[C->ncls] = (uint16_t)len;
    memcpy(C->lits + C->lits_n, cl, (size_t)len * sizeof(int32_t));
    C->lits_n += len;
    C->ncls++;
}

static inline void scnf_add1(sha0_cnf_t *C, int32_t a) { scnf_add(C, &a, 1); }
static inline void scnf_add2(sha0_cnf_t *C, int32_t a, int32_t b) { int32_t t[2] = {a, b}; scnf_add(C, t, 2); }
static inline void scnf_add3(sha0_cnf_t *C, int32_t a, int32_t b, int32_t c) { int32_t t[3] = {a, b, c}; scnf_add(C, t, 3); }
static inline int scnf_const(int32_t x) { return x == 1 || x == -1; }

static inline int32_t scnf_xor2(sha0_cnf_t *C, int32_t x, int32_t y) {
    if (x == -1) return y;
    if (x == 1) return -y;
    if (y == -1) return x;
    if (y == 1) return -x;
    if (x == y) return -1;
    if (x == -y) return 1;
    int32_t z = scnf_new(C);
    scnf_add3(C, -x, -y, -z);
    scnf_add3(C, -x, y, z);
    scnf_add3(C, x, -y, z);
    scnf_add3(C, x, y, -z);
    return z;
}

static inline int32_t scnf_and2(sha0_cnf_t *C, int32_t x, int32_t y) {
    if (x == -1 || y == -1) return -1;
    if (x == 1) return y;
    if (y == 1) return x;
    if (x == y) return x;
    if (x == -y) return -1;
    int32_t z = scnf_new(C);
    scnf_add2(C, -z, x);
    scnf_add2(C, -z, y);
    scnf_add3(C, z, -x, -y);
    return z;
}

static inline int32_t scnf_or2(sha0_cnf_t *C, int32_t x, int32_t y) { return -scnf_and2(C, -x, -y); }

static inline int32_t scnf_mux(sha0_cnf_t *C, int32_t s, int32_t x, int32_t y) {
    if (scnf_const(s)) return (s == 1) ? x : y;
    if (x == y) return x;
    if (x == -y) return scnf_xor2(C, -s, x);
    int32_t z = scnf_new(C);
    scnf_add3(C, -s, -x, z);
    scnf_add3(C, -s, x, -z);
    scnf_add3(C, s, -y, z);
    scnf_add3(C, s, y, -z);
    return z;
}

static inline int32_t scnf_maj(sha0_cnf_t *C, int32_t x, int32_t y, int32_t z) {
    if (scnf_const(x)) return (x == 1) ? scnf_or2(C, y, z) : scnf_and2(C, y, z);
    if (scnf_const(y)) return (y == 1) ? scnf_or2(C, x, z) : scnf_and2(C, x, z);
    if (scnf_const(z)) return (z == 1) ? scnf_or2(C, x, y) : scnf_and2(C, x, y);
    int32_t o = scnf_new(C);
    scnf_add3(C, -x, -y, o);
    scnf_add3(C, -x, -z, o);
    scnf_add3(C, -y, -z, o);
    scnf_add3(C, x, y, -o);
    scnf_add3(C, x, z, -o);
    scnf_add3(C, y, z, -o);
    return o;
}

static inline void scnf_equal(sha0_cnf_t *C, int32_t x, int32_t y) {
    if (x == y) return;
    if (x == -y) { scnf_add1(C, -1); return; }
    if (x == 1) { scnf_add1(C, y); return; }
    if (x == -1) { scnf_add1(C, -y); return; }
    if (y == 1) { scnf_add1(C, x); return; }
    if (y == -1) { scnf_add1(C, -x); return; }
    scnf_add2(C, -x, y);
    scnf_add2(C, x, -y);
}

static inline void scnf_gated_unit(sha0_cnf_t *C, int32_t sel, int32_t lit) {
    if (lit == 1) return;
    if (lit == -1) { scnf_add1(C, -sel); return; }
    scnf_add2(C, -sel, lit);
}

static inline void scnf_gated_equal(sha0_cnf_t *C, int32_t sel, int32_t x, int32_t y) {
    if (x == y) return;
    if (x == -y) { scnf_add1(C, -sel); return; }
    if (x == 1) { scnf_gated_unit(C, sel, y); return; }
    if (x == -1) { scnf_gated_unit(C, sel, -y); return; }
    if (y == 1) { scnf_gated_unit(C, sel, x); return; }
    if (y == -1) { scnf_gated_unit(C, sel, -x); return; }
    scnf_add3(C, -sel, -x, y);
    scnf_add3(C, -sel, x, -y);
}

static inline void scnf_cword(uint32_t v, int32_t out[32]) {
    for (int i = 0; i < 32; i++) out[i] = ((v >> i) & 1U) ? 1 : -1;
}

static inline void scnf_word(sha0_cnf_t *C, int32_t out[32]) {
    for (int i = 0; i < 32; i++) out[i] = scnf_new(C);
}

static inline void scnf_wrol(const int32_t in[32], int s, int32_t out[32]) {
    for (int i = 0; i < 32; i++) out[i] = in[(i - s + 32) & 31];
}

static inline void scnf_add_n(sha0_cnf_t *C, const int32_t *x, const int32_t *y, int n, int32_t *out) {
    int32_t c = -1;
    for (int i = 0; i < n; i++) {
        int32_t s = scnf_xor2(C, scnf_xor2(C, x[i], y[i]), c);
        if (i + 1 < n) c = scnf_maj(C, x[i], y[i], c);
        out[i] = s;
    }
}

static inline void scnf_direct_if_pm(sha0_cnf_t *C, int32_t b, int db, int32_t c, int dc, int32_t d, int dd,
                                        int need_f, int32_t *F_out, int32_t *FP_out, int32_t *FM_out) {
    if (db == 0 && dc == 0 && dd == 0) {
        *FP_out = -1; *FM_out = -1;
        if (need_f) *F_out = scnf_mux(C, b, c, d);
        return;
    }
    if (need_f) *F_out = scnf_mux(C, b, c, d);
    int32_t FP = scnf_new(C), FM = scnf_new(C);
    *FP_out = FP; *FM_out = FM;
    scnf_add2(C, -FP, -FM);
    for (int vb = 0; vb < 2; vb++) {
        if (scnf_const(b) && ((b == 1) ? 1 : 0) != vb) continue;
        for (int vc = 0; vc < 2; vc++) {
            if (scnf_const(c) && ((c == 1) ? 1 : 0) != vc) continue;
            for (int vd = 0; vd < 2; vd++) {
                if (scnf_const(d) && ((d == 1) ? 1 : 0) != vd) continue;
                int f1 = (vb & vc) | ((vb ^ 1) & vd);
                int f2 = ((vb ^ db) & (vc ^ dc)) | (((vb ^ db) ^ 1) & (vd ^ dd));
                int diff = f2 - f1;
                int32_t lits[4]; int n = 0;
                if (!scnf_const(b)) lits[n++] = vb ? -b : b;
                if (!scnf_const(c)) lits[n++] = vc ? -c : c;
                if (!scnf_const(d)) lits[n++] = vd ? -d : d;
                lits[n] = (diff == 1) ? FP : -FP;  scnf_add(C, lits, n + 1);
                lits[n] = (diff == -1) ? FM : -FM; scnf_add(C, lits, n + 1);
            }
        }
    }
}

/* ---- Lightweight CNF simplifier (UF binary eq + UP) + Protected BVE ---- */
typedef struct { int32_t *d; int32_t n, cap; } scdcl_ivec_t;

typedef struct {
    int32_t off;
    uint16_t len;
    uint8_t del;
} scdcl_cl_t;

typedef struct {
    int32_t var;
    std::vector<int32_t> lits;
} scdcl_recon_t;

typedef struct {
    int nvars;
    int32_t *lit_arena;
    int32_t arena_n, arena_cap;
    scdcl_cl_t *cls;
    int32_t ncls, cls_cap;
    uint8_t *val, *elim;
    int32_t *trail;
    int32_t trail_n;
} scdcl_simp_t;

static inline uint8_t scdcl_lval_vec(const uint8_t *val, int32_t l) {
    uint8_t v = val[l >> 1];
    return (v == 2) ? 2 : (uint8_t)(v ^ (l & 1));
}

static inline void scdcl_ipush(scdcl_ivec_t *v, int32_t x) {
    if (v->n == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 8;
        v->d = (int32_t *)realloc(v->d, (size_t)v->cap * sizeof(int32_t));
    }
    v->d[v->n++] = x;
}

static void scdcl_simp_init(scdcl_simp_t *S, int nvars) {
    memset(S, 0, sizeof(*S));
    S->nvars = nvars;
    S->val = (uint8_t *)malloc((size_t)nvars + 1);
    memset(S->val, 2, (size_t)nvars + 1);
    S->elim = (uint8_t *)calloc((size_t)nvars + 1, 1);
    S->trail = (int32_t *)malloc((size_t)(nvars + 1) * sizeof(int32_t));
}

static void scdcl_simp_free(scdcl_simp_t *S) {
    free(S->lit_arena); free(S->cls);
    free(S->val); free(S->elim); free(S->trail);
    memset(S, 0, sizeof(*S));
}

static inline int32_t scdcl_simp_add_cl(scdcl_simp_t *S, const int32_t *lits, int len) {
    if (S->arena_n + len > S->arena_cap) {
        S->arena_cap = S->arena_cap ? S->arena_cap * 2 : (1 << 18);
        while (S->arena_cap < S->arena_n + len) S->arena_cap *= 2;
        S->lit_arena = (int32_t *)realloc(S->lit_arena, (size_t)S->arena_cap * sizeof(int32_t));
    }
    if (S->ncls == S->cls_cap) {
        S->cls_cap = S->cls_cap ? S->cls_cap * 2 : 65536;
        S->cls = (scdcl_cl_t *)realloc(S->cls, (size_t)S->cls_cap * sizeof(scdcl_cl_t));
    }
    int32_t cid = S->ncls++;
    S->cls[cid].off = S->arena_n;
    S->cls[cid].len = (uint16_t)len;
    S->cls[cid].del = 0;
    memcpy(S->lit_arena + S->arena_n, lits, (size_t)len * sizeof(int32_t));
    S->arena_n += len;
    return cid;
}

static inline int scdcl_simp_enq(scdcl_simp_t *S, int32_t lit) {
    uint8_t cur = scdcl_lval_vec(S->val, lit);
    if (cur == 0) return -1;
    if (cur == 1) return 0;
    S->val[lit >> 1] = (uint8_t)(!(lit & 1));
    S->trail[S->trail_n++] = lit;
    return 1;
}

static inline int32_t scdcl_uf_find(int32_t *parent, int32_t lit) {
    int sign = (lit < 0) ? -1 : 1;
    int32_t v = (lit < 0) ? -lit : lit;
    while (parent[v] != v) {
        int32_t p = parent[v];
        if (p < 0) { sign = -sign; v = -p; } else { v = p; }
    }
    return sign * v;
}

static int scdcl_load_simplified(const sha0_cnf_t *C, scdcl_simp_t *S,
                                 std::vector<int32_t> &out_parent,
                                 std::vector<int> &out_remap) {
    int32_t nv = C->nv;
    out_parent.resize((size_t)nv + 1);
    for (int32_t i = 0; i <= nv; i++) out_parent[i] = i;
    int32_t *parent = out_parent.data();

    int32_t *tmp_lits = (int32_t *)malloc((size_t)(C->lits_n > 0 ? C->lits_n : 1) * sizeof(int32_t));
    int32_t *tmp_offs = (int32_t *)malloc((size_t)(C->ncls > 0 ? C->ncls : 1) * sizeof(int32_t));
    uint16_t *tmp_lens = (uint16_t *)malloc((size_t)(C->ncls > 0 ? C->ncls : 1) * sizeof(uint16_t));
    int32_t ncur = C->ncls;
    if (C->lits_n > 0) memcpy(tmp_lits, C->lits, (size_t)C->lits_n * sizeof(int32_t));
    if (C->ncls > 0) {
        memcpy(tmp_offs, C->offs, (size_t)C->ncls * sizeof(int32_t));
        memcpy(tmp_lens, C->lens, (size_t)C->ncls * sizeof(uint16_t));
    }

    uint32_t bsz = 1u << 17;
    uint64_t *bkeys = (uint64_t *)malloc(bsz * sizeof(uint64_t));

    for (int changed = 1; changed; ) {
        changed = 0;
        memset(bkeys, 0, bsz * sizeof(uint64_t));
        int32_t w_ncls = 0, w_lits = 0;
        for (int32_t ci = 0; ci < ncur; ci++) {
            int len = tmp_lens[ci];
            const int32_t *cl = tmp_lits + tmp_offs[ci];
            int32_t nc[64];
            int nlen = 0, sat = 0;
            for (int k = 0; k < len; k++) {
                int32_t rx = scdcl_uf_find(parent, cl[k]);
                if (rx == 1) { sat = 1; break; }
                if (rx == -1) continue;
                int dup = 0;
                for (int z = 0; z < nlen; z++) {
                    if (nc[z] == -rx) { sat = 1; break; }
                    if (nc[z] == rx) { dup = 1; break; }
                }
                if (sat) break;
                if (!dup) nc[nlen++] = rx;
            }
            if (sat) continue;
            if (nlen == 0) {
                free(bkeys); free(tmp_lits); free(tmp_offs); free(tmp_lens);
                return -1;
            }
            if (nlen == 1) {
                int32_t x = nc[0];
                int32_t vx = (x < 0) ? -x : x;
                if (vx != 1) {
                    parent[vx] = (x > 0) ? 1 : -1;
                    changed = 1;
                }
                continue;
            }
            if (nlen == 2) {
                int32_t a = nc[0], b = nc[1];
                int32_t va = (a < 0) ? -a : a, vb = (b < 0) ? -b : b;
                if (va > vb) { int32_t t = a; a = b; b = t; }
                uint64_t key = ((uint64_t)((int64_t)a + (int64_t)nv + 1) << 24) | (uint64_t)((int64_t)b + (int64_t)nv + 1);
                uint64_t neg_key = ((uint64_t)((int64_t)(-a) + (int64_t)nv + 1) << 24) | (uint64_t)((int64_t)(-b) + (int64_t)nv + 1);
                uint32_t h = (uint32_t)(neg_key * 2654435761ULL) & (bsz - 1);
                int eq = 0;
                while (bkeys[h] != 0ULL) {
                    if (bkeys[h] == neg_key) { eq = 1; break; }
                    h = (h + 1) & (bsz - 1);
                }
                if (eq) {
                    int32_t ra = scdcl_uf_find(parent, a), rb = scdcl_uf_find(parent, -b);
                    int32_t vra = (ra < 0) ? -ra : ra, vrb = (rb < 0) ? -rb : rb;
                    if (vra != vrb) {
                        if (vra < vrb) parent[vrb] = (rb < 0) ? -ra : ra;
                        else parent[vra] = (ra < 0) ? -rb : rb;
                        changed = 1;
                    } else if (ra == -rb) {
                        free(bkeys); free(tmp_lits); free(tmp_offs); free(tmp_lens);
                        return -1;
                    }
                } else {
                    uint32_t h2 = (uint32_t)(key * 2654435761ULL) & (bsz - 1);
                    while (bkeys[h2] != 0ULL && bkeys[h2] != key) h2 = (h2 + 1) & (bsz - 1);
                    bkeys[h2] = key;
                }
            }
            tmp_offs[w_ncls] = w_lits;
            tmp_lens[w_ncls] = (uint16_t)nlen;
            memcpy(tmp_lits + w_lits, nc, (size_t)nlen * sizeof(int32_t));
            w_lits += nlen;
            w_ncls++;
        }
        ncur = w_ncls;
    }
    free(bkeys);

    out_remap.assign((size_t)nv + 1, -1);
    int n_act = 0;
    for (int32_t ci = 0; ci < ncur; ci++) {
        int len = tmp_lens[ci];
        const int32_t *cl = tmp_lits + tmp_offs[ci];
        for (int k = 0; k < len; k++) {
            int32_t vx = (cl[k] < 0) ? -cl[k] : cl[k];
            if (out_remap[vx] < 0) out_remap[vx] = n_act++;
        }
    }
    scdcl_simp_init(S, n_act > 0 ? n_act : 1);
    for (int32_t ci = 0; ci < ncur; ci++) {
        int len = tmp_lens[ci];
        const int32_t *cl = tmp_lits + tmp_offs[ci];
        int32_t cl2[64];
        for (int k = 0; k < len; k++) {
            int32_t x = cl[k];
            int32_t vx = (x < 0) ? -x : x;
            int rv = out_remap[vx];
            cl2[k] = (rv << 1) | (x < 0 ? 1 : 0);
        }
        scdcl_simp_add_cl(S, cl2, len);
    }
    free(tmp_lits); free(tmp_offs); free(tmp_lens);
    return n_act;
}

static int scdcl_bve(scdcl_simp_t *S, const uint8_t *no_elim,
                     std::vector<scdcl_recon_t> &out_rec) {
    out_rec.clear();
    scdcl_ivec_t *occ = (scdcl_ivec_t *)calloc((size_t)(2 * S->nvars), sizeof(scdcl_ivec_t));
    for (int i = 0; i < S->ncls; i++) {
        if (S->cls[i].del) continue;
        const int32_t *cl = S->lit_arena + S->cls[i].off;
        for (int k = 0; k < S->cls[i].len; k++) scdcl_ipush(&occ[cl[k]], i);
    }
    int total_elim = 0;
    int32_t res_buf[4096];
    int res_lens[256];

    for (int pass = 0; pass < 4; pass++) {
        int round_elim = 0;
        const int rev = ((pass & 1) == 0);
        for (int vi = 0; vi < S->nvars; vi++) {
            int v = rev ? (S->nvars - 1 - vi) : vi;
            if (S->elim[v] || S->val[v] != 2) continue;
            if (no_elim && no_elim[v]) continue;
            int32_t pl = v << 1, nl = pl | 1;
            int np = 0, nn = 0;
            for (int i = 0; i < occ[pl].n; i++) {
                int32_t cid = occ[pl].d[i];
                if (!S->cls[cid].del) occ[pl].d[np++] = cid;
            }
            occ[pl].n = np;
            for (int i = 0; i < occ[nl].n; i++) {
                int32_t cid = occ[nl].d[i];
                if (!S->cls[cid].del) occ[nl].d[nn++] = cid;
            }
            occ[nl].n = nn;
            if (np == 0 && nn == 0) continue;
            if (np > 12 || nn > 12 || np * nn > 64) continue;

            int nres = 0, r_tot = 0, abort_v = 0;
            for (int pi = 0; pi < np && !abort_v; pi++) {
                scdcl_cl_t *P = &S->cls[occ[pl].d[pi]];
                int32_t *plits = S->lit_arena + P->off;
                for (int ni = 0; ni < nn && !abort_v; ni++) {
                    scdcl_cl_t *N = &S->cls[occ[nl].d[ni]];
                    int32_t *nlits = S->lit_arena + N->off;
                    int rlen = 0, taut = 0, rstart = r_tot;
                    for (int k = 0; k < P->len; k++) {
                        int32_t x = plits[k];
                        if (x == pl || scdcl_lval_vec(S->val, x) == 0) continue;
                        if (scdcl_lval_vec(S->val, x) == 1) { taut = 1; break; }
                        res_buf[r_tot++] = x; rlen++;
                    }
                    if (!taut) {
                        for (int k = 0; k < N->len; k++) {
                            int32_t x = nlits[k];
                            if (x == nl || scdcl_lval_vec(S->val, x) == 0) continue;
                            if (scdcl_lval_vec(S->val, x) == 1) { taut = 1; break; }
                            int dup = 0;
                            for (int z = rstart; z < r_tot; z++) {
                                if (res_buf[z] == (x ^ 1)) { taut = 1; break; }
                                if (res_buf[z] == x) { dup = 1; break; }
                            }
                            if (taut) break;
                            if (!dup) { res_buf[r_tot++] = x; rlen++; }
                        }
                    }
                    if (taut) { r_tot = rstart; continue; }
                    if (rlen == 0) {
                        for (int l = 0; l < 2 * S->nvars; l++) free(occ[l].d);
                        free(occ);
                        return -1;
                    }
                    if (rlen > 14 || nres >= 250 || r_tot >= 3900) { abort_v = 1; break; }
                    res_lens[nres++] = rlen;
                }
            }
            if (abort_v || nres > np + nn) continue;

            scdcl_recon_t re;
            re.var = v;
            for (int pi = 0; pi < np; pi++) {
                scdcl_cl_t *P = &S->cls[occ[pl].d[pi]];
                int32_t *plits = S->lit_arena + P->off;
                for (int k = 0; k < P->len; k++) if (plits[k] != pl) re.lits.push_back(plits[k]);
                re.lits.push_back(-1);
                P->del = 1;
            }
            for (int ni = 0; ni < nn; ni++) S->cls[occ[nl].d[ni]].del = 1;
            out_rec.push_back(std::move(re));
            S->elim[v] = 1;
            round_elim++;
            total_elim++;
            int off = 0;
            for (int r = 0; r < nres; r++) {
                int len = res_lens[r];
                if (len == 1) {
                    if (scdcl_simp_enq(S, res_buf[off]) < 0) {
                        for (int l = 0; l < 2 * S->nvars; l++) free(occ[l].d);
                        free(occ);
                        return -1;
                    }
                } else {
                    int32_t ncid = scdcl_simp_add_cl(S, res_buf + off, len);
                    for (int k = 0; k < len; k++) scdcl_ipush(&occ[res_buf[off + k]], ncid);
                }
                off += len;
            }
        }
        if (round_elim == 0) break;
    }

    for (;;) {
        int need_more = 0;
        for (int i = 0; i < S->ncls; i++) {
            scdcl_cl_t *CL = &S->cls[i];
            if (CL->del) continue;
            int32_t *cl = S->lit_arena + CL->off;
            int sat = 0, w = 0;
            for (int k = 0; k < CL->len; k++) {
                uint8_t lv = scdcl_lval_vec(S->val, cl[k]);
                if (lv == 1) { sat = 1; break; }
                if (lv == 2) cl[w++] = cl[k];
            }
            if (sat) { CL->del = 1; continue; }
            CL->len = (uint16_t)w;
            if (w == 0) {
                for (int l = 0; l < 2 * S->nvars; l++) free(occ[l].d);
                free(occ);
                return -1;
            }
            if (w == 1) {
                if (scdcl_simp_enq(S, cl[0]) < 0) {
                    for (int l = 0; l < 2 * S->nvars; l++) free(occ[l].d);
                    free(occ);
                    return -1;
                }
                CL->del = 1;
                need_more = 1;
            }
        }
        if (!need_more) break;
    }

    for (int l = 0; l < 2 * S->nvars; l++) free(occ[l].d);
    free(occ);
    return total_elim;
}

static void sha0_dump_lits(const scdcl_simp_t *S, std::vector<int> &out) {
    size_t est = (size_t)S->trail_n * 2;
    for (int i = 0; i < S->ncls; i++) if (!S->cls[i].del) est += (size_t)S->cls[i].len + 1;
    out.clear();
    out.reserve(est);
    for (int i = 0; i < S->trail_n; i++) {
        int32_t l = S->trail[i];
        int v = (l >> 1) + 1;
        out.push_back((l & 1) ? -v : v);
        out.push_back(0);
    }
    for (int i = 0; i < S->ncls; i++) {
        const scdcl_cl_t *CL = &S->cls[i];
        if (CL->del) continue;
        const int32_t *cl = S->lit_arena + CL->off;
        for (int j = 0; j < CL->len; j++) {
            int v = (cl[j] >> 1) + 1;
            out.push_back((cl[j] & 1) ? -v : v);
        }
        out.push_back(0);
    }
}

/* ---- Boomerang compatibility helpers ---- */
static inline int sha0_ap1_ref_ok(const dvstar_ref_t *ref, int t0, int j) {
    int jj = j & 31, jp5 = (j + 5) & 31, jm2 = (j - 2) & 31, jp2 = (j + 2) & 31;
    if (jj == 1 || jj == 6 || jj == 31) return 0;
    if (jp5 == 1 || jp5 == 6 || jp5 == 31) return 0;
    if (jm2 == 1 || jm2 == 6 || jm2 == 31) return 0;
    if (6 >= t0 && ((ref->dx_reg[6] >> jp2) & 1u)) return 0;
    if (7 >= t0 && ((ref->dx_reg[7] >> jj) & 1u)) return 0;
    if (8 >= t0 && ((ref->dx_reg[8] >> jm2) & 1u)) return 0;
    if (9 >= t0 && ((ref->dx_reg[9] >> jm2) & 1u)) return 0;
    return 1;
}

/* ---- Shared (cv, cvp, t0, w9_marker, ref_mask, max_ap1) Skeleton ---- */
struct sha0_dvstar_skeleton_t {
    uint32_t cv[5];
    uint32_t cvp[5];
    int t0;
    int w9_marker;
    uint32_t ref_mask;
    int has_ap1;

    int valid;        /* 0 if UNSAT during simplification/BVE */
    int nvars;

    uint32_t union_dx[17];
    int32_t V_out[17][32];
    int32_t P_out[17][32];
    int32_t M_out[17][32];
    int32_t m1_lit[16];
    int32_t m6_lit[16];

    int n_cand_ap1;
    int cand_ap1_j[5];
    int32_t sel_ap1[5];

    std::vector<int32_t> parent;
    std::vector<int> remap;
    std::vector<uint8_t> bve_val; /* level-0 unit values after BVE (0/1/2) */
    std::vector<scdcl_recon_t> recon;
    std::vector<int> simp_lits;
    std::vector<int> bve_lits;
    int bve_ok;
};

static void sha0_map_cnf_lit(const sha0_dvstar_skeleton_t &sk, int32_t cnf_lit,
                             int &out_sat_lit, int &out_status) {
    /* out_status: 1 = already TRUE, -1 = UNSAT contradiction, 0 = needs assumption out_sat_lit */
    int32_t rx = scdcl_uf_find(const_cast<int32_t *>(sk.parent.data()), cnf_lit);
    if (rx == 1) { out_status = 1; out_sat_lit = 0; return; }
    if (rx == -1) { out_status = -1; out_sat_lit = 0; return; }
    int32_t vx = (rx < 0) ? -rx : rx;
    int rv = sk.remap[vx];
    if (rv < 0) {
        /* Unconstrained variable dropped from active clauses; satisfiable either way */
        out_status = 1;
        out_sat_lit = 0;
        return;
    }
    int want = (rx > 0) ? 1 : 0;
    if (sk.bve_ok && rv < (int)sk.bve_val.size() && sk.bve_val[rv] != 2) {
        out_status = ((int)sk.bve_val[rv] == want) ? 1 : -1;
        out_sat_lit = 0;
        return;
    }
    out_status = 0;
    out_sat_lit = want ? (rv + 1) : -(rv + 1);
}

static int sha0_build_ref_assumps(const sha0_dvstar_skeleton_t &sk, int ref_idx,
                                  int want_ap1,
                                  std::vector<int> &assumps,
                                  int out_ap1_j[SHA0_MAX_T1], int *out_n_t1) {
    const dvstar_ref_t *ref = &DVSTAR_REFS[ref_idx];
    assumps.clear();
    assumps.reserve(128);

    auto add_req = [&](int32_t cnf_lit) -> bool {
        int slit = 0, st = 0;
        sha0_map_cnf_lit(sk, cnf_lit, slit, st);
        if (st < 0) return false;
        if (st == 0) assumps.push_back(slit);
        return true;
    };

    /* 1. Signed path constraints for t >= t0 on union_dx bits */
    for (int t = sk.t0; t <= 16; t++) {
        uint32_t udx = sk.union_dx[t];
        if (!udx) continue;
        uint32_t pv = ref->ref_ap[t] & ~ref->ref_a[t];
        uint32_t mv = ref->ref_a[t] & ~ref->ref_ap[t];
        for (int i = 0; i < 32; i++) {
            if (!((udx >> i) & 1u)) continue;
            if ((pv >> i) & 1u) {
                if (!add_req(sk.P_out[t][i])) return 0;
                if (!add_req(-sk.V_out[t][i])) return 0;
            } else if ((mv >> i) & 1u) {
                if (!add_req(sk.M_out[t][i])) return 0;
                if (!add_req(sk.V_out[t][i])) return 0;
            } else {
                if (!add_req(-sk.P_out[t][i])) return 0;
                if (!add_req(-sk.M_out[t][i])) return 0;
            }
        }
    }

    /* 2. Message bit constraints mb1 / mb6 */
    for (int s = 0; s < 16; s++) {
        int b1 = (int)((ref->mb1 >> s) & 1u);
        int b6 = (int)((ref->mb6 >> s) & 1u);
        if (!add_req(b1 ? sk.m1_lit[s] : -sk.m1_lit[s])) return 0;
        if (!add_req(b6 ? sk.m6_lit[s] : -sk.m6_lit[s])) return 0;
    }

    /* 3. AP1 selector literals */
    int chosen_t1 = 0;
    int eff_want = (want_ap1 > SHA0_MAX_T1) ? SHA0_MAX_T1 : want_ap1;
    for (int b = 0; b < sk.n_cand_ap1; b++) {
        int j = sk.cand_ap1_j[b];
        if (chosen_t1 < eff_want && sha0_ap1_ref_ok(ref, sk.t0, j)) {
            if (!add_req(sk.sel_ap1[b])) return 0;
            if (out_ap1_j) out_ap1_j[chosen_t1] = j;
            chosen_t1++;
        } else {
            if (!add_req(-sk.sel_ap1[b])) return 0;
        }
    }
    if (out_n_t1) *out_n_t1 = chosen_t1;

    /* Deduplicate and check for direct literal conflict */
    std::sort(assumps.begin(), assumps.end());
    assumps.erase(std::unique(assumps.begin(), assumps.end()), assumps.end());
    for (size_t i = 0; i < assumps.size(); i++) {
        if (std::binary_search(assumps.begin(), assumps.end(), -assumps[i])) return 0;
    }
    return 1;
}

static std::shared_ptr<sha0_dvstar_skeleton_t> sha0_build_skeleton(
    const uint32_t cv[5], const uint32_t cvp[5], int t0, int w9_marker,
    const int *ref_ids, int n_refs, int max_ap1) {

    auto sk = std::make_shared<sha0_dvstar_skeleton_t>();
    memcpy(sk->cv, cv, 20);
    memcpy(sk->cvp, cvp, 20);
    sk->t0 = t0;
    sk->w9_marker = w9_marker;
    sk->ref_mask = 0u;
    for (int k = 0; k < n_refs; k++) sk->ref_mask |= (1u << ref_ids[k]);
    sk->has_ap1 = (max_ap1 > 0) ? ((max_ap1 < 4) ? (max_ap1 + 1) : 5) : 0;
    sk->valid = 0;
    sk->nvars = 0;
    sk->n_cand_ap1 = 0;
    sk->bve_ok = 0;
    memset(sk->union_dx, 0, sizeof(sk->union_dx));
    memset(sk->V_out, 0, sizeof(sk->V_out));
    memset(sk->P_out, 0, sizeof(sk->P_out));
    memset(sk->M_out, 0, sizeof(sk->M_out));
    memset(sk->m1_lit, 0, sizeof(sk->m1_lit));
    memset(sk->m6_lit, 0, sizeof(sk->m6_lit));

    /* Compute union_dx[t0..16], agreed_p/m[t0..16], and agreed mb1/mb6 across candidate refs */
    uint32_t mb1_all1 = 0xffffu, mb1_all0 = 0xffffu;
    uint32_t mb6_all1 = 0xffffu, mb6_all0 = 0xffffu;
    uint32_t ag_p[17], ag_m[17];
    for (int t = 0; t <= 16; t++) { ag_p[t] = 0xffffffffu; ag_m[t] = 0xffffffffu; }
    for (int k = 0; k < n_refs; k++) {
        const dvstar_ref_t *r = &DVSTAR_REFS[ref_ids[k]];
        for (int t = t0; t <= 16; t++) {
            uint32_t pv = r->ref_ap[t] & ~r->ref_a[t];
            uint32_t mv = r->ref_a[t] & ~r->ref_ap[t];
            sk->union_dx[t] |= (pv | mv);
            ag_p[t] &= pv;
            ag_m[t] &= mv;
        }
        mb1_all1 &= r->mb1;
        mb1_all0 &= ~r->mb1;
        mb6_all1 &= r->mb6;
        mb6_all0 &= ~r->mb6;
    }

    /* Select candidate AP1 positions (from safe zone, compatible with at least one ref) */
    if (max_ap1 > 0) {
        int cap = (max_ap1 < 4) ? (max_ap1 + 1) : 5;
        if (cap > 5) cap = 5;
        for (int idx = 0; idx < 5 && sk->n_cand_ap1 < cap; idx++) {
            int j = SHA0_SAFE_AP1_JS[idx];
            int any_ok = 0;
            for (int k = 0; k < n_refs; k++) {
                if (sha0_ap1_ref_ok(&DVSTAR_REFS[ref_ids[k]], t0, j)) { any_ok = 1; break; }
            }
            if (any_ok) sk->cand_ap1_j[sk->n_cand_ap1++] = j;
        }
    }

    /* Required message word bit-widths kb_req[0..15] (index s = t-1) */
    int kb_req[16];
    for (int s = 0; s < 16; s++) kb_req[s] = 7;
    if (w9_marker) kb_req[9] = 24;
    for (int b = 0; b < sk->n_cand_ap1; b++) {
        int j = sk->cand_ap1_j[b];
        int jp5 = (j + 5) & 31, jm2 = (j - 2) & 31;
        if (j + 1 > kb_req[6]) kb_req[6] = j + 1;
        if (jp5 + 1 > kb_req[7]) kb_req[7] = jp5 + 1;
        if (jm2 + 1 > kb_req[11]) kb_req[11] = jm2 + 1;
    }

    sha0_cnf_t C;
    scnf_init(&C);
    scnf_add1(&C, 1);

    int32_t V[21][32], VP[21][32], P[21][32], M[21][32];
    const int OFF = 4;
    uint32_t r0[5] = { scnf_rol32(cv[4], 2), scnf_rol32(cv[3], 2), scnf_rol32(cv[2], 2), cv[1], cv[0] };
    uint32_t r1[5] = { scnf_rol32(cvp[4], 2), scnf_rol32(cvp[3], 2), scnf_rol32(cvp[2], 2), cvp[1], cvp[0] };
    for (int idx = 0; idx <= 4; idx++) {
        scnf_cword(r0[idx], V[idx]);
        scnf_cword(r1[idx], VP[idx]);
        scnf_cword(r1[idx] & ~r0[idx], P[idx]);
        scnf_cword(r0[idx] & ~r1[idx], M[idx]);
    }

    /* Allocate V, VP, P, M for t = 1..16 with exact t=1 collapse & union_dx collapse */
    uint32_t f0_t1 = (r0[3] & scnf_rol32(r0[2], 30)) | (~r0[3] & scnf_rol32(r0[1], 30));
    uint32_t f1_t1 = (r1[3] & scnf_rol32(r1[2], 30)) | (~r1[3] & scnf_rol32(r1[1], 30));
    uint32_t x0_0 = scnf_rol32(r0[4], 5) + f0_t1 + scnf_rol32(r0[0], 30) + 0x5a827999u;
    uint32_t x0_1 = scnf_rol32(r1[4], 5) + f1_t1 + scnf_rol32(r1[0], 30) + 0x5a827999u;
    /* Because DW80[0] == 0x80000000u, W'[0] - W[0] == 0x80000000u mod 2^32 identically! */
    uint32_t d1_add = (x0_1 - x0_0) + 0x80000000u;

    for (int t = 1; t <= 16; t++) {
        scnf_word(&C, V[t + OFF]);
        memcpy(sk->V_out[t], V[t + OFF], 32 * sizeof(int32_t));
        if (t == 1) {
            if (d1_add == 0u) {
                for (int i = 0; i < 32; i++) {
                    VP[1 + OFF][i] = V[1 + OFF][i];
                    P[1 + OFF][i] = -1;
                    M[1 + OFF][i] = -1;
                }
            } else if (d1_add == 0x80000000u) {
                for (int i = 0; i < 31; i++) {
                    VP[1 + OFF][i] = V[1 + OFF][i];
                    P[1 + OFF][i] = -1;
                    M[1 + OFF][i] = -1;
                }
                VP[1 + OFF][31] = -V[1 + OFF][31];
                P[1 + OFF][31] = -V[1 + OFF][31];
                M[1 + OFF][31] = V[1 + OFF][31];
            } else {
                int tz = __builtin_ctz(d1_add);
                for (int i = 0; i < tz; i++) {
                    VP[1 + OFF][i] = V[1 + OFF][i];
                    P[1 + OFF][i] = -1;
                    M[1 + OFF][i] = -1;
                }
                VP[1 + OFF][tz] = -V[1 + OFF][tz];
                P[1 + OFF][tz] = -V[1 + OFF][tz];
                M[1 + OFF][tz] = V[1 + OFF][tz];
                /* Carry out of bit tz is V[1][tz] since d1_add bit tz == 1 */
                int32_t carry = V[1 + OFF][tz];
                for (int i = tz + 1; i < 32; i++) {
                    int32_t db = ((d1_add >> i) & 1u) ? 1 : -1;
                    VP[1 + OFF][i] = scnf_xor2(&C, scnf_xor2(&C, V[1 + OFF][i], db), carry);
                    if (i + 1 < 32) carry = scnf_maj(&C, V[1 + OFF][i], db, carry);
                    P[1 + OFF][i] = scnf_and2(&C, -V[1 + OFF][i], VP[1 + OFF][i]);
                    M[1 + OFF][i] = scnf_and2(&C, V[1 + OFF][i], -VP[1 + OFF][i]);
                }
            }
        } else if (t >= t0) {
            uint32_t udx = sk->union_dx[t];
            uint32_t ap = ag_p[t], am = ag_m[t];
            for (int i = 0; i < 32; i++) {
                if ((ap >> i) & 1u) {
                    scnf_add1(&C, -V[t + OFF][i]);
                    VP[t + OFF][i] = 1;
                    P[t + OFF][i] = 1;
                    M[t + OFF][i] = -1;
                } else if ((am >> i) & 1u) {
                    scnf_add1(&C, V[t + OFF][i]);
                    VP[t + OFF][i] = -1;
                    P[t + OFF][i] = -1;
                    M[t + OFF][i] = 1;
                } else if ((udx >> i) & 1u) {
                    VP[t + OFF][i] = scnf_new(&C);
                    P[t + OFF][i] = scnf_and2(&C, -V[t + OFF][i], VP[t + OFF][i]);
                    M[t + OFF][i] = scnf_and2(&C, V[t + OFF][i], -VP[t + OFF][i]);
                } else {
                    VP[t + OFF][i] = V[t + OFF][i];
                    P[t + OFF][i] = -1;
                    M[t + OFF][i] = -1;
                }
            }
        } else {
            for (int i = 0; i < 32; i++) {
                VP[t + OFF][i] = scnf_new(&C);
                P[t + OFF][i] = scnf_and2(&C, -V[t + OFF][i], VP[t + OFF][i]);
                M[t + OFF][i] = scnf_and2(&C, V[t + OFF][i], -VP[t + OFF][i]);
            }
        }
        memcpy(sk->P_out[t], P[t + OFF], 32 * sizeof(int32_t));
        memcpy(sk->M_out[t], M[t + OFF], 32 * sizeof(int32_t));
    }

    /* CLEAN DV_STAR requires A[16]^31 == 0 */
    scnf_add1(&C, -V[16 + OFF][31]);

    /* Step equations for t = 1..16 */
    int32_t m_lits[16][32];
    memset(m_lits, 0, sizeof(m_lits));
    int32_t k0[32];
    scnf_cword(0x5a827999u, k0);

    for (int t = 1; t <= 16; t++) {
        int s = t - 1;
        int kb = kb_req[s];
        int32_t vr1[32], vr3[32], vr4[32], vr5[32], vpr3[32], vpr4[32];
        int32_t F[32], FP[32], FM[32];
        scnf_wrol(V[t - 1 + OFF], 5, vr1);
        scnf_wrol(V[t - 3 + OFF], 30, vr3);
        scnf_wrol(V[t - 4 + OFF], 30, vr4);
        scnf_wrol(V[t - 5 + OFF], 30, vr5);
        scnf_wrol(VP[t - 3 + OFF], 30, vpr3);
        scnf_wrol(VP[t - 4 + OFF], 30, vpr4);

        /* Compute F[0..kb-1] and (if t >= 2) FP/FM[0..31] using direct IF whenever bit diffs are known! */
        for (int i = 0; i < 32; i++) {
            int32_t lb = V[t - 2 + OFF][i], lbp = VP[t - 2 + OFF][i];
            int32_t lc = vr3[i], lcp = vpr3[i];
            int32_t ld = vr4[i], ldp = vpr4[i];
            if (t < 2) {
                if (i < kb) F[i] = scnf_mux(&C, lb, lc, ld);
                continue;
            }
            int db = (lb == lbp) ? 0 : ((lb == -lbp) ? 1 : -1);
            int dc = (lc == lcp) ? 0 : ((lc == -lcp) ? 1 : -1);
            int dd = (ld == ldp) ? 0 : ((ld == -ldp) ? 1 : -1);
            if (db >= 0 && dc >= 0 && dd >= 0) {
                scnf_direct_if_pm(&C, lb, db, lc, dc, ld, dd, (i < kb), &F[i], &FP[i], &FM[i]);
            } else {
                int32_t f1 = scnf_mux(&C, lb, lc, ld);
                if (i < kb) F[i] = f1;
                int32_t f2 = scnf_mux(&C, lbp, lcp, ldp);
                FP[i] = scnf_and2(&C, -f1, f2);
                FM[i] = scnf_and2(&C, f1, -f2);
            }
        }

        /* Unprimed low bits: vr1 + F + vr5 + K0 + mlow == V[t] (mod 2^kb) */
        int32_t s1[32], s2[32], s3[32], mlow[32], tot[32];
        scnf_add_n(&C, vr1, F, kb, s1);
        scnf_add_n(&C, s1, vr5, kb, s2);
        scnf_add_n(&C, s2, k0, kb, s3);
        for (int i = 0; i < kb; i++) mlow[i] = scnf_new(&C);

        /* Fold mb1/mb6 when all candidate refs agree, else keep as assumption var */
        if ((mb1_all1 >> s) & 1u) scnf_add1(&C, mlow[1]);
        else if ((mb1_all0 >> s) & 1u) scnf_add1(&C, -mlow[1]);
        if ((mb6_all1 >> s) & 1u) scnf_add1(&C, mlow[6]);
        else if ((mb6_all0 >> s) & 1u) scnf_add1(&C, -mlow[6]);

        sk->m1_lit[s] = mlow[1];
        sk->m6_lit[s] = mlow[6];

        if (w9_marker && t == 10) {
            for (int i = 16; i < 24; i++) scnf_add1(&C, mlow[i]);
            for (int i = 9; i < 16; i++) scnf_add1(&C, mlow[i]);
            scnf_add1(&C, -mlow[8]);
            scnf_add1(&C, mlow[7]);
        }
        scnf_add_n(&C, s3, mlow, kb, tot);
        for (int i = 0; i < kb; i++) scnf_equal(&C, tot[i], V[t + OFF][i]);
        for (int i = 0; i < kb; i++) m_lits[s][i] = mlow[i];

        /* Differential equation for t >= 2 (t = 1 already exact via d1_add!) */
        if (t >= 2) {
            int32_t m1r[32], m5r[32], p1r[32], p5r[32];
            int32_t dm_pos[32], dm_neg[32];
            scnf_wrol(M[t - 1 + OFF], 5, m1r);
            scnf_wrol(M[t - 5 + OFF], 30, m5r);
            scnf_wrol(P[t - 1 + OFF], 5, p1r);
            scnf_wrol(P[t - 5 + OFF], 30, p5r);
            for (int i = 0; i < 32; i++) { dm_pos[i] = -1; dm_neg[i] = -1; }
            uint32_t dw = SHA0_DW80[s];
            int has_dneg = 0, has_dpos = 0;
            int b1_known = !((dw >> 1) & 1u) || ((mb1_all1 >> s) & 1u) || ((mb1_all0 >> s) & 1u);
            int b6_known = !((dw >> 6) & 1u) || ((mb6_all1 >> s) & 1u) || ((mb6_all0 >> s) & 1u);
            if (b1_known && b6_known) {
                uint32_t dmc = 0u;
                if ((dw >> 1) & 1u) dmc += ((mb1_all1 >> s) & 1u) ? (uint32_t)(-(int32_t)2) : 2u;
                if ((dw >> 6) & 1u) dmc += ((mb6_all1 >> s) & 1u) ? (uint32_t)(-(int32_t)64) : 64u;
                if ((dw >> 31) & 1u) dmc += 0x80000000u;
                if (dmc != 0u) {
                    scnf_cword(dmc, dm_pos);
                    has_dpos = 1;
                }
            } else {
                if ((dw >> 1) & 1u) {
                    int32_t mb = ((mb1_all1 >> s) & 1u) ? 1 : (((mb1_all0 >> s) & 1u) ? -1 : mlow[1]);
                    dm_pos[1] = -mb; dm_neg[1] = mb;
                    if (dm_pos[1] != -1) has_dpos = 1;
                    if (dm_neg[1] != -1) has_dneg = 1;
                }
                if ((dw >> 6) & 1u) {
                    int32_t mb = ((mb6_all1 >> s) & 1u) ? 1 : (((mb6_all0 >> s) & 1u) ? -1 : mlow[6]);
                    dm_pos[6] = -mb; dm_neg[6] = mb;
                    if (dm_pos[6] != -1) has_dpos = 1;
                    if (dm_neg[6] != -1) has_dneg = 1;
                }
                if ((dw >> 31) & 1u) { dm_pos[31] = 1; has_dpos = 1; }
            }
            int32_t l1[32], l2[32], l3[32], lhs[32];
            int32_t r1w[32], r2w[32], r3w[32], rhs[32];
            scnf_add_n(&C, P[t + OFF], m1r, 32, l1);
            scnf_add_n(&C, l1, FM, 32, l2);
            scnf_add_n(&C, l2, m5r, 32, l3);
            if (has_dneg) scnf_add_n(&C, l3, dm_neg, 32, lhs);
            else memcpy(lhs, l3, sizeof(lhs));

            scnf_add_n(&C, M[t + OFF], p1r, 32, r1w);
            scnf_add_n(&C, r1w, FP, 32, r2w);
            scnf_add_n(&C, r2w, p5r, 32, r3w);
            if (has_dpos) scnf_add_n(&C, r3w, dm_pos, 32, rhs);
            else memcpy(rhs, r3w, sizeof(rhs));

            for (int i = 0; i < 32; i++) scnf_equal(&C, lhs[i], rhs[i]);
        }
    }

    /* Gated Tier-1 AP1 clauses */
    for (int b = 0; b < sk->n_cand_ap1; b++) {
        int32_t sel = scnf_new(&C);
        sk->sel_ap1[b] = sel;
        int j = sk->cand_ap1_j[b];
        int jj = j & 31, jp5 = (j + 5) & 31, jm2 = (j - 2) & 31, jp2 = (j + 2) & 31;
        /* Zero-diff requirements */
        scnf_gated_unit(&C, sel, -P[5 + OFF][jp2]); scnf_gated_unit(&C, sel, -M[5 + OFF][jp2]);
        scnf_gated_unit(&C, sel, -P[6 + OFF][jp2]); scnf_gated_unit(&C, sel, -M[6 + OFF][jp2]);
        scnf_gated_unit(&C, sel, -P[7 + OFF][jj]);  scnf_gated_unit(&C, sel, -M[7 + OFF][jj]);
        scnf_gated_unit(&C, sel, -P[8 + OFF][jm2]); scnf_gated_unit(&C, sel, -M[8 + OFF][jm2]);
        scnf_gated_unit(&C, sel, -P[9 + OFF][jm2]); scnf_gated_unit(&C, sel, -M[9 + OFF][jm2]);
        /* Relational AP1 equations */
        int32_t s_lit = V[7 + OFF][jj];
        scnf_gated_equal(&C, sel, m_lits[6][jj], s_lit);
        scnf_gated_equal(&C, sel, m_lits[7][jp5], -s_lit);
        scnf_gated_equal(&C, sel, V[6 + OFF][jp2], V[5 + OFF][jp2]);
        scnf_gated_unit(&C, sel, -V[8 + OFF][jm2]);
        scnf_gated_unit(&C, sel, V[9 + OFF][jm2]);
        scnf_gated_equal(&C, sel, m_lits[11][jm2], -s_lit);
    }

    /* Simplify ONCE */
    scdcl_simp_t simp;
    int n_act = scdcl_load_simplified(&C, &simp, sk->parent, sk->remap);
    scnf_free(&C);
    if (n_act < 0) {
        sk->valid = 0;
        return sk;
    }

    sk->nvars = simp.nvars;
    sha0_dump_lits(&simp, sk->simp_lits);

    /* Mark interface variables as BVE-protected (no_elim) */
    std::vector<uint8_t> no_elim((size_t)simp.nvars, 0);
    auto protect_lit = [&](int32_t lit) {
        if (lit == 0 || lit == 1 || lit == -1) return;
        int32_t rx = scdcl_uf_find(sk->parent.data(), lit);
        int32_t vx = (rx < 0) ? -rx : rx;
        if (vx == 1) return;
        int rv = sk->remap[vx];
        if (rv >= 0 && rv < simp.nvars) no_elim[rv] = 1;
    };
    for (int t = t0; t <= 16; t++) {
        uint32_t udx = sk->union_dx[t];
        if (!udx) continue;
        for (int i = 0; i < 32; i++) {
            if (!((udx >> i) & 1u)) continue;
            protect_lit(sk->V_out[t][i]);
            protect_lit(sk->P_out[t][i]);
            protect_lit(sk->M_out[t][i]);
        }
    }
    for (int s = 0; s < 16; s++) {
        protect_lit(sk->m1_lit[s]);
        protect_lit(sk->m6_lit[s]);
    }
    for (int b = 0; b < sk->n_cand_ap1; b++) protect_lit(sk->sel_ap1[b]);

    /* Run protected BVE ONCE on the shared skeleton (for fast UP pruning + single-ref reuse) */
    int elim = (n_refs <= 1 && max_ap1 == 0)
        ? scdcl_bve(&simp, no_elim.data(), sk->recon)
        : 0;
    if (elim >= 0) {
        sk->bve_ok = (n_refs <= 1 && max_ap1 == 0) ? 1 : 0;
        if (sk->bve_ok) {
            sk->bve_val.assign(simp.val, simp.val + simp.nvars);
            sha0_dump_lits(&simp, sk->bve_lits);
        }
        sk->valid = 1;
    } else {
        sk->valid = 0;
    }
    scdcl_simp_free(&simp);
    return sk;
}

/* ---- Thread-safe LRU Skeleton Cache & CV Result Cache ---- */
struct sha0_cv_cache_entry_t {
    uint32_t cv[5];
    uint32_t cvp[5];
    uint64_t seed;
    int t0_req; /* -1 for multi-pass, else exact t0 */
    int w9_marker;
    int max_ap1;
    uint32_t words[16];
    sha0_r1_stats_t stats;
};

static std::mutex g_sha0_skel_mu;
static std::vector<std::shared_ptr<sha0_dvstar_skeleton_t>> g_sha0_skel_cache;

static std::mutex g_sha0_cv_mu;
static std::vector<sha0_cv_cache_entry_t> g_sha0_cv_cache;

static std::shared_ptr<sha0_dvstar_skeleton_t> sha0_get_skeleton(
    const uint32_t cv[5], const uint32_t cvp[5], int t0, int w9_marker,
    const int *ref_ids, int n_refs, int max_ap1) {

    uint32_t rmask = 0u;
    for (int k = 0; k < n_refs; k++) rmask |= (1u << ref_ids[k]);
    int need_ap1 = (max_ap1 > 0) ? ((max_ap1 < 4) ? (max_ap1 + 1) : 5) : 0;

    {
        std::lock_guard<std::mutex> lk(g_sha0_skel_mu);
        for (size_t i = 0; i < g_sha0_skel_cache.size(); i++) {
            const auto &e = g_sha0_skel_cache[i];
            if (e->t0 == t0 && e->w9_marker == w9_marker && e->ref_mask == rmask &&
                e->has_ap1 == need_ap1 &&
                memcmp(e->cv, cv, 20) == 0 && memcmp(e->cvp, cvp, 20) == 0) {
                return e;
            }
        }
    }
    auto sk = sha0_build_skeleton(cv, cvp, t0, w9_marker, ref_ids, n_refs, max_ap1);
    {
        std::lock_guard<std::mutex> lk(g_sha0_skel_mu);
        if (g_sha0_skel_cache.size() >= 12) g_sha0_skel_cache.erase(g_sha0_skel_cache.begin());
        g_sha0_skel_cache.push_back(sk);
    }
    return sk;
}

/* ---- Kissat async terminator registry ---- */
struct sha0_term_t {
    std::atomic<int> *stop_flag;
    std::atomic<double> *deadline_ptr;
    double deadline;
    uint64_t ticks;
    bool should_stop() {
        if (stop_flag && stop_flag->load(std::memory_order_relaxed)) return true;
        if ((++ticks & 15ULL) == 0ULL) {
            double dl = deadline_ptr ? deadline_ptr->load(std::memory_order_relaxed) : deadline;
            if (sha0_dvstar_now_sec() >= dl) return true;
        }
        return false;
    }
};

static int sha0_kissat_term_cb(void *state) {
    sha0_term_t *t = (sha0_term_t *)state;
    if (t->stop_flag && t->stop_flag->load(std::memory_order_relaxed)) return 1;
    double dl = t->deadline_ptr ? t->deadline_ptr->load(std::memory_order_relaxed) : t->deadline;
    return (sha0_dvstar_now_sec() >= dl) ? 1 : 0;
}

typedef struct {
    kissat *solver;
    std::atomic<int> *stop_flag;
    std::atomic<double> *deadline_ptr;
    double deadline;
    int group;
} sha0_kreg_entry_t;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int done;
    sha0_kreg_entry_t entries[SHA0_MAX_KISSAT_REG];
} sha0_kreg_t;

static void sha0_kreg_init(sha0_kreg_t *r) {
    memset(r, 0, sizeof(*r));
    pthread_mutex_init(&r->mu, NULL);
    pthread_cond_init(&r->cv, NULL);
}

static void sha0_kreg_destroy(sha0_kreg_t *r) {
    pthread_cond_destroy(&r->cv);
    pthread_mutex_destroy(&r->mu);
}

static int sha0_kreg_add(sha0_kreg_t *r, kissat *s, std::atomic<int> *stop_flag,
                            double deadline, std::atomic<double> *deadline_ptr = NULL, int group = 0) {
    pthread_mutex_lock(&r->mu);
    double dl = deadline_ptr ? deadline_ptr->load(std::memory_order_relaxed) : deadline;
    if ((stop_flag && stop_flag->load(std::memory_order_relaxed)) || sha0_dvstar_now_sec() >= dl) {
        pthread_mutex_unlock(&r->mu);
        return 0;
    }
    int slot = 0;
    for (int i = 0; i < SHA0_MAX_KISSAT_REG; i++) {
        if (!r->entries[i].solver) {
            r->entries[i].solver = s;
            r->entries[i].stop_flag = stop_flag;
            r->entries[i].deadline_ptr = deadline_ptr;
            r->entries[i].deadline = deadline;
            r->entries[i].group = group;
            slot = i + 1;
            break;
        }
    }
    pthread_mutex_unlock(&r->mu);
    return slot;
}

static void sha0_kreg_del(sha0_kreg_t *r, int slot) {
    if (slot <= 0 || slot > SHA0_MAX_KISSAT_REG) return;
    pthread_mutex_lock(&r->mu);
    r->entries[slot - 1].solver = NULL;
    r->entries[slot - 1].stop_flag = NULL;
    r->entries[slot - 1].deadline_ptr = NULL;
    r->entries[slot - 1].deadline = 0.0;
    r->entries[slot - 1].group = 0;
    pthread_mutex_unlock(&r->mu);
}

static void sha0_kreg_kill_group(sha0_kreg_t *r, int group) {
    pthread_mutex_lock(&r->mu);
    for (int i = 0; i < SHA0_MAX_KISSAT_REG; i++) {
        if (r->entries[i].solver && (group < 0 || r->entries[i].group == group)) {
            kissat_terminate(r->entries[i].solver);
        }
    }
    pthread_mutex_unlock(&r->mu);
}

static void sha0_kreg_kill_all(sha0_kreg_t *r) {
    sha0_kreg_kill_group(r, -1);
}

static void *sha0_kreg_watchdog(void *argp) {
    sha0_kreg_t *r = (sha0_kreg_t *)argp;
    pthread_mutex_lock(&r->mu);
    while (!r->done) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 5000000L; /* 5 ms crisp grace-window precision */
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec += 1;
            ts.tv_nsec -= 1000000000L;
        }
        pthread_cond_timedwait(&r->cv, &r->mu, &ts);
        if (r->done) break;
        double now = sha0_dvstar_now_sec();
        for (int i = 0; i < SHA0_MAX_KISSAT_REG; i++) {
            kissat *s = r->entries[i].solver;
            if (!s) continue;
            double dl = r->entries[i].deadline_ptr
                      ? r->entries[i].deadline_ptr->load(std::memory_order_relaxed)
                      : r->entries[i].deadline;
            if ((r->entries[i].stop_flag && r->entries[i].stop_flag->load(std::memory_order_relaxed)) ||
                now >= dl) {
                kissat_terminate(s);
            }
        }
    }
    pthread_mutex_unlock(&r->mu);
    return NULL;
}

/* ---- Ref sorting & plan enumeration ---- */
static inline int sha0_ref_weight(const dvstar_ref_t *ref, int t0) {
    int w = 0;
    for (int t = t0; t <= 11; t++) w += __builtin_popcount(ref->dx_reg[t]);
    return w;
}

static inline int sha0_ref_weight_full(const dvstar_ref_t *ref, int t0) {
    int w = 0;
    for (int t = t0; t <= 16; t++) w += __builtin_popcount(ref->dx_reg[t]);
    return w;
}

static inline void sha0_sort_refs(int *ids, int n, int t0, int want_b2) {
    auto cmp = [&](int a, int b) -> bool {
        const dvstar_ref_t *ra = &DVSTAR_REFS[a];
        const dvstar_ref_t *rb = &DVSTAR_REFS[b];
        int wa = sha0_ref_weight(ra, t0) - ((ra->is_b2 && t0 == 7) ? 3 : 0);
        int wb = sha0_ref_weight(rb, t0) - ((rb->is_b2 && t0 == 7) ? 3 : 0);
        if (wa != wb) return wa < wb;
        int ma = (ra->is_b2 == want_b2) ? 0 : 1;
        int mb = (rb->is_b2 == want_b2) ? 0 : 1;
        if (ma != mb) return ma < mb;
        int fa = sha0_ref_weight_full(ra, t0);
        int fb = sha0_ref_weight_full(rb, t0);
        if (fa != fb) return fa < fb;
        return a < b;
    };
    for (int i = 1; i < n; i++) {
        int key = ids[i], j = i - 1;
        while (j >= 0 && cmp(key, ids[j])) { ids[j + 1] = ids[j]; j--; }
        ids[j + 1] = key;
    }
}

struct sha0_ref_plan_t {
    int ref_idx;
    std::vector<int> assumps;
    int n_t1;
    int ap1_j[SHA0_MAX_T1];
    /* Assumption-specialized UF+BVE view derived from shared skeleton simp_lits (~30ms) */
    int spec_ok;
    int spec_nvars;
    std::vector<int> spec_simp_lits;
    std::vector<int> spec_bve_lits;
    std::vector<int32_t> spec_parent;
    std::vector<int> spec_remap;
    std::vector<scdcl_recon_t> spec_recon;
};

static void sha0_prune_refs_up(const sha0_dvstar_skeleton_t &sk,
                               const int *cand_ids, int n_cand,
                               int want_ap1,
                               std::vector<sha0_ref_plan_t> &alive_out) {
    alive_out.clear();
    if (!sk.valid || n_cand <= 0) return;

    for (int k = 0; k < n_cand; k++) {
        sha0_ref_plan_t pl;
        memset(pl.ap1_j, -1, sizeof(pl.ap1_j));
        pl.ref_idx = cand_ids[k];
        pl.n_t1 = 0; pl.spec_ok = 0; pl.spec_nvars = 0;
        if (sha0_build_ref_assumps(sk, cand_ids[k], want_ap1,
                                   pl.assumps, pl.ap1_j, &pl.n_t1)) {
            alive_out.push_back(std::move(pl));
        }
    }
}

static void sha0_prune_refs_up_tiers(const sha0_dvstar_skeleton_t &sk,
                                     const int *cand_ids, int n_cand,
                                     int ap1_target,
                                     std::vector<sha0_ref_plan_t> &plans_hi,
                                     std::vector<sha0_ref_plan_t> &plans_mid,
                                     std::vector<sha0_ref_plan_t> &plans_lo) {
    plans_hi.clear();
    plans_mid.clear();
    plans_lo.clear();
    if (!sk.valid || n_cand <= 0) return;

    const int use_mid = (ap1_target >= 3) ? 1 : 0;
    const int hi_ap1 = (ap1_target >= 1) ? ap1_target : 2;
    const int mid_ap1 = 2;

    for (int k = 0; k < n_cand; k++) {
        {
            sha0_ref_plan_t pl;
            memset(pl.ap1_j, -1, sizeof(pl.ap1_j));
            pl.ref_idx = cand_ids[k];
            pl.n_t1 = 0; pl.spec_ok = 0; pl.spec_nvars = 0;
            if (sha0_build_ref_assumps(sk, cand_ids[k], hi_ap1,
                                       pl.assumps, pl.ap1_j, &pl.n_t1) &&
                pl.n_t1 == hi_ap1) {
                plans_hi.push_back(std::move(pl));
            }
        }
        if (use_mid) {
            sha0_ref_plan_t pl;
            memset(pl.ap1_j, -1, sizeof(pl.ap1_j));
            pl.ref_idx = cand_ids[k];
            pl.n_t1 = 0; pl.spec_ok = 0; pl.spec_nvars = 0;
            if (sha0_build_ref_assumps(sk, cand_ids[k], mid_ap1,
                                       pl.assumps, pl.ap1_j, &pl.n_t1) &&
                pl.n_t1 == mid_ap1) {
                plans_mid.push_back(std::move(pl));
            }
        }
        {
            sha0_ref_plan_t pl;
            memset(pl.ap1_j, -1, sizeof(pl.ap1_j));
            pl.ref_idx = cand_ids[k];
            pl.n_t1 = 0; pl.spec_ok = 0; pl.spec_nvars = 0;
            if (sha0_build_ref_assumps(sk, cand_ids[k], 0,
                                       pl.assumps, pl.ap1_j, &pl.n_t1)) {
                plans_lo.push_back(std::move(pl));
            }
        }
    }
}

static int sha0_specialize_plan(const sha0_dvstar_skeleton_t &sk, sha0_ref_plan_t &pl) {
    if (pl.spec_ok) return 1;
    sha0_cnf_t C;
    scnf_init(&C);
    C.nv = sk.nvars + 1;
    scnf_add1(&C, 1);
    int32_t cl[64];
    int n = 0;
    for (int lit : sk.simp_lits) {
        if (lit == 0) {
            if (n > 0) scnf_add(&C, cl, n);
            n = 0;
        } else {
            int v = (lit < 0) ? (-lit + 1) : (lit + 1);
            cl[n++] = (lit < 0) ? -v : v;
        }
    }
    for (int lit : pl.assumps) {
        int v = (lit < 0) ? (-lit + 1) : (lit + 1);
        scnf_add1(&C, (lit < 0) ? -v : v);
    }
    scdcl_simp_t S = {};
    int na = scdcl_load_simplified(&C, &S, pl.spec_parent, pl.spec_remap);
    scnf_free(&C);
    if (na < 0) return -1;
    pl.spec_nvars = S.nvars;
    sha0_dump_lits(&S, pl.spec_simp_lits);
    int el = scdcl_bve(&S, NULL, pl.spec_recon);
    if (el < 0) {
        scdcl_simp_free(&S);
        return -1;
    }
    sha0_dump_lits(&S, pl.spec_bve_lits);
    scdcl_simp_free(&S);
    pl.spec_ok = 1;
    return 1;
}

/* ---- 3-tier concurrent AP1 racing controller (tier 0 = AP1=0, tier 1 = AP1=2, tier 2 = AP1=3) ---- */
struct sha0_race_ctl_t {
    pthread_mutex_t mu;
    int winner[3];            /* 1-based worker index in wargs per tier (0=lo, 1=mid, 2=hi) */
    int grace_ms;
    std::atomic<int> stop[3];
    std::atomic<double> deadline[3];
    std::atomic<int> active[3];
    sha0_kreg_t *kreg;
};

struct sha0_worker_arg_t {
    const sha0_dvstar_skeleton_t *sk;
    const std::vector<sha0_ref_plan_t> *plans;
    int plan_idx;      /* primary ref plan index */
    int slot;          /* lean Kissat portfolio slot (or -1 for multi-plan Kissat loop) */
    int worker_id;     /* 1-based index into wargs */
    int tier;          /* 0=lo (AP1=0), 1=mid (AP1=2), 2=hi (AP1=3 or target) */
    uint64_t seed;
    double deadline;
    std::atomic<int> *stop_flag;
    std::atomic<double> *deadline_ptr;
    sha0_race_ctl_t *race_ctl; /* NULL in standard single-pool race */
    sha0_kreg_t *kreg;

    int win_plan_idx;
    int used_bve;
    int rc;
    std::vector<uint8_t> val;
};

static inline void sha0_on_worker_sat(sha0_worker_arg_t *a) {
    if (!a->race_ctl) {
        int expected = 0;
        if (a->stop_flag->compare_exchange_strong(expected, a->worker_id)) {
            sha0_kreg_kill_all(a->kreg);
        }
        return;
    }
    sha0_race_ctl_t *ctl = a->race_ctl;
    const int tr = a->tier;
    pthread_mutex_lock(&ctl->mu);

    bool superseded = (ctl->winner[tr] > 0);
    for (int h = tr + 1; h < 3; h++) {
        if (ctl->winner[h] > 0) superseded = true;
    }
    if (!superseded) {
        ctl->winner[tr] = a->worker_id;
        for (int lo = 0; lo <= tr; lo++) {
            ctl->stop[lo].store(1, std::memory_order_relaxed);
            sha0_kreg_kill_group(ctl->kreg, lo);
        }
        int higher_active = 0;
        for (int h = tr + 1; h < 3; h++) {
            higher_active += ctl->active[h].load(std::memory_order_relaxed);
        }
        if (tr == 2 || ctl->grace_ms <= 0 || higher_active <= 0) {
            for (int h = tr + 1; h < 3; h++) {
                ctl->stop[h].store(1, std::memory_order_relaxed);
                sha0_kreg_kill_group(ctl->kreg, h);
            }
        } else {
            int eff_grace = (tr == 1) ? std::min(ctl->grace_ms, 300) : ctl->grace_ms;
            double g_dl = sha0_dvstar_now_sec() + (double)eff_grace * 1e-3;
            for (int h = tr + 1; h < 3; h++) {
                double cur_dl = ctl->deadline[h].load(std::memory_order_relaxed);
                if (g_dl < cur_dl) ctl->deadline[h].store(g_dl, std::memory_order_relaxed);
            }
        }
        pthread_mutex_lock(&ctl->kreg->mu);
        pthread_cond_signal(&ctl->kreg->cv);
        pthread_mutex_unlock(&ctl->kreg->mu);
    }
    pthread_mutex_unlock(&ctl->mu);
}

static inline void sha0_configure_kissat_lean(kissat *solver, int slot, int plan_idx, uint64_t seed) {
    /* Empirically tuned hybrid sprint + heavy-tail Kissat portfolio for DV_STAR CNFs:
     *   - 6/8 lean sprint configs: reduceinit/int {150..400}, reluctantint {32..256},
     *     decay {100, 150, 200}, warmup=0, stable=2, target=2, randecstable=1
     *   - 2/8 heavy-tail steady-state configs (k=3,7): reduceinit/int {800,1000},
     *     reluctantint {512,1024}, decay {35,50} to eliminate rare >5s CDCL tail stalls!
     *   - phase = slot & 1 guarantees slot 0 of EVERY ref starts at phase=0 (sparse diff). */
    static const int red_tbl[8]   = { 200, 200, 400, 800, 300, 150, 250, 1000 };
    static const int rel_tbl[8]   = {  64,  64, 256, 512,  64,  32, 128, 1024 };
    static const int dec_tbl[8]   = { 150, 150, 100,  50, 150, 200, 100,   35 };
    static const int rdi_tbl[8]   = {  40,  40,  40,  60,  35,  40,  50,   80 };
    static const int rdint_tbl[8] = { 140, 140, 140, 180, 120, 140, 160,  220 };
    static const int sat_tbl[8]   = {   0,   0,   0,   0,   1,   0,   0,    1 };
    int k = (slot * 2 + plan_idx) & 7;
    int wave = slot >> 3;
    kissat_set_option(solver, "quiet", 1);
    if (sat_tbl[k]) kissat_set_configuration(solver, "sat");
    kissat_set_option(solver, "preprocess", 0);
    kissat_set_option(solver, "simplify", 0);
    kissat_set_option(solver, "stable", 2);
    kissat_set_option(solver, "target", 2);
    kissat_set_option(solver, "warmup", 0);
    kissat_set_option(solver, "reduceinit", red_tbl[k]);
    kissat_set_option(solver, "reduceint", red_tbl[k]);
    kissat_set_option(solver, "reluctantint", rel_tbl[k]);
    kissat_set_option(solver, "decay", dec_tbl[k]);
    kissat_set_option(solver, "rephase", 1);
    kissat_set_option(solver, "phase", slot & 1);
    kissat_set_option(solver, "randecstable", 1);
    kissat_set_option(solver, "randecinit", rdi_tbl[k] + wave * 15);
    kissat_set_option(solver, "randecint", rdint_tbl[k] + wave * 30);
    kissat_set_option(solver, "seed", (int)((seed % 2147483646ULL) + 1ULL));
}

static void *sha0_sat_worker(void *argp) {
    sha0_worker_arg_t *a = (sha0_worker_arg_t *)argp;
    a->rc = 0;
    a->win_plan_idx = -1;
    a->used_bve = 0;

    auto finish_tier_active = [&]() {
        if (!a->race_ctl) return;
        sha0_race_ctl_t *ctl = a->race_ctl;
        int tr = a->tier;
        int rem = ctl->active[tr].fetch_sub(1, std::memory_order_relaxed) - 1;
        if (rem <= 0 && tr > 0) {
            pthread_mutex_lock(&ctl->mu);
            int any_higher_alive = 0;
            for (int h = tr; h < 3; h++) {
                any_higher_alive += ctl->active[h].load(std::memory_order_relaxed);
            }
            if (any_higher_alive <= 0 && ctl->winner[tr] == 0) {
                for (int lo = tr - 1; lo >= 0; lo--) {
                    if (ctl->winner[lo] > 0) {
                        for (int h = lo + 1; h < 3; h++) {
                            ctl->stop[h].store(1, std::memory_order_relaxed);
                            sha0_kreg_kill_group(ctl->kreg, h);
                        }
                        break;
                    }
                }
            }
            pthread_mutex_unlock(&ctl->mu);
        }
    };

    double init_dl = a->deadline_ptr ? a->deadline_ptr->load(std::memory_order_relaxed) : a->deadline;
    if (a->stop_flag->load(std::memory_order_relaxed) || sha0_dvstar_now_sec() >= init_dl) {
        finish_tier_active();
        return NULL;
    }

    sha0_term_t tctx;
    tctx.stop_flag = a->stop_flag;
    tctx.deadline_ptr = a->deadline_ptr;
    tctx.deadline = a->deadline;
    tctx.ticks = 0;

    const sha0_dvstar_skeleton_t &sk = *a->sk;
    const auto &plans = *a->plans;
    int n_plans = (int)plans.size();
    int max_steps = (a->slot < 0) ? n_plans : 1;
    int eff_slot = (a->slot < 0) ? 0 : a->slot;

    for (int step = 0; step < max_steps; step++) {
        if (tctx.should_stop()) break;
        int pi = (a->plan_idx + step) % n_plans;
        const sha0_ref_plan_t &PL = plans[pi];
        int use_spec = PL.spec_ok ? 1 : 0;
        const std::vector<int> &L = use_spec
            ? PL.spec_bve_lits
            : ((sk.bve_ok && !sk.bve_lits.empty()) ? sk.bve_lits : sk.simp_lits);
        int nv_use = use_spec ? PL.spec_nvars : sk.nvars;

        kissat *solver = kissat_init();
        if (!solver) { a->rc = -1; break; }
        sha0_configure_kissat_lean(solver, eff_slot, pi, a->seed);
        if (nv_use > 0) kissat_reserve(solver, nv_use);

        bool aborted = false;
        for (size_t i = 0; i < L.size(); i++) {
            if ((i & 4095ULL) == 0ULL && tctx.should_stop()) {
                kissat_release(solver);
                aborted = true;
                break;
            }
            kissat_add(solver, L[i]);
        }
        if (aborted) break;
        if (!use_spec) {
            for (int lit : PL.assumps) {
                kissat_add(solver, lit);
                kissat_add(solver, 0);
            }
        }

        kissat_set_terminate(solver, &tctx, sha0_kissat_term_cb);
        int grp = a->race_ctl ? a->tier : 0;
        int reg_slot = sha0_kreg_add(a->kreg, solver, a->stop_flag, a->deadline, a->deadline_ptr, grp);
        if (reg_slot > 0) {
            int rc = kissat_solve(solver);
            if (rc == 10 && !a->stop_flag->load(std::memory_order_relaxed)) {
                a->val.assign((size_t)nv_use, 0);
                for (int v = 1; v <= nv_use; v++) a->val[v - 1] = (kissat_value(solver, v) > 0) ? 1u : 0u;
                a->win_plan_idx = pi;
                a->used_bve = use_spec ? 3 : (sk.bve_ok ? 1 : 0);
                a->rc = 10;
                sha0_on_worker_sat(a);
                sha0_kreg_del(a->kreg, reg_slot);
                kissat_release(solver);
                break;
            }
            a->rc = rc;
            sha0_kreg_del(a->kreg, reg_slot);
        }
        kissat_release(solver);
        if (a->rc == 0) break;
    }
    finish_tier_active();
    return NULL;
}

static int sha0_extract_words(const sha0_dvstar_skeleton_t &sk,
                                 const std::vector<uint8_t> &raw_val, int used_bve,
                                 const sha0_ref_plan_t &plan,
                                 uint32_t words[16]) {
    std::vector<uint8_t> val;
    if (used_bve >= 2 && plan.spec_ok) {
        std::vector<uint8_t> sval = raw_val;
        if ((int)sval.size() < plan.spec_nvars) sval.resize((size_t)plan.spec_nvars, 0);
        if (used_bve == 3 && !plan.spec_recon.empty()) {
            for (int r = (int)plan.spec_recon.size() - 1; r >= 0; r--) {
                const scdcl_recon_t &re = plan.spec_recon[r];
                int need_true = 0;
                size_t k = 0;
                while (k < re.lits.size()) {
                    int cl_sat = 0;
                    while (k < re.lits.size() && re.lits[k] != -1) {
                        if (scdcl_lval_vec(sval.data(), re.lits[k]) == 1) cl_sat = 1;
                        k++;
                    }
                    k++;
                    if (!cl_sat) { need_true = 1; break; }
                }
                sval[re.var] = (uint8_t)need_true;
            }
        }
        val.assign((size_t)sk.nvars, 0);
        for (int v = 1; v <= sk.nvars; v++) {
            int32_t rx = scdcl_uf_find(const_cast<int32_t *>(plan.spec_parent.data()), v + 1);
            int32_t vx = (rx < 0) ? -rx : rx;
            int bit;
            if (vx == 1) bit = (rx > 0) ? 1 : 0;
            else {
                int rv = plan.spec_remap[vx];
                int vv = (rv >= 0 && rv < (int)sval.size()) ? (int)sval[rv] : 0;
                bit = (rx < 0) ? (vv ^ 1) : vv;
            }
            val[v - 1] = (uint8_t)bit;
        }
    } else {
        val = raw_val;
        if ((int)val.size() < sk.nvars) val.resize((size_t)sk.nvars, 0);
        if (used_bve == 1 && !sk.recon.empty()) {
            for (int r = (int)sk.recon.size() - 1; r >= 0; r--) {
                const scdcl_recon_t &re = sk.recon[r];
                int need_true = 0;
                size_t k = 0;
                while (k < re.lits.size()) {
                    int cl_sat = 0;
                    while (k < re.lits.size() && re.lits[k] != -1) {
                        if (scdcl_lval_vec(val.data(), re.lits[k]) == 1) cl_sat = 1;
                        k++;
                    }
                    k++;
                    if (!cl_sat) { need_true = 1; break; }
                }
                val[re.var] = (uint8_t)need_true;
            }
        }
    }

    uint32_t a[24];
    const int OFF = 4;
    a[4] = sk.cv[0]; a[3] = sk.cv[1]; a[2] = scnf_rol32(sk.cv[2], 2);
    a[1] = scnf_rol32(sk.cv[3], 2); a[0] = scnf_rol32(sk.cv[4], 2);
    for (int t = 1; t <= 16; t++) {
        uint32_t at = 0;
        for (int i = 0; i < 32; i++) {
            int32_t rx = scdcl_uf_find(const_cast<int32_t *>(sk.parent.data()), sk.V_out[t][i]);
            int32_t vx = (rx < 0) ? -rx : rx;
            int bit;
            if (vx == 1) bit = (rx > 0) ? 1 : 0;
            else {
                int rv = sk.remap[vx];
                int vv = (rv >= 0 && rv < (int)val.size()) ? (int)val[rv] : 0;
                bit = (rx < 0) ? (vv ^ 1) : vv;
            }
            if (bit) at |= (1u << i);
        }
        a[t + OFF] = at;
        uint32_t b = a[t - 2 + OFF], c = scnf_rol32(a[t - 3 + OFF], 30), d = scnf_rol32(a[t - 4 + OFF], 30);
        uint32_t fv = (b & c) | (~b & d);
        words[t - 1] = at - (scnf_rol32(a[t - 1 + OFF], 5) + fv + scnf_rol32(a[t - 5 + OFF], 30) + 0x5a827999u);
    }
    return sha0_dvstar_verify_r1_trace(sk.cv, sk.cvp, words, &DVSTAR_REFS[plan.ref_idx],
                                       sk.t0, sk.w9_marker, 1);
}

static void sha0_fill_win_stats(const sha0_dvstar_skeleton_t &sk, const sha0_ref_plan_t &PL,
                                sha0_r1_stats_t *st) {
    if (!st) return;
    st->ref_idx = PL.ref_idx;
    st->t0 = sk.t0;
    st->n_t1 = PL.n_t1;
    st->t1_resume = (PL.n_t1 > 0) ? 19 : 0;
    for (int b = 0; b < SHA0_MAX_T1; b++) st->ap1_j[b] = -1;
    for (int b = 0; b < PL.n_t1; b++) {
        st->ap1_j[b] = PL.ap1_j[b];
        sha0_dvstar_ap1_dm80(PL.ap1_j[b], st->t1_dm80[b]);
    }
    sha0_dvstar_fill_sub_tables(st);
}

static void sha0_specialize_plans_par(const sha0_dvstar_skeleton_t &sk,
                                      std::vector<sha0_ref_plan_t> &plans,
                                      int max_threads) {
    int np_orig = (int)plans.size();
    if (np_orig <= 0) return;
    std::vector<int> spec_res((size_t)np_orig, 0);
    if (np_orig == 1 || max_threads <= 1) {
        for (int pi = 0; pi < np_orig; pi++) {
            spec_res[pi] = sha0_specialize_plan(sk, plans[pi]);
        }
    } else {
        struct SpArg { const sha0_dvstar_skeleton_t *sk; sha0_ref_plan_t *pl; int *res; };
        std::vector<SpArg> sp_args((size_t)np_orig);
        std::vector<pthread_t> sp_th((size_t)np_orig);
        int max_par = (np_orig < max_threads) ? np_orig : max_threads;
        for (int base_i = 0; base_i < np_orig; base_i += max_par) {
            int batch = (base_i + max_par <= np_orig) ? max_par : (np_orig - base_i);
            for (int j = 0; j < batch; j++) {
                int pi = base_i + j;
                sp_args[pi] = { &sk, &plans[pi], &spec_res[pi] };
                pthread_create(&sp_th[pi], NULL, [](void *p) -> void* {
                    SpArg *x = (SpArg *)p;
                    *(x->res) = sha0_specialize_plan(*x->sk, *x->pl);
                    return NULL;
                }, &sp_args[pi]);
            }
            for (int j = 0; j < batch; j++) pthread_join(sp_th[base_i + j], NULL);
        }
    }
    std::vector<sha0_ref_plan_t> alive;
    for (int pi = 0; pi < np_orig; pi++) {
        if (spec_res[pi] > 0) alive.push_back(std::move(plans[pi]));
    }
    plans = std::move(alive);
}


static int sha0_race_skeleton(const sha0_dvstar_skeleton_t &sk,
                              std::vector<sha0_ref_plan_t> &plans,
                              uint64_t seed, int threads, double max_sec,
                              uint32_t words[16], sha0_r1_stats_t *st,
                              int *out_all_unsat) {
    if (out_all_unsat) *out_all_unsat = 0;
    if (!sk.valid || plans.empty()) {
        if (out_all_unsat) *out_all_unsat = 1;
        return 0;
    }
    int nt = (threads < 1) ? 1 : ((threads > 64) ? 64 : threads);
    sha0_specialize_plans_par(sk, plans, nt);
    if (plans.empty()) {
        if (out_all_unsat) *out_all_unsat = 1;
        return 0;
    }
    int n_plans = (int)plans.size();
    double ts0 = sha0_dvstar_now_sec();
    double deadline = ts0 + max_sec;

    std::atomic<int> stop_flag{0};
    sha0_kreg_t kreg;
    sha0_kreg_init(&kreg);
    pthread_t wd_th;
    pthread_create(&wd_th, NULL, sha0_kreg_watchdog, &kreg);

    std::vector<sha0_worker_arg_t> wargs((size_t)nt);
    std::vector<pthread_t> wth((size_t)nt);

    if (nt == 1) {
        wargs[0].plan_idx = 0;
        wargs[0].slot = (n_plans > 1) ? -1 : 0;
    } else {
        for (int i = 0; i < nt; i++) {
            wargs[i].plan_idx = i % n_plans;
            wargs[i].slot = i / n_plans;
        }
    }

    for (int i = 0; i < nt; i++) {
        wargs[i].sk = &sk;
        wargs[i].plans = &plans;
        wargs[i].worker_id = i + 1;
        wargs[i].tier = 0;
        wargs[i].seed = seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(i + 1)) ^ ((uint64_t)wargs[i].plan_idx << 32);
        wargs[i].deadline = deadline;
        wargs[i].stop_flag = &stop_flag;
        wargs[i].deadline_ptr = NULL;
        wargs[i].race_ctl = NULL;
        wargs[i].kreg = &kreg;
        if (nt == 1) {
            sha0_sat_worker(&wargs[0]);
        } else {
            pthread_create(&wth[i], NULL, sha0_sat_worker, &wargs[i]);
        }
    }
    if (nt > 1) {
        for (int i = 0; i < nt; i++) pthread_join(wth[i], NULL);
    }

    pthread_mutex_lock(&kreg.mu);
    kreg.done = 1;
    pthread_cond_signal(&kreg.cv);
    pthread_mutex_unlock(&kreg.mu);
    pthread_join(wd_th, NULL);
    sha0_kreg_destroy(&kreg);

    int winner = stop_flag.load(std::memory_order_relaxed);
    if (winner > 0 && winner <= nt && wargs[winner - 1].rc == 10 && wargs[winner - 1].win_plan_idx >= 0) {
        const auto &WA = wargs[winner - 1];
        const auto &PL = plans[WA.win_plan_idx];
        if (sha0_extract_words(sk, WA.val, WA.used_bve, PL, words)) {
            sha0_fill_win_stats(sk, PL, st);
            return 1;
        }
    }

    if (out_all_unsat) {
        int all_u = 1;
        for (int pi = 0; pi < n_plans; pi++) {
            int proved = 0;
            for (int i = 0; i < nt; i++) {
                if (wargs[i].plan_idx == pi && wargs[i].rc == 20) { proved = 1; break; }
            }
            if (!proved) { all_u = 0; break; }
        }
        *out_all_unsat = all_u;
    }
    return 0;
}

/* ---- 3-way (AP1=3 + AP1=2 + AP1=0) or 2-way (AP1=2 + AP1=0) Concurrent Racing on ONE Skeleton ---- */
static int sha0_race_ap1_concurrent(const sha0_dvstar_skeleton_t &sk,
                                    std::vector<sha0_ref_plan_t> &plans_hi,
                                    std::vector<sha0_ref_plan_t> &plans_mid,
                                    std::vector<sha0_ref_plan_t> &plans_lo,
                                    uint64_t seed, int threads, int grace_ms, double max_sec,
                                    uint32_t words[16], sha0_r1_stats_t *st) {
    if (!sk.valid || (plans_hi.empty() && plans_mid.empty() && plans_lo.empty())) return 0;
    int nt = (threads < 2) ? 2 : ((threads > 64) ? 64 : threads);

    /* Specialize ALL surviving plans across all tiers in ONE parallel batch */
    {
        int n2 = (int)plans_hi.size();
        int n1 = (int)plans_mid.size();
        int n0 = (int)plans_lo.size();
        int ntot = n2 + n1 + n0;
        struct SpArg { const sha0_dvstar_skeleton_t *sk; sha0_ref_plan_t *pl; int *res; };
        std::vector<int> sres((size_t)ntot, 0);
        std::vector<SpArg> sargs((size_t)ntot);
        std::vector<pthread_t> sth((size_t)ntot);
        int max_par = (ntot < nt) ? ntot : nt;
        for (int base_i = 0; base_i < ntot; base_i += max_par) {
            int batch = (base_i + max_par <= ntot) ? max_par : (ntot - base_i);
            for (int j = 0; j < batch; j++) {
                int idx = base_i + j;
                sha0_ref_plan_t *pl = (idx < n2) ? &plans_hi[idx]
                    : ((idx < n2 + n1) ? &plans_mid[idx - n2] : &plans_lo[idx - n2 - n1]);
                sargs[idx] = { &sk, pl, &sres[idx] };
                pthread_create(&sth[idx], NULL, [](void *p) -> void* {
                    SpArg *x = (SpArg *)p;
                    *(x->res) = sha0_specialize_plan(*x->sk, *x->pl);
                    return NULL;
                }, &sargs[idx]);
            }
            for (int j = 0; j < batch; j++) pthread_join(sth[base_i + j], NULL);
        }
        std::vector<sha0_ref_plan_t> a2, a1, a0;
        for (int i = 0; i < n2; i++) if (sres[i] > 0) a2.push_back(std::move(plans_hi[i]));
        for (int i = 0; i < n1; i++) if (sres[n2 + i] > 0) a1.push_back(std::move(plans_mid[i]));
        for (int i = 0; i < n0; i++) if (sres[n2 + n1 + i] > 0) a0.push_back(std::move(plans_lo[i]));
        plans_hi = std::move(a2);
        plans_mid = std::move(a1);
        plans_lo = std::move(a0);
    }

    int has_t[3] = { !plans_lo.empty() ? 1 : 0, !plans_mid.empty() ? 1 : 0, !plans_hi.empty() ? 1 : 0 };
    int n_active_tiers = has_t[0] + has_t[1] + has_t[2];
    if (n_active_tiers == 0) return 0;
    if (n_active_tiers == 1) {
        if (has_t[2]) return sha0_race_skeleton(sk, plans_hi, seed, nt, max_sec, words, st, NULL);
        if (has_t[1]) return sha0_race_skeleton(sk, plans_mid, seed, nt, max_sec, words, st, NULL);
        return sha0_race_skeleton(sk, plans_lo, seed, nt, max_sec, words, st, NULL);
    }

    /* Allocate worker threads across active tiers:
     * - 3-way (AP1=3 + AP1=2 + AP1=0): ~56% hi, ~25% mid, ~19% lo (e.g., T=16 -> 9+4+3, T=24 -> 14+5+5)
     * - 2-way (hi + lo, or mid + lo, or hi + mid): ~60% higher tier, ~40% lower tier */
    int nt_tier[3] = { 0, 0, 0 };
    if (has_t[2] && has_t[1] && has_t[0]) {
        if (nt <= 3) {
            nt_tier[2] = 1; nt_tier[1] = 1; nt_tier[0] = nt - 2;
        } else if (nt >= 30) {
            nt_tier[0] = 6; nt_tier[1] = 6; nt_tier[2] = nt - 12;
        } else if (nt >= 24) {
            nt_tier[0] = 3; nt_tier[1] = 6; nt_tier[2] = nt - 9;
        } else if (nt >= 12) {
            nt_tier[0] = 2; nt_tier[1] = 4; nt_tier[2] = nt - 6;
        } else {
            nt_tier[2] = (nt * 5 + 4) / 8;
            if (nt_tier[2] > nt - 2) nt_tier[2] = nt - 2;
            int rem = nt - nt_tier[2];
            nt_tier[1] = (rem + 1) / 2;
            nt_tier[0] = rem - nt_tier[1];
        }
    } else {
        int hi_idx = has_t[2] ? 2 : 1;
        int lo_idx = has_t[0] ? 0 : 1;
        nt_tier[hi_idx] = (nt * 3 + 2) / 5;
        if (nt_tier[hi_idx] >= nt) nt_tier[hi_idx] = nt - 1;
        if (nt_tier[hi_idx] < 1) nt_tier[hi_idx] = 1;
        nt_tier[lo_idx] = nt - nt_tier[hi_idx];
    }

    const std::vector<sha0_ref_plan_t> *tier_plans[3] = { &plans_lo, &plans_mid, &plans_hi };
    static const uint64_t tier_salt[3] = { 0x41a10000ULL, 0x22b20000ULL, 0x0ULL };

    double ts0 = sha0_dvstar_now_sec();
    double deadline = ts0 + max_sec;

    sha0_kreg_t kreg;
    sha0_kreg_init(&kreg);
    pthread_t wd_th;
    pthread_create(&wd_th, NULL, sha0_kreg_watchdog, &kreg);

    sha0_race_ctl_t ctl;
    pthread_mutex_init(&ctl.mu, NULL);
    ctl.grace_ms = grace_ms;
    ctl.kreg = &kreg;
    for (int t = 0; t < 3; t++) {
        ctl.winner[t] = 0;
        ctl.stop[t].store(nt_tier[t] > 0 ? 0 : 1, std::memory_order_relaxed);
        ctl.deadline[t].store(deadline, std::memory_order_relaxed);
        ctl.active[t].store(nt_tier[t], std::memory_order_relaxed);
    }

    std::vector<sha0_worker_arg_t> wargs((size_t)nt);
    std::vector<pthread_t> wth((size_t)nt);

    int wi = 0;
    for (int t = 2; t >= 0; t--) {
        int cnt = nt_tier[t];
        if (cnt <= 0) continue;
        int np = (int)tier_plans[t]->size();
        for (int j = 0; j < cnt; j++) {
            wargs[wi].sk = &sk;
            wargs[wi].plans = tier_plans[t];
            wargs[wi].plan_idx = j % np;
            wargs[wi].slot = j / np;
            wargs[wi].worker_id = wi + 1;
            wargs[wi].tier = t;
            wargs[wi].seed = (seed ^ tier_salt[t]) ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(j + 1))
                           ^ ((uint64_t)wargs[wi].plan_idx << 32);
            wargs[wi].deadline = deadline;
            wargs[wi].stop_flag = &ctl.stop[t];
            wargs[wi].deadline_ptr = &ctl.deadline[t];
            wargs[wi].race_ctl = &ctl;
            wargs[wi].kreg = &kreg;
            wi++;
        }
    }

    for (int i = 0; i < nt; i++) pthread_create(&wth[i], NULL, sha0_sat_worker, &wargs[i]);
    for (int i = 0; i < nt; i++) pthread_join(wth[i], NULL);

    pthread_mutex_lock(&kreg.mu);
    kreg.done = 1;
    pthread_cond_signal(&kreg.cv);
    pthread_mutex_unlock(&kreg.mu);
    pthread_join(wd_th, NULL);
    sha0_kreg_destroy(&kreg);
    pthread_mutex_destroy(&ctl.mu);

    /* Prefer highest surviving tier winner: AP1=3 -> AP1=2 -> AP1=0 */
    for (int t = 2; t >= 0; t--) {
        int wid = ctl.winner[t];
        if (wid > 0 && wid <= nt) {
            const auto &WA = wargs[wid - 1];
            if (WA.rc == 10 && WA.win_plan_idx >= 0) {
                const auto &PL = (*tier_plans[t])[WA.win_plan_idx];
                if (sha0_extract_words(sk, WA.val, WA.used_bve, PL, words)) {
                    sha0_fill_win_stats(sk, PL, st);
                    return 1;
                }
            }
        }
    }
    return 0;
}

/* ---- Multi-pass solver with AP1 racing ---- */
static inline int sha0_dvstar_solve_r1(const uint32_t cv[5], const uint32_t cvp[5], uint64_t seed,
                                       int threads, int w9_marker, int max_ap1,
                                       int ap1_race, int ap1_target, int ap1_grace_ms,
                                       double max_sec, uint32_t words[16],
                                       sha0_r1_stats_t *out_stats) {
    const int eff_target = (ap1_target > 0) ? ap1_target : ((max_ap1 > 0) ? max_ap1 : 3);
    const int cache_ap1_key = ap1_race ? (2000 + eff_target * 10 + (ap1_grace_ms > 0 ? 1 : 0)) : max_ap1;
    /* 1. Check CV result cache */
    {
        std::lock_guard<std::mutex> lk(g_sha0_cv_mu);
        for (const auto &e : g_sha0_cv_cache) {
            if (e.t0_req == -1 && e.w9_marker == w9_marker &&
                e.max_ap1 == cache_ap1_key && e.seed == seed &&
                memcmp(e.cv, cv, 20) == 0 && memcmp(e.cvp, cvp, 20) == 0) {
                memcpy(words, e.words, 64);
                if (out_stats) *out_stats = e.stats;
                return 1;
            }
        }
    }

    sha0_r1_stats_t st;
    memset(&st, 0, sizeof(st));
    for (int b = 0; b < SHA0_MAX_T1; b++) st.ap1_j[b] = -1;
    st.ref_idx = -1;

    int want_b2 = 0;
    for (int i = 0; i < 5; i++) if (cv[i] != cvp[i]) { want_b2 = 1; break; }

    int compat[N_DVSTAR_REFS];
    int n_compat = 0;
    for (int i = 0; i < N_DVSTAR_REFS; i++) {
        if (w9_marker && !DVSTAR_REFS[i].marker_ok) continue;
        compat[n_compat++] = i;
    }
    sha0_sort_refs(compat, n_compat, 7, want_b2);

    double t_all0 = sha0_dvstar_now_sec();
    if (max_sec <= 0.0) max_sec = 20.0;
    int ok = 0;

    /* Pass 1: Top 3 compatible refs at t0 = 7 */
    int top3 = (n_compat > 3) ? 3 : n_compat;
    if (top3 > 0) {
        int eff_ap1 = ap1_race ? eff_target : max_ap1;
        auto sk = sha0_get_skeleton(cv, cvp, 7, w9_marker, compat, top3, eff_ap1);
        if (sk->valid) {
            if (ap1_race && threads >= 2) {
                std::vector<sha0_ref_plan_t> plans_hi, plans_mid, plans_lo;
                sha0_prune_refs_up_tiers(*sk, compat, top3, eff_ap1, plans_hi, plans_mid, plans_lo);
                ok = sha0_race_ap1_concurrent(*sk, plans_hi, plans_mid, plans_lo, seed, threads,
                                              ap1_grace_ms, std::min(max_sec, 8.0), words, &st);
            } else if (max_ap1 > 0) {
                std::vector<sha0_ref_plan_t> plans;
                sha0_prune_refs_up(*sk, compat, top3, max_ap1, plans);
                double ap_cap = std::min(max_sec * 0.55, 6.5);
                if (!plans.empty()) {
                    ok = sha0_race_skeleton(*sk, plans, seed, threads, ap_cap, words, &st, NULL);
                }
                if (!ok) {
                    double rem = max_sec - (sha0_dvstar_now_sec() - t_all0);
                    if (rem > 0.1) {
                        auto sk_fb = sha0_get_skeleton(cv, cvp, 7, w9_marker, compat, top3, 0);
                        if (sk_fb->valid) {
                            std::vector<sha0_ref_plan_t> fb_plans;
                            sha0_prune_refs_up(*sk_fb, compat, top3, 0, fb_plans);
                            if (!fb_plans.empty()) {
                                ok = sha0_race_skeleton(*sk_fb, fb_plans, seed ^ 0x41a10000ULL, threads,
                                                        std::min(rem, 6.0), words, &st, NULL);
                            }
                        }
                    }
                }
            } else {
                std::vector<sha0_ref_plan_t> plans;
                sha0_prune_refs_up(*sk, compat, top3, 0, plans);
                if (!plans.empty()) {
                    ok = sha0_race_skeleton(*sk, plans, seed, threads, std::min(max_sec, 6.0), words, &st, NULL);
                }
            }
        }
    }

    /* Pass 2: Next 3 compatible refs at t0 = 7 (no AP1) */
    if (!ok && n_compat > 3) {
        double rem = max_sec - (sha0_dvstar_now_sec() - t_all0);
        if (rem > 0.2) {
            int n2 = (n_compat - 3 > 3) ? 3 : (n_compat - 3);
            auto sk2 = sha0_get_skeleton(cv, cvp, 7, w9_marker, compat + 3, n2, 0);
            if (sk2->valid) {
                std::vector<sha0_ref_plan_t> plans2;
                sha0_prune_refs_up(*sk2, compat + 3, n2, 0, plans2);
                if (!plans2.empty()) {
                    ok = sha0_race_skeleton(*sk2, plans2, seed ^ 0x51a051a0ULL, threads,
                                            std::min(rem, 6.0), words, &st, NULL);
                }
            }
        }
    }

    /* Pass 3: Relaxed t0 = 8 on top 3 refs */
    if (!ok && top3 > 0) {
        double rem = max_sec - (sha0_dvstar_now_sec() - t_all0);
        if (rem > 0.2) {
            sha0_sort_refs(compat, n_compat, 8, want_b2);
            auto sk3 = sha0_get_skeleton(cv, cvp, 8, w9_marker, compat, top3, 0);
            if (sk3->valid) {
                std::vector<sha0_ref_plan_t> plans3;
                sha0_prune_refs_up(*sk3, compat, top3, 0, plans3);
                if (!plans3.empty()) {
                    ok = sha0_race_skeleton(*sk3, plans3, seed ^ 0xbeefcafeULL, threads,
                                            rem, words, &st, NULL);
                }
            }
        }
    }

    if (ok) {
        std::lock_guard<std::mutex> lk(g_sha0_cv_mu);
        if (g_sha0_cv_cache.size() >= 64) g_sha0_cv_cache.erase(g_sha0_cv_cache.begin());
        sha0_cv_cache_entry_t e;
        memcpy(e.cv, cv, 20);
        memcpy(e.cvp, cvp, 20);
        e.seed = seed;
        e.t0_req = -1;
        e.w9_marker = w9_marker;
        e.max_ap1 = cache_ap1_key;
        memcpy(e.words, words, 64);
        e.stats = st;
        g_sha0_cv_cache.push_back(e);
    }
    if (out_stats) *out_stats = st;
    return ok;
}


#endif /* SHA0_DVSTAR_R1_SAT_H */
