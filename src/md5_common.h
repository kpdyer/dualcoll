/*
 * md5_common.h - Shared MD5 constants, scalar primitives, PRNG, and table formats.
 */
#ifndef DUALCOLL_MD5_COMMON_H
#define DUALCOLL_MD5_COMMON_H

#include <cstdint>
#include <ctime>

static constexpr uint32_t A5_MAGIC = 0x35414746u;
static constexpr uint32_t D10_MAGIC = 0x30314446u;
static constexpr uint32_t MAGIC_ELV6 = 0x36564C45u;
static constexpr uint32_t FILE_BLOOM_WORDS = 8192u;
static constexpr uint32_t EMPTY_SENT = 0xFFFFFFFFu;

static constexpr uint32_t H_MD5_K[64] = {
    0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
    0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu, 0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
    0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
    0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
    0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu, 0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
    0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
    0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
    0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u, 0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u
};

static constexpr unsigned H_MD5_S[64] = {
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21
};

static constexpr unsigned H_MD5_G[64] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    1,  6, 11,  0,  5, 10, 15,  4,  9, 14,  3,  8, 13,  2,  7, 12,
    5,  8, 11, 14,  1,  4,  7, 10, 13,  0,  3,  6,  9, 12, 15,  2,
    0,  7, 14,  5, 12,  3, 10,  1,  8, 15,  6, 13,  4, 11,  2,  9
};

static inline uint32_t rotl32(uint32_t x, unsigned s) {
    return (x << s) | (x >> (32u - s));
}

static inline uint32_t rotr32(uint32_t x, unsigned s) {
    return (x >> s) | (x << (32u - s));
}

static inline uint32_t F_fn(uint32_t b, uint32_t c, uint32_t d) { return (b & c) | ((~b) & d); }
static inline uint32_t G_fn(uint32_t b, uint32_t c, uint32_t d) { return (d & b) | ((~d) & c); }
static inline uint32_t H_fn(uint32_t b, uint32_t c, uint32_t d) { return b ^ c ^ d; }
static inline uint32_t I_fn(uint32_t b, uint32_t c, uint32_t d) { return c ^ (b | (~d)); }

static inline void md5_compress_scalar(const uint32_t H[4], const uint32_t M[16], uint32_t out[4]) {
    uint32_t a = H[0], b = H[1], c = H[2], d = H[3];
    for (int t = 0; t < 64; t++) {
        uint32_t f = (t < 16) ? F_fn(b, c, d)
                   : (t < 32) ? G_fn(b, c, d)
                   : (t < 48) ? H_fn(b, c, d)
                              : I_fn(b, c, d);
        uint32_t nb = b + rotl32(a + f + M[H_MD5_G[t]] + H_MD5_K[t], H_MD5_S[t]);
        a = d; d = c; c = b; b = nb;
    }
    out[0] = H[0] + a;
    out[1] = H[1] + b;
    out[2] = H[2] + c;
    out[3] = H[3] + d;
}

static inline double now_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint64_t mix64(uint64_t k) {
    k = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ULL;
    k = (k ^ (k >> 27)) * 0x94d049bb133111ebULL;
    return k ^ (k >> 31);
}

static inline uint64_t splitmix64(uint64_t &s) {
    return mix64(s += 0x9e3779b97f4a7c15ULL);
}

static inline uint64_t splitmix64_val(uint64_t x) {
    return mix64(x + 0x9e3779b97f4a7c15ULL);
}

static inline int naf32(uint32_t x) {
    uint32_t m = (x + (x >> 1)) ^ (x >> 1);
    return __builtin_popcount(m);
}

#pragma pack(push, 1)
struct DiskSlice  { uint32_t off, len; };
struct DiskVec    { uint32_t v[4]; double c; };
struct DiskOp     { int32_t sgn; uint32_t vid; };
struct DiskNode   { int32_t pidx, bidx; };
struct DiskDiff   { uint32_t dw; double wk; uint32_t op_off, op_len; };
struct DiskAdKey  { uint32_t v0, v3, off, len; };
struct DiskAdcKey { uint32_t v0, v3, v2, off, len; };
struct DiskD2Key  { uint32_t dd, off, len; };
#pragma pack(pop)

static_assert(sizeof(DiskVec) == 24, "DiskVec size");
static_assert(sizeof(DiskOp) == 8, "DiskOp size");
static_assert(sizeof(DiskDiff) == 20, "DiskDiff size");

#endif /* DUALCOLL_MD5_COMMON_H */
