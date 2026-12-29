#!/usr/bin/env python3
"""Pure-Python MD5, SHA-0, and SHA-1 compression, state tracing, and self-tests."""
import hashlib
import struct

M32 = 0xFFFFFFFF
SHA0_IV = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0)
SHA1_IV = SHA0_IV
MD5_IV = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)

MD5_K = (
    0xD76AA478, 0xE8C7B756, 0x242070DB, 0xC1BDCEEE, 0xF57C0FAF, 0x4787C62A, 0xA8304613, 0xFD469501,
    0x698098D8, 0x8B44F7AF, 0xFFFF5BB1, 0x895CD7BE, 0x6B901122, 0xFD987193, 0xA679438E, 0x49B40821,
    0xF61E2562, 0xC040B340, 0x265E5A51, 0xE9B6C7AA, 0xD62F105D, 0x02441453, 0xD8A1E681, 0xE7D3FBC8,
    0x21E1CDE6, 0xC33707D6, 0xF4D50D87, 0x455A14ED, 0xA9E3E905, 0xFCEFA3F8, 0x676F02D9, 0x8D2A4C8A,
    0xFFFA3942, 0x8771F681, 0x6D9D6122, 0xFDE5380C, 0xA4BEEA44, 0x4BDECFA9, 0xF6BB4B60, 0xBEBFBC70,
    0x289B7EC6, 0xEAA127FA, 0xD4EF3085, 0x04881D05, 0xD9D4D039, 0xE6DB99E5, 0x1FA27CF8, 0xC4AC5665,
    0xF4292244, 0x432AFF97, 0xAB9423A7, 0xFC93A039, 0x655B59C3, 0x8F0CCC92, 0xFFEFF47D, 0x85845DD1,
    0x6FA87E4F, 0xFE2CE6E0, 0xA3014314, 0x4E0811A1, 0xF7537E82, 0xBD3AF235, 0x2AD7D2BB, 0xEB86D391,
)
MD5_S = (
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
)


def sha0_compress_block(cv: tuple, block64: bytes) -> tuple:
    """FIPS-180 SHA-0 compression (no 1-bit rotate in message schedule)."""
    w = list(struct.unpack(">16I", block64))
    append = w.append
    for t in range(16, 80):
        append(w[t - 3] ^ w[t - 8] ^ w[t - 14] ^ w[t - 16])
    a, b, c, d, e = cv
    for t in range(20):
        tmp = (((a << 5) | (a >> 27)) + ((b & c) | ((~b & M32) & d)) + e + 0x5A827999 + w[t]) & M32
        e, d, c, b, a = d, c, ((b << 30) | (b >> 2)) & M32, a, tmp
    for t in range(20, 40):
        tmp = (((a << 5) | (a >> 27)) + (b ^ c ^ d) + e + 0x6ED9EBA1 + w[t]) & M32
        e, d, c, b, a = d, c, ((b << 30) | (b >> 2)) & M32, a, tmp
    for t in range(40, 60):
        tmp = (((a << 5) | (a >> 27)) + ((b & c) | (b & d) | (c & d)) + e + 0x8F1BBCDC + w[t]) & M32
        e, d, c, b, a = d, c, ((b << 30) | (b >> 2)) & M32, a, tmp
    for t in range(60, 80):
        tmp = (((a << 5) | (a >> 27)) + (b ^ c ^ d) + e + 0xCA62C1D6 + w[t]) & M32
        e, d, c, b, a = d, c, ((b << 30) | (b >> 2)) & M32, a, tmp
    return (
        (cv[0] + a) & M32,
        (cv[1] + b) & M32,
        (cv[2] + c) & M32,
        (cv[3] + d) & M32,
        (cv[4] + e) & M32,
    )


def sha1_compress_block(cv: tuple, block64: bytes) -> tuple:
    """FIPS-180-4 SHA-1 compression."""
    w = list(struct.unpack(">16I", block64))
    append = w.append
    for t in range(16, 80):
        x = w[t - 3] ^ w[t - 8] ^ w[t - 14] ^ w[t - 16]
        append(((x << 1) | (x >> 31)) & M32)
    a, b, c, d, e = cv
    for t in range(20):
        tmp = (((a << 5) | (a >> 27)) + ((b & c) | ((~b & M32) & d)) + e + 0x5A827999 + w[t]) & M32
        e, d, c, b, a = d, c, ((b << 30) | (b >> 2)) & M32, a, tmp
    for t in range(20, 40):
        tmp = (((a << 5) | (a >> 27)) + (b ^ c ^ d) + e + 0x6ED9EBA1 + w[t]) & M32
        e, d, c, b, a = d, c, ((b << 30) | (b >> 2)) & M32, a, tmp
    for t in range(40, 60):
        tmp = (((a << 5) | (a >> 27)) + ((b & c) | (b & d) | (c & d)) + e + 0x8F1BBCDC + w[t]) & M32
        e, d, c, b, a = d, c, ((b << 30) | (b >> 2)) & M32, a, tmp
    for t in range(60, 80):
        tmp = (((a << 5) | (a >> 27)) + (b ^ c ^ d) + e + 0xCA62C1D6 + w[t]) & M32
        e, d, c, b, a = d, c, ((b << 30) | (b >> 2)) & M32, a, tmp
    return (
        (cv[0] + a) & M32,
        (cv[1] + b) & M32,
        (cv[2] + c) & M32,
        (cv[3] + d) & M32,
        (cv[4] + e) & M32,
    )


def md5_compress_words(cv: tuple, m) -> tuple:
    """RFC-1321 MD5 compression from 16 little-endian 32-bit words."""
    a, b, c, d = cv[0] & M32, cv[1] & M32, cv[2] & M32, cv[3] & M32
    K, S = MD5_K, MD5_S
    for i in range(16):
        x = (a + ((b & c) | ((~b & M32) & d)) + K[i] + m[i]) & M32
        s = S[i]
        a, d, c, b = d, c, b, (b + (((x << s) | (x >> (32 - s))) & M32)) & M32
    for i in range(16, 32):
        x = (a + ((d & b) | ((~d & M32) & c)) + K[i] + m[(5 * i + 1) & 15]) & M32
        s = S[i]
        a, d, c, b = d, c, b, (b + (((x << s) | (x >> (32 - s))) & M32)) & M32
    for i in range(32, 48):
        x = (a + (b ^ c ^ d) + K[i] + m[(3 * i + 5) & 15]) & M32
        s = S[i]
        a, d, c, b = d, c, b, (b + (((x << s) | (x >> (32 - s))) & M32)) & M32
    for i in range(48, 64):
        x = (a + (c ^ (b | (~d & M32))) + K[i] + m[(7 * i) & 15]) & M32
        s = S[i]
        a, d, c, b = d, c, b, (b + (((x << s) | (x >> (32 - s))) & M32)) & M32
    return (
        (cv[0] + a) & M32,
        (cv[1] + b) & M32,
        (cv[2] + c) & M32,
        (cv[3] + d) & M32,
    )


def md5_compress_block(cv: tuple, block64: bytes) -> tuple:
    """RFC-1321 MD5 compression from a 64-byte block."""
    return md5_compress_words(cv, struct.unpack("<16I", block64))


def md5_cv_bytes(buf: bytes) -> list:
    """Return the unpadded MD5 chaining state after a 64-byte-aligned buffer."""
    if len(buf) % 64 != 0:
        raise ValueError(f"buffer length {len(buf)} is not a multiple of 64")
    cv = MD5_IV
    mv = memoryview(buf)
    for off in range(0, len(buf), 64):
        cv = md5_compress_block(cv, mv[off : off + 64])
    return list(cv)


def pad_md(data: bytes, big_endian_len: bool) -> bytes:
    bit_len = len(data) * 8
    rem = (len(data) + 1) % 64
    zpad = (56 - rem) if rem <= 56 else (120 - rem)
    fmt = ">Q" if big_endian_len else "<Q"
    return data + b"\x80" + (b"\x00" * zpad) + struct.pack(fmt, bit_len)


def _trace_states(data: bytes, iv: tuple, big_endian_len: bool, compress_fn) -> tuple:
    padded = pad_md(data, big_endian_len)
    mv = memoryview(padded)
    states = [iv]
    cv = iv
    for off in range(0, len(padded), 64):
        cv = compress_fn(cv, mv[off : off + 64])
        states.append(cv)
    return tuple(states)


def sha0_states(data: bytes) -> tuple:
    return _trace_states(data, SHA0_IV, True, sha0_compress_block)


def sha1_states(data: bytes) -> tuple:
    return _trace_states(data, SHA1_IV, True, sha1_compress_block)


def md5_states(data: bytes) -> tuple:
    return _trace_states(data, MD5_IV, False, md5_compress_block)


def sha0_hex(data: bytes) -> str:
    return "".join(f"{word:08x}" for word in sha0_states(data)[-1])


def sha1_hex(data: bytes) -> str:
    return "".join(f"{word:08x}" for word in sha1_states(data)[-1])


def md5_hex(data: bytes) -> str:
    return struct.pack("<4I", *md5_states(data)[-1]).hex()


def trace_pair(data_a: bytes, data_b: bytes, iv: tuple, big_endian_len: bool, compress_fn) -> dict:
    """Hash two equal-length messages block-by-block and find diff/merge blocks."""
    pad_a = pad_md(data_a, big_endian_len)
    pad_b = pad_md(data_b, big_endian_len)
    if len(pad_a) != len(pad_b):
        raise ValueError(f"padded lengths differ: {len(pad_a)} vs {len(pad_b)}")
    mv_a, mv_b = memoryview(pad_a), memoryview(pad_b)
    cv_a = cv_b = iv
    first_diff_blk = None
    merge_blk = None
    n_blks = len(pad_a) // 64
    for idx in range(n_blks):
        blk_a = mv_a[idx * 64 : (idx + 1) * 64]
        blk_b = mv_b[idx * 64 : (idx + 1) * 64]
        same_blk = blk_a == blk_b
        if same_blk and cv_a == cv_b:
            cv_a = cv_b = compress_fn(cv_a, blk_a)
        else:
            cv_a = compress_fn(cv_a, blk_a)
            cv_b = compress_fn(cv_b, blk_b)
        if first_diff_blk is None and not same_blk:
            first_diff_blk = idx
        if first_diff_blk is not None:
            if merge_blk is None:
                if cv_a == cv_b:
                    merge_blk = idx
            elif cv_a != cv_b:
                raise ValueError(f"chaining states diverged at block {idx} after merging at {merge_blk}")
    return {
        "cv_a": cv_a,
        "cv_b": cv_b,
        "first_diff_blk": first_diff_blk,
        "merge_blk": merge_blk,
        "total_blks": n_blks,
    }


def crypto_self_tests() -> None:
    """Verify reference MD5, SHA-0, and SHA-1 against standard test vectors."""
    checks = (
        (sha0_hex(b""), "f96cea198ad1dd5617ac084a3d92c6107708c0ef", "SHA-0('')"),
        (sha0_hex(b"abc"), "0164b8a914cd2a5e74c4f7ff082c4d97f1edf880", "SHA-0('abc')"),
        (sha1_hex(b"abc"), hashlib.sha1(b"abc").hexdigest(), "SHA-1('abc')"),
        (md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e", "MD5('')"),
        (md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72", "MD5('abc')"),
        (md5_hex(b"message digest"), "f96b697d7cb7938d525a2f31aaf161d0", "MD5('message digest')"),
    )
    for got, expected, name in checks:
        if got != expected:
            raise RuntimeError(f"self-test failed for {name}: {got} != {expected}")
    if sha0_hex(b"abc") == hashlib.sha1(b"abc").hexdigest():
        raise RuntimeError("SHA-0 implementation unexpectedly matched SHA-1")
