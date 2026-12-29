#!/usr/bin/env python3
"""Pure-Python verifier for MD5||SHA-0 and MD5||SHA-1 colliding pairs and PDFs."""
import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import shutil
import struct
import subprocess
import sys
import tempfile

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from hash_primitives import (
    MD5_IV,
    SHA0_IV,
    SHA1_IV,
    crypto_self_tests,
    md5_compress_block,
    sha0_compress_block,
    sha0_hex,
    sha1_compress_block,
    trace_pair,
)
from pdf_format import extract_image_stream, validate_pdf_xref_and_eol, walk_jpeg_stream

CHECKED_IN_EXAMPLES = (
    ("md5-sha0-pdfs", "examples/md5-sha0-pdfs/doc_a.pdf", "examples/md5-sha0-pdfs/doc_b.pdf", "sha0", 34, "showcase"),
    ("md5-sha1-shattered-pdfs", "examples/md5-sha1-shattered-pdfs/shattered-md5-1.pdf", "examples/md5-sha1-shattered-pdfs/shattered-md5-2.pdf", "sha1", None, "basic"),
    ("md5-sha1-shattered-prefix", "examples/md5-sha1-shattered-prefix/shattered_a.bin", "examples/md5-sha1-shattered-prefix/shattered_b.bin", "sha1", None, None),
    ("md5-sha1-shambles", "examples/md5-sha1-shambles/shambles_a.bin", "examples/md5-sha1-shambles/shambles_b.bin", "sha1", None, None),
    ("md5-sha0-joux2004", "examples/md5-sha0-joux2004/joux_a.bin", "examples/md5-sha0-joux2004/joux_b.bin", "sha0", None, None),
    ("md5-sha0-wyy2005", "examples/md5-sha0-wyy2005/wyy_a.bin", "examples/md5-sha0-wyy2005/wyy_b.bin", "sha0", None, None),
)


def _check(cond, msg="verification failed"):
    if not cond:
        raise ValueError(msg)


def _read_ppm_p6(path: str) -> tuple:
    with open(path, "rb") as f:
        raw = f.read()
    pos, n, tokens = 0, len(raw), []
    while len(tokens) < 4:
        while pos < n and raw[pos] in b" \t\r\n":
            pos += 1
        if pos < n and raw[pos : pos + 1] == b"#":
            while pos < n and raw[pos] not in b"\r\n":
                pos += 1
            continue
        start = pos
        while pos < n and raw[pos] not in b" \t\r\n":
            pos += 1
        tokens.append(raw[start:pos].decode("ascii"))
    _check(tokens[0] == "P6", f"expected P6 PPM, got {tokens[0]!r}")
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    _check(maxval == 255, f"expected maxval 255, got {maxval}")
    pix = raw[pos + 1 :]
    _check(len(pix) == w * h * 3, f"PPM pixel length mismatch: {len(pix)} != {w * h * 3}")
    return w, h, pix


def _ppm_visual_stats(path_a: str, path_b: str) -> dict:
    wa, ha, pa = _read_ppm_p6(path_a)
    wb, hb, pb = _read_ppm_p6(path_b)
    _check((wa, ha) == (wb, hb), f"rendered dimensions differ: {(wa, ha)} vs {(wb, hb)}")
    n_pix = wa * ha
    diff_exact = 0
    diff_perc = 0
    for i in range(0, len(pa), 3):
        dr = abs(pa[i] - pb[i])
        dg = abs(pa[i + 1] - pb[i + 1])
        db = abs(pa[i + 2] - pb[i + 2])
        if dr or dg or db:
            diff_exact += 1
            if dr >= 10 or dg >= 10 or db >= 10:
                diff_perc += 1
    ban_rows = max(1, int(ha * 0.14))
    ban_pix = wa * ban_rows
    sub_a = pa[: ban_pix * 3]
    sub_b = pb[: ban_pix * 3]
    ban_a = [round(sum(sub_a[c::3]) / ban_pix, 2) for c in range(3)]
    ban_b = [round(sum(sub_b[c::3]) / ban_pix, 2) for c in range(3)]
    return {
        "dims": [wa, ha],
        "diff_pixel_pct": round(100.0 * diff_exact / n_pix, 2),
        "perceptual_diff_pct": round(100.0 * diff_perc / n_pix, 2),
        "banner_rgb_a": ban_a,
        "banner_rgb_b": ban_b,
    }


def _run_cmd(cmd: list) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    _check(proc.returncode == 0, f"{cmd[0]} failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def _verify_pdf_poppler(
    path_a: str,
    path_b: str,
    mode: str,
    xref_a: dict = None,
    xref_b: dict = None,
    render_dir: str = None,
    dpi: int = 144,
) -> dict:
    for tool in ("pdfinfo", "pdfimages", "pdftoppm"):
        _check(shutil.which(tool) is not None, f"missing Poppler tool '{tool}' (pass --no-poppler to skip PDF rendering checks)")

    with tempfile.TemporaryDirectory(prefix="verify_pdf_") as tmpd:
        ppm_a = os.path.join(tmpd, "a")
        ppm_b = os.path.join(tmpd, "b")
        ext_a = os.path.join(tmpd, "ext_a")
        ext_b = os.path.join(tmpd, "ext_b")
        # The Poppler invocations are independent of each other; run them concurrently.
        cmds = {
            "info_a": ["pdfinfo", path_a],
            "info_b": ["pdfinfo", path_b],
            "list_a": ["pdfimages", "-list", path_a],
            "list_b": ["pdfimages", "-list", path_b],
            "ppm_a": ["pdftoppm", "-r", "72", path_a, ppm_a],
            "ppm_b": ["pdftoppm", "-r", "72", path_b, ppm_b],
        }
        if mode == "showcase":
            cmds["ext_a"] = ["pdfimages", "-j", path_a, ext_a]
            cmds["ext_b"] = ["pdfimages", "-j", path_b, ext_b]
        if render_dir:
            os.makedirs(render_dir, exist_ok=True)
            cmds["prev_a"] = ["pdftoppm", "-png", "-r", str(dpi), path_a, os.path.join(render_dir, "preview_a")]
            cmds["prev_b"] = ["pdftoppm", "-png", "-r", str(dpi), path_b, os.path.join(render_dir, "preview_b")]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(cmds)) as pool:
            futures = {key: pool.submit(_run_cmd, cmd) for key, cmd in cmds.items()}
            out = {key: fut.result() for key, fut in futures.items()}

        for path, info, imlist in ((path_a, out["info_a"], out["list_a"]), (path_b, out["info_b"], out["list_b"])):
            pages = info.split("Pages:")[1].splitlines()[0].strip()
            _check(pages == "1", f"{path}: expected 1 PDF page, got {pages!r}")
            _check("jpeg" in imlist.lower(), f"{path}: expected embedded JPEG image")

        vis = _ppm_visual_stats(f"{ppm_a}-1.ppm", f"{ppm_b}-1.ppm")

        if mode == "showcase":
            for ext, xref, label in ((f"{ext_a}-000.jpg", xref_a, "A"), (f"{ext_b}-000.jpg", xref_b, "B")):
                with open(ext, "rb") as f:
                    stream = f.read()
                _check(len(stream) == xref["declared_stream_len"], f"extracted stream {label} length mismatch")
                walk_jpeg_stream(stream, f"extracted JPEG {label}", strict_sof0=True)
            _check(vis["diff_pixel_pct"] > 40.0, f"distinct pixels too low: {vis['diff_pixel_pct']}%")
            _check(vis["perceptual_diff_pct"] > 40.0, f"perceptual distinct pixels too low: {vis['perceptual_diff_pct']}%")
            ban_a, ban_b = vis["banner_rgb_a"], vis["banner_rgb_b"]
            _check(ban_a[1] > ban_a[0] + 15 and ban_a[1] > ban_a[2] + 10, f"Document A banner not green-dominant: {ban_a}")
            _check(ban_b[0] > ban_b[1] + 30 and ban_b[0] > ban_b[2] + 30, f"Document B banner not red-dominant: {ban_b}")
        else:
            _check(vis["diff_pixel_pct"] > 5.0, f"rendered PDFs appear identical ({vis['diff_pixel_pct']}% diff)")

        if render_dir:
            os.replace(os.path.join(render_dir, "preview_a-1.png"), os.path.join(render_dir, "preview_a.png"))
            os.replace(os.path.join(render_dir, "preview_b-1.png"), os.path.join(render_dir, "preview_b.png"))
    return vis


_HASH_FNS = {
    "md5": (MD5_IV, False, md5_compress_block),
    "sha0": (SHA0_IV, True, sha0_compress_block),
    "sha1": (SHA1_IV, True, sha1_compress_block),
}


def _trace_job(name: str, data_a: bytes, data_b: bytes) -> dict:
    iv, big_endian, fn = _HASH_FNS[name]
    return trace_pair(data_a, data_b, iv, big_endian, fn)


def _hex_job(name: str, data: bytes) -> str:
    if name == "sha0":
        return sha0_hex(data)
    return hashlib.new(name, data).hexdigest()


def _run_parallel(*calls):
    """Run (fn, args) jobs in worker processes and return their results in order.

    The pure-Python hash passes are CPU bound and independent, so processes (not threads) are
    needed to overlap them. Falls back to running them one after another if no pool starts.
    """
    try:
        ctx = multiprocessing.get_context("fork") if sys.platform.startswith("linux") else multiprocessing.get_context()
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(calls), mp_context=ctx) as pool:
            futures = [pool.submit(fn, *args) for fn, args in calls]
            return [f.result() for f in futures]
    except (OSError, RuntimeError, ValueError, concurrent.futures.process.BrokenProcessPool):
        return [fn(*args) for fn, args in calls]


def verify_pair(
    path_a: str,
    path_b: str,
    other_hash: str = "sha0",
    expected_diff_bytes: int = None,
    pdf_mode: str = None,
    check_poppler: bool = True,
    render_dir: str = None,
    dpi: int = 144,
) -> dict:
    """Verify full MD5 + partner-hash collision, merge blocks, tamper sensitivity, and optional PDF checks."""
    crypto_self_tests()
    with open(path_a, "rb") as f:
        data_a = f.read()
    with open(path_b, "rb") as f:
        data_b = f.read()

    _check(len(data_a) == len(data_b), f"sizes differ: {len(data_a)} vs {len(data_b)}")
    _check(data_a != data_b, "files are identical")
    diffs = [i for i, (x, y) in enumerate(zip(data_a, data_b)) if x != y]
    if expected_diff_bytes is not None:
        _check(len(diffs) == expected_diff_bytes, f"expected {expected_diff_bytes} differing bytes, got {len(diffs)}")

    sha256_a = hashlib.sha256(data_a).hexdigest()
    sha256_b = hashlib.sha256(data_b).hexdigest()
    _check(sha256_a != sha256_b, "SHA-256 digests unexpectedly equal")

    if other_hash not in ("sha0", "sha1"):
        raise ValueError(f"unsupported --other-hash {other_hash!r}")

    # 1-bit tamper input for both hashes.
    tamper = bytearray(data_a)
    tamper[diffs[0]] ^= 1
    tamper_bytes = bytes(tamper)

    # The three pure-Python passes over the files are independent; run them in parallel.
    md5_tr, other_tr, tamper_other = _run_parallel(
        (_trace_job, ("md5", data_a, data_b)),
        (_trace_job, (other_hash, data_a, data_b)),
        (_hex_job, (other_hash, tamper_bytes)),
    )
    md5_a = struct.pack("<4I", *md5_tr["cv_a"]).hex()
    md5_b = struct.pack("<4I", *md5_tr["cv_b"]).hex()
    _check(md5_a == md5_b == hashlib.md5(data_a).hexdigest() == hashlib.md5(data_b).hexdigest(), f"MD5 mismatch: {md5_a} vs {md5_b}")
    md5_first, md5_merge = md5_tr["first_diff_blk"], md5_tr["merge_blk"]
    _check(md5_first is not None and md5_merge is not None, "MD5 did not diverge and merge")

    other_a = "".join(f"{w:08x}" for w in other_tr["cv_a"])
    other_b = "".join(f"{w:08x}" for w in other_tr["cv_b"])
    if other_hash == "sha1":
        _check(other_a == hashlib.sha1(data_a).hexdigest() == hashlib.sha1(data_b).hexdigest(), "SHA-1 hashlib cross-check failed")
    _check(other_a == other_b, f"{other_hash.upper()} mismatch: {other_a} != {other_b}")
    other_first, other_merge = other_tr["first_diff_blk"], other_tr["merge_blk"]
    _check(other_first is not None and other_merge is not None, f"{other_hash.upper()} did not diverge and merge")

    _check(hashlib.md5(tamper_bytes).hexdigest() != md5_a, "1-bit MD5 tamper check failed")
    _check(tamper_other != other_a, f"1-bit {other_hash.upper()} tamper check failed")

    xref_a = xref_b = None
    if pdf_mode == "showcase":
        xref_a = validate_pdf_xref_and_eol(data_a, os.path.basename(path_a))
        xref_b = validate_pdf_xref_and_eol(data_b, os.path.basename(path_b))
        walk_jpeg_stream(extract_image_stream(data_a, xref_a), os.path.basename(path_a), strict_sof0=True)
        walk_jpeg_stream(extract_image_stream(data_b, xref_b), os.path.basename(path_b), strict_sof0=True)

    visual = None
    if pdf_mode in ("basic", "showcase") and check_poppler:
        visual = _verify_pdf_poppler(path_a, path_b, pdf_mode, xref_a, xref_b, render_dir=render_dir, dpi=dpi)

    return {
        "size_bytes": len(data_a),
        "diff_bytes": len(diffs),
        "md5": md5_a,
        "md5_first_diff_blk": md5_first,
        "md5_merged_blk": md5_merge,
        "other_hash": other_hash,
        "other_digest": other_a,
        "other_first_diff_blk": other_first,
        "other_merged_blk": other_merge,
        "sha256_a": sha256_a,
        "sha256_b": sha256_b,
        "visual": visual,
    }


def _print_result(label: str, res: dict) -> None:
    other = res["other_hash"].upper()
    vis = res["visual"]
    vis_txt = f" | visual diff={vis['diff_pixel_pct']}%" if vis else ""
    print(
        f"PASS {label:25s} ({res['size_bytes']:>7,d} B, {res['diff_bytes']:>3d} diff B) | "
        f"MD5 {res['md5']} [blk {res['md5_first_diff_blk']}->{res['md5_merged_blk']}] | "
        f"{other:5s} {res['other_digest']} [blk {res['other_first_diff_blk']}->{res['other_merged_blk']}]{vis_txt}"
    )


def verify_multicollision(witness_path: str, materialize_dir: str = None) -> dict:
    """Verify a chained MD5 || SHA-0 multicollision witness across all 2^r messages."""
    crypto_self_tests()
    with open(witness_path) as f:
        data = json.load(f)
    prefix = bytes.fromhex(data["prefix_hex"])
    levels = data["levels"]
    n_levels = len(levels)
    n_msgs = 1 << n_levels
    _check(len(prefix) % 64 == 0 and n_levels >= 1, "invalid multicollision prefix or level count")

    # Inductive SHA-0 proof over all 2^r messages.
    sha0_cv = SHA0_IV
    for off in range(0, len(prefix), 64):
        sha0_cv = sha0_compress_block(sha0_cv, prefix[off : off + 64])
    parts = []
    for idx, lw in enumerate(levels):
        x = bytes.fromhex(lw["x_hex"])
        y = bytes.fromhex(lw["y_hex"])
        suf = bytes.fromhex(lw["suffix_hex"])
        _check(len(x) == len(y) and len(x) % 64 == 0 and len(suf) % 64 == 0 and x != y, f"level {idx}: bad block geometry")
        cva = cvb = sha0_cv
        for off in range(0, len(x), 64):
            cva = sha0_compress_block(cva, x[off : off + 64])
            cvb = sha0_compress_block(cvb, y[off : off + 64])
        _check(cva == cvb, f"level {idx}: SHA-0 fork mismatch")
        for off in range(0, len(suf), 64):
            cva = sha0_compress_block(cva, suf[off : off + 64])
        sha0_cv = cva
        parts.append((x, y, suf))

    if materialize_dir:
        os.makedirs(materialize_dir, exist_ok=True)
    md5_set, sha256_set = set(), set()
    first_msg = last_msg = None
    for mask in range(n_msgs):
        chunks = [prefix]
        for lvl in range(n_levels):
            x, y, suf = parts[lvl]
            chunks.append(y if ((mask >> lvl) & 1) else x)
            chunks.append(suf)
        msg = b"".join(chunks)
        if mask == 0:
            first_msg = msg
        elif mask == n_msgs - 1:
            last_msg = msg
        md5_set.add(hashlib.md5(msg).hexdigest())
        sha256_set.add(hashlib.sha256(msg).hexdigest())
        if materialize_dir:
            with open(os.path.join(materialize_dir, f"msg_{mask:04d}.bin"), "wb") as f:
                f.write(msg)

    _check(len(md5_set) == 1, f"multicollision MD5 mismatch: {len(md5_set)} distinct digests")
    _check(len(sha256_set) == n_msgs, f"multicollision SHA-256 collision: {len(sha256_set)}/{n_msgs}")
    common_md5 = next(iter(md5_set))
    expected_md5 = data["summary"]["common_md5"]
    expected_sha0 = data["summary"]["common_sha0"]
    _check(common_md5 == expected_md5, f"multicollision MD5 != summary: {common_md5} != {expected_md5}")
    _check(sha0_hex(first_msg) == sha0_hex(last_msg) == expected_sha0, "multicollision SHA-0 boundary mismatch")

    tamper = bytearray(first_msg)
    tamper[len(prefix)] ^= 1
    tamper_bytes = bytes(tamper)
    _check(hashlib.md5(tamper_bytes).hexdigest() != common_md5, "multicollision 1-bit MD5 tamper failed")
    _check(sha0_hex(tamper_bytes) != expected_sha0, "multicollision 1-bit SHA-0 tamper failed")

    return {
        "n_messages": n_msgs,
        "message_bytes": len(first_msg),
        "md5": common_md5,
        "sha0": expected_sha0,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Verify MD5||SHA-0 and MD5||SHA-1 colliding pairs (defaults to all checked-in examples)")
    ap.add_argument("files", nargs="*", help="Optional pair: FILE_A FILE_B (omit to verify all checked-in examples/)")
    ap.add_argument("--other-hash", choices=["sha0", "sha1"], default="sha0")
    ap.add_argument("--pdf", choices=["none", "basic", "showcase"], default=None)
    ap.add_argument("--expected-diff-bytes", type=int, default=None)
    ap.add_argument("--no-poppler", action="store_true", help="Skip Poppler pdfinfo/pdfimages/pdftoppm checks")
    ap.add_argument("--render-dir", default=None, help="Optional directory for rendered preview_{a,b}.png")
    ap.add_argument("--materialize-mc-dir", default=None, help="Optional directory to write all 1,024 multicollision .bin files")
    ap.add_argument("--dpi", type=int, default=144)
    args = ap.parse_args(argv)

    if not args.files:
        for name, rel_a, rel_b, other_hash, exp_diff, pdf_mode in CHECKED_IN_EXAMPLES:
            res = verify_pair(
                os.path.join(REPO_ROOT, rel_a),
                os.path.join(REPO_ROOT, rel_b),
                other_hash=other_hash,
                expected_diff_bytes=exp_diff,
                pdf_mode=pdf_mode,
                check_poppler=not args.no_poppler,
            )
            _print_result(name, res)
        mc_path = os.path.join(REPO_ROOT, "examples", "md5-sha0-multicollision", "chain_1024.json")
        mc = verify_multicollision(mc_path, materialize_dir=args.materialize_mc_dir)
        print(
            f"PASS {'md5-sha0-multicollision':25s} ({mc['message_bytes']:>7,d} B x {mc['n_messages']:,d}) | "
            f"MD5 {mc['md5']} | SHA0  {mc['sha0']} | {mc['n_messages']:,d} unique SHA-256"
        )
        print(f"Verified all {len(CHECKED_IN_EXAMPLES)} checked-in collision pairs and the {mc['n_messages']:,d}-message multicollision.")
        return

    if len(args.files) != 2:
        ap.error("provide either no files (to check all examples/) or exactly two files: FILE_A FILE_B")

    pdf_mode = None if args.pdf == "none" else args.pdf
    if pdf_mode is None and args.files[0].lower().endswith(".pdf"):
        pdf_mode = "showcase" if args.other_hash == "sha0" else "basic"
    res = verify_pair(
        args.files[0],
        args.files[1],
        other_hash=args.other_hash,
        expected_diff_bytes=args.expected_diff_bytes,
        pdf_mode=pdf_mode,
        check_poppler=not args.no_poppler,
        render_dir=args.render_dir,
        dpi=args.dpi,
    )
    _print_result(f"{os.path.basename(args.files[0])}/{os.path.basename(args.files[1])}", res)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
