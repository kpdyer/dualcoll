#!/usr/bin/env python3
"""End-to-end pure-CPU pipeline for fresh MD5 || SHA-0 colliding PDFs."""
import argparse
import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
BUILD_DIR = os.path.join(REPO_ROOT, "build")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from hash_primitives import crypto_self_tests, md5_cv_bytes, sha0_compress_block
from merge_identical_suffix import (
    BridgeDaemon,
    EvalDaemon,
    Md5CpuDaemon,
    RerandCpuDaemon,
    available_cpu_count,
    solve_md5_suffix,
    table_paths,
)
from pdf_format import assemble_pair, make_prefix
from verify import verify_pair

SHA0_BIN = os.path.join(BUILD_DIR, "sha0_dvstar_cpu")


def _pow2(x: float) -> str:
    return f"2^{math.log2(x):.2f}" if x and x > 0 else "2^0"


def main():
    crypto_self_tests()
    ncpu = available_cpu_count()

    ap = argparse.ArgumentParser(description="Generate visually distinct MD5 || SHA-0 colliding PDFs on CPU")
    ap.add_argument("--nonce", default="CPU09001")
    ap.add_argument("--seed", type=int, default=9101)
    ap.add_argument("--randomize-run", action="store_true")
    ap.add_argument("--table-prefix", default="default")
    ap.add_argument("--cpus", type=int, default=ncpu)
    ap.add_argument("--sha0-ap1", type=int, default=3)
    ap.add_argument("--sha0-inner", type=int, default=16384)
    ap.add_argument("--sha0-max-s", type=int, default=180)
    ap.add_argument("--eval-refine-k", type=int, default=8)
    ap.add_argument("--rerand-slice-s", type=float, default=0.85)
    ap.add_argument("--rerand-max-slices", type=int, default=3)
    ap.add_argument("--ensure-tables", action="store_true", help="Build missing or stale lookup tables before Stage 1")
    ap.add_argument("--no-poppler", action="store_true", help="Skip Poppler PDF rendering checks at step 4")
    ap.add_argument("--out-a", default=os.path.join(OUTPUT_DIR, "doc_a.pdf"))
    ap.add_argument("--out-b", default=os.path.join(OUTPUT_DIR, "doc_b.pdf"))
    ap.add_argument("--render-dir", default="")
    args = ap.parse_args()

    if args.cpus < 1:
        ap.error("--cpus must be positive")
    if not os.path.isfile(SHA0_BIN):
        raise FileNotFoundError(f"missing solver binary {SHA0_BIN} (run: make all tables)")
    if args.randomize_run:
        args.nonce = secrets.token_urlsafe(6)
        args.seed = secrets.randbits(48) or 1

    cpus = args.cpus
    sat_threads = min(16, cpus)
    bridge_workers = min(60, cpus)
    t_all0 = time.monotonic()
    if args.ensure_tables:
        make_bin = os.environ.get("MAKE", "make")
        subprocess.run(
            [make_bin, "--no-print-directory", f"TABLE_PREFIX={args.table_prefix}", f"NPROCS={cpus}", "tables"],
            cwd=REPO_ROOT,
            check=True,
        )
    paths = table_paths(args.table_prefix)

    print(f"[start] MD5 || SHA-0 PDFs | nonce={args.nonce} seed={args.seed} cpus={cpus}", flush=True)
    prefix_bytes, sha0_cv0 = make_prefix(args.nonce)
    sha0_cv0_hex = "".join(f"{x:08x}" for x in sha0_cv0)

    print("[1/4] SHA-0 two-block collision...", flush=True)
    t_s1 = time.monotonic()
    sha0_cmd = [
        SHA0_BIN, "--level", "--progress",
        "--cv", sha0_cv0_hex,
        "--seed", str(args.seed),
        "--w9-marker",
        "--ap1-race", "1",
        "--ap1-grace-ms", "1200",
        "--max-ap1", str(args.sha0_ap1),
        "--threads", str(sat_threads),
        "--search-threads", str(cpus),
        "--inner", str(args.sha0_inner),
        "--max-s", str(args.sha0_max_s),
    ]
    sha0_err_f = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    try:
        sha0_proc = subprocess.Popen(sha0_cmd, stdout=subprocess.PIPE, stderr=sha0_err_f, text=True, bufsize=1)
    except Exception:
        sha0_err_f.close()
        raise

    daemons, errs = {}, {}
    daemons_lock = threading.Lock()
    cancelled = False

    def _start(name, fn):
        try:
            obj = fn()
        except Exception as exc:
            with daemons_lock:
                errs[name] = exc
            return
        close_now = False
        with daemons_lock:
            if cancelled:
                close_now = True
            else:
                daemons[name] = obj
        if close_now:
            try:
                obj.close()
            except Exception:
                pass

    init_threads = [
        threading.Thread(
            target=_start,
            args=("eval", lambda: EvalDaemon(paths["eval"], paths["dnodes"], 29.5, 4.0, sat_threads, args.eval_refine_k)),
            daemon=True,
        ),
        threading.Thread(
            target=_start,
            args=("rerand", lambda: RerandCpuDaemon(paths["a5"], paths["d10"], cpus)),
            daemon=True,
        ),
        threading.Thread(target=_start, args=("bridge", lambda: BridgeDaemon(bridge_workers)), daemon=True),
        threading.Thread(target=_start, args=("md5", lambda: Md5CpuDaemon(cpus)), daemon=True),
    ]
    for th in init_threads:
        th.start()

    try:
        sha0_rec = None
        for ln in sha0_proc.stdout:
            if ln.startswith("PROGRESS "):
                rec = json.loads(ln[len("PROGRESS ") :])
                if rec.get("phase") == "done" and rec.get("found"):
                    print(
                        f"  block {rec['block']}  cdcl={rec['cdcl_s']:.2f}s search={rec['search_s']:.2f}s "
                        f"steps={_pow2(rec.get('steps', 0))}",
                        flush=True,
                    )
            elif ln.startswith("LEVEL_JSON "):
                sha0_rec = json.loads(ln[len("LEVEL_JSON ") :])
        sha0_rc = sha0_proc.wait()
        stage1_s = time.monotonic() - t_s1
        if sha0_rc != 0 or not sha0_rec or not sha0_rec.get("ok"):
            sha0_err_f.flush()
            sha0_err_f.seek(max(0, sha0_err_f.tell() - 500))
            sha0_stderr = sha0_err_f.read().strip()
            raise RuntimeError(f"Stage 1 SHA-0 failed (rc={sha0_rc}): {sha0_stderr}")

        ba = bytes.fromhex(sha0_rec["a_hex"])
        bb = bytes.fromhex(sha0_rec["b_hex"])
        cva = sha0_compress_block(sha0_compress_block(tuple(sha0_cv0), ba[:64]), ba[64:])
        cvb = sha0_compress_block(sha0_compress_block(tuple(sha0_cv0), bb[:64]), bb[64:])
        if cva != cvb or "".join(f"{x:08x}" for x in cva) != sha0_rec["next_cv"]:
            raise RuntimeError("SHA-0 collision verification failed")
        if ba[37:39] != b"\xff\xfe" or bb[37:39] != b"\xff\xfe":
            raise RuntimeError("SHA-0 leaves missing JPEG COM#2 marker")

        sha0_ce = float(sha0_rec.get("sha0_ce", 0.0))
        print(f"  SHA-0 fork ready in {stage1_s:.2f}s ({_pow2(sha0_ce)} evals)", flush=True)

        for th in init_threads:
            th.join()
        if errs:
            raise RuntimeError(f"daemon init failed: {errs}")

        print("[2/4] MD5 rerandomization and plan + [3/4] MD5 cleanup blocks...", flush=True)
        H1_0 = md5_cv_bytes(prefix_bytes + ba)
        H2_0 = md5_cv_bytes(prefix_bytes + bb)
        rerand, elim_bytes, md5_stats = solve_md5_suffix(
            H1_0,
            H2_0,
            seed=args.seed,
            table_prefix=args.table_prefix,
            threads=cpus,
            eval_threads=sat_threads,
            bridge_workers=bridge_workers,
            md5_threads=cpus,
            rerand_slice_s=args.rerand_slice_s,
            rerand_max_slices=args.rerand_max_slices,
            eval_refine_k=args.eval_refine_k,
            daemons=daemons,
        )
    finally:
        with daemons_lock:
            cancelled = True
        if sha0_proc.poll() is None:
            sha0_proc.kill()
            sha0_proc.wait()
        if not sha0_err_f.closed:
            sha0_err_f.close()
        for th in init_threads:
            if th.is_alive():
                th.join(timeout=2)
        with daemons_lock:
            to_close = list(daemons.values())
            daemons.clear()
        for obj in to_close:
            try:
                obj.close()
            except Exception:
                pass

    print("[4/4] Assemble and verify PDFs...", flush=True)
    t_s4 = time.monotonic()
    assemble_pair(prefix_bytes, ba, bb, rerand, elim_bytes, args.out_a, args.out_b)
    check_poppler = not args.no_poppler
    if check_poppler and any(shutil.which(t) is None for t in ("pdfinfo", "pdfimages", "pdftoppm")):
        print("  [warn] Poppler tools not found; skipping PDF rendering check (cryptographic and PDF/JPEG structure checks still run)", flush=True)
        check_poppler = False
    ver = verify_pair(
        args.out_a,
        args.out_b,
        other_hash="sha0",
        expected_diff_bytes=34,
        pdf_mode="showcase",
        check_poppler=check_poppler,
        render_dir=args.render_dir or None,
    )
    stage4_s = time.monotonic() - t_s4
    total_s = time.monotonic() - t_all0
    md5_ce = (
        md5_stats["scan_md5_steps"] / 64.0
        + md5_stats["eval_md5_compress_calls"]
        + md5_stats["blocks_exact_md5_steps"] / 64.0
        + 2 * ((len(prefix_bytes) + 128) // 64 + 1 + md5_stats["n_cleanup_blocks"])
    )
    print(
        f"[done] {total_s:.2f}s total (sha0={stage1_s:.2f}s, plan={md5_stats['stage2_s']:.2f}s, "
        f"md5={md5_stats['stage3_s']:.2f}s, verify={stage4_s:.2f}s)",
        flush=True,
    )
    print(f"  MD5     {ver['md5']}", flush=True)
    print(f"  SHA-0   {ver['other_digest']}", flush=True)
    print(f"  SHA-256 {ver['sha256_a'][:16]}... vs {ver['sha256_b'][:16]}...", flush=True)
    print(f"  work    SHA-0 {_pow2(sha0_ce)} | MD5 {_pow2(max(1.0, md5_ce))} evals", flush=True)
    print(f"  files   {args.out_a}  {args.out_b}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
