#!/usr/bin/env python3
"""Generate a chained r-level (2^r-message) MD5 || SHA-0 multicollision.

At each level l = 0..r-1, starting from the shared chaining values (md5_cv, sha0_cv):
  1. Find two distinct 128-byte blocks (X_l, Y_l) that collide in SHA-0 from sha0_cv.
  2. Call solve_md5_suffix() to find identical blocks S_l = R_l || B_{l,1} || ... || B_{l,m_l}
     such that MD5(X_l || S_l) == MD5(Y_l || S_l).
  3. Verify both hashes match and advance (md5_cv, sha0_cv) to the next level.

Every choice vector b in {0, 1}^r yields a distinct equal-length message with
identical MD5 and SHA-0 digests and distinct SHA-256 digests.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
BUILD_DIR = os.path.join(REPO_ROOT, "build")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from hash_primitives import (
    MD5_IV,
    SHA0_IV,
    crypto_self_tests,
    md5_compress_block,
    sha0_compress_block,
    sha0_hex,
)
from merge_identical_suffix import (
    BridgeDaemon,
    EvalDaemon,
    Md5CpuDaemon,
    RerandCpuDaemon,
    available_cpu_count,
    save_json_atomic,
    solve_md5_suffix,
    table_paths,
)

SHA0_BIN = os.path.join(BUILD_DIR, "sha0_dvstar_cpu")
DEFAULT_PREFIX = b"MD5||SHA-0 1024-way multicollision (10 chained levels)\n".ljust(64, b" ")
DEFAULT_OUT = os.path.join(REPO_ROOT, "output", "chain_1024.json")


def _u64(x: int) -> int:
    return x & 0xFFFFFFFFFFFFFFFF


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.startswith("model name"):
                    return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


class Sha0TreeDaemon:
    def __init__(self, threads=16, search_threads=16, inner=16384, ap1=3, ap1_race=1, ap1_grace_ms=1200, max_s=300):
        if not os.path.isfile(SHA0_BIN):
            raise FileNotFoundError(f"missing solver binary {SHA0_BIN} (run: make all tables)")
        cmd = [
            SHA0_BIN, "--tree-daemon",
            "--ap1-race", str(ap1_race),
            "--max-ap1", str(ap1),
            "--ap1-grace-ms", str(ap1_grace_ms),
            "--threads", str(threads),
            "--search-threads", str(search_threads),
            "--inner", str(inner),
            "--max-s", str(max_s),
        ]
        self._err_f = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        try:
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._err_f, text=True, bufsize=1,
            )
        except Exception:
            self._err_f.close()
            raise
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("DAEMON_READY"):
            err = self._err_tail()
            self.close()
            raise RuntimeError(f"sha0_dvstar_cpu daemon failed: {ready!r} | {err}")
        self.ready_line = ready

    def _err_tail(self, limit: int = 400) -> str:
        if self._err_f is None or self._err_f.closed:
            return ""
        try:
            self._err_f.flush()
            pos = self._err_f.tell()
            self._err_f.seek(max(0, pos - limit))
            return self._err_f.read().strip()
        except Exception:
            return ""

    def solve_level(self, cv_hex: str, seed: int, max_s: float = 300.0) -> tuple:
        t0 = time.monotonic()
        self.proc.stdin.write(f"LEVEL {cv_hex} {_u64(seed)} 0 {max_s:.1f}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline().strip()
        dt = time.monotonic() - t0
        if not ln.startswith("LEVEL_JSON "):
            raise RuntimeError(f"sha0_dvstar_cpu bad response: {ln!r} | {self._err_tail()}")
        return json.loads(ln[len("LEVEL_JSON "):]), dt

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if getattr(self, "_err_f", None) is not None and not self._err_f.closed:
            self._err_f.close()


def _chain_bytes(cv: tuple, data: bytes, compress_fn) -> tuple:
    if len(data) % 64 != 0:
        raise ValueError(f"expected multiple of 64 bytes, got {len(data)}")
    cur = tuple(cv)
    for off in range(0, len(data), 64):
        cur = compress_fn(cur, data[off : off + 64])
    return cur


def main():
    crypto_self_tests()
    ncpu = available_cpu_count()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", type=int, default=10, help="number of chained fork levels r (gives 2^r messages)")
    ap.add_argument("--seed", type=int, default=202612)
    ap.add_argument("--threads", type=int, default=min(16, ncpu))
    ap.add_argument("--table-prefix", default="default")
    ap.add_argument("--prefix-ascii", default="", help="optional custom prefix (space-padded to 64 B blocks)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--rerand-slice-s", type=float, default=0.85)
    ap.add_argument("--rerand-max-slices", type=int, default=3)
    ap.add_argument("--eval-refine-k", type=int, default=8)
    ap.add_argument("--eval-preselect-k", type=int, default=128)
    ap.add_argument("--eval-pen-w", type=float, default=4.0)
    ap.add_argument("--tail-max-tgts", type=int, default=8)
    ap.add_argument("--tail-min-exp-s48", type=float, default=6.0e7)
    ap.add_argument("--bridge-s", type=float, default=0.09)
    ap.add_argument("--md5-rate", type=float, default=4.50e8)
    ap.add_argument("--max-c-soft", type=float, default=29.5)
    args = ap.parse_args()

    if not (1 <= args.levels <= 20):
        ap.error("--levels must be in [1, 20]")
    if args.prefix_ascii:
        raw_p = args.prefix_ascii.encode("utf-8")
        rem = len(raw_p) % 64
        prefix = raw_p + (b" " * (64 - rem) if rem else b"")
    else:
        prefix = DEFAULT_PREFIX

    paths = table_paths(args.table_prefix)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    t_all0 = time.monotonic()
    sha0_cv = _chain_bytes(SHA0_IV, prefix, sha0_compress_block)
    md5_cv = _chain_bytes(MD5_IV, prefix, md5_compress_block)
    levels_witness = []
    level_metrics = []
    sha0_d = None
    daemons = {}

    try:
        sha0_d = Sha0TreeDaemon(threads=args.threads, search_threads=args.threads)
        daemons["eval"] = EvalDaemon(
            paths["eval"], paths["dnodes"], args.max_c_soft, args.eval_pen_w,
            args.threads, args.eval_refine_k, args.eval_preselect_k,
            args.bridge_s, args.md5_rate,
        )
        daemons["rerand"] = RerandCpuDaemon(paths["a5"], paths["d10"], args.threads)
        daemons["bridge"] = BridgeDaemon(args.threads)
        daemons["md5"] = Md5CpuDaemon(args.threads)
        init_s = time.monotonic() - t_all0
        print(f"[daemons ready] {init_s:.2f}s | {sha0_d.ready_line}", flush=True)

        for lvl in range(args.levels):
            t_lvl0 = time.monotonic()
            lvl_seed = _u64(args.seed * 1000003 + lvl * 10007 + 1)
            cv_hex = "".join(f"{x:08x}" for x in sha0_cv)

            s_rec, sha0_wall_s = sha0_d.solve_level(cv_hex, lvl_seed, 300.0)
            if not s_rec.get("ok"):
                raise RuntimeError(f"level {lvl} SHA-0 failed: {s_rec}")
            x = bytes.fromhex(s_rec["a_hex"])
            y = bytes.fromhex(s_rec["b_hex"])
            if len(x) != 128 or len(y) != 128 or x == y:
                raise RuntimeError(f"level {lvl} bad SHA-0 block pair")
            if _chain_bytes(sha0_cv, x, sha0_compress_block) != _chain_bytes(sha0_cv, y, sha0_compress_block):
                raise RuntimeError(f"level {lvl} SHA-0 chaining mismatch")

            h1_0 = _chain_bytes(md5_cv, x, md5_compress_block)
            h2_0 = _chain_bytes(md5_cv, y, md5_compress_block)
            rerand, elim_bytes, stats = solve_md5_suffix(
                list(h1_0),
                list(h2_0),
                seed=lvl_seed,
                table_prefix=args.table_prefix,
                threads=args.threads,
                eval_threads=args.threads,
                bridge_workers=args.threads,
                md5_threads=args.threads,
                rerand_slice_s=args.rerand_slice_s,
                rerand_max_slices=args.rerand_max_slices,
                eval_refine_k=args.eval_refine_k,
                eval_preselect_k=args.eval_preselect_k,
                eval_pen_w=args.eval_pen_w,
                tail_max_tgts=args.tail_max_tgts,
                tail_min_exp_s48=args.tail_min_exp_s48,
                bridge_s=args.bridge_s,
                md5_rate=args.md5_rate,
                max_c_soft=args.max_c_soft,
                daemons=daemons,
            )
            suffix = rerand + elim_bytes
            md5_next_a = _chain_bytes(md5_cv, x + suffix, md5_compress_block)
            md5_next_b = _chain_bytes(md5_cv, y + suffix, md5_compress_block)
            if md5_next_a != md5_next_b:
                raise RuntimeError(f"level {lvl} MD5 chaining mismatch")
            sha0_next_a = _chain_bytes(sha0_cv, x + suffix, sha0_compress_block)
            sha0_next_b = _chain_bytes(sha0_cv, y + suffix, sha0_compress_block)
            if sha0_next_a != sha0_next_b:
                raise RuntimeError(f"level {lvl} SHA-0 suffix mismatch")

            lvl_wall_s = time.monotonic() - t_lvl0
            sha0_steps = int(s_rec.get("sha0_steps", 0))
            sha0_ce = sha0_steps / 80.0
            md5_ce = (
                stats["scan_md5_steps"] / 64.0
                + stats["eval_md5_compress_calls"]
                + stats["blocks_exact_md5_steps"] / 64.0
                + 2 * (2 + 1 + stats["n_cleanup_blocks"])
            )
            levels_witness.append({"index": lvl, "x_hex": x.hex(), "y_hex": y.hex(), "suffix_hex": suffix.hex()})
            sha0_b1_s = float(s_rec.get("search_b1_s", 0.0))
            sha0_b2_s = float(s_rec.get("search_b2_s", 0.0))
            rec = {
                "level": lvl,
                "wall_s": round(lvl_wall_s, 3),
                "sha0_wall_s": round(sha0_wall_s, 3),
                "sha0_cdcl_s": round(float(s_rec.get("cdcl_b1_s", 0.0)) + float(s_rec.get("cdcl_b2_s", 0.0)), 3),
                "sha0_search_s": round(sha0_b1_s + sha0_b2_s, 3),
                "sha0_n_t1_b1": int(s_rec.get("n_t1_b1", 0)),
                "sha0_n_t1_b2": int(s_rec.get("n_t1_b2", 0)),
                "sha0_steps": sha0_steps,
                "sha0_ce": round(sha0_ce),
                "sha0_log2_ce": round(math.log2(sha0_ce), 2) if sha0_ce > 0 else None,
                "stage2_s": round(stats["stage2_s"], 3),
                "stage3_s": round(stats["stage3_s"], 3),
                "md5_bridge_s": round(stats["stage3_bridge_s"], 3),
                "md5_search_s": round(stats["stage3_md5_s"], 3),
                "md5_scan_steps": int(stats["scan_md5_steps"]),
                "md5_eval_calls": int(stats["eval_md5_compress_calls"]),
                "md5_elim_steps": int(stats["blocks_exact_md5_steps"]),
                "md5_step48": int(stats["blocks_step48"]),
                "md5_ce": round(md5_ce),
                "md5_log2_ce": round(math.log2(md5_ce), 2) if md5_ce > 0 else None,
                "added_blocks": 1 + stats["n_cleanup_blocks"],
                "plan_max_cost": stats["plan_max_cost"],
                "retries": stats["retries"],
                "sha0_cv_after": "".join(f"{w:08x}" for w in sha0_next_a),
                "md5_cv_after": "".join(f"{w:08x}" for w in md5_next_a),
            }
            level_metrics.append(rec)
            print(
                f"[lvl {lvl:2d}/{args.levels}] {lvl_wall_s:6.2f}s | sha0={sha0_wall_s:5.2f}s | "
                f"md5={stats['stage2_s'] + stats['stage3_s']:5.2f}s blks={rec['added_blocks']}",
                flush=True,
            )
            sha0_cv = sha0_next_a
            md5_cv = md5_next_a
    finally:
        if sha0_d is not None:
            sha0_d.close()
        for obj in daemons.values():
            try:
                obj.close()
            except Exception:
                pass

    total_wall_s = time.monotonic() - t_all0
    n_msgs = 1 << args.levels
    parts = [(bytes.fromhex(lw["x_hex"]), bytes.fromhex(lw["y_hex"]), bytes.fromhex(lw["suffix_hex"])) for lw in levels_witness]
    md5_set, sha256_set = set(), set()
    first_msg = last_msg = None
    for mask in range(n_msgs):
        chunks = [prefix]
        for lvl in range(args.levels):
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
    if len(md5_set) != 1 or len(sha256_set) != n_msgs:
        raise RuntimeError(f"multicollision digest check failed: md5={len(md5_set)} sha256={len(sha256_set)}")
    common_md5 = next(iter(md5_set))
    common_sha0 = sha0_hex(first_msg)
    if sha0_hex(last_msg) != common_sha0:
        raise RuntimeError("boundary SHA-0 mismatch")

    lvl_walls = [m["wall_s"] for m in level_metrics]
    tot_sha0_ce = sum(m["sha0_ce"] for m in level_metrics)
    tot_md5_ce = sum(m["md5_ce"] for m in level_metrics)
    payload = {
        "version": 1,
        "seed": args.seed,
        "environment": {
            "cpu_model": _cpu_model(),
            "threads": args.threads,
        },
        "prefix_hex": prefix.hex(),
        "levels": levels_witness,
        "summary": {
            "n_levels": args.levels,
            "n_messages": n_msgs,
            "message_bytes": len(first_msg),
            "daemon_init_s": round(init_s, 3),
            "chain_wall_s": round(total_wall_s - init_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "per_level_wall_s": {
                "mean": round(statistics.mean(lvl_walls), 2),
                "median": round(statistics.median(lvl_walls), 2),
                "min": round(min(lvl_walls), 2),
                "max": round(max(lvl_walls), 2),
            },
            "total_sha0_wall_s": round(sum(m["sha0_wall_s"] for m in level_metrics), 3),
            "total_sha0_cdcl_s": round(sum(m["sha0_cdcl_s"] for m in level_metrics), 3),
            "total_sha0_search_s": round(sum(m["sha0_search_s"] for m in level_metrics), 3),
            "total_stage2_s": round(sum(m["stage2_s"] for m in level_metrics), 3),
            "total_md5_bridge_s": round(sum(m["md5_bridge_s"] for m in level_metrics), 3),
            "total_md5_search_s": round(sum(m["md5_search_s"] for m in level_metrics), 3),
            "total_sha0_ce": tot_sha0_ce,
            "total_sha0_log2_ce": round(math.log2(tot_sha0_ce), 2),
            "total_md5_ce": tot_md5_ce,
            "total_md5_log2_ce": round(math.log2(tot_md5_ce), 2),
            "total_added_blocks": sum(m["added_blocks"] for m in level_metrics),
            "common_md5": common_md5,
            "common_sha0": common_sha0,
            "sha256_msg_0": hashlib.sha256(first_msg).hexdigest(),
            "sha256_msg_last": hashlib.sha256(last_msg).hexdigest(),
            "distinct_sha256_count": len(sha256_set),
        },
        "level_metrics": level_metrics,
    }
    save_json_atomic(args.out, payload)
    print(f"[done] {n_msgs}-way multicollision in {total_wall_s:.2f}s | MD5={common_md5} | SHA0={common_sha0} | wrote {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
