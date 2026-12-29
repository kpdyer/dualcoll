#!/usr/bin/env python3
"""Merge two MD5 chaining values with an identical suffix (MD5 type-3 collision).

Given two equal-length, 64-byte-aligned prefixes A and B that already collide
under another iterated hash (SHA-1, SHA-0, ...), find an identical suffix
R || B_1 || ... || B_m with MD5(A || suffix) == MD5(B || suffix). Because every
appended byte is identical, the partner hash stays collided.

Example:
    python3 scripts/merge_identical_suffix.py \
        --prefix-a prefix_a.bin --prefix-b prefix_b.bin \
        --other-hash sha1 --tag example --out-dir output/merge
"""
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
BUILD_DIR = os.path.join(REPO_ROOT, "build")
OUTPUT_DIR = os.path.join(REPO_ROOT, "output")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from hash_primitives import (
    M32,
    MD5_IV,
    SHA0_IV,
    SHA1_IV,
    crypto_self_tests,
    md5_compress_block,
    md5_compress_words,
    md5_cv_bytes,
    sha0_compress_block,
    sha0_hex,
    sha1_compress_block,
    trace_pair,
)

EVAL_BIN = os.path.join(BUILD_DIR, "eval_cleanup")
RERAND_BIN = os.path.join(BUILD_DIR, "m_rerand_cpu")
BRIDGE_BIN = os.path.join(BUILD_DIR, "md5_bridge_daemon")
MD5_CPU_BIN = os.path.join(BUILD_DIR, "solve_block_cpu")


def _check(cond, msg="invariant failed"):
    if not cond:
        raise ValueError(msg)


def available_cpu_count() -> int:
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        count = process_cpu_count()
        if count:
            return max(1, count)
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def hx(words) -> list:
    return [f"{w & M32:08x}" for w in words]


def sub4(a, b) -> tuple:
    return tuple((y - x) & M32 for x, y in zip(a, b))


def invariant(H1, H2, W) -> tuple:
    return tuple((H2[i] - H1[i] + sum(w[i] for w in W)) & M32 for i in range(4))


def save_json_atomic(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def table_paths(table_prefix: str = "default") -> dict:
    if not table_prefix or not table_prefix.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"invalid table prefix: {table_prefix!r}")
    paths = {
        "a5": os.path.join(BUILD_DIR, f"a_table_{table_prefix}.bin"),
        "d10": os.path.join(BUILD_DIR, f"d_table_{table_prefix}.bin"),
        "dnodes": os.path.join(BUILD_DIR, f"d_nodes_{table_prefix}.bin"),
        "eval": os.path.join(BUILD_DIR, f"eval_tables_{table_prefix}.bin"),
    }
    missing = [p for p in paths.values() if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError("missing table files (run: make all tables): " + ", ".join(missing))
    return paths


class _LineDaemon:
    def __init__(self, cmd: list, name: str):
        if not os.path.isfile(cmd[0]):
            raise FileNotFoundError(f"missing solver binary {cmd[0]} (run: make all tables)")
        self._err_f = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        try:
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err_f, text=True, bufsize=1
            )
        except Exception:
            self._err_f.close()
            raise
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("DAEMON_READY"):
            err = self._err_tail()
            self.close()
            raise RuntimeError(f"{name} failed: {ready!r} | {err}")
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


class EvalDaemon(_LineDaemon):
    def __init__(
        self,
        tables: str,
        dnodes: str,
        max_c_soft: float = 29.5,
        pen_w: float = 4.0,
        threads: int = 8,
        refine_k: int = 8,
        preselect_k: int = 128,
        bridge_s: float = 0.09,
        md5_rate: float = 4.50e8,
    ):
        super().__init__(
            [
                EVAL_BIN, "--daemon",
                "--tables", tables,
                "--dnodes", dnodes,
                "--max-c-soft", f"{max_c_soft:.2f}",
                "--pen-w", f"{pen_w:.2f}",
                "--threads", str(threads),
                "--refine-k", str(refine_k),
                "--preselect-k", str(preselect_k),
                "--bridge-s", f"{bridge_s:.4f}",
                "--md5-rate", f"{md5_rate:.0f}",
            ],
            "eval_cleanup",
        )

    def start(self, H1_0, H2_0, bridge_s: float, md5_rate: float) -> None:
        line = f"START {' '.join(hx(H1_0))} {' '.join(hx(H2_0))} {bridge_s:.4f} {md5_rate:.6e}\n"
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if resp != "OK":
            raise RuntimeError(f"eval_cleanup START failed: {resp!r}")

    def hit_batch(self, hit_lines: list):
        if not hit_lines:
            return None
        payload = f"HIT_BATCH {len(hit_lines)}\n" + "".join(
            ln if ln.endswith("\n") else (ln + "\n") for ln in hit_lines
        )
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline().strip()
        if not ln.startswith("BATCH_JSON "):
            raise RuntimeError(f"eval_cleanup HIT_BATCH bad response: {ln!r}")
        return json.loads(ln[len("BATCH_JSON ") :])

    def finish(self) -> dict:
        self.proc.stdin.write("FINISH\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline().strip()
        if not ln.startswith("BEST_JSON "):
            raise RuntimeError(f"eval_cleanup FINISH bad response: {ln!r}")
        return json.loads(ln[len("BEST_JSON ") :])


class RerandCpuDaemon(_LineDaemon):
    def __init__(self, a5: str, d10: str, threads: int = 16):
        super().__init__(
            [RERAND_BIN, "--daemon", "--a5", a5, "--d10", d10, "--threads", str(threads)],
            "m_rerand_cpu",
        )

    def scan(self, H1_0, H2_0, seed: int, min_hits: int, min_s: float, max_s: float) -> tuple:
        line = f"SCAN {' '.join(hx(H1_0))} {' '.join(hx(H2_0))} {seed} {min_hits} {min_s:.2f} {max_s:.2f}\n"
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        hits = []
        while True:
            ln = self.proc.stdout.readline()
            if not ln:
                raise RuntimeError(f"m_rerand_cpu EOF: {self._err_tail()}")
            if ln.startswith("HIT "):
                hits.append(ln)
            elif ln.startswith("SCAN_JSON "):
                return hits, json.loads(ln[len("SCAN_JSON ") :])


class BridgeDaemon(_LineDaemon):
    def __init__(self, workers: int = 16):
        super().__init__([BRIDGE_BIN, "--daemon", "--workers", str(workers)], "md5_bridge_daemon")

    def _call(self, verb: str, H1, H2, seed_base: int, timeout_s: float) -> tuple:
        t0 = time.monotonic()
        self.proc.stdin.write(f"{verb} {' '.join(hx(H1))} {' '.join(hx(H2))} {seed_base} {timeout_s:.1f}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline().strip()
        dt = time.monotonic() - t0
        if not ln.startswith("BRIDGE_JSON "):
            return None, dt, {"err": ln}
        rec = json.loads(ln[len("BRIDGE_JSON ") :])
        if not rec.get("ok"):
            return None, dt, rec
        return [int(x, 16) for x in rec["M"]], dt, rec

    def solve(self, H1, H2, seed_base: int, timeout_s: float = 30.0) -> tuple:
        return self._call("SOLVE", H1, H2, seed_base, timeout_s)

    def solve_tail(self, H1, H2, seed_base: int, timeout_s: float = 30.0) -> tuple:
        return self._call("SOLVE_TAIL", H1, H2, seed_base, timeout_s)

    def fallback(self, H1, H2, seed_base: int, timeout_s: float = 45.0) -> tuple:
        return self._call("FALLBACK", H1, H2, seed_base, timeout_s)


class Md5CpuDaemon(_LineDaemon):
    def __init__(self, threads: int = 16):
        super().__init__([MD5_CPU_BIN, "--daemon", "--threads", str(threads)], "solve_block_cpu")

    def start_set_targets(self, vecs: list) -> None:
        body = "".join(f"{w[0]:08x} {w[1]:08x} {w[2]:08x} {w[3]:08x}\n" for w in vecs)
        self.proc.stdin.write(f"TARGETS {len(vecs)}\n{body}")
        self.proc.stdin.flush()

    def finish_set_targets(self) -> dict:
        ln = self.proc.stdout.readline().strip()
        if not ln.startswith("LOAD_JSON "):
            raise RuntimeError(f"solve_block_cpu TARGETS bad response: {ln!r}")
        rec = json.loads(ln[len("LOAD_JSON ") :])
        if not rec.get("ok"):
            raise RuntimeError(f"solve_block_cpu TARGETS failed: {rec}")
        return rec

    def solve(self, H1, H2, m11, timeout_s: int, seed: int) -> dict:
        cmd = f"SOLVE {' '.join(hx(H1))} {' '.join(hx(H2))} 11 {' '.join(hx(m11))} {timeout_s} {seed}\n"
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()
        while True:
            ln = self.proc.stdout.readline()
            if not ln:
                raise RuntimeError(f"solve_block_cpu EOF: {self._err_tail()}")
            if ln.startswith("RESULT_JSON "):
                return json.loads(ln[len("RESULT_JSON ") :])


def _plain_progress(event: str, **f) -> None:
    """Default progress output of solve_md5_suffix: one plain line per scan slice, plan and block."""
    if event == "scan":
        print(
            f"  [scan {f['slice']}] hits={f['slice_hits']} total={f['hits']} feasible={f['feasible']} "
            f"best_blocks={f['best_blocks']} max_c={f['best_max_c']:.3f} exp_s48={f['best_exp'] / 1e9:.2f}B "
            f"rate={f['rate'] / 1e9:.2f}B/s",
            flush=True,
        )
    elif event == "plan":
        print(
            f"[stage2] {f['stage2_s']:.2f}s hits={f['hits']} feasible={f['feasible']} stop={f['stop']} "
            f"plan={f['n_blocks']} blocks (A={f['nA']} D={f['nD']} C={f['nC']} B={f['nB']}) "
            f"max_c={f['max_c']:.3f} exp_s48={f['exp_s48'] / 1e9:.2f}B",
            flush=True,
        )
    elif event == "block_done":
        print(
            f"  [blk {f['index']:2d} rem={f['remaining']:2d} tgts={f['targets']:2d}] "
            f"bridge={f['bridge_s']:.3f}s md5={f['md5_s']:.3f}s s48={f['step48'] / 1e6:.1f}M c={f['cost']:.2f}",
            flush=True,
        )


def solve_md5_suffix(
    H1_0: list,
    H2_0: list,
    *,
    seed: int = 9101,
    table_prefix: str = "default",
    threads: int = 16,
    eval_threads: int = None,
    bridge_workers: int = None,
    md5_threads: int = None,
    rerand_slice_s: float = 0.85,
    rerand_max_slices: int = 3,
    eval_refine_k: int = 32,
    eval_preselect_k: int = 128,
    eval_pen_w: float = 4.0,
    tail_max_tgts: int = 8,
    tail_min_exp_s48: float = 4.0e7,
    bridge_s: float = 0.09,
    md5_rate: float = 4.50e8,
    max_c_soft: float = 29.5,
    daemons: dict = None,
    progress=None,
) -> tuple:
    """Run Stage 2 (rerandomize + plan) and Stage 3 (shared cancellation blocks).

    progress(event, **fields) is called with the events "scan", "plan", "block_phase",
    "block_done" and "blocks_done"; by default they are printed as plain lines.
    """
    if progress is None:
        progress = _plain_progress
    eval_threads = eval_threads or threads
    bridge_workers = bridge_workers or threads
    md5_threads = md5_threads or threads

    own_daemons = daemons is None
    eval_d = rerand_d = bridge_d = md5_d = None
    try:
        t_init0 = time.monotonic()
        if own_daemons:
            paths = table_paths(table_prefix)
            eval_d = EvalDaemon(
                paths["eval"], paths["dnodes"], max_c_soft, eval_pen_w, eval_threads,
                eval_refine_k, eval_preselect_k, bridge_s, md5_rate,
            )
            rerand_d = RerandCpuDaemon(paths["a5"], paths["d10"], threads)
            bridge_d = BridgeDaemon(bridge_workers)
            md5_d = Md5CpuDaemon(md5_threads)
        else:
            eval_d = daemons["eval"]
            rerand_d = daemons["rerand"]
            bridge_d = daemons["bridge"]
            md5_d = daemons["md5"]
        init_s = time.monotonic() - t_init0

        # Stage 2: scan identical rerandomization blocks R and select a decomposition plan.
        t_s2 = time.monotonic()
        eval_d.start(H1_0, H2_0, bridge_s, md5_rate)
        scan_jsons = []
        n_hits_total = n_feas_total = 0
        best_max_c, best_exp, best_blks = 1e9, 1e18, 999
        stop_reason = None

        for sl in range(rerand_max_slices):
            hit_lines, sj = rerand_d.scan(
                H1_0, H2_0, (seed + sl * 97) & 0xFFFFFFFFFFFFFFFF,
                1, rerand_slice_s, rerand_slice_s + 0.05,
            )
            scan_jsons.append(sj)
            n_hits_total += len(hit_lines)
            br = eval_d.hit_batch(hit_lines)
            if br is not None:
                n_feas_total = int(br.get("n_feasible", n_feas_total))
                if br.get("ok"):
                    best_max_c = float(br["best_max_c"])
                    best_exp = float(br.get("best_exp_step48", best_exp))
                    best_blks = int(br["best_n_blocks"])
            progress(
                "scan", slice=sl, slice_hits=len(hit_lines), hits=n_hits_total, feasible=n_feas_total,
                best_blocks=best_blks, best_max_c=best_max_c, best_exp=best_exp,
                rate=float(sj.get("pairs_per_s", 0)),
            )
            if n_feas_total >= 20 and best_max_c <= 29.85 and best_exp <= 4.5e9:
                stop_reason = f"qualified@{sl}"
                break
            if sl >= 1 and n_feas_total >= 40 and best_max_c <= 29.95 and best_exp <= 5.5e9:
                stop_reason = f"qualified@{sl}(n>=40)"
                break

        fallback = False
        if n_feas_total == 0:
            fallback = True
            hit_lines, sj = rerand_d.scan(H1_0, H2_0, (seed + 7777) & 0xFFFFFFFFFFFFFFFF, 12, 1.0, 2.5)
            scan_jsons.append(sj)
            n_hits_total += len(hit_lines)
            br = eval_d.hit_batch(hit_lines)
            if br is not None:
                n_feas_total = int(br.get("n_feasible", n_feas_total))

        bj = eval_d.finish()
        if own_daemons:
            rerand_d.close()
            rerand_d = None
            eval_d.close()
            eval_d = None
        _check(bj.get("ok"), f"no feasible rerandomization block found: {bj}")
        rec2, elim = bj["rec"], bj["elim"]
        stage2_s = time.monotonic() - t_s2
        s2_rr_steps = sum(int(sj.get("md5_steps", 0)) for sj in scan_jsons)

        rerand = bytes.fromhex(elim["m_rerand_hex"])
        _check(len(rerand) == 64, f"expected 64-byte rerand block, got {len(rerand)}")
        H1 = [int(x, 16) for x in elim["H1"]]
        H2 = [int(x, 16) for x in elim["H2"]]
        _check(list(md5_compress_words(H1_0, struct.unpack("<16I", rerand))) == H1, "elim H1 mismatch")
        _check(list(md5_compress_words(H2_0, struct.unpack("<16I", rerand))) == H2, "elim H2 mismatch")
        W = [tuple(int(x, 16) for x in w) for w in elim["W"]]
        W_costs = list(elim["W_costs"])
        _check(invariant(H1, H2, W) == (0, 0, 0, 0), "plan does not sum to MD5 difference")

        progress(
            "plan", stage2_s=stage2_s, hits=n_hits_total, feasible=n_feas_total,
            stop=stop_reason or ("fallback" if fallback else "all"),
            n_blocks=int(rec2["n_blocks"]), nA=rec2["nA"], nD=rec2["nD"], nC=rec2["nC"], nB=rec2["nB"],
            max_c=float(rec2["max_cost"]), exp_s48=float(rec2["exp_step48"]),
        )

        # Stage 3: find one shared block per planned vector.
        t_s3 = time.monotonic()
        blocks = []
        tot_bridge_s = tot_md5_s = 0.0
        tot_step48 = tot_exact_steps = 0
        retries = 0
        last_key = None
        blk_idx = 0
        n_total = len(W)

        while W:
            distinct = {}
            for w, c in zip(W, W_costs):
                if w not in distinct or c < distinct[w]:
                    distinct[w] = c
            distinct_w = list(distinct.keys())
            sum_rate = sum(2.0 ** (-c) for c in distinct.values())
            exp_s48 = (1.0 / sum_rate) if sum_rate > 0 else 1e18
            use_tail = (len(distinct_w) <= tail_max_tgts) or (exp_s48 >= tail_min_exp_s48)
            blk_seed = (seed * 1000 + blk_idx * 17 + 1) & 0xFFFFFFFFFFFFFFFF

            key = tuple(distinct_w)
            need_targets = key != last_key
            if need_targets:
                # Build target hash table in solve_block_cpu concurrently with Kissat bridge solve.
                md5_d.start_set_targets(distinct_w)

            progress("block_phase", index=blk_idx, total=n_total, phase="bridge (Kissat)")
            if use_tail:
                m11, bdt, binfo = bridge_d.solve_tail(H1, H2, blk_seed, 30.0)
                if m11 is None:
                    retries += 1
                    progress("block_phase", index=blk_idx, total=n_total, phase="bridge retry (Kissat)")
                    m11, bdt2, binfo = bridge_d.solve(H1, H2, (blk_seed + 5000) & 0xFFFFFFFFFFFFFFFF, 30.0)
                    bdt += bdt2
            else:
                m11, bdt, binfo = bridge_d.solve(H1, H2, blk_seed, 30.0)
            if m11 is None:
                retries += 1
                progress("block_phase", index=blk_idx, total=n_total, phase="bridge fallback (Kissat)")
                m11, bdt2, binfo = bridge_d.fallback(H1, H2, (blk_seed + 10000) & 0xFFFFFFFFFFFFFFFF, 45.0)
                bdt += bdt2
            if need_targets:
                md5_d.finish_set_targets()
                last_key = key
            _check(m11 is not None, f"bridge failed on block {blk_idx}: {binfo}")
            tot_bridge_s += bdt

            progress("block_phase", index=blk_idx, total=n_total, phase="MD5 search")
            g = md5_d.solve(H1, H2, m11, 180, (seed * 10000 + blk_idx * 31 + 7) & 0xFFFFFFFFFFFFFFFF)
            gdt = float(g.get("tot_s", g.get("dt_s", 0.0)))
            if not g.get("ok"):
                retries += 1
                progress("block_phase", index=blk_idx, total=n_total, phase="bridge retry (Kissat)")
                m11, bdt_r, binfo = (
                    bridge_d.solve_tail(H1, H2, (blk_seed + 50000) & 0xFFFFFFFFFFFFFFFF, 30.0)
                    if use_tail
                    else bridge_d.solve(H1, H2, (blk_seed + 50000) & 0xFFFFFFFFFFFFFFFF, 30.0)
                )
                tot_bridge_s += bdt_r
                _check(m11 is not None, f"retry bridge failed on block {blk_idx}: {binfo}")
                progress("block_phase", index=blk_idx, total=n_total, phase="MD5 search retry")
                g = md5_d.solve(H1, H2, m11, 180, (seed * 10000 + blk_idx * 31 + 7007) & 0xFFFFFFFFFFFFFFFF)
                gdt += float(g.get("tot_s", g.get("dt_s", 0.0)))
                _check(g.get("ok"), f"block search failed twice on block {blk_idx}: {g}")
            tot_md5_s += gdt
            tot_step48 += int(g.get("tot_s48", g.get("step48", 0)))
            tot_exact_steps += int(g.get("exact_md5_steps", 0))

            M = [int(x, 16) for x in g["M"]]
            _check(M[:8] == m11[:8] and M[10] == m11[10], "fixed bridge words modified")
            o1 = md5_compress_words(H1, M)
            o2 = md5_compress_words(H2, M)
            got = sub4(sub4(H1, H2), sub4(o1, o2))
            _check(got == tuple(int(x, 16) for x in g["v"]), "host/CPU difference mismatch")
            idx = W.index(got)
            W.pop(idx)
            matched_c = W_costs.pop(idx)
            H1, H2 = list(o1), list(o2)
            _check(invariant(H1, H2, W) == (0, 0, 0, 0), f"invariant broken at block {blk_idx}")
            blocks.append(struct.pack("<16I", *M))
            progress(
                "block_done", index=blk_idx, total=n_total, remaining=len(W), targets=len(distinct_w),
                bridge_s=bdt, md5_s=gdt, step48=int(g.get("tot_s48", 0)), cost=float(matched_c),
            )
            blk_idx += 1

        if own_daemons:
            bridge_d.close()
            bridge_d = None
            md5_d.close()
            md5_d = None
        _check(H1 == H2 and not W, "MD5 states did not converge")
        stage3_s = time.monotonic() - t_s3
        progress(
            "blocks_done", n_blocks=len(blocks), retries=retries, bridge_s=tot_bridge_s, md5_s=tot_md5_s,
            stage3_s=stage3_s,
        )
    finally:
        if own_daemons:
            for obj in (eval_d, rerand_d, bridge_d, md5_d):
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass

    stats = {
        "init_s": round(init_s, 3),
        "stage2_s": round(stage2_s, 3),
        "stage3_s": round(stage3_s, 3),
        "stage3_bridge_s": round(tot_bridge_s, 3),
        "stage3_md5_s": round(tot_md5_s, 3),
        "n_cleanup_blocks": len(blocks),
        "scan_md5_steps": s2_rr_steps,
        "eval_md5_compress_calls": int(rec2.get("md5_compress_calls", 0)),
        "blocks_exact_md5_steps": tot_exact_steps,
        "blocks_step48": tot_step48,
        "plan_max_cost": round(float(rec2["max_cost"]), 3),
        "retries": retries,
    }
    return rerand, b"".join(blocks), stats


def main():
    crypto_self_tests()
    ncpu = available_cpu_count()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix-a", required=True, help="block-aligned prefix A (raw bytes)")
    ap.add_argument("--prefix-b", required=True, help="block-aligned prefix B (raw bytes, same length as A)")
    ap.add_argument("--other-hash", choices=["sha1", "sha0", "none"], default="sha1")
    ap.add_argument("--extra-suffix", default="", help="optional identical bytes appended after cleanup blocks")
    ap.add_argument("--tag", default="merge")
    ap.add_argument("--out-dir", default=os.path.join(OUTPUT_DIR, "merge"))
    ap.add_argument("--seed", type=int, default=9101)
    ap.add_argument("--table-prefix", default="default")
    ap.add_argument("--threads", type=int, default=min(16, ncpu))
    ap.add_argument("--bridge-workers", type=int, default=None)
    ap.add_argument("--rerand-slice-s", type=float, default=0.85)
    ap.add_argument("--rerand-max-slices", type=int, default=3)
    ap.add_argument("--eval-refine-k", type=int, default=32)
    ap.add_argument("--eval-preselect-k", type=int, default=128)
    ap.add_argument("--eval-pen-w", type=float, default=4.0)
    ap.add_argument("--tail-max-tgts", type=int, default=8)
    ap.add_argument("--tail-min-exp-s48", type=float, default=4.0e7)
    ap.add_argument("--bridge-s", type=float, default=0.09)
    ap.add_argument("--md5-rate", type=float, default=4.50e8)
    ap.add_argument("--max-c-soft", type=float, default=29.5)
    args = ap.parse_args()

    with open(args.prefix_a, "rb") as f:
        pa = f.read()
    with open(args.prefix_b, "rb") as f:
        pb = f.read()
    _check(len(pa) == len(pb), f"prefix lengths differ: {len(pa)} vs {len(pb)}")
    _check(len(pa) % 64 == 0, f"prefix length {len(pa)} is not a multiple of 64")
    _check(pa != pb, "prefixes are identical")
    if args.extra_suffix:
        with open(args.extra_suffix, "rb") as f:
            extra = f.read()
    else:
        extra = b""

    if args.other_hash == "sha1":
        _check(hashlib.sha1(pa).hexdigest() == hashlib.sha1(pb).hexdigest(), "prefixes do not collide under SHA-1")
    elif args.other_hash == "sha0":
        _check(sha0_hex(pa) == sha0_hex(pb), "prefixes do not collide under SHA-0")

    H1_0 = md5_cv_bytes(pa)
    H2_0 = md5_cv_bytes(pb)
    _check(H1_0 != H2_0, "MD5 states already equal; nothing to merge")
    print(
        f"[merge] prefix={len(pa)}B other_hash={args.other_hash} "
        f"H1={' '.join(hx(H1_0))} H2={' '.join(hx(H2_0))} delta={' '.join(hx(sub4(H1_0, H2_0)))}",
        flush=True,
    )

    t0 = time.monotonic()
    rerand, elim_bytes, stats = solve_md5_suffix(
        H1_0,
        H2_0,
        seed=args.seed,
        table_prefix=args.table_prefix,
        threads=args.threads,
        bridge_workers=args.bridge_workers or args.threads,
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
    )
    total_s = time.monotonic() - t0

    suffix = rerand + elim_bytes + extra
    out_a = pa + suffix
    out_b = pb + suffix
    md5_a, md5_b = hashlib.md5(out_a).hexdigest(), hashlib.md5(out_b).hexdigest()
    _check(md5_a == md5_b, f"MD5 mismatch after merge: {md5_a} != {md5_b}")
    md5_tr = trace_pair(out_a, out_b, MD5_IV, False, md5_compress_block)
    md5_first, md5_merge = md5_tr["first_diff_blk"], md5_tr["merge_blk"]

    o_a = o_first = o_merge = None
    if args.other_hash == "sha1":
        o_a, o_b = hashlib.sha1(out_a).hexdigest(), hashlib.sha1(out_b).hexdigest()
        _check(o_a == o_b, f"SHA-1 mismatch after merge: {o_a} != {o_b}")
        o_tr = trace_pair(out_a, out_b, SHA1_IV, True, sha1_compress_block)
        o_first, o_merge = o_tr["first_diff_blk"], o_tr["merge_blk"]
    elif args.other_hash == "sha0":
        o_a, o_b = sha0_hex(out_a), sha0_hex(out_b)
        _check(o_a == o_b, f"SHA-0 mismatch after merge: {o_a} != {o_b}")
        o_tr = trace_pair(out_a, out_b, SHA0_IV, True, sha0_compress_block)
        o_first, o_merge = o_tr["first_diff_blk"], o_tr["merge_blk"]

    sha256_a, sha256_b = hashlib.sha256(out_a).hexdigest(), hashlib.sha256(out_b).hexdigest()
    _check(sha256_a != sha256_b, "SHA-256 unexpectedly equal")

    os.makedirs(args.out_dir, exist_ok=True)
    path_a = os.path.join(args.out_dir, f"{args.tag}_a.bin")
    path_b = os.path.join(args.out_dir, f"{args.tag}_b.bin")
    with open(path_a, "wb") as f:
        f.write(out_a)
    with open(path_b, "wb") as f:
        f.write(out_b)

    md5_ce = (
        stats["scan_md5_steps"] / 64.0
        + stats["eval_md5_compress_calls"]
        + stats["blocks_exact_md5_steps"] / 64.0
        + 2 * ((len(out_a) + 63) // 64)
    )
    print(
        f"[done] {total_s:.2f}s total (stage2 {stats['stage2_s']:.2f}s, stage3 {stats['stage3_s']:.2f}s) "
        f"blocks={stats['n_cleanup_blocks']} md5_ce=2^{math.log2(md5_ce):.2f}",
        flush=True,
    )
    print(f"  MD5    {md5_a}  (first diff block {md5_first}, merges after block {md5_merge})", flush=True)
    if o_a is not None:
        print(f"  {args.other_hash.upper():5s}  {o_a}  (first diff block {o_first}, merges after block {o_merge})", flush=True)
    print(f"  SHA256 {sha256_a[:16]}... vs {sha256_b[:16]}... ({len(out_a)} bytes each)", flush=True)
    print(f"  wrote  {path_a}, {path_b}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
