# The First Collisions for MD5 + SHA-1 and MD5 + SHA-0

This repository contains message pairs that collide simultaneously under MD5 and SHA-1 or under MD5 and SHA-0. To our knowledge, these are the first simultaneous collisions for these hash pairs and the first demonstrated identical-suffix collisions for MD5.

[Paper (PDF)](https://kpdyer.com/publications/dualcoll.pdf) · [BibTeX](CITATION.bib) · [Usage](#usage)

## Results

- **MD5 + SHA-1:** We extend published SHA-1 collision pairs, including the complete 2017 SHAttered PDFs, to collide under MD5 too. Extending the PDFs takes under 20 s on 16 CPU cores, keeps them valid, and requires no additional SHA-1 collision search (colliding a fresh SHA-1 prefix still requires one full-state SHA-1 collision first).
- **MD5 + SHA-0:** We generate valid colliding PDFs from scratch on 16 CPU cores in under two minutes, finding both component collisions.
- **Multicollision:** We construct 1,024 distinct files sharing one MD5 and one SHA-0 digest.

The extended SHAttered PDFs have matching MD5 and SHA-1 digests:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/shattered_hashes_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/shattered_hashes_light.svg">
  <img alt="md5sum, sha1sum, and sha256sum output on shattered-md5-1.pdf and shattered-md5-2.pdf" src="assets/shattered_hashes_light.svg" width="100%">
</picture>

## Background

After early cryptanalysis exposed weaknesses in MD5 ([den Boer and Bosselaers, 1994](https://doi.org/10.1007/3-540-48285-7_26); Dobbertin, 1996), protocols such as TLS 1.0 ([RFC 2246](https://www.rfc-editor.org/rfc/rfc2246)) and TLS 1.1 ([RFC 4346](https://www.rfc-editor.org/rfc/rfc4346)) combined MD5 and SHA-1 when hashing handshake transcripts. The goal was that even if one hash function failed, an attacker still could not construct two inputs that collided in both functions simultaneously. Researchers later demonstrated full collisions for MD5 in 2004 ([Wang et al., 2004](https://eprint.iacr.org/2004/199); [Wang and Yu, 2005](https://doi.org/10.1007/11426639_2)) and for SHA-1 in 2017 with SHAttered ([Stevens et al., 2017](https://doi.org/10.1007/978-3-319-63688-7_19)), yet no pair of messages colliding in both hashes at once had been produced. In TLS 1.0 and 1.1 (deprecated in [RFC 8996](https://www.rfc-editor.org/rfc/rfc8996)), handshake transcripts mix fresh random nonces, so colliding a live session would still require a fresh chosen-prefix SHA-1 collision plus room for a shared suffix.

A natural first idea is to start with a known SHA-1 collision and run an MD5 collision attack after it. That fails because both hashes process a file in 64-byte blocks and update a running internal state, while standard MD5 collision attacks place different bytes into the two files. As soon as the two files diverge again to collide MD5, SHA-1's internal state diverges too and the SHA-1 collision is lost. Earlier theoretical combiner attacks worked around this by chaining 60 to 64 separate SHA-1 collisions to generate a large set of SHA-1-colliding candidates ([Joux, 2004](https://doi.org/10.1007/978-3-540-28628-8_19); [Mendel, Rechberger, and Schläffer, 2009](https://doi.org/10.1007/978-3-642-10366-7_9)), requiring roughly 60 times the compute of a single SHA-1 collision.

## How our attack works

We preserve the SHA collision by starting from a single equal-length, 64-byte-aligned SHA-1 (or SHA-0) collision, such as SHAttered, and appending only identical bytes to both files from that point on. Because SHA's internal state already matches in both files, feeding them identical 64-byte blocks keeps their SHA states equal automatically. After that prefix, however, MD5 is still in two different 128-bit states, so our shared suffix must eliminate that chaining-value difference on its own. MD5 stores its state as four 32-bit words and adds each block's compression output onto them ([RFC 1321](https://www.rfc-editor.org/rfc/rfc1321)), so each shared block adds its output difference to the difference between the two MD5 states. Eliminating an arbitrary 128-bit difference in a single block is infeasible, so we cancel it step by step across roughly 50 shared near-collision blocks using reachable output differences from a precomputed lookup table.

To build each block, we use a SAT solver ([Mironov and Zhang, 2006](https://doi.org/10.1007/11814948_13); [Biere et al., 2020](https://hdl.handle.net/10138/318450)) to align both MD5 runs so they differ in only the top bit of each 32-bit word ([den Boer and Bosselaers, 1994](https://doi.org/10.1007/3-540-48285-7_26)), while leaving other bits in the block free to vary. We then sweep those free bits using message tunneling ([Klíma, 2006](https://eprint.iacr.org/2006/105)) until the block produces any remaining target difference in our sum. Because 32-bit addition commutes, we can match those target differences in whatever order they appear, completing all ~50 blocks in `2^31.5` to `2^33.2` MD5 evaluations. Once the final difference is cancelled, the two MD5 states match as well, and any shared bytes appended afterward preserve both collisions.

## Comparison with earlier work

| Attack on `MD5 \|\| SHA-1` (or `SHA-0`) | SHA-1 / SHA-0 collisions needed | MD5 work | Status |
| --- | --- | --- | --- |
| Ideal 288-bit hash birthday bound | n/a | `2^144` combined | Infeasible |
| [Joux (2004)](https://doi.org/10.1007/978-3-540-28628-8_19) / [Leurent and Peyrin (2020)](https://www.usenix.org/conference/usenixsecurity20/presentation/leurent) | 64 fresh chained collisions (`~2^67.2` for SHA-1) | `2^64` evaluations | Not carried out (cluster-scale) |
| [Mendel, Rechberger, and Schläffer (2009)](https://doi.org/10.1007/978-3-642-10366-7_9) | ~60 fresh chained collisions (`~2^67.1` for SHA-1) | `2^60.19` evaluations | Not carried out (cluster-scale) |
| This work | 1 full-state collision (reusable, e.g. SHAttered) | `2^31.5` to `2^33.2` evaluations + Round-1 SAT (~5 s on 16 cores) | Practical |

## Examples

<p align="center">
  <img src="assets/preview_a.png" width="280" alt="Rendered page of doc_a.pdf (green)">
  &nbsp;&nbsp;
  <img src="assets/preview_b.png" width="280" alt="Rendered page of doc_b.pdf (red)">
</p>

- **Fresh SHA-0 PDFs:** [doc_a.pdf](examples/md5-sha0-pdfs/doc_a.pdf) and [doc_b.pdf](examples/md5-sha0-pdfs/doc_b.pdf) are 191 KB each. They were generated in 101.56 s on 16 CPU cores, with no GPU, using a JPEG comment-length jump that encloses the shared MD5 suffix with zero trailing bytes inside the embedded JPEG stream.
- **SHA-0 multicollision:** [chain_1024.json](examples/md5-sha0-multicollision/chain_1024.json) is 80 KB and was generated in 600.75 s on 16 CPU cores (`make multicollision` writes fresh runs to `output/chain_1024.json`). Its 10 chained stages yield 1,024 distinct 34 KB files with identical MD5 and SHA-0 digests.
- **Published collision upgrades:**
  - SHAttered PDFs: [shattered-md5-1.pdf](examples/md5-sha1-shattered-pdfs/shattered-md5-1.pdf) and [shattered-md5-2.pdf](examples/md5-sha1-shattered-pdfs/shattered-md5-2.pdf).
  - SHAttered prefix: [shattered_a.bin](examples/md5-sha1-shattered-prefix/shattered_a.bin) and [shattered_b.bin](examples/md5-sha1-shattered-prefix/shattered_b.bin).
  - Shambles chosen-prefix pair: [shambles_a.bin](examples/md5-sha1-shambles/shambles_a.bin) and [shambles_b.bin](examples/md5-sha1-shambles/shambles_b.bin).
  - Joux et al. 2004 / Biham et al. 2005 pair: [joux_a.bin](examples/md5-sha0-joux2004/joux_a.bin) and [joux_b.bin](examples/md5-sha0-joux2004/joux_b.bin).
  - Wang, Yu, and Yin 2005 pair: [wyy_a.bin](examples/md5-sha0-wyy2005/wyy_a.bin) and [wyy_b.bin](examples/md5-sha0-wyy2005/wyy_b.bin).

## Usage

Verify all committed collision pairs and all 1,024 multicollision messages (Python 3 + Poppler, no compilation needed; run `python3 -B scripts/verify.py --no-poppler` if Poppler is not installed):

```bash
make verify
```

Build Kissat, the C++17 solvers, and lookup tables on first run, then generate fresh colliding `MD5 || SHA-0` PDFs in `output/doc_a.pdf` and `output/doc_b.pdf` (pass `NPROCS=8` to cap threads):

```bash
make pdfs
```

Merge any equal-length, 64-byte-aligned colliding prefix pair under an identical MD5 suffix:

```bash
make all tables
python3 -B scripts/merge_identical_suffix.py --prefix-a A.bin --prefix-b B.bin --other-hash sha1
```

## Acknowledgments and license

AI assistants contributed to the C++ and Python implementation, diagrams, numerical checks, and editing. Released under the MIT License ([LICENSE](LICENSE)); vendored Kissat carries its own MIT notice ([vendor/kissat/LICENSE](vendor/kissat/LICENSE)).
