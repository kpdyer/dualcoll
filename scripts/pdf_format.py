#!/usr/bin/env python3
"""PDF prefix builder, showcase PDF assembler, and PDF/JPEG structural validators."""
import os
import re
import struct

from hash_primitives import SHA0_IV, sha0_compress_block

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_IMGA = os.path.join(REPO_ROOT, "assets", "doc_a_segments.bin")
DEFAULT_IMGB = os.path.join(REPO_ROOT, "assets", "doc_b_segments.bin")
PREFIX_LEN = 448  # 7 x 64 B block-aligned prefix
HARD_IMGA_LIMIT = 65529  # L4 = len(imgA) + 6 <= 65535
HARD_IMGB_LIMIT = 65533  # L5 = len(imgB) + 2 <= 65535


def _check(cond, msg="invariant failed"):
    if not cond:
        raise ValueError(msg)


def make_prefix(
    nonce,
    img_w: int = 1224,
    img_h: int = 1584,
    page_w: int = 612,
    page_h: int = 792,
) -> tuple:
    """Build the 448-byte block-aligned PDF prefix and its SHA-0 chaining value."""
    if isinstance(nonce, str):
        nonce8 = nonce.encode("ascii")
    elif isinstance(nonce, (bytes, bytearray)):
        nonce8 = bytes(nonce)
    else:
        raise TypeError(f"nonce must be str or bytes, got {type(nonce).__name__}")
    _check(len(nonce8) == 8, f"nonce must be exactly 8 bytes, got {len(nonce8)}: {nonce8!r}")
    _check(b"\n" not in nonce8 and b"\r" not in nonce8, f"nonce cannot contain CR/LF: {nonce8!r}")

    head = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3" + nonce8 + b"\n"
    body = (
        b"1 0 obj\n<</Type/Catalog/Pages 2 0 R>>\nendobj\n"
        b"2 0 obj\n<</Type/Pages/Kids[3 0 R]/Count 1>>\nendobj\n"
        + f"3 0 obj\n<</Type/Page/Parent 2 0 R/MediaBox [0 0 {page_w} {page_h}]"
          f"/Resources<</XObject<</Im0 4 0 R>>>>/Contents 5 0 R>>\nendobj\n".encode("ascii")
        + f"4 0 obj\n<</Type /XObject /Subtype /Image /Width {img_w} /Height {img_h} "
          f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
          f"/DecodeParms << /ColorTransform 1 >> /Length 6 0 R>>\nstream\n".encode("ascii")
        + b"\xff\xd8\xff\xfe\x00\x00"
    )
    raw = head + body
    _check(len(raw) <= PREFIX_LEN, f"prefix header exceeded {PREFIX_LEN} B: {len(raw)} B")
    pad = PREFIX_LEN - len(raw)
    l1 = pad + 37 + 2  # Jumps past pad + leaf[0:37] directly to leaf[37:39] (COM#2)
    _check(2 <= l1 < 65536, f"COM#1 length out of range: {l1}")
    raw = raw[:-2] + struct.pack(">H", l1) + (b"A" * pad)

    _check(len(raw) == PREFIX_LEN and len(raw) % 64 == 0, f"bad prefix length {len(raw)}")
    s0 = raw.index(b"stream\n") + 7
    _check(raw[s0 : s0 + 4] == b"\xff\xd8\xff\xfe", "prefix stream missing SOI+COM")
    _check(4 + l1 == (len(raw) - s0) + 37, "prefix COM#1 misaligned with leaf[37:39]")

    cv = SHA0_IV
    for off in range(0, len(raw), 64):
        cv = sha0_compress_block(cv, raw[off : off + 64])
    return raw, list(cv)


def normalize_jpeg_segments(raw: bytes, label: str = "img") -> bytes:
    """Validate JPEG markers and strip outer SOI and EOI if present."""
    buf = raw[2:] if raw.startswith(b"\xff\xd8") else raw
    pos, n = 0, len(buf)
    saw_sof = saw_sos = False
    eoi_pos = None

    while pos < n:
        _check(buf[pos] == 0xFF, f"{label}: expected 0xFF at offset {pos}, got 0x{buf[pos]:02x}")
        marker_start = pos
        while pos < n and buf[pos] == 0xFF:
            pos += 1
        _check(pos < n, f"{label}: truncated marker at {marker_start}")
        m = buf[pos]
        pos += 1
        if m == 0xD9:
            _check(pos == n, f"{label}: trailing {n - pos} bytes after EOI")
            eoi_pos = marker_start
            break
        _check(m != 0xD8, f"{label}: unexpected SOI inside segments at {marker_start}")
        _check(pos + 2 <= n, f"{label}: truncated length for marker 0xFF{m:02X}")
        seg_len = (buf[pos] << 8) | buf[pos + 1]
        _check(seg_len >= 2 and pos + seg_len <= n, f"{label}: bad seg_len {seg_len} at {marker_start}")
        if m == 0xC0:
            saw_sof = True
        pos += seg_len
        if m == 0xDA:
            saw_sos = True
            while pos < n:
                idx = buf.find(b"\xff", pos)
                if idx == -1:
                    pos = n
                    break
                _check(idx + 1 < n, f"{label}: dangling 0xFF in entropy scan")
                nxt = buf[idx + 1]
                if nxt == 0x00 or (0xD0 <= nxt <= 0xD7):
                    pos = idx + 2
                elif nxt == 0xFF:
                    pos = idx + 1
                else:
                    pos = idx
                    break

    _check(saw_sof and saw_sos, f"{label}: incomplete JPEG segments (saw_sof={saw_sof}, saw_sos={saw_sos})")
    if eoi_pos is not None:
        buf = buf[:eoi_pos]
    _check(not buf.startswith(b"\xff\xd8") and not buf.endswith(b"\xff\xd9"), f"{label}: unstripped SOI/EOI")
    return buf


def walk_jpeg_stream(stream: bytes, label: str = "JPEG", strict_sof0: bool = False) -> dict:
    """Strictly walk a JPEG stream from SOI to EOI and report markers and trailing bytes."""
    n = len(stream)
    _check(n >= 4 and stream[:2] == b"\xff\xd8", f"{label}: missing SOI")
    pos = 2
    com_count = 0
    sof_marker = None
    sos_range = None
    eoi_pos = None

    while pos < n:
        _check(stream[pos] == 0xFF, f"{label}: expected 0xFF at {pos}, got 0x{stream[pos]:02x}")
        m_start = pos
        while pos < n and stream[pos] == 0xFF:
            pos += 1
        _check(pos < n, f"{label}: truncated marker at {m_start}")
        m = stream[pos]
        pos += 1
        if m == 0xD9:
            eoi_pos = m_start
            break
        _check(m != 0xD8, f"{label}: unexpected SOI at {m_start}")
        _check(pos + 2 <= n, f"{label}: truncated length at {m_start}")
        seg_len = (stream[pos] << 8) | stream[pos + 1]
        _check(seg_len >= 2 and pos + seg_len <= n, f"{label}: bad length {seg_len} at {m_start}")
        if m == 0xFE:
            com_count += 1
        elif 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            sof_marker = f"SOF{m - 0xC0}"
        pos += seg_len
        if m == 0xDA:
            while pos < n:
                idx = stream.find(b"\xff", pos)
                _check(idx != -1 and idx + 1 < n, f"{label}: unterminated SOS scan")
                nxt = stream[idx + 1]
                if nxt == 0x00 or (0xD0 <= nxt <= 0xD7):
                    pos = idx + 2
                elif nxt == 0xFF:
                    pos = idx + 1
                else:
                    sos_range = (m_start, idx)
                    pos = idx
                    break

    _check(eoi_pos is not None, f"{label}: missing EOI (FF D9)")
    if strict_sof0:
        _check(sof_marker == "SOF0", f"{label}: expected Baseline SOF0, got {sof_marker}")
        _check(sos_range is not None, f"{label}: missing SOS")
    trailing = n - (eoi_pos + 2)
    _check(trailing == 0, f"{label}: expected 0 trailing bytes after EOI, got {trailing}")
    return {
        "stream_len": n,
        "eoi_pos": eoi_pos,
        "trailing_bytes": trailing,
        "com_count": com_count,
        "sof": sof_marker,
        "sos_range": sos_range,
    }


def validate_pdf_xref_and_eol(data: bytes, label: str = "PDF") -> dict:
    """Strictly verify ISO 32000-1 xref table, object offsets, /Size, and stream EOLs."""
    m_sx = re.search(rb"startxref\r?\n(\d+)\r?\n%%EOF\r?\n?$", data[-128:])
    _check(m_sx, f"{label}: missing valid startxref/%%EOF trailer")
    xref_off = int(m_sx.group(1))
    _check(0 < xref_off < len(data), f"{label}: startxref {xref_off} out of range")
    _check(data[xref_off : xref_off + 5] == b"xref\n", f"{label}: missing 'xref\\n' at {xref_off}")

    pos = xref_off + 5
    nl = data.index(b"\n", pos)
    hdr_parts = data[pos:nl].decode("ascii").split()
    _check(len(hdr_parts) == 2 and hdr_parts[0] == "0", f"{label}: unexpected xref header {hdr_parts}")
    n_entries = int(hdr_parts[1])
    pos = nl + 1

    offsets = []
    for idx in range(n_entries):
        entry = data[pos : pos + 20]
        _check(len(entry) == 20, f"{label}: xref entry {idx} length {len(entry)} != 20")
        _check(entry[18:20] in (b" \n", b"\r\n", b" \r"), f"{label}: bad xref EOL at {idx}: {entry!r}")
        m_ent = re.fullmatch(r"(\d{10}) (\d{5}) ([fn])", entry[:18].decode("ascii"))
        _check(m_ent, f"{label}: malformed xref entry {idx}: {entry!r}")
        off, gen, flag = int(m_ent.group(1)), int(m_ent.group(2)), m_ent.group(3)
        if idx == 0:
            _check(off == 0 and gen == 65535 and flag == "f", f"{label}: bad free entry 0")
        else:
            _check(gen == 0 and flag == "n", f"{label}: bad in-use entry {idx}")
            expected_obj = f"{idx} 0 obj".encode("ascii")
            _check(data[off : off + len(expected_obj)] == expected_obj, f"{label}: object {idx} mismatch at {off}")
            offsets.append(off)
        pos += 20

    trailer_part = data[pos:]
    _check(trailer_part.startswith(b"trailer\n"), f"{label}: missing trailer after xref")
    m_sz = re.search(rb"/Size\s+(\d+)", trailer_part)
    _check(m_sz and int(m_sz.group(1)) == n_entries, f"{label}: trailer /Size mismatch")
    _check(re.search(rb"/Root\s+1\s+0\s+R", trailer_part), f"{label}: trailer missing /Root 1 0 R")

    _check(len(offsets) >= 6, f"{label}: expected at least 6 objects, got {len(offsets)}")
    off5 = offsets[4]
    obj5_slice = data[off5 : off5 + 512]
    m5 = re.match(rb"5 0 obj\n<< /Length (\d+) >>\nstream\n", obj5_slice)
    _check(m5, f"{label}: unexpected Object 5 header")
    len5 = int(m5.group(1))
    s5_start = m5.end()
    content5 = obj5_slice[s5_start : s5_start + len5]
    _check(not content5.endswith((b"\n", b"\r")), f"{label}: Object 5 content has trailing EOL")
    _check(obj5_slice[s5_start + len5 : s5_start + len5 + 18] == b"\nendstream\nendobj\n", f"{label}: Object 5 bad endstream")

    off4 = offsets[3]
    obj4_hdr_end = data.index(b"stream\n", off4)
    _check(b"/Length 6 0 R" in data[off4:obj4_hdr_end], f"{label}: expected indirect /Length 6 0 R")
    m6 = re.match(rb"6 0 obj\n(\d+)\nendobj\n", data[offsets[5] : offsets[5] + 64])
    _check(m6, f"{label}: malformed 6 0 obj")
    declared_stream_len = int(m6.group(1))
    s4_start = obj4_hdr_end + 7
    _check(
        data[s4_start + declared_stream_len : s4_start + declared_stream_len + 18] == b"\nendstream\nendobj\n",
        f"{label}: Object 4 stream end mismatch",
    )

    return {
        "xref_offset": xref_off,
        "num_entries": n_entries,
        "obj_offsets": offsets,
        "declared_stream_len": declared_stream_len,
        "stream_start": s4_start,
    }


def extract_image_stream(data: bytes, xref: dict) -> bytes:
    start = xref["stream_start"]
    length = xref["declared_stream_len"]
    stream = data[start : start + length]
    _check(len(stream) == length, "truncated image stream")
    return stream


def assemble_pair(
    prefix: bytes,
    raw_leaf_a: bytes,
    raw_leaf_b: bytes,
    rerand: bytes,
    elim_bytes: bytes,
    outa: str,
    outb: str,
    imga_path: str = DEFAULT_IMGA,
    imgb_path: str = DEFAULT_IMGB,
) -> dict:
    """Assemble visually distinct MD5+SHA-0 colliding PDFs using the JPEG COM trampoline."""
    _check(len(prefix) % 64 == 0, f"prefix len {len(prefix)} not multiple of 64")
    _check(len(raw_leaf_a) == 128 and len(raw_leaf_b) == 128, "SHA-0 fork leaves must be 128 bytes each")
    _check(len(rerand) == 64, f"rerand block must be 64 bytes, got {len(rerand)}")
    _check(len(elim_bytes) % 64 == 0 and len(elim_bytes) > 0, "cleanup blocks must be non-empty 64-byte multiples")

    s0 = prefix.index(b"stream\n") + 7
    header_part = prefix[:s0]
    _check(prefix[s0 : s0 + 4] == b"\xff\xd8\xff\xfe", "prefix stream missing SOI+COM#1")
    l1 = struct.unpack(">H", prefix[s0 + 4 : s0 + 6])[0]
    region_off = len(prefix) - s0
    marker_off = region_off + 37
    _check(4 + l1 == marker_off, f"COM#1 misaligned: 4 + {l1} != {marker_off}")

    mb = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+(\d+)\s+(\d+)\s*\]", header_part)
    _check(mb, "missing /MediaBox [0 0 W H] in prefix")
    page_w, page_h = int(mb.group(1)), int(mb.group(2))
    _check(b"/Length 6 0 R" in header_part, "prefix requires indirect /Length 6 0 R")

    raw_lens = []
    for leaf in (raw_leaf_a, raw_leaf_b):
        _check(leaf[37:39] == b"\xff\xfe", f"leaf missing COM#2 marker at [37:39]: {leaf[36:40].hex()}")
        raw_lens.append((leaf[39] << 8) | leaf[40])
    _check(raw_lens[0] != raw_lens[1], f"COM#2 lengths must differ: {raw_lens}")

    # Always map shorter COM#2 leaf -> outa (imgA), longer -> outb (imgB).
    if raw_lens[0] < raw_lens[1]:
        leaf_a, leaf_b = raw_leaf_a, raw_leaf_b
        short_len, long_len = raw_lens[0], raw_lens[1]
    else:
        leaf_a, leaf_b = raw_leaf_b, raw_leaf_a
        short_len, long_len = raw_lens[1], raw_lens[0]

    with open(imga_path, "rb") as f:
        img_a = normalize_jpeg_segments(f.read(), "imgA")
    with open(imgb_path, "rb") as f:
        img_b = normalize_jpeg_segments(f.read(), "imgB")

    region_len = 128 + len(rerand) + len(elim_bytes)
    short_end = marker_off + 2 + short_len
    long_end = marker_off + 2 + long_len
    _check(region_off + region_len <= short_end, f"cleanup region exceeds COM#2 short target: {region_off + region_len} > {short_end}")
    _check(short_end + 4 <= long_end, f"COM#3 overlaps COM#4: {short_end} vs {long_end}")

    l3 = (long_end + 4) - (short_end + 2)
    _check(2 <= l3 <= 65535, f"L3 out of range: {l3}")
    img_a_start = long_end + 4
    com5_off = img_a_start + len(img_a)
    _check(len(img_a) <= HARD_IMGA_LIMIT, f"imgA too large ({len(img_a)} > {HARD_IMGA_LIMIT})")
    _check(len(img_b) <= HARD_IMGB_LIMIT, f"imgB too large ({len(img_b)} > {HARD_IMGB_LIMIT})")
    img_b_start = com5_off + 4
    eoi_off = img_b_start + len(img_b)
    stream_len = eoi_off + 2
    l4 = img_b_start - (long_end + 2)
    l5 = eoi_off - (com5_off + 2)
    _check(2 <= l4 <= 65535 and 2 <= l5 <= 65535, f"L4/L5 out of range: {(l4, l5)}")

    base_offs = []
    for i in range(1, 5):
        mm = re.search(rb"(?m)^" + str(i).encode("ascii") + rb" 0 obj$", header_part)
        _check(mm, f"missing object {i} 0 obj in prefix")
        base_offs.append(mm.start())

    def build_pdf(leaf: bytes) -> tuple:
        stream = bytearray(prefix[s0:] + leaf + rerand + elim_bytes)
        stream += b"\x00" * (short_end - len(stream))
        stream += b"\xff\xfe" + struct.pack(">H", l3)
        stream += b"\x00" * (long_end - len(stream))
        stream += b"\xff\xfe" + struct.pack(">H", l4)
        stream += img_a
        stream += b"\xff\xfe" + struct.pack(">H", l5)
        stream += img_b
        stream += b"\xff\xd9"
        _check(len(stream) == stream_len, "stream length mismatch")

        stream_bytes = bytes(stream)
        trace = walk_jpeg_stream(stream_bytes, strict_sof0=True)

        body = bytearray(header_part + stream_bytes)
        body += b"\nendstream\nendobj\n"

        off5 = len(body)
        content = f"q {page_w} 0 0 {page_h} 0 0 cm /Im0 Do Q".encode("ascii")
        body += (
            f"5 0 obj\n<< /Length {len(content)} >>\nstream\n".encode("ascii")
            + content
            + b"\nendstream\nendobj\n"
        )
        off6 = len(body)
        body += f"6 0 obj\n{stream_len}\nendobj\n".encode("ascii")

        offs = list(base_offs) + [off5, off6]
        n_objs = len(offs) + 1
        xref_off = len(body)
        body += f"xref\n0 {n_objs}\n0000000000 65535 f \n".encode("ascii")
        for o in offs:
            body += f"{o:010d} 00000 n \n".encode("ascii")
        body += f"trailer\n<< /Size {n_objs} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n".encode("ascii")
        return bytes(body), trace

    pdf_a, trace_a = build_pdf(leaf_a)
    pdf_b, trace_b = build_pdf(leaf_b)
    _check(len(pdf_a) == len(pdf_b), "assembled PDF sizes differ")
    _check(trace_a["sos_range"][0] >= img_a_start and trace_a["sos_range"][1] == com5_off, "Path A did not decode imgA")
    _check(trace_b["sos_range"][0] >= img_b_start and trace_b["sos_range"][1] == eoi_off, "Path B did not decode imgB")
    _check(pdf_a[: len(prefix)] == pdf_b[: len(prefix)], "prefixes differ")
    _check(pdf_a[len(prefix) + 128 :] == pdf_b[len(prefix) + 128 :], "suffixes differ")

    for path, data in ((outa, pdf_a), (outb, pdf_b)):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)

    return {
        "outa": outa,
        "outb": outb,
        "pdf_bytes": len(pdf_a),
        "stream_len": stream_len,
        "diff_bytes": sum(x != y for x, y in zip(pdf_a, pdf_b)),
        "elim_blocks": len(elim_bytes) // 64,
    }
