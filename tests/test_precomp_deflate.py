"""Tests for the precomp-deflate container decoder (codec 0x36, spec bit-level/61).

Covers the pinned appendix-C vectors (PCD1, PCD2 meta_mode 0, PCD2
meta_mode 1), exact-token rebuilds of zlib-generated DEFLATE streams
(stored, fixed, dynamic and multi-block), predictor rebuilds across all
15 predictor configurations (including literal/match deviations and
predictor resync), stream tables / slices / skeleton handling, and
fail-closed validation of malformed containers.
"""

from __future__ import annotations

import lzma
import zlib

import codec_container_vectors as cv
import pytest

from limnifs.codec import CODEC_PRECOMP_DEFLATE, decompress
from limnifs.error import CorruptError
from limnifs.precomp_common import (
    BitReader,
    BitWriter,
    CanonicalDecoder,
    CanonicalEncoder,
    pack_bits,
)
from limnifs.precomp_deflate import (
    DIST_BASE,
    DIST_EXTRA,
    LEN_BASE,
    LEN_EXTRA,
    PRECOMP_DEFLATE_MAGIC,
    PRECOMP_DEFLATE_MAGIC_V1,
    ZlibPredictor,
    config_by_id,
    decode_len_code,
    decode_precomp_deflate,
    distance_to_symbol,
    fixed_dist_lens,
    fixed_lit_lens,
    parse_dynamic_header,
    reconstruct_stream,
)


def xz(data: bytes) -> bytes:
    return lzma.compress(data, format=lzma.FORMAT_XZ)


def write_varint(out: bytearray, value: int) -> None:
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def varint(value: int) -> bytes:
    out = bytearray()
    write_varint(out, value)
    return bytes(out)


def wrap_pcd(
    magic: bytes,
    plaintext_len: int,
    payload: bytes,
    *,
    mode: int = 0,
    payload_len: int | None = None,
    body: bytes | None = None,
) -> bytes:
    if payload_len is None:
        payload_len = len(payload)
    xz_body = body if body is not None else xz(payload)
    return (
        magic
        + bytes([mode])
        + plaintext_len.to_bytes(4, "little")
        + payload_len.to_bytes(4, "little")
        + xz_body
    )


def wrap_payload(payload: bytes, expected_len: int, *, magic: bytes = PRECOMP_DEFLATE_MAGIC) -> bytes:
    return wrap_pcd(magic, expected_len, payload)


# ---------------------------------------------------------------------------
# Raw DEFLATE stream parsing and metadata builders (test-side, mirroring the
# encoder rules in the spec).
# ---------------------------------------------------------------------------


def tail_pad_for(stream: bytes, bits: int) -> int:
    used = bits & 7
    if used == 0:
        return 0
    return stream[-1] & ~((1 << used) - 1) & 0xFF


def parse_deflate(stream: bytes) -> tuple[list[dict], int]:
    """Parse one raw DEFLATE stream into block/token descriptions."""
    br = BitReader(stream)
    blocks: list[dict] = []
    while True:
        hdr_start = br.bit_pos
        bfinal = br.read_bits(1)
        btype = br.read_bits(2)
        if btype == 0:
            after = br.bit_pos
            aligned = (after + 7) & ~7
            br.read_bits(aligned - after)
            nbits = aligned - hdr_start
            packed = pack_bits(stream, hdr_start, nbits)
            stored_len = br.read_bits(16)
            nlen = br.read_bits(16)
            if (stored_len ^ 0xFFFF) != nlen:
                raise AssertionError("bad stored NLEN in fixture")
            br.bit_pos += stored_len * 8
            blocks.append(
                {
                    "btype": 0,
                    "bfinal": bool(bfinal),
                    "packed": packed,
                    "nbits": nbits,
                    "stored_len": stored_len,
                    "tokens": [],
                }
            )
        else:
            if btype == 1:
                lit_lens = fixed_lit_lens()
                dist_lens = fixed_dist_lens()
            elif btype == 2:
                lit_lens, dist_lens = parse_dynamic_header(br)
            else:
                raise AssertionError("unexpected BTYPE 3 in fixture")
            nbits = br.bit_pos - hdr_start
            packed = pack_bits(stream, hdr_start, nbits)
            lit_dec = CanonicalDecoder(lit_lens, 15, "lit")
            dist_dec = CanonicalDecoder(dist_lens, 15, "dist")
            tokens: list[tuple] = []
            while True:
                sym = lit_dec.decode_lsb(br, "lit")
                if sym < 256:
                    tokens.append(("lit",))
                elif sym == 256:
                    break
                else:
                    idx = sym - 257
                    if idx == 28:
                        length = 258
                    else:
                        length = LEN_BASE[idx] + br.read_bits(LEN_EXTRA[idx])
                    dsym = dist_dec.decode_lsb(br, "dist")
                    dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])
                    tokens.append(("match", length, dist))
            blocks.append(
                {
                    "btype": btype,
                    "bfinal": bool(bfinal),
                    "packed": packed,
                    "nbits": nbits,
                    "stored_len": 0,
                    "tokens": tokens,
                }
            )
        if bfinal:
            break
    return blocks, br.bit_pos


def build_exact_metadata(blocks: list[dict], tail_pad: int) -> bytes:
    block_meta = bytearray()
    runs_all = bytearray()
    lens_all = bytearray()
    dists_all = bytearray()
    for blk in blocks:
        write_varint(block_meta, blk["nbits"])
        block_meta += blk["packed"]
        if blk["btype"] == 0:
            write_varint(block_meta, blk["stored_len"])
            continue
        run = 0
        n_matches = 0
        for tok in blk["tokens"]:
            if tok[0] == "lit":
                run += 1
            else:
                write_varint(runs_all, run)
                run = 0
                lens_all.append(tok[1] - 3)
                write_varint(dists_all, tok[2])
                n_matches += 1
        write_varint(runs_all, run)
        write_varint(block_meta, n_matches)
    meta = bytearray(block_meta)
    write_varint(meta, len(runs_all))
    meta += runs_all
    meta += lens_all
    meta += dists_all
    meta.append(tail_pad)
    return bytes(meta)


def build_predictor_metadata(
    blocks: list[dict],
    payload: bytes,
    tail_pad: int,
    predictor_id: int,
) -> tuple[bytes, int] | None:
    config = config_by_id(predictor_id)
    assert config is not None
    pred = ZlibPredictor(payload, config)
    block_table = bytearray()
    gaps = bytearray()
    kinds = bytearray()
    lens = bytearray()
    dists = bytearray()
    total_mismatches = 0
    p = 0
    for blk in blocks:
        write_varint(block_table, blk["nbits"])
        block_table += blk["packed"]
        if blk["btype"] == 0:
            write_varint(block_table, blk["stored_len"])
            p += blk["stored_len"]
            pred.skip_to(p)
            continue
        tokens = blk["tokens"]
        n_mismatches = 0
        gap = 0
        for tok in tokens:
            predicted = pred.next_token()
            if predicted is None:
                return None
            if predicted == tok:
                gap += 1
            else:
                n_mismatches += 1
                total_mismatches += 1
                write_varint(gaps, gap)
                gap = 0
                if tok[0] == "lit":
                    kinds.append(0)
                else:
                    kinds.append(1)
                    lens.append(tok[1] - 3)
                    write_varint(dists, tok[2])
                token_len = 1 if tok[0] == "lit" else tok[1]
                pred.resync(p + token_len)
            p += 1 if tok[0] == "lit" else tok[1]
        write_varint(block_table, len(tokens))
        write_varint(block_table, n_mismatches)
    if p != len(payload):
        return None
    meta = bytearray([predictor_id])
    meta += block_table
    write_varint(meta, len(gaps))
    write_varint(meta, len(kinds))
    write_varint(meta, len(lens))
    meta += gaps
    meta += kinds
    meta += lens
    meta += dists
    meta.append(tail_pad)
    return bytes(meta), total_mismatches


def encode_fixed_stream(
    block_tokens: list[list[tuple]], payload: bytes
) -> tuple[bytes, int, list[dict]]:
    """Encode hand-crafted fixed-Huffman blocks from a token list."""
    enc_lit = CanonicalEncoder(fixed_lit_lens(), 15, "lit")
    enc_dist = CanonicalEncoder(fixed_dist_lens(), 15, "dist")
    bw = BitWriter()
    blocks: list[dict] = []
    p = 0
    for bi, tokens in enumerate(block_tokens):
        bfinal = bi == len(block_tokens) - 1
        bw.write_bits(1 if bfinal else 0, 1)
        bw.write_bits(1, 2)  # BTYPE 1 = fixed Huffman
        packed = bytes([(1 if bfinal else 0) | (1 << 1)])
        for tok in tokens:
            if tok[0] == "lit":
                enc_lit.write_lsb(bw, payload[p], "lit")
                p += 1
            else:
                _, length, dist = tok
                lsym_idx, extra, ebits, out_len = decode_len_code(length - 3)
                enc_lit.write_lsb(bw, 257 + lsym_idx, "len")
                bw.write_bits(extra, ebits)
                dsym, dextra, debits = distance_to_symbol(dist)
                enc_dist.write_lsb(bw, dsym, "dist")
                bw.write_bits(dextra, debits)
                p += out_len
        enc_lit.write_lsb(bw, 256, "eob")
        blocks.append(
            {
                "btype": 1,
                "bfinal": bfinal,
                "packed": packed,
                "nbits": 3,
                "stored_len": 0,
                "tokens": tokens,
            }
        )
    assert p == len(payload)
    stream = bytes(bw.out)
    tail = tail_pad_for(stream, bw.bit_len)
    return stream, tail, blocks


def zlib_raw_stream(
    data: bytes,
    level: int = 6,
    strategy: int = zlib.Z_DEFAULT_STRATEGY,
) -> tuple[bytes, list[dict], int]:
    comp = zlib.compressobj(level, zlib.DEFLATED, -15, 8, strategy)
    stream = comp.compress(data) + comp.flush()
    blocks, bits = parse_deflate(stream)
    return stream, blocks, tail_pad_for(stream, bits)


def zlib_raw_stream_flush(
    data: bytes, level: int = 6
) -> tuple[bytes, list[dict], int]:
    """Raw DEFLATE stream with a full flush in the middle (multiple blocks)."""
    comp = zlib.compressobj(level, zlib.DEFLATED, -15)
    mid = len(data) // 2
    stream = (
        comp.compress(data[:mid])
        + comp.flush(zlib.Z_FULL_FLUSH)
        + comp.compress(data[mid:])
        + comp.flush()
    )
    blocks, bits = parse_deflate(stream)
    return stream, blocks, tail_pad_for(stream, bits)


def stored_stream(data: bytes) -> tuple[bytes, list[dict]]:
    assert len(data) <= 65535
    stream = (
        b"\x01"
        + len(data).to_bytes(2, "little")
        + ((~len(data)) & 0xFFFF).to_bytes(2, "little")
        + data
    )
    blocks = [
        {
            "btype": 0,
            "bfinal": True,
            "packed": b"\x01",
            "nbits": 8,
            "stored_len": len(data),
            "tokens": [],
        }
    ]
    return stream, blocks


# ---------------------------------------------------------------------------
# Payload and container assembly.
# ---------------------------------------------------------------------------


def remove_slices(plaintext: bytes, streams: list[dict]) -> bytes:
    out = bytearray()
    pos = 0
    for st in streams:
        for off, length in st["slices"]:
            out += plaintext[pos:off]
            pos = off + length
    out += plaintext[pos:]
    return bytes(out)


def encode_stream_table(streams: list[dict], with_modes: bool) -> tuple[bytes, bytes, bytes]:
    table = bytearray()
    write_varint(table, len(streams))
    raw_pool = bytearray()
    meta_pool = bytearray()
    raw_off = 0
    meta_off = 0
    for st in streams:
        slices = st["slices"]
        write_varint(table, len(slices))
        for off, length in slices:
            write_varint(table, off)
            write_varint(table, length)
        write_varint(table, raw_off)
        write_varint(table, len(st["raw"]))
        write_varint(table, meta_off)
        write_varint(table, len(st["meta"]))
        if with_modes:
            table.append(st.get("meta_mode", 0))
        raw_off += len(st["raw"])
        raw_pool += st["raw"]
        meta_off += len(st["meta"])
        meta_pool += st["meta"]
    return bytes(table), bytes(raw_pool), bytes(meta_pool)


def assemble_payload(
    plaintext: bytes,
    streams: list[dict],
    with_modes: bool,
    *,
    skeleton: bytes | None = None,
    raw_pool: bytes | None = None,
    meta_pool: bytes | None = None,
    table: bytes | None = None,
) -> bytes:
    t, rp, mp = encode_stream_table(streams, with_modes)
    if table is not None:
        t = table
    if raw_pool is not None:
        rp = raw_pool
    if meta_pool is not None:
        mp = meta_pool
    if skeleton is None:
        skeleton = remove_slices(plaintext, streams)
    return t + skeleton + rp + mp


def make_record(
    stream: bytes,
    raw: bytes,
    meta: bytes,
    slices: list[tuple[int, int]],
    meta_mode: int = 0,
) -> dict:
    return {
        "stream": stream,
        "raw": raw,
        "meta": meta,
        "slices": slices,
        "meta_mode": meta_mode,
    }


# ---------------------------------------------------------------------------
# Pinned vectors.
# ---------------------------------------------------------------------------


class TestPinnedVectors:
    @pytest.mark.parametrize(
        "name,plaintext,container",
        [
            (n, p, c)
            for n, cid, p, c in cv.VECTORS
            if cid == CODEC_PRECOMP_DEFLATE
        ],
    )
    def test_vector_decodes(self, name: str, plaintext: bytes, container: bytes) -> None:
        assert decompress(CODEC_PRECOMP_DEFLATE, container, len(plaintext)) == plaintext
        assert decode_precomp_deflate(container, len(plaintext)) == plaintext

    @pytest.mark.parametrize(
        "name,plaintext,container,magic",
        [
            ("C.1", cv.C1_PLAINTEXT, cv.C1_CONTAINER, b"PCD1"),
            ("C.2", cv.C2_PLAINTEXT, cv.C2_CONTAINER, b"PCD2"),
            ("C.3", cv.C3_PLAINTEXT, cv.C3_CONTAINER, b"PCD2"),
        ],
    )
    def test_vector_header_fields(
        self,
        name: str,
        plaintext: bytes,
        container: bytes,
        magic: bytes,
    ) -> None:
        assert container[:4] == magic
        assert container[4] == 0
        assert int.from_bytes(container[5:9], "little") == len(plaintext)
        assert decode_precomp_deflate(container, len(plaintext)) == plaintext


# ---------------------------------------------------------------------------
# Exact metadata rebuilds.
# ---------------------------------------------------------------------------


class TestExactMetadata:
    @pytest.mark.parametrize(
        "level,data",
        [
            (0, b"stored data only " * 5),
            (1, b"the quick brown fox jumps over the lazy dog. " * 8),
            (6, b"the quick brown fox jumps over the lazy dog. " * 8),
            (9, b"abcabcabcabcabcabc" * 100),
            (6, bytes((i * 73 + i // 7) & 0xFF for i in range(4096))),
        ],
    )
    def test_zlib_stream_exact_rebuild_and_container(self, level: int, data: bytes) -> None:
        stream, blocks, tail = zlib_raw_stream(data, level)
        meta = build_exact_metadata(blocks, tail)
        assert reconstruct_stream(len(stream), data, meta, 0) == stream
        record = make_record(stream, data, meta, [(0, len(stream))])
        plaintext = stream
        for magic, with_modes in [(PRECOMP_DEFLATE_MAGIC_V1, False), (PRECOMP_DEFLATE_MAGIC, True)]:
            payload = assemble_payload(plaintext, [record], with_modes)
            container = wrap_pcd(magic, len(plaintext), payload)
            assert decode_precomp_deflate(container, len(plaintext)) == plaintext

    def test_multi_block_dynamic_stream(self) -> None:
        data = b"".join(
            f"record-{i:05d}: value={i * 2654435761 % 100000}\n".encode()
            for i in range(600)
        )
        stream, blocks, tail = zlib_raw_stream_flush(data, 9)
        assert len(blocks) >= 2
        meta = build_exact_metadata(blocks, tail)
        assert reconstruct_stream(len(stream), data, meta, 0) == stream
        record = make_record(stream, data, meta, [(0, len(stream))])
        payload = assemble_payload(stream, [record], True)
        container = wrap_payload(payload, len(stream))
        assert decode_precomp_deflate(container, len(stream)) == stream
        # Predictor metadata over multiple blocks (state carries across
        # block boundaries and the empty stored block fast-forwards).
        built = build_predictor_metadata(blocks, data, tail, 1)
        assert built is not None
        pred_meta, _ = built
        assert reconstruct_stream(len(stream), data, pred_meta, 1) == stream

    def test_handcrafted_fixed_block_with_matches(self) -> None:
        # literal runs, length-3 matches, a 258-length match and distances
        # needing distance extra bits (dist 5 > 4).
        payload = b"abcabcabcabc" + b"XYZ" + b"ZZZZZZZZ" + (b"12345" * 60)
        tokens = [
            ("lit",), ("lit",), ("lit",),          # abc
            ("match", 9, 3),                        # abcabcabc
            ("lit",), ("lit",), ("lit",),           # XYZ
            ("lit",),                                # Z
            ("match", 7, 1),                         # ZZZZZZZ
        ]
        # "12345" repeats: five literals, then 258 + 37 (distance 5)
        tokens += [("lit",)] * 5
        tokens += [("match", 258, 5), ("match", 37, 5)]
        stream, tail, blocks = encode_fixed_stream([tokens], payload)
        meta = build_exact_metadata(blocks, tail)
        assert reconstruct_stream(len(stream), payload, meta, 0) == stream
        record = make_record(stream, payload, meta, [(0, len(stream))])
        container = wrap_payload(assemble_payload(stream, [record], True), len(stream))
        assert decode_precomp_deflate(container, len(stream)) == stream

    def test_tail_pad_nonzero_reproduced(self) -> None:
        # Encode a fixed block and inject a non-zero pad value into the
        # final partial byte; the rebuild must keep it.
        payload = b"hello"
        stream, _tail, blocks = encode_fixed_stream([[("lit",)] * 5], payload)
        used = 3 + 5 * 8 + 7
        assert used % 8 != 0
        build_exact_metadata(blocks, 0)
        # Re-encode with a non-zero tail_pad: all free high bits set.
        free_mask = (~((1 << (used % 8)) - 1)) & 0xFF
        padded = stream[:-1] + bytes([stream[-1] | free_mask])
        meta_padded = build_exact_metadata(blocks, free_mask)
        assert reconstruct_stream(len(padded), payload, meta_padded, 0) == padded
        record = make_record(padded, payload, meta_padded, [(0, len(padded))])
        container = wrap_payload(assemble_payload(padded, [record], True), len(padded))
        assert decode_precomp_deflate(container, len(padded)) == padded


# ---------------------------------------------------------------------------
# Predictor metadata (PCD2 meta_mode 1).
# ---------------------------------------------------------------------------


class TestPredictorMetadata:
    def test_level6_zero_deviations_with_predictor_1(self) -> None:
        data = (b"the quick brown fox jumps over the lazy dog. " * 8) + b"tail"
        stream, blocks, tail = zlib_raw_stream(data, 6)
        built = build_predictor_metadata(blocks, data, tail, 1)
        assert built is not None
        meta, mismatches = built
        assert mismatches == 0
        assert reconstruct_stream(len(stream), data, meta, 1) == stream
        record = make_record(stream, data, meta, [(0, len(stream))], meta_mode=1)
        container = wrap_payload(assemble_payload(stream, [record], True), len(stream))
        assert decode_precomp_deflate(container, len(stream)) == stream

    @pytest.mark.parametrize("predictor_id", range(1, 16))
    def test_every_predictor_id_rebuilds(self, predictor_id: int) -> None:
        data = (b"predictor coverage: alpha beta gamma delta. " * 6) + bytes(
            range(40)
        )
        level = {7: 1, 8: 2, 9: 3}.get(predictor_id, 4 + (predictor_id % 6))
        strategy = (
            zlib.Z_FILTERED
            if predictor_id in (10, 11, 12, 13, 14, 15)
            else zlib.Z_DEFAULT_STRATEGY
        )
        stream, blocks, tail = zlib_raw_stream(data, level, strategy)
        built = build_predictor_metadata(blocks, data, tail, predictor_id)
        assert built is not None
        meta, _mismatches = built
        assert reconstruct_stream(len(stream), data, meta, 1) == stream
        record = make_record(stream, data, meta, [(0, len(stream))], meta_mode=1)
        container = wrap_payload(assemble_payload(stream, [record], True), len(stream))
        assert decode_precomp_deflate(container, len(stream)) == stream

    def test_forced_literal_deviations(self) -> None:
        # Repetitive payload whose predictor emits matches, but the actual
        # stream codes every byte as a literal (literal mismatches).
        payload = b"a" * 24 + b"0123456789"
        actual_tokens: list[tuple] = [("lit",)] * len(payload)
        stream, tail, blocks = encode_fixed_stream([actual_tokens], payload)
        for pid in (1, 7, 12):
            built = build_predictor_metadata(blocks, payload, tail, pid)
            assert built is not None
            meta, mismatches = built
            assert mismatches > 0
            assert reconstruct_stream(len(stream), payload, meta, 1) == stream

    def test_match_deviation_kind_1(self) -> None:
        # Take the predictor's own token stream and split one match into a
        # shorter match plus literals; the resulting match deviation forces
        # a kind-1 mismatch and predictor resync.
        payload = b"abcabcabcabcabcabc" + b"qrstuvwxyz" * 4 + b"abcabcabc"
        config = config_by_id(1)
        assert config is not None
        pred = ZlibPredictor(payload, config)
        predicted: list[tuple] = []
        while True:
            tok = pred.next_token()
            if tok is None:
                break
            predicted.append(tok)
        actual: list[tuple] = []
        replaced = False
        for tok in predicted:
            if not replaced and tok[0] == "match" and tok[1] >= 6:
                _, length, distance = tok
                actual.append(("match", 3, distance))
                actual.extend([("lit",)] * (length - 3))
                replaced = True
            else:
                actual.append(tok)
        assert replaced
        assert actual != predicted
        stream, tail, blocks = encode_fixed_stream([actual], payload)
        built = build_predictor_metadata(blocks, payload, tail, 1)
        assert built is not None
        meta, mismatches = built
        assert mismatches > 0
        assert reconstruct_stream(len(stream), payload, meta, 1) == stream
        record = make_record(stream, payload, meta, [(0, len(stream))], meta_mode=1)
        container = wrap_payload(assemble_payload(stream, [record], True), len(stream))
        assert decode_precomp_deflate(container, len(stream)) == stream

    def test_predictor_state_carries_across_blocks(self) -> None:
        payload = b"alpha beta gamma alpha beta gamma alpha beta gamma zeta"
        config = config_by_id(1)
        assert config is not None
        pred = ZlibPredictor(payload, config)
        tokens: list[tuple] = []
        while True:
            tok = pred.next_token()
            if tok is None:
                break
            tokens.append(tok)
        # split the token stream across two fixed blocks
        split = len(tokens) // 2
        stream, tail, blocks = encode_fixed_stream(
            [tokens[:split], tokens[split:]], payload
        )
        built = build_predictor_metadata(blocks, payload, tail, 1)
        assert built is not None
        meta, mismatches = built
        assert mismatches == 0
        assert reconstruct_stream(len(stream), payload, meta, 1) == stream
        record = make_record(stream, payload, meta, [(0, len(stream))], meta_mode=1)
        container = wrap_payload(assemble_payload(stream, [record], True), len(stream))
        assert decode_precomp_deflate(container, len(stream)) == stream

    def test_predicted_literals_without_deviations(self) -> None:
        # A fixed block with two literal tokens for "xy" matches the
        # predictor's token stream exactly (n_tokens=2, n_mismatches=0).
        expected_stream, tail, _blocks = encode_fixed_stream(
            [[("lit",), ("lit",)]], b"xy"
        )
        assert tail == 0
        meta = (
            b"\x01"
            + varint(3) + b"\x03" + varint(2) + varint(0)
            + varint(0) + varint(0) + varint(0)
            + b"\x00"
        )
        rec = make_record(expected_stream, b"xy", meta, [(0, len(expected_stream))], meta_mode=1)
        plaintext = b"\x00" * len(expected_stream)
        payload = assemble_payload(plaintext, [rec], True)
        out = decode_precomp_deflate(wrap_payload(payload, len(plaintext)), len(plaintext))
        assert out == expected_stream

    def test_stored_block_skips_predictor(self) -> None:
        data = b"stored predictor block data"
        stream, blocks = stored_stream(data)
        meta = build_predictor_metadata(blocks, data, 0, 1)
        assert meta is not None
        meta_bytes, mismatches = meta
        assert mismatches == 0
        assert reconstruct_stream(len(stream), data, meta_bytes, 1) == stream
        record = make_record(stream, data, meta_bytes, [(0, len(stream))], meta_mode=1)
        container = wrap_payload(assemble_payload(stream, [record], True), len(stream))
        assert decode_precomp_deflate(container, len(stream)) == stream


# ---------------------------------------------------------------------------
# Stream table, slices and skeleton handling.
# ---------------------------------------------------------------------------


class TestStreamTableAndSkeleton:
    def test_multiple_slices_split_stream(self) -> None:
        data = b"multi-slice payload " * 20
        stream, blocks, tail = zlib_raw_stream(data, 6)
        meta = build_exact_metadata(blocks, tail)
        # Split the deflate bytes across two non-contiguous plaintext spans.
        k = len(stream) // 2
        first_off = 4
        second_off = first_off + k + 3
        plaintext = (
            b"PRE!"
            + stream[:k]
            + b"MID"
            + stream[k:]
            + b"POST"
        )
        record = make_record(
            stream,
            data,
            meta,
            [(first_off, k), (second_off, len(stream) - k)],
        )
        payload = assemble_payload(plaintext, [record], True)
        assert decode_precomp_deflate(wrap_payload(payload, len(plaintext)), len(plaintext)) == plaintext

    def test_two_streams_and_pool_offsets(self) -> None:
        data1 = b"first stream data " * 6
        data2 = b"second stream data " * 5
        stream1, blocks1, tail1 = zlib_raw_stream(data1, 6)
        stream2, blocks2, tail2 = zlib_raw_stream(data2, 4)
        meta1 = build_exact_metadata(blocks1, tail1)
        meta2 = build_exact_metadata(blocks2, tail2)
        off1, len1 = 0, len(stream1)
        off2 = len1 + 2
        len2 = len(stream2)
        plaintext = (
            stream1
            + b"\xaa\xbb"
            + stream2
            + b"tail"
        )
        rec1 = make_record(stream1, data1, meta1, [(off1, len1)])
        rec2 = make_record(stream2, data2, meta2, [(off2, len2)])
        payload = assemble_payload(plaintext, [rec1, rec2], True)
        assert decode_precomp_deflate(wrap_payload(payload, len(plaintext)), len(plaintext)) == plaintext
        # Raw/meta ranges may point at shared (overlapping) pool ranges:
        # two identical streams read the same raw/meta pool prefix.
        plaintext = stream1 + b"\xaa\xbb" + stream1 + b"tail"
        rec_shared1 = make_record(stream1, data1, meta1, [(0, len1)])
        rec_shared2 = make_record(stream1, data1, meta1, [(len1 + 2, len1)])
        table = bytearray()
        write_varint(table, 2)
        for off in (0, len1 + 2):
            write_varint(table, 1)
            write_varint(table, off)
            write_varint(table, len1)
            write_varint(table, 0)
            write_varint(table, len(data1))
            write_varint(table, 0)
            write_varint(table, len(meta1))
            table.append(0)
        raw_pool = data1 + data1
        meta_pool = meta1 + meta1
        skeleton = remove_slices(plaintext, [rec_shared1, rec_shared2])
        payload = bytes(table) + skeleton + raw_pool + meta_pool
        assert decode_precomp_deflate(wrap_payload(payload, len(plaintext)), len(plaintext)) == plaintext

    def test_pcd1_without_mode_bytes(self) -> None:
        data = b"legacy exact payload " * 8
        stream, blocks, tail = zlib_raw_stream(data, 6)
        meta = build_exact_metadata(blocks, tail)
        rec = make_record(stream, data, meta, [(0, len(stream))])
        payload = assemble_payload(stream, [rec], False)
        container = wrap_pcd(PRECOMP_DEFLATE_MAGIC_V1, len(stream), payload)
        assert decode_precomp_deflate(container, len(stream)) == stream

    def test_non_minimal_varint_accepted(self) -> None:
        plaintext = b"non-minimal stream count"
        # n_streams = 0 encoded non-minimally as 0x80 0x00; body = skeleton
        payload = b"\x80\x00" + plaintext
        container = wrap_pcd(PRECOMP_DEFLATE_MAGIC_V1, len(plaintext), payload)
        assert decode_precomp_deflate(container, len(plaintext)) == plaintext

    def test_multi_block_stream_across_slices(self) -> None:
        data = b"".join(
            f"multi-block line {i}: abcdefghij\n".encode() for i in range(800)
        )
        stream, blocks, tail = zlib_raw_stream_flush(data, 9)
        assert len(blocks) > 1
        meta = build_exact_metadata(blocks, tail)
        third = len(stream) // 3
        slices = [
            (0, third),
            (third + 2, third),
            (2 * third + 5, len(stream) - 2 * third),
        ]
        plaintext = (
            stream[:third]
            + b"~~"
            + stream[third : 2 * third]
            + b"~~~"
            + stream[2 * third :]
            + b"END"
        )
        rec = make_record(stream, data, meta, slices)
        payload = assemble_payload(plaintext, [rec], True)
        assert decode_precomp_deflate(wrap_payload(payload, len(plaintext)), len(plaintext)) == plaintext


# ---------------------------------------------------------------------------
# Malformed containers.
# ---------------------------------------------------------------------------


class TestMalformed:
    def _valid_payload(self):
        data = b"valid stored test data"
        stream, blocks = stored_stream(data)
        meta = build_exact_metadata(blocks, 0)
        rec = make_record(stream, data, meta, [(0, len(stream))])
        return data, stream, meta, rec, assemble_payload(stream, [rec], True)

    def test_container_header_errors(self) -> None:
        payload = b"\x00" + b"x"
        expected = 1
        for blob in [b"", b"PC", b"PCD", b"PCD3" + b"\x00" * 20, b"PCD2\x00" + b"\x00" * 7]:
            with pytest.raises(CorruptError):
                decode_precomp_deflate(blob, expected)
        # mode must be 0
        container = wrap_pcd(PRECOMP_DEFLATE_MAGIC, expected, payload, mode=1)
        with pytest.raises(CorruptError, match="container mode"):
            decode_precomp_deflate(container, expected)
        # plaintext_len mismatch
        container = wrap_pcd(PRECOMP_DEFLATE_MAGIC, expected + 1, payload)
        with pytest.raises(CorruptError, match="plaintext_len"):
            decode_precomp_deflate(container, expected)
        # payload_len bound checked before XZ decode
        bound = 4 * expected + (1 << 20)
        container = wrap_pcd(
            PRECOMP_DEFLATE_MAGIC, expected, payload, payload_len=bound + 1
        )
        with pytest.raises(CorruptError, match="exceeds bound"):
            decode_precomp_deflate(container, expected)
        # payload_len equals the bound is permitted by the header check and
        # then fails in XZ decoding
        container = wrap_pcd(
            PRECOMP_DEFLATE_MAGIC, expected, payload, payload_len=bound, body=b"junk"
        )
        with pytest.raises(CorruptError):
            decode_precomp_deflate(container, expected)
        # xz output length mismatch
        container = wrap_pcd(PRECOMP_DEFLATE_MAGIC, expected, payload, payload_len=len(payload) + 1)
        with pytest.raises(CorruptError, match="does not match"):
            decode_precomp_deflate(container, expected)
        # truncated xz stream
        full = wrap_payload(payload, expected)
        with pytest.raises(CorruptError):
            decode_precomp_deflate(full[:-5], expected)

    def test_varint_overflow_and_too_long(self) -> None:
        expected = 0
        for vbytes in [
            b"\x80" * 9 + b"\x02",  # 10th byte contributes > 1
            b"\x80" * 9 + b"\x81",  # continuation on 10th byte
            b"\x80" * 11,          # too long
        ]:
            payload = vbytes
            container = wrap_payload(payload, expected)
            with pytest.raises(CorruptError, match="varint"):
                decode_precomp_deflate(container, expected)

    def test_stream_table_errors(self) -> None:
        expected = 4
        cases = [
            varint(3),  # n_streams > payload.len()+1 (payload len 1)
            varint(1) + varint(0),  # n_slices == 0
            varint(1) + varint(1),  # truncated slice fields
        ]
        # zero-length slice
        t = bytearray()
        write_varint(t, 1)
        write_varint(t, 1)
        write_varint(t, 0)
        write_varint(t, 0)  # slice_len 0
        cases.append(bytes(t))
        # slice past expected length
        t = bytearray()
        write_varint(t, 1)
        write_varint(t, 1)
        write_varint(t, 2)
        write_varint(t, 3)  # 2+3 > 4
        cases.append(bytes(t))
        # slices out of order inside a stream
        t = bytearray()
        write_varint(t, 1)
        write_varint(t, 2)
        write_varint(t, 2)
        write_varint(t, 1)
        write_varint(t, 3)
        write_varint(t, 1)  # 3 < 2+1? 3 >= 3 ok -> use overlap
        write_varint(t, 3)
        write_varint(t, 1)
        cases.append(bytes(t))
        # unknown meta_mode (PCD2)
        t = bytearray()
        write_varint(t, 1)
        write_varint(t, 1)
        write_varint(t, 0)
        write_varint(t, 1)
        write_varint(t, 0)
        write_varint(t, 0)
        write_varint(t, 0)
        write_varint(t, 0)
        t.append(2)
        cases.append(bytes(t))
        for payload in cases:
            with pytest.raises(CorruptError):
                decode_precomp_deflate(wrap_payload(payload, expected), expected)

    def test_payload_body_and_pool_errors(self) -> None:
        data, stream, meta, _rec, payload = self._valid_payload()
        expected = len(stream)
        # body length mismatch (skeleton truncated)
        with pytest.raises(CorruptError, match="payload body"):
            decode_precomp_deflate(wrap_payload(payload[:-1], expected), expected)
        # raw range out of bounds
        t = bytearray()
        write_varint(t, 1)
        write_varint(t, 1)
        write_varint(t, 0)
        write_varint(t, len(stream))
        write_varint(t, 1)  # raw_off + raw_len > raw_total
        write_varint(t, len(data))
        write_varint(t, 0)
        write_varint(t, len(meta))
        t.append(0)
        bad = bytes(t) + data + meta
        with pytest.raises(CorruptError, match="raw range"):
            decode_precomp_deflate(wrap_payload(bad, expected), expected)
        # meta range out of bounds
        t = bytearray()
        write_varint(t, 1)
        write_varint(t, 1)
        write_varint(t, 0)
        write_varint(t, len(stream))
        write_varint(t, 0)
        write_varint(t, len(data))
        write_varint(t, 1)  # meta_off + meta_len > meta_total
        write_varint(t, len(meta))
        t.append(0)
        bad = bytes(t) + data + meta
        with pytest.raises(CorruptError, match="meta range"):
            decode_precomp_deflate(wrap_payload(bad, expected), expected)
        # interleaved slices across streams: stream 1 starts at 2, then
        # stream 2's slice starts at 0
        data2 = b"BBBB"
        s1, b1 = stored_stream(b"AAAA")
        m1 = build_exact_metadata(b1, 0)
        _s2, b2 = stored_stream(data2)
        build_exact_metadata(b2, 0)
        expected2 = 20
        t = bytearray()
        write_varint(t, 2)
        for off in (2, 0):
            write_varint(t, 1)
            write_varint(t, off)
            write_varint(t, len(s1))
            write_varint(t, 0)
            write_varint(t, 4)
            write_varint(t, 0)
            write_varint(t, len(m1))
            t.append(0)
        skeleton = b"~~"
        bad = bytes(t) + skeleton + b"AAAABBBB" + m1 + m1
        with pytest.raises(CorruptError, match="interleaved"):
            decode_precomp_deflate(wrap_payload(bad, expected2), expected2)
        # slices exceed expected length (two streams each slice 0..5,
        # expected 5: each slice is in range individually but the total is 10)
        t = bytearray()
        write_varint(t, 2)
        for _ in range(2):
            write_varint(t, 1)
            write_varint(t, 0)
            write_varint(t, 5)
            write_varint(t, 0)
            write_varint(t, 0)
            write_varint(t, 0)
            write_varint(t, 0)
            t.append(0)
        with pytest.raises(CorruptError, match="exceed expected"):
            decode_precomp_deflate(wrap_payload(bytes(t), 5), 5)

    def test_exact_metadata_errors(self) -> None:
        # One stream, slice covering full stream, payload raw "x" or "xy".
        def container_for(raw: bytes, meta: bytes, stream_len: int, expected: int | None = None):
            if expected is None:
                expected = stream_len
            rec = make_record(b"\x00" * stream_len, raw, meta, [(0, stream_len)])
            return wrap_payload(assemble_payload(b"\x00" * expected, [rec], True), expected)

        # empty meta (truncated block table)
        with pytest.raises(CorruptError):
            decode_precomp_deflate(container_for(b"x", b"", 3, 3), 3)
        # nbits out of range (2 and 16385)
        for nbits in (2, 16385):
            meta = varint(nbits) + b"\x00" * ((nbits + 7) // 8 + 1)
            with pytest.raises(CorruptError, match="header bits"):
                decode_precomp_deflate(container_for(b"x", meta, 3, 3), 3)
        # reserved BTYPE 3: nbits=3 packed byte 0x07 (bit0=1, bit1=1, bit2=1)
        meta = varint(3) + b"\x07" + varint(0) + b"\x00"
        with pytest.raises(CorruptError, match="BTYPE 3"):
            decode_precomp_deflate(container_for(b"x", meta, 3, 3), 3)
        # stored_len > 65535
        meta = varint(8) + b"\x01" + varint(65536) + varint(0) + b"\x00"
        with pytest.raises(CorruptError, match="stored len"):
            decode_precomp_deflate(container_for(b"x", meta, 3, 3), 3)
        # stored block: valid header bits must end byte aligned (nbits=5?)
        meta = varint(5) + b"\x01" + varint(1) + varint(0) + b"\x00"
        with pytest.raises(CorruptError, match="byte aligned"):
            decode_precomp_deflate(container_for(b"x", meta, 3, 3), 3)
        # runs_len > body length
        meta = varint(3) + b"\x03" + varint(0) + varint(1) + b"\x00"
        with pytest.raises(CorruptError, match="token regions"):
            decode_precomp_deflate(container_for(b"x", meta, 3, 3), 3)
        # runs + total_matches > body
        # block n_matches=1, runs_len=0 -> runs_len+1 > body len 0
        meta = varint(3) + b"\x03" + varint(1) + varint(0) + b"\x00"
        with pytest.raises(CorruptError, match="token regions"):
            decode_precomp_deflate(container_for(b"x", meta, 3, 3), 3)
        # token regions not fully consumed: n_matches=0, extra run byte
        # nbits=3 packed 0x03 n_matches=0; runs_len=2 runs=(1,0); tail=0
        meta = varint(3) + b"\x03" + varint(0) + varint(2) + b"\x01\x00" + b"\x00"
        # raw "x" len 1, stream fixed block bits: hdr3 + lit8 + eob7 = 18 -> 3 bytes
        with pytest.raises(CorruptError, match="not fully consumed"):
            decode_precomp_deflate(container_for(b"x", meta, 3, 3), 3)
        # payload not fully consumed: run=1 but raw has 2 bytes
        meta = varint(3) + b"\x03" + varint(0) + varint(1) + b"\x01" + b"\x00"
        with pytest.raises(CorruptError, match="payload not fully consumed"):
            decode_precomp_deflate(container_for(b"xy", meta, 3, 3), 3)
        # tail padding overlaps data bits (used bits = 2, tail_pad = 1)
        meta = varint(3) + b"\x03" + varint(0) + varint(1) + b"\x01" + b"\x01"
        with pytest.raises(CorruptError, match="tail padding"):
            decode_precomp_deflate(container_for(b"x", meta, 3, 3), 3)
        # non-zero tail padding on a byte-aligned stored stream
        stream, blocks = stored_stream(b"x")
        meta = build_exact_metadata(blocks, 1)  # invalid: aligned stream
        rec = make_record(stream, b"x", meta, [(0, len(stream))])
        bad = wrap_payload(assemble_payload(stream, [rec], True), len(stream))
        with pytest.raises(CorruptError, match="tail padding"):
            decode_precomp_deflate(bad, len(stream))
        # distance out of range: fixed block with match distance 0
        # build via test stream encoder manually: fixed block tokens with
        # match length 3 distance 1, then corrupt dists varint to 0.
        payload = b"aaaa"
        tokens = [("lit",), ("match", 3, 1)]
        stream, tail, blocks = encode_fixed_stream([tokens], payload)
        meta = build_exact_metadata(blocks, tail)
        # meta layout: block table, runs_len, runs(2), lens(1), dists(1), tail.
        # Find the dists byte: rebuild manually instead.
        # tokens: lit then match => runs=[1,0], lens=[0], dists=[1]
        blk = blocks[0]
        bm = bytearray()
        write_varint(bm, blk["nbits"])
        bm += blk["packed"]
        write_varint(bm, 1)  # n_matches
        runs = bytes([1, 0])
        lens = bytes([0])
        dists_bad = varint(0)
        meta_bad = bytes(bm) + varint(len(runs)) + runs + lens + dists_bad + bytes([tail])
        rec = make_record(stream, payload, meta_bad, [(0, len(stream))])
        bad = wrap_payload(assemble_payload(stream, [rec], True), len(stream))
        with pytest.raises(CorruptError, match="distance"):
            decode_precomp_deflate(bad, len(stream))
        # rebuilt length mismatch: slice_len one byte shorter than stream
        stream, blocks = stored_stream(b"abcd")
        meta = build_exact_metadata(blocks, 0)
        expected = len(stream)
        # stream_len = expected - 1; skeleton must supply 1 byte gap at end
        rec = make_record(stream, b"abcd", meta, [(0, expected - 1)])
        plaintext = b"\x00" * (expected - 1) + b"Z"
        payload_bad = assemble_payload(plaintext, [rec], True)
        with pytest.raises(CorruptError, match="reconstructed"):
            decode_precomp_deflate(wrap_payload(payload_bad, len(plaintext)), len(plaintext))
        # skeleton size mismatch: valid stream + extra payload byte makes the
        # skeleton shorter than skeleton_len requires (body grows by one, so
        # the declared skeleton len stays the same while body length matches)
        stream, blocks = stored_stream(b"abcd")
        meta = build_exact_metadata(blocks, 0)
        expected = len(stream)
        rec = make_record(stream, b"abcd", meta, [(0, expected)])
        plaintext = stream + b"Z"  # expected one extra byte
        payload_bad = assemble_payload(plaintext, [rec], True)
        # body is payload(rec slices cover stream only, skeleton "Z") and
        # skeleton_len = 1; remove one body byte to test size mismatch
        with pytest.raises(CorruptError):
            decode_precomp_deflate(wrap_payload(payload_bad[:-1], len(plaintext)), len(plaintext))

    def test_predictor_metadata_errors(self) -> None:
        def container_for(raw: bytes, meta: bytes, stream_len: int = 3):
            rec = make_record(b"\x00" * stream_len, raw, meta, [(0, stream_len)], meta_mode=1)
            plaintext = b"\x00" * stream_len
            return wrap_payload(assemble_payload(plaintext, [rec], True), stream_len)

        # unknown predictor id 0 and 16
        for pid in (0, 16):
            meta = bytes([pid]) + varint(3) + b"\x03" + varint(0) + b"\x00"
            with pytest.raises(CorruptError, match="predictor"):
                decode_precomp_deflate(container_for(b"x", meta), 3)
        # missing tail pad: valid block table and (empty) deviation regions,
        # but no trailing tail_pad byte
        meta = (
            b"\x01"
            + varint(3) + b"\x03" + varint(0) + varint(0)
            + varint(0) + varint(0) + varint(0)
        )
        with pytest.raises(CorruptError, match="tail pad"):
            decode_precomp_deflate(container_for(b"x", meta), 3)
        # n_mismatches > n_tokens
        meta = (
            b"\x01"
            + varint(3) + b"\x03" + varint(1) + varint(2)
            + varint(0) + varint(0) + varint(0)
            + b"\x00"
        )
        with pytest.raises(CorruptError, match="mismatch count"):
            decode_precomp_deflate(container_for(b"x", meta), 3)
        # token count exceeds payload
        meta = (
            b"\x01"
            + varint(3) + b"\x03" + varint(2) + varint(0)
            + varint(0) + varint(0) + varint(0)
            + b"\x00"
        )
        with pytest.raises(CorruptError, match="token count exceeds"):
            decode_precomp_deflate(container_for(b"x", meta), 3)
        # deviation region lengths exceed body
        meta = (
            b"\x01"
            + varint(3) + b"\x03" + varint(1) + varint(0)
            + varint(5) + varint(0) + varint(0)
            + b""
            + b"\x00"
        )
        with pytest.raises(CorruptError, match="deviation regions"):
            decode_precomp_deflate(container_for(b"x", meta), 3)
        # mismatch past block end: gap=1 -> pos=1 >= n_tokens=1
        meta = (
            b"\x01"
            + varint(3) + b"\x03" + varint(1) + varint(1)
            + varint(1) + varint(0) + varint(0)
            + b"\x01"
            + b"\x00"
        )
        with pytest.raises(CorruptError, match="mismatch past block end"):
            decode_precomp_deflate(container_for(b"x", meta), 3)
        # invalid mismatch kind 2 (token 0 is a mismatch)
        meta = (
            b"\x01"
            + varint(3) + b"\x03" + varint(1) + varint(1)
            + varint(1) + varint(1) + varint(0)
            + b"\x00" + b"\x02"
            + b"\x00"
        )
        with pytest.raises(CorruptError, match="invalid mismatch kind"):
            decode_precomp_deflate(container_for(b"x", meta), 3)
        # predictable two-literal block, but the recorded slice length is
        # one byte shorter than the rebuilt fixed-block stream
        meta = (
            b"\x01"
            + varint(3) + b"\x03" + varint(2) + varint(0)
            + varint(0) + varint(0) + varint(0)
            + b"\x00"
        )
        with pytest.raises(CorruptError, match="reconstructed"):
            decode_precomp_deflate(container_for(b"xy", meta), 3)
        # deviation regions not fully consumed: n_tokens=1, extra kind byte
        meta = (
            b"\x01"
            + varint(3) + b"\x03" + varint(1) + varint(0)
            + varint(0) + varint(1) + varint(0)
            + b"\x00"
            + b"\x00"
        )
        with pytest.raises(CorruptError, match="not fully consumed"):
            decode_precomp_deflate(container_for(b"x", meta), 3)
        # payload not fully consumed: n_tokens=1 predicted literal, raw len 2
        meta = (
            b"\x01"
            + varint(3) + b"\x03" + varint(1) + varint(0)
            + varint(0) + varint(0) + varint(0)
            + b"\x00"
        )
        with pytest.raises(CorruptError, match="payload not fully consumed"):
            decode_precomp_deflate(container_for(b"xy", meta), 3)
        # stored_len > 65535 in predictor metadata
        meta = (
            b"\x01"
            + varint(8) + b"\x01" + varint(65536)
            + varint(0) + varint(0) + varint(0)
            + b"\x00"
        )
        with pytest.raises(CorruptError, match="stored len"):
            decode_precomp_deflate(container_for(b"x", meta), 3)

    def test_dictionary_and_prefix_rejected(self) -> None:
        container = cv.C1_CONTAINER
        n = len(cv.C1_PLAINTEXT)
        with pytest.raises(CorruptError, match="dictionary"):
            decompress(CODEC_PRECOMP_DEFLATE, container, n, dictionary=b"d")
        with pytest.raises(CorruptError, match="prefix view"):
            decompress(CODEC_PRECOMP_DEFLATE, container, n, prefix_view=b"p")
