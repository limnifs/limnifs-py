# LimniFS Python reference reader

Independent Python reference reader for the
[LimniFS](https://github.com/limnifs/limnifs) format.

This reader is written **from the spec only** — it never reads the Rust
implementation. It is the spec-sufficiency oracle: if the Rust reader and this
reader agree on the conformance vectors, the spec is unambiguous; if they
disagree, the spec has a gap.

Part of the [LimniFS](https://github.com/limnifs) project.

## Installation

```
pip install limnifs            # base install: blake3 + lz4 only
pip install limnifs[zstd]      # adds ZSTD decoding (python-zstandard)
pip install limnifs[brotli]    # adds Brotli decoding (brotli)
pip install limnifs[all]       # zstd + brotli
```

`xz`, `transforms` are capability markers with no third-party dependencies:
the `xz` (0x03), `text-xform` (0x32), `shuffle+xz` (0x33) and `xml-xform`
(0x34) decoders run on Python's standard-library `lzma` module and are
available in the base install whenever CPython was built with `lzma`. The
`ml-xform` (0x35), `precomp-deflate` (0x36) and `precomp-jpeg` (0x37)
decoders also run on the standard library only (`lzma` and `zlib`) and are
part of the base install.

### Supported codecs

| Id | Codec | Backend | Notes |
|---:|---|---|---|
| `0x00` | store | base | identity |
| `0x01` | lz4 | base | LZ4 block with 4-byte LE size prefix |
| `0x02` | zstd | `[zstd]` | standalone and dictionary-aided frames |
| `0x03` | xz | stdlib `lzma` | LZMA2 in an XZ container; warm-start preset dictionary |
| `0x04` | brotli | `[brotli]` | Brotli frames (also metadata blobs) |
| `0x32` | text-xform | stdlib `lzma` | `TXF1` word-replacing transform over XZ; warm start |
| `0x33` | shuffle+xz | stdlib `lzma` | `ByteShuffle` (item size 4) ahead of XZ; warm start |
| `0x34` | xml-xform | stdlib `lzma` | `XMF1` word + XML markup-token transform over XZ; warm start |
| `0x35` | ml-xform | stdlib `lzma` | `MLF1` canonical tensor stream + reconstruction section (safetensors, PyTorch zip, HDF5; raw fallback) |
| `0x36` | precomp-deflate | stdlib `lzma` | `PCD1`/`PCD2`: exact token metadata (`meta_mode` 0) and zlib parse-predictor deviations (`meta_mode` 1, ids 1–15) |
| `0x37` | precomp-jpeg | stdlib `lzma` | `PCJ1` zigzag planes, `PCJ2` baseline arithmetic stream, `PCJ3` progressive SOF2 container |

Codecs whose optional backend is not installed raise
`UnsupportedFeatureError` and everything else keeps working. The 0x35–0x37
containers (spec bit-level/60–62) are self-describing and decode from the
spec layouts; malformed or oversized containers (including an inner XZ stream
that expands past its declared `payload_len`) fail closed with `CorruptError`.

## Dictionary section

The base install reads every manifest and slab structure, including the
dictionary section (spec bit-level/55, §5.13) in all three wire versions:

- **v1** — inline dictionary bytes.
- **v2** — content-addressed dictionary drops (`DropId = BLAKE3(bytes)`).
- **v3** — the v2 entry layout plus **warm-start prefix entries**: a
  prefix-capable `codec_id` (`0x03`, `0x32`, `0x33`, `0x34`) names a *source*
  drop whose plaintext's **canonical prefix view** (spec bit-level/59) is the
  consumer drop's LZMA preset dictionary. `0x02` entries keep v2 semantics;
  any other codec id is `UnsupportedFeatureError`.

For v3, the source drop is decoded lazily on first use, its plaintext is
verified against the entry's `drop_id` (`BLAKE3`), the canonical prefix view is
derived with `limnifs.derive_prefix(codec_id, source_plaintext)`, and the view
is cached in a bounded working set. Chained sources recurse up to 64 levels;
a missing source, decode failure, hash mismatch, codec mismatch, or exceeded
chain fails closed with `CorruptError`.

## Tests

```
pip install -e .[dev,all]
pytest
```

Tests that build images with the Rust `limni` writer skip unless it is on
`PATH` (or `LIMNI_BIN` points at it). Set `LIMNI_V3_IMAGE` to a warm-start
`max-ratio` image directory to run the version-3 Rust-interop check against
it.
