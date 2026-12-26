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
pip install limnifs          # base install: blake3 + lz4 only
pip install limnifs[zstd]    # adds ZSTD decoding (python-zstandard)
```

The base install reads every manifest and slab structure, including the
dictionary section (spec §5.13) and version-2 content-addressed
dictionary drops. ZSTD-coded data — standalone ZSTD drops,
dictionary-aided drops and ZSTD-compressed metadata blobs — needs the
optional `zstd` extra; without it those reads raise
`UnsupportedFeatureError` and everything else keeps working.

## Tests

```
pip install -e .[dev,zstd]
pytest
```

Tests that build a dictionary-bearing image with the Rust `limni` writer
skip unless it is on `PATH` (or `LIMNI_BIN` points at it).
