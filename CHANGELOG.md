# Changelog

All notable changes to the LimniFS Python reference reader are recorded
here. The format follows Keep a Changelog; versions match the Python
package.

## [Unreleased]

### Added

- Reference-reader decoders for the codec container set of spec
  bit-level/60–62:
  - `0x35` `ml-xform` (`MLF1`): canonical tensor stream plus
    reconstruction section, supporting safetensors, PyTorch zip and HDF5
    containers, axis-reversed tensors, and the raw mode-1 fallback.
  - `0x36` `precomp-deflate` (`PCD1`/`PCD2`): exact token metadata
    (`meta_mode` 0), the zlib parse-predictor deviations (`meta_mode` 1,
    predictor ids 1–15), stream-table slices/skeleton reconstruction, and
    byte-exact DEFLATE rebuilds.
  - `0x37` `precomp-jpeg` (`PCJ1`/`PCJ2`/`PCJ3`): zigzag-varint planes,
    the context-modelled arithmetic coefficient stream, progressive SOF2
    scan scripts, and canonical baseline/progressive entropy re-encoding.
- All three containers decode with the Python standard library only and
  are registered unconditionally in the base install; inner XZ streams
  are decompressed with an output cap at the declared payload length.
- Pinned appendix-C conformance vectors (all ten containers) and
  structural/malformed-input tests.

### Changed

- The codec support table in the README no longer lists `0x35`–`0x37` as
  recognised-but-undecodable.
