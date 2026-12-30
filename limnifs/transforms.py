"""Profile transform codecs and their canonical warm-start prefix views.

Implements the self-describing transforms that sit ahead of the
profile's XZ stream (spec bit-level/57, 58, 59):

- ``text-xform`` (``0x32``, ``TXF1`` container): frequent words become
  two-byte codes.
- ``xml-xform`` (``0x34``, ``XMF1`` container): words as in
  ``text-xform`` plus markup-shaped ``<...>`` tag tokens as three-byte
  codes.
- ``shuffle+xz`` (``0x33``): the 4-byte ``ByteShuffle`` filter ahead of
  an XZ stream, ``[filtered_len: u32 LE][xz]``.

The module also derives the **canonical prefix view** each codec's
inner XZ stream reads (spec bit-level/59), a pure function of a source
drop's plaintext: the word payload for ``text-xform`` / ``xml-xform``,
the shuffled stream for ``shuffle+xz``, the plaintext for ``xz``.

Spec note: bit-level/59 describes the shuffle header as
``[tag = 0x03][item_size = 4]`` while the writer's ``ByteShuffle``
filter emits ``tag = 0x00`` (verified against writer output). The
prefix view uses the writer's ``0x00`` tag; the decoder accepts both
tags so either spelling is read back.
"""

from __future__ import annotations

import re

from limnifs.error import CorruptError
from limnifs.xz import xz_decompress

#: Inputs shorter than this go straight to the raw payload.
MIN_TRANSFORM_LEN = 512

ESCAPE = 0x7F
CODE_PLAIN_BASE = 0x80
CODE_SPACE_BASE = 0xC0
TAG_CODE_HI_MAX = 0x3F

MAX_WORDS = 16384
MAX_TAGS = 16384
MIN_WORD_LEN = 2
MAX_WORD_LEN = 64
MIN_TAG_LEN = 3
MAX_TAG_LEN = 256
MIN_WORD_COUNT = 2
MIN_TAG_COUNT = 2

TEXT_XFORM_MAGIC = b"TXF1"
XML_XFORM_MAGIC = b"XMF1"
HEADER_LEN = 13

TEXT_XFORM_MODE_WORDS = 0
TEXT_XFORM_MODE_RAW = 1
XML_XFORM_MODE_TOKENS = 0
XML_XFORM_MODE_RAW = 1
XML_XFORM_MODE_WORDS = 2

SHUFFLE_ITEM_SIZE = 4
#: Wire tag emitted by the writer's ByteShuffle filter.
SHUFFLE_TAG_BYTE = 0x00
#: Wire tag documented by spec bit-level/59 (accepted on decode).
SHUFFLE_TAG_SPEC = 0x03
VALID_SHUFFLE_ITEM_SIZES = (1, 2, 4, 8)


def _is_word_byte(b: int) -> bool:
    return (
        0x30 <= b <= 0x39
        or 0x41 <= b <= 0x5A
        or 0x61 <= b <= 0x7A
        or b == 0x5F
    )


def _is_tag_name_start(b: int) -> bool:
    return 0x41 <= b <= 0x5A or 0x61 <= b <= 0x7A or b == 0x5F


def _is_tag_name_byte(b: int) -> bool:
    return _is_word_byte(b) or b in (0x3A, 0x2E, 0x2D)


def _is_tag_ws(b: int) -> bool:
    return b in (0x20, 0x09, 0x0A, 0x0D)


def tag_end(plain: bytes, start: int) -> int | None:
    """End offset of the markup-shaped tag token at ``start``, or None.

    Mirrors the token grammar of spec bit-level/58: ``<name>``,
    ``</name>``, ``<name/>`` or ``<name ...>`` with printable
    attribute text up to the closing ``>``, total length 3..=256.
    """
    limit = min(start + MAX_TAG_LEN, len(plain))
    j = start + 1
    if j < limit and plain[j] == 0x2F:  # '/'
        j += 1
    if j >= limit or not _is_tag_name_start(plain[j]):
        return None
    while j < limit and _is_tag_name_byte(plain[j]):
        j += 1
    if j < limit and plain[j] == 0x3E:  # '>'
        return j + 1 if j + 1 - start >= MIN_TAG_LEN else None
    if j + 1 < limit and plain[j] == 0x2F and plain[j + 1] == 0x3E:
        return j + 2
    if j >= limit or not _is_tag_ws(plain[j]):
        return None
    k = j
    while k < limit and plain[k] != 0x3E:
        b = plain[k]
        if b < 0x20 and not _is_tag_ws(b):
            return None
        if b == 0x3C:  # '<'
            return None
        k += 1
    return k + 1 if k < limit else None


def is_valid_tag(token: bytes) -> bool:
    """True when ``token`` is a well-formed markup-shaped tag token."""
    return len(token) >= MIN_TAG_LEN and tag_end(token, 0) == len(token)


_WORD_RUN_RE = re.compile(rb"[A-Za-z0-9_]+")


def select_words(plain: bytes) -> list[bytes]:
    """Words whose substitution pays for their dictionary entry.

    At most 16,384 words, emitted in lexicographic id order (spec
    bit-level/57 writer rules).
    """
    counts: dict[bytes, int] = {}
    for match in _WORD_RUN_RE.finditer(plain):
        word = match.group()
        if MIN_WORD_LEN <= len(word) <= MAX_WORD_LEN:
            counts[word] = counts.get(word, 0) + 1
    candidates = [
        (word, count)
        for word, count in counts.items()
        if count >= MIN_WORD_COUNT
        and count * (len(word) - 2) - (len(word) + 2) > 0
    ]
    if len(candidates) > MAX_WORDS:
        candidates.sort(key=lambda wc: (-wc[1], wc[0]))
        candidates = candidates[:MAX_WORDS]
    candidates.sort(key=lambda wc: wc[0])
    return [word for word, _ in candidates]


def select_tags(plain: bytes) -> list[bytes]:
    """Markup-shaped tag tokens whose three-byte codes pay for themselves."""
    counts: dict[bytes, int] = {}
    i = 0
    n = len(plain)
    while i < n:
        if plain[i] == 0x3C:
            end = tag_end(plain, i)
            if end is not None:
                tag = plain[i:end]
                counts[tag] = counts.get(tag, 0) + 1
                i = end
                continue
        i += 1
    candidates = [
        (tag, count)
        for tag, count in counts.items()
        if count >= MIN_TAG_COUNT
        and count * (len(tag) - 3) - (len(tag) + 2) > 0
    ]
    if len(candidates) > MAX_TAGS:
        candidates.sort(key=lambda tc: (-tc[1], tc[0]))
        candidates = candidates[:MAX_TAGS]
    candidates.sort(key=lambda tc: tc[0])
    return [tag for tag, _ in candidates]


def _push_literal(out: bytearray, b: int) -> None:
    if b < ESCAPE:
        out.append(b)
    else:
        out.append(ESCAPE)
        out.append(b)


def _push_dictionary(out: bytearray, entries: list[bytes]) -> None:
    out += len(entries).to_bytes(4, "little")
    for entry in entries:
        out += len(entry).to_bytes(2, "little")
        out += entry


def encode_token_payload(
    plain: bytes,
    words: list[bytes],
    tags: list[bytes] | None = None,
) -> bytes:
    """Encode the word (+ optional tag) payload ahead of the XZ stream.

    With ``tags is None`` this is the ``text-xform`` mode-0 payload and
    the ``xml-xform`` mode-2 word-only payload (byte for byte identical);
    with ``tags`` it is the ``xml-xform`` mode-0 payload.
    """
    word_index = {word: wid for wid, word in enumerate(words)}
    tag_index: dict[bytes, int] = {}
    if tags is not None:
        tag_index = {tag: tid for tid, tag in enumerate(tags)}
    out = bytearray()
    _push_dictionary(out, words)
    if tags is not None:
        _push_dictionary(out, tags)
    last_literal_space = False
    i = 0
    n = len(plain)
    while i < n:
        b = plain[i]
        if b == 0x3C and tag_index:
            end = tag_end(plain, i)
            if end is not None:
                tid = tag_index.get(plain[i:end])
                if tid is not None:
                    out.append(ESCAPE)
                    out.append((tid >> 8) & 0xFF)
                    out.append(tid & 0xFF)
                    i = end
                    last_literal_space = False
                    continue
        if _is_word_byte(b):
            start = i
            while i < n and _is_word_byte(plain[i]):
                i += 1
            word = plain[start:i]
            wid = word_index.get(word)
            if wid is not None:
                hi = (wid >> 8) & 0xFF
                lo = wid & 0xFF
                if last_literal_space:
                    out.pop()
                    out.append(CODE_SPACE_BASE + hi)
                else:
                    out.append(CODE_PLAIN_BASE + hi)
                out.append(lo)
            else:
                for c in word:
                    _push_literal(out, c)
            last_literal_space = False
        else:
            _push_literal(out, b)
            last_literal_space = b == 0x20
            i += 1
    return bytes(out)


def encode_words(plain: bytes, words: list[bytes]) -> bytes:
    """Encode the word-only payload (``text-xform`` mode 0 / xml mode 2)."""
    return encode_token_payload(plain, words, None)


def text_xform_prefix_view(plain: bytes) -> bytes:
    """Canonical prefix view of ``plain`` for codec ``0x32``."""
    if len(plain) >= MIN_TRANSFORM_LEN:
        words = select_words(plain)
        if words:
            return encode_token_payload(plain, words, None)
    return plain


def xml_xform_prefix_view(plain: bytes) -> bytes:
    """Canonical prefix view of ``plain`` for codec ``0x34``."""
    if len(plain) >= MIN_TRANSFORM_LEN:
        words = select_words(plain)
        if words:
            return encode_token_payload(plain, words, None)
    return plain


# ---------------------------------------------------------------------------
# ByteShuffle filter (item_size 4 for shuffle+xz).
# ---------------------------------------------------------------------------


def byte_shuffle_encode(plain: bytes, item_size: int = SHUFFLE_ITEM_SIZE) -> bytes:
    """Encode the self-describing ``[tag][item_size][lanes][tail]`` stream."""
    if item_size not in VALID_SHUFFLE_ITEM_SIZES:
        raise ValueError(f"invalid shuffle item_size {item_size}")
    aligned_len = len(plain) // item_size * item_size
    num_items = aligned_len // item_size
    out = bytearray(2 + len(plain))
    out[0] = SHUFFLE_TAG_BYTE
    out[1] = item_size
    for lane in range(item_size):
        out[2 + lane * num_items : 2 + (lane + 1) * num_items] = plain[
            lane:aligned_len:item_size
        ]
    out[2 + aligned_len :] = plain[aligned_len:]
    return bytes(out)


def byte_shuffle_decode(data: bytes) -> bytes:
    """Inverse of :func:`byte_shuffle_encode`."""
    if not data:
        return b""
    if len(data) < 2:
        raise CorruptError("shuffle: payload too short for header")
    tag = data[0]
    item_size = data[1]
    if tag not in (SHUFFLE_TAG_BYTE, SHUFFLE_TAG_SPEC):
        raise CorruptError(f"shuffle: unknown filter tag 0x{tag:02X}")
    if item_size not in VALID_SHUFFLE_ITEM_SIZES:
        raise CorruptError(f"shuffle: invalid item_size {item_size}")
    body = data[2:]
    aligned_len = len(body) // item_size * item_size
    num_items = aligned_len // item_size
    out = bytearray(len(body))
    for lane in range(item_size):
        out[lane:aligned_len:item_size] = body[lane * num_items : (lane + 1) * num_items]
    out[aligned_len:] = body[aligned_len:]
    return bytes(out)


def shuffle_prefix_view(plain: bytes) -> bytes:
    """Canonical prefix view of ``plain`` for codec ``0x33`` (item_size 4)."""
    return byte_shuffle_encode(plain, SHUFFLE_ITEM_SIZE)


# ---------------------------------------------------------------------------
# Token payload decoding.
# ---------------------------------------------------------------------------


def _take(payload: bytes, p: int, n: int, kind: str) -> tuple[bytes, int]:
    end = p + n
    if end > len(payload):
        raise CorruptError(f"{kind}: truncated payload")
    return payload[p:end], end


def _append_checked(
    out: bytearray, entry: bytes, kind: str, expected: int
) -> None:
    if len(out) + len(entry) > expected:
        raise CorruptError(f"{kind}: output exceeds plaintext_len")
    out += entry


def _push_checked(out: bytearray, b: int, kind: str, expected: int) -> None:
    if len(out) >= expected:
        raise CorruptError(f"{kind}: output exceeds plaintext_len")
    out.append(b)


def _read_word_dictionary(
    payload: bytes, p: int, kind: str
) -> tuple[list[bytes], int]:
    raw, p = _take(payload, p, 4, kind)
    count = int.from_bytes(raw, "little")
    if count > MAX_WORDS:
        raise CorruptError(f"{kind}: word count {count} exceeds {MAX_WORDS}")
    words: list[bytes] = []
    for _ in range(count):
        raw, p = _take(payload, p, 2, kind)
        length = int.from_bytes(raw, "little")
        if not (MIN_WORD_LEN <= length <= MAX_WORD_LEN):
            raise CorruptError(f"{kind}: word length {length} out of range")
        word, p = _take(payload, p, length, kind)
        if not all(_is_word_byte(b) for b in word):
            raise CorruptError(f"{kind}: non-word byte in dictionary word")
        words.append(word)
    return words, p


def _read_tag_dictionary(payload: bytes, p: int, kind: str) -> tuple[list[bytes], int]:
    raw, p = _take(payload, p, 4, kind)
    count = int.from_bytes(raw, "little")
    if count > MAX_TAGS:
        raise CorruptError(f"{kind}: tag count {count} exceeds {MAX_TAGS}")
    tags: list[bytes] = []
    for _ in range(count):
        raw, p = _take(payload, p, 2, kind)
        length = int.from_bytes(raw, "little")
        if not (MIN_WORD_LEN <= length <= MAX_TAG_LEN):
            raise CorruptError(f"{kind}: tag length {length} out of range")
        tag, p = _take(payload, p, length, kind)
        if not is_valid_tag(tag):
            raise CorruptError(f"{kind}: invalid tag token")
        tags.append(tag)
    return tags, p


def decode_word_payload(payload: bytes, expected_len: int) -> bytes:
    """Decode a ``TXF1`` mode-0 (or ``XMF1`` mode-2) word payload."""
    kind = "text-xform"
    words, p = _read_word_dictionary(payload, 0, kind)
    out = bytearray()
    while p < len(payload):
        b = payload[p]
        p += 1
        if b < ESCAPE:
            _push_checked(out, b, kind, expected_len)
        elif b == ESCAPE:
            y, p = _take(payload, p, 1, kind)
            if y[0] < ESCAPE:
                raise CorruptError(f"{kind}: bad escape 0x{y[0]:02X}")
            _push_checked(out, y[0], kind, expected_len)
        else:
            lo_raw, p = _take(payload, p, 1, kind)
            lo = lo_raw[0]
            if b < CODE_SPACE_BASE:
                wid = (b - CODE_PLAIN_BASE) * 256 + lo
                if wid >= len(words):
                    raise CorruptError(f"{kind}: word id {wid} out of range")
                _append_checked(out, words[wid], kind, expected_len)
            else:
                _push_checked(out, 0x20, kind, expected_len)
                wid = (b - CODE_SPACE_BASE) * 256 + lo
                if wid >= len(words):
                    raise CorruptError(f"{kind}: word id {wid} out of range")
                _append_checked(out, words[wid], kind, expected_len)
    if len(out) != expected_len:
        raise CorruptError(
            f"{kind}: decoded {len(out)} bytes, expected {expected_len}"
        )
    return bytes(out)


def _decode_xml_token_payload(
    payload: bytes, expected_len: int, with_tags: bool
) -> bytes:
    kind = "xml-xform"
    words, p = _read_word_dictionary(payload, 0, kind)
    tags: list[bytes] = []
    if with_tags:
        tags, p = _read_tag_dictionary(payload, p, kind)
    out = bytearray()
    while p < len(payload):
        b = payload[p]
        p += 1
        if b < ESCAPE:
            _push_checked(out, b, kind, expected_len)
        elif b == ESCAPE:
            y_raw, p = _take(payload, p, 1, kind)
            y = y_raw[0]
            if with_tags and y <= TAG_CODE_HI_MAX:
                lo_raw, p = _take(payload, p, 1, kind)
                tid = y * 256 + lo_raw[0]
                if tid >= len(tags):
                    raise CorruptError(f"{kind}: tag id {tid} out of range")
                _append_checked(out, tags[tid], kind, expected_len)
            elif y < ESCAPE:
                raise CorruptError(f"{kind}: bad escape 0x{y:02X}")
            else:
                _push_checked(out, y, kind, expected_len)
        else:
            lo_raw, p = _take(payload, p, 1, kind)
            lo = lo_raw[0]
            if b < CODE_SPACE_BASE:
                wid = (b - CODE_PLAIN_BASE) * 256 + lo
                if wid >= len(words):
                    raise CorruptError(f"{kind}: word id {wid} out of range")
                _append_checked(out, words[wid], kind, expected_len)
            else:
                _push_checked(out, 0x20, kind, expected_len)
                wid = (b - CODE_SPACE_BASE) * 256 + lo
                if wid >= len(words):
                    raise CorruptError(f"{kind}: word id {wid} out of range")
                _append_checked(out, words[wid], kind, expected_len)
    if len(out) != expected_len:
        raise CorruptError(
            f"{kind}: decoded {len(out)} bytes, expected {expected_len}"
        )
    return bytes(out)


# ---------------------------------------------------------------------------
# Containers.
# ---------------------------------------------------------------------------


def decode_text_xform(
    compressed: bytes,
    expected_len: int,
    prefix_view: bytes | None = None,
) -> bytes:
    """Decode a ``TXF1`` container (codec ``0x32``)."""
    if len(compressed) < HEADER_LEN or compressed[:4] != TEXT_XFORM_MAGIC:
        raise CorruptError("text-xform: bad magic or truncated header")
    mode = compressed[4]
    plaintext_len = int.from_bytes(compressed[5:9], "little")
    payload_len = int.from_bytes(compressed[9:13], "little")
    if plaintext_len != expected_len:
        raise CorruptError(
            f"text-xform: container plaintext_len {plaintext_len} != "
            f"expected {expected_len}"
        )
    if mode not in (TEXT_XFORM_MODE_WORDS, TEXT_XFORM_MODE_RAW):
        raise CorruptError(f"text-xform: unknown mode {mode}")
    sanity = expected_len * 2 + MAX_WORDS * (MAX_WORD_LEN + 2) + 4096
    if payload_len > sanity:
        raise CorruptError(
            f"text-xform: payload_len {payload_len} out of range for "
            f"expected {expected_len}"
        )
    payload = xz_decompress(compressed[HEADER_LEN:], payload_len, prefix=prefix_view)
    if mode == TEXT_XFORM_MODE_WORDS:
        return decode_word_payload(payload, expected_len)
    if len(payload) != expected_len:
        raise CorruptError(
            f"text-xform: raw payload {len(payload)} bytes != expected {expected_len}"
        )
    return payload


def decode_xml_xform(
    compressed: bytes,
    expected_len: int,
    prefix_view: bytes | None = None,
) -> bytes:
    """Decode an ``XMF1`` container (codec ``0x34``)."""
    if len(compressed) < HEADER_LEN or compressed[:4] != XML_XFORM_MAGIC:
        raise CorruptError("xml-xform: bad magic or truncated header")
    mode = compressed[4]
    plaintext_len = int.from_bytes(compressed[5:9], "little")
    payload_len = int.from_bytes(compressed[9:13], "little")
    if plaintext_len != expected_len:
        raise CorruptError(
            f"xml-xform: container plaintext_len {plaintext_len} != "
            f"expected {expected_len}"
        )
    if mode not in (
        XML_XFORM_MODE_TOKENS,
        XML_XFORM_MODE_RAW,
        XML_XFORM_MODE_WORDS,
    ):
        raise CorruptError(f"xml-xform: unknown mode {mode}")
    sanity = (
        expected_len * 2
        + MAX_WORDS * (MAX_WORD_LEN + 2)
        + MAX_TAGS * (MAX_TAG_LEN + 2)
        + 4096
    )
    if payload_len > sanity:
        raise CorruptError(
            f"xml-xform: payload_len {payload_len} out of range for "
            f"expected {expected_len}"
        )
    payload = xz_decompress(compressed[HEADER_LEN:], payload_len, prefix=prefix_view)
    if mode == XML_XFORM_MODE_TOKENS:
        return _decode_xml_token_payload(payload, expected_len, with_tags=True)
    if mode == XML_XFORM_MODE_WORDS:
        return _decode_xml_token_payload(payload, expected_len, with_tags=False)
    if len(payload) != expected_len:
        raise CorruptError(
            f"xml-xform: raw payload {len(payload)} bytes != expected {expected_len}"
        )
    return payload


def decode_shuffle_xz(
    compressed: bytes,
    expected_len: int,
    prefix_view: bytes | None = None,
) -> bytes:
    """Decode a ``shuffle+xz`` container (codec ``0x33``)."""
    if len(compressed) < 4:
        raise CorruptError("shuffle+xz: input too short for length prefix")
    filtered_len = int.from_bytes(compressed[:4], "little")
    filtered = xz_decompress(compressed[4:], filtered_len, prefix=prefix_view)
    plain = byte_shuffle_decode(filtered)
    if len(plain) != expected_len:
        raise CorruptError(
            f"shuffle+xz: decoded {len(plain)} bytes, expected {expected_len}"
        )
    return plain


__all__ = [
    "HEADER_LEN",
    "TEXT_XFORM_MAGIC",
    "XML_XFORM_MAGIC",
    "byte_shuffle_decode",
    "byte_shuffle_encode",
    "decode_shuffle_xz",
    "decode_text_xform",
    "decode_word_payload",
    "decode_xml_xform",
    "encode_token_payload",
    "encode_words",
    "is_valid_tag",
    "select_tags",
    "select_words",
    "shuffle_prefix_view",
    "tag_end",
    "text_xform_prefix_view",
    "xml_xform_prefix_view",
]
