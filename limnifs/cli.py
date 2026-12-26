"""``limni-py`` -- read-only CLI for the Python reference reader.

Mirrors a subset of the Rust ``limni`` CLI's ``verify`` subcommand so
differential testing can compare both binaries' output for the same
image.
"""

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path

from limnifs.cursor import Cursor
from limnifs.error import ParseError
from limnifs.inode import ContentHandleKind
from limnifs.manifest import (
    dictionary_section_from_manifest,
    section_hashes,
    walk_required_sections,
)
from limnifs.merkle import compute_merkle_root
from limnifs.metadata import parse_metadata_blob


def _read_file(path: Path) -> bytes:
    with path.open("rb") as fp:
        return fp.read()


def _content_handle_kind_tag(kind: ContentHandleKind) -> int:
    return {
        ContentHandleKind.INLINE_DATA: 1,
        ContentHandleKind.SLICE_MAP: 2,
        ContentHandleKind.DIRECTORY: 3,
        ContentHandleKind.SYMLINK: 4,
        ContentHandleKind.DEVICE: 5,
        ContentHandleKind.PIPE: 6,
    }[kind]


def _metadata_summary(blob_bytes: bytes) -> dict[str, object]:
    blob = parse_metadata_blob(Cursor(blob_bytes))
    inodes = sorted(
        (
            {
                "number": i.number,
                "mode": i.mode,
                "kind": _content_handle_kind_tag(i.content_handle.kind),
            }
            for i in blob.inodes
        ),
        key=lambda d: d["number"],
    )
    dir_nodes = sorted(
        (
            {
                "entries": len(n.entries),
                "first": n.entries[0].name if n.entries else "",
            }
            for n in blob.dir_nodes
        ),
        key=lambda d: (d["entries"], d["first"]),
    )
    root = blob.root_inode_number()
    return {
        "metadata_inode_count": len(blob.inodes),
        "metadata_dir_node_count": len(blob.dir_nodes),
        "metadata_root_inode": root,
        "metadata_inodes": inodes,
        "metadata_dir_nodes": dir_nodes,
    }


def _verify_bytes(buf: bytes) -> dict[str, object]:
    walk = walk_required_sections(buf)
    header = walk.header
    flags = walk.feature_flags
    metadata_reference = walk.metadata_reference
    slab_index = walk.slab_index
    history = walk.history

    extra_bytes_after_history = len(buf) - walk.trailer_start
    dictionary_section = dictionary_section_from_manifest(buf, walk=walk)

    merkle_root = compute_merkle_root(section_hashes(walk, buf))

    report: dict[str, object] = {
        "magic": "LMFS",
        "drop_store_version": header.drop_store_version,
        "metadata_version": header.metadata_version,
        "manifest_version": header.manifest_version,
        "feature_flags": [
            {"flag_id": e.flag_id, "required": e.required} for e in flags.entries
        ],
        "metadata_inlined": metadata_reference.is_inlined,
        "metadata_codec": metadata_reference.codec,
        "slab_index_entries": len(slab_index),
        "history_entries": len(history),
        "extra_bytes_after_history": extra_bytes_after_history,
        "dictionary_section": (
            None
            if dictionary_section is None
            else {"version": dictionary_section.version, "entries": len(dictionary_section)}
        ),
        "merkle_root": str(merkle_root),
    }

    if metadata_reference.is_inlined:
        try:
            inline_metadata = metadata_reference.decoded_inline_metadata()
            if inline_metadata is not None:
                report.update(_metadata_summary(inline_metadata))
        except ParseError:
            pass

    return report


def _print_human(path: Path, report: dict[str, object]) -> None:
    print(f"{path}: valid LimniFS manifest")
    print("  magic:               LMFS")
    print(f"  drop store version:  {report['drop_store_version']}")
    print(f"  metadata version:    {report['metadata_version']}")
    print(f"  manifest version:    {report['manifest_version']}")
    flags = report["feature_flags"]
    flag_list: list[dict[str, object]] = list(flags) if isinstance(flags, list) else []
    if not flag_list:
        print("  feature flags:       0 entries")
    else:
        print(f"  feature flags:       {len(flag_list)} entries")
        for entry in flag_list:
            kind = "required" if entry["required"] else "optional"
            print(f"    0x{entry['flag_id']:04X}            {kind}")
    metadata_kind = "inlined" if report["metadata_inlined"] else "external"
    print(f"  metadata:            {metadata_kind}")
    print(f"  slab index:          {report['slab_index_entries']} entries")
    print(f"  history:             {report['history_entries']} entries")
    dictionary = report["dictionary_section"]
    if isinstance(dictionary, dict):
        print(
            f"  dictionary section:  version {dictionary['version']}, "
            f"{dictionary['entries']} entries"
        )
    if int(report["extra_bytes_after_history"]) > 0:
        print(
            f"  warning:             {report['extra_bytes_after_history']} extra bytes "
            f"after history (optional sections present, not fully parsed)"
        )
    print(f"  merkle root:         {report['merkle_root']}")


def _print_json(path: Path, report: dict[str, object]) -> None:
    payload = {"path": str(path), **report}
    print(json.dumps(payload))


def _cmd_verify(args: Namespace) -> int:
    path = Path(args.image)
    try:
        buf = _read_file(path)
        report = _verify_bytes(buf)
    except ParseError as e:
        print(f"limni-py: {path}: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"limni-py: cannot read {path}: {e}", file=sys.stderr)
        return 1

    if args.json:
        _print_json(path, report)
    else:
        _print_human(path, report)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(
        prog="limni-py",
        description="Python reference reader for the LimniFS format",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser(
        "verify", help="Validate a manifest and compute its ManifestRoot"
    )
    verify.add_argument("image", help="Path to the .lim image to inspect")
    verify.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON"
    )
    verify.set_defaults(func=_cmd_verify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
